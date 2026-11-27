# okc: problem=muse_bf16_proj
# Third-party code in this file (Apache-2.0 / MIT / BSD-3-Clause):
# (1) https://github.com/vjeux/okc-2026 @ f35a41ee1c13e316dabbf772830d47b23b453393, muse_bf16_proj.py. Copyright (c) 2026 vjeux. Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0). Modified.
# (2) https://github.com/NathenFernandes/muse-bf16-proj @ 86aff75e6aca72511bf9b41b6dc190bf1e763373, submission.py. Copyright (c) 2026 Nathen Fernandes. MIT License: Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions: The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE. Modified.
# (3) https://github.com/chenwainuo/okc @ 3d418e1625f6de2075b5684a27ddbc3d1442422d, muse_bf16_proj/submission.py. Copyright 2023-2024 SGLang Team. Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0). Modified.
# The qkvbig kernel (qkv_gate m128, S1) is code under (2).
# Code under (1) and (3) is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND.
#
# Dense projections out = x @ W^T for qkv_gate, o, pooler, unpooler (BF16 W, BF16 out, FP32 accumulation) and the router
# (FP32 W as a BF16 hi + lo pair, FP32 accumulation, FP32 out) on H200 (sm_90a).
# prepare(weights) builds every kernel, packs the weights, checks every route once and resolves the routing table ROUTES into a
# per-(layer, m, n) launch chain; kernel_fn looks the shape up and runs its chain (no host sync, CUDA-graph capturable). A route
# serves a shape only if its prepare check passed (_chk) at that shape's output width n; a launch that reports an error passes
# the shape to the next route; an x that is not 16-byte aligned, or a shape no route takes, runs SGLang's own call (_general).
# Weights keep their values. Several kernels read a lossless 12-bit encoding of each BF16 weight: sign, the low byte (7 mantissa
# bits + the exponent's lowest bit) and the upper exponent bits as a small offset from a base exponent (per row or per matrix,
# by kernel), plus an escape list for the values outside that range. Where a cell stores or combines anything below FP32: PRECISION
# in the docstring below.
"""Five projections of one model, one per kernel_fn call (data["config"]["layer"]), on H200: qkv_gate, o, pooler, unpooler
(BF16 W, BF16 out) and router (FP32 W, FP32 out); the comment block above gives the maths and the 12-bit weight code.
PRECISION (every MMA / FMA accumulator is FP32 on every cell; only these stored partials / combines are 16-bit):
  - BF16A, verify 16 qkv_gate m128 (rqb128_ring4), verify 16 pooler m128 (rqb128) and decode 32 qkv_gate / pooler m32 (rqb32,
    KS 7 / 4): each split-K CTA rounds its FP32 partial
    to BF16 and TMA reduce-adds it (BF16 add) into the output, zeroed in the same kernel: up to 2 KS roundings, the add order
    varies run to run (SGLang rounds once).
  - rqb128 is also the unpooler m128 fallback (verify 16, KS 2) when rqcl declines (cluster fit): the same BF16 reduce-add.
  - BF16P, verify 16 unpooler m128 (rqcl): the peer's FP32 split-K partial is sent as BF16 pairs, widened, added in FP32, rounded once.
  - xa red[] split-K partial plane held in BF16 (FP32 combine, one rounding to BF16 out): qkv_gate m8 (verify 1).
  - zx, qkv_gate m256 (verify 32): warpgroup 1's FP32 partial is handed to warpgroup 0 as BF16, added in FP32, rounded once.
  Exact (no value change): rq routes, rqb32 included, take an 8-escape-slot instance (RqEsc8) on weight draws past 4 escapes on
  one lane; cg3 (pooler m1) widens its escape slots 10 -> 12 per lane when a row overflows 160; rcg (router m1)
  splits an inexact FP32 escape delta into delta + residual at prepare (exact in two FP32 terms). Every other cell sums in FP32
  and rounds once.

Stages, in model order: the route serving each m when every prepare check passes (a > b: b serves when a declines at launch;
generated from ROUTES). Every m not listed, and every x that is not 16-byte aligned, runs SGLang's own call (_general);
m+ = m and above.
  1 qkv_gate  m1 cgm1 | m2-4 pkw | m5-7 wsk | m8-16 xa_kc512 | m17-23 wsk | m24-31 xa_kc512 | m32 rqb32 > xa_kc512
              | m49-112 libt | m113-119 lt_band > libt | m120-127 lt_band > addmm
              | m128 rqb128_ring4 > qkvbig > rq128_ring4 > rq128 > lt_pin > addmm | m129-160 libt | m176-191 libt
              | m240-247 lt_band | m248-255 lt_band > addmm | m256 zx > lt_pin > addmm | m257-263 addmm
  2 o         m1 cgemv | m2-7 wsk | m8 smallm2 > wsk | m9-16 xa | m24-31 xa | m32 sk2 | m128 olayer > lt_o128 | m248-255 lt_band
              | m256 lt_pin
  3 pooler    m1 cg3 | m2-4 pkw | m5-7 xt | m8 smallm2 > xt | m9-16 xa | m17-23 wsk | m24-31 xa | m32 rqb32 > xa | m33-48 lt_pin
              | m49-112 libt | m113-127 lt_band > libt | m128 rqb128 > rqph > rq128 > lt_pin > libt | m129-143 libt
              | m144 lt_pin > libt | m145-191 libt | m208-239 lt_band | m240-255 lt_band > libt | m256 lt_pin > libt
              | m257-271 libt
  4 unpooler  (m <= 8: the first 1024 output rows) m1 cgm1 | m2-7 wsk | m8 cgm8 | m9-15 xa | m16 smallm2 > xa | m17-32 xa
              | m49-127 libt | m128 rqcl > rqb128 | m129-168 libt | m184-191 libt | m240-255 lt_band | m256 lt_pin
  5 router    m1 rcg | m2-7 k1r | m8 routertail > k1r | m9-15 k1r | m16 routertail > k1r | m17-256 rkt | m257+ mm_add
How to read: prepare (build every module, pack, check every ROUTES row, resolve) and kernel_fn (look up the chain, launch) are
the entry points; ROUTES is the routing table; ROUTE_LAUNCH[route] is each route's launch, and its prepare step stores the
launch argument in state["ready"] for every (row, m, n) it checked.
"""
import hashlib
import os
import sys
import concurrent.futures
import contextlib
import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl
import cuda.bindings.driver as cuda_drv
from cutlass.cute import experimental as cute_ext
from cutlass.cute.runtime import from_dlpack
from flashinfer.gemm.kernels.dense_bf16_gemm_warp_splitk import (CpAsyncWarpSplitKKernel, WarpSplitKTactic,
                                                               validate_tactic)
# ==== Constants ====
# Module constants; the routing table and every kernel's configuration are in ROUTES below.
USE_PDL = True
UNPOOLER_SLICE = (8, 1024)  # the unpooler at m <= 8 tokens returns only its first 1024 output rows (the n = 1024 ROUTES rows)
PREP_SEED = 1102  # seed of the prepare checks' random inputs (all drawn on the weights' device); prepare forks the RNG, so the caller's RNG state is untouched
# ==== Entry points: prepare -> one prepare step per engine -> _resolve_routes; kernel_fn runs the resolved chain ====
# prepare builds and checks everything once; kernel_fn only looks the shape up and launches (CUDA-graph capturable).
def prepare(weights):
    """Entry point: builds every module, packs W, checks every ROUTES row once and resolves the routes into state["dispatch"]."""
    dev = weights["qkv_gate"].device
    # the rq FP32 split-K workspace (128 * max N words; rq_go returns -47 when it holds fewer than m * N), zero at rest: every rq
    # launch is stream-ordered and leaves the slices it added into zero again, so one buffer serves every rq call
    ws = torch.zeros(128 * max(v.shape[0] for v in weights.values()), dtype=torch.int32, device=dev)
    with torch.random.fork_rng(devices=[dev]), concurrent.futures.ThreadPoolExecutor(max_workers=_prep_workers()) as pool:
        torch.cuda.default_generators[dev.index].manual_seed(PREP_SEED)
        keys = _prep_prebuild(weights, pool)
        state = _prepare_all(weights, ws)
    for k in keys:
        _PREB.pop(k, None)
    _CHK_REFS.clear()  # the check references and weight copy are prepare-only
    _CHK_W.clear()
    return state
def _prepare_all(weights, ws):
    """One prepare step per engine (each checks its own ROUTES rows), then the routing."""
    state = _host_prepare(weights)
    state["rq_ws"] = ws
    prepare_cgemv_sk2_smallm2_olayer(weights, state)
    prepare_cg3(state)
    prepare_gemv12(state, "cgm1")
    prepare_gemv12(state, "cgm8")
    prepare_rq(state)
    prepare_qkvbig(state)
    prepare_zx(state)
    torch.cuda.synchronize()
    prepare_rkt(state)
    prepare_rcg(state)
    state["dispatch"] = _resolve_routes(state)
    return state
def _host_prepare(weights):
    """Builds the xa, pkw_xt and cuBLASLt modules in a thread pool while _prepare_host runs."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=_prep_workers()) as pool:
        keys = _prep_submit(pool, [(_li_xa,), (_li_xt,), (_li_lt,)])
        state = _prepare_host(weights)
    for k in keys:
        _PREB.pop(k, None)
    return state
def _prepare_host(weights):
    """The state: W per layer (contiguous), the router's BF16 hi / lo split and its [hi; lo]^T and [hi | lo] copies, then the
    prepare steps of the cuBLAS library, wsk, k1r, hilo, router mm + add, pkw, xt, cuBLASLt pin, xa, router kernel and
    cuBLASLt band routes."""
    state = {name: w.contiguous() for name, w in weights.items()}
    state["ready"] = {}  # (ROUTES row, m, n) -> launch argument of ROUTE_LAUNCH[route], written by each route's prepare step
    state["mod"] = {}  # the built modules and NVRTC kernels, by engine
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    state["router_hi"] = hi.contiguous()
    state["router_lo"] = lo.contiguous()
    state["router_hilo_t"] = torch.cat([hi, lo], 0).t().contiguous()
    gen = torch.Generator(device=hi.device).manual_seed(5150)
    prepare_lib(state, gen)
    prepare_wsk(state)
    state["router_cat"] = torch.cat([hi, lo], 1).contiguous()
    state["router_cnt"] = torch.zeros(16 * 64, dtype=torch.int32, device=hi.device)
    k1r = state["mod"]["k1r"] = {nt: torch.cuda._compile_kernel(K1R_SRC, f"k1r<{nt}>", compute_capability="90a") for nt in (1, 2)}
    def k1r_arg(row, m):
        """k1r's launch argument at m: (the k1r<NT> kernel for m, [hi | lo], the grid counters)."""
        return k1r[_k1r_nt(m)], state["router_cat"], state["router_cnt"]
    def xr(m):
        """A random BF16 router input of m tokens (drawn from gen)."""
        return torch.randn((m, hi.shape[1]), generator=gen, device=hi.device).to(torch.bfloat16)
    ok = []
    for m in (1, 16):
        x = xr(m)
        ok.append(_check_fallback(("k1r", m), x, launch_k1r(x, 256, state, k1r_arg(None, m)), router, "router"))
    if all(ok):
        _set_ready(state, _rows("k1r"), k1r_arg)
    hilo_ok = set()
    for _, _, max_m, _, _, cfg in _rows("hilo"):
        x = xr(max_m)
        if _check_fallback(("hilo", max_m), x, _run_hilo(x, state["router_hi"], state["router_lo"], *cfg), router, "router"):
            hilo_ok.add(max_m)
    _set_ready(state, _rows("hilo"), lambda row, m: row[5] if row[2] in hilo_ok else None)
    x = xr(64)
    if _check_fallback(("router_mm_add", 64), x, _run_mm_add(x, state), router, "router"):
        _set_ready(state, _rows("mm_add"), lambda row, m: True)
    prepare_pkw(state)
    prepare_xt(state)
    prepare_lt_pins(state)
    prepare_xa(state)
    prepare_router_kernels(state)
    prepare_lt_bands(state)
    torch.cuda.synchronize()
    return state
def kernel_fn(data, state):
    """Entry point: runs the resolved chain of (layer, m, n), else SGLang's own call (_general)."""
    x, layer, n = data["x"], data["config"]["layer"], data["config"]["n"]
    if x.data_ptr() % 16 == 0:  # TMA boxes and 16-byte vector loads of x: every route was checked on an aligned x
        for launch, arg in state["dispatch"].get((layer, min(x.shape[0], M_TABLE), n), ()):
            out = launch(x, n, state, arg)
            if out is not None:
                return out
            _note_decline(layer, x.shape[0], n, "a route")
    return _general(x, layer, n, state)
# ==== Route table ====
# Routing table. One row per (layer, m band) a route may serve: (layer, m_lo, m_hi, n, route, config).
# n: None = every row of W; an int = only that output width (the reference slices unpooler to 1024 rows at m <= 8).
# Rows are in priority order: for a shape, prepare keeps the rows covering it whose prepare check passed, in this order, up to the
# first route that cannot decline at launch (routes in CAN_DECLINE return None on a launch error and the shape takes the next
# one). A "general" row (SGLang's own call, _general) ends the search at its m; every layer ends with one. M_ANY = no upper bound.
M_ANY = 1 << 30
ROUTES = (
    # m bands where our routes run slower than SGLang's own call: LIBT torch.mm on W^T gets a slower cuBLAS kernel (the bands span
    # the nearest LIBT m on either side that run at SGLang's speed), and rq at unpooler m128 is slower than SGLang's call.
    ("qkv_gate", 161, 175, None, "general", None),
    ("unpooler", 128, 128, None, "rqcl", 2),  # rq with the cluster reduce, faster than SGLang's call (rq128 is not)
    ("unpooler", 128, 128, None, "rqb128", 2),  # fallback when rqcl declines (cluster fit): CTA-count gate only
    ("unpooler", 128, 128, None, "general", None),
    ("unpooler", 169, 183, None, "general", None),
    ("qkv_gate", 128, 128, None, "rqb128_ring4", 7),  # BF16 split-K combine (RqBf16AddReduce)
    ("qkv_gate", 128, 128, None, "qkvbig", None),  # qkvbig: cluster-3 split-K, partials summed in shared memory in FP32
    # rq: m128 GEMM on the lossless 12-bit pack. config: split-K count KS (rqcl: also the cluster size; its row is above).
    ("qkv_gate", 128, 128, None, "rq128_ring4", 7),
    ("pooler", 128, 128, None, "rqb128", 4),  # BF16 split-K combine (RqBf16AddReduce)
    ("pooler", 128, 128, None, "rqph", 4),  # rq at KS 4 as two 2-CTA clusters + pair hand-off; ready only with capacity
    ("pooler", 128, 128, None, "rq128", 4),
    ("qkv_gate", 128, 128, None, "rq128", 7),
    # CGM8 / CGM1 tensor-core GEMV on the 12-bit pack. config: (threads per CTA, CTAs per row block).
    ("unpooler", 8, 8, 1024, "cgm8", None),
    ("qkv_gate", 1, 1, None, "cgm1", None),
    ("pooler", 1, 1, None, "cg3", None),
    ("pooler", 1, 1, None, "cgm1", None),
    # cgemv (m1 GEMV, config: threads per CTA) and sk2 (o m32 GEMM) on the window 12-bit pack (kernels of the cgemv_sk2_rk module);
    # smallm2 (small-m GEMV, config: its smallm2_launch_t instance (MT, ST, NTMAX, N, K, WR, WK, KU, XLOOP, CP, LAYOUT, ESCW), the i-th
    # smallm2 row = case i of smallm2_launch) and olayer (o m128 wgmma GEMM).
    ("o", 1, 1, None, "cgemv", 64),
    ("o", 32, 32, None, "sk2", None),
    ("o", 8, 8, None, "smallm2", (1, 2, 512, 8192, 1024, 2, 8, 2, 1, 0, 0, 1)),
    ("pooler", 8, 8, None, "smallm2", (1, 4, 256, 4096, 8192, 1, 8, 16, 0, 2, 1, 1)),
    ("qkv_gate", 1, 1, None, "cgemv", 256),
    ("unpooler", 1, 1, 1024, "cgm1", None),
    ("unpooler", 1, 1, 1024, "cgemv", 128),
    ("o", 128, 128, None, "olayer", None),
    ("unpooler", 16, 16, None, "smallm2", (2, 2, 256, 8192, 4096, 2, 4, 16, 0, 2, 1, 0)),
    # XA warp-specialised GEMM. config: (RT, CW, KS, KC, stages, ...); KC 512 rows go first where both are checked.
    ("qkv_gate", 8, 8, None, "xa_kc512", (3, 4, 4, 512, 4, 2, 1, 1, 1)),
    ("qkv_gate", 9, 16, None, "xa_kc512", (3, 4, 4, 512, 4, 2, 1, 1, 1)),
    ("qkv_gate", 32, 32, None, "rqb32", 7),  # BF16 split-K combine (RqBf16AddReduce32)
    ("qkv_gate", 24, 32, None, "xa_kc512", (3, 4, 4, 512, 4, 2, 2, 0, 1)),
    ("pooler", 32, 32, None, "rqb32", 4),  # BF16 split-K combine (RqBf16AddReduce32)
    ("pooler", 24, 32, None, "xa", (2, 4, 2, 256, 4, 2, 2, 0)),
    ("pooler", 9, 16, None, "xa", (2, 4, 2, 256, 4, 2, 1, 0)),
    ("unpooler", 9, 16, None, "xa", (2, 4, 2, 256, 4, 2, 1, 1)),
    ("unpooler", 17, 32, None, "xa", (4, 4, 2, 256, 3, 2, 2, 1)),
    ("qkv_gate", 9, 16, None, "xa", (2, 4, 2, 256, 4, 2, 1, 1)),
    ("qkv_gate", 24, 32, None, "xa", (2, 4, 2, 256, 4, 2, 2, 0)),
    ("o", 9, 16, None, "xa", (2, 4, 2, 256, 2, 2, 1, 1)),
    ("o", 24, 32, None, "xa", (2, 4, 2, 256, 2, 2, 2, 1)),
    # cuBLASLt with a fixed algorithm, every m of the band checked. config: the m of the lt_pin row whose algorithm it runs.
    ("qkv_gate", 113, 127, None, "lt_band", 128),
    ("qkv_gate", 240, 255, None, "lt_band", 256),
    ("pooler", 113, 127, None, "lt_band", 128),
    ("pooler", 208, 255, None, "lt_band", 256),
    ("unpooler", 240, 255, None, "lt_band", 256),
    ("o", 248, 255, None, "lt_band", 256),
    # cuBLASLt pins. config: (algo config [ALGO_ID, TILE_ID, STAGES_ID, SPLITK_NUM, REDUCTION_SCHEME, CTA_SWIZZLING, CUSTOM_OPTION,
    # INNER_SHAPE_ID, CLUSTER_SHAPE_ID], layout: 0 = W as given, 1 = the transposed copy wt_<layer>).
    ("qkv_gate", 256, 256, None, "zx", None),  # own GEMM at the pin's tile, every consumer warpgroup busy
    ("qkv_gate", 256, 256, None, "lt_pin", ((66, 124, 35, 1, 0, 1, 0, 0, 2), 0)),
    ("pooler", 128, 128, None, "lt_pin", ((66, 124, 35, 1, 0, 0, 2, 0, 5), 0)),
    ("unpooler", 32, 32, None, "lt_pin", ((66, 13, 35, 1, 0, 0, 1, 0, 3), 1)),
    ("pooler", 33, 48, None, "lt_pin", ((66, 313, 35, 1, 0, 0, 3, 0, 5), 0)),
    ("pooler", 144, 144, None, "lt_pin", ((66, 317, 35, 1, 0, 0, 1, 0, 3), 0)),
    ("qkv_gate", 128, 128, None, "lt_pin", ((66, 104, 35, 1, 0, 0, 0, 0, 2), 0)),
    ("unpooler", 256, 256, None, "lt_pin", ((66, 20, 35, 1, 0, 0, 4, 0, 5), 1)),
    ("pooler", 256, 256, None, "lt_pin", ((66, 18, 35, 1, 0, 0, 0, 0, 2), 1)),
    ("o", 256, 256, None, "lt_pin", ((66, 20, 35, 1, 0, 0, 12, 0, 3), 0)),
    # pkw_xt (config: token tile), the o m128 cuBLASLt pin (config: algo config, layout 0), pkw (config: template tactic
    # (TT, ST, XRG)).
    ("pooler", 16, 16, None, "xt", 16),
    ("pooler", 5, 8, None, "xt", 8),
    ("o", 128, 128, None, "lt_o128", (66, 17, 35, 1, 0, 1, 6, 0, 2)),
    ("qkv_gate", 1, 4, None, "pkw", (8, 8, 1)),
    ("o", 1, 1, None, "pkw", (8, 4, 0)),
    ("pooler", 1, 3, None, "pkw", (8, 8, 0)),
    ("pooler", 4, 8, None, "pkw", (8, 8, 1)),
    ("pooler", 9, 16, None, "pkw", (16, 8, 1)),
    # flashinfer warp split-K GEMM, one compiled instance per row. config: WarpSplitKTactic fields.
    ("qkv_gate", 1, 7, None, "wsk", (16, 8, 256, 6, 1)),
    ("qkv_gate", 8, 8, None, "wsk", (16, 8, 256, 6, 2)),
    ("qkv_gate", 9, 15, None, "wsk", (16, 16, 256, 6, 2)),
    ("qkv_gate", 16, 16, None, "wsk", (32, 16, 256, 6, 2)),
    ("qkv_gate", 17, 32, None, "wsk", (32, 32, 256, 6, 2)),
    ("o", 1, 7, None, "wsk", (16, 8, 128, 4, 1)),
    ("o", 8, 8, None, "wsk", (32, 8, 128, 4, 1)),
    ("o", 9, 15, None, "wsk", (16, 16, 128, 4, 2)),
    ("o", 16, 16, None, "wsk", (32, 16, 128, 4, 2)),
    ("pooler", 1, 8, None, "wsk", (16, 8, 256, 7, 2)),
    ("pooler", 9, 16, None, "wsk", (32, 16, 256, 9, 2)),
    ("pooler", 17, 31, None, "wsk", (32, 32, 256, 6, 2)),
    ("pooler", 32, 32, None, "wsk", (32, 32, 256, 4, 2)),
    ("unpooler", 1, 8, 1024, "wsk", (16, 8, 256, 16, 2)),
    ("unpooler", 9, 16, None, "wsk", (32, 16, 256, 4, 2)),
    # cuBLAS library forms: torch.addmm with a zero bias on W^T (addmm), torch.mm on the transposed copy wt_<layer> (libt).
    ("qkv_gate", 120, 128, None, "addmm", None),
    ("qkv_gate", 248, 263, None, "addmm", None),
    ("qkv_gate", 49, 191, None, "libt", None),
    ("pooler", 49, 191, None, "libt", None),
    ("unpooler", 49, 191, None, "libt", None),
    ("pooler", 240, 271, None, "libt", None),
    ("qkv_gate", 1, M_ANY, None, "general", None),
    ("o", 1, M_ANY, None, "general", None),
    ("pooler", 1, M_ANY, None, "general", None),
    ("unpooler", 1, M_ANY, None, "general", None),
    # Router (FP32 out): rcg (m1, 12-bit hi + lo), rkt (config: K-split count), then rgemv / routertail / rk (the router kernels),
    # k1r, Triton hi + lo GEMM (config: tile config; the m1-16 row goes first), one GEMM on [hi | lo] + add.
    ("router", 1, 1, None, "rcg", None),
    ("router", 17, 128, None, "rkt", 16),  # rkt bands: the largest K-split count S with 4 * ceil(m / 64) * S <= 132 SMs
    ("router", 129, 192, None, "rkt", 11),
    ("router", 193, 256, None, "rkt", 8),
    ("router", 1, 1, None, "rgemv", None),
    ("router", 8, 8, None, "routertail", None),
    ("router", 16, 16, None, "routertail", None),
    ("router", 32, 32, None, "rk", None),
    ("router", 128, 128, None, "rk", None),
    ("router", 256, 256, None, "rk", None),
    ("router", 1, 16, None, "k1r", None),
    ("router", 1, 16, None, "hilo", (16, 32, 256, 256, 4, 1, 1)),
    ("router", 1, 32, None, "hilo", (32, 64, 128, 512, 4, 4, 1)),
    ("router", 128, 128, None, "hilo", (64, 64, 128, 512, 4, 4, 1)),
    ("router", 256, 256, None, "hilo", (64, 64, 128, 1024, 4, 4, 1)),
    ("router", 1, M_ANY, None, "mm_add", None),
    ("router", 1, M_ANY, None, "general", None),
)
M_TABLE = 1 + max(r[2] for r in ROUTES if r[2] < M_ANY)  # every m from here up has the same rows (only the open-ended ones)
def _rows(*routes):
    """The ROUTES rows of these routes, in table order."""
    return [r for r in ROUTES if r[4] in routes]
CAN_DECLINE = frozenset({"qkvbig", "rq128_ring4", "rq128", "rqcl", "rqph", "rqb128", "rqb128_ring4", "rqb32", "smallm2", "olayer", "lt_band", "lt_o128", "lt_pin", "routertail", "zx"})
def _set_ready(state, rows, arg):
    """Marks ROUTES rows ready: state["ready"][(row, m, n)] = arg(row, m) on every m a row covers up to M_TABLE, at the row's n (W's
    row count when None); an m where arg returns None stays unready."""
    for row in rows:
        n = state[row[0]].shape[0] if row[3] is None else row[3]
        for m in range(row[1], min(row[2], M_TABLE) + 1):
            a = arg(row, m)
            if a is not None:
                state["ready"][(row, m, n)] = a
def _resolve_routes(state):
    """(layer, m, n) -> launch chain: the ready ROUTES rows covering m at width n, in table order, up to the first route that
    cannot decline; a general row ends every chain at its m. Shapes without an entry, and every m >= M_TABLE without one at
    M_TABLE, run _general."""
    dispatch = {}
    for layer in dict.fromkeys(r[0] for r in ROUTES):
        rows = [r for r in ROUTES if r[0] == layer]
        for m in range(1, M_TABLE + 1):
            chains, closed = {}, set()
            for row in rows:
                if not row[1] <= m <= row[2]:
                    continue
                if row[4] == "general":
                    break
                n = state[layer].shape[0] if row[3] is None else row[3]
                arg = None if n in closed else state["ready"].get((row, m, n))
                if arg is not None:
                    chains.setdefault(n, []).append((ROUTE_LAUNCH[row[4]], arg))
                    if row[4] not in CAN_DECLINE:
                        closed.add(n)
            dispatch.update({(layer, m, n): tuple(chain) for n, chain in chains.items()})
    return dispatch
def _note_decline(layer, m, n, route):
    """A route that passed its prepare check declined at launch (never expected after prepare): one stderr line, shapes only; the
    next route serves the call."""
    print(f"{route} declined at launch for {layer} m{m} n{n}; the next route serves it", file=sys.stderr)
def _general(x, layer, n, state):
    """SGLang's own call for this shape (any n, any x): the route for shapes no checked kernel serves."""
    if layer != "router":
        return _bf16_gemm_dispatch_impl(x, state[layer][:n], None)
    if x.shape[0] <= 8:
        return F.linear(x.float(), state["router"][:n])
    acc = torch.mm(x, state["router_hi"][:n].t(), out_dtype=torch.float32)
    acc += torch.mm(x, state["router_lo"][:n].t(), out_dtype=torch.float32)
    return acc
# ==== Shared CUDA headers ====
# Shared CUDA text, spliced into each module that holds it (the module texts are unchanged by the splice).
MODULE_PRELUDE = r"""#include <ATen/core/Tensor.h>
#include <cuda.h>
#include <cuda_runtime.h>
namespace torch { using at::Tensor; constexpr auto kInt32 = at::kInt; }
"""  # the load_inline modules built with no_implicit_headers
DEVICE_COMMON = r"""__device__ __forceinline__ void mma(float c[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                    unsigned b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
"""  # mma.sync m16n8k16 BF16 -> FP32 (k1r, pkw)
DEVICE_PRMT = r"""__device__ __forceinline__ unsigned prmt(unsigned a, unsigned b, unsigned s) {
  unsigned d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d;
}
"""  # pkw, xa, rq, smallm2, the cgemv / sk2 / rk module
DEVICE_WAIT_CL = r"""// bounded wait on phase 0 of a barrier the cluster peers complete (st.async complete_tx is a .release at .cluster scope, so the
// wait acquires at .cluster scope); traps if the phase has not completed after 2^24 polls
__device__ __forceinline__ void wait_cl(unsigned b) {
  unsigned ok = 0;
  for (int it = 0; it < (1 << 24) && !ok; it++)
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(b) : "memory");
  if (!ok) asm volatile("trap;");
}
"""  # rq, qkvbig, routertail
MBAR_INIT = r"""__device__ __forceinline__ void mbar_init(unsigned b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(c) : "memory"); }
"""  # xa, qkvbig, routertail
MBAR_ARRIVE = r"""__device__ __forceinline__ void mbar_arrive(unsigned b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(b) : "memory"); }
"""  # xa, rq
MBAR_EXPECT = r"""__device__ __forceinline__ void mbar_expect(unsigned b, unsigned n) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(n) : "memory");
}
"""  # xa, rq, qkvbig, routertail
DEVICE_WGMMA128 = r"""__device__ __forceinline__ void wgmma128(float* a, uint64_t da, uint64_t db) {  // a += A (64 x 16) . B^T (16 x 128), FP32, SS form
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;"
               : "+f"(a[0]), "+f"(a[1]), "+f"(a[2]), "+f"(a[3]), "+f"(a[4]), "+f"(a[5]), "+f"(a[6]), "+f"(a[7]), "+f"(a[8]), "+f"(a[9]), "+f"(a[10]), "+f"(a[11]), "+f"(a[12]), "+f"(a[13]), "+f"(a[14]), "+f"(a[15]), "+f"(a[16]), "+f"(a[17]), "+f"(a[18]), "+f"(a[19]), "+f"(a[20]), "+f"(a[21]), "+f"(a[22]), "+f"(a[23]), "+f"(a[24]), "+f"(a[25]), "+f"(a[26]), "+f"(a[27]), "+f"(a[28]), "+f"(a[29]), "+f"(a[30]), "+f"(a[31]), "+f"(a[32]), "+f"(a[33]), "+f"(a[34]), "+f"(a[35]), "+f"(a[36]), "+f"(a[37]), "+f"(a[38]), "+f"(a[39]), "+f"(a[40]), "+f"(a[41]), "+f"(a[42]), "+f"(a[43]), "+f"(a[44]), "+f"(a[45]), "+f"(a[46]), "+f"(a[47]), "+f"(a[48]), "+f"(a[49]), "+f"(a[50]), "+f"(a[51]), "+f"(a[52]), "+f"(a[53]), "+f"(a[54]), "+f"(a[55]), "+f"(a[56]), "+f"(a[57]), "+f"(a[58]), "+f"(a[59]), "+f"(a[60]), "+f"(a[61]), "+f"(a[62]), "+f"(a[63])
               : "l"(da), "l"(db));
}
"""  # qkvbig, olayer
GEMV12_ESC_DELTA = r"""// escape correction from the stored original BF16 weight t: its 12-bit decode keeps the sign and low byte and clamps the
// exponent into [base, base + 7]; the exact difference (checked in prepare) is formed here in FP32
__device__ __forceinline__ float esc_delta(uint32_t t, uint32_t bq) {
  const uint32_t hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;
  const uint32_t dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);
  return __uint_as_float(t << 16) - __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);
}
"""  # window 12-bit escape correction (cgemv_sk2_rk, cgm1, cgm8)
GEMV12_HIB = r"""__device__ __forceinline__ uint32_t cg_hib(uint32_t c, uint32_t base4) {
  return ((c & 0x07070707u) + base4) | ((c << 4) & 0x80808080u);
}
"""  # window 12-bit code nibbles -> BF16 hi bytes (cgemv, cgm1 at K 4096, cgm8)
GEMV12_HIB7 = r"""__device__ __forceinline__ uint32_t cg_hib7(uint32_t c, uint32_t base4) {
  return (c & 0x87878787u) + base4;
}
__device__ __forceinline__ uint32_t cg_rot4(uint32_t c) {
  uint32_t r;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(r) : "r"(c));
  return r;
}
"""  # code words with the sign in bit 7 -> BF16 hi bytes in two operations (cgm1 at K 8192)
TMAP_HOST = r"""#include <cudaTypedefs.h>
// cuTensorMapEncodeTiled through the runtime's driver entry point (looked up once per module), with the options every map here
// uses: no interleave, 128B swizzle, 256B L2 promotion, out-of-box elements read as zero. dims / box innermost first, strides in
// bytes for dims 1 ..; returns the CUresult (0 = success), or -20 when the entry point is missing.
static int tmap_encode(CUtensorMap* tm, CUtensorMapDataType dt, int rank, const void* ptr, const cuuint64_t* dims,
                       const cuuint64_t* strides, const cuuint32_t* box) {
  static PFN_cuTensorMapEncodeTiled_v12000 enc = nullptr;
  if (!enc) {
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&enc, 12000, cudaEnableDefault, &q) != cudaSuccess || !enc) {
      cudaGetLastError();
      enc = nullptr;
      return -20;
    }
  }
  const cuuint32_t es[3] = {1, 1, 1};
  return (int)enc(tm, dt, (cuuint32_t)rank, const_cast<void*>(ptr), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                  CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
"""  # the one tensor-map encoder (xa, pkw_xt, rq, olayer, cgemv_sk2_rk, rkt)
TMAP_BF16_2D = r"""// 2-D BF16 map of a row-major [outer][inner] tensor, box {64, box_outer} (128-byte rows)
static int tmap_bf16_2d(CUtensorMap* tm, const void* ptr, uint64_t inner, uint64_t outer, uint32_t box_outer) {
  const cuuint64_t dims[2] = {inner, outer}, strides[1] = {inner * 2};
  const cuuint32_t box[2] = {64, box_outer};
  return tmap_encode(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, dims, strides, box);
}
"""  # x / W / out maps of xa, pkw_xt, rq, rk (after TMAP_HOST)
# ==== S1 qkv_gate (and the engines it shares): m1 cgm1 / cgemv, m2-4 pkw, m5-7 wsk, m8-32 xa, m128 qkvbig / rq, cuBLAS rows ====
# CGM1: m1 GEMV on the 12-bit weights using tensor-core MMA (the cgm1 rows of ROUTES; CGM8 = its m8 form).
CGM1_ESEL = ((0, 0), (0, 1), (1, 0), (1, 1), (0, 8), (0, 9), (1, 8), (1, 9))
CGM1_SRC = MODULE_PRELUDE + r"""

#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
""" + GEMV12_ESC_DELTA + r"""// ============================================================================ cgm1 (m = 1, K = 8192): 12-bit GEMV on mma.sync
// The window 12-bit pack in mma A-fragment order (_cgm1_place): a block holds 2 weight rows as A rows g and g + 8, x is the B
// operand, and only the diagonal C[g][g], C[g + 8][g] is kept. Each warp loads its whole weight slice and x before the first
// mma. Exponents outside the window are corrected exactly by the escape warp from a per-CTA table (entry 0 = count;
// ((row << 16) | k, original bits)); fixed-order reductions (deterministic).
""" + GEMV12_HIB + GEMV12_HIB7 + r"""
template <int K>
__global__ void __launch_bounds__(256 + 32, 1) cgm_kernel(const uint4* __restrict__ P, const __nv_bfloat16* __restrict__ x,
    const int2* __restrict__ etab, int pmax, __nv_bfloat16* __restrict__ out, uint32_t base4) {
  constexpr int NTH = 256, ROWS = 2, NWARP = NTH / 32, BPW = K / 128 / NWARP, CH = BPW / 2 + BPW / 4;
  static_assert(BPW % 4 == 0 && BPW >= 4, "cgm: K / 128 / warps must be a multiple of 4");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = blockIdx.x * ROWS;
  __shared__ float red[ROWS][NWARP + 1];
  if (warp == NWARP) {   // escape warp: lane i takes entries 1 + i, 33 + i, ... (entry 0 = count)
    const int2* tb = etab + (size_t)blockIdx.x * pmax;
    int2 mine = make_int2(0, 0);
    if (lane < pmax) mine = __ldg(&tb[lane]);
    const int cnt = __shfl_sync(0xffffffffu, mine.x, 0);
    float ec[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) ec[r] = 0.f;
    for (int i0 = 0; i0 <= cnt; i0 += 32) {
      const int i = i0 + lane;
      int2 en = mine;
      if (i0 > 0) en = (i <= cnt) ? __ldg(&tb[i]) : make_int2(0, 0);
      if (i >= 1 && i <= cnt) {
        const float c = __bfloat162float(x[en.x & 0xFFFF]) * esc_delta((uint32_t)en.y, base4 & 0xFFu);
        const int rl = en.x >> 16;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) ec[r] += (rl == r) ? c : 0.f;
      }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      float v = ec[r];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[r][NWARP] = v;
    }
    asm volatile("bar.arrive 0, %0;" :: "n"(256 + 32) : "memory");  // arrive, no wait
    return;
  } else {
    const int g = lane >> 2, t = lane & 3;
    const uint4* pp = P + ((size_t)(blockIdx.x * NWARP + warp) * CH) * 32 + lane;
    uint4 wv[CH];
#pragma unroll
    for (int q = 0; q < CH; ++q) wv[q] = __ldg(pp + 32 * q);
    uint32_t xb[BPW][2];
#pragma unroll
    for (int bb = 0; bb < BPW; ++bb) {
      const __nv_bfloat16* xp = x + (warp * BPW + bb) * 128 + g * 16 + 2 * t;
      xb[bb][0] = __ldg(reinterpret_cast<const uint32_t*>(xp));
      xb[bb][1] = __ldg(reinterpret_cast<const uint32_t*>(xp + 8));
    }
    float A[2][4] = {};  // two accumulator sets: even / odd k steps
#pragma unroll
    for (int bb = 0; bb < BPW; ++bb) {
      const uint4 lq = wv[bb / 2], cq = wv[BPW / 2 + bb / 4];
      const uint32_t lowA = (bb & 1) ? lq.z : lq.x, lowB = (bb & 1) ? lq.w : lq.y;
      const uint32_t cw = (bb & 3) == 0 ? cq.x : (bb & 3) == 1 ? cq.y : (bb & 3) == 2 ? cq.z : cq.w;
      const uint32_t ha = K >= 4096 ? cg_hib7(cw, base4) : cg_hib(cw & 0x0F0F0F0Fu, base4);
      const uint32_t hb = K >= 4096 ? cg_hib7(cg_rot4(cw), base4) : cg_hib((cw >> 4) & 0x0F0F0F0Fu, base4);
      const uint32_t a0 = __byte_perm(lowA, ha, 0x5140), a1 = __byte_perm(lowA, ha, 0x7362);
      const uint32_t a2 = __byte_perm(lowB, hb, 0x5140), a3 = __byte_perm(lowB, hb, 0x7362);
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(A[bb & 1][0]), "+f"(A[bb & 1][1]), "+f"(A[bb & 1][2]), "+f"(A[bb & 1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(xb[bb][0]), "r"(xb[bb][1]));
    }
    const float c0 = A[0][0] + A[1][0], c1 = A[0][1] + A[1][1], c2 = A[0][2] + A[1][2], c3 = A[0][3] + A[1][3];
    const bool diag = (t == (g >> 1));   // lane holds C[g][2t], C[g][2t+1]: diagonal n == g at c0 (g even) / c1 (g odd)
    float v0 = diag ? ((g & 1) ? c1 : c0) : 0.f, v1 = diag ? ((g & 1) ? c3 : c2) : 0.f;
    // only the diagonal lanes {0, 4, 9, 13, 18, 22, 27, 31} hold values, a coset of three xor masks: three shuffles reach lane 0
    v0 += __shfl_xor_sync(0xffffffffu, v0, 4); v1 += __shfl_xor_sync(0xffffffffu, v1, 4);
    v0 += __shfl_xor_sync(0xffffffffu, v0, 9); v1 += __shfl_xor_sync(0xffffffffu, v1, 9);
    v0 += __shfl_xor_sync(0xffffffffu, v0, 18); v1 += __shfl_xor_sync(0xffffffffu, v1, 18);
    if (lane == 0) { red[0][warp] = v0; red[1][warp] = v1; }
  }
  asm volatile("bar.sync 0, %0;" :: "n"(256 + 32) : "memory");  // the escape warp's arrive counts here
  if (tid < ROWS) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q <= NWARP; ++q) v += red[tid][q];
    out[r0 + tid] = __float2bfloat16_rn(v);
  }
}
// launcher
void cgm1_run(at::Tensor P, at::Tensor x, at::Tensor etab, int64_t pmax, at::Tensor out, int64_t base4) {
  const int N = out.size(1);
  TORCH_CHECK(x.size(1) == 8192 || x.size(1) == 4096, "cgm1: K = 8192 or 4096");
  auto st = at::cuda::getCurrentCUDAStream();
  auto pp = reinterpret_cast<const uint4*>(P.data_ptr());
  auto xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto tp = reinterpret_cast<const int2*>(etab.data_ptr<int>());
  auto op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  if (x.size(1) == 8192) cgm_kernel<8192><<<N / 2, 256 + 32, 0, st>>>(pp, xp, tp, (int)pmax, op, (uint32_t)base4);
  else cgm_kernel<4096><<<N / 2, 256 + 32, 0, st>>>(pp, xp, tp, (int)pmax, op, (uint32_t)base4);
}
"""
CGM1_CPP = r"""#include <torch/extension.h>
void cgm1_run(at::Tensor P, at::Tensor x, at::Tensor etab, int64_t pmax, at::Tensor out, int64_t base4);"""
def _li_cgm1():
    """Compiles the cgm1 module."""
    return load_inline("cgm1_" + hashlib.sha1((CGM1_CPP + CGM1_SRC).encode()).hexdigest()[:12], cpp_sources=CGM1_CPP, cuda_sources=CGM1_SRC, functions=['cgm1_run'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True)
def _cgm1_place(p, q, s, g, t, rsel, koff, nb):
    """cgm_kernel's layout (2 rows per block): A row g of block p is weight row 2 p, row g + 8 is 2 p + 1 (rsel); A column kk of
    k step s of warp q meets x[(q * nb + s) * 128 + 16 g + kk], kk = 2 t + koff (only the diagonal C[g][g], C[g + 8][g] is kept)."""
    return 2 * p + rsel, (q * nb + s) * 128 + 16 * g + 2 * t + koff
def _run_cgm1(mod, x, pk):
    """cgm1 on pack pk = (fragments, escape table, pmax, base4, n): x [1, K] -> BF16 [1, n]."""
    P, tab, pmax, base4, n = pk
    out = torch.empty((1, n), dtype=torch.bfloat16, device=x.device)
    mod.cgm1_run(P, x, tab, pmax, out, base4)
    return out
def launch_cgm1(x, n, state, arg):
    """cgm1 on its row's pack: arg = (module, pack)."""
    return _run_cgm1(arg[0], x.contiguous(), arg[1])
# CG3: pooler m1 GEMV on the 11-bit weight code using tensor-core MMA (the cg3 rows of ROUTES).
CG3_SRC = MODULE_PRELUDE + r"""

#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
// cg3 (pooler m = 1, K = 8192): GEMV on an 11-bit weight code on mma.sync, in cgm1's A-fragment order. Low byte plane + 3-bit codes (sign,
// exponent offset in a 4-value window) read through a PRMT table; four 8-element blocks share three code words (nibble bits 0-2 =
// blocks 0-2, the three nibble top bits = block 3). A weight outside the window is the placeholder D in the stream; its original
// BF16 value t sits in a per-CTA table of fixed slots (lanes 0-15 row 0, lanes 16-31 row 1, padding t = D) and the escape warp adds
// x[k] * (t - D) in FP32. Fixed-order reductions (deterministic).
template <int SL>
__global__ void __launch_bounds__(288, 1) cg3_kernel(const uint8_t* __restrict__ P, const __nv_bfloat16* __restrict__ x,
    const uint4* __restrict__ etab, __nv_bfloat16* __restrict__ out, uint32_t base4) {
  constexpr int NWARP = 8, BPW = 8, LV = 4, CHUNK = 2816;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = blockIdx.x * 2;
  __shared__ float red[2][NWARP + 1];
  if (warp == NWARP) {
    const uint4* tb = etab + (size_t)blockIdx.x * (8 * SL);
    const uint4 v0 = __ldg(tb + lane), v1 = __ldg(tb + 32 + lane);
    uint32_t ew[SL];
    if constexpr (SL == 10) {  // 10 slots: two uint4 + one uint2 per lane
      const uint2 v2 = __ldg(reinterpret_cast<const uint2*>(tb + 64) + lane);
      const uint32_t e10[10] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2.x, v2.y};
#pragma unroll
      for (int j = 0; j < 10; ++j) ew[j] = e10[j];
    } else {  // 12 slots: three uint4 per lane
      static_assert(SL == 12, "cg3: 10 or 12 escape slots per lane");
      const uint4 v2 = __ldg(tb + 64 + lane);
      const uint32_t e12[12] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2.x, v2.y, v2.z, v2.w};
#pragma unroll
      for (int j = 0; j < 12; ++j) ew[j] = e12[j];
    }
    __nv_bfloat16 xe[SL];
#pragma unroll
    for (int j = 0; j < SL; ++j) xe[j] = __ldg(x + (ew[j] >> 16));
    const float D = __uint_as_float((base4 & 0xFFu) << 24);
    float e = 0.f;
#pragma unroll
    for (int j = 0; j < SL; ++j) e = fmaf(__bfloat162float(xe[j]), __uint_as_float(ew[j] << 16) - D, e);
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
    if ((lane & 15) == 0) red[lane >> 4][NWARP] = e;
    asm volatile("bar.arrive 0, %0;" :: "n"(288) : "memory");  // arrive, no wait
    return;
  } else {
    const int g = lane >> 2, t = lane & 3;
    const uint8_t* base = P + (size_t)(blockIdx.x * NWARP + warp) * CHUNK;
    uint4 wv[LV + 1];
#pragma unroll
    for (int q = 0; q <= LV; ++q) wv[q] = __ldg(reinterpret_cast<const uint4*>(base + 512 * q + 16 * lane));
    const uint2 wt = __ldg(reinterpret_cast<const uint2*>(base + (LV + 1) * 512 + 8 * lane));
    uint32_t xb[BPW][2];
#pragma unroll
    for (int bb = 0; bb < BPW; ++bb) {
      const __nv_bfloat16* xp = x + (warp * BPW + bb) * 128 + g * 16 + 2 * t;
      xb[bb][0] = __ldg(reinterpret_cast<const uint32_t*>(xp));
      xb[bb][1] = __ldg(reinterpret_cast<const uint32_t*>(xp + 8));
    }
    const uint32_t lutA = base4 + 0x03020100u, lutB = lutA | 0x80808080u;
    const uint32_t cw[2][3] = {{wv[LV].x, wv[LV].y, wv[LV].z}, {wv[LV].w, wt.x, wt.y}};
    float A[2][4] = {};  // two accumulator sets: even / odd b
#pragma unroll
    for (int gg = 0; gg < 2; ++gg) {
      const uint32_t w0 = cw[gg][0], w1 = cw[gg][1], w2 = cw[gg][2];
      const uint32_t s[4] = {w0 & 0x77777777u, w1 & 0x77777777u, w2 & 0x77777777u,
                             ((w0 >> 3) & 0x11111111u) | ((w1 >> 2) & 0x22222222u) | ((w2 >> 1) & 0x44444444u)};
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const int bb = 4 * gg + b;
        const uint4 lq = wv[bb / 2];
        const uint32_t lowA = (bb & 1) ? lq.z : lq.x, lowB = (bb & 1) ? lq.w : lq.y;
        const uint32_t ha = __byte_perm(lutA, lutB, s[b] & 0xFFFFu), hb = __byte_perm(lutA, lutB, s[b] >> 16);
        const uint32_t a0 = __byte_perm(lowA, ha, 0x5140), a1 = __byte_perm(lowA, ha, 0x7362);
        const uint32_t a2 = __byte_perm(lowB, hb, 0x5140), a3 = __byte_perm(lowB, hb, 0x7362);
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(A[b & 1][0]), "+f"(A[b & 1][1]), "+f"(A[b & 1][2]), "+f"(A[b & 1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(xb[bb][0]), "r"(xb[bb][1]));
      }
    }
    const float c0 = A[0][0] + A[1][0], c1 = A[0][1] + A[1][1], c2 = A[0][2] + A[1][2], c3 = A[0][3] + A[1][3];
    const bool diag = (t == (g >> 1));
    float v0 = diag ? ((g & 1) ? c1 : c0) : 0.f, v1 = diag ? ((g & 1) ? c3 : c2) : 0.f;
    // only the diagonal lanes {0, 4, 9, 13, 18, 22, 27, 31} hold values, a coset of three xor masks: three shuffles reach lane 0
    v0 += __shfl_xor_sync(0xffffffffu, v0, 4); v1 += __shfl_xor_sync(0xffffffffu, v1, 4);
    v0 += __shfl_xor_sync(0xffffffffu, v0, 9); v1 += __shfl_xor_sync(0xffffffffu, v1, 9);
    v0 += __shfl_xor_sync(0xffffffffu, v0, 18); v1 += __shfl_xor_sync(0xffffffffu, v1, 18);
    if (lane == 0) { red[0][warp] = v0; red[1][warp] = v1; }
  }
  asm volatile("bar.sync 0, %0;" :: "n"(288) : "memory");  // the escape warp's arrive counts here
  if (tid < 2) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q <= NWARP; ++q) v += red[tid][q];
    out[r0 + tid] = __float2bfloat16_rn(v);
  }
}
void cg3_run(at::Tensor P, at::Tensor x, at::Tensor etab, at::Tensor out, int64_t base4) {
  if (etab.numel() == out.size(1) / 2 * 384) {  // 12 slots per lane
    cg3_kernel<12><<<out.size(1) / 2, 288, 0, at::cuda::getCurrentCUDAStream()>>>(reinterpret_cast<const uint8_t*>(P.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const uint4*>(etab.data_ptr<int>()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (uint32_t)base4);
    return;
  }
  cg3_kernel<10><<<out.size(1) / 2, 288, 0, at::cuda::getCurrentCUDAStream()>>>(reinterpret_cast<const uint8_t*>(P.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const uint4*>(etab.data_ptr<int>()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (uint32_t)base4);
}
"""
CG3_CPP = r"""#include <torch/extension.h>
void cg3_run(at::Tensor P, at::Tensor x, at::Tensor etab, at::Tensor out, int64_t base4);"""
def _li_cg3():
    """Compiles the cg3 module."""
    return load_inline("cg3_" + hashlib.sha1((CG3_CPP + CG3_SRC).encode()).hexdigest()[:12], cpp_sources=CG3_CPP, cuda_sources=CG3_SRC, functions=['cg3_run'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True)
def _run_cg3(mod, x, pk):
    """cg3 on pack pk: x [1, K] -> BF16 [1, n]."""
    out = torch.empty((1, pk[3]), dtype=torch.bfloat16, device=x.device)
    mod.cg3_run(pk[0], x, pk[1], out, pk[2])
    return out
def launch_cg3(x, n, state, arg):
    """cg3 on its row's pack: arg = (module, pack)."""
    return _run_cg3(arg[0], x.contiguous(), arg[1])
def prepare_cg3(state):
    """cg3 (pooler m1): per ROUTES row, pack W, prove the pack decodes to W's bits, then check the kernel on a random x and
    one-hot x (at column 5 and at the first escaped column) against 64 W[:, column], and 3 repeats bitwise equal. A row that passes
    is ready with (module, pack); otherwise the shape takes its next ROUTES row."""
    with _route_attempt("cg3"):
        state["mod"]["cg3"] = _li_cg3()
    mod = state["mod"].get("cg3")
    if mod is None:
        return
    for row in _rows("cg3"):
        layer, m = row[0], row[1]
        with _route_attempt("cg3"):
            w = state[layer].contiguous()
            pk = _cg3_pack(w)
            pk = _cg3_pack(w, 12) if pk is None else pk  # a row past 160 escapes: the 12-slot instance
            if pk is None:
                print(f"route cg3 not used at {layer} m{m}: a row is past the escape slots", file=sys.stderr)
                continue
            if not check_round_trip(("cg3", layer, m), lambda: torch.equal(_cg3_decode(pk, w.shape[1]), _bf16_bits(w))):
                continue
            x = torch.randn((m, w.shape[1]), device=w.device).to(torch.bfloat16)
            y = _run_cg3(mod, x, pk)
            pairs, ok = [(x, y)], _rel_err(y.double(), x.double() @ w.double().T) < 5e-3
            for col in dict.fromkeys((5, pk[4])):
                one = torch.zeros_like(x)
                one[0, col] = 64.0
                pairs.append((one, _run_cg3(mod, one, pk)))
                rp = 64.0 * w[:, col].double()
                ok = ok and float((pairs[-1][1][0].double() - rp).abs().max() / rp.abs().max().clamp(min=1e-30)) < 1e-3
            rep = all(torch.equal(_run_cg3(mod, x, pk), y) for _ in range(3))
            if _chk(("cg3", layer, m), ok and rep, pairs, w, layer):
                state["ready"][(row, m, w.shape[0])] = (mod, pk)
def prepare_gemv12(state, route):
    """cgm1 (qkv_gate / pooler m1) or cgm8 (unpooler m8, its first UNPOOLER_SLICE rows): per ROUTES row, pack W, prove the pack
    decodes back to W, then check the kernel on a random x, on one-hot x (64 at column 5, and at the first escaped columns of
    block 0) against 64 W[:, column], and 3 repeats bitwise equal. A row that passes is ready with (module, pack)."""
    build, run, m_x, rpb = GEMV12[route][:4]
    with _route_attempt(route):
        state["mod"][route] = build()
    mod = state["mod"].get(route)
    if mod is None:
        return
    for row in _rows(route):
        layer, m = row[0], row[1]
        with _route_attempt(route):
            w = state[layer][:_out_rows(layer, m, state[layer])].contiguous()
            cg = cg_compress(w, rpb)
            if cg is None:
                continue
            pk = (_gemv12_pack(w, route), cg["tab"], cg["pmax"], cg["base4"], w.shape[0])
            if not check_round_trip((route, layer, m), lambda: _gemv12_round_trip(w, pk, route)):
                continue
            x = torch.randn((m_x, w.shape[1]), device=w.device).to(torch.bfloat16)
            y = run(mod, x, pk)
            pairs, ok = [(x, y)], _rel_err(y.double(), x.double() @ w.double().T) < 5e-3
            esc = [int(cg["tab"][0, 1 + i, 0]) & 0xFFFF for i in range(min(m_x, int(cg["tab"][0, 0, 0])))]
            for cols in dict.fromkeys((tuple((esc + [5] * m_x)[:m_x]), (5,) * m_x)):  # the second only when it differs
                one = torch.zeros_like(x)
                for tk, c in enumerate(cols):
                    one[tk, c] = 64.0
                pairs.append((one, run(mod, one, pk)))
                rp = 64.0 * w[:, list(cols)].double().T
                ok = ok and float((pairs[-1][1].double() - rp).abs().max() / rp.abs().max().clamp(min=1e-30)) < 1e-3
            rep = all(torch.equal(run(mod, x, pk), y) for _ in range(3))
            if _chk((route, layer, m), ok and rep, pairs, w, layer):
                state["ready"][(row, m, w.shape[0])] = (mod, pk)
    torch.cuda.synchronize()
# cgemv_kernel: m = 1 GEMV on the 12-bit weights (0.75 of the BF16 bytes); every weight load of a thread is issued
# before its first FMA, and a separate escape warp applies the escape list. sk2_kernel: tensor-core GEMM at o m32, K split
# across the warps of a CTA.
CGEMV_CUDA = r"""// ============================================================================ cgemv (m = 1): 12-bit compressed GEMV
// Lossless planes, row-major: L [N][K] low bytes, C [N][K/2] 4-bit codes (sign | exponent offset from base), byte j of
// each 4-byte group g holding codes 8g + j and 8g + j + 4. Exponents outside the 8-value window decode wrong and are
// corrected exactly by a dedicated escape warp from a per-CTA table (entry 0 = count; ((row << 16) | k, delta bits)).
// Every weight and x load is issued before the first FMA; fixed-order reductions (deterministic).
""" + GEMV12_HIB + r"""
// Barrier pair: the escape warp bar.arrive + exit, the compute warps bar.sync, one barrier site per warp.
template <int NTH, int K>
__global__ void __launch_bounds__(NTH + 32) cgemv_kernel(const uint8_t* __restrict__ L, const uint8_t* __restrict__ C,
    const __nv_bfloat16* __restrict__ x, const int2* __restrict__ etab, int pmax,
    __nv_bfloat16* __restrict__ out, uint32_t base4) {
  constexpr int ROWS = 2;
  constexpr int PER = K / (16 * NTH);
  constexpr int NWARP = NTH / 32;
  static_assert(PER >= 1, "cgemv: K >= 16 NTH");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = blockIdx.x * ROWS;
  __shared__ float red[ROWS][NWARP + 1];
  if (warp == NWARP) {   // escape warp: lane i takes entries 1 + i, 33 + i, ... (entry 0 = count); x[k] * delta per row
    const int2* tb = etab + (size_t)blockIdx.x * pmax;
    int2 mine = make_int2(0, 0);
    if (lane < pmax) mine = __ldg(&tb[lane]);
    const int cnt = __shfl_sync(0xffffffffu, mine.x, 0);
    if (cnt == 0) {   // no escapes in this CTA: nothing to reduce
      if (lane == 0) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) red[r][NWARP] = 0.f;
      }
    } else {
      float ec[ROWS];
  #pragma unroll
      for (int r = 0; r < ROWS; ++r) ec[r] = 0.f;
      for (int i0 = 0; i0 <= cnt; i0 += 32) {
        const int i = i0 + lane;
        int2 en = mine;
        if (i0 > 0) en = (i <= cnt) ? __ldg(&tb[i]) : make_int2(0, 0);
        if (i >= 1 && i <= cnt) {
          const float c = __bfloat162float(x[en.x & 0xFFFF]) * esc_delta((uint32_t)en.y, base4 & 0xFFu);
          const int rl = en.x >> 16;
  #pragma unroll
          for (int r = 0; r < ROWS; ++r) ec[r] += (rl == r) ? c : 0.f;
        }
      }
  #pragma unroll
      for (int r = 0; r < ROWS; ++r) {
        float v = ec[r];
  #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) red[r][NWARP] = v;
      }
    }
    asm volatile("bar.arrive 0, %0;" :: "n"(NTH + 32) : "memory");  // arrive, no wait
    return;
  }
  uint4 lw[ROWS][PER]; uint2 cw[ROWS][PER]; uint4 xv[PER][2];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const size_t e0 = (size_t)(r0 + r) * K + (size_t)j * 16 * NTH + 16 * tid;
      lw[r][j] = __ldg(reinterpret_cast<const uint4*>(L + e0));
      cw[r][j] = __ldg(reinterpret_cast<const uint2*>(C + e0 / 2));
    }
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const __nv_bfloat16* xp = x + j * 16 * NTH + 16 * tid;
    xv[j][0] = __ldg(reinterpret_cast<const uint4*>(xp));
    xv[j][1] = __ldg(reinterpret_cast<const uint4*>(xp + 8));
  }
  float acc[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    float xf[16];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv[j][h]);
#pragma unroll
      for (int e = 0; e < 4; ++e) { xf[8 * h + 2 * e] = __uint_as_float(xw[e] << 16); xf[8 * h + 2 * e + 1] = __uint_as_float(xw[e] & 0xFFFF0000u); }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const uint32_t lws[4] = {lw[r][j].x, lw[r][j].y, lw[r][j].z, lw[r][j].w};
      const uint32_t cws[2] = {cw[r][j].x, cw[r][j].y};
      float v = acc[r];
#pragma unroll
      for (int g = 0; g < 2; ++g) {           // 8-element groups: low bytes lws[2g], lws[2g+1]; codes cws[g]
        const uint32_t ha = cg_hib(cws[g] & 0x0F0F0F0Fu, base4);         // hi bytes of elements 0..3
        const uint32_t hb = cg_hib((cws[g] >> 4) & 0x0F0F0F0Fu, base4);  // hi bytes of elements 4..7
        const uint32_t la = lws[2 * g], lb = lws[2 * g + 1];
        const uint32_t p01 = __byte_perm(la, ha, 0x5140), p23 = __byte_perm(la, ha, 0x7362);
        const uint32_t p45 = __byte_perm(lb, hb, 0x5140), p67 = __byte_perm(lb, hb, 0x7362);
        const float* xg = xf + 8 * g;
        v = fmaf(__uint_as_float(p01 << 16), xg[0], v); v = fmaf(__uint_as_float(p01 & 0xFFFF0000u), xg[1], v);
        v = fmaf(__uint_as_float(p23 << 16), xg[2], v); v = fmaf(__uint_as_float(p23 & 0xFFFF0000u), xg[3], v);
        v = fmaf(__uint_as_float(p45 << 16), xg[4], v); v = fmaf(__uint_as_float(p45 & 0xFFFF0000u), xg[5], v);
        v = fmaf(__uint_as_float(p67 << 16), xg[6], v); v = fmaf(__uint_as_float(p67 & 0xFFFF0000u), xg[7], v);
      }
      acc[r] = v;
    }
  }
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    float v = acc[r];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[r][warp] = v;
  }
  asm volatile("bar.sync 0, %0;" :: "n"(NTH + 32) : "memory");  // the escape warp's arrive counts here
  if (tid < ROWS) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q <= NWARP; ++q) v += red[tid][q];
    out[r0 + tid] = __float2bfloat16_rn(v);
  }
}

// cgemv_sb_kernel<NTH, K, SB>: cgemv_kernel with SB of its 2-row blocks per CTA (N / (2 SB) CTAs, SB NTH + 32 threads): compute
// thread s NTH + t runs cgemv_kernel's thread t of block s with the same loads, order, warp reduction and final sum; the last warp
// applies the CTA's escapes from a per-CTA table (2 SB rows, entry 0 = count <= 31) in one round trip, in cgemv_kernel's lane order.
template <int NTH, int K, int SB>
__global__ void __launch_bounds__(SB * NTH + 32) cgemv_sb_kernel(const uint8_t* __restrict__ L, const uint8_t* __restrict__ C,
    const __nv_bfloat16* __restrict__ x, const int2* __restrict__ etab, int pmax,
    __nv_bfloat16* __restrict__ out, uint32_t base4) {
  constexpr int ROWS = 2, RB = ROWS * SB;
  constexpr int PER = K / (16 * NTH);
  constexpr int NWARP = NTH / 32;
  static_assert(PER >= 1 && RB <= 32, "cgemv_sb: K >= 16 NTH, <= 32 rows");
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  __shared__ float red[RB][NWARP];
  __shared__ float esc[RB];
  if (warp == SB * NWARP) {
    const int2* tb = etab + (size_t)blockIdx.x * pmax;
    const int2 en = lane < pmax ? __ldg(&tb[lane]) : make_int2(0, 0);
    const int cnt = __shfl_sync(0xffffffffu, en.x, 0);
    if (lane < RB) esc[lane] = 0.f;
    __syncwarp();
    if (cnt != 0) {   // lane i holds entry i (entry 0 = count); entries sorted by row, so a row's entries sit on adjacent lanes
      const bool live = lane >= 1 && lane <= cnt;
      const int rl = live ? en.x >> 16 : -1;
      const float c = live ? __bfloat162float(x[en.x & 0xFFFF]) * esc_delta((uint32_t)en.y, base4 & 0xFFu) : 0.f;
      const unsigned same = __match_any_sync(0xffffffffu, rl);
      const unsigned blk = __match_any_sync(0xffffffffu, rl >> 1);   // cgemv_kernel's 2-row block of the entry
      const int n = __popc(same);
      const float nxt = __shfl_down_sync(0xffffffffu, c, 1);
      const bool first = live && __ffs(same) - 1 == lane;
      if (first && n <= 2) esc[rl] = n == 2 ? c + nxt : c;
      unsigned big = __ballot_sync(0xffffffffu, first && n > 2);
      while (big) {   // cgemv_kernel's escape lane q holds its block's entry q: rebuild those slots, same xor tree
        const int f = __ffs(big) - 1;
        big &= big - 1;
        const int r = __shfl_sync(0xffffffffu, rl, f);
        const unsigned bm = __shfl_sync(0xffffffffu, blk, f);
        const int bs = __ffs(bm) - 1, bn = __popc(bm);
        float v = __shfl_sync(0xffffffffu, rl == r ? c : 0.f, (bs + lane - 1) & 31);
        if (lane < 1 || lane > bn) v = 0.f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) esc[r] = v;
      }
    }
    asm volatile("bar.arrive 0, %0;" :: "n"(SB * NTH + 32) : "memory");  // arrive, no wait
    return;
  }
  const int sb = warp / NWARP, tid = threadIdx.x - sb * NTH, w = warp - sb * NWARP;
  const int r0 = (blockIdx.x * SB + sb) * ROWS;
  uint4 lw[ROWS][PER]; uint2 cw[ROWS][PER]; uint4 xv[PER][2];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const size_t e0 = (size_t)(r0 + r) * K + (size_t)j * 16 * NTH + 16 * tid;
      lw[r][j] = __ldg(reinterpret_cast<const uint4*>(L + e0));
      cw[r][j] = __ldg(reinterpret_cast<const uint2*>(C + e0 / 2));
    }
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const __nv_bfloat16* xp = x + j * 16 * NTH + 16 * tid;
    xv[j][0] = __ldg(reinterpret_cast<const uint4*>(xp));
    xv[j][1] = __ldg(reinterpret_cast<const uint4*>(xp + 8));
  }
  float acc[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    float xf[16];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv[j][h]);
#pragma unroll
      for (int e = 0; e < 4; ++e) { xf[8 * h + 2 * e] = __uint_as_float(xw[e] << 16); xf[8 * h + 2 * e + 1] = __uint_as_float(xw[e] & 0xFFFF0000u); }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const uint32_t lws[4] = {lw[r][j].x, lw[r][j].y, lw[r][j].z, lw[r][j].w};
      const uint32_t cws[2] = {cw[r][j].x, cw[r][j].y};
      float v = acc[r];
#pragma unroll
      for (int g = 0; g < 2; ++g) {
        const uint32_t ha = cg_hib(cws[g] & 0x0F0F0F0Fu, base4);
        const uint32_t hb = cg_hib((cws[g] >> 4) & 0x0F0F0F0Fu, base4);
        const uint32_t la = lws[2 * g], lb = lws[2 * g + 1];
        const uint32_t p01 = __byte_perm(la, ha, 0x5140), p23 = __byte_perm(la, ha, 0x7362);
        const uint32_t p45 = __byte_perm(lb, hb, 0x5140), p67 = __byte_perm(lb, hb, 0x7362);
        const float* xg = xf + 8 * g;
        v = fmaf(__uint_as_float(p01 << 16), xg[0], v); v = fmaf(__uint_as_float(p01 & 0xFFFF0000u), xg[1], v);
        v = fmaf(__uint_as_float(p23 << 16), xg[2], v); v = fmaf(__uint_as_float(p23 & 0xFFFF0000u), xg[3], v);
        v = fmaf(__uint_as_float(p45 << 16), xg[4], v); v = fmaf(__uint_as_float(p45 & 0xFFFF0000u), xg[5], v);
        v = fmaf(__uint_as_float(p67 << 16), xg[6], v); v = fmaf(__uint_as_float(p67 & 0xFFFF0000u), xg[7], v);
      }
      acc[r] = v;
    }
  }
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    float v = acc[r];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[sb * ROWS + r][w] = v;
  }
  asm volatile("bar.sync 0, %0;" :: "n"(SB * NTH + 32) : "memory");  // the escape warp's arrive counts here
  if (threadIdx.x < RB) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q < NWARP; ++q) v += red[threadIdx.x][q];
    v += esc[threadIdx.x];
    out[blockIdx.x * RB + threadIdx.x] = __float2bfloat16_rn(v);
  }
}

void cgemv(at::Tensor L, at::Tensor C, at::Tensor x, at::Tensor etab, int64_t pmax, at::Tensor out, int64_t base4) {
  const int N = out.size(1), K = L.size(1);
  TORCH_CHECK(x.size(0) == 1 && N % 2 == 0 && N <= L.size(0), "cgemv: m = 1");
  auto st = at::cuda::getCurrentCUDAStream();
  auto a0 = L.data_ptr<uint8_t>(); auto a1 = C.data_ptr<uint8_t>();
  auto xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto tp = reinterpret_cast<const int2*>(etab.data_ptr<int>());
  auto op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  const uint32_t b4 = (uint32_t)base4;
  const int pm = (int)pmax;
  if (K == 8192) cgemv_kernel<256, 8192><<<N / 2, 256 + 32, 0, st>>>(a0, a1, xp, tp, pm, op, b4);
  else if (K == 1024 && etab.size(0) * 4 == N && pmax <= 32) cgemv_sb_kernel<64, 1024, 2><<<N / 4, 2 * 64 + 32, 0, st>>>(a0, a1, xp, tp, pm, op, b4);
  else if (K == 1024) cgemv_kernel<64, 1024><<<N / 2, 64 + 32, 0, st>>>(a0, a1, xp, tp, pm, op, b4);
  else if (K == 4096) cgemv_kernel<128, 4096><<<N / 2, 128 + 32, 0, st>>>(a0, a1, xp, tp, pm, op, b4);
  else TORCH_CHECK(false, "cgemv: no instantiation for K=", K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

"""
def prepare_cgemv(weights, state):
    """Packs W for each cgemv row (config: threads per CTA; the unpooler row reads its first n = UNPOOLER_SLICE rows) into
    state['cg'][layer] where it decodes back to W."""
    for layer, _, _, n, _, nth in _rows("cgemv"):
        wc = weights[layer][:n].contiguous()
        for rows in ((CG_TABLE_ROWS, CG_ROWS) if wc.shape[1] == 1024 else (CG_ROWS,)):
            cg = cg_compress(wc, rows)
            if cg is not None and (rows == CG_ROWS or cg['pmax'] <= 32) and check_round_trip(('cgemv', layer, rows), lambda: _cg_roundtrip(cg, wc, nth)):
                state['cg'][layer] = cg
                break
def _run_cgemv(x, layer, m, n, state):
    """cgemv (m1) on the state['cg'][layer] pack."""
    cg = state['cg'][layer]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    state["mod"]["cgemv_sk2_rk"].cgemv(cg['L'], cg['C'], x, cg['tab'], cg['pmax'], out, cg['base4'])
    return out
# pkw (NVRTC, pkw<TT, ST, EM, XRG>): small-m GEMM on the row-scaled 12-bit pack (qkv_gate m1-4, o m1, pooler m1-16). Grid
# (N / 16, ceil(m / TT)), 192 threads: loader warp (bulk copies), escape warp, 4 compute warps; ST-stage shared-memory
# ring with mbarrier full / empty phases; per-warp FP32 partials summed in warp order in the epilogue.
PKW_SRC = r"""
#ifndef PKW_XT  // x by one 2-D TMA tensor-map box per 64 k (128 B swizzle) per stage; needs <cuda.h> (load_inline build)
#define PKW_XT 0
#endif
struct U4 { unsigned x, y, z, w; };
__device__ __forceinline__ unsigned sa(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
""" + DEVICE_PRMT + r"""__device__ __forceinline__ unsigned rot4(unsigned a) {
  unsigned d; asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(d) : "r"(a)); return d;
}
// bf16x2 bit pattern s|0111tttt|m = +-2^-r * 1.m (the row's 2^(E-127) is applied to the fp32 sum in the epilogue)
__device__ __forceinline__ unsigned fix(unsigned p) {  // one LOP3, AND mask immediate (xa's all-register form changes pkw_xt's SASS)
  unsigned d; asm("lop3.b32 %0, %1, 0x87ff87ff, %2, 0xEA;" : "=r"(d) : "r"(p), "r"(0x38003800u)); return d;
}
// nibble group q of a record: low-byte words La = L[2q], Lb = L[2q+1], nibble word N -> pair words 4q .. 4q+3
__device__ __forceinline__ void decq(unsigned La, unsigned Lb, unsigned N, unsigned* o) {
  const unsigned r = rot4(N);
  o[0] = fix(prmt(La, N, 0x5140));
  o[1] = fix(prmt(La, N, 0x7362));
  o[2] = fix(prmt(Lb, r, 0x5140));
  o[3] = fix(prmt(Lb, r, 0x7362));
}
""" + DEVICE_COMMON + r"""__device__ __forceinline__ void mwait(unsigned long long* b, int parity) {
  unsigned ok = 0;
  while (!ok) {
    asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p;}"
                 : "=r"(ok) : "r"(sa(b)), "r"(parity) : "memory");
  }
}

constexpr int KT = 256, KC = 2;
constexpr int OT = 16, CW = 4;           // output rows per CTA (one 16-row weight tile), compute warps
constexpr int PKW_THREADS = (2 + CW) * 32;  // loader warp + escape warp + CW compute warps

// W: packed [K/256][T][KC 2][h 2][q-plane 3][lane 32] x 16 B (T = the weight's 16-row tiles; a CTA's stage is one
// contiguous MI * 6 KB block), rsc [N] fp32 = 2^(E_row - 127), x [M, K] bf16, out [M, N] bf16.
// Warp 0 loads (bulk copies: lane 0 the packed stage, lanes r < m x row r of the K tile); warp 1 gathers the escapes;
// CW compute warps: warp w owns K tiles w, w + CW, ... whole (decode prmt / lop3, no multiply; ldmatrix B), so up to CW
// stages are consumed at once; per-warp fp32 partials.
// Epilogue per output column: the CW warps' partials in warp order, x row scale 2^(E-127) (exact), escapes in the
// column's (row, k) order, bf16 store. Escapes: per 16-row tile EM entries {row in tile, k, w_true, 2^(E-127)}.
template <int TT, int ST, int EM, int XRG>
__global__ void
__launch_bounds__(PKW_THREADS) pkw(const U4* __restrict__ W, const float* __restrict__ rsc,
    const unsigned short* __restrict__ x, unsigned short* __restrict__ out, const int4* __restrict__ etab,
    const int* __restrict__ ecnt, int M, int N, int K, int T
#if PKW_XT
    , const __grid_constant__ CUtensorMap xmap
#endif
    ) {
  constexpr int MI = OT / 16, NI = TT / 8;
  constexpr int XR = KT * 2 + 16;                  // x row in a stage: 512 B + 16 B pad (ldmatrix conflict-free)
  // XRG: x never staged; each compute warp loads its B fragments straight from L2 into registers one owned K tile ahead
  // (weights packed WITHOUT the k permutation: lane t holds k 32t..32t+31 of a chunk, so its x is 4 x 16 B per row).
  constexpr int B_BYTES = XRG ? 0 : (PKW_XT ? TT * 512 : TT * XR), A_BYTES = MI * KC * 3072;
  constexpr int SB = B_BYTES + A_BYTES;  // stage: [x tile | packed weights]
  // ST % CW == 0: stage s is always consumed by warp s % CW, which waits its stages' phases strictly in order.
  static_assert(ST % CW == 0, "stages must be a multiple of the compute warps");
  extern __shared__ __align__(1024) unsigned char sm[];
  __shared__ __align__(8) unsigned long long full[ST], empty_[ST];
  __shared__ __align__(16) float red[CW][OT * TT];
  __shared__ int4 s_ent[MI * EM];
  __shared__ float s_ex[MI * EM][TT];
  __shared__ int s_rbeg[OT + 1];
  __shared__ float s_rsc[OT];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int tile0 = blockIdx.x * MI, tok0 = blockIdx.y * TT;
  const int nkt = K / KT;
  // XT: 128 B swizzled boxes need 1 KB-aligned bases: round the dynamic base up at run time (the host adds 1 KB).
  // round up by a shared-window offset (not an integer cast) so the W record loads stay shared-space LDS.128
  unsigned char* const sbase = PKW_XT ? sm + ((1024u - ((unsigned)__cvta_generic_to_shared(sm) & 1023u)) & 1023u) : sm;
  unsigned long long pol = 0;
  auto issue = [&](int kt) {
    const int s = kt % ST;
    unsigned char* st = sbase + s * SB;
    const int mv = (XRG || PKW_XT) ? 0 : min(TT, M - tok0);  // x rows by bulk copy here unless XRG or the XT tensor map
    if (lane == 0) {
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sa(full + s)),
                   "r"(A_BYTES + mv * KT * 2 + (PKW_XT ? TT * 512 : 0)) : "memory");
#if PKW_XT
#pragma unroll
      for (int b = 0; b < 4; ++b)  // x [TT rows x 64 k] per box, rows >= M zero-filled by the TMA unit
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                     :: "r"(sa(st + b * TT * 128)), "l"((unsigned long long)&xmap), "r"(kt * KT + 64 * b), "r"(tok0),
                        "r"(sa(full + s)) : "memory");
#endif
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                   :: "r"(sa(st + B_BYTES)), "l"(W + ((unsigned long long)kt * T + tile0) * (KC * 192)), "r"(A_BYTES),
                      "r"(sa(full + s)), "l"(pol) : "memory");
    }
    __syncwarp();
    if (lane < mv)  // x row `lane` < M of this K tile (rows >= M stay garbage; their columns are never stored)
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"(sa(st + lane * XR)), "l"(x + (unsigned long long)(tok0 + lane) * K + kt * KT), "r"(KT * 2),
                      "r"(sa(full + s)) : "memory");
  };
  if (warp == 0 && lane == 0) {  // barriers and the L2 policy, before the CTA barrier
    for (int s = 0; s < ST; ++s) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sa(full + s)) : "memory");
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sa(empty_ + s)) : "memory");  // the owning warp
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  }
  __syncthreads();
  if (warp == 0) {  // loader warp: the ring, issued after the CTA barrier so the escape warp starts at once
    for (int kt = 0; kt < ST && kt < nkt; ++kt) issue(kt);
    for (int kt = ST; kt < nkt; ++kt) {
      mwait(empty_ + kt % ST, ((kt / ST) - 1) & 1);
      issue(kt);
    }
  } else if (warp == 1) {  // escape warp: table + x values into shared memory, then release the epilogue
    // every cold load of the escape warp in flight at once, then the dependent stores
    static_assert(OT <= 32, "escape warp: one row scale per lane");
    constexpr int NE = (MI * EM + 31) / 32;
    const float rv = lane < OT ? rsc[tile0 * 16 + lane] : 0.f;
    int cnt[MI], pre[MI], tot = 0;
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) cnt[mi] = ecnt[tile0 + mi];
    int4 ev[NE];
#pragma unroll
    for (int u = 0; u < NE; ++u) {
      const int i = lane + 32 * u;
      ev[u] = i < MI * EM ? etab[(tile0 + i / EM) * EM + i % EM] : make_int4(0x7fffffff, 0, 0, 0);
    }
    if (lane < OT) s_rsc[lane] = rv;  // row scales for the epilogue
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) { pre[mi] = tot; tot += cnt[mi]; }
    for (int i = lane; i < MI * EM; i += 32) s_ent[i] = make_int4(0x7fffffff, 0, 0, 0);
    __syncwarp();
#pragma unroll
    for (int u = 0; u < NE; ++u) {
      const int i = lane + 32 * u, mi = i / EM, j = i % EM;
      if (i < MI * EM && j < cnt[mi]) { int4 en = ev[u]; en.x += mi * 16; s_ent[pre[mi] + j] = en; }
    }
    __syncwarp();
    for (int r = lane; r <= OT; r += 32) {  // first entry of row r
      int b = 0;
      while (b < tot && s_ent[b].x < r) ++b;
      s_rbeg[r] = b;
    }
    for (int i = lane; i < MI * EM * TT; i += 32) {
      const int e = i / TT, tok = tok0 + i % TT;
      const int4 en = s_ent[e];
      s_ex[e][i % TT] = (en.x != 0x7fffffff && tok < M)
          ? __uint_as_float((unsigned)x[(unsigned long long)tok * K + en.y] << 16) : 0.f;
    }
    __syncwarp();
    asm volatile("bar.arrive 2, %0;" :: "n"(CW * 32 + 32) : "memory");  // escape warp + compute warps
  } else {  // compute: warp cw owns K tiles cw, cw + CW, ... (whole tiles), so CW stages are consumed concurrently
    const int cw = warp - 2, ct = tid - 64;  // ct < CW * 32
    float acc[MI][NI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;
    if (XRG) {
      unsigned xn[NI][KC][16];
      auto ldx = [&](int kt2) {
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
          const int tok = tok0 + ni * 8 + g;
#pragma unroll
          for (int c = 0; c < KC; ++c)
#pragma unroll
            for (int v = 0; v < 4; ++v) {
              uint4 u = make_uint4(0, 0, 0, 0);
              if (tok < M) {
                const unsigned short* p = x + (unsigned long long)tok * K + kt2 * KT + c * 128 + 32 * t + 8 * v;
                asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w) : "l"(p));
              }
              xn[ni][c][4 * v] = u.x; xn[ni][c][4 * v + 1] = u.y; xn[ni][c][4 * v + 2] = u.z; xn[ni][c][4 * v + 3] = u.w;
            }
        }
      };
      if (cw < nkt) ldx(cw);
      for (int kt = cw; kt < nkt; kt += CW) {
        unsigned xc[NI][KC][16];
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
          for (int c = 0; c < KC; ++c)
#pragma unroll
            for (int i = 0; i < 16; ++i) xc[ni][c][i] = xn[ni][c][i];
        const int s = kt % ST;
        mwait(full + s, (kt / ST) & 1);
        const unsigned char* st = sbase + s * SB;
#pragma unroll
        for (int c = 0; c < KC; ++c) {
          unsigned a[MI][2][16];
#pragma unroll
          for (int mi = 0; mi < MI; ++mi)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const unsigned char* rec = st + ((mi * KC + c) * 2 + h) * 1536 + lane * 16;
              const uint4 L0 = *(const uint4*)rec, L1 = *(const uint4*)(rec + 512), Nw = *(const uint4*)(rec + 1024);
              decq(L0.x, L0.y, Nw.x, a[mi][h]);
              decq(L0.z, L0.w, Nw.y, a[mi][h] + 4);
              decq(L1.x, L1.y, Nw.z, a[mi][h] + 8);
              decq(L1.z, L1.w, Nw.w, a[mi][h] + 12);
            }
#pragma unroll
          for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int ni = 0; ni < NI; ++ni)
#pragma unroll
              for (int mi = 0; mi < MI; ++mi)
                mma(acc[mi][ni], a[mi][0][2 * j], a[mi][1][2 * j], a[mi][0][2 * j + 1], a[mi][1][2 * j + 1],
                    xc[ni][c][2 * j], xc[ni][c][2 * j + 1]);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // generic reads of the slot before the TMA refill (async proxy)
        __syncwarp();
        asm volatile("" ::: "memory");  // the next owned tile's x loads after this tile's MMAs
        if (kt + CW < nkt) ldx(kt + CW);
        if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(sa(empty_ + s)) : "memory");
      }
    }
    for (int kt = cw; kt < (XRG ? 0 : nkt); kt += CW) {
      const int s = kt % ST;
      mwait(full + s, (kt / ST) & 1);
      const unsigned char* st = sbase + s * SB;
#pragma unroll
      for (int c = 0; c < KC; ++c) {
        unsigned a[MI][2][16];  // pair words 0..15 of rows g (h 0) and g + 8 (h 1), chunk c
#pragma unroll
        for (int mi = 0; mi < MI; ++mi)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const unsigned char* rec = st + B_BYTES + ((mi * KC + c) * 2 + h) * 1536 + lane * 16;
            const uint4 L0 = *(const uint4*)rec, L1 = *(const uint4*)(rec + 512), Nw = *(const uint4*)(rec + 1024);
            decq(L0.x, L0.y, Nw.x, a[mi][h]);
            decq(L0.z, L0.w, Nw.y, a[mi][h] + 4);
            decq(L1.x, L1.y, Nw.z, a[mi][h] + 8);
            decq(L1.z, L1.w, Nw.w, a[mi][h] + 12);
          }
#pragma unroll
        for (int jp = 0; jp < 4; ++jp) {  // MMA steps 2 jp, 2 jp + 1 of the chunk
          const int k0 = c * 128 + 32 * jp;
#pragma unroll
          for (int ni = 0; ni < NI; ++ni) {
            const int row = ni * 8 + (lane & 7), c16 = (k0 >> 3) + (lane >> 3);
            unsigned b0, b1, b2, b3;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                         : "r"(PKW_XT ? sa(st + (c16 >> 3) * TT * 128 + row * 128 + (((c16 & 7) ^ (row & 7)) * 16))
                               : sa(st + row * XR + c16 * 16)));
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
              mma(acc[mi][ni], a[mi][0][4 * jp], a[mi][1][4 * jp], a[mi][0][4 * jp + 1], a[mi][1][4 * jp + 1], b0, b1);
              mma(acc[mi][ni], a[mi][0][4 * jp + 2], a[mi][1][4 * jp + 2], a[mi][0][4 * jp + 3], a[mi][1][4 * jp + 3], b2, b3);
            }
          }
        }
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // generic reads of the slot before the TMA refill (async proxy)
      __syncwarp();
      if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(sa(empty_ + s)) : "memory");
    }
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int ni = 0; ni < NI; ++ni)
#pragma unroll
        for (int r = 0; r < 4; ++r)
          red[cw][(mi * 16 + g + 8 * (r >> 1)) * TT + ni * 8 + 2 * t + (r & 1)] = acc[mi][ni][r];
    asm volatile("bar.sync 2, %0;" :: "n"(CW * 32 + 32) : "memory");  // partials + escape tables ready
    for (int i = ct; i < OT * TT; i += CW * 32) {
      const int row = i / TT, tok = tok0 + i % TT;
      if (tok >= M) continue;
      float v = red[0][i];
#pragma unroll
      for (int w = 1; w < CW; ++w) v += red[w][i];
      const int n = tile0 * 16 + row;
      v *= s_rsc[row];  // exact: a power of two
      for (int e = s_rbeg[row]; e < s_rbeg[row + 1]; ++e) {  // escapes, this column's fixed order
        const float xf = s_ex[e][i % TT];
        v = fmaf(-xf, __int_as_float(s_ent[e].w), v);
        v = fmaf(xf, __int_as_float(s_ent[e].z), v);
      }
      unsigned short o;
      asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(o) : "f"(v));
      out[(unsigned long long)tok * N + n] = o;
    }
  }
}
"""
PKW_OT, PKW_THREADS = 16, 192  # PKW_SRC's OT (output rows per CTA) and PKW_THREADS
_PKW_PERM = [16 * (i // 2) + 2 * t + 8 * (i % 2) + e for t in range(4) for i in range(16) for e in range(2)]
def _pkw_smem(tt, st, xrg):
    """pkw dynamic smem: per stage the x tile (TT rows of 528 B, none under XRG) and one 16-row tile's 6 KB of records."""
    return st * ((0 if xrg else tt * 528) + 2 * 3072)
def _pkw_kernel(state, tac, em):
    """The NVRTC pkw instance of tactic (TT, ST, XRG) at escape capacity em, compiled once into state["mod"]["pkw"]: (kernel,
    smem bytes)."""
    cache, key = state["mod"].setdefault("pkw", {}), tac + (em,)
    if key not in cache:
        tt, st, xrg = tac
        fn = torch.cuda._compile_kernel(PKW_SRC, f"pkw<{tt}, {st}, {em}, {xrg}>", compute_capability="90a")
        smem = _pkw_smem(tt, st, xrg)
        if smem >= 48 * 1024:
            fn.set_shared_memory_config(smem)
        cache[key] = (fn, smem)
    return cache[key]
def _pkw_check(route, run, w, layer, ms):
    """Prepare check of a pkw / xt kernel run(x, n) at the ascending token counts ms (row-prefix views of one random x): within
    5e-3 of the FP64 reference at ms[-1], output row 0 equal at every m, a rerun bitwise equal, and a one-hot x (one 32.0 per
    row) exact; then _chk on every output."""
    hi = ms[-1]
    xs = torch.randn((hi, w.shape[1]), device=w.device).to(torch.bfloat16)
    ys = [run(xs[:m].contiguous(), _out_rows(layer, m, w)) for m in ms]
    n = _out_rows(layer, hi, w)
    one = torch.zeros((hi, w.shape[1]), dtype=torch.bfloat16, device=w.device)
    one[torch.arange(hi), torch.randint(w.shape[1], (hi,), device=w.device)] = 32.0
    yo = run(one, n)
    ok = (_rel_err(ys[-1].double(), xs.double() @ w[:n].double().T) < 5e-3 and all(torch.equal(y[0], ys[0][0]) for y in ys)
          and torch.equal(run(xs, n), ys[-1]) and torch.equal(yo.float(), one.float() @ w[:n].float().T))
    return _chk(route, ok, [(xs[:m], y) for m, y in zip(ms, ys)] + [(one, yo)], w, layer)
def _prepare_pkw_state(name, w, kperm=True):
    """pkw pack of w (row-scaled 12-bit fields, escape table per 16-row tile); kperm: the k order the staged-x path reads."""
    n, k = w.shape
    C = k // 128
    perm = torch.tensor(_PKW_PERM if kperm else list(range(128)), device=w.device)
    wp = w.contiguous().view(n, C, 128)[:, :, perm].reshape(n, k)
    fields, E, esc = pack_pkw(wp)
    same = torch.equal(unpack_pkw(fields, E, esc, n, k), wp.view(torch.int16).to(torch.int64) & 0xFFFF)
    assert same, f"pack round trip failed on {name}"
    T = n // 16
    CK = C // 2
    wl = fields.view(T, 2, 8, CK, 2, 4, 3, 16).permute(3, 0, 4, 1, 6, 2, 5, 7).contiguous().view(-1)
    rsc = (E.to(torch.int32) << 23).view(torch.float32).contiguous()
    rows, kp = esc[:, 0], esc[:, 1]
    korig = (kp // 128) * 128 + perm[kp % 128]
    assert torch.equal(w[rows, korig].view(torch.int16).to(torch.int64) & 0xFFFF, esc[:, 2])
    order = torch.argsort(rows * k + korig)
    rows, korig, bits = rows[order], korig[order], esc[order, 2]
    tile = rows // 16
    cnt = torch.bincount(tile, minlength=T)
    em = max(8, 1 << (int(cnt.max()) - 1).bit_length()) if rows.numel() else 8
    start = torch.zeros(T + 1, dtype=torch.int64, device=w.device)
    start[1:] = torch.cumsum(cnt, 0)
    slot = torch.arange(rows.numel(), device=w.device) - start[tile]
    tab = torch.zeros((T, em, 4), dtype=torch.int32, device=w.device)
    tab[tile, slot, 0] = (rows % 16).to(torch.int32)
    tab[tile, slot, 1] = korig.to(torch.int32)
    tab[tile, slot, 2] = bits.to(torch.int32) << 16
    tab[tile, slot, 3] = E.to(torch.int32)[rows] << 23
    return {"T": T, "em": em, "w": wl, "rsc": rsc, "etab": tab.view(-1).contiguous(), "ecnt": cnt.to(torch.int32)}
def _prepare_pkw_pack(state, sk, rows):
    """Packs the layer of rows (the pkw ROUTES rows of one pack key sk) and checks each row's kernel at its lowest, middle and
    highest m; only when every row passes is the pack stored as state[sk] and each row ready with (pack, tactic, kernel)."""
    layer = rows[0][0]
    w = state[layer]
    st = _prepare_pkw_state(layer, w, kperm=not rows[0][5][2])
    kerns = {}
    for row in rows:
        lo, hi, tac = row[1], row[2], row[5]
        kern = kerns[row] = _pkw_kernel(state, tac, st["em"])
        assert _pkw_check(("pkw", layer, hi, tac), lambda x, n: _run_pkw(x, st, n, tac, kern), w, layer,
                          sorted({lo, (lo + hi) // 2, hi})), layer
    state[sk] = st
    _set_ready(state, rows, lambda row, m: (st, row[5], kerns[row]))
def prepare_pkw(state):
    """Every pkw row, grouped by the pack it reads (pack key = _pkw_key + layer)."""
    rows = _rows("pkw")
    for sk in dict.fromkeys(_pkw_key(r[5]) + r[0] for r in rows):
        with _route_attempt("pkw"):
            _prepare_pkw_pack(state, sk, [r for r in rows if _pkw_key(r[5]) + r[0] == sk])
def _pkw_key(tac):
    """State key prefix of a tactic's pack: XRG packs without the k permutation (pkx_), the staged-x path with it (pk_)."""
    return "pkx_" if tac[2] else "pk_"
def _run_pkw(x, st, n, tac, kern):
    """pkw of tactic tac on pack st with its NVRTC kernel kern = (function, smem bytes): x [m, K] -> BF16 [m, n]."""
    m, k = x.shape
    tt = tac[0]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    fn, smem = kern
    fn(grid=(n // PKW_OT, (m + tt - 1) // tt, 1), block=(PKW_THREADS, 1, 1), shared_mem=smem,
       args=[st["w"], st["rsc"], x, out, st["etab"], st["ecnt"], m, n, k, st["T"]])
    return out
def launch_pkw(x, n, state, arg):
    """pkw on its row's pack: arg = (pack, tactic, kernel)."""
    st, tac, kern = arg
    return _run_pkw(x.contiguous(), st, n, tac, kern)
def _dyn(t):
    """A cute view of t whose token count (dim 0) is dynamic: one compiled wsk instance serves every m of its row."""
    return from_dlpack(t, assumed_align=32).mark_compact_shape_dynamic(mode=0, stride_order=(0, 1))
def _wsk_compile(w, tm, tactic):
    """Compiles the flashinfer warp split-K GEMM for the weight w [n, k] and up to tm tokens (tactic: WarpSplitKTactic fields)."""
    t = WarpSplitKTactic(*tactic)
    n, k = w.shape
    validate_tactic(t, tm, n, k)
    x = torch.zeros((tm, k), dtype=torch.bfloat16, device=w.device)
    out = torch.empty((tm, n), dtype=torch.bfloat16, device=w.device)
    stream = cuda_drv.CUstream(torch.cuda.current_stream().cuda_stream)
    return cute_ext.compile(CpAsyncWarpSplitKKernel(t, False, False), from_dlpack(w, assumed_align=32), _dyn(x),
                            from_dlpack(out[0], assumed_align=32), _dyn(out), stream)
def prepare_wsk(state):
    """Compiles one warp split-K instance per wsk row and runs every m of the row once against the reference; each (row, m)
    that passes is ready with (instance, W[:n]), a failing m takes the next route."""
    dev = state["pooler"].device
    gen = torch.Generator(device=dev).manual_seed(5152)
    for row in _rows("wsk"):
        layer, lo, hi, n, _, tactic = row
        w = state[layer] if n is None else state[layer][:n]
        arg = (_wsk_compile(w, hi, tactic), w)
        for m in range(lo, hi + 1):
            x = torch.randn((m, w.shape[1]), generator=gen, device=dev).to(torch.bfloat16)
            try:
                y = launch_wsk(x, w.shape[0], state, arg)
            except Exception:  # noqa: BLE001  (y = None fails _chk, which prints the route)
                y = None
            if _check_fallback(("wsk", layer, m), x, y, state[layer], layer):
                state["ready"][(row, m, w.shape[0])] = arg
def launch_wsk(x, n, state, arg):
    """x @ W^T by the row's warp split-K instance: arg = (instance, W[:n])."""
    fn, w = arg
    x = x.contiguous()
    out = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
    fn(from_dlpack(w, assumed_align=32), _dyn(x), from_dlpack(out[0], assumed_align=32), _dyn(out),
       cuda_drv.CUstream(torch.cuda.current_stream().cuda_stream))
    return out
# XA: warp-specialised small-m GEMM on the 12-bit weights (the xa / xa_kc512 rows of ROUTES). One producer warp streams W stages and x boxes with TMA into a
# shared-memory ring (mbarrier full / empty), consumer warps run HMMA, escape warps apply the escape-list corrections. Every
# lane arrives on the ring's empty barrier, so a stage is refilled only after all reads of it. XA split-K reduce / correction
# shared-memory row pitch: RP = R + 8 when R % 16 == 0 (R32 -> 40, R64 -> 72), else R + 2.
XA_SRC = MODULE_PRELUDE + r"""
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
""" + DEVICE_COMMON + r"""
enum : int { CW = 4, NESC = 2 };  // compute warps, escape warps (every tactic)
constexpr int xa_px(int RT) { return (RT == 4) ? 1 : 0; }  // 1: one role-less warp, the producer on SMSP 3

""" + MBAR_INIT + MBAR_ARRIVE + MBAR_EXPECT + r"""__device__ __forceinline__ void mbar_wait(uint32_t b, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}" ::"r"(b), "r"(ph) : "memory");
}
__device__ __forceinline__ void fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
""" + DEVICE_PRMT + r"""__device__ __forceinline__ uint32_t fix(uint32_t v) {  // (v & 0x87FF87FF) | 0x38003800: one LOP3
  uint32_t r; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(v), "r"(0x87FF87FFu), "r"(0x38003800u)); return r;
}
__device__ __forceinline__ void ldsm4(uint32_t* a, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr) : "memory");
}

// chunk ch of a consumer warp's stage: 3 uint4 per lane -> the mma B fragments b[ql][0..3] of its 4 n8 groups
__device__ __forceinline__ void decode_chunk(const uint4* wp, int ch, int lane, uint32_t (&b)[4][4]) {
  uint32_t u[12];
#pragma unroll
  for (int v = 0; v < 3; ++v) {
    const uint4 q = wp[(ch * 3 + v) * 32 + lane];
    u[4 * v] = q.x; u[4 * v + 1] = q.y; u[4 * v + 2] = q.z; u[4 * v + 3] = q.w;
  }
#pragma unroll
  for (int ql = 0; ql < 4; ++ql) {
    const uint32_t La = u[3 * ql], Lb = u[3 * ql + 1], Nq = u[3 * ql + 2], rot = (Nq >> 4) | (Nq << 28);
    b[ql][0] = fix(prmt(La, Nq, 0x5140)); b[ql][1] = fix(prmt(La, Nq, 0x7362));
    b[ql][2] = fix(prmt(Lb, rot, 0x5140)); b[ql][3] = fix(prmt(Lb, rot, 0x7362));
  }
}

// stage i: W [i][cta] (WB bytes, contiguous across CTAs per stage) + KC / 64 x boxes
template <int KC, int ST, int WB, int XB, int XBOX, int XE = XB, bool XL = false>
__device__ __forceinline__ void issue(const CUtensorMap* tx, const uint4* Wc, uint32_t bar0, uint32_t base, int i, int NCTA, uint64_t pol, uint64_t polx = 0) {
  const int s = i % ST;
  const uint32_t full = bar0 + 8 * s, dst = base + s * (XB + WB);
  mbar_expect(full, XE + WB);
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               ::"r"(dst + XB), "l"(Wc + (size_t)i * NCTA * (WB / 16)), "r"(WB), "r"(full), "l"(pol) : "memory");
#pragma unroll
  for (int b = 0; b < KC / 64; ++b) {
    if constexpr (XL)
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
                   ::"r"(dst + b * XBOX), "l"(tx), "r"(i * KC + b * 64), "r"(0), "r"(full), "l"(polx) : "memory");
    else
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                   ::"r"(dst + b * XBOX), "l"(tx), "r"(i * KC + b * 64), "r"(0), "r"(full) : "memory");
  }
}

template <int KC, int ST, int WB, int XB, int XBOX, int XE = XB, bool XL = false, int KS = 1>
__device__ __forceinline__ void issue_kp(const CUtensorMap* tx, const uint4* Wc, uint32_t bar0, uint32_t base, int i, int NCTA, uint64_t pol, uint64_t polx = 0) {
  if constexpr (KS == 1) { issue<KC, ST, WB, XB, XBOX, XE, XL>(tx, Wc, bar0, base, i, NCTA, pol, polx); return; }
  const int s = i % ST;
  const uint32_t dst = base + s * (XB + WB);
  constexpr int WBW = WB / CW, NB = KC / 64 / KS;  // one warp's W block; x boxes per K part
#pragma unroll
  for (int kp = 0; kp < KS; ++kp) {  // full barrier (s, kp): its x boxes + the W blocks of warps w % KS == kp
    const uint32_t full = bar0 + 8 * (s * KS + kp);
    mbar_expect(full, (XE + WB) / KS);
#pragma unroll
    for (int w = kp; w < CW; w += KS)
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                   ::"r"(dst + XB + w * WBW), "l"(Wc + (size_t)i * NCTA * (WB / 16) + w * (WBW / 16)), "r"(WBW), "r"(full), "l"(pol) : "memory");
#pragma unroll
  for (int b = kp * NB; b < (kp + 1) * NB; ++b) {
    if constexpr (XL)
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
                   ::"r"(dst + b * XBOX), "l"(tx), "r"(i * KC + b * 64), "r"(0), "r"(full), "l"(polx) : "memory");
    else
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                   ::"r"(dst + b * XBOX), "l"(tx), "r"(i * KC + b * 64), "r"(0), "r"(full) : "memory");
  }
  }
}

// one k-chunk of a consumer warp: x A fragments from the stage's boxes at xs, its W words at wp, into acc (and acc1 at TT 1)
template <int RT, int KS, int KC, int TT>
__device__ __forceinline__ void xa_stage(uint32_t xs, const uint4* wp, int lane, int kp, float (&acc)[TT][RT][4], float (&acc1)[TT][RT][4]) {
  constexpr int SPW = KC / (16 * KS), NCH = RT * SPW / 8, SPC = 8 / RT, XBOX = 16 * TT * 128;
  if constexpr (RT == 3) {
    uint32_t a[2][TT][4];  // A of the current step pair (steps 2p, 2p + 1)
#pragma unroll
    for (int ch = 0; ch < NCH; ++ch) {
      uint32_t b[4][4];
      decode_chunk(wp, ch, lane, b);
#pragma unroll
      for (int ql = 0; ql < 4; ++ql) {
        const int gi = 4 * ch + ql, p = gi / 3, rt = gi % 3;  // group gi = pair p, tile rt
        if (rt == 0) {
#pragma unroll
          for (int jp = 0; jp < 2; ++jp) {
            const int kl = kp * (KC / KS) + 16 * (2 * p + jp);
#pragma unroll
            for (int tt = 0; tt < TT; ++tt) {
              const int row = tt * 16 + (lane & 15), c = ((kl & 63) >> 3) + (lane >> 4);
              ldsm4(a[jp][tt], xs + (kl >> 6) * XBOX + row * 128 + ((c ^ (row & 7)) << 4));
            }
          }
        }
#pragma unroll
        for (int jp = 0; jp < 2; ++jp)
#pragma unroll
          for (int tt = 0; tt < TT; ++tt) {
            const uint32_t* af = a[jp][tt];
            mma(TT == 1 && jp ? acc1[tt][rt] : acc[tt][rt], af[0], af[1], af[2], af[3], b[ql][2 * jp], b[ql][2 * jp + 1]);
          }
      }
    }
  } else {
#pragma unroll
    for (int ch = 0; ch < NCH; ++ch) {
      uint32_t b[4][4];
      decode_chunk(wp, ch, lane, b);
#pragma unroll
      for (int sl = 0; sl < SPC; ++sl) {
        const int j = ch * SPC + sl, kl = kp * (KC / KS) + 16 * j, jp = j & 1;
        uint32_t a[TT][4];
#pragma unroll
        for (int tt = 0; tt < TT; ++tt) {
          const int row = tt * 16 + (lane & 15), c = ((kl & 63) >> 3) + (lane >> 4);
          ldsm4(a[tt], xs + (kl >> 6) * XBOX + row * 128 + ((c ^ (row & 7)) << 4));
        }
#pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
          const int q = (j >> 1) * RT + rt - 4 * ch;
#pragma unroll
          for (int tt = 0; tt < TT; ++tt) mma(acc[tt][rt], a[tt][0], a[tt][1], a[tt][2], a[tt][3], b[q][2 * jp], b[q][2 * jp + 1]);
        }
      }
    }
  }
}

// KS 4 exit of K part KP, phase PH (0: foreign partials to red, 1: own items summed and stored; xa runs bar.sync 1 between):
// an instance per part, so the owner and part tests fold at compile time
// red[] partial plane: FP32 or BF16 (stored as bf16x2, unpacked to FP32 for the combine)
__device__ __forceinline__ void xa_red_st(float* p, float a, float b) { *reinterpret_cast<float2*>(p) = make_float2(a, b); }
__device__ __forceinline__ void xa_red_st(__nv_bfloat16* p, float a, float b) { *reinterpret_cast<__nv_bfloat162*>(p) = __floats2bfloat162_rn(a, b); }
__device__ __forceinline__ float2 xa_red_ld(const float* p) { return *reinterpret_cast<const float2*>(p); }
__device__ __forceinline__ float2 xa_red_ld(const __nv_bfloat16* p) { return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p)); }
template <int KP, int PH, int RT, int KS, int TT, int RP, int RPR, bool EBAL, class RedT>
__device__ __forceinline__ void xa_split_exit(const float (&acc)[TT][RT][4], const float (&rs)[RT][2], const int (&gm)[RT], RedT (&red)[KS - 1][16 * TT][RPR], const float (&corr)[16 * TT][RP],
    __nv_bfloat16* out, int m, int N, int n0, int rg, int g, int t) {
  if constexpr (PH == 0) {
#pragma unroll
  for (int tt = 0; tt < TT; ++tt)
#pragma unroll
    for (int rt = 0; rt < RT; ++rt)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int o = ((tt * RT + rt) * 2 + h) % KS;
        if (o != KP) xa_red_st(&red[(KP ? KP : o) - 1][tt * 16 + g + 8 * h][rg * 8 * RT + rt * 8 + 2 * t], acc[tt][rt][2 * h], acc[tt][rt][2 * h + 1]);
      }
  } else {
#pragma unroll
  for (int tt = 0; tt < TT; ++tt)
#pragma unroll
    for (int rt = 0; rt < RT; ++rt)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        if (((tt * RT + rt) * 2 + h) % KS != KP) continue;
        const int tok = tt * 16 + g + 8 * h, row = rg * 8 * RT + rt * 8 + 2 * t;
        float v0, v1;
        if (KP == 0) { v0 = acc[tt][rt][2 * h]; v1 = acc[tt][rt][2 * h + 1]; }
        else { const float2 o = xa_red_ld(&red[KP - 1][tok][row]); v0 = o.x; v1 = o.y; }
#pragma unroll
        for (int p = 1; p < KS; ++p) {
          if (p == KP) { v0 += acc[tt][rt][2 * h]; v1 += acc[tt][rt][2 * h + 1]; }
          else { const float2 o = xa_red_ld(&red[p - 1][tok][row]); v0 += o.x; v1 += o.y; }
        }
        v0 *= rs[rt][0]; v1 *= rs[rt][1];
        v0 += corr[tok][row]; v1 += corr[tok][row + 1];
        if constexpr (EBAL) {
          if (tok < m) *reinterpret_cast<__nv_bfloat162*>(out + (uint32_t)(tok * N + gm[rt] + (row & 3))) = __floats2bfloat162_rn(v0, v1);
        } else {
          if (tok < m) *reinterpret_cast<__nv_bfloat162*>(out + (uint32_t)(tok * N + n0 + row)) = __floats2bfloat162_rn(v0, v1);
        }
      }
  }
}

// warps 0..CW-1 consumers, CW+1..CW+NESC escape warps, producer PW = CW (xa_px 0) or CW+NESC+1 (xa_px 1: warp CW has no role,
// so the producer shares SMSP 3 with the last consumer and the escape warps / producer sit on three different schedulers)
// minBlocks 2: the TT 2 / NESC 2 instances compile without local-memory spills under this register cap
// EBAL: W rows permuted in 4-row groups at pack time (escape-balanced CTAs); rsc / escape CSR in packed order;
// CTA-local row r stores to column gmap[(n0 + r) / 4] * 4 + r % 4 (gmap int32 [N / 4] = original group of packed group)
// RT 3: a step pair's 3 n8 groups straddle the 4-group chunks; the pair's A fragments (both k16 steps) load at its first group
// XH (m <= 8 at TOK 16): the x box holds 8 token rows, so MMA rows 8..15 read shared memory this stage did not write; those
// accumulator rows belong to tokens >= m and are never stored (tok < m)
// red[] partial plane type per instance: BF16 (stored, FP32 combine) on the v1 qkv instance, else FP32
template <bool B> struct XaRed { using T = float; };
template <> struct XaRed<true> { using T = __nv_bfloat16; };
template <int RT, int KS, int KC, int ST, int TT, bool EB, bool EBAL, bool XH>
constexpr bool xa_bf = RT == 3 && KS == 4 && KC == 512 && ST == 4 && TT == 1 && EB && EBAL && XH;
template <int RT, int KS, int KC, int ST, int TT, bool EB, bool EBAL = false, bool XH = false>
__global__ void __launch_bounds__((CW + 1 + NESC + xa_px(RT)) * 32, 2) xa(const __grid_constant__ CUtensorMap tx, const uint4* __restrict__ W,
    const float* __restrict__ rsc, const int* __restrict__ eoff, const int4* __restrict__ etab, const __nv_bfloat16* __restrict__ xg,
    __nv_bfloat16* __restrict__ out, int m, int N, int K, const int* __restrict__ gmap) {
  constexpr int R = 8 * RT * CW / KS, TOK = 16 * TT, SPW = KC / (16 * KS), NCH = RT * SPW / 8;
  constexpr int WB = R * KC * 3 / 2, XBOX = TOK * 128, XB = (KC / 64) * XBOX, STAGE = XB + WB, RP = R % 16 == 0 ? R + 8 : R + 2;
  static_assert(CW % KS == 0 && SPW % 2 == 0 && (RT * SPW) % 8 == 0 && RT >= 1 && RT <= 4 && STAGE % 1024 == 0, "geometry");
  extern __shared__ __align__(16) uint8_t raw[];
  constexpr int KB = RT == 4 ? KS : 1;  // K-part full barriers: the RT 4 (d32 unpooler) instance only
  __shared__ __align__(8) uint64_t bars[(KB + 1) * ST];  // full (s, kp) at s * KB + kp, empty s at ST * KB + s
  // KS > 2 (split epilogue): red pitch RPR = 8 mod 32 words, so a half-warp's float2 STS / LDS are bank-conflict free; else RP
  constexpr int RPR = KS > 2 ? R + ((8 - R) % 32 + 32) % 32 : RP;
  __shared__ __align__(16) typename XaRed<xa_bf<RT, KS, KC, ST, TT, EB, EBAL, XH>>::T red[KS - 1][TOK][RPR];  // K parts 1..KS-1, summed by part 0 in order
  __shared__ __align__(16) float corr[TOK][RP];          // escape corrections (true units)
  // Every consumer lane arrives on the stage's empty barrier (count CW * 32), so all lanes' ring reads complete before the
  // producer refills it; each reader releases its own reads.
  constexpr bool PIN = KS > 2 || (TT == 1 && ST == 4 && !EB);  // base, bar0 in registers: no special-register read at every stage head
  uint32_t base = ((uint32_t)__cvta_generic_to_shared(raw) + 1023u) & ~1023u;
  const uint8_t* ring = raw + (base - (uint32_t)__cvta_generic_to_shared(raw));
  if constexpr (PIN) asm volatile("" : "+r"(base));
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, cta = blockIdx.x, NCTA = gridDim.x, NS = K / KC, n0 = cta * R;
  uint32_t bar0 = (uint32_t)__cvta_generic_to_shared(bars);
  if constexpr (PIN) asm volatile("" : "+r"(bar0));
  uint64_t pol = 0, polx = 0;
  const uint4* Wc = W + (size_t)cta * (WB / 16);
  constexpr int PW = xa_px(RT) ? CW + NESC + 1 : CW;  // producer warp
  if (warp == PW && lane == 0) {  // stage 0 early: full[0] init -> stage-0 copies -> the remaining barrier inits
    asm volatile("prefetch.tensormap [%0];" ::"l"(&tx) : "memory");
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    if constexpr ((RT == 3 && !XH)) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(polx));
    for (int kp = 0; kp < KB; ++kp) mbar_init(bar0 + 8 * kp, 1);
    fence_init();
    issue_kp<KC, ST, WB, XB, XBOX, (XH ? XB / 2 : XB), (RT == 3 && !XH), KB>(&tx, Wc, bar0, base, 0, NCTA, pol, polx);
    for (int s = KB; s < ST * KB; ++s) mbar_init(bar0 + 8 * s, 1);
    for (int s = 0; s < ST; ++s) mbar_init(bar0 + 8 * (ST * KB + s), CW * 32);
    fence_init();
  }
  __syncthreads();
  if (warp == PW) {  // producer
    if (lane == 0)
      for (int i = 1; i < NS; ++i) {
        if (i >= ST) mbar_wait(bar0 + 8 * (ST * KB + i % ST), ((i / ST) - 1) & 1);
        issue_kp<KC, ST, WB, XB, XBOX, (XH ? XB / 2 : XB), (RT == 3 && !XH), KB>(&tx, Wc, bar0, base, i, NCTA, pol, polx);
      }
  } else if (warp < CW) {  // consumers
    const int rg = warp / KS, kp = warp % KS, g = lane >> 2, t = lane & 3;
    float acc[TT][RT][4], acc1[TT][RT][4];  // TT 1: the jp-1 k-steps accumulate into a second bank acc1 (two independent HMMA chains per stage)
    float rs[RT][2];  // this thread's row scales, loaded at entry
#pragma unroll
    for (int rt = 0; rt < RT; ++rt) { rs[rt][0] = rsc[n0 + rg * 8 * RT + rt * 8 + 2 * t]; rs[rt][1] = rsc[n0 + rg * 8 * RT + rt * 8 + 2 * t + 1]; }
    int gm[RT];  // EBAL store columns, loaded at entry
    if constexpr (EBAL) {
#pragma unroll
      for (int rt = 0; rt < RT; ++rt) gm[rt] = gmap[(n0 + rg * 8 * RT + rt * 8 + 2 * t) >> 2] * 4;
    }
#pragma unroll
    for (int a = 0; a < TT; ++a)
#pragma unroll
      for (int b = 0; b < RT; ++b)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[a][b][c] = acc1[a][b][c] = 0.f;
    const int NR = NS > ST ? NS - ST : 0;  // k-chunks whose slot is refilled; the last ST slots are never refilled
    constexpr bool CTR = KS == 4 || TT == 1;  // ring slot and phase of stage i in counters
    int sc = 0, phc = 0;
#pragma unroll 1
    for (int i = 0; i < NR; ++i) {
      const int s = CTR ? sc : i % ST;
      mbar_wait(bar0 + 8 * (s * KB + kp % KB), CTR ? phc : (i / ST) & 1);  // this K part's barrier only
      xa_stage<RT, KS, KC, TT>(base + s * STAGE, reinterpret_cast<const uint4*>(ring + s * STAGE + XB) + warp * (NCH * 96), lane, kp, acc, acc1);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // generic reads of the slot before the TMA refill (async proxy)
      mbar_arrive(bar0 + 8 * (ST * KB + s));
      if constexpr (CTR) if (++sc == ST) { sc = 0; phc ^= 1; }
    }
#pragma unroll 1
    for (int i = NR; i < NS; ++i) {  // no release: nothing waits on these slots
      const int s = CTR ? sc : i % ST;
      mbar_wait(bar0 + 8 * (s * KB + kp % KB), CTR ? phc : (i / ST) & 1);
      xa_stage<RT, KS, KC, TT>(base + s * STAGE, reinterpret_cast<const uint4*>(ring + s * STAGE + XB) + warp * (NCH * 96), lane, kp, acc, acc1);
      if constexpr (CTR) if (++sc == ST) { sc = 0; phc ^= 1; }
    }
    if constexpr (RT == 3 && TT == 1) {  // RT 3, TT 1: fold the jp-1 bank into acc once after the K loop
#pragma unroll
      for (int a = 0; a < TT; ++a)
#pragma unroll
        for (int b = 0; b < RT; ++b)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[a][b][c] += acc1[a][b][c];
    }
    // KS > 2, split epilogue: item j = (tt RT + rt) 2 + h owned by K-part warp j % KS; part p of a foreign item goes to red[(p ? p : o) - 1]
    if constexpr (KS > 2) {  // (owner o never stores its own part, so red[o - 1] is free for part 0); parts summed in order 0..KS-1
      if (kp == 0) xa_split_exit<0, 0, RT, KS, TT, RP, RPR, EBAL>(acc, rs, gm, red, corr, out, m, N, n0, rg, g, t);
      else if (kp == 1) xa_split_exit<1, 0, RT, KS, TT, RP, RPR, EBAL>(acc, rs, gm, red, corr, out, m, N, n0, rg, g, t);
      else if (kp == 2) xa_split_exit<2, 0, RT, KS, TT, RP, RPR, EBAL>(acc, rs, gm, red, corr, out, m, N, n0, rg, g, t);
      else xa_split_exit<3, 0, RT, KS, TT, RP, RPR, EBAL>(acc, rs, gm, red, corr, out, m, N, n0, rg, g, t);
      asm volatile("bar.sync 1, %0;" ::"r"((CW + NESC) * 32) : "memory");
      if (kp == 0) xa_split_exit<0, 1, RT, KS, TT, RP, RPR, EBAL>(acc, rs, gm, red, corr, out, m, N, n0, rg, g, t);
      else if (kp == 1) xa_split_exit<1, 1, RT, KS, TT, RP, RPR, EBAL>(acc, rs, gm, red, corr, out, m, N, n0, rg, g, t);
      else if (kp == 2) xa_split_exit<2, 1, RT, KS, TT, RP, RPR, EBAL>(acc, rs, gm, red, corr, out, m, N, n0, rg, g, t);
      else xa_split_exit<3, 1, RT, KS, TT, RP, RPR, EBAL>(acc, rs, gm, red, corr, out, m, N, n0, rg, g, t);
    } else {  // KS 2 split epilogue (XAPK2B form): item j owned by K-part warp j % 2, one bar.sync 1 site
      if (kp == 0) xa_split_exit<0, 0, RT, KS, TT, RP, RPR, EBAL>(acc, rs, gm, red, corr, out, m, N, n0, rg, g, t);
      else xa_split_exit<1, 0, RT, KS, TT, RP, RPR, EBAL>(acc, rs, gm, red, corr, out, m, N, n0, rg, g, t);
      asm volatile("bar.sync 1, %0;" ::"r"((CW + NESC) * 32) : "memory");
      if (kp == 0) xa_split_exit<0, 1, RT, KS, TT, RP, RPR, EBAL>(acc, rs, gm, red, corr, out, m, N, n0, rg, g, t);
      else xa_split_exit<1, 1, RT, KS, TT, RP, RPR, EBAL>(acc, rs, gm, red, corr, out, m, N, n0, rg, g, t);
    }
  } else if (!xa_px(RT) || warp > CW) {  // escape warps (xa_px 1: warp CW has no role): rows r % NESC == ew, lane = token, (row, k) order
    const int ew = warp - CW - 1;
    for (int i = lane; i < TOK * R; i += 32) if ((i % R) % NESC == ew) corr[i / R][i % R] = 0.f;
    __syncwarp();
    const int e1 = eoff[cta + 1];
    uint32_t cl = (uint32_t)__cvta_generic_to_shared(&corr[lane < TOK ? lane : 0][0]);
    if constexpr (RT == 4) asm volatile("" : "+r"(cl));
    if constexpr (EB) {  // 32 entries per coalesced load, shfl broadcast, 8 x loads in flight, adds in the base (row, k) order
      for (int e0 = eoff[cta]; e0 < e1; e0 += 32) {
        const int4 mine = e0 + lane < e1 ? __ldg(&etab[e0 + lane]) : make_int4(0, 0, 0, 0);
        const int nb = e1 - e0 < 32 ? e1 - e0 : 32;
        for (int j0 = 0; j0 < nb; j0 += 8) {
          float xv[8], dv[8];  // corr += xv * dv in the add loop: the same (fused) expression as the base loop
          int r[8];
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int ex = __shfl_sync(0xffffffffu, mine.x, j0 + j), ey = __shfl_sync(0xffffffffu, mine.y, j0 + j);
            const int ez = __shfl_sync(0xffffffffu, mine.z, j0 + j), ew_ = __shfl_sync(0xffffffffu, mine.w, j0 + j);
            r[j] = (j0 + j < nb && ex % NESC == ew && lane < m) ? ex : -1;
            xv[j] = r[j] >= 0 ? __bfloat162float(__ldg(&xg[(size_t)lane * K + ey])) : 0.f;
            dv[j] = __int_as_float(ez) - __int_as_float(ew_);
          }
#pragma unroll
          for (int j = 0; j < 8; ++j) if (r[j] >= 0) {
            if constexpr (RT == 4) {  // this lane's row through one address held in a register
              const uint32_t a = cl + r[j] * 4;
              float t;
              asm volatile("ld.shared::cta.f32 %0, [%1];" : "=f"(t) : "r"(a) : "memory");
              t += xv[j] * dv[j];
              asm volatile("st.shared::cta.f32 [%0], %1;" :: "r"(a), "f"(t) : "memory");
            } else {
              corr[lane][r[j]] += xv[j] * dv[j];
            }
          }
        }
      }
    } else {  // one entry per iteration, (row, k) order
      for (int e = eoff[cta]; e < e1; ++e) {
        const int4 en = etab[e];
        if (en.x % NESC != ew) continue;
        if (lane < m) corr[lane][en.x] += __bfloat162float(xg[(size_t)lane * K + en.y]) * (__int_as_float(en.z) - __int_as_float(en.w));
      }
    }
    asm volatile("bar.arrive 1, %0;" ::"r"((CW + NESC) * 32) : "memory");
  }
}

""" + TMAP_HOST + TMAP_BF16_2D + r"""
template <int RT, int KS, int KC, int ST, int TT, bool EB, bool EBAL, bool XH = false>
static std::vector<int64_t> launch(const torch::Tensor& x, const torch::Tensor& W, const torch::Tensor& rsc, const torch::Tensor& eoff,
                                   const torch::Tensor& etab, torch::Tensor& out, const torch::Tensor& gmap) {
  auto kern = xa<RT, KS, KC, ST, TT, EB, EBAL, XH>;
  constexpr int R = 8 * RT * CW / KS, TOK = 16 * TT, STAGE = R * KC * 3 / 2 + (KC / 64) * TOK * 128, NTH = (CW + 1 + NESC + xa_px(RT)) * 32;
  const int smem = ST * STAGE + 1024;
  static bool init = false;
  if (!init) {
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess);
    init = true;
  }
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(x.is_contiguous() && m >= 1 && m <= TOK && K % KC == 0 && N % R == 0 && out.size(0) == m && out.is_contiguous());
  TORCH_CHECK(W.numel() * 4 == (int64_t)N * K * 3 / 2 && rsc.numel() == N && eoff.numel() == N / R + 1);
  TORCH_CHECK(!EBAL || (gmap.scalar_type() == torch::kInt32 && gmap.numel() == N / 4 && gmap.is_cuda() && gmap.is_contiguous()));
  CUtensorMap tx;  // x rows >= m (the box past the tensor) read as zero
  TORCH_CHECK(tmap_bf16_2d(&tx, x.data_ptr(), K, m, XH ? TOK / 2 : TOK) == 0);
  kern<<<N / R, NTH, smem, at::cuda::getCurrentCUDAStream()>>>(tx, (const uint4*)W.data_ptr(), (const float*)rsc.data_ptr(),
      (const int*)eoff.data_ptr(), (const int4*)etab.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)out.data_ptr(), m, N, K,
      EBAL ? (const int*)gmap.data_ptr() : nullptr);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
  return {};
}

std::vector<int64_t> xa_run(torch::Tensor x, torch::Tensor W, torch::Tensor rsc, torch::Tensor eoff, torch::Tensor etab, torch::Tensor out,
                            int64_t rt, int64_t cw, int64_t ks, int64_t kc, int64_t st, int64_t nesc, int64_t tt, int64_t eb,
                            torch::Tensor gmap, int64_t ebal) {
  TORCH_CHECK(cw == CW && nesc == NESC, "xa: cw / nesc are fixed");
#define ARM(A, B, C, D, E, F, G) if (rt == A && ks == B && kc == C && st == D && tt == E && eb == F && ebal == G) \
  return launch<A, B, C, D, E, F, G>(x, W, rsc, eoff, etab, out, gmap);
  ARM(2, 2, 256, 4, 1, 0, 0)
  ARM(2, 2, 256, 4, 1, 1, 0)
  ARM(2, 2, 256, 4, 2, 0, 0)
  ARM(2, 2, 256, 2, 1, 1, 0)
  ARM(2, 2, 256, 2, 2, 1, 0)
  ARM(3, 4, 512, 4, 2, 0, 1)
  ARM(4, 2, 256, 3, 2, 1, 0)
  if (rt == 3 && ks == 4 && kc == 512 && st == 4 && tt == 1 && eb == 1 && ebal == 1 && x.size(0) == 8)
    return launch<3, 4, 512, 4, 1, 1, 1, true>(x, W, rsc, eoff, etab, out, gmap);
  ARM(3, 4, 512, 4, 1, 1, 1)
  TORCH_CHECK(false, "xa: no instantiation");
}
"""
XA_CPP = r"""#include <torch/extension.h>
std::vector<int64_t> xa_run(torch::Tensor x, torch::Tensor W, torch::Tensor rsc, torch::Tensor eoff, torch::Tensor etab, torch::Tensor out, int64_t rt, int64_t cw, int64_t ks, int64_t kc, int64_t st, int64_t nesc, int64_t tt, int64_t eb, torch::Tensor gmap, int64_t ebal);"""
def _li_xa():
    """Compiles the xa module."""
    return load_inline("xa_" + hashlib.sha1((XA_CPP + XA_SRC).encode()).hexdigest()[:12], cpp_sources=XA_CPP, cuda_sources=XA_SRC, functions=['xa_run'], extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True)
def prepare_xa(state):
    """Packs and checks every xa / xa_kc512 row at its highest m: exact round trip, rel. error, one-hot exact, repeatable; a row
    that passes is ready on every m of its band with (module, pack, tactic)."""
    with _route_attempt("xa"):
        state["mod"]["xa"] = _built(_li_xa)
    mod = state["mod"].get("xa")
    if mod is None:
        torch.cuda.synchronize()
        return
    packs = {}  # (layer, RT, CW, KS, KC) -> pack, None when its round trip failed
    for row in _rows("xa") + _rows("xa_kc512"):
        layer, m, tac = row[0], row[2], row[5]
        with _route_attempt("xa"):
            w = state[layer][:_out_rows(layer, m, state[layer])].contiguous()
            key = (layer,) + tac[:4]
            if key not in packs:
                st = _xa_pack_route(w, tac)
                packs[key] = st if check_round_trip(("xa",) + key, lambda: torch.equal(_xa_decode(st, tac, *w.shape), _bf16_bits(w))) else None
            st = packs[key]
            if st is None:
                continue
            x = torch.randn((m, w.shape[1]), device=w.device).to(torch.bfloat16)
            x[0].zero_()
            x[0, 5] = 1.0
            y = _run_xa(mod, x, st, tac)
            err = _rel_err(y.double(), x.double() @ w.double().T)
            probe = torch.equal(y[0].float(), w[:, 5].float())  # x row 0 = one-hot column 5: every weight, escapes included, exact
            rep = all(torch.equal(_run_xa(mod, x, st, tac), y) for _ in range(3))
            if _chk(("xa", layer, m, row[4] == "xa_kc512"), err < 5e-3 and probe and rep, [(x, y)], w, layer):
                _set_ready(state, [row], lambda r, mm: (mod, st, tac))
    torch.cuda.synchronize()
def _run_xa(mod, x, st, tac):
    """xa launch of tactic tac on pack st: x [m, K] -> BF16 [m, N]."""
    out = torch.empty((x.shape[0], st["rsc"].shape[0]), dtype=torch.bfloat16, device=x.device)
    mod.xa_run(x, st["W"], st["rsc"], st["eoff"], st["etab"], out, *tac[:7], int(tac[7]), st["gmap"], st["ebal"])
    return out
def launch_xa(x, n, state, arg):
    """xa on its row's pack: arg = (module, pack, tactic)."""
    mod, st, tac = arg
    return _run_xa(mod, x.contiguous(), st, tac)
# rq: pooler / qkv_gate m128 GEMM (rq128, rq128_ring4) and unpooler m128 (rqcl) on the lossless 12-bit pack + escapes: wgmma, split-K
# over KS CTAs per 128-row block, one template rq<ST, Reduce> (ST: W / x ring stages; RqEsc8<Reduce>: 8 escape slots per lane, the
# rqrun v + 16 instance for weight draws past 4 escapes on one lane). Reduce combines the block's KS FP32 partials:
#   RqWorkspaceReduce (rq128, rq128_ring4): each CTA TMA reduce-adds its FP32 partial into an FP32 workspace (zero at rest); after a
#   bounded arrival poll on the block's KS CTAs it rounds its row slice of the sum to BF16 into out and stores the slice back
#   as zero; the last departure resets the counters.
#   RqBf16AddReduce (rqb128, rqb128_ring4; RqBf16AddReduce32 = rqb32, NT 32, m64n32k16): in-kernel zeroing of out (each CTA its 1/KS token slice; a released counter, polled
#   to KS, bounded), then each CTA rounds its FP32 partial to BF16 and TMA reduce-adds it (BF16 add) into out. Needs the
#   NB x KS grid co-resident (rq_go: -48 otherwise); the last poller resets the counters.
#   RqClusterReduce (rqcl): the 2 CTAs of a block are one (1, 2, 1) cluster; each rank owns half the tokens, st.async's the
#   other half of its FP32 partial (BF16 pairs when BP: BF16P) into its peer's shared memory (complete_tx on the peer's receive barrier, waited with a
#   bounded try_wait.parity.acquire.cluster that traps on expiry), sums the two partials in FP32 in rank order, rounds once to BF16 and
#   TMA-stores. No workspace, counters or exit barrier. Clusters are independent, so a second wave would only
#   be slower: prepare enables rqcl only when all NB clusters fit at once (one wave).
#   RqPairReduce (rqph, pooler m128, KS 4): two (1, 2, 1) clusters per block; each pair reduces in its cluster as rqcl does, then
#   pair 0 (ks 0 / 1, the lower cluster ids) stores its pair sum to a private FP32 buffer and releases a flag, pair 1 (ks 2 / 3)
#   acquires it (bounded, trap on expiry), adds, rounds once to BF16 and TMA-stores. Writers never wait on another cluster and
#   are dispatched no later than their waiters; prepare enables rqph only when all 2 NB clusters fit at once.
# The first W and x stages are issued before __syncthreads; the epilogue slab has its own shared-memory region, so no CTA-wide
# bar.sync 1; a W slot is released after the wgmma its decode fed; the W pack is stage-major (consecutive stages of the CTAs in one K slice are contiguous).
RQ_INSTANCE = {"rq128": 0, "rq128_ring4": 1, "rqcl": 2, "rqph": 4, "rqb128": 6, "rqb128_ring4": 7, "rqb32": 8}  # route -> the instance rqrun's switch launches
RQCL_FIT = 3  # rqrun instance 3: how many clusters of instance 2 fit at once (it launches nothing)
RQPH_FIT = 5  # rqrun instance 5: how many clusters of instance 4 fit at once (it launches nothing)
RQPH_SKEW = 2  # = RqPairReduce::SKEW in RQ_SRC: K stages moved from each pair-0 CTA to each pair-1 CTA
RQ128_TOL = {1: 4e-3, 2: 5e-3, 3: 6e-3, 4: 6e-3, 5: 7e-3, 6: 7e-3, 7: 8e-3, 8: 8e-3, 9: 8e-3}
RQ_CPP = r"""#include <torch/extension.h>
int64_t rqrun(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, torch::Tensor);"""
# One rq module; rqrun's `switch (v)` picks the instance (RQ_INSTANCE, RQCL_FIT, RQPH_FIT).
RQ_SRC = MODULE_PRELUDE + r"""

#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>
struct alignas(64) RqTmap { unsigned long long v[16]; };
struct RqP {
  const uint8_t* W;                  // packed [NB][KC][8 tiles][1536]
  const uint32_t* esc2;              // per-(warp,lane) escape cursors [KS][NB][8][32][4], sentinel-terminated
  __nv_bfloat16* out;                // [m][N] BF16, written by the Reduce tag's epilogue (store, or BF16 reduce-add into the zeroed out)
  int* cnt;                          // [2][NB] arrival (RqBf16AddReduce: zero-done) / departure counters; rqph: hand-off flags; zero between launches
  int m, N, K, KC, NB;
  uint32_t Tb;
  float* ws;  // FP32 split-K workspace [m][N], zero at rest
};
__device__ __forceinline__ void rq_wait(uint32_t b, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nRQ_W_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra RQ_W_%=;\n}\n" :: "r"(b), "r"(ph) : "memory");
}
""" + MBAR_ARRIVE + MBAR_EXPECT + r"""// relaxed (non-release) arrive. The x/W slots are only ever *read* by the consumer (LDS + wgmma, the latter
// retired by wait_group), so the release ordering of the default arrive -- which makes the arrive wait for the LDS just
// issued -- is not needed.
__device__ __forceinline__ void rq_arrive_r(uint32_t b) { asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory"); }
""" + DEVICE_WAIT_CL + r"""__device__ __forceinline__ void rq_bulkh(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n" :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void rq_tileh(uint32_t dst, const RqTmap* tm, int k0, int r0, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;\n"
               :: "r"(dst), "l"((unsigned long long)tm), "r"(k0), "r"(r0), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ uint4 rq_lds(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory"); return v;
}
""" + DEVICE_PRMT + r"""// Escape cursor: each thread holds its own escape entries (entry = stage << 17 | lane << 12 | reg << 8 | half << 7 | xor7),
// sorted by stage, in E (head E.x; hs = E.x >> 17 kept pre-shifted; empty = ~0u). Per stage the 12-bit codes give the 8 hi-byte
// words H (rq_hi8), the stage's escapes patch H (rq_fixp8), then 16 PRMTs build the bf16 A fragment (rq_prmtA):
// A[2i] = PRMT(lo, H[i], 0x5140), A[2i + 1] = PRMT(lo, H[i], 0x7362), so entry (reg, half) patches H[reg >> 1], byte
// (reg & 1) * 2 + half: 8 predicated XORs instead of 16, under a warp-uniform __any_sync
// branch (asm volatile: neither if-converted nor hoisted, so wgmma.fence has nothing to wait for).
__device__ __forceinline__ void rq_adv(uint4& E, uint32_t& hs) { E.x = E.y; E.y = E.z; E.z = E.w; E.w = ~0u; hs = E.x >> 17; }
// rq_hi8: the 8 words in 3 ops per C word. C - (C & 0x78787878) == C & 0x87878787 (no borrow);
// rotr(C & 0x78787878, 4) == rotr(C, 4) & 0x87878787. SASS: LOP3, IADD3 (C - Y + Tb), LEA.HI (funnel Y:Y << 28, + Tb).
__device__ __forceinline__ void rq_hi8_d(uint32_t C, uint32_t Tb, uint32_t* H) {
  const uint32_t Y = C & 0x78787878u;
  H[0] = C - Y + Tb; H[1] = __funnelshift_r(Y, Y, 4) + Tb;
}
__device__ __forceinline__ void rq_hi8(const uint4& c, uint32_t Tb, uint32_t* H) {
  rq_hi8_d(c.x, Tb, H); rq_hi8_d(c.y, Tb, H + 2); rq_hi8_d(c.z, Tb, H + 4); rq_hi8_d(c.w, Tb, H + 6);
}
__device__ __forceinline__ void rq_prmtA(const uint4& q0, const uint4& q1, const uint32_t* H, uint32_t* A) {
  A[0] = prmt(q0.x, H[0], 0x5140); A[1] = prmt(q0.x, H[0], 0x7362);
  A[2] = prmt(q0.y, H[1], 0x5140); A[3] = prmt(q0.y, H[1], 0x7362);
  A[4] = prmt(q0.z, H[2], 0x5140); A[5] = prmt(q0.z, H[2], 0x7362);
  A[6] = prmt(q0.w, H[3], 0x5140); A[7] = prmt(q0.w, H[3], 0x7362);
  A[8] = prmt(q1.x, H[4], 0x5140); A[9] = prmt(q1.x, H[4], 0x7362);
  A[10] = prmt(q1.y, H[5], 0x5140); A[11] = prmt(q1.y, H[5], 0x7362);
  A[12] = prmt(q1.z, H[6], 0x5140); A[13] = prmt(q1.z, H[6], 0x7362);
  A[14] = prmt(q1.w, H[7], 0x5140); A[15] = prmt(q1.w, H[7], 0x7362);
}
__device__ __forceinline__ void rq_xor8(uint32_t* H, uint32_t nx) {
  const uint32_t r = (nx >> 8) & 15u;
  const uint32_t xr = (nx & 0x7fu) << (16 * (r & 1u) + 8 * ((nx >> 7) & 1u));
  const uint32_t ri = r >> 1;
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "setp.eq.u32 p, %8, 0;\n\t@p xor.b32 %0, %0, %9;\n\t"
      "setp.eq.u32 p, %8, 1;\n\t@p xor.b32 %1, %1, %9;\n\t"
      "setp.eq.u32 p, %8, 2;\n\t@p xor.b32 %2, %2, %9;\n\t"
      "setp.eq.u32 p, %8, 3;\n\t@p xor.b32 %3, %3, %9;\n\t"
      "setp.eq.u32 p, %8, 4;\n\t@p xor.b32 %4, %4, %9;\n\t"
      "setp.eq.u32 p, %8, 5;\n\t@p xor.b32 %5, %5, %9;\n\t"
      "setp.eq.u32 p, %8, 6;\n\t@p xor.b32 %6, %6, %9;\n\t"
      "setp.eq.u32 p, %8, 7;\n\t@p xor.b32 %7, %7, %9;\n\t}"
      : "+r"(H[0]), "+r"(H[1]), "+r"(H[2]), "+r"(H[3]), "+r"(H[4]), "+r"(H[5]), "+r"(H[6]), "+r"(H[7])
      : "r"(ri), "r"(xr));
}
__device__ __forceinline__ void rq_fixp8(uint32_t* H, int seq, uint4& E, uint32_t& hs) {
  while (__any_sync(0xffffffffu, hs == (uint32_t)seq)) {
    if (hs == (uint32_t)seq) { rq_xor8(H, E.x); rq_adv(E, hs); }
  }
}
// rq_fixp8 with 8 slots per lane (RqEsc8): F holds slots 4 .. 7 and refills E.w after each advance
__device__ __forceinline__ void rq_fixp8_8(uint32_t* H, int seq, uint4& E, uint4& F, uint32_t& hs) {
  while (__any_sync(0xffffffffu, hs == (uint32_t)seq)) {
    if (hs == (uint32_t)seq) { rq_xor8(H, E.x); rq_adv(E, hs); E.w = F.x; F = make_uint4(F.y, F.z, F.w, ~0u); }
  }
}
__device__ __forceinline__ uint64_t rq_desc(uint32_t saddr) {  // K-major SW128: LBO 1, SBO 1024 B, base offset 0
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void rq_facc(float (&D)[64]) {
#pragma unroll
  for (int i = 0; i < 64; i++) asm volatile("" : "+f"(D[i]) :: "memory");
}
__device__ __forceinline__ void rq_fa(uint32_t (&A)[16]) {
#pragma unroll
  for (int i = 0; i < 16; i++) asm volatile("" : "+r"(A[i]) :: "memory");
}
__device__ __forceinline__ uint32_t rq_pk(float lo, float hi) {  // inline cvt: __float2bfloat16 serialises the RS pipeline
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}
__device__ __forceinline__ uint32_t rq_pkp(float lo, float hi) {  // split-K partial -> BF16 pair (BF16P)
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}
__device__ __forceinline__ float2 rq_upp(uint32_t u) {  // BF16 pair -> FP32 (exact)
  return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
}
__device__ __forceinline__ void rq_wgmma(float (&D)[64], const uint32_t* a, uint64_t desc, int scd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
    : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7]), "+f"(D[8]), "+f"(D[9]), "+f"(D[10]), "+f"(D[11]), "+f"(D[12]), "+f"(D[13]), "+f"(D[14]), "+f"(D[15]), "+f"(D[16]), "+f"(D[17]), "+f"(D[18]), "+f"(D[19]), "+f"(D[20]), "+f"(D[21]), "+f"(D[22]), "+f"(D[23]), "+f"(D[24]), "+f"(D[25]), "+f"(D[26]), "+f"(D[27]), "+f"(D[28]), "+f"(D[29]), "+f"(D[30]), "+f"(D[31]), "+f"(D[32]), "+f"(D[33]), "+f"(D[34]), "+f"(D[35]), "+f"(D[36]), "+f"(D[37]), "+f"(D[38]), "+f"(D[39]), "+f"(D[40]), "+f"(D[41]), "+f"(D[42]), "+f"(D[43]), "+f"(D[44]), "+f"(D[45]), "+f"(D[46]), "+f"(D[47]), "+f"(D[48]), "+f"(D[49]), "+f"(D[50]), "+f"(D[51]), "+f"(D[52]), "+f"(D[53]), "+f"(D[54]), "+f"(D[55]), "+f"(D[56]), "+f"(D[57]), "+f"(D[58]), "+f"(D[59]), "+f"(D[60]), "+f"(D[61]), "+f"(D[62]), "+f"(D[63])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scd));
}
__device__ __forceinline__ void rq_facc(float (&D)[16]) {
#pragma unroll
  for (int i = 0; i < 16; i++) asm volatile("" : "+f"(D[i]) :: "memory");
}
__device__ __forceinline__ void rq_wgmma(float (&D)[16], const uint32_t* a, uint64_t desc, int scd) {  // NT 32: m64n32k16
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\nwgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
    : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7]), "+f"(D[8]), "+f"(D[9]), "+f"(D[10]), "+f"(D[11]), "+f"(D[12]), "+f"(D[13]), "+f"(D[14]), "+f"(D[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scd));
}


template <int ST, int NTT>
struct RqC {
  static constexpr int NT = NTT, XB = NT * 128, WB = 12288, ND = NT / 2;
  static constexpr int SMEM = 1024 + ST * (XB + WB) + 24 * ST + 1024 + 4 * XB;  // own epilogue slab (FP32: 2 x XB per WG)
};

// Ring: ST k64 slots, slot i = x tile (XB, 1024-aligned) in the x ring + 12 KB W chunk in the W ring. ONE full barrier
// per slot (count 2: the W lane and the x lane each arrive.expect_tx their own bytes), a W empty barrier
// (released by every math lane once the wgmma its decode fed is issued) and an x empty barrier (released after
// the wait_group that retires the slot's wgmmas). The W lane may refill a slot before the x lane: its next arrive on the
// slot's full barrier can only happen after the consumers saw the current phase complete (they LDS after the full wait),
// so phases never mix. Consumers run one k64 stage per round: one full wait, one wgmma.fence, 4 wgmma, one commit,
// one wait_group 1.
// Split-K reduce of rq<ST, Reduce> (the Reduce tag; the KS CTAs of a 128-row block each hold one FP32 partial):
// RqWorkspaceReduce (rq128, rq128_ring4): every CTA TMA reduce-adds its FP32 partial into the FP32 workspace (zero at rest); after a
//   bounded arrival poll on the block's KS CTAs it rounds its 1/KS row slice to BF16 into out and stores the slice back as
//   zero. The NB x KS grid must be co-resident (the poll traps otherwise). tr = the workspace map.
// RqClusterReduce (rqcl, KS = CLUSTER = 2): the KS CTAs of a row block are one (1, KS, 1) cluster. Rank r owns tokens [r NT / KS,
//   (r + 1) NT / KS) of the block's 128 x NT tile (= D[r KD .. (r + 1) KD) of every math thread): each thread st.async's its
//   other KD-blocks into the owners' slabs (FP32, or BF16 pairs when BP; complete_tx on the owner's rbar), sums the KS partials
//   of its own block in FP32 in rank order, rounds once to BF16 and TMA-stores it through the out map. No workspace, counters, zero pass or exit barrier: a
//   rank reads only its own slab, after its rbar wait has seen every peer's bytes land.
struct RqWorkspaceReduce { static constexpr int CLUSTER = 0, PAIRS = 1, SKEW = 0; static constexpr bool BF = false; static constexpr bool BP = false; static constexpr int CAPT = 4; static constexpr int NT = 128; };
struct RqClusterReduce { static constexpr int CLUSTER = 2, PAIRS = 1, SKEW = 0; static constexpr bool BF = false; static constexpr bool BP = true; static constexpr int CAPT = 4; static constexpr int NT = 128; };
// RqBf16AddReduce (rqb128, rqb128_ring4): warps PW + 2 / PW + 3 zero this CTA's 1/KS token slice of the block's 128 out columns and
//   release the block's zero counter; once it reads KS (bounded poll, trap on expiry) each math WG rounds its FP32 partial to BF16
//   and TMA reduce-adds it (BF16 add) into out. The NB x KS grid must be co-resident (rq_go checks). tr = the out map (NT / 2 tokens).
struct RqBf16AddReduce { static constexpr int CLUSTER = 0, PAIRS = 1, SKEW = 0; static constexpr bool BF = true; static constexpr bool BP = false; static constexpr int CAPT = 4; static constexpr int NT = 128; };
struct RqBf16AddReduce32 { static constexpr int CLUSTER = 0, PAIRS = 1, SKEW = 0; static constexpr bool BF = true; static constexpr bool BP = false; static constexpr int CAPT = 4; static constexpr int NT = 32; };  // rqb32
// RqPairReduce (rqph, KS = 4): two (1, 2, 1) clusters per row block, pair 0 (ks 0 / 1) hands its pair sum to pair 1 (ks 2 / 3)
// through p.ws (a private buffer) and a released flag in p.cnt; pair 1 adds it, rounds once and stores. SKEW: each pair-0 CTA
// runs SKEW fewer K stages and each pair-1 CTA SKEW more, so pair 0's hand-off is published while pair 1 still streams
// (K bound of split ks = ks KC / KS - SKEW min(ks, KS - ks); _rqesc2 uses the same bounds, RQPH_SKEW).
struct RqPairReduce { static constexpr int CLUSTER = 2, PAIRS = 2, SKEW = 2; static constexpr bool BF = false; static constexpr bool BP = false; static constexpr int CAPT = 4; static constexpr int NT = 128; };
// RqEsc8<R>: route R with 8 escape slots per lane (CAPT 8, two uint4 per lane), for weight draws past 4 on one lane
template <class R> struct RqEsc8 : R { static constexpr int CAPT = 8; };
template <class R> using RqEsc4 = R;
template <int ST, class Reduce, int CKC = 0, int CNB = 0>
__global__ void __launch_bounds__(384, 1) rq(const RqP p, const __grid_constant__ RqTmap tx, const __grid_constant__ RqTmap tr) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using C = RqC<ST, Reduce::NT>;
  constexpr int NT = C::NT, XB = C::XB, WB = C::WB, ND = C::ND, CL = Reduce::CLUSTER, PR = Reduce::PAIRS, KD = CL ? ND / CL : ND;
  constexpr int RH = CL != 0 ? 2 : 1;  // receive barriers: one per token half
  constexpr int NW = 8, PW = 8;  // math warps 0 .. NW - 1 (two warpgroups); W lane = warp PW, x lane = PW + 1 (PW + 2: tensor-map prefetch only)
  constexpr bool SM1 = CL != 0 && PR == 1;  // rqcl: W lane = warp PW + 1 (off SMSP 0), x lane = PW, prefetch PW + 2
  constexpr int WL = SM1 ? PW + 1 : PW, XL = SM1 ? PW : PW + 1;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint32_t sbase = ((uint32_t)__cvta_generic_to_shared(smem) + 1023u) & ~1023u;
  if constexpr (CL != 0 && PR != 2) asm volatile("" : "+r"(sbase));  // in a register for the whole kernel
  const uint32_t xring = sbase, wring = sbase + ST * XB, bars = wring + ST * WB;
  const uint32_t full = bars, wempty = bars + 8 * ST, xempty = bars + 16 * ST;
  const uint32_t rbar = bars + 24 * ST;  // cluster forms: RH receive barriers (8 B each, in the slack below the 1024-aligned epilogue slab)
  const uint32_t hbar = rbar + 8 * RH;  // rqph: NW hand-off barriers after them, in the same slack
  const uint32_t zflag = rbar;  // RqBf16AddReduce (CL == 0, no rbar): this CTA's zero-done flag
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nb = (int)blockIdx.x, ks = blockIdx.y, KS = CL != 0 ? CL * PR : (int)gridDim.y;
  const int cb = nb * 128;  // first out column of this CTA
  constexpr int SK = Reduce::SKEW;  // K bound of split k: k KC / KS - SK min(k, KS - k) (0 for the even split)
  constexpr bool CX = CKC != 0;  // exact K: split bounds fold, KCS is even
  const int KC = CX ? CKC : p.KC, NB = CNB ? CNB : p.NB;
  const int s0 = ks * KC / KS - SK * min(ks, KS - ks);
  const int KCS = (ks + 1) * KC / KS - SK * min(ks + 1, KS - ks - 1) - s0;
  static_assert(!CX || (CKC % (2 * KS) == 0 && SK % 2 == 0 && CKC / KS - 2 * SK > ST), "exact K: every split has an even K count above ST");
  // this thread's escape cursor, issued before the producers start the W flood (a load issued after it queues behind the W
  // stream): 16 B per thread, 512 B per warp, coalesced; latency hidden behind the first TMA wait
  constexpr int EC = Reduce::CAPT;  // escape slots per lane: 4 (E4) or 8 (E4, E8)
  uint4 E4 = make_uint4(~0u, ~0u, ~0u, ~0u);
  [[maybe_unused]] uint4 E8 = E4;
  if constexpr (EC == 8) {
    if (warp < NW) {
      const uint4* e = (const uint4*)(p.esc2 + (size_t)(((ks * NB + nb) * 8 + (warp & 7)) * 32 + lane) * 8);
      E4 = e[0]; E8 = e[1];
    }
  } else if (warp < NW)
    E4 = *(const uint4*)(p.esc2 + (size_t)(((ks * NB + nb) * 8 + (warp & 7)) * 32 + lane) * 4);
  uint32_t hs = E4.x >> 17;
  if (tid == WL * 32) {  // the W lane thread inits the barriers and issues stages 0 .. min(ST, KCS) - 1 before __syncthreads
    const uint8_t* src = p.W + ((size_t)s0 * NB + nb) * 12288;
    uint64_t pw = 0, px = 0;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pw));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(px));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full), "r"(2));
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if (KCS > 0) {
      mbar_expect(full, WB);
      mbar_expect(full, XB);
      rq_bulkh(wring, src, WB, full, pw);
      rq_tileh(xring, &tx, s0 * 64, 0, full, px);
    }
    for (int i = 0; i < ST; i++) {
      if (i > 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full + 8 * i), "r"(2));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(wempty + 8 * i), "r"(NW * 32));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(xempty + 8 * i), "r"(NW));
    }
    if constexpr (Reduce::BF) asm volatile("st.shared.u32 [%0], 0;\n" :: "r"(zflag) : "memory");
    if constexpr (CL != 0) {  // each rbar: this arrival + its share of the (KS - 1) peers' bytes, armed before any peer can push
#pragma unroll
      for (int h = 0; h < RH; h++) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(rbar + 8 * h));
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(rbar + 8 * h), "r"((uint32_t)((CL - 1) * NW * 32 * KD * (Reduce::BP ? 2 : 4) / RH)) : "memory");
      }
      if constexpr (PR == 2)  // rqph waiters: one hand-off barrier per math warp (its flag seen by the poll warp)
        for (int j = 0; j < NW; j++) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(hbar + 8 * j));
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    for (int s = 1; s < ST && s < KCS; s++) {
      const int slot = s % ST;  // ring slot of stage s
      mbar_expect(full + 8 * slot, WB);  // two arrivals (count 2), as the W and x lanes would make
      mbar_expect(full + 8 * slot, XB);
      rq_bulkh(wring + slot * WB, src + (size_t)s * NB * 12288, WB, full + 8 * slot, pw);
      rq_tileh(xring + slot * XB, &tx, (s0 + s) * 64, 0, full + 8 * slot, px);
    }
  }
  if (tid == (PW + 2) * 32) asm volatile("prefetch.tensormap [%0];\n" :: "l"((unsigned long long)&tx) : "memory");
  __syncthreads();
  if constexpr (CL != 0) asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");  // this CTA's rbar is initialised
  if (warp >= PW) {  // ---------------- producer warpgroup: W lane (warp PW), x lane (warp PW+1)
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (warp == WL && lane == 0) {
      const uint8_t* src = p.W + ((size_t)s0 * NB + nb) * 12288;
      uint64_t pol = 0;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
      const int se = KCS < ST ? KCS : ST;  // stages 0 .. ST - 1 already issued
      int slot = 0, r = 1;
      for (int s = se; s < KCS; s++) {
        if (s >= ST) rq_wait(wempty + 8 * slot, (r & 1) ^ 1);
        mbar_expect(full + 8 * slot, WB);
        rq_bulkh(wring + slot * WB, src + (size_t)s * NB * 12288, WB, full + 8 * slot, pol);
        if (++slot == ST) { slot = 0; r++; }
      }
    } else if (warp == XL && lane == 0) {
      uint64_t pol = 0;
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
      const int se = KCS < ST ? KCS : ST;  // stages 0 .. ST - 1 already issued
      int slot = 0, r = 1;
      for (int s = se; s < KCS; s++) {
        if (s >= ST) rq_wait(xempty + 8 * slot, (r & 1) ^ 1);
        mbar_expect(full + 8 * slot, XB);
        rq_tileh(xring + slot * XB, &tx, (s0 + s) * 64, 0, full + 8 * slot, pol);
        if (++slot == ST) { slot = 0; r++; }
      }
    }
    if constexpr (Reduce::BF) if (warp >= PW + 2) {  // zeroing: this CTA's 1/KS token slice of its block's 128 out columns
      const int t = tid - (PW + 2) * 32, r0 = ks * p.m / KS, r1 = (ks + 1) * p.m / KS;
      for (int e = t; e < (r1 - r0) * 16; e += 64) {  // 16 x 16 B zero stores per 128-column row
        __nv_bfloat16* d = p.out + (size_t)(r0 + e / 16) * p.N + cb + (e % 16) * 8;
        asm volatile("st.global.v4.u32 [%0], {%1, %1, %1, %1};\n" :: "l"(d), "r"(0) : "memory");
      }
      asm volatile("fence.proxy.async.global;\n" ::: "memory");  // generic zero stores -> the TMA (async proxy) adds
      asm volatile("bar.sync 4, 64;\n" ::: "memory");
      if (t == 0) {  // release this slice, then wait (under the mainloop) until the block's KS CTAs zeroed theirs; bounded
        asm volatile("red.release.gpu.global.add.u32 [%0], 1;\n" :: "l"(p.cnt + nb) : "memory");
        uint32_t c = 0;
        for (int it = 0; it < (1 << 22) && (int)c < KS; it++) {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(c) : "l"(p.cnt + nb) : "memory");
          if ((int)c < KS) __nanosleep(128);
        }
        if ((int)c < KS) asm volatile("trap;");
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
        asm volatile("st.release.cta.shared.u32 [%0], 1;\n" :: "r"(zflag) : "memory");
        // the last of the block's KS pollers resets both counters for the next launch (the kernel boundary orders it)
        if (atomicAdd(p.cnt + NB + nb, 1) == KS - 1) { p.cnt[nb] = 0; p.cnt[NB + nb] = 0; }
      }
    }
    if constexpr (PR == 2) if (warp == PW + 2 && ks >= CL && lane < NW) {  // rqph waiter: lane j polls math warp j's flag for it
      uint32_t me, c = 0;
      asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(me));
      int* const flag = p.cnt + (2 * nb + (int)me) * NW + lane;
      for (int it = 0; it < (1 << 24) && c == 0; it++) asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(c) : "l"(flag) : "memory");
      if (c == 0) asm volatile("trap;");
      asm volatile("st.relaxed.gpu.global.u32 [%0], 0;\n" :: "l"(flag) : "memory");
      mbar_arrive(hbar + 8 * lane);  // release.cta: math warp lane's loads follow its wait on this barrier
    }
    if constexpr (CL != 0 && PR == 1) {  // rqcl: warp PW + 2 + g issues math warpgroup g's per-half TMA stores, then waits their reads
      if (warp >= PW + 2) {
        asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");  // the phase this warp arrived on, before it parks
        const int g = warp - PW - 2;
        uint32_t me;
        asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(me));
        const uint32_t stg = xring + g * XB;
#pragma unroll
        for (int h = 0; h < RH; h++) {
          asm volatile("bar.sync %0, 160;\n" :: "r"(2 + g + 2 * h) : "memory");  // WG g staged (and fenced) half h
          if (lane == 0) {
            const int t0 = (int)me * (NT / CL) + h * (NT / CL / RH);
            asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n"
                         :: "l"((unsigned long long)&tr), "r"(cb + 64 * g), "r"(t0), "r"(stg + t0 * 128) : "memory");
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          }
        }
        if (lane == 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      }
    }
    return;
  }
  // ---------------- math warpgroups: warp w of WG g decodes W rows 64g + 16w .. +15 of the block (= tile 4g + w = warp)
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  const int g = warp >> 2, w = warp & 3;
  uint32_t Tb = p.Tb;
  asm volatile("" : "+r"(Tb));
  uint32_t wl = wring + warp * 1536 + lane * 16;
  asm volatile("" : "+r"(wl));  // held in a register: the LDS address is not rebuilt from tid each stage
  const uint64_t xd0 = rq_desc(xring);
  float D[ND];  // never zero-filled: scale-d 0 on the CTA's first k16 (a generic write would serialise the pipe: ptxas warning C7515)
  uint32_t A0[16], A1[16];  // A of even / odd stages: stage s + 1 decodes while stage s's wgmmas are in flight
#pragma unroll
  for (int i = 0; i < 16; i++) A0[i] = A1[i] = 0u;
  uint4 Q[3];
#pragma unroll
  for (int i = 0; i < 3; i++) Q[i] = make_uint4(0, 0, 0, 0);
  // one k64 stage per round: dec(s) -> issue(s) -> W slot release(s) -> LDS(s + 1) -> wait_group 1 -> x slot release(s - 1)
  auto ldr = [&](int s, int slot, int ph) {  // full wait (slot = s % ST, ph = (s / ST) & 1), LDS of this warp's 48 B per lane
    rq_wait(full + 8 * slot, ph);
    const uint32_t a = wl + slot * WB;
    Q[0] = rq_lds(a); Q[1] = rq_lds(a + 512); Q[2] = rq_lds(a + 1024);
  };
  // W slot release, every lane (count NW * 32), after mma(s): an arrive right after the LDS has no scoreboard wait on them,
  // so the W TMA refill could land while a queued LDS still reads the slot. wrel / xrel keep a one-trip loop over the round's
  // stages: written as a plain `if`, nvcc schedules the K loop differently (PERF: +19 instructions between the first and last HGMMA)
  auto wrel = [&](int s, int slot) {  // slot = s % ST
#pragma unroll
    for (int j = 0; j < 1; j++) {
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // generic reads of the slot before the TMA refill (async proxy)
      mbar_arrive(wempty + 8 * slot);
    }
  };
  auto xrel = [&](int s, int slot) {  // x slot release (slot = s % ST), one relaxed arrive per warp, once the wgmmas that read it retired
    __syncwarp();
    if (lane == 0) {
#pragma unroll
      for (int j = 0; j < 1; j++) rq_arrive_r(xempty + 8 * slot);
    }
  };
  auto dec = [&](int s, uint32_t (&A)[16]) {
    uint32_t H[8];
    rq_hi8(Q[2], Tb, H);
    if constexpr (EC == 8) rq_fixp8_8(H, s, E4, E8, hs); else rq_fixp8(H, s, E4, hs);
    rq_prmtA(Q[0], Q[1], H, A);
  };
  auto mma = [&](int s, uint32_t (&A)[16], int slot) {  // slot = s % ST
    rq_facc(D);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    const uint64_t d = xd0 + (uint64_t)((slot * XB) >> 4);
#pragma unroll
    for (int q = 0; q < 4; q++) rq_wgmma(D, A + 4 * q, d + 2 * q, (s | q) != 0);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    rq_facc(D);
  };
  int xp = 0, sl = 0, ph = 0;  // ring slot of stage s - 1 (x release), ring slot and full-barrier phase of stage s
  auto round = [&](int s, uint32_t (&A)[16], uint32_t (&Ap)[16], bool more) {  // Ap: stage s - 1's A, retired by the wait_group; more: stage s + 1 exists
    dec(s, A);
    mma(s, A, sl);
    wrel(s, sl);  // every LDS of stage s landed (mma(s)'s A operands) -> its W slot is free
    const int nsl = sl + 1 == ST ? 0 : sl + 1, nph = ph ^ (nsl == 0);
    if (more) ldr(s + 1, nsl, nph);
    asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
    rq_fa(Ap);
    if (s > 0) {
      xrel(s - 1, xp);
      xp = xp + 1 == ST ? 0 : xp + 1;
    }
    sl = nsl;
    ph = nph;
  };
  ldr(0, 0, 0);
  round(0, A0, A1, CX || 1 < KCS);
  int s = 1;
#pragma unroll 1
  for (; s + 1 < KCS; s += 2) { round(s, A1, A0, true); round(s + 1, A0, A1, CX || s + 2 < KCS); }
  if (CX) round(s, A1, A0, false);
  else if (s < KCS) round(s, A1, A0, false);
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  rq_facc(D);
  rq_fa(A0); rq_fa(A1);
  xrel(KCS - 1, (KCS - 1) % ST);
  if constexpr (CL != 0) {  // ---------------- epilogue: cluster reduce of the KS partials, BF16 TMA store of this rank's tokens
    static_assert(NW == 8 && KD % 8 == 0 && NT % (16 * CL) == 0, "RqClusterReduce: full 128-row tile, 16-token stmatrix steps");
    // receive slots: [sender slot j = rank - (rank > owner)][KD / 4][256 math threads] x 16 B in the epilogue slab (above rbar)
    const uint32_t slab = ((PR == 2 ? hbar + 8 * NW : rbar + 8 * RH) + 1023u) & ~1023u, mt = (uint32_t)(g * 128 + w * 32 + lane);
    uint32_t me;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(me));
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");  // every peer's rbar is initialised
#pragma unroll
    for (int q = 0; q < CL; q++) {
      if (q == (int)me) continue;
      uint32_t ra, rb;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(ra) : "r"(slab + ((me - (me > (uint32_t)q)) * (KD / 4) * 256 + mt) * (Reduce::BP ? 8 : 16)), "r"(q));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rb) : "r"(rbar), "r"(q));
#pragma unroll
      for (int v = 0; v < KD / 4; v++) {
        if constexpr (Reduce::BP)  // BF16P: the FP32 partial sent as 16-bit pairs (8 B per float4 group); the receiver widens it
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];\n"
                       :: "r"(ra + v * 256 * 8), "r"(rq_pkp(D[q * KD + 4 * v], D[q * KD + 4 * v + 1])),
                          "r"(rq_pkp(D[q * KD + 4 * v + 2], D[q * KD + 4 * v + 3])), "r"(rb + 8 * (v / (KD / 4 / RH))) : "memory");
        else
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
                       :: "r"(ra + v * 256 * 16), "f"(D[q * KD + 4 * v]), "f"(D[q * KD + 4 * v + 1]), "f"(D[q * KD + 4 * v + 2]),
                          "f"(D[q * KD + 4 * v + 3]), "r"(rb + 8 * (v / (KD / 4 / RH))) : "memory");
      }
    }
    static_assert(CL == 2, "two-rank sum: own + peer");
    float P[KD], S[KD];
    auto sumv = [&](int v0, int v1) {  // float4 groups v0 .. v1 - 1: the peer's partial (sender slot 0), every LDS before the first add
#pragma unroll
      for (int v = v0; v < v1; v++) {
        if constexpr (Reduce::BP) {
          uint32_t u0, u1;
          asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];\n" : "=r"(u0), "=r"(u1) : "r"(slab + (v * 256 + mt) * 8) : "memory");
          const float2 a = rq_upp(u0), b = rq_upp(u1);
          P[4 * v] = a.x; P[4 * v + 1] = a.y; P[4 * v + 2] = b.x; P[4 * v + 3] = b.y;
        } else {
          asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(P[4 * v]), "=f"(P[4 * v + 1]), "=f"(P[4 * v + 2]), "=f"(P[4 * v + 3])
                       : "r"(slab + (v * 256 + mt) * 16) : "memory");
        }
      }
#pragma unroll
      for (int i = 4 * v0; i < 4 * v1; i++) S[i] = (me ? D[KD + i] : D[i]) + P[i];  // = the rank-order sum: one FP32 add of the same two terms
    };
    const uint32_t stg = xring + g * XB;  // SW128 [NT tok][64 n] BF16, as the out map's box
    const int j8 = lane >> 3, rr = lane & 7;
    auto stm = [&](int pq) {  // 16 tokens per stmatrix.x4: tokens 16 pp .. + 15 = S[8 pq .. + 7]
      const int pp = (int)me * (KD / 8) + pq, i = 2 * pp + (j8 >> 1), ch = 2 * w + (j8 & 1), tok = 8 * i + rr;
      const uint32_t a = stg + tok * 128 + ((ch ^ rr) << 4);
      const uint32_t r0 = rq_pk(S[8 * pq], S[8 * pq + 1]), r1 = rq_pk(S[8 * pq + 2], S[8 * pq + 3]);
      const uint32_t r2 = rq_pk(S[8 * pq + 4], S[8 * pq + 5]), r3 = rq_pk(S[8 * pq + 6], S[8 * pq + 7]);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
    };
    if constexpr (PR == 2) {  // pair hand-off: pair 0 (ks 0 / 1, the lower cluster ids) publishes, pair 1 (ks 2 / 3) adds and stores
      int* const flag = p.cnt + (2 * nb + (int)me) * NW + warp;  // per (block, owner rank, math warp), zero at rest
      float4* const hb = (float4*)p.ws + (size_t)(2 * nb + (int)me) * (KD / 4) * 256 + mt;  // pair 0's sums, [KD / 4][256 threads] float4
      uint2* const hb2 = (uint2*)p.ws + (size_t)(2 * nb + (int)me) * (KD / 4) * 256 + mt;  // BF16P: the same sums as 16-bit pairs
#pragma unroll
      for (int h = 0; h < RH; h++) {  // token half h: its receive barrier, its sums; a writer stores them while half h + 1 lands
        wait_cl(rbar + 8 * h);
        sumv(h * (KD / 4 / RH), (h + 1) * (KD / 4 / RH));
        if (ks < CL) {
#pragma unroll
          for (int v = h * (KD / 4 / RH); v < (h + 1) * (KD / 4 / RH); v++) {
            if constexpr (Reduce::BP)  // BF16P: pair 0's FP32 sum handed over as 16-bit pairs
              __stcg(hb2 + v * 256, make_uint2(rq_pkp(S[4 * v], S[4 * v + 1]), rq_pkp(S[4 * v + 2], S[4 * v + 3])));
            else
              __stcg(hb + v * 256, make_float4(S[4 * v], S[4 * v + 1], S[4 * v + 2], S[4 * v + 3]));
          }
        }
      }
      if (ks < CL) {  // writer: never waits on another cluster
        __syncwarp();  // this warp's stores precede its lane 0's release
        if (lane == 0) asm volatile("st.release.gpu.global.u32 [%0], 1;\n" :: "l"(flag) : "memory");
      } else {  // waiter: its writer's cluster id is lower; bounded poll, trap on expiry; reset the flag for the next launch
        rq_wait(hbar + 8 * warp, 0);  // the poll warp saw the writer warp's flag (acquire.cta of its release.cta arrive)
        float4 T[KD / 4];  // this warp's slice of pair 0's sums, in flight across the barrier
#pragma unroll
        for (int v = 0; v < KD / 4; v++) {
          if constexpr (Reduce::BP) {
            const uint2 u = __ldcg(hb2 + v * 256);
            const float2 a = rq_upp(u.x), b = rq_upp(u.y);
            T[v] = make_float4(a.x, a.y, b.x, b.y);
          } else {
            T[v] = __ldcg(hb + v * 256);
          }
        }
        asm volatile("bar.sync 7, %0;\n" :: "r"(NW * 32) : "memory");  // both WGs retired every wgmma (x ring staging)
#pragma unroll
        for (int h = 0; h < RH; h++) {  // token half h: (k2 + k3) + (k0 + k1), stmatrix and TMA store while half h + 1's loads land
#pragma unroll
          for (int v = h * (KD / 4 / RH); v < (h + 1) * (KD / 4 / RH); v++) {
            S[4 * v] += T[v].x; S[4 * v + 1] += T[v].y; S[4 * v + 2] += T[v].z; S[4 * v + 3] += T[v].w;
          }
#pragma unroll
          for (int pq = h * (KD / 8 / RH); pq < (h + 1) * (KD / 8 / RH); pq++) stm(pq);
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
          if (w == 0 && lane == 0) {
            const int t0 = (int)me * (NT / CL) + h * (NT / CL / RH);
            asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n"
                         :: "l"((unsigned long long)&tr), "r"(cb + 64 * g), "r"(t0), "r"(stg + t0 * 128) : "memory");
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          }
        }
        if (w == 0 && lane == 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      }
    } else {  // rqcl: one receive barrier per token half; the first half's sums and stmatrix run while the second half lands
      asm volatile("bar.sync 7, %0;\n" :: "r"(NW * 32) : "memory");  // both WGs retired every wgmma: the x ring is free for staging
#pragma unroll
      for (int h = 0; h < RH; h++) {
        wait_cl(rbar + 8 * h);
        sumv(h * (KD / 4 / RH), (h + 1) * (KD / 4 / RH));
#pragma unroll
        for (int pq = h * (KD / 8 / RH); pq < (h + 1) * (KD / 8 / RH); pq++) stm(pq);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("bar.arrive %0, 160;\n" :: "r"(2 + g + 2 * h) : "memory");  // warp PW + 2 + g stores this half
      }
    }
  } else if constexpr (Reduce::BF) {
  // ---------------- epilogue: FP32 partial -> BF16 (stmatrix.trans) -> own SW128 slab [NT tok][64 n] -> TMA reduce-add into out
    const uint32_t slab = ((bars + 24 * ST + 1023u) & ~1023u) + g * XB;
    const int j8 = lane >> 3, rr = lane & 7;
    auto stm = [&](int pp) {  // tokens 16 pp .. + 15 = D[8 pp .. + 7] of this warp's 16 columns
      const int i = 2 * pp + (j8 >> 1), ch = 2 * w + (j8 & 1), tok = 8 * i + rr;
      const uint32_t a = slab + tok * 128 + ((ch ^ rr) << 4);
      const uint32_t r0 = rq_pk(D[8 * pp], D[8 * pp + 1]), r1 = rq_pk(D[8 * pp + 2], D[8 * pp + 3]);
      const uint32_t r2 = rq_pk(D[8 * pp + 4], D[8 * pp + 5]), r3 = rq_pk(D[8 * pp + 6], D[8 * pp + 7]);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
    };
    auto red = [&](int t0) {  // tokens t0 .. t0 + NT / 2 - 1 of this WG's 64 columns (slab rows are 128 B: t0 * 128 is 1024-aligned)
      asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n"
                   :: "l"((unsigned long long)&tr), "r"(cb + 64 * g), "r"(t0), "r"(slab + t0 * 128) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    };
#pragma unroll
    for (int h = 0; h < 2; h++) {  // token half h: stmatrix while half h - 1's add is in flight
#pragma unroll
      for (int pp = h * NT / 32; pp < (h + 1) * NT / 32; pp++) stm(pp);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // generic slab writes -> the TMA read
      asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
      if (w == 0 && lane == 0) {
        if (h == 0) {  // the block's out slices are zero: acquire the zeroing warp's flag (bounded, trap), then order it for the TMA
          uint32_t f = 0;
          for (int it = 0; it < (1 << 24) && !f; it++) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\n" : "=r"(f) : "r"(zflag) : "memory");
          if (!f) asm volatile("trap;");
          asm volatile("fence.proxy.async.global;\n" ::: "memory");
        }
        red(h * NT / 2);
      }
    }
    if (w == 0 && lane == 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");  // the slab outlives its reads
  } else {
  // ---------------- epilogue: FP32 partial -> SW128 slab -> TMA reduce-add into ws -> arrival poll -> BF16 row slice into out
    const uint32_t slab = ((bars + 24 * ST + 1023u) & ~1023u) + g * 2 * XB;  // FP32 slab: 2 column halves x [NT tok][32 col], SW128
#pragma unroll
    for (int k = 0; k < ND; k++) {  // D[k] = (W row 16 w + 8 ((k >> 1) & 1) + lane / 4, token 8 (k >> 2) + 2 (lane & 3) + (k & 1)) of the WG's 64 x NT tile
      const int tok = 8 * (k >> 2) + 2 * (lane & 3) + (k & 1), c = 16 * (w & 1) + 8 * ((k >> 1) & 1) + (lane >> 2);
      const uint32_t a = slab + (w >> 1) * XB + tok * 128 + ((((c >> 2) ^ tok) & 7) << 4) + (c & 3) * 4;
      asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(a), "f"(D[k]) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
    if (w == 0 && lane == 0) {  // the WG's FP32 partial added into the workspace; wait until the adds are performed (not only the slab read)
#pragma unroll
      for (int h = 0; h < 2; h++)
        asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n"
                     :: "l"((unsigned long long)&tr), "r"(cb + 64 * g + 32 * h), "r"(0), "r"(slab + h * XB) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
      asm volatile("fence.proxy.async.global;\n" ::: "memory");
    }
    asm volatile("bar.sync 7, %0;\n" :: "r"(NW * 32) : "memory");  // both WGs' adds performed
    // this CTA's row slice (32-bit: ks < 64, m <= NT): warp v of the 8 math warps takes rows r0 + v, r0 + v + NW, ..., lane l columns
    // cb + 4 l .. + 3 (512 B per row, coalesced); offsets formed here, before the arrival wait, from fresh special-register reads (volatile: not
    // hoisted above the K loop, where they would add live registers)
    uint32_t tq, kq;
    asm volatile("mov.u32 %0, %%tid.x;\n" : "=r"(tq));
    asm volatile("mov.u32 %0, %%ctaid.y;\n" : "=r"(kq));
    const int r0 = (int)kq * p.m / KS, nr = ((int)kq + 1) * p.m / KS - r0, wv = (int)(tq >> 5);
    const size_t o0 = (size_t)(r0 + wv) * p.N + cb + (tq & 31) * 4, os = (size_t)NW * p.N;
    int* const arr = p.cnt + blockIdx.x;  // the block's arrivals; departures at arr[gridDim.x]
    if (tid == 0) {  // arrive, then wait for the block's KS CTAs (the grid must be co-resident); bounded, trap on timeout
      asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
      asm volatile("red.release.gpu.global.add.u32 [%0], 1;\n" :: "l"(arr) : "memory");
      uint32_t c = 0;
      for (int it = 0; it < (1 << 24) && (int)c < KS; it++) asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(c) : "l"(arr) : "memory");
      if ((int)c < KS) asm volatile("trap;");
    }
    asm volatile("bar.sync 7, %0;\n" :: "r"(NW * 32) : "memory");  // tid 0's acquire, then this barrier: the workspace sums are visible
    const int dep = tid == 0 ? atomicAdd(arr + gridDim.x, 1) : 0;  // every CTA has seen KS arrivals before it departs
    // this CTA's 1/KS row slice of the block's FP32 sum: one BF16 rounding into out; the slice is stored back as zero for the next launch
#pragma unroll 1
    for (int u0 = 0; wv + NW * u0 < nr; u0 += 8) {
      float4 v[8];
#pragma unroll
      for (int u = 0; u < 8; u++)
        v[u] = wv + NW * (u0 + u) < nr ? __ldcg((const float4*)(p.ws + o0 + (u0 + u) * os)) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int u = 0; u < 8; u++) {
        if (wv + NW * (u0 + u) < nr) {
          const size_t o = o0 + (u0 + u) * os;
          asm volatile("st.global.v2.b32 [%0], {%1, %2};\n" :: "l"(p.out + o), "r"(rq_pk(v[u].x, v[u].y)), "r"(rq_pk(v[u].z, v[u].w)) : "memory");
          __stcg((float4*)(p.ws + o), make_float4(0.f, 0.f, 0.f, 0.f));
        }
      }
    }
    if (tid == 0 && dep == KS - 1) { arr[0] = 0; arr[gridDim.x] = 0; }  // the last departure resets both counters for the next launch
  }
#endif
}

""" + TMAP_HOST + TMAP_BF16_2D + r"""static_assert(sizeof(CUtensorMap) == sizeof(RqTmap), "CUtensorMap size");
// 2D bf16 map: dims {inner, outer}, box {64, box_outer}, 128B swizzle; out-of-range rows read as 0 and are not written
static int rq_map(RqTmap* tm, const void* ptr, int64_t inner, int64_t outer, int box_outer) {
  if (((uintptr_t)ptr) % 16 || (inner * 2) % 16 || box_outer < 1 || box_outer > 256) return -21;
  const int r = tmap_bf16_2d((CUtensorMap*)tm, ptr, inner, outer, box_outer);
  return r > 0 ? -22 : r;  // -20: no encoder entry point
}
// 2D fp32 map over the workspace: dims {inner, outer}, box {32, box_outer} (128 B rows), 128B swizzle
static int rq_mapf(RqTmap* tm, const void* ptr, int64_t inner, int64_t outer, int box_outer) {
  if (((uintptr_t)ptr) % 16 || (inner * 4) % 16 || box_outer < 1 || box_outer > 256) return -21;
  const cuuint64_t dims[2] = {(cuuint64_t)inner, (cuuint64_t)outer}, strides[1] = {(cuuint64_t)inner * 4};
  const cuuint32_t box[2] = {32, (cuuint32_t)box_outer};
  const int r = tmap_encode((CUtensorMap*)tm, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, ptr, dims, strides, box);
  return r > 0 ? -22 : r;
}
// Launches rq<ST, Reduce> on grid (NB, KS), 384 threads. RqClusterReduce: one (1, KS, 1) cluster per row block (cudaLaunchKernelEx),
// the out map's box is one rank's NT / KS tokens; with `clusters`, it writes how many such clusters fit at once (prepare's
// one-wave check) instead of launching.
template <int ST, class Reduce, int CKC = 0, int CNB = 0>
static int rq_go(RqP& p, torch::Tensor x, torch::Tensor out, int KS, int* clusters = nullptr) {
  using C = RqC<ST, Reduce::NT>;
  constexpr int NT = C::NT, CL = Reduce::CLUSTER;
  auto k = rq<ST, Reduce, CKC, CNB>;
  if (p.m < 1 || p.m > NT || KS < 1 || KS > p.KC || KS > 64) return -4;
  if (CL && KS != CL * Reduce::PAIRS) return -49;
  RqTmap tx, tr;
  int r = rq_map(&tx, x.data_ptr(), p.K, p.m, NT);
  if (r) return r;
  if (CL) {
    if (Reduce::PAIRS > 1 && !p.ws) return -47;
    r = rq_map(&tr, out.data_ptr(), p.N, p.m, NT / CL / 2);  // one box per token half
  } else if (Reduce::BF) {
    if (p.m <= NT / 2) return -46;  // both token halves hold rows
    r = rq_map(&tr, out.data_ptr(), p.N, p.m, NT / 2);
  } else {
    if (!p.ws) return -47;
    r = rq_mapf(&tr, p.ws, p.N, p.m, NT);
  }
  if (r) return r;
  static bool once = false;
  static int fit = 0;  // RqBf16AddReduce: CTAs co-resident at once (its zero poll needs the whole grid resident)
  if (!once) {
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) != cudaSuccess) { cudaGetLastError(); return -6; }
    if constexpr (Reduce::BF) {
      int d = 0, nsm = 0, per = 0;
      if (cudaGetDevice(&d) != cudaSuccess || cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, d) != cudaSuccess ||
          cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, k, 384, C::SMEM) != cudaSuccess) { cudaGetLastError(); return -6; }
      fit = nsm * per;
    }
    once = true;
  }
  if (Reduce::BF && p.NB * KS > fit) return -48;
  if constexpr (CL != 0) {
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1; at[0].val.clusterDim.y = CL; at[0].val.clusterDim.z = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(p.NB, KS); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = C::SMEM;
    cfg.stream = at::cuda::getCurrentCUDAStream(); cfg.attrs = at; cfg.numAttrs = 1;
    if (clusters) {
      if (cudaOccupancyMaxActiveClusters(clusters, k, &cfg) != cudaSuccess) { cudaGetLastError(); return -50; }
      return 0;
    }
    const cudaError_t e = cudaLaunchKernelEx(&cfg, k, p, tx, tr);
    return e == cudaSuccess ? 0 : (int)e;
  } else {
    k<<<dim3(p.NB, KS), dim3(384), C::SMEM, at::cuda::getCurrentCUDAStream()>>>(p, tx, tr);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? 0 : (int)e;
  }
}
template <template <class> class E>
static int64_t rqv(int64_t v, RqP& p, torch::Tensor x, torch::Tensor out, int64_t KS);
int64_t rqrun(int64_t v, torch::Tensor W, torch::Tensor x, torch::Tensor out, torch::Tensor esc2, torch::Tensor cnt, int64_t KS,
              int64_t Tb, torch::Tensor ws) {
  RqP p = {};
  if (W.dim() != 4 || W.size(2) != 8 || W.size(3) != 1536 || x.dim() != 2 || out.dim() != 2 || x.size(0) != out.size(0)) return -10;
  if (x.size(1) != W.size(1) * 64 || out.size(1) != W.size(0) * 128 || x.scalar_type() != at::kBFloat16 || out.scalar_type() != at::kBFloat16) return -11;
  const int64_t nl = KS * W.size(0) * 8;
  if (cnt.numel() < 2 * W.size(0) || cnt.scalar_type() != torch::kInt32) return -13;
  if (esc2.numel() < nl * (v & 16 ? 256 : 128)) return -14;
  p.W = (const uint8_t*)W.data_ptr(); p.esc2 = (const uint32_t*)esc2.data_ptr();
  p.out = (__nv_bfloat16*)out.data_ptr(); p.cnt = cnt.data_ptr<int>();
  p.ws = ws.numel() >= x.size(0) * out.size(1) ? (float*)ws.data_ptr() : nullptr;
  p.m = (int)x.size(0); p.K = (int)x.size(1); p.N = (int)out.size(1); p.KC = (int)W.size(1); p.NB = (int)W.size(0);
  p.Tb = (uint32_t)(Tb & 0xffffffff);
  return v & 16 ? rqv<RqEsc8>(v & 15, p, x, out, KS) : rqv<RqEsc4>(v, p, x, out, KS);
}
template <template <class> class E>
static int64_t rqv(int64_t v, RqP& p, torch::Tensor x, torch::Tensor out, int64_t KS) {
  switch (v) {  // v + 16 (rqrun): the RqEsc8 instance. RQ_INSTANCE (0 rq128, 1 rq128_ring4, 2 rqcl, 4 rqph, 6 rqb128, 7 rqb128_ring4, 8 rqb32); RQCL_FIT / RQPH_FIT: how many such clusters fit at once
    case 0: return rq_go<5, E<RqWorkspaceReduce>>(p, x, out, (int)KS);
    case 1: return rq_go<4, E<RqWorkspaceReduce>>(p, x, out, (int)KS);
    case 2: return p.KC == 64 && p.NB == 64 ? rq_go<5, E<RqClusterReduce>, 64, 64>(p, x, out, (int)KS) : rq_go<5, E<RqClusterReduce>>(p, x, out, (int)KS);
    case 3: {
      int n = 0;
      const int r = p.KC == 64 && p.NB == 64 ? rq_go<5, E<RqClusterReduce>, 64, 64>(p, x, out, (int)KS, &n) : rq_go<5, E<RqClusterReduce>>(p, x, out, (int)KS, &n);
      return r ? r : n;
    }
    case 4: return p.KC == 128 && p.NB == 32 ? rq_go<5, E<RqPairReduce>, 128, 32>(p, x, out, (int)KS) : rq_go<5, E<RqPairReduce>>(p, x, out, (int)KS);
    case 5: {
      int n = 0;
      const int r = p.KC == 128 && p.NB == 32 ? rq_go<5, E<RqPairReduce>, 128, 32>(p, x, out, (int)KS, &n) : rq_go<5, E<RqPairReduce>>(p, x, out, (int)KS, &n);
      return r ? r : n;
    }
    case 6: return rq_go<5, E<RqBf16AddReduce>>(p, x, out, (int)KS);
    case 7: return rq_go<4, E<RqBf16AddReduce>>(p, x, out, (int)KS);
    case 8: return rq_go<5, E<RqBf16AddReduce32>>(p, x, out, (int)KS);
  }
  return -2;
}
"""
_RQ_OS = (0, 8, 16, 24, 4, 12, 20, 28)  # bit position of element i's 3-bit offset in the rq code word
_RQ_SS = (7, 15, 23, 31, 11, 19, 27, 3)  # bit position of element i's sign
def _li_rq():
    """Compiles the rq module (rqrun: the rq128, rq128_ring4, rqcl, rqph and rqb128 / rqb128_ring4 / rqb32 instances)."""
    return load_inline("rq_" + hashlib.sha1((RQ_CPP + RQ_SRC).encode()).hexdigest()[:12], cpp_sources=RQ_CPP, cuda_sources=RQ_SRC, functions=['rqrun'], extra_cuda_cflags=['-gencode=arch=compute_90a,code=sm_90a', '-O3', '-DNDEBUG', '--expt-relaxed-constexpr'], no_implicit_headers=True)
def _rqval(fn, w, m, n, gen, tol):
    """rq check: every one-hot column (x = 8 e_k) exact, then two random inputs within tol (rel. L2, per row 5 tol); -> (ok, why)."""
    K = w.shape[1]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=w.device)
    exact = w[:n].t()
    eye = torch.eye(K, dtype=torch.bfloat16, device=w.device) * 8.0
    for start in range(0, K, m):
        x = eye[start:start + m]
        if x.shape[0] < m:
            x = torch.cat((x, torch.zeros((m - x.shape[0], K), dtype=x.dtype, device=x.device)))
        if fn(x.contiguous(), out) != 0:
            return False, "launch error"
        got = out[: min(m, K - start)]
        want = exact[start:start + got.shape[0]] * 8.0
        if not torch.isfinite(got).all() or not torch.equal(got.float(), want.float()):
            return False, "one-hot mismatch at column %d" % start
    for dist in (1.0, 30.0):
        x = torch.randn((m, K), generator=gen, device=w.device)
        if dist != 1.0:
            x[:, torch.randperm(K, generator=gen, device=w.device)[: K // 100]] *= dist  # K / 100 random columns scaled by dist
        x = x.to(torch.bfloat16)
        o = torch.empty((m, n), dtype=torch.bfloat16, device=w.device)
        fn(x, o)
        ref = x.double() @ w[:n].double().t()
        err = float((o.double() - ref).norm() / ref.norm())
        row = float(((o.double() - ref).norm(dim=-1) / ref.norm(dim=-1).clamp(min=1e-30)).max())
        if not (err <= tol and row <= 5 * tol and torch.isfinite(o).all()):
            return False, "random rel L2 %.2e row %.2e > %.0e" % (err, row, tol)
    return True, "ok %.1e" % err
def _rq_check(route, layer, m, n, w, p, tol):
    """rq's prepare check of launch argument p at m tokens: _rqval (one-hot columns exact, two random inputs within tol), then two
    random inputs whose rows d, d + 8, ... hold one nonzero entry, through _chk; the grid counters must be zero after the launches."""
    dev, K = w.device, w.shape[1]
    fn = lambda xx, oo: _run_rq(p, xx, oo)  # noqa: E731
    gen = torch.Generator(device=dev).manual_seed(12828)
    ok, _ = _rqval(fn, w, m, n, gen, tol)
    torch.cuda.synchronize()
    ok = ok and not int(p["cnt"].abs().sum())
    pairs = []
    for d in range(2):
        x = torch.randn((m, K), generator=gen, device=dev)
        if d:
            x[:, torch.randperm(K, generator=gen, device=dev)[: K // 100]] *= 30.0
        for r in range(d, m, 8):
            x[r] = 0.0
            x[r, (r * 977 + 61 * d) % K] = float(2 ** (3 + r % 5)) * (1 - 2 * (r & 1))
        x = x.to(torch.bfloat16)
        y = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
        ok = ok and fn(x, y) == 0
        pairs.append((x, y))
    torch.cuda.synchronize()
    return _chk((route, layer, m), ok and not int(p["cnt"].abs().sum()), pairs, w, layer)
def prepare_rq(state):
    """Builds the rq module and checks every rq128_ring4 / rq128 / rqcl / rqph / rqb128 / rqb128_ring4 / rqb32 row at its shape: the row's layer is packed once (the unpack must
    give back the BF16 bits), the per-lane escape lists are built for the row's KS, rqcl first needs all NB clusters resident at
    once, then _rq_check at RQ128_TOL[KS]. A row that passes stores its launch argument in state["ready"][(row, m, n)]; on any
    failure kernel_fn uses the next route in the row's chain."""
    try:
        mod = state["mod"]["rq"] = _built(_li_rq)
    except Exception as exc:  # noqa: BLE001
        print(f"route rq not used: {type(exc).__name__}", file=sys.stderr)
        return
    packs = {}  # layer -> its rq pack (lay, tab, esc6), None when the pack or its round trip fails
    for row in _rows(*RQ_INSTANCE):
        layer, m, _, _, route, KS = row
        with _route_attempt(route):
            w = state[layer].contiguous()
            n, K = w.shape
            dev = w.device
            if layer not in packs:
                pk = _rqpack(w)
                packs[layer] = pk if pk is not None and torch.equal(_rqunpack(*pk, n, K), w.view(torch.int16).int() & 0xffff) else None
            if packs[layer] is None:
                print(f"route {route} not used: weight pack round trip failed", file=sys.stderr)
                continue
            lay, tab, esc6 = packs[layer]
            sk = RQPH_SKEW if route == "rqph" else 0
            esc2, _ = _rqesc2(esc6, lay.shape[0], lay.shape[1], KS, dev, sk)
            e8 = 0
            if esc2 is None:  # more than 4 escapes on one lane: the CAPT-8 instance (rqrun v + 16)
                esc2, mx = _rqesc2(esc6, lay.shape[0], lay.shape[1], KS, dev, sk, 8)
                if esc2 is None:
                    continue
                e8 = 16
                print(f"route {route} {layer} m{m}: escape cap 8 instance ({mx} on one lane)", file=sys.stderr)
            p = {"mod": mod, "v": RQ_INSTANCE[route] + e8, "lay": lay, "tab": tab, "esc2": esc2, "KS": KS,
                 "cnt": torch.zeros((16 if route == "rqph" else 2) * lay.shape[0], dtype=torch.int32, device=dev), "ws": state["rq_ws"]}
            if route == "rqph":  # its own hand-off buffer: the shared rq workspace stays zero at rest
                p["ws"] = torch.zeros(m * n, dtype=torch.float32, device=dev)
            if route in ("rqcl", "rqph"):
                need = lay.shape[0] * (2 if route == "rqph" else 1)
                xs, ys = torch.empty((m, K), dtype=torch.bfloat16, device=dev), torch.empty((m, n), dtype=torch.bfloat16, device=dev)
                if _run_rq(dict(p, v=(RQCL_FIT if route == "rqcl" else RQPH_FIT) + e8), xs, ys) < need:
                    print(f"route {route} not used: fewer than {need} clusters fit at once", file=sys.stderr)
                    continue
            if _rq_check(route, layer, m, n, w, p, RQ128_TOL[KS]):
                state["ready"][(row, m, n)] = p
    torch.cuda.synchronize()
def _run_rq(p, x, out):
    """rqrun with launch argument p on x -> out (BF16); returns rqrun's code (0 = ok)."""
    return p["mod"].rqrun(p["v"], p["lay"], x, out, p["esc2"], p["cnt"], p["KS"], p["tab"], p["ws"])
def launch_rq(x, n, state, p):
    """rq128 / rq128_ring4 / rqcl / rqph / rqb128 / rqb128_ring4 / rqb32 on its row's argument p; None when the launch returns an error code."""
    out = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
    return out if _run_rq(p, x.contiguous(), out) == 0 else None
# qkvbig_kernel: qkv_gate m128. 36 row groups of 64 W rows, each a cluster of 3 CTAs splitting K in thirds. A producer warpgroup
# streams W (one contiguous pre-swizzled 8 KB tile per 64 x 64 block, one bulk copy; _pack_qkvbig_w) and x (128 x 64 TMA box)
# through an 8-stage ring; a consumer warpgroup runs wgmma m64n128k16 (W as A, x as B, FP32 accumulators). Each 8-token block j
# of the FP32 tile belongs to rank j % 3: the other ranks push their partials into the owner's shared memory with st.async, each
# block completing its own receive barrier; the owner takes its blocks as they arrive, sums ranks 0, 1, 2 in order in FP32,
# rounds once to BF16 into the block's SW128 box; one TMA store per owned block. Its W pack, x TMA map and tile counts fix W at
# (2304, 8192).
# The last k block lands in two token halves (the W box and tokens 0-63 on its stage barrier, tokens 64-127 on hb through a
# 64-token x box map) and runs as two m64n64k16 wgmma groups; the blocks of tokens 0-63 go to their owners while the second
# group runs.
QKVBIG_SRC = r"""#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define QD __device__ __forceinline__
""" + MBAR_INIT + MBAR_EXPECT + DEVICE_WAIT_CL + DEVICE_WGMMA128 + r"""namespace qkvbig {
constexpr int NR = 64, G = 36, TM = 128, S = 3, ST = 8, LAG = 2;  // W rows per group, groups, tokens, cluster, stages, wgmma groups in flight
constexpr int WB = NR * 128, XB = TM * 128, SB = WB + XB;         // stage bytes: W box, x box
constexpr int NB = TM / 8;                                         // 8-token blocks of the tile
constexpr int OWN = ((NB + S - 1) / S) * 128;                      // float4 slots per sending rank in the receive buffer
constexpr int NOWN = (NB + S - 1) / S;                             // most 8-token blocks a rank owns
constexpr int RB = ST * SB + ST * 16;                              // receive mbarriers (one per owned block), after the ring and its barriers
constexpr int RECV = RB + (NOWN * 8 + 15) / 16 * 16;
constexpr int HB = RECV + (S - 1) * OWN * 16;                     // the last k block's second-half barrier
constexpr int SMEM = HB + 8;
QD void wgmma64(float* a, uint64_t da, uint64_t db) {  // a += A (64 x 16) . B^T (16 x 64), FP32, SS form
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, 0, 0;"
               : "+f"(a[0]), "+f"(a[1]), "+f"(a[2]), "+f"(a[3]), "+f"(a[4]), "+f"(a[5]), "+f"(a[6]), "+f"(a[7]), "+f"(a[8]), "+f"(a[9]), "+f"(a[10]), "+f"(a[11]), "+f"(a[12]), "+f"(a[13]), "+f"(a[14]), "+f"(a[15]), "+f"(a[16]), "+f"(a[17]), "+f"(a[18]), "+f"(a[19]), "+f"(a[20]), "+f"(a[21]), "+f"(a[22]), "+f"(a[23]), "+f"(a[24]), "+f"(a[25]), "+f"(a[26]), "+f"(a[27]), "+f"(a[28]), "+f"(a[29]), "+f"(a[30]), "+f"(a[31])
               : "l"(da), "l"(db));
}
QD uint32_t q_addr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
QD void q_wait(uint32_t p, int phase) {
  asm volatile("{.reg .pred p; L: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p,[%0],%1; @!p bra L;}" :: "r"(p), "r"(phase) : "memory");
}
QD uint32_t q_map(uint32_t p, int rank) { uint32_t d; asm("mapa.shared::cluster.u32 %0,%1,%2;" : "=r"(d) : "r"(p), "r"(rank)); return d; }
QD void q_push(uint32_t p, float4 v, uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0],{%1,%2,%3,%4},[%5];"
               :: "r"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(b) : "memory");
}
QD uint64_t q_desc(uint32_t p) { return uint64_t((p & 0x3ffff) >> 4) | (uint64_t(64) << 32) | (uint64_t(1) << 62); }
QD void q_tma(uint32_t p, const void* tm, int k, int r, uint32_t b, uint64_t policy) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{%2,%3}],[%4],%5;"
               :: "r"(p), "l"(tm), "r"(k), "r"(r), "r"(b), "l"(policy) : "memory");
}
QD void q_bulk(uint32_t p, const void* src, uint32_t b, uint64_t policy) {  // one 8 KB W tile
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;"
               :: "r"(p), "l"(src), "n"(WB), "r"(b), "l"(policy) : "memory");
}
__global__ __launch_bounds__(256) void qkvbig_kernel(const uint8_t* __restrict__ wt, const __grid_constant__ CUtensorMap tx, const __grid_constant__ CUtensorMap th,
                                                      __nv_bfloat16* out, int m) {
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, lane = tid & 31, rank = blockIdx.x % S, group = blockIdx.x / S;
  const int tok = blockIdx.y * TM, row = group * NR;
  const int kb = 128 * rank / S, nkb = 128 * (rank + 1) / S - kb;  // this rank's 64-wide K blocks
  const int own = ((NB + S - 1 - rank) / S) * 128;                  // float4 slots this rank receives from each peer
  const uint32_t base = q_addr(sm), full = base + ST * SB, empty = full + ST * 8, rb = base + RB, hb = base + HB;
  uint64_t pw, px;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
  auto load = [&](int i) {
    const int stage = i % ST;
    mbar_expect(full + stage * 8, WB + XB);
    q_bulk(base + stage * SB, wt + ((size_t)group * 128 + kb + i) * WB, full + stage * 8, pw);
    q_tma(base + stage * SB + WB, &tx, (kb + i) * 64, tok, full + stage * 8, px);
  };
  auto load_last = [&](int i) {  // k block i in two token halves: W box + tokens 0-63 on its stage barrier, tokens 64-127 on hb
    const int stage = i % ST;
    mbar_expect(full + stage * 8, WB + XB / 2);
    mbar_expect(hb, XB / 2);
    q_bulk(base + stage * SB, wt + ((size_t)group * 128 + kb + i) * WB, full + stage * 8, pw);
    q_tma(base + stage * SB + WB, &th, (kb + i) * 64, tok, full + stage * 8, px);
    q_tma(base + stage * SB + WB + XB / 2, &th, (kb + i) * 64, tok + TM / 2, hb, px);
  };
  if (tid == 128) {
#pragma unroll
    for (int i = 0; i < ST; i++) { mbar_init(full + i * 8, 1); mbar_init(empty + i * 8, 4); }
    for (int b = 0; b < NOWN; b++) mbar_init(rb + b * 8, 1);
    mbar_init(hb, 1);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#pragma unroll
    for (int i = 0; i < ST; i++) if (i < nkb) load(i);
  }
  __syncthreads();
  if (tid == 128) {
    for (int b = 0; b < own / 128; b++) mbar_expect(rb + b * 8, (S - 1) * 128 * 16);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (tid >= 128) {  // producer warpgroup: refill each stage once the consumer warps release it
    if (tid == 128) {
      for (int i = ST; i < nkb - 1; i++) { q_wait(empty + (i % ST) * 8, ((i / ST) - 1) & 1); load(i); }
      q_wait(empty + ((nkb - 1) % ST) * 8, (((nkb - 1) / ST) - 1) & 1);
      load_last(nkb - 1);
    }
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    constexpr int OP = 16384;
    {  // odd owned blocks: same FP32 order (ranks 0, 1, 2) on the row slice of consumer thread ct
      const int ct = tid - 128, pw = ct / 32;
      asm volatile("bar.sync %0, 64;" :: "r"(1 + pw) : "memory");
#pragma unroll
      for (int j = 0; j < NB; j++) if (j % S == rank && (j / S) % 2 == 1) {
        wait_cl(rb + (j / S) * 8);
        float4 sum = make_float4(0, 0, 0, 0);
#pragma unroll
        for (int r = 0; r < S; r++) {
          float4 z = r == rank ? *(float4*)(sm + OP + ((j / S) * 128 + ct) * 16)
                               : *(float4*)(sm + RECV + ((r - (r > rank)) * OWN + (j / S) * 128 + ct) * 16);
          sum.x += z.x; sum.y += z.y; sum.z += z.z; sum.w += z.w;
        }
        __nv_bfloat162 lo = __floats2bfloat162_rn(sum.x, sum.y), hi = __floats2bfloat162_rn(sum.z, sum.w);
        const uint32_t stg = ((tid / 32) * NOWN + j / S) * 256;  // this warp's [8 tokens][16 columns] staging tile (ring stage 0)
        asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};"
                     :: "r"(base + stg + (lane % 8) * 32 + ((lane % 16) / 8) * 16), "r"(*(uint32_t*)&lo), "r"(*(uint32_t*)&hi) : "memory");
        __syncwarp();
        const int token = tok + 8 * j + (lane % 16) / 2;  // 16 lanes store the warp's 8 tokens x 16 columns, 32 B per token
        if (lane < 16 && token < m) *(uint4*)(out + token * 2304 + row + pw * 16 + (lane % 2) * 8) = *(uint4*)(sm + stg + lane * 16);
      }
    }
    return;
  }
  float a[64];
#pragma unroll
  for (int j = 0; j < 64; j++) asm volatile("mov.b32 %0, 0;" : "=f"(a[j]));
#pragma unroll 1
  for (int i = 0; i < nkb - 1; i++) {
    const int stage = i % ST;
    q_wait(full + stage * 8, (i / ST) & 1);
#pragma unroll
    for (int j = 0; j < 64; j++) asm volatile("" : "+f"(a[j]) :: "memory");
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int k = 0; k < 4; k++) wgmma128(a, q_desc(base + stage * SB + k * 32), q_desc(base + stage * SB + WB + k * 32));
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(LAG) : "memory");
#pragma unroll
    for (int j = 0; j < 64; j++) asm volatile("" : "+f"(a[j]) :: "memory");
    const int done = i - LAG;  // its wgmma group has completed: hand the stage back
    if (done >= 0 && done + ST < nkb && lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(empty + (done % ST) * 8) : "memory");
  }
  {  // the last k block: tokens 0-63 once its stage barrier completes, tokens 64-127 once hb does; one commit group each
    const int last = nkb - 1, stage = last % ST;
    const uint32_t w = base + stage * SB, xs = w + WB;
    q_wait(full + stage * 8, (last / ST) & 1);
#pragma unroll
    for (int j = 0; j < 64; j++) asm volatile("" : "+f"(a[j]) :: "memory");
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int k = 0; k < 4; k++) wgmma64(a, q_desc(w + k * 32), q_desc(xs + k * 32));
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    q_wait(hb, 0);
#pragma unroll
    for (int k = 0; k < 4; k++) wgmma64(a + 32, q_desc(w + k * 32), q_desc(xs + XB / 2 + k * 32));
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
  }
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
#pragma unroll
  for (int j = 0; j < 32; j++) asm volatile("" : "+f"(a[j]) :: "memory");
#pragma unroll
  for (int j = 0; j < NB / 2; j++) {  // tokens 0-63: send each block this rank does not own to its owner (slot = sender index skipping the owner)
    const int dst = j % S, local = (j / S) * 128 + tid, slot = rank - (rank > dst);
    if (dst != rank)
      q_push(q_map(base + RECV + (slot * OWN + local) * 16, dst), make_float4(a[4 * j], a[4 * j + 1], a[4 * j + 2], a[4 * j + 3]), q_map(rb + (j / S) * 8, dst));
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
  for (int j = 32; j < 64; j++) asm volatile("" : "+f"(a[j]) :: "memory");
#pragma unroll
  for (int j = NB / 2; j < NB; j++) {  // send each block this rank does not own to its owner (slot = sender index skipping the owner)
    const int dst = j % S, local = (j / S) * 128 + tid, slot = rank - (rank > dst);
    if (dst != rank)
      q_push(q_map(base + RECV + (slot * OWN + local) * 16, dst), make_float4(a[4 * j], a[4 * j + 1], a[4 * j + 2], a[4 * j + 3]), q_map(rb + (j / S) * 8, dst));
  }
  constexpr int OP = 16384;  // own partials of the odd owned blocks, handed to the producer warp of the same row slice
#pragma unroll
  for (int j = 0; j < NB; j++)
    if (j % S == rank && (j / S) % 2 == 1) *(float4*)(sm + OP + ((j / S) * 128 + tid) * 16) = make_float4(a[4 * j], a[4 * j + 1], a[4 * j + 2], a[4 * j + 3]);
  asm volatile("bar.arrive %0, 64;" :: "r"(1 + tid / 32) : "memory");  // consumer warp w -> producer warp w
#pragma unroll
  for (int j = 0; j < NB; j++) if (j % S == rank && (j / S) % 2 == 0) {  // even owned blocks as they arrive: FP32 sum of ranks 0, 1, 2 in order, rounded once
    wait_cl(rb + (j / S) * 8);
    float4 sum = make_float4(0, 0, 0, 0);
#pragma unroll
    for (int r = 0; r < S; r++) {
      float4 z = r == rank ? make_float4(a[4 * j], a[4 * j + 1], a[4 * j + 2], a[4 * j + 3])
                           : *(float4*)(sm + RECV + ((r - (r > rank)) * OWN + (j / S) * 128 + tid) * 16);
      sum.x += z.x; sum.y += z.y; sum.z += z.z; sum.w += z.w;
    }
    __nv_bfloat162 lo = __floats2bfloat162_rn(sum.x, sum.y), hi = __floats2bfloat162_rn(sum.z, sum.w);
    const uint32_t stg = ((tid / 32) * NOWN + j / S) * 256;  // this warp's [8 tokens][16 columns] staging tile (ring stage 0)
    asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};"
                 :: "r"(base + stg + (lane % 8) * 32 + ((lane % 16) / 8) * 16), "r"(*(uint32_t*)&lo), "r"(*(uint32_t*)&hi) : "memory");
    __syncwarp();
    const int token = tok + 8 * j + (lane % 16) / 2;  // 16 lanes store the warp's 8 tokens x 16 columns, 32 B per token
    if (lane < 16 && token < m) *(uint4*)(out + token * 2304 + row + (tid / 32) * 16 + (lane % 2) * 8) = *(uint4*)(sm + stg + lane * 16);
  }
}
int tensor_map(CUtensorMap* tm, int64_t p, int rows, int box) {  // [rows][8192] BF16, 64 x box boxes, 128B swizzle
  using Encode = decltype(&cuTensorMapEncodeTiled);
  static Encode encode = nullptr;
  if (!encode) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&encode, 12000, cudaEnableDefault, &q);
    if (!encode) return -100;
  }
  uint64_t dims[2] = {8192, (uint64_t)rows}, stride[1] = {8192 * 2};
  uint32_t b[2] = {64, (uint32_t)box}, es[2] = {1, 1};
  return int(encode(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)p, dims, stride, b, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                    CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
}  // namespace qkvbig
int qkvbig_run(int64_t w, int64_t x, int64_t out, int m, int64_t stream) {  // 0 = launched
  using namespace qkvbig;
  static bool ready = false;
  if (!ready) {
    cudaError_t e = cudaFuncSetAttribute(qkvbig_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    if (e != cudaSuccess) return -(int)e;
    ready = true;
  }
  CUtensorMap tx, th;
  const int e = tensor_map(&tx, x, m, TM), eh = tensor_map(&th, x, m, TM / 2);
  if (e) return e;
  if (eh) return eh;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(G * S, (m + TM - 1) / TM);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attr = {};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim = {S, 1, 1};
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  return int(cudaLaunchKernelEx(&cfg, qkvbig_kernel, (const uint8_t*)w, tx, th, (__nv_bfloat16*)out, m));
}
"""
QKVBIG_CPP = "#include <pybind11/pybind11.h>\n#include <stdint.h>\nint qkvbig_run(int64_t, int64_t, int64_t, int, int64_t);\n"
def _li_qkvbig():
    """Compiles the qkvbig module (qkvbig_run)."""
    return load_inline("qkvbig_" + hashlib.sha1(QKVBIG_SRC.encode()).hexdigest()[:12], QKVBIG_CPP, cuda_sources=QKVBIG_SRC, functions=["qkvbig_run"], extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"], no_implicit_headers=True, with_pytorch_error_handling=False)
def _run_qkvbig(p, x, out):
    """qkvbig_run with launch argument p (its packed W tiles) on x -> out (BF16); returns its code (0 = ok)."""
    return p["mod"].qkvbig_run(p["w"].data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0], torch.cuda.current_stream().cuda_stream)
def _qkvbig_slots(dev):
    """Slot index of chunk c in row r of a 64 x 64 W block (128B swizzle: c ^ (r & 7)), shaped to gather [36][128][64][8][8]."""
    s = torch.arange(8, device=dev).view(1, 8) ^ (torch.arange(64, device=dev).view(64, 1) & 7)
    return s.view(1, 1, 64, 8, 1).expand(36, 128, 64, 8, 8)
def _pack_qkvbig_w(w):
    """qkvbig's W tiles: [group 36][kb 128][row 64][slot 8][8 elems], so one 8 KB bulk copy fills a stage's W box."""
    return w.view(36, 64, 128, 8, 8).permute(0, 2, 1, 3, 4).gather(3, _qkvbig_slots(w.device)).contiguous()
def _unpack_qkvbig_w(t):
    """The inverse of _pack_qkvbig_w (the slot map is its own inverse)."""
    return t.gather(3, _qkvbig_slots(t.device)).permute(0, 2, 1, 3, 4).reshape(2304, 8192)
def prepare_qkvbig(state):
    """Builds qkvbig and checks its row (W must be (2304, 8192) BF16): one-hot columns exact and two random inputs within
    RQ128_TOL[3] (_rqval), then two inputs whose rows d, d + 8, ... hold one nonzero entry, through _chk. A passing row stores
    its launch argument in state["ready"][(row, 128, n)]; otherwise qkv_gate m128 keeps the rest of its chain."""
    w = state["qkv_gate"]
    if tuple(w.shape) != (2304, 8192) or w.dtype != torch.bfloat16:
        return
    for row in _rows("qkvbig"):
        layer, m = row[0], row[1]
        with _route_attempt("qkvbig"):
            if "qkvbig" not in state["mod"]:
                state["mod"]["qkvbig"] = _built(_li_qkvbig)
            n, K = w.shape
            dev = w.device
            wt = _pack_qkvbig_w(w)
            if not check_round_trip(("qkvbig", layer, m), lambda: torch.equal(_unpack_qkvbig_w(wt), w)):
                continue
            p = {"mod": state["mod"]["qkvbig"], "w": wt}
            fn = lambda xx, oo: _run_qkvbig(p, xx, oo)  # noqa: E731
            gen = torch.Generator(device=dev).manual_seed(12812)
            ok, _ = _rqval(fn, w, m, n, gen, RQ128_TOL[3])
            torch.cuda.synchronize()
            pairs = []
            for d in range(2):
                x = torch.randn((m, K), generator=gen, device=dev)
                if d:
                    x[:, torch.randperm(K, generator=gen, device=dev)[: K // 100]] *= 30.0
                for r in range(d, m, 8):
                    x[r] = 0.0
                    x[r, (r * 977 + 61 * d) % K] = float(2 ** (3 + r % 5)) * (1 - 2 * (r & 1))
                x = x.to(torch.bfloat16)
                y = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
                ok = ok and fn(x, y) == 0
                pairs.append((x, y))
            torch.cuda.synchronize()
            if _chk(("qkvbig", layer, m), ok, pairs, w, layer):
                state["ready"][(row, m, n)] = p
    torch.cuda.synchronize()
def launch_qkvbig(x, n, state, p):
    """qkvbig on its row's argument p; None when the launch returns an error code."""
    out = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
    return out if _run_qkvbig(p, x.contiguous(), out) == 0 else None
LIBT_LAYERS = tuple(dict.fromkeys(r[0] for r in _rows("libt")))  # layers with a transposed copy wt_<layer>
def prepare_lib(state, gen):
    """The cuBLAS library routes on every m of their rows. libt: torch.mm on the transposed copy wt_<layer>, checked once per
    layer at m = 64 (x from gen); addmm: torch.addmm with a zero bias on W^T (unchecked)."""
    libt_ok = set()
    for layer in LIBT_LAYERS:
        wt = state["wt_" + layer] = state[layer].t().contiguous()
        x = torch.randn((64, wt.shape[0]), generator=gen, device=wt.device).to(torch.bfloat16)
        if _check_fallback(("libt", layer), x, torch.mm(x, wt), state[layer], layer):
            libt_ok.add(layer)
    zero_bias = {}
    for row in _rows("libt", "addmm"):
        layer, lo, hi = row[:3]
        w = state[layer]
        if row[4] == "addmm":
            if layer not in zero_bias:
                zero_bias[layer] = torch.zeros(w.shape[0], dtype=torch.bfloat16, device=w.device)
            arg = (zero_bias[layer], w.t())
        elif layer in libt_ok:
            arg = state["wt_" + layer]
        else:
            continue
        state["ready"].update({(row, m, w.shape[0]): arg for m in range(lo, hi + 1)})
def launch_libt(x, n, state, wt):
    """x @ W^T as torch.mm on the transposed copy wt = W^T [k, n]."""
    return torch.mm(x, wt)
def launch_addmm(x, n, state, arg):
    """x @ W^T as torch.addmm with a zero bias: arg = (zero bias [n], W^T view)."""
    zero_bias, wt = arg
    return torch.addmm(zero_bias, x, wt)
# cuBLASLt pin module (host C++): lt_pin_run = one cublasLtMatmul with a fixed algorithm (the row's config) on the
# prepare-time workspace; returns false (the route declines) when cuBLASLt rejects it.
LT_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
static cublasLtHandle_t H = nullptr;
#define LTCK(x) do { TORCH_CHECK((x) == CUBLAS_STATUS_SUCCESS, #x); } while (0)
struct Descs { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a, b, c; };
static Descs make(int m, int n, int k, int layout, int64_t ld) {
  if (!H) LTCK(cublasLtCreate(&H));
  Descs d;
  LTCK(cublasLtMatmulDescCreate(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  // layout 0: A = W [N, K] (op T); layout 1: A = W^T [K, N] (op N)
  cublasOperation_t ta = layout == 0 ? CUBLAS_OP_T : CUBLAS_OP_N, tb = CUBLAS_OP_N;
  LTCK(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
  LTCK(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
  // A's leading dimension is the tensor's row pitch (= k / n for every contiguous A)
  if (layout == 0) LTCK(cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, k, n, ld));
  else LTCK(cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, n, k, ld));
  LTCK(cublasLtMatrixLayoutCreate(&d.b, CUDA_R_16BF, k, m, k));
  LTCK(cublasLtMatrixLayoutCreate(&d.c, CUDA_R_16BF, n, m, n));
  return d;
}
static void destroy(Descs& d) {
  cublasLtMatrixLayoutDestroy(d.a); cublasLtMatrixLayoutDestroy(d.b); cublasLtMatrixLayoutDestroy(d.c);
  cublasLtMatmulDescDestroy(d.op);
}
// Pinned config: {ALGO_ID, TILE_ID, STAGES_ID, SPLITK_NUM, REDUCTION_SCHEME, CTA_SWIZZLING, CUSTOM_OPTION,
// INNER_SHAPE_ID, CLUSTER_SHAPE_ID}.
static const cublasLtMatmulAlgoConfigAttributes_t CFG_ATTR[9] = {
    CUBLASLT_ALGO_CONFIG_ID, CUBLASLT_ALGO_CONFIG_TILE_ID, CUBLASLT_ALGO_CONFIG_STAGES_ID, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
    CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,
    CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID};
static const size_t CFG_SIZE[9] = {4, 4, 4, 4, 4, 4, 4, 2, 2};
// Runs a pinned config (no heuristic): AlgoInit + the config attributes, checked; false if any step fails.
bool lt_pin_run(torch::Tensor x, torch::Tensor a, torch::Tensor out, torch::Tensor ws, int64_t layout, std::vector<int64_t> cfg) {
  const int m = x.size(0), k = x.size(1), n = out.size(1);
  TORCH_CHECK(a.stride(1) == 1, "A rows must be contiguous");
  Descs d = make(m, n, k, layout, a.stride(0));
  cublasLtMatmulAlgo_t al;
  bool ok = cublasLtMatmulAlgoInit(H, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                                   (int)cfg[0], &al) == CUBLAS_STATUS_SUCCESS;
  for (int i = 1; ok && i < 9; ++i) {
    uint64_t v = (uint64_t)cfg[i];
    ok = cublasLtMatmulAlgoConfigSetAttribute(&al, CFG_ATTR[i], &v, CFG_SIZE[i]) == CUBLAS_STATUS_SUCCESS;
  }
  cublasLtMatmulHeuristicResult_t chk;
  ok = ok && cublasLtMatmulAlgoCheck(H, d.op, d.a, d.b, d.c, d.c, &al, &chk) == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= (size_t)ws.numel();
  float one = 1.f, zero = 0.f;
  ok = ok && cublasLtMatmul(H, d.op, &one, a.data_ptr(), d.a, x.data_ptr(), d.b, &zero, out.data_ptr(), d.c, out.data_ptr(), d.c,
                            &al, ws.data_ptr(), ws.numel(), at::cuda::getCurrentCUDAStream()) == CUBLAS_STATUS_SUCCESS;
  destroy(d);
  return ok;
}
"""
def _li_lt():
    """Compiles the cuBLASLt pin module (lt_pin_run)."""
    lname = "cublaslt_pins_" + hashlib.sha1(LT_SRC.encode()).hexdigest()[:12]
    return load_inline(lname, cpp_sources=LT_SRC, functions=["lt_pin_run"], with_cuda=True, extra_cflags=["-O2"],
                       extra_ldflags=["-lcublasLt"])
# cuBLASLt pins: a fixed algorithm (id, tile, stages, split-K, ...) per (layer, m) of the lt_pin / lt_o128 / lt_band rows, used
# where its prepare check passes.
def _lt_algo(row):
    """(algorithm config, layout) a cuBLASLt row runs: its own (lt_pin), layout 0 (lt_o128), or that of the lt_pin row of its
    layer at the m in its config (lt_band)."""
    if row[4] == "lt_pin":
        return row[5]
    if row[4] == "lt_o128":
        return row[5], 0
    return next(r[5] for r in _rows("lt_pin") if r[0] == row[0] and r[1] <= row[5] <= r[2])
def _lt_ready(state, route, label, ref_dtype):
    """Checks every m of every `route` row on a random x whose row 0 is the one-hot e_5: the pinned algorithm must run, be within
    5e-3 of x @ W^T (reference in ref_dtype), return W's column 5 exactly in row 0, repeat bitwise twice and pass _chk.
    -> {(row, m, n): (A, algorithm config, layout)} of the (row, m) that pass."""
    lt, ws, ready = state["lt"], state["lt_ws"], {}
    for row in _rows(route):
        layer, lo, hi = row[:3]
        cfg, lay = _lt_algo(row)
        w = state[layer]
        a = w if lay == 0 else state["wt_" + layer]
        wd = w.to(ref_dtype).t()
        for m in range(lo, hi + 1):
            x = torch.randn((m, w.shape[1]), device=w.device).to(torch.bfloat16)
            x[0].zero_()
            x[0, 5] = 1.0
            y = torch.empty((m, w.shape[0]), dtype=torch.bfloat16, device=w.device)
            ran = bool(lt.lt_pin_run(x, a, y, ws, lay, cfg))
            err = _rel_err(y.to(ref_dtype), x.to(ref_dtype) @ wd)
            probe = torch.equal(y[0].float(), w[:, 5].float())
            rep = True
            for _ in range(2):
                y2 = torch.empty_like(y)
                rep = rep and bool(lt.lt_pin_run(x, a, y2, ws, lay, cfg)) and torch.equal(y2, y)
            if _chk((label, layer, m), ran and err < 5e-3 and probe and rep, [(x, y)], w, layer, ran):
                ready[(row, m, w.shape[0])] = (a, cfg, lay)
    return ready
def prepare_lt_pins(state):
    """Builds the cuBLASLt module (state["lt"]) and its workspace, then checks the lt_pin rows and the o m128 pin (lt_o128)."""
    with _route_attempt("lt"):
        state["lt"] = _built(_li_lt)
        state["lt_ws"] = torch.empty(64 << 20, dtype=torch.uint8, device=state["pooler"].device)
        state["ready"].update(_lt_ready(state, "lt_pin", "lt", torch.float32))
        with _route_attempt("lt"):
            state["ready"].update(_lt_ready(state, "lt_o128", "o128", torch.float32))
    torch.cuda.synchronize()
def prepare_lt_bands(state):
    """Checks every m of every lt_band row with the algorithm of its lt_pin row (FP64 reference)."""
    with _route_attempt("band"):
        state["ready"].update(_lt_ready(state, "lt_band", "band", torch.float64))
    torch.cuda.synchronize()
def launch_lt(x, n, state, arg):
    """x @ W^T by a pinned cuBLASLt algorithm: arg = (A = W or its transposed copy, algorithm config, layout); None when
    cuBLASLt declines the call (the next route serves it)."""
    a, cfg, lay = arg
    out = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
    return out if state["lt"].lt_pin_run(x.contiguous(), a, out, state["lt_ws"], lay, cfg) else None
# ==== S2 o: m32 sk2, m8 smallm2 (also pooler m8, unpooler m16), m128 olayer; then the cgemv / sk2 / smallm2 / olayer prepare ====
# sk2_kernel's constants (namespace sk2c of SK2_CUDA): rows per CTA, n8 tiles per warp, row warps, K-split warps, units per warp
SK2_R, SK2_NT, SK2_NWR, SK2_WSK, SK2_UPW = 32, 2, 2, 2, 2
SK2_CUDA = r"""// ============================================================================ sk2 (o m32): swapped operands
// A = x tile (16 tokens x 16 k; ldmatrix from the TMA-loaded, 128B-swizzled tile), B = weights (8 rows x 16 k),
// decoded to registers from the 12-bit stream.  Each CTA owns R rows over the whole K: no cross-CTA reduction.
// Warps split the CTA's rows (NWR x NT n8 tiles) and, inside every stage, K (WSK).
// A stage = UPS 64-k units: x tiles [UPS][TOKR rows x 128 B] (TMA, rows >= M zero-filled) + this CTA's weights.
namespace sk2c {  // the one instance (o m32)
constexpr int MT = 2;       // 16-token MMA tiles
constexpr int TOKR = 32;    // x rows per TMA box
constexpr int NT = 2;       // n8 row tiles per warp
constexpr int NWR = 2;      // row warps
constexpr int WSK = 2;      // K-split warps
constexpr int UPW = 2;      // 64-k units per warp per stage
constexpr int NSTAGE = 3;   // ring stages
constexpr int NESC = NSTAGE;   // escape warps, one per stage
constexpr int NW = NWR * WSK;
constexpr int R = NWR * NT * 8;   // output rows per CTA
constexpr int UPS = WSK * UPW;
constexpr int TU = 768;   // one tile unit: 32 lanes x 16 low bytes, then 32 lanes x 8 B of codes
constexpr int WBY = NW * UPW * NT * TU;
constexpr int XT = TOKR * 128;
constexpr int XBY = UPS * XT;
constexpr int SST = ((XBY + WBY) + 1023) & ~1023;
constexpr int TOKS = 16 * MT;
constexpr int CP = R + 1;                    // corr[token][CP]: odd stride, conflict-free per-token updates
constexpr int CSZ = (TOKS * CP + 3) & ~3;    // one escape warp's corrections
constexpr int THREADS = (NW + 1 + NESC) * 32;   // consumers, the producer warp, the escape warps
constexpr int HB = WSK * XT + NW * NT * TU;     // bytes of one half stage (every warp's unit uu == h)
constexpr int BARB = (24 * NSTAGE + 32 + 15) & ~15;   // barriers: full halves, empty, pbar, cbar, cbar2 (16 B aligned)
}  // namespace sk2c
// half h of stage st into slot base s0 on full barrier fb (+ 8 * NSTAGE per half): every warp's unit uu == h, weights + x
__device__ __forceinline__ void sk2_issue(uint32_t s0, uint32_t fb, const CUtensorMap* xmap, const uint8_t* ws, int st) {
  using namespace sk2c;
#pragma unroll
  for (int h = 0; h < UPW; ++h, fb += 8 * NSTAGE) {
    mbar_expect_tx(fb, HB);
#pragma unroll
    for (int w = 0; w < NW; ++w) bulk_g2s(s0 + XBY + (w * UPW + h) * NT * TU, ws + (w * UPW + h) * NT * TU, NT * TU, fb);
#pragma unroll
    for (int k = 0; k < WSK; ++k) tma_load_3d(s0 + (k * UPW + h) * XT, xmap, fb, 0, 0, st * UPS + k * UPW + h);
  }
}
__global__ void __launch_bounds__(sk2c::THREADS, 1)
sk2_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ Ws, __nv_bfloat16* __restrict__ out,
           const int2* __restrict__ ptab, int pmax, uint32_t base4, int M, int N, int K) {
  using namespace sk2c;
  constexpr int NC = NW * 32;
  // partial sums [warp][token][RP] (rows fastest, padded): 64-bit stores in, 128-bit loads out
  constexpr int RP = R + ((40 - (R % 32)) % 32);   // >= R, = 8 (mod 32): conflict-free 64-bit stores
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  asm volatile("" : "+r"(sbase));  // in a register for the whole kernel
  const uint32_t bars = sbase + NSTAGE * SST;
  // full barrier of half h, slot s: full0 + 8 * (h * NSTAGE + s)
  const uint32_t full0 = bars, empty0 = bars + 16 * NSTAGE, pbar = bars + 24 * NSTAGE, cbar = pbar + 8, cbar2 = pbar + 16;
  // corrections, one copy per escape warp: [NESC][TOKS tokens][CP]; escape warps take turns on the stages
  float* corr = reinterpret_cast<float*>(gbase + NSTAGE * SST + BARB);
  int2* ptab_s = reinterpret_cast<int2*>(corr + NESC * CSZ);   // [pmax]: escapes
  float* red = reinterpret_cast<float*>(gbase);   // reuses the ring once every stage is consumed

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int cta = blockIdx.x;
  const int nst = K / (UPS * 64);                      // stages over all of K
  // stage-major weight stream: [stage][row block][...] (at any moment all CTAs read one contiguous region)
  const uint8_t* wsrc = Ws + (size_t)cta * WBY;
  const size_t wstride = (size_t)gridDim.x * WBY;

  if (tid == 0) {
    // stage 0 first of all (the first bytes' latency is the ramp of the whole kernel): the weight copy needs only
    // its barrier; the tensor map prefetch goes out before it so the x box follows right behind.
    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
    mbar_init(full0, 1);
    mbar_init(full0 + 8 * NSTAGE, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    sk2_issue(sbase, full0, &xmap, wsrc, 0);
    // this CTA's escape table
    mbar_init(pbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(pbar, pmax * 8);
    bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s), ptab + (size_t)cta * pmax, pmax * 8, pbar);
    mbar_init(empty0, NW + NESC);
    for (int i = 1; i < NSTAGE; ++i) {
      mbar_init(full0 + 8 * i, 1); mbar_init(full0 + 8 * (NSTAGE + i), 1); mbar_init(empty0 + 8 * i, NW + NESC);
    }
    mbar_init(cbar, 32 * NESC);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  if (warp == NW) {
    // producer warp: lane 0 refills the ring
    if (lane == 0) {
      for (int st = 1; st < nst; ++st) {
        const int slot = st % NSTAGE;
        if (st >= NSTAGE) mbar_wait_sleep(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
        sk2_issue(sbase + slot * SST, full0 + 8 * slot, &xmap, wsrc + (size_t)st * wstride, st);
      }
    }
    return;
  }
  if (warp >= NW + 1) {
    // NESC escape warps take turns on the stages (each has NESC stage-times per stage): exact corrections for the
    // escapes, read from the x tiles of the ring as each stage lands (the table is in k order); lane t owns token t,
    // so corr[t][row] accumulates with no atomics; each warp has its own copy
    const int ew = warp - (NW + 1);
    float* cr = corr + ew * CSZ;
    for (int i = lane; i < TOKS * CP; i += 32) cr[i] = 0.f;
    __syncwarp();  // the zero-fill (lane-strided) is ordered before each lane's own cr[lane * CP + row] updates
    mbar_wait_sleep(pbar, 0);
    const int cnt = ptab_s[0].x;
    constexpr int KST = UPS * 64;
    const uint32_t bq = base4 & 0xFFu;
    int pe = 1;
    for (int st = 0; st < nst; ++st) {
      const int kbeg = st * KST, kend = kbeg + KST;
      const int slot = st % NSTAGE;
      // Every escape warp observes every stage, in order, works only on its own (st % NESC == ew), and hands back
      // every stage the producer refills (the empty barriers count NW + NESC arrivals). It never refills a slot
      // before every escape warp has seen the stage it held, so no warp can find its slot two phases ahead (a
      // parity wait that aliases and wedges the ring).
#pragma unroll
      for (int h = 0; h < UPW; ++h) mbar_wait_sleep(full0 + 8 * (h * NSTAGE + slot), (st / NSTAGE) & 1);
      if ((st % NESC) != ew) {   // another warp's stage: skip its escapes, hand the slot back
        while (pe <= cnt && (ptab_s[pe].x & 0xFFFF) < kend) ++pe;
        if (st + NSTAGE < nst) {  // the producer refills this slot
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // generic reads of the slot before the TMA refill (async proxy)
          __syncwarp();
          if (lane == 0) mbar_arrive(empty0 + 8 * slot);
        }
        continue;
      }
      const unsigned char* xs = gbase + slot * SST;
      while (pe <= cnt) {
        const int2 e = ptab_s[pe];
        const int kk = e.x & 0xFFFF;
        if (kk >= kend) break;
        if (lane < M && kk >= kbeg) {
          const int kl = kk - kbeg, u = kl >> 6, kc = kl & 63;
          const __nv_bfloat16 v = *reinterpret_cast<const __nv_bfloat16*>(
              xs + u * XT + lane * 128 + (((kc >> 3) ^ ((u * TOKR + lane) & 7)) << 4) + (kc & 7) * 2);
          cr[lane * CP + (e.x >> 16)] += esc_delta((uint32_t)e.y, bq) * __bfloat162float(v);
        }
        ++pe;
      }
      if (st + NSTAGE < nst) {  // the producer refills this slot
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // generic reads of the slot before the TMA refill (async proxy)
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * slot);
      }
    }
    mbar_arrive(cbar);
    return;
  }

  // ---------------- consumers
  const int wr = warp / WSK, wk = warp % WSK;
  const int g = lane >> 2, t4 = lane & 3;
  const int q = lane >> 3;
  const int chi = q >> 1;
  int trow[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) trow[mt] = mt * 16 + (lane & 7) + 8 * (q & 1);
  float acc[MT][NT][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;

  for (int st = 0; st < nst; ++st) {
    const int slot = st % NSTAGE;
    const uint32_t s0 = sbase + slot * SST;
#pragma unroll
    for (int uu = 0; uu < UPW; ++uu) {
      mbar_wait(full0 + 8 * (uu * NSTAGE + slot), (st / NSTAGE) & 1);   // half uu of the stage
      const int ui = wk * UPW + uu;
      const uint32_t xt = s0 + ui * XT;
      const uint32_t wb = s0 + XBY + (warp * UPW + uu) * NT * TU;
      // 1) every shared-memory load of this unit first (weights of all tiles, x fragments of all 4 k-steps)
      uint4 lw[NT];
      uint2 cw[NT];
      uint32_t b[NT][8];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(lw[nt].x), "=r"(lw[nt].y), "=r"(lw[nt].z), "=r"(lw[nt].w) : "r"(wb + nt * TU + lane * 16));
        asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cw[nt].x), "=r"(cw[nt].y) : "r"(wb + nt * TU + 512 + lane * 8));
      }
      uint32_t a[4][MT][4];
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
          ldsm_x4(xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * TOKR + trow[mt]) & 7)) << 4),
                  a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);
      // 2) decode
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        decode8(lw[nt].x, lw[nt].y, cw[nt].x, base4, &b[nt][0]);
        decode8(lw[nt].z, lw[nt].w, cw[nt].y, base4, &b[nt][4]);
      }
      // 3) tensor-core work
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < NT; ++nt)
            mma_bf16(acc[mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], b[nt][2 * j], b[nt][2 * j + 1]);
    }
    if (st + NSTAGE < nst) {  // the producer refills this slot
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // generic reads of the slot before the TMA refill (async proxy)
      __syncwarp();   // the stage's shared memory is in registers: hand the slot back
      if (lane == 0) mbar_arrive(empty0 + 8 * slot);
    }
  }

  // ---------------- epilogue: K-warps reduce through shared memory (the ring is free now)
  mbar_wait(cbar, 0);   // the escape warps read the ring's x tiles until they are done
  named_bar(1, NC);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int row = (wr * NT + nt) * 8 + 2 * t4;
      const int tok = mt * 16 + g;
      float* r0 = red + (wk * TOKS + tok) * RP + row;
      *reinterpret_cast<float2*>(r0) = make_float2(acc[mt][nt][0], acc[mt][nt][1]);
      *reinterpret_cast<float2*>(r0 + 8 * RP) = make_float2(acc[mt][nt][2], acc[mt][nt][3]);
    }
  named_bar(1, NC);
  constexpr int R4 = R / 4;
#pragma unroll 4   // m = 32: four iterations per thread, one unrolled block
  for (int idx = tid; idx < R4 * M; idx += NC) {
    const int tt = idx / R4, row = (idx - tt * R4) * 4;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int c = 0; c < NESC; ++c) {
      v.x += corr[c * CSZ + tt * CP + row];
      v.y += corr[c * CSZ + tt * CP + row + 1];
      v.z += corr[c * CSZ + tt * CP + row + 2];
      v.w += corr[c * CSZ + tt * CP + row + 3];
    }
#pragma unroll
    for (int w = 0; w < WSK; ++w) {
      const float4 p = *reinterpret_cast<const float4*>(red + (w * TOKS + tt) * RP + row);
      v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
    }
    __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
    uint2 pk;
    pk.x = *reinterpret_cast<uint32_t*>(&lo);
    pk.y = *reinterpret_cast<uint32_t*>(&hi);
    *reinterpret_cast<uint2*>(out + (size_t)tt * N + cta * R + row) = pk;
  }
}

void sk2(at::Tensor Ws, at::Tensor x, at::Tensor out, at::Tensor ptab, int64_t pmax, int64_t base4,
         int64_t M, int64_t N, int64_t K) {
  using namespace sk2c;
  TORCH_CHECK(M == 32, "sk2: m = 32 (the o m32 route)");
  const size_t smem = 1024 + (size_t)NSTAGE * SST + BARB + (size_t)NESC * CSZ * 4 + (size_t)pmax * 8;
  auto kern = sk2_kernel;
  static bool attr_done = false;
  if (!attr_done) {
    int dev = 0, optin = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - (int)fa.sharedSizeBytes);
    attr_done = true;
  }
  CUtensorMap xm = make_map_x3d(x.data_ptr(), (uint64_t)M, (uint64_t)K, (uint32_t)TOKR, 1);   // one unit per TMA (half stages)
  kern<<<N / R, THREADS, smem, at::cuda::getCurrentCUDAStream()>>>(
      xm, reinterpret_cast<const uint8_t*>(Ws.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      reinterpret_cast<const int2*>(ptab.data_ptr()), (int)pmax, (uint32_t)base4, (int)M, (int)N, (int)K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

"""
def prepare_sk2(weights, state):
    """Packs the o weights for sk2 (12-bit tile stream + escape table) into state['sk2'] when they decode back to W."""
    state['sk2'] = None
    w = weights['o'].contiguous()
    comp = sk2_compress(w)
    if comp is None:
        return
    tab, pmax = sk2_table(comp, w.shape[0])
    stream = sk2_stream(comp['packed'])
    b4 = comp['base4']
    if check_round_trip(('sk2', 'o'), lambda: _sk2_roundtrip(stream, tab, pmax, b4, w)):
        state['sk2'] = (stream, tab, pmax, b4)
def _run_sk2(x, m, n, k, state):
    """sk2 (o m32) on the state['sk2'] pack: x [m, k] -> BF16 [m, n]."""
    stream, tab, pmax, b4 = state['sk2']
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    state["mod"]["cgemv_sk2_rk"].sk2(stream, x, out, tab, pmax, b4, m, n, k)
    return out
# smallm2_gemv: small-m GEMV (o m8, pooler m8, unpooler m16) on the 12-bit pack. Grid N / (16 WR), WR x WK warps:
# each warp one 16-row tile over its KU 64-k units, MT n8 token tiles; the WK K-split partials are summed through
# shared memory after one __syncthreads (CP > 0: weights through a cp.async ring, wait_group per stage).
SMALLM2_CUDA = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define SMALLM2D __device__ __forceinline__

SMALLM2D int4 smallm2_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

SMALLM2D uint4 smallm2_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

SMALLM2D uint32_t smallm2_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

""" + DEVICE_PRMT + r"""
SMALLM2D void smallm2_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 8 weights of one k16 step: low bytes in L0 (values 0-3) and L1 (values 4-7), 4-bit codes in C (layout SMALLM2_LAYOUTS[LAYOUT]).
// LAYOUT 0: T0:T1 = the 8 window bytes, picked by prmt; sign bits ORed in. LAYOUT 1: T0 = the window base in every byte; each code
// byte (3-bit offset + sign at bit 7) is added to it, the high codes after one 4-bit rotate.
template <int LAYOUT>
SMALLM2D void smallm2_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  if constexpr (LAYOUT == 0) {
    const uint32_t cm = C & 0x77777777u;
    const uint32_t hlo = prmt(T0, T1, cm);
    const uint32_t hhi = prmt(T0, T1, cm >> 16);
    a[0] = prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);
    a[1] = prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);
    a[2] = prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);
    a[3] = prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);
  } else {
    uint32_t rotated;
    asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rotated) : "r"(C));
    const uint32_t low_high = (C & 0x87878787u) + T0;
    const uint32_t high_high = (rotated & 0x87878787u) + T0;
    a[0] = prmt(L0, low_high, 0x5140u);
    a[1] = prmt(L0, low_high, 0x7362u);
    a[2] = prmt(L1, high_high, 0x5140u);
    a[3] = prmt(L1, high_high, 0x7362u);
  }
}


SMALLM2D uint32_t smallm2_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

SMALLM2D void smallm2_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

SMALLM2D void smallm2_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }

constexpr int SMALLM2_NL = 3;   // int4 words per lane per 16-row k64 unit: 2 of low bytes, 1 of 4-bit codes

template <int LAYOUT>
SMALLM2D void smallm2_decode(const int4 (&w)[SMALLM2_NL], uint32_t (&A)[16], uint32_t T0, uint32_t T1) {
  smallm2_dec<LAYOUT>(w[0].x, w[0].y, w[2].x, T0, T1, A + 0);
  smallm2_dec<LAYOUT>(w[0].z, w[0].w, w[2].y, T0, T1, A + 4);
  smallm2_dec<LAYOUT>(w[1].x, w[1].y, w[2].z, T0, T1, A + 8);
  smallm2_dec<LAYOUT>(w[1].z, w[1].w, w[2].w, T0, T1, A + 12);
}

// Escape entry: seq << 18 | lane << 13 | register << 8 | half << 7 | 7-bit XOR of the high byte's exponent bits.
SMALLM2D void smallm2_patch(uint32_t (&A)[16], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < 16; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}

// Adjacent lanes read adjacent float4 slots, with each lane summing that slot's split-K partials.
template <class Emit>
SMALLM2D void smallm2_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) smallm2_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}

// 12-bit weights [N, K] (one 16-row tile per warp), MT n8 token tiles, ST units in flight, WR row warps x WK > 1 K-split warps
// (KU 64-k units each) summed through shared memory; one K slice (grid y = 1). XLOOP 1: x is loaded in the K loop (0: with
// the weights, ST units ahead). CP > 0: the weights stream through a CP-deep cp.async shared-memory ring (CP = 0: direct
// register loads). LAYOUT: the 12-bit code layout (smallm2_dec).
template <int MT, int ST, int NTMAX, int N, int K, int WR, int WK, int KU, int XLOOP, int CP, int LAYOUT, int ESCW>
__global__ void __launch_bounds__(NTMAX + 32 * ESCW) smallm2_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, uint32_t T0, uint32_t T1,   // T0:T1 8-byte aligned (one 64-bit param load)
    const int2* __restrict__ etab, int pmax) {
  constexpr int RT = 1, NL = SMALLM2_NL, m = MT * 8;
  __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  const int rawbytes = CP * WR * WK * RT * NL * 512;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = WR * WK * 32;
  const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
  const int GX = N / (WR * RT * 16);
  const int G = GX * NW;
  const int by = XLOOP ? blockIdx.y : 0;
  const int gw = (by * GX + blockIdx.x) * NW + warp;
  const int rt0 = (blockIdx.x * WR + wr) * RT;
  const int c0 = (by * WK + wk) * KU;
  constexpr int TOKS = MT * 8, RB_E = WR * RT * 16;
  float* corr = reinterpret_cast<float*>(smem + rawbytes + (size_t)NW * MT * 512);
  uint32_t my_e = 0xFFFFFFFFu;
  if constexpr (ESCW) {
    if (warp == NW) {   // escape warp: lane = TOKS sub + tok; x[tok][k] * (W - decode) in FP32, summed per (row, token)
      constexpr int SUBS = 32 / TOKS;
      const int2* tb = etab + (size_t)blockIdx.x * pmax;
      int2 mine = make_int2(0, 0);
      if (lane < pmax) mine = __ldg(&tb[lane]);
      const int cnt = __shfl_sync(0xffffffffu, mine.x, 0);
      const int tok = lane & (TOKS - 1), sub = lane / TOKS;
      for (int i = lane; i < RB_E * TOKS; i += 32) corr[i] = 0.f;
      __syncwarp();
      for (int i0 = 1; i0 <= cnt; i0 += SUBS) {
        const int e = i0 + sub;
        int2 en = make_int2(__shfl_sync(0xffffffffu, mine.x, e < 32 ? e : 0), __shfl_sync(0xffffffffu, mine.y, e < 32 ? e : 0));
        if (e >= 32 && e <= cnt) en = __ldg(&tb[e]);
        float c = 0.f;
        int rl = -1;
        if (e <= cnt) {
          c = __bfloat162float(x[(size_t)min(tok, m - 1) * K + (en.x & 0xFFFF)]) * __int_as_float(en.y);
          rl = en.x >> 16;
        }
#pragma unroll
        for (int q = 0; q < SUBS; ++q) {
          if (sub == q && rl >= 0) corr[rl * TOKS + tok] += c;
          __syncwarp();
        }
      }
      asm volatile("bar.arrive 0, %0;" :: "n"(WR * WK * 32 + 32) : "memory");  // arrive, no wait
      return;
    }
  } else {
    my_e = smallm2_lde(esc + (size_t)gw * 32 + lane);
  }

  const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
  const size_t sstride = (size_t)G * (RT * NL * 32);
  const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;

  int4* rawring = reinterpret_cast<int4*>(smem);
  auto stage_weights = [&](int slot, int si) {
    if constexpr (CP > 0) {
      if (si < KU) {
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int l = 0; l < NL; ++l) {
            const uint32_t dst = smallm2_smem_u32(rawring + (((slot * NW + warp) * RT + j) * NL + l) * 32 + lane);
            const int4* src = wq + (size_t)si * sstride + (j * NL + l) * 32;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
          }
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
  };
#pragma unroll
  for (int q = 0; q < CP; ++q) stage_weights(q, q);
  int4 w[ST][RT][NL];
  uint4 xv[ST][MT][2];
  auto load = [&](int slot, int s) {
#pragma unroll
    for (int j = 0; j < RT; ++j)
#pragma unroll
      for (int l = 0; l < NL; ++l) if constexpr (CP == 0) w[slot][j][l] = smallm2_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
    if constexpr (!XLOOP) {
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
        xv[slot][n][0] = smallm2_ldx(xp);
        xv[slot][n][1] = smallm2_ldx(xp + 8);
      }
    }
  };
#pragma unroll
  for (int s = 0; s < (XLOOP ? 1 : ST); ++s) load(s, s);  // XLOOP: the next stage's W comes later in the stage loop
  constexpr bool T2 = MT == 1 && K == 8192;  // v1 pooler: odd q mma.sync into acc1 (two HMMA chains)
  float acc[RT][MT][4], acc1[RT][MT][4];
#pragma unroll
  for (int j = 0; j < RT; ++j)
#pragma unroll
    for (int n = 0; n < MT; ++n)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[j][n][c] = acc1[j][n][c] = 0.f;
  uint32_t nxt = 0xFFFFFFFFu;
  if constexpr (!ESCW) nxt = __shfl_sync(0xffffffffu, my_e, 0);
  int ep = 0;

#pragma unroll (MT == 2 ? 2 : 1)
  for (int i = 0; i < KU; i += ST) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      const int si = i + s;
      if constexpr (CP > 0) {
        asm volatile("cp.async.wait_group %0;" :: "n"(CP - 1) : "memory");
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int l = 0; l < NL; ++l) {
            const uint32_t src = smallm2_smem_u32(rawring + ((((si % CP) * NW + warp) * RT + j) * NL + l) * 32 + lane);
            int4& v = w[s][j][l];
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(src) : "memory");
          }
      }
      uint32_t b[MT][8];
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        if constexpr (XLOOP) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
          uint4 u = smallm2_ldx(xp), v = smallm2_ldx(xp + 8);
          b[n][0]=u.x; b[n][1]=u.y; b[n][2]=u.z; b[n][3]=u.w;
          b[n][4]=v.x; b[n][5]=v.y; b[n][6]=v.z; b[n][7]=v.w;
        } else {
          b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
          b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
        }
      }
      uint32_t A[RT][16];
#pragma unroll
      for (int j = 0; j < RT; ++j) smallm2_decode<LAYOUT>(w[s][j], A[j], T0, T1);
      if constexpr (CP > 0) stage_weights(si % CP, si + CP);
      if (si + ST < KU) load(s, si + ST);
#pragma unroll
      for (int j = 0; j < RT; ++j) {
        const uint32_t useq = (uint32_t)(si * RT + j);
        if ((nxt >> 18) == useq) {
          do {
            if (lane == (int)((nxt >> 13) & 31u)) smallm2_patch(A[j], nxt);
            ++ep;
            nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
          } while ((nxt >> 18) == useq);
        }
      }
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int q = 0; q < 4; ++q) smallm2_mma(T2 && (q & 1) ? acc1[j][n] : acc[j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
      if constexpr (XLOOP) if (s + 1 < ST) load(s + 1, s + 1);
    }
  }

  if constexpr (T2)
#pragma unroll
    for (int j = 0; j < RT; ++j)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[j][0][c] += acc1[j][0][c];
  if constexpr (CP > 0) asm volatile("cp.async.wait_group 0;" ::: "memory");
  const int RB = WR * RT * 16;
  const int row0 = blockIdx.x * RB;
  // Slot idx = (tile * MT + n) * 32 + lane: the WK partials of one slot are summed in smallm2_reduce.
  auto emit = [&](int idx, float4 v) {
    const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
    const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
      const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
      if constexpr (ESCW) {
        if (tok < m) smallm2_store(out + (size_t)tok * N + row, vv[c] + corr[(row - row0) * TOKS + tok]);
      } else {
        if (tok < m) smallm2_store(out + (size_t)tok * N + row, vv[c]);
      }
    }
  };
  float4* part = reinterpret_cast<float4*>(smem + rawbytes);
  const int NI = WR * RT * MT * 32;
#pragma unroll
  for (int j = 0; j < RT; ++j)
#pragma unroll
    for (int n = 0; n < MT; ++n)
      part[((size_t)warp * RT * MT + j * MT + n) * 32 + lane] = make_float4(acc[j][n][0], acc[j][n][1], acc[j][n][2], acc[j][n][3]);
  if constexpr (ESCW) asm volatile("bar.sync 0, %0;" :: "n"(WR * WK * 32 + 32) : "memory");  // the escape warp's arrive counts here
  else __syncthreads();
  smallm2_reduce(part, NI, WK, NI, tid, nt, emit);
}

static int smallm2_smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}

template <int MT, int ST, int NTMAX, int N, int K, int WR, int WK, int KU, int XLOOP, int CP, int LAYOUT, int ESCW>
static int smallm2_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int64_t t01, int64_t stream, int64_t etab, int pmax) {
  auto kern = smallm2_gemv<MT, ST, NTMAX, N, K, WR, WK, KU, XLOOP, CP, LAYOUT, ESCW>;
  constexpr int NW = WR * WK, nt = NW * 32, RB = WR * 16;
  static_assert(WR >= 1 && WK >= 2 && nt <= NTMAX && N % RB == 0 && WK * KU * 64 == K && KU % ST == 0 && KU >= ST,
                "smallm2 geometry");
  if (m != MT * 8) return -5;
  const size_t sm = (size_t)NW * MT * 512 + (size_t)CP * NW * SMALLM2_NL * 512 + (ESCW ? (size_t)RB * MT * 8 * 4 : 0);

  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = smallm2_smem_optin() - (int)fa.sharedSizeBytes;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
  }
  if ((int64_t)sm > max_dyn) return -6;
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(N / RB, 1, 1);
  lc.blockDim = dim3(nt + 32 * ESCW, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc),
                     (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), reinterpret_cast<const int2*>(etab), pmax);
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}

int smallm2_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int64_t t01, int64_t stream, int64_t etab, int pmax) {
  switch (inst) {  // case i = the i-th smallm2 row of ROUTES (o m8, pooler m8, unpooler m16)
    case 0: return smallm2_launch_t<1, 2, 512, 8192, 1024, 2, 8, 2, 1, 0, 0, 1>(wp, x, out, esc, m, t01, stream, etab, pmax);
    case 1: return smallm2_launch_t<1, 4, 256, 4096, 8192, 1, 8, 16, 0, 2, 1, 1>(wp, x, out, esc, m, t01, stream, etab, pmax);
    case 2: return smallm2_launch_t<2, 2, 256, 8192, 4096, 2, 4, 16, 0, 2, 1, 0>(wp, x, out, esc, m, t01, stream, etab, pmax);
    default: return -99;
  }
}
"""
SMALLM2_CPP = r"""
#include <pybind11/pybind11.h>
#include <stdint.h>
int smallm2_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int64_t t01, int64_t stream, int64_t etab, int pmax);
"""
# 12-bit code layouts (smallm2_dec LAYOUT): bit position of weight i's 3-bit window offset, and of its sign, in the 32-bit code word.
SMALLM2_LAYOUTS = {0: ((0, 4, 8, 12, 16, 20, 24, 28), (3, 19, 7, 23, 11, 27, 15, 31)),
                   1: ((0, 8, 16, 24, 4, 12, 20, 28), (7, 15, 23, 31, 11, 19, 27, 3))}
SMALLM2_ESC_CAP = 32
def smallm2_build():
    """Compiles the smallm2 module (case i of smallm2_launch = the i-th smallm2 ROUTES row)."""
    return load_inline("smallm2_small_" + hashlib.sha1((SMALLM2_CPP + SMALLM2_CUDA).encode()).hexdigest()[:12], cpp_sources=SMALLM2_CPP, cuda_sources=SMALLM2_CUDA, functions=['smallm2_launch'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True, verbose=False, with_pytorch_error_handling=False)
def smallm2_launch_raw(mod, inst_id, sp, x, out):
    """Launches smallm2 instance inst_id on stream pack sp: x -> out; returns its code (0 = ok)."""
    return mod.smallm2_launch(inst_id, sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), sp['esc'].data_ptr(), x.shape[0], sp['t01'], torch.cuda.current_stream().cuda_stream, sp['etab'].data_ptr(), sp['pmax'])
def smallm2_verify_onehot(mod, inst_id, sp, exact, rows_per_launch):
    """Every one-hot x row (rows_per_launch per launch) returns its W column exactly."""
    n, k = exact.shape
    mm = rows_per_launch
    dev = exact.device
    got = torch.empty(k // mm, mm, n, dtype=torch.bfloat16, device=dev)
    eye = torch.eye(k, dtype=torch.bfloat16, device=dev).view(k // mm, mm, k)
    for i in range(k // mm):
        if smallm2_launch_raw(mod, inst_id, sp, eye[i], got[i]) != 0:
            return False
    return bool(torch.equal(got.view(k, n), exact.t()))
def smallm2_verify_random(mod, inst_id, sp, w_rows, ms, seed=11):
    """Random x at each m of ms (last row one-hot): finite, within tol / 4 (whole) and tol (per row) of FP64."""
    n, k = w_rows.shape
    tol = 0.01
    gen = torch.Generator(device=w_rows.device).manual_seed(seed)
    for m in ms:
        x = torch.randn((m, k), generator=gen, device=w_rows.device)
        x[m - 1].zero_()
        x[m - 1, (seed * 131 + m) % k] = 16.0
        x = x.to(torch.bfloat16)
        ref = (x.double() @ w_rows.double().T).to(torch.bfloat16).double()
        out = torch.empty((m, n), dtype=torch.bfloat16, device=w_rows.device)
        if smallm2_launch_raw(mod, inst_id, sp, x, out) != 0:
            return False
        diff = out.double() - ref
        rows = diff.norm(dim=1) / torch.maximum(ref.norm(dim=1), 0.1 * ref.norm(dim=1).mean())
        if not bool(torch.isfinite(out).all()) or float(diff.norm() / ref.norm()) > tol / 4 or float(rows.max()) > tol or (float(rows[m - 1]) > 0.00025):
            return False
    return True
def smallm2_plan(mod, inst_id, w, layer, m, inst):
    """Pack, stream and check route (layer, m) on instance inst (case inst_id): the one-hot check (8 MT tokens per launch) and
    the random check at m = 8 MT; None when a step fails (the shape then takes its next ROUTES row)."""
    mt, wr, wk, ku, layout = inst[0], inst[5], inst[6], inst[7], inst[10]
    w_rows = w[:_out_rows(layer, m, w)].contiguous()
    pk = smallm2_pack_format(w_rows, layout)
    sp = None if pk is None else smallm2_stream(pk, wr, wk, ku)
    if sp is None:
        return None
    tab = smallm2_escape_table(w_rows, pk, wr) if inst[11] else (sp['esc'], 1)
    if tab is None:
        return None
    sp = dict(sp, etab=tab[0], pmax=tab[1])
    ms = [8 * mt]
    if not (smallm2_verify_onehot(mod, inst_id, sp, w_rows, 8 * mt) and smallm2_verify_random(mod, inst_id, sp, w_rows, ms)):
        return None
    return dict(sp, inst_id=inst_id)
def prepare_smallm2(weights) -> dict:
    """Builds smallm2 and keeps the plan of each smallm2 ROUTES row (config: its instance) that passes its checks:
    st['plans'][(layer, m)]."""
    mod = _built(smallm2_build)
    st = {'mod': mod, 'plans': {}}
    for i, (layer, m, _, _, _, inst) in enumerate(_rows("smallm2")):
        plan = smallm2_plan(mod, i, weights[layer], layer, m, inst)
        if plan is not None:
            st['plans'][layer, m] = plan
    return st
def _run_smallm2(x, layer, n, st) -> torch.Tensor | None:
    """smallm2 at (layer, m = x rows) on its checked plan (dispatch fixes K, n and an aligned x); None when that shape has no
    plan or the launch fails."""
    plan = st['plans'].get((layer, x.shape[0]))
    if plan is None:
        return None
    x = x.contiguous()
    out = torch.empty((x.shape[0], n), device=x.device, dtype=torch.bfloat16)
    return out if smallm2_launch_raw(st['mod'], plan['inst_id'], plan, x, out) == 0 else None
# ol_projection: o m128 wgmma GEMM, TMA-fed 128 x 128 tiles. Grid (8192 / 64, ceil(m / 128)), 2 warpgroups: warpgroup 0
# runs wgmma on a 4-stage ring (mbarrier full / empty), one thread of warpgroup 1 refills it (W bulk copy, x TMA).
OLAYER_CUDA = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define OD __device__ __forceinline__
OD uint32_t ol_addr(void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
OD void ol_wait(uint32_t b,int ph) {
  asm volatile("{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra W;}" :: "r"(b),"r"(ph) : "memory");
}
OD void ol_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(b) : "memory"); }
OD uint64_t ol_desc(uint32_t a) { return uint64_t((a&0x3ffff)>>4) | (uint64_t(64)<<32) | (uint64_t(1)<<62); }
OD void ol_tma(uint32_t d,const void* map,int row,int kb,uint32_t b,uint64_t p) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;" :: "r"(d),"l"(map),"r"(row),"r"(kb),"r"(b),"l"(p) : "memory");
}
""" + DEVICE_WGMMA128 + r"""
OD void ol_mma64(float* a,uint64_t w,uint64_t x) {
          asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, 0, 0;" : "+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3]),"+f"(a[4]),"+f"(a[5]),"+f"(a[6]),"+f"(a[7]),"+f"(a[8]),"+f"(a[9]),"+f"(a[10]),"+f"(a[11]),"+f"(a[12]),"+f"(a[13]),"+f"(a[14]),"+f"(a[15]),"+f"(a[16]),"+f"(a[17]),"+f"(a[18]),"+f"(a[19]),"+f"(a[20]),"+f"(a[21]),"+f"(a[22]),"+f"(a[23]),"+f"(a[24]),"+f"(a[25]),"+f"(a[26]),"+f"(a[27]),"+f"(a[28]),"+f"(a[29]),"+f"(a[30]),"+f"(a[31]) : "l"(w),"l"(x));
        }
// One CTA = 64 output rows x BN tokens. Warpgroup 0 runs the wgmma on an ST-stage ring and keeps one group in flight
// (wait_group 1); thread CT (warpgroup 1) refills the ring: W by one 1D bulk copy per stage from the pre-swizzled pack
// (pack_olayer, L2 evict_first), x by TMA (evict_last).
namespace olc {  // the one instance (o m128)
constexpr int BN = 128, BK = 128, ST = 4;   // tokens per CTA, k per stage, ring stages
constexpr int R = 64, CT = 128, TH = CT + 128;   // output rows per CTA, consumer threads, all threads
constexpr int AB = 64 * BK * 2, SB = (64 + BN) * BK * 2, IT = 1024 / BK;   // W bytes, bytes per stage, stages over K
constexpr int MAIN = ST * (SB + 16) + 16, EPI = BN * R * 2, SMEM = MAIN > EPI ? MAIN : EPI;
}  // namespace olc
__global__ __launch_bounds__(olc::TH) void ol_projection(const __grid_constant__ CUtensorMap tx,
    const uint8_t* w,const __grid_constant__ CUtensorMap to) {
  using namespace olc;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint32_t base=ol_addr(sm),full=base+ST*SB,empty=full+ST*8,lastk=empty+ST*8;
  int tid=threadIdx.x,nt=blockIdx.x,mt=blockIdx.y;
  uint64_t pw,px;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
  auto load=[&](int i) {
    int s=i%ST;
    const int wa=i==IT-1 ? AB/2 : AB;  // the last stage's W k-block 1 goes on its own barrier (lastk), issued last
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB-AB+wa) : "memory");
    const uint8_t* src=w+((long)nt*IT+i)*AB;
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" :: "r"(base+s*SB),"l"(src),"r"(wa),"r"(full+s*8),"l"(pw) : "memory");
    ol_tma(base+s*SB+AB,&tx,mt*BN,i*(BK/64),full+s*8,px);
    if(i==IT-1) {
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(lastk),"r"(AB/2) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" :: "r"(base+s*SB+AB/2),"l"(src+AB/2),"r"(AB/2),"r"(lastk),"l"(pw) : "memory");
    }
  };
  if(tid==CT) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full+s*8) : "memory");
      asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" :: "r"(empty+s*8),"n"(1) : "memory");
    }
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(lastk) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    #pragma unroll
    for(int i=0;i<ST && i<IT;i++) load(i);
  }
  __syncthreads();
  if(tid>=CT) {
    if(tid==CT) {
      #pragma unroll 1
      for(int i=ST;i<IT;i++) {ol_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
    }
  } else {
    float a[BN/2];
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("mov.f32 %0,0f00000000;" : "=f"(a[j]) :: "memory");
    #pragma unroll 1
    for(int i=0;i<IT-1;i++) {
      int s=i%ST;
      ol_wait(full+s*8,(i/ST)&1);
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for(int kk=0;kk<BK/16;kk++) {
        uint64_t aw=ol_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);
        uint64_t ax=ol_desc(base+s*SB+AB+(kk/4)*BN*128+(kk%4)*32);
        wgmma128(a,aw,ax);
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      int done=i-1;
      if(done>=0 && done+ST<IT && tid%128==0) ol_arrive(empty+(done%ST)*8);
    }
    {  // the last stage as two token halves: half 0's exit runs under half 1's wgmma group
      constexpr int i=IT-1, s=i%ST;
      ol_wait(full+s*8,(i/ST)&1);
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for(int h=0;h<2;h++) {
        #pragma unroll
        for(int kk=0;kk<BK/16;kk++) {
          if(h==0 && kk==BK/32) ol_wait(lastk,0);  // k-block 1 of the last stage landed
          uint64_t aw=ol_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);
          uint64_t ax=ol_desc(base+s*SB+AB+(kk/4)*BN*128+h*(BN/2)*128+(kk%4)*32);
          ol_mma64(a+h*(BN/4),aw,ax);
        }
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      }
    }
    #pragma unroll
    for(int h=0;h<2;h++) {
      if(h==0) {
        asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");  // stage IT - 2 and half 0 retired, half 1 in flight
      } else {
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
      }
      #pragma unroll
      for(int j=h*(BN/4);j<(h+1)*(BN/4);j++) asm volatile("" : "+f"(a[j]) :: "memory");
      if(h==0) asm volatile("bar.sync 1,%0;" :: "n"(CT) : "memory");  // every warp is past stage IT - 2: slot 0 is free for the tile
      #pragma unroll
      for(int j=h*(BN/16);j<(h+1)*(BN/16);j++) {
        __nv_bfloat162 lo=__floats2bfloat162_rn(a[4*j],a[4*j+1]);
        __nv_bfloat162 hi=__floats2bfloat162_rn(a[4*j+2],a[4*j+3]);
        int rb=((tid%128)/32)*16+((tid%16)/8)*8,cb=8*j+(tid%8);
        uint32_t d=base+cb*128+((((rb>>3)^cb)&7)<<4);  // SW128 [token][64]: 16-B chunk rb / 8 XOR token % 8
        asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" :: "r"(d),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi) : "memory");
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // stmatrix (generic) writes -> the bulk store's async read
      asm volatile("bar.sync 1,%0;" :: "n"(CT) : "memory");
      if(tid==0) {
        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0,{%1,%2}],[%3];" :: "l"(&to),"r"(nt*R),"r"(mt*BN+h*(BN/2)),"r"(base+h*(BN/2)*128) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      }
    }
    if(tid==0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
  }
}

""" + TMAP_HOST + TMAP_BF16_2D + r"""// x [m, 1024] as (64 k, m rows, 16 k blocks), box (64, BN, BK / 64)
static int ol_map_x(CUtensorMap* tm, const void* ptr, int m) {
  const cuuint64_t dims[] = {64, uint64_t(m), 16}, stride[] = {2048, 128};
  const cuuint32_t b[] = {64, uint32_t(olc::BN), uint32_t(olc::BK / 64)};
  return tmap_encode(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, ptr, dims, stride, b);
}
int ol_launch(int64_t x,int64_t w,int64_t out,int m,int64_t stream) {
  using namespace olc;
  static bool configured=false;
  if(!configured) {
    int rc=cudaFuncSetAttribute(ol_projection,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);if(rc)return rc;
    configured=true;
  }
  CUtensorMap tx;
  CUtensorMap to;
  int rc=ol_map_x(&tx,(void*)x,m);if(rc)return rc;
  rc=tmap_bf16_2d(&to,(void*)out,8192,m,BN/2);if(rc)return rc;
  ol_projection<<<dim3(8192/R,(m+BN-1)/BN),TH,SMEM,(cudaStream_t)stream>>>(tx,(const uint8_t*)w,to);
  return int(cudaGetLastError());
}
"""
OLAYER_CPP = r"""#include <pybind11/pybind11.h>
#include <stdint.h>
int ol_launch(int64_t,int64_t,int64_t,int,int64_t);
"""
def build_olayer():
    """Compiles the olayer module (ol_projection, the o m128 GEMM)."""
    return load_inline("olayer_" + hashlib.sha1((OLAYER_CPP + OLAYER_CUDA).encode()).hexdigest()[:12], cpp_sources=OLAYER_CPP, cuda_sources=OLAYER_CUDA, functions=['ol_launch'], extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True, with_pytorch_error_handling=False)
def prepare_olayer(weights) -> dict:
    """The olayer module and the o weights in ol_projection's swizzled tile order."""
    return {'mod': _built(build_olayer), 'packed': pack_olayer(weights['o'].contiguous())}
def _run_olayer(x, layer, n, st) -> torch.Tensor | None:
    """o m128 (the olayer row; dispatch fixes layer, n 8192 and an aligned x): None when the launch fails."""
    x = x.contiguous()
    out = torch.empty((x.shape[0], 8192), device=x.device, dtype=torch.bfloat16)
    rc = st['mod'].ol_launch(x.data_ptr(), st['packed'].data_ptr(), out.data_ptr(), x.shape[0], torch.cuda.current_stream().cuda_stream)
    return None if rc else out
# cgemv / sk2 (kernels of the cgemv_sk2_rk module) and smallm2 / olayer (own modules): launches and the prepare step.
def launch_cgemv(x, n, state, layer):
    """cgemv at m1 of layer (arg = the layer)."""
    return _run_cgemv(x, layer, x.shape[0], n, state)
def launch_sk2(x, n, state, layer):
    """sk2 at o m32 (arg = the layer)."""
    return _run_sk2(x, x.shape[0], n, x.shape[1], state)
def launch_smallm2(x, n, state, layer):
    """smallm2 on its checked plan for (layer, m) (arg = the layer); None when the launch fails."""
    return _run_smallm2(x, layer, n, state["smallm2"])
def launch_olayer(x, n, state, layer):
    """olayer at o m128 (arg = the layer); None when the launch fails."""
    return _run_olayer(x, layer, n, state["olayer"])
def prepare_cgemv_sk2_smallm2_olayer(weights, state):
    """Builds the cgemv_sk2_rk module (cgemv / sk2 packs in state["cg"] / state["sk2"]) and smallm2 / olayer (state["smallm2"] /
    state["olayer"]), then runs each of their ROUTES rows once at its shape: state["ready"][(row, m, n)] = layer where the output
    passes the check."""
    dev = weights["qkv_gate"].device
    state["cg"] = {}
    with _route_attempt("cgemv / sk2"):
        _cgemv_sk2_rk_module(state)
        prepare_cgemv(weights, state)
        prepare_sk2(weights, state)
    torch.cuda.synchronize(dev)
    with _route_attempt("smallm2 / olayer"), torch.cuda.device(dev):
        state["olayer"] = prepare_olayer(weights)
        state["smallm2"] = prepare_smallm2(weights)
    torch.cuda.synchronize(dev)
    g = torch.Generator(device=dev).manual_seed(4242)
    for row in _rows("cgemv", "sk2", "smallm2", "olayer"):
        layer, route = row[0], row[4]
        w = weights[layer]
        n = w.shape[0] if row[3] is None else row[3]
        for m in range(row[1], row[2] + 1):
            x = torch.randn((m, w.shape[1]), generator=g, device=w.device).to(torch.bfloat16)
            with _route_attempt(route):
                y = ROUTE_LAUNCH[route](x, n, state, layer)
                if y is None:
                    print(f"route {route} not used: no kernel served its check at {layer} m{m}", file=sys.stderr)
                elif _check_route((route, layer, m), x, y, w, layer, n):
                    state["ready"][(row, m, n)] = layer
    torch.cuda.synchronize()
# ==== S3 pooler: m5-8 / m16 xt (pkw with x by TMA) ====
# pkw_xt: the pkw kernel reading x by one TMA box per stage (PKW_XT = 1), on the pooler's staged-x pkw pack.
# pkw_xt module: PKW_SRC compiled with PKW_XT = 1 (x by one 2-D TMA box per stage) at EM 32, its host launcher (grid as
# pkw; TT 8 or 16 tokens per CTA).
PKW_XT_SRC = MODULE_PRELUDE + r"""
#include <cudaTypedefs.h>

#include <ATen/cuda/CUDAContext.h>
""" + PKW_SRC + r"""
""" + TMAP_HOST + TMAP_BF16_2D + r"""template <int TT, int ST>
static void run(torch::Tensor w, torch::Tensor rsc, torch::Tensor x, torch::Tensor out, torch::Tensor etab, torch::Tensor ecnt,
                int64_t T) {
  const int M = x.size(0), K = x.size(1), N = out.size(1);
  auto kern = pkw<TT, ST, 32, 0>;  // EM 32: prepare runs xt only on a pack with EM 32
  const int smem = ST * (TT * 512 + 2 * 3072) + 1024;
  static bool init = false;
  if (!init) { TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess); init = true; }
  CUtensorMap xm;
  TORCH_CHECK(tmap_bf16_2d(&xm, x.data_ptr(), K, M, TT) == 0);
  dim3 grid(N / OT, (M + TT - 1) / TT), block(PKW_THREADS);
  kern<<<grid, block, smem, at::cuda::getCurrentCUDAStream()>>>((const U4*)w.data_ptr(), (const float*)rsc.data_ptr(),
      (const unsigned short*)x.data_ptr(), (unsigned short*)out.data_ptr(), (const int4*)etab.data_ptr(),
      (const int*)ecnt.data_ptr(), M, N, K, (int)T, xm);
}
void pkw_xt(torch::Tensor w, torch::Tensor rsc, torch::Tensor x, torch::Tensor out, torch::Tensor etab, torch::Tensor ecnt,
            int64_t T, int64_t tt) {
  if (tt == 8) return run<8, 8>(w, rsc, x, out, etab, ecnt, T);
  if (tt == 16) return run<16, 4>(w, rsc, x, out, etab, ecnt, T);  // TT16 x 4 stages = 57 KB, 2 CTAs/SM
  TORCH_CHECK(false, "pkw_xt config");
}
"""
PKW_XT_CPP = r"""#include <torch/extension.h>
void pkw_xt(torch::Tensor w, torch::Tensor rsc, torch::Tensor x, torch::Tensor out, torch::Tensor etab, torch::Tensor ecnt, int64_t T, int64_t tt);"""
def _li_xt():
    """Compiles pkw_xt: PKW_SRC with x by TMA (PKW_XT = 1) and its host launcher."""
    return load_inline("pkwxt_" + hashlib.sha1((PKW_XT_CPP + PKW_XT_SRC).encode()).hexdigest()[:12], cpp_sources=PKW_XT_CPP, cuda_sources=PKW_XT_SRC, functions=['pkw_xt'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-DPKW_XT=1'], no_implicit_headers=True)
def prepare_xt(state):
    """pkw_xt on the pooler's staged-x pkw pack: every m of the 8-token row, then the 16-token row's m, through _pkw_check; the
    rows are ready with (module, pack, token tile) only after every check ran (a raise leaves no xt route)."""
    stp = state.get("pk_pooler")
    if stp is None or stp["em"] != 32:  # pkw_xt runs the pooler's staged-x pack and is compiled at EM 32 only
        return
    with _route_attempt("xt"):
        mod = state["mod"]["xt"] = _built(_li_xt)
        w = state["pooler"]
        r8, r16 = [next(r for r in _rows("xt") if r[5] == tt) for tt in (8, 16)]
        if _pkw_check(("xt", (r8[1], r8[2])), lambda x, n: _run_xt(mod, x, stp, n), w, "pooler", list(range(r8[1], r8[2] + 1))):
            ok16 = _pkw_check(("xt16", r16[1]), lambda x, n: _run_xt(mod, x, stp, n, 16), w, "pooler", [r16[1]])
            _set_ready(state, [r8] + [r16] * ok16, lambda row, m: (mod, stp, row[5]))
def _run_xt(mod, x, st, n, tt=8):
    """pkw_xt with token tile tt on pack st: x [m, K] -> BF16 [m, n]."""
    out = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
    mod.pkw_xt(st["w"], st["rsc"], x, out, st["etab"], st["ecnt"], st["T"], tt)
    return out
def launch_xt(x, n, state, arg):
    """pkw_xt on its row's pack: arg = (module, pack, token tile)."""
    mod, st, tt = arg
    return _run_xt(mod, x.contiguous(), st, n, tt)
# ==== S4 unpooler: m8 cgm8 (the GEMV12 family's table, pack and round trip follow it); m128 rqcl is with rq in S1 ====
# cgm8: the cgm1 tensor-core GEMV at 8 tokens on the unpooler's first 1024 rows.

# cgm8_kernel: unpooler m8 GEMV on the window 12-bit fragment pack. Grid N / 16 (16 rows per CTA), 8 compute warps +
# 1 escape warp; the escape corrections and the warps' partials meet in shared memory after __syncthreads.
CGM8_SRC = MODULE_PRELUDE + r"""
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
""" + GEMV12_ESC_DELTA + r"""
""" + GEMV12_HIB7 + r"""
// cgm8_kernel: CGM1's tensor-core GEMV at m = 8 (W = mma A, 16 rows / CTA; x = mma B, 8 tokens).
__global__ void cgm8_kernel(const uint4* __restrict__ P, const __nv_bfloat16* __restrict__ x,
    const int2* __restrict__ etab, int pmax, __nv_bfloat16* __restrict__ out, uint32_t base4, int N) {
  constexpr int NTH = 256, K = 4096, NW = NTH / 32, SB = K / 16 / NW, CH = SB / 2 + SB / 4;
  static_assert(SB % 4 == 0 && SB >= 4, "cgm8: K / 16 / warps must be a multiple of 4");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float red[NW][16][9];
  __shared__ float corr[16 * 8];
  if (warp == NW) {   // escape warp: lane = 8 sub + tok
    const int2* tb = etab + (size_t)blockIdx.x * pmax;
    int2 mine = make_int2(0, 0);
    if (lane < pmax) mine = __ldg(&tb[lane]);
    const int cnt = __shfl_sync(0xffffffffu, mine.x, 0);
    const int tok = lane & 7, sub = lane >> 3;
    for (int i = lane; i < 128; i += 32) corr[i] = 0.f;
    __syncwarp();
    for (int i0 = 1; i0 <= cnt; i0 += 4) {
      const int e = i0 + sub;
      int2 en = make_int2(__shfl_sync(0xffffffffu, mine.x, e < 32 ? e : 0), __shfl_sync(0xffffffffu, mine.y, e < 32 ? e : 0));
      if (e >= 32 && e <= cnt) en = __ldg(&tb[e]);
      float c = 0.f;
      int rl = -1;
      if (e <= cnt) {
        c = __bfloat162float(x[(size_t)tok * K + (en.x & 0xFFFF)]) * esc_delta((uint32_t)en.y, base4 & 0xFFu);
        rl = en.x >> 16;
      }
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        if (sub == q && rl >= 0) corr[rl * 8 + tok] += c;
        __syncwarp();
      }
    }
  } else {
    const int g = lane >> 2, t = lane & 3;
    const uint4* pp = P + ((size_t)(blockIdx.x * NW + warp) * CH) * 32 + lane;
    uint4 wv[CH];
#pragma unroll
    for (int q = 0; q < CH; ++q) wv[q] = __ldg(pp + 32 * q);
    uint4 xq[SB / 2];
    const __nv_bfloat16* xp = x + (size_t)g * K + 32 * (warp * (SB / 2)) + 8 * t;
#pragma unroll
    for (int j = 0; j < SB / 2; ++j) xq[j] = __ldg(reinterpret_cast<const uint4*>(xp + 32 * j));
    float c[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int bb = 0; bb < SB; ++bb) {
      const uint4 lq = wv[bb / 2], cq = wv[SB / 2 + bb / 4];
      const uint32_t lowA = (bb & 1) ? lq.z : lq.x, lowB = (bb & 1) ? lq.w : lq.y;
      const uint32_t cw = (bb & 3) == 0 ? cq.x : (bb & 3) == 1 ? cq.y : (bb & 3) == 2 ? cq.z : cq.w;
      const uint32_t ha = cg_hib7(cw, base4), hb = cg_hib7(cg_rot4(cw), base4);
      const uint32_t a0 = __byte_perm(lowA, ha, 0x5140), a1 = __byte_perm(lowA, ha, 0x7362);
      const uint32_t a2 = __byte_perm(lowB, hb, 0x5140), a3 = __byte_perm(lowB, hb, 0x7362);
      const uint4 xv = xq[bb / 2];
      const uint32_t b0 = (bb & 1) ? xv.z : xv.x, b1 = (bb & 1) ? xv.w : xv.y;
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(c[bb & 1][0]), "+f"(c[bb & 1][1]), "+f"(c[bb & 1][2]), "+f"(c[bb & 1][3])
                   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    red[warp][g][2 * t] = c[0][0] + c[1][0];
    red[warp][g][2 * t + 1] = c[0][1] + c[1][1];
    red[warp][g + 8][2 * t] = c[0][2] + c[1][2];
    red[warp][g + 8][2 * t + 1] = c[0][3] + c[1][3];
  }
  __syncthreads();
  for (int i = tid; i < 128; i += NTH + 32) {   // thread (tok, row); 128 outputs
    const int tk = i >> 4, r = i & 15;
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < NW; ++w) v += red[w][r][tk];
    v += corr[r * 8 + tk];
    out[(size_t)tk * N + blockIdx.x * 16 + r] = __float2bfloat16_rn(v);
  }
}

void cgm8_run(at::Tensor P, at::Tensor x, at::Tensor etab, int64_t pmax, at::Tensor out, int64_t base4) {
  const int N = out.size(1);
  cgm8_kernel<<<N / 16, 256 + 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint4*>(P.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<const int2*>(etab.data_ptr<int>()), (int)pmax, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (uint32_t)base4, N);
}
"""
CGM8_CPP = r"""#include <torch/extension.h>
void cgm8_run(at::Tensor P, at::Tensor x, at::Tensor etab, int64_t pmax, at::Tensor out, int64_t base4);"""
def _li_cgm8():
    """Compiles the cgm8 module."""
    return load_inline("cgm8_" + hashlib.sha1((CGM8_CPP + CGM8_SRC).encode()).hexdigest()[:12], cpp_sources=CGM8_CPP, cuda_sources=CGM8_SRC, functions=['cgm8_run'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-maxrregcount=136'], no_implicit_headers=True)
def _cgm8_place(p, q, s, g, t, rsel, koff, nb):
    """cgm8_kernel's layout (16 rows per block): A row g of block p is weight row 16 p + g, row g + 8 is 16 p + g + 8 (rsel); A
    column kk of k step s of warp q meets x[tok][32 (S / 2) + 8 t + 4 (S % 2) + 2 (kk / 8) + kk % 2], S = q * nb + s, kk = 2 t + koff."""
    S = q * nb + s
    return 16 * p + g + 8 * rsel, 32 * (S // 2) + 8 * t + 4 * (S % 2) + (koff % 8) + 2 * (koff // 8)
def _run_cgm8(mod, x, pk):
    """cgm8 on pack pk = (fragments, escape table, pmax, base4, n): x [8, K] -> BF16 [8, n]."""
    P, tab, pmax, base4, n = pk
    out = torch.empty((8, n), dtype=torch.bfloat16, device=x.device)
    mod.cgm8_run(P, x, tab, pmax, out, base4)
    return out
def launch_cgm8(x, n, state, arg):
    """cgm8 on its row's pack: arg = (module, pack)."""
    return _run_cgm8(arg[0], x.contiguous(), arg[1])
# route -> (builder, run, tokens, rows per block, K per k step, fragment layout)
GEMV12 = {"cgm1": (_li_cgm1, _run_cgm1, 1, 2, 128, _cgm1_place),
          "cgm8": (_li_cgm8, _run_cgm8, 8, 16, 16, _cgm8_place)}
def _gemv12_pack(w, route):
    """Fragment pack of w for a GEMV12 route (cgm1 / cgm8): low bytes and 4-bit codes in its mma A-fragment order."""
    *_, rpb, ks, place = GEMV12[route]
    n, k = w.shape
    low, code = _gemv12_codes_and_low(w)
    return _gemv12_fragment_pack(low, code, n // rpb, k // ks // GEMV12_WARPS, place, sign7=route in ("cgm1", "cgm8"))
def _gemv12_round_trip(w, pk, route):
    """The pack pk decodes (as the route's kernel reads it) plus its escape corrections back to w exactly."""
    P, tab, pmax, base4, n = pk
    *_, rpb, ks, place = GEMV12[route]
    bits, row, col = _gemv12_fragment_cells(P, n // rpb, w.shape[1] // ks // GEMV12_WARPS, base4, place, sign7=route in ("cgm1", "cgm8"))
    return _gemv12_effective_equal(w, bits, row, col, tab, pmax, rpb, base4)
# ==== S5 router (FP32 out): m1 rcg / rgemv, m2-16 k1r (m8 / m16 routertail), m32 / 128 / 256 rkt > rk, else hilo / mm_add ====
# The router's W is FP32: kernels read it as FP32 (rgemv) or as the exact BF16 pair hi + lo; every output is FP32.
# rcg_kernel: router m1 on the exact BF16 hi + lo pair in the 12-bit fragment pack (cgm1's layout). Grid 256 (one
# output, i.e. its hi and lo rows, per CTA), 16 compute warps + 1 escape warp (FP32 deltas); fixed-order
# shared-memory sum after __syncthreads.
RCG_SRC = MODULE_PRELUDE + r"""#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <stdint.h>
// Every lane owns a contiguous 32-element K run, so x comes in four 16 B loads per lane; the eight diagonal lanes {0, 4, 9, 13,
// 18, 22, 27, 31} are a coset of three xor masks, so the warp reduce takes three shuffles.
""" + GEMV12_HIB7 + r"""__global__ void __launch_bounds__(512 + 32, 1) rcg_kernel(const uint4* __restrict__ P, const __nv_bfloat16* __restrict__ x,
    const int2* __restrict__ etab, int pmax, float* __restrict__ out, uint32_t base4) {
  constexpr int NTH = 512, K = 8192, NWARP = NTH / 32, BPW = K / 128 / NWARP, CH = BPW / 2 + BPW / 4;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float red[NWARP + 1];
  float v = 0.f;
  if (warp == NWARP) {
    const int2* tb = etab + (size_t)blockIdx.x * pmax;
    int2 mine = make_int2(0, 0);
    if (lane < pmax) mine = __ldg(&tb[lane]);
    const int cnt = __shfl_sync(0xffffffffu, mine.x, 0);
    for (int i0 = 0; i0 <= cnt; i0 += 32) {
      const int i = i0 + lane;
      int2 en = mine;
      if (i0 > 0) en = (i <= cnt) ? __ldg(&tb[i]) : make_int2(0, 0);
      if (i >= 1 && i <= cnt) v += __bfloat162float(x[en.x & 0xFFFF]) * __int_as_float(en.y);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  } else {
    const int g = lane >> 2, t = lane & 3;
    const uint4* pp = P + ((size_t)(blockIdx.x * NWARP + warp) * CH) * 32 + lane;
    uint4 wv[CH], xq[BPW / 2];
#pragma unroll
    for (int j = 0; j < BPW / 2; ++j) xq[j] = __ldg(reinterpret_cast<const uint4*>(x + warp * (BPW * 128) + lane * (4 * BPW) + j * 8));
#pragma unroll
    for (int q = 0; q < CH; ++q) wv[q] = __ldg(pp + 32 * q);
    float A[2][4] = {};  // two accumulator sets: even / odd k steps
#pragma unroll
    for (int bb = 0; bb < BPW; ++bb) {
      const uint4 lq = wv[bb / 2], cq = wv[BPW / 2 + bb / 4], xv = xq[bb / 2];
      const uint32_t lowA = (bb & 1) ? lq.z : lq.x, lowB = (bb & 1) ? lq.w : lq.y;
      const uint32_t cw = (bb & 3) == 0 ? cq.x : (bb & 3) == 1 ? cq.y : (bb & 3) == 2 ? cq.z : cq.w;
      const uint32_t ha = cg_hib7(cw, base4), hb = cg_hib7(cg_rot4(cw), base4);
      const uint32_t a0 = __byte_perm(lowA, ha, 0x5140), a1 = __byte_perm(lowA, ha, 0x7362);
      const uint32_t a2 = __byte_perm(lowB, hb, 0x5140), a3 = __byte_perm(lowB, hb, 0x7362);
      const uint32_t b0 = (bb & 1) ? xv.z : xv.x, b1 = (bb & 1) ? xv.w : xv.y;
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(A[bb & 1][0]), "+f"(A[bb & 1][1]), "+f"(A[bb & 1][2]), "+f"(A[bb & 1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    const float c0 = A[0][0] + A[1][0], c1 = A[0][1] + A[1][1], c2 = A[0][2] + A[1][2], c3 = A[0][3] + A[1][3];
    if (t == (g >> 1)) v = (g & 1) ? c1 + c3 : c0 + c2;
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 9);
    v += __shfl_xor_sync(0xffffffffu, v, 18);
  }
  if (lane == 0) red[warp] = v;
  __syncthreads();
  if (tid == 0) {
    float s = 0.f;
#pragma unroll
    for (int q = 0; q <= NWARP; ++q) s += red[q];
    out[blockIdx.x] = s;
  }
}
void rcg_run(at::Tensor P, at::Tensor x, at::Tensor etab, int64_t pmax, at::Tensor out, int64_t base4) {
  rcg_kernel<<<(int)out.size(1), 512 + 32, 0, at::cuda::getCurrentCUDAStream()>>>(reinterpret_cast<const uint4*>(P.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<const int2*>(etab.data_ptr<int>()), (int)pmax, out.data_ptr<float>(), (uint32_t)base4);
}
"""
RCG_CPP = r"""#include <torch/extension.h>
void rcg_run(torch::Tensor P, torch::Tensor x, torch::Tensor etab, int64_t pmax, torch::Tensor out, int64_t base4);"""
# RCG: router m1 on the exact BF16 hi + lo pair (hi = bf16(W), lo = bf16(W - hi)) in 12 bits per element (the CGM1 encoding, one
# exponent window per part, escapes as exact FP32 deltas). prepare enables the route only when every element decodes exactly
# and the outputs pass _chk; otherwise router m1 uses rgemv.
def _li_rcg():
    """Compiles the rcg module."""
    return load_inline("rcg_" + hashlib.sha1((RCG_CPP + RCG_SRC).encode()).hexdigest()[:12], cpp_sources=RCG_CPP, cuda_sources=RCG_SRC, functions=['rcg_run'], extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True)
def prepare_rcg(state):
    """rcg at router m1: exact round trip, 4 runs within 2e-5 of FP64 and 1e-6 of the hi + lo pair,
    every escaped column and column 5 exact on a one-hot x; ready with (module, pack)."""
    with _route_attempt("rcg"):
        mod = state["mod"]["rcg"] = _li_rcg()
        w = state["router"].contiguous()
        pk = pack_rcg(w)
        if not check_round_trip(("rcg", 1), lambda: _rcg_round_trip(w, pk)):
            return
        hi = w.to(torch.bfloat16)
        pair = hi.double() + (w - hi.float()).to(torch.bfloat16).double()
        gen = torch.Generator(device=w.device).manual_seed(25601)
        x = torch.randn((1, w.shape[1]), generator=gen, device=w.device).to(torch.bfloat16)
        ref = x.double() @ w.double().T
        outs = [_run_rcg(mod, x, pk) for _ in range(4)]
        pairs = [(x, o) for o in outs]
        rx = x.double() @ pair.T
        torch.cuda.synchronize()
        ok = max(_rel_err(o.double(), ref) for o in outs) < 2e-5 and max(_rel_err(o.double(), rx) for o in outs) < 1e-6
        for c in pk[4].tolist() + [5]:  # every escaped column and a plain one: the pair comes back exactly
            one = torch.zeros_like(x)
            one[0, c] = 8.0
            y = _run_rcg(mod, one, pk)
            torch.cuda.synchronize()
            ok = ok and float((y.double()[0] - 8.0 * pair[:, c]).abs().max()) <= 2.0 ** -21 * 8.0 * float(pair[:, c].abs().max())
            pairs = pairs[:5] + [(one, y)]
        if _chk(("rcg", 1), ok, pairs, w, "router"):
            _set_ready(state, _rows("rcg"), lambda row, m: (mod, pk))
    torch.cuda.synchronize()
def _run_rcg(mod, x, pk):
    """rcg on pack pk: x [1, K] -> FP32 [1, 256]."""
    out = torch.empty((1, 256), dtype=torch.float32, device=x.device)
    mod.rcg_run(pk[0], x, pk[1], pk[2], out, pk[3])
    return out
def launch_rcg(x, n, state, arg):
    """rcg on the router m1 pack: arg = (module, pack)."""
    return _run_rcg(arg[0], x.contiguous(), arg[1])
RGEMV_CUDA = r"""// ============================================================================ router GEMV (m = 1): FP32 weights
// read directly (no hi/lo split), ROWS = 1 row per CTA, MMAX = 1 token, 256 threads; thread i owns k = 8i + 2048j (j < 4):
// every weight and x load is issued before the first FMA; warp butterfly then a fixed-order cross-warp sum (deterministic).
__global__ void __launch_bounds__(256) rgemv_kernel(const float* __restrict__ W, const __nv_bfloat16* __restrict__ x,
                                                    float* __restrict__ out, int M, int N) {
  constexpr int K = 8192, ROWS = 1, MMAX = 1;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = blockIdx.x * ROWS;
  float4 w[ROWS][8];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float4* p = reinterpret_cast<const float4*>(W + (size_t)(r0 + r) * K + j * 2048 + tid * 8);
      w[r][2 * j] = __ldg(p); w[r][2 * j + 1] = __ldg(p + 1);
    }
  float acc[ROWS][MMAX];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int t = 0; t < MMAX; ++t) acc[r][t] = 0.f;
#pragma unroll
  for (int t = 0; t < MMAX; ++t) {
    if (t >= M) break;
    uint4 xv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) xv[j] = __ldg(reinterpret_cast<const uint4*>(x + (size_t)t * K + j * 2048 + tid * 8));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&xv[j]);
      float xf[8];
#pragma unroll
      for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(h[e]); xf[2 * e] = f.x; xf[2 * e + 1] = f.y; }
#pragma unroll
      for (int r = 0; r < ROWS; ++r) {
        const float4 a = w[r][2 * j], b = w[r][2 * j + 1];
        float v = acc[r][t];
        v = fmaf(a.x, xf[0], v); v = fmaf(a.y, xf[1], v); v = fmaf(a.z, xf[2], v); v = fmaf(a.w, xf[3], v);
        v = fmaf(b.x, xf[4], v); v = fmaf(b.y, xf[5], v); v = fmaf(b.z, xf[6], v); v = fmaf(b.w, xf[7], v);
        acc[r][t] = v;
      }
    }
  }
  __shared__ float red[ROWS][MMAX][8];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int t = 0; t < MMAX; ++t) {
      float v = acc[r][t];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[r][t][warp] = v;
    }
  __syncthreads();
  if (tid < ROWS * MMAX) {
    const int r = tid / MMAX, t = tid % MMAX;
    if (t < M) {
      float v = 0.f;
#pragma unroll
      for (int q = 0; q < 8; ++q) v += red[r][t][q];
      out[(size_t)t * N + r0 + r] = v;
    }
  }
}


"""
RGEMV_HOST = r"""void rgemv(at::Tensor W, at::Tensor x, at::Tensor out, int64_t M) {
  TORCH_CHECK(W.size(1) == 8192 && M == 1, "rgemv: K = 8192, m = 1");
  rgemv_kernel<<<(int)W.size(0), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      W.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), out.data_ptr<float>(), (int)M,
      (int)W.size(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

"""
# k1r (NVRTC, k1r<NT>): router m2-16 split-K GEMM on [hi | lo] (mma.sync). Grid (16 row tiles, 16 K splits), 128 threads;
# each CTA stores its FP32 partial; the last CTA of each (row tile, token chunk) to arrive (atom.acq_rel counter) sums
# the 16 partials in split order and resets the counter.
K1R_SRC = r"""
struct U4 { unsigned x, y, z, w; };
__device__ __forceinline__ U4 ldw(const void* p) {
  U4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ U4 ldx(const void* p) {
  U4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ float ldcg(const float* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ unsigned wd(const U4& lo, const U4& hi, int i) {  // word i of 8
  const U4& v = i < 4 ? lo : hi;
  const int j = i & 3;
  return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w;
}
""" + DEVICE_COMMON + r"""
constexpr int KH = 8192, KW = 16384, E = 256, S = 16, MAXCH = 64;

template <int NT>
__global__ void __launch_bounds__(128) k1r(const unsigned short* __restrict__ x, const unsigned short* __restrict__ w,
                                           float* __restrict__ part, float* __restrict__ out,
                                           unsigned* __restrict__ cnt, int M) {
  __shared__ __align__(16) float red[4][NT][32][4];
  __shared__ int last;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int tile = blockIdx.x, s = blockIdx.y;
  const int kb0 = s * 1024 + warp * 256 + 16 * t;
  U4 a0[4][2], a1[4][2];
  const unsigned short* r0 = w + (unsigned long long)(tile * 16 + g) * KW + kb0;
  const unsigned short* r1 = r0 + (unsigned long long)8 * KW;
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    a0[b][0] = ldw(r0 + b * 64); a0[b][1] = ldw(r0 + b * 64 + 8);
    a1[b][0] = ldw(r1 + b * 64); a1[b][1] = ldw(r1 + b * 64 + 8);
  }
  const int xk = kb0 & (KH - 1);  // a 1024-wide split never straddles the hi | lo boundary
  for (int c0 = 0, ch = 0; c0 < M; c0 += 8 * NT, ++ch) {
    float acc[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        const int tok = c0 + n * 8 + g;
        U4 x0 = {0, 0, 0, 0}, x1 = {0, 0, 0, 0};
        if (tok < M) {
          const unsigned short* xp = x + (unsigned long long)tok * KH + xk + b * 64;
          x0 = ldx(xp); x1 = ldx(xp + 8);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
          mma(acc[n], wd(a0[b][0], a0[b][1], 2 * j), wd(a1[b][0], a1[b][1], 2 * j), wd(a0[b][0], a0[b][1], 2 * j + 1),
              wd(a1[b][0], a1[b][1], 2 * j + 1), wd(x0, x1, 2 * j), wd(x0, x1, 2 * j + 1));
      }
    }
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int r = 0; r < 4; ++r) red[warp][n][lane][r] = acc[n][r];
    __syncthreads();
    for (int i = tid; i < 16 * 8 * NT; i += 128) {
      const int row = i & 15, col = i >> 4, tok = c0 + col;
      if (tok < M) {
        const int n = col >> 3, c = col & 7, ln = (row & 7) * 4 + (c >> 1), r = (c & 1) + (row >= 8 ? 2 : 0);
        const float v = ((red[0][n][ln][r] + red[1][n][ln][r]) + red[2][n][ln][r]) + red[3][n][ln][r];
        part[((unsigned long long)s * M + tok) * E + tile * 16 + row] = v;
      }
    }
    __syncthreads();  // the CTA's partial stores happen-before thread 0's release (bar.sync + cumulative release)
    if (tid == 0) {
      unsigned prev;
      asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(prev) : "l"(cnt + tile * MAXCH + ch) : "memory");
      last = prev == S - 1;
    }
    __syncthreads();  // thread 0's acquire happens-before every thread's partial loads below
    if (last) {
      for (int i = tid; i < 16 * 8 * NT; i += 128) {
        const int row = i & 15, tok = c0 + (i >> 4);
        if (tok < M) {
          float v = 0.f;
#pragma unroll
          for (int q = 0; q < S; ++q) v += ldcg(part + ((unsigned long long)q * M + tok) * E + tile * 16 + row);
          out[(unsigned long long)tok * E + tile * 16 + row] = v;
        }
      }
      if (tid == 0) cnt[tile * MAXCH + ch] = 0;
    }
  }
}
"""
def _k1r_nt(m):
    """k1r's token tile NT at m tokens (k1r<1> up to m8, k1r<2> up to m16)."""
    return 1 if m <= 8 else 2 if m <= 16 else 4
def _run_k1r(kern, x, w, cnt):
    """k1r kernel kern on x [m, K] with [hi | lo] w and the grid counters cnt -> FP32 [m, 256]."""
    m = x.shape[0]
    part = torch.empty((16, m, 256), dtype=torch.float32, device=x.device)
    out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
    kern(grid=(16, 16, 1), block=(128, 1, 1), args=[x, w, part, out, cnt, m])
    return out
def launch_k1r(x, n, state, arg):
    """k1r at m2-16: arg = (the k1r<NT> kernel for m, [hi | lo], the grid counters)."""
    kern, w, cnt = arg
    return _run_k1r(kern, x.contiguous(), w, cnt)
# routertail_small_kernel<MT>: router m8 / m16 on the BF16 hi + lo weights with FP32 accumulation. Grid 16 x 16 CTAs as
# 16 clusters of 8 K ranks (one CTA per SM): m8 8 warps x 2 64-k units, m16 16 warps x 1; partials go to the owning rank
# by st.async (mbarrier complete_tx).
ROUTERTAIL_CUDA = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#define RD __device__ __forceinline__
RD uint32_t routertail_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
""" + MBAR_INIT + MBAR_EXPECT + r"""""" + DEVICE_WAIT_CL + r"""RD uint32_t routertail_map(uint32_t a, int r) { uint32_t b; asm("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(b):"r"(a),"r"(r));return b; }
RD void routertail_push(uint32_t d, float4 v, uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(d),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(b):"memory");
}
RD void routertail_add(float4& a,float4 b) { a.x+=b.x;a.y+=b.y;a.z+=b.z;a.w+=b.w; }

constexpr int ROUTERTAIL_S = 8;  // K ranks per cluster (one CTA each)
template<int MT> constexpr int ROUTERTAIL_WK = MT == 1 ? 8 : 16;  // warps per CTA (16 units of 64 k per rank)
template<int MT, int CM = 0>
__global__ __launch_bounds__(ROUTERTAIL_WK<MT>*32) void routertail_small_kernel(const int4* wp,const __nv_bfloat16* x,float* out,int m_) {
  const int m = CM ? CM : m_;  // exact shape: the x-row clamp and token guards fold
  constexpr int S=ROUTERTAIL_S, WK=ROUTERTAIL_WK<MT>, KU=128/S/WK, NI=MT*32, P=4, OWN=NI/P, PARTS=S*1, K0=MT==1;  // K0: m8 exit sums start from part 0
  const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,rank=blockIdx.x%S,row=blockIdx.x/S*16;
  extern __shared__ __align__(16) unsigned char sm[];
  uint64_t pol; asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
  float4* recv=(float4*)sm;
  float4* part=recv+PARTS*OWN;
  const uint32_t rb=routertail_smem(sm+(PARTS*OWN+WK*NI)*16);
  int4 w[KU][8];uint4 xx[KU][MT][2];
  auto loadw=[&](int k, int j0, int j1) {
#pragma unroll
    for(int j=j0;j<j1;j++) {
      const int u=warp*KU+k;  // the rank's 64-k unit u: plane u % 2, slot u / 2
      const int4* p=wp+(((((u&1)*16*S+rank*16+row/16)*8+(u>>1))*8+j)*32+lane);
      asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];":"=r"(w[k][j].x),"=r"(w[k][j].y),"=r"(w[k][j].z),"=r"(w[k][j].w):"l"(p));
    }
  };
  loadw(0, 0, KU == 1 ? 4 : 8);  // KU 1: the h = 1 half later
#pragma unroll
  for(int k=0;k<KU;k++) {
#pragma unroll
    for(int n=0;n<MT;n++) {
      const __nv_bfloat16* p=x+min(n*8+(lane>>2),m-1)*8192+((rank*WK+warp)*KU+k)*64+(lane&3)*16;
#pragma unroll
      for(int h=0;h<2;h++) asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;":"=r"(xx[k][n][h].x),"=r"(xx[k][n][h].y),"=r"(xx[k][n][h].z),"=r"(xx[k][n][h].w):"l"(p+h*8),"l"(pol));
    }
  }
  if(rank<P && tid==0) {mbar_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");}
  __syncthreads();
  if(rank<P && tid==0) {mbar_expect(rb,PARTS*OWN*16);asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");}
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" :::"memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");  // peers' rb initialised
  if constexpr (KU == 1) loadw(0, 4, 8);  // the h = 1 half behind the barriers, ahead of the h = 0 MMAs
  float c[2][MT][4]={};
constexpr int HP = KU == 1 ? 2 : 1;  // KU 1: one MMA pass per A half h
#pragma unroll
  for(int k=0;k<KU;k++) {
#pragma unroll
   for(int hp=0;hp<HP;hp++) {
#pragma unroll
    for(int n=0;n<MT;n++) {
      uint32_t b[8]={xx[k][n][0].x,xx[k][n][0].y,xx[k][n][0].z,xx[k][n][0].w,xx[k][n][1].x,xx[k][n][1].y,xx[k][n][1].z,xx[k][n][1].w};
#pragma unroll
      for(int q=0;q<4;q++) {
#pragma unroll
        for(int h=0;h<2;h++) if(HP == 1 || h == hp) {
          const int4 a=w[k][q+h*4];
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                       :"+f"(c[h][n][0]),"+f"(c[h][n][1]),"+f"(c[h][n][2]),"+f"(c[h][n][3]):"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b[2*q]),"r"(b[2*q+1]));
        }
      }
    }
   }
    if(k+1<KU) loadw(k+1, 0, 8);
  }
#pragma unroll
  for(int n=0;n<MT;n++) part[warp*NI+n*32+lane]=make_float4(c[0][n][0]+c[1][n][0],c[0][n][1]+c[1][n][1],c[0][n][2]+c[1][n][2],c[0][n][3]+c[1][n][3]);
  __syncthreads();
  if(tid<NI) {
    float4 sum=K0?part[tid]:make_float4(0,0,0,0);
#pragma unroll
    for(int k=K0;k<WK;k++) routertail_add(sum,part[k*NI+tid]);
    const int dst=tid/OWN,local=tid%OWN;
    routertail_push(routertail_map(routertail_smem(recv+rank*OWN+local),dst),sum,routertail_map(rb,dst));
  }

  if(rank<P && tid<OWN) {
    wait_cl(rb);
    float4 sum=K0?recv[tid]:make_float4(0,0,0,0);
#pragma unroll
    for(int k=K0;k<PARTS;k++) routertail_add(sum,recv[k*OWN+tid]);
    const int v=rank*OWN+tid,ln=v%32,tok=(v/32)*8+(ln&3)*2,wr=row+(ln>>2);
    if(tok<m){out[tok*256+wr]=sum.x;out[tok*256+wr+8]=sum.z;}
    if(tok+1<m){out[(tok+1)*256+wr]=sum.y;out[(tok+1)*256+wr+8]=sum.w;}
  }

}

template<int MT> constexpr int ROUTERTAIL_BYTES = (ROUTERTAIL_S*1/4+ROUTERTAIL_WK<MT>)*MT*512+16;
template<int MT, int CM = 0>
int routertail_setup_t() {
  auto fn=routertail_small_kernel<MT, CM>;
  const cudaError_t e=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,ROUTERTAIL_BYTES<MT>);
  return (int)(e!=cudaSuccess?e:cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1));
}
int routertail_setup() {  // launch attributes of every instance routertail_small picks, once in prepare
  int e=routertail_setup_t<1, 8>();
  if(!e) e=routertail_setup_t<2, 16>();
  if(!e) e=routertail_setup_t<1>();
  return e?e:routertail_setup_t<2>();
}
template<int MT, int CM = 0>
int routertail_small_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream) {
  constexpr int S=ROUTERTAIL_S, WK=ROUTERTAIL_WK<MT>;
  auto fn=routertail_small_kernel<MT, CM>;
  constexpr int bytes=ROUTERTAIL_BYTES<MT>;
  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(16*S);cfg.blockDim=dim3(WK*32);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute at;at.id=cudaLaunchAttributeClusterDimension;at.val.clusterDim={S,1,1};cfg.attrs=&at;cfg.numAttrs=1;
  return (int)cudaLaunchKernelEx(&cfg,fn,(const int4*)w,(const __nv_bfloat16*)x,(float*)out,m);
}
int routertail_small(int64_t w,int64_t x,int64_t out,int m,int64_t stream) {  // the router m8 / m16 rows: cluster 8, 8 / 16 warps
  if(m==8) return routertail_small_t<1, 8>(w,x,out,m,stream);
  if(m==16) return routertail_small_t<2, 16>(w,x,out,m,stream);
  if(m<=8) return routertail_small_t<1>(w,x,out,m,stream);
  if(m<=16) return routertail_small_t<2>(w,x,out,m,stream);
  return -99;
}

"""
ROUTERTAIL_CPP = '#include <stdint.h>\n#include <pybind11/pybind11.h>\nint routertail_small(int64_t,int64_t,int64_t,int,int64_t);\nint routertail_setup();\n'
def _li_rt():
    """Compiles the routertail module."""
    name = 'routertail_' + hashlib.sha256(ROUTERTAIL_CUDA.encode()).hexdigest()[:12]
    return load_inline(name, ROUTERTAIL_CPP, cuda_sources=ROUTERTAIL_CUDA, functions=['routertail_small', 'routertail_setup'], extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True, with_pytorch_error_handling=False)
def _prepare_routertail(weights) -> dict:
    """routertail state for the router W ({'enabled': False} off sm_90 or for another shape): module + packed units."""
    w = weights.get('router')
    if w is None or tuple(w.shape) != (256, 8192) or w.dtype != torch.float32 or (not w.is_cuda):
        return {'enabled': False}
    if torch.cuda.get_device_capability(w.device) != (9, 0):
        return {'enabled': False}
    mod = _built(_li_rt)
    if mod.routertail_setup():
        return {'enabled': False}
    st = {'enabled': True, 'mod': mod, 'weight': w.contiguous(), 'packed': _routertail_pack(w)}
    return st
def _run_routertail(x, st):
    """routertail at router m2-16 on st; None when it declines (off-contract x, launch error)."""
    if not st.get('enabled') or x.ndim != 2 or x.shape[1] != 8192 or (not 2 <= len(x) <= 16):
        return None
    if x.dtype != torch.bfloat16 or not x.is_cuda or x.device != st['weight'].device:
        return None
    if not x.is_contiguous() or x.data_ptr() % 16:
        return None
    out = torch.empty((len(x), 256), device=x.device, dtype=torch.float32)
    rc = st['mod'].routertail_small(st['packed'].data_ptr(), x.data_ptr(), out.data_ptr(), len(x), torch.cuda.current_stream().cuda_stream)
    return None if rc else out
RK_SPLITS = {1: 16, 2: 12, 3: 10, 4: 8}
def _rk_splits(m, nsm=132):
    """rk's K-split count at m tokens: RK_SPLITS per 64-token tile count, capped so the grid fits nsm SMs."""
    ntt = (m + 63) // 64
    return max(1, min(RK_SPLITS[ntt], nsm // (4 * ntt)))
RK_SRC = r"""// ============================================================================ rk: router GEMM, m <= 256 (sm_90)
// out[M, 256] (FP32) = x[M, 8192] (BF16) @ (hi + lo)[256, 8192]^T on router_cat = [hi | lo] [256, 16384] (BF16).
// CTA (192 threads) = 1 consumer warpgroup (SS-wgmma m64n64k16 on the hi tile, then the lo tile, of each 64-k block)
// + 1 producer warp (TMA, QS-stage ring of 24 KB: hi 8 KB | lo 8 KB | x 8 KB, 128B swizzle) + 1 helper warp.
// QS = RK_QS, RK_QS_DEEP above m 192 (16 k-blocks per CTA at S 8: two refills fewer).
// Tile = 64 W rows x 64 tokens; split-K over S CTAs per tile (grid 4 x ntt x S <= 128: one CTA per SM, all resident).
// Each CTA ADDS its partial tile into the FP32 output (smem-transposed, 16 B red.add.v4.f32): the reduction is
// ORDER-DEPENDENT: the FP32 partials are summed in arrival order, so the last bits can differ run to run. The output is
// cleared inside the kernel: every CTA's helper warp clears its slice of out, counts an arrival (release), waits
// (acquire, bounded -> trap) until every CTA has arrived, releases the consumers' adds through a CTA mbarrier, then counts
// a departure (acq_rel); the last departure resets both words to 0. One word pair per grid size; no host reset.
// Bounded wait: retries test(), after 1k failed tests with a __nanosleep backoff, and traps after 2^21 failed tests (a lost
// arrival is a bug, never a slow call). test(false) is the first test, test(true) a retry.
template <class Test> __device__ __forceinline__ void wait_bounded_or_trap(Test test) {
  if (__builtin_expect(test(false), 1)) return;  // the first test: the retry loop is laid out off the hot path
  for (uint32_t i = 1; !test(true); i++) {
    if (i >= (1u << 21)) __trap();
    if (i >= 1024u) __nanosleep(256);
  }
}
#define RK_QS 6
#define RK_QS_DEEP 8
__device__ __forceinline__ uint64_t rk_desc(uint32_t addr) {   // K-major tile, 128 B rows, 128B swizzle, SBO 1024
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | (1ull << 62);
}
__device__ __forceinline__ void rk_mbar_init(uint32_t bar, uint32_t cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt)); }
__device__ __forceinline__ void rk_mbar_expect(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ void rk_mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
__device__ __forceinline__ void rk_mbar_wait(uint32_t bar, uint32_t ph) {
  asm volatile("{\n.reg .pred P1;\nRKW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra RKW_%=;\n}\n" :: "r"(bar), "r"(ph) : "memory");
}
__device__ __forceinline__ void rk_tma2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
__device__ __forceinline__ void rk_wgmma(float d[4][8], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, 1, 1, 1, 0, 0;\n"
               : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[0][4]), "+f"(d[0][5]), "+f"(d[0][6]), "+f"(d[0][7]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[1][4]), "+f"(d[1][5]), "+f"(d[1][6]), "+f"(d[1][7]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[2][4]), "+f"(d[2][5]), "+f"(d[2][6]), "+f"(d[2][7]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[3][4]), "+f"(d[3][5]), "+f"(d[3][6]), "+f"(d[3][7])
               : "l"(da), "l"(db));
}

template <int I> __device__ __forceinline__ void rk_add(uint64_t oa, const float4 v) {   // 16 B add to out, I * 8 tokens past oa
  asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0+%1], {%2, %3, %4, %5};" :: "l"(oa), "n"(I * 8192), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
// W source of each 64-k block (hi 8 KB | lo 8 KB at the stage base, 128B swizzle). RkWTma (rk): two 64 x 64 TMA boxes from
// router_cat, x box 64 rows (rows >= M zero-filled). RkWTiles (rkt): one 16 KB bulk copy of the block's pre-swizzled tile
// (_prepare_rk_tiles), x box xr = min(M, 64) rows.
struct RkWTma { CUtensorMap map; static constexpr int xr = 64; };
template <class WSrc, int QS, int CM = 0, int CS = 0>
__global__ void __launch_bounds__(192, 1) rk_kernel(const __grid_constant__ WSrc wsrc, const __grid_constant__ CUtensorMap mapX,
                                                     float* __restrict__ out, int M_, int S_, int ntt_, int* __restrict__ zcnt) {
  constexpr bool CX = CM > 0;  // exact shape: M / S / ntt / grid compile-time
  const int M = CX ? CM : M_, S = CX ? CS : S_, ntt = CX ? (CM + 63) / 64 : ntt_;
  const int G = CX ? 4 * ((CM + 63) / 64) * CS : (int)gridDim.x;
  constexpr bool TMA_W = std::is_same<WSrc, RkWTma>::value;
  constexpr int BM = 64, BN = 64, NJ = 4;
  constexpr int W_BYTES = 2 * BM * 128, ST = W_BYTES + BN * 128;
  extern __shared__ __align__(1024) unsigned char rk_smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(rk_smem);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  const uint32_t fullb = sbase + QS * ST, emptyb = fullb + 8 * QS, zbar = emptyb + 8 * QS;
  const int rt = blockIdx.x & 3, tt = (blockIdx.x >> 2) % ntt, sp = (blockIdx.x >> 2) / ntt;
  const int kb0 = (sp * 128) / S, nk = ((sp + 1) * 128) / S - kb0;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    if constexpr (TMA_W) asm volatile("prefetch.tensormap [%0];" :: "l"(&wsrc.map) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");
    for (int i = 0; i < QS; ++i) { rk_mbar_init(fullb + 8 * i, 1); rk_mbar_init(emptyb + 8 * i, 1); }
    rk_mbar_init(zbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == (QS == RK_QS && M <= 64 ? 4 : 5)) {   // helper: clear this CTA's slice of out, count it, wait for every slice, release the adds
    const int n4 = M * 64;   // float4s in out
    const int per = (n4 + G - 1) / G;
    const int z0 = blockIdx.x * per, z1 = min(n4, z0 + per);
    for (int i = z0 + lane; i < z1; i += 32) reinterpret_cast<float4*>(out)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    __syncwarp();
    if (lane == 0) {
      asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(zcnt) : "memory");
      wait_bounded_or_trap([&](bool) {
        int v;
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");
        return v >= G;
      });
      rk_mbar_arrive(zbar);
      int dep;   // departures: a CTA departs only after it has seen every arrival
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(dep) : "l"(zcnt + 1) : "memory");
      if (dep == G - 1) { zcnt[0] = 0; zcnt[1] = 0; }   // the last departure resets both words for the next launch
    }
    return;
  }
  if (warp == (QS == RK_QS && M <= 64 ? 5 : 4)) {   // producer
    if (lane == 0) {
      uint64_t pol, polw;   // x box: L2 evict_last; W tiles: evict_first
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(polw));
      for (int i = 0; i < nk; ++i) {
        const int s = i % QS;
        if (i >= QS) rk_mbar_wait(emptyb + 8 * s, ((i / QS) - 1) & 1);
        const uint32_t fb = fullb + 8 * s, st = sbase + s * ST;
        rk_mbar_expect(fb, W_BYTES + wsrc.xr * 128);
        const int kb = kb0 + i;
        if constexpr (TMA_W) {
          rk_tma2d(st, &wsrc.map, fb, kb * 64, rt * BM, polw);
          rk_tma2d(st + BM * 128, &wsrc.map, fb, 8192 + kb * 64, rt * BM, polw);
        } else {
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                       :: "r"(st), "l"(wsrc.tiles + (size_t)(kb * 4 + rt) * 16384), "r"(16384), "r"(fb), "l"(polw) : "memory");
        }
        rk_tma2d(st + W_BYTES, &mapX, fb, kb * 64, tt * BN, pol);
      }
    }
    return;
  }
  // consumer warpgroup
  float d[NJ][8];
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e) d[j][e] = 0.f;
  int s = 0, ph = 0, sp1 = QS - 1;  // ring slot and full-barrier phase of stage i, ring slot of stage i - 1
#pragma unroll 1
  for (int i = 0; i < nk; ++i) {
    rk_mbar_wait(fullb + 8 * s, ph);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    const uint32_t a = sbase + s * ST, b = a + W_BYTES;
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      rk_wgmma(d, rk_desc(a + 32 * k16), rk_desc(b + 32 * k16));
      rk_wgmma(d, rk_desc(a + BM * 128 + 32 * k16), rk_desc(b + 32 * k16));
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    if (i > 0 && tid == 0) rk_mbar_arrive(emptyb + 8 * sp1);   // stage i-1's wgmmas are done
    sp1 = s;
    if (++s == QS) { s = 0; ph ^= 1; }
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e) asm volatile("" : "+f"(d[j][e]) :: "memory");
  // partial tile -> shared memory [token][row] (the ring is idle: every stage was waited for), then 16 B adds
  constexpr int TP = 68;
  float* T = reinterpret_cast<float*>(rk_smem + (sbase - sraw));
  const int rl = (tid >> 5) * 16 + ((tid & 31) >> 2);
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int cl = j * 16 + h * 8 + (tid & 3) * 2;
      T[cl * TP + rl] = d[j][4 * h]; T[cl * TP + rl + 8] = d[j][4 * h + 2];
      T[(cl + 1) * TP + rl] = d[j][4 * h + 1]; T[(cl + 1) * TP + rl + 8] = d[j][4 * h + 3];
    }
  asm volatile("bar.sync 1, 128;" ::: "memory");
  rk_mbar_wait(zbar, 0);   // every CTA's slice of out is clear (acquired by the helper warp)
  if constexpr (QS == RK_QS_DEEP) {
    const int left = M - tt * BN;   // tokens of this tile that exist
    if (left == 32 || left >= BN) {   // half or a whole tile: every thread adds 4 or 8 slots, 8 tokens apart
      const int tk = tid >> 4, qd = tid & 15;
      const float4* ts = reinterpret_cast<const float4*>(T + tk * TP + qd * 4);
      const uint64_t oa = reinterpret_cast<uint64_t>(out + (size_t)(tt * BN + tk) * 256 + rt * BM + qd * 4);
      rk_add<0>(oa, ts[0]); rk_add<1>(oa, ts[136]); rk_add<2>(oa, ts[272]); rk_add<3>(oa, ts[408]);
      if (left >= BN) { rk_add<4>(oa, ts[544]); rk_add<5>(oa, ts[680]); rk_add<6>(oa, ts[816]); rk_add<7>(oa, ts[952]); }
      return;
    }
  }
  for (int idx = tid; idx < BN * 16; idx += 128) {
    const int tk = idx >> 4, qd = idx & 15;
    const int c = tt * BN + tk;
    if (c < M) {
      const float4 v = *reinterpret_cast<const float4*>(T + tk * TP + qd * 4);
      asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                   :: "l"(out + (size_t)c * 256 + rt * BM + qd * 4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
  }
}
static CUtensorMap rk_map(const void* ptr, uint64_t rows, uint64_t cols, uint32_t br) {
  CUtensorMap m;
  const int r = tmap_bf16_2d(&m, ptr, cols, rows, br);
  TORCH_CHECK(r == 0, "rk: cuTensorMapEncodeTiled failed: ", r);
  return m;
}
// Host launch of rk_kernel<WSrc, QS> on x[M, 8192], M <= 256, S K-splits per tile, grid <= SM count (one CTA per SM).
template <class WSrc>
static void rk_launch(const WSrc& wsrc, const at::Tensor& x, const at::Tensor& out, int64_t S, const at::Tensor& zc) {
  const int M = x.size(0);
  TORCH_CHECK(x.size(1) == 8192 && M >= 1 && M <= 256, "rk: shape");
  const int ntt = (M + 63) / 64;
  const int grid = 4 * ntt * (int)S;
  static int nsm = 0;
  if (!nsm) { int dev = 0; C10_CUDA_CHECK(cudaGetDevice(&dev)); C10_CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev)); }
  TORCH_CHECK(grid <= nsm, "rk: grid ", grid, " exceeds the SM count ", nsm, " (every CTA must be resident: one per SM)");
  const CUtensorMap mx = rk_map(x.data_ptr(), M, 8192, wsrc.xr);
  auto go = [&](auto qs, auto cm, auto cs) {
    constexpr int QS = decltype(qs)::value, CM = decltype(cm)::value, CS = decltype(cs)::value;
    const int smem = 1024 + QS * 24576 + 8 * (2 * QS + 1) + 64;
    static bool attr = false;
    if (!attr) { C10_CUDA_CHECK(cudaFuncSetAttribute(rk_kernel<WSrc, QS, CM, CS>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
    rk_kernel<WSrc, QS, CM, CS><<<grid, 192, smem, at::cuda::getCurrentCUDAStream()>>>(wsrc, mx, out.data_ptr<float>(), M, (int)S, ntt,
                                                                             zc.data_ptr<int>() + 2 * (ntt - 1));
  };
  if constexpr (!std::is_same<WSrc, RkWTma>::value) {  // rkt: exact-shape instances at the scored m
    if (M == 32 && S == 16) { go(std::integral_constant<int, RK_QS>{}, std::integral_constant<int, 32>{}, std::integral_constant<int, 16>{}); C10_CUDA_CHECK(cudaGetLastError()); return; }
    if (M == 128 && S == 16) { go(std::integral_constant<int, RK_QS>{}, std::integral_constant<int, 128>{}, std::integral_constant<int, 16>{}); C10_CUDA_CHECK(cudaGetLastError()); return; }
    if (M == 256 && S == 8) { go(std::integral_constant<int, RK_QS_DEEP>{}, std::integral_constant<int, 256>{}, std::integral_constant<int, 8>{}); C10_CUDA_CHECK(cudaGetLastError()); return; }
  }
  if (M > 192) go(std::integral_constant<int, RK_QS_DEEP>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
  else go(std::integral_constant<int, RK_QS>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
  C10_CUDA_CHECK(cudaGetLastError());
}
"""
RK_HOST = r"""void rk(at::Tensor Wc, at::Tensor x, at::Tensor out, int64_t S, at::Tensor zc) {
  TORCH_CHECK(Wc.size(0) == 256 && Wc.size(1) == 16384, "rk: W shape");
  rk_launch(RkWTma{rk_map(Wc.data_ptr(), 256, 16384, 64)}, x, out, S, zc);
}
"""
# Router m32 / m128 / m256 rk: W loaded with one 16 KB 1D bulk copy per stage from a tile-major pack holding exactly the bytes
# the two 128B-swizzled 2D TMA boxes put in the slot (a byte permutation of the hi / lo weights), x as one box of min(m, 64)
# rows, with the K-split count of its rkt row: rk_kernel<RkWTiles> of RK_SRC; on any failure that m uses the rk row.
RKT_CPP = r"""#include <torch/extension.h>
void rkt(torch::Tensor Wc, torch::Tensor x, torch::Tensor out, int64_t S, torch::Tensor zc);"""
RKT_SRC = MODULE_PRELUDE + r"""#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <stdint.h>
""" + TMAP_HOST + TMAP_BF16_2D + RK_SRC + r"""struct RkWTiles { const uint8_t* tiles; int xr; };
void rkt(at::Tensor Wc, at::Tensor x, at::Tensor out, int64_t S, at::Tensor zc) {
  TORCH_CHECK(Wc.numel() == 256 * 16384, "rkt: W shape");
  const int xr = x.size(0) < 64 ? (int)x.size(0) : 64;
  rk_launch(RkWTiles{reinterpret_cast<const uint8_t*>(Wc.data_ptr()), xr}, x, out, S, zc);
}
"""
def _li_rkt():
    """Compiles the rkt module (rk_kernel<RkWTiles>)."""
    return load_inline("rkt_" + hashlib.sha1((RKT_CPP + RKT_SRC).encode()).hexdigest()[:12], cpp_sources=RKT_CPP, cuda_sources=RKT_SRC, functions=['rkt'], extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True)
def prepare_rkt(state):
    """rkt on each rkt row's m band with its K-split count (config) when the band's largest grid fits the SMs: at both ends of
    the band, 4 runs on an x whose rows 0, 8, ... are one-hot, within 2e-5 of FP64 and through _chk; ready with (module, K splits)."""
    try:
        mod = state["mod"]["rkt"] = _built(_li_rkt)
        w = state["router"]
        nsm = torch.cuda.get_device_properties(w.device).multi_processor_count
        state["rk_wt"] = _prepare_rk_tiles(state["router_cat"].contiguous())
        state["rkt_zc"] = torch.zeros(8, dtype=torch.int32, device=w.device)
        gen = torch.Generator(device=w.device).manual_seed(25625)
        for row in _rows("rkt"):
            S = row[5]
            if 4 * ((row[2] + 63) // 64) * S > nsm:  # not enough SMs for the split: the existing route stays
                continue
            ok = True
            for m in dict.fromkeys((row[1], row[2])):
                x = torch.randn((m, w.shape[1]), generator=gen, device=w.device)
                for r in range(0, m, 8):
                    x[r] = 0.0
                    x[r, (r * 977 + 5) % w.shape[1]] = float(2 ** (3 + r % 5)) * (1 - 2 * (r & 1))
                x = x.to(torch.bfloat16)
                ref = x.double() @ w.double().T
                outs = [_run_rkt(mod, x, state, S) for _ in range(4)]
                torch.cuda.synchronize()
                rel = [float((o.double() - ref).norm() / ref.norm()) for o in outs]
                ok = _chk(("rkt", m), max(rel) < 2e-5, [(x, o) for o in outs], w, "router") and ok
            if ok:
                _set_ready(state, [row], lambda r, mm: (mod, S))
    except Exception as exc:  # noqa: BLE001
        print(f"route rkt not used: {type(exc).__name__}", file=sys.stderr)
    torch.cuda.synchronize()
def _run_rkt(mod, x, state, S):
    """rkt (rk_kernel<RkWTiles>) with S K splits: x [m, K] -> FP32 [m, 256]."""
    out = torch.empty((x.shape[0], 256), dtype=torch.float32, device=x.device)
    mod.rkt(state["rk_wt"], x, out, S, state["rkt_zc"])
    return out
def launch_rkt(x, n, state, arg):
    """rkt at its row's m: arg = (module, K splits)."""
    return _run_rkt(arg[0], x.contiguous(), state, arg[1])
# Router weight-streaming kernels: rgemv (m1, FP32 W) and rk (m 32 / 128 / 256) of the cgemv_sk2_rk module, routertail (m 8 / 16,
# BF16 hi + lo weights, FP32 accumulation) of its own module; rcg and rkt take m1 / their m where they validate (their rows come
# before these in ROUTES).
def prepare_router_kernels(state):
    """Builds the rgemv / routertail / rk kernels and checks each row at its m (rk only when its grid fits the SMs): 4 runs within
    2e-5 of FP64 and through _chk; a row that passes is ready with its launch argument."""
    w = state["router"]
    rows = _rows("rgemv", "routertail", "rk")
    forms = {r[4] for r in rows}
    mods = {}
    try:
        if "routertail" in forms:
            st = _prepare_routertail({"router": w})
            if st.get("enabled"):
                mods["routertail"] = st
        if forms & {"rgemv", "rk"}:
            mods["rgemv"] = mods["rk"] = _cgemv_sk2_rk_module(state)
            state["rk_zc"] = torch.zeros(8, dtype=torch.int32, device=w.device)
            state["num_sms"] = torch.cuda.get_device_properties(w.device).multi_processor_count
    except Exception as exc:  # noqa: BLE001
        print(f"route rgemv / routertail / rk not used: {type(exc).__name__}", file=sys.stderr)
        return
    for row in rows:
        m, form = row[1], row[4]
        try:
            if form not in mods:
                continue
            arg = (mods[form], _rk_splits(m, state["num_sms"])) if form == "rk" else mods[form]
            if form == "rk" and 4 * ((m + 63) // 64) * arg[1] > state["num_sms"]:
                continue
            x = torch.randn((m, w.shape[1]), device=w.device).to(torch.bfloat16)
            ref = x.double() @ w.double().T
            outs = [ROUTE_LAUNCH[form](x, w.shape[0], state, arg) for _ in range(4)]
            torch.cuda.synchronize()
            if any(o is None for o in outs):
                print(f"route {form} m{m} not used: launch failed", file=sys.stderr)
                continue
            rel = [float((o.double() - ref).norm() / ref.norm()) for o in outs]
            if _chk((form, m), max(rel) < 2e-5, [(x, o) for o in outs], w, "router"):
                _set_ready(state, [row], lambda r, mm: arg)
        except Exception as exc:  # noqa: BLE001
            print(f"route {form} not used: {type(exc).__name__}", file=sys.stderr)
def launch_rgemv(x, n, state, mod):
    """rgemv at router m1 (arg = the cgemv_sk2_rk module): FP32 W, FP32 out."""
    out = torch.empty((x.shape[0], 256), dtype=torch.float32, device=x.device)
    mod.rgemv(state["router"], x.contiguous(), out, x.shape[0])
    return out
def launch_routertail(x, n, state, st):
    """routertail at router m8 / m16 (arg = its state); None when it declines."""
    return _run_routertail(x.contiguous(), st)
def launch_rk(x, n, state, arg):
    """rk (rk_kernel<RkWTma>) at its row's m: arg = (the cgemv_sk2_rk module, K splits)."""
    mod, S = arg
    out = torch.empty((x.shape[0], 256), dtype=torch.float32, device=x.device)
    mod.rk(state["router_cat"], x.contiguous(), out, S, state["rk_zc"])
    return out
# Router (FP32 W, n 256, k 8192): at m >= 2, W = hi + lo with hi = bf16(W), lo = bf16(W - hi) and out = x @ hi^T + x @ lo^T in
# FP32; m1 runs the pair through RCG where it validates (12 bits per element, below), else the FP32 rgemv.
@triton.jit
def _hilo_partial(x_ptr, hi_ptr, lo_ptr, part_ptr, M, K: tl.constexpr, E: tl.constexpr, MP: tl.constexpr,
                  BT: tl.constexpr, BE: tl.constexpr, BK: tl.constexpr, KS: tl.constexpr, NS: tl.constexpr,
                  USE_PDL: tl.constexpr):
    # part[s, t, e] = sum over K chunk s of x[t, k] * (hi[e, k] + lo[e, k]): bf16 products are exact in FP32,
    # two tensor-core dots into one FP32 accumulator per K tile.
    """part[s, t, e] = sum over K chunk s of x[t, k] * (hi[e, k] + lo[e, k]) (FP32, two dots per K tile)."""
    e = tl.program_id(0) * BE + tl.arange(0, BE)
    t = tl.program_id(1) * BT + tl.arange(0, BT)
    s = tl.program_id(2)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    acc = tl.zeros([BE, BT], dtype=tl.float32)
    for kk in tl.range(0, KS, BK, num_stages=NS):
        k = s * KS + kk + tl.arange(0, BK)
        h = tl.load(hi_ptr + e[:, None] * K + k[None, :])
        lo = tl.load(lo_ptr + e[:, None] * K + k[None, :])
        xt = tl.load(x_ptr + t[None, :] * K + k[:, None], mask=t[None, :] < M, other=0.0)
        acc = tl.dot(h, xt, acc, input_precision="ieee")
        acc = tl.dot(lo, xt, acc, input_precision="ieee")
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(part_ptr + (s * MP + t[None, :]) * E + e[:, None], acc, mask=t[None, :] < M)
@triton.jit
def _hilo_reduce(part_ptr, out_ptr, M, E: tl.constexpr, MP: tl.constexpr, SPLITS: tl.constexpr, BT: tl.constexpr,
            USE_PDL: tl.constexpr):
    """out[t, e] = sum over the SPLITS chunks of part[s, t, e], in chunk order (FP32)."""
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    e = tl.arange(0, E)
    msk = t[:, None] < M
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    acc = tl.zeros([BT, E], dtype=tl.float32)
    for s in tl.static_range(SPLITS):
        acc += tl.load(part_ptr + (s * MP + t[:, None]) * E + e[None, :], mask=msk, other=0.0)
    tl.store(out_ptr + t[:, None] * E + e[None, :], acc, mask=msk)
def _run_hilo(x, hi, lo, bt, be, bk, ks, warps, stages, rbt):
    """Router x @ (hi + lo)^T by the Triton split-K pair (_hilo_partial, _hilo_reduce) with tile config (bt, be, bk, ks, ...)."""
    m, k = x.shape
    e = hi.shape[0]
    splits = k // ks
    mp = triton.cdiv(m, bt) * bt
    part = torch.empty((splits, mp, e), dtype=torch.float32, device=x.device)
    out = torch.empty((m, e), dtype=torch.float32, device=x.device)
    _hilo_partial[(e // be, triton.cdiv(m, bt), splits)](x, hi, lo, part, m, K=k, E=e, MP=mp, BT=bt, BE=be, BK=bk,
                                                         KS=ks, NS=stages, num_warps=warps, num_stages=stages, USE_PDL=USE_PDL,
                                                         launch_pdl=USE_PDL)
    _hilo_reduce[(triton.cdiv(m, rbt),)](part, out, m, E=e, MP=mp, SPLITS=splits, BT=rbt, num_warps=4, USE_PDL=USE_PDL,
                                    launch_pdl=USE_PDL)
    return out
@triton.jit
def _hilo_add(y_ptr, out_ptr, M, E: tl.constexpr, BT: tl.constexpr, USE_PDL: tl.constexpr):
    """out[t, e] = y[t, e] + y[t, E + e]: the two halves of x @ [hi | lo]^T."""
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    e = tl.arange(0, E)
    msk = t[:, None] < M
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    a = tl.load(y_ptr + t[:, None] * (2 * E) + e[None, :], mask=msk, other=0.0)
    b = tl.load(y_ptr + t[:, None] * (2 * E) + E + e[None, :], mask=msk, other=0.0)
    tl.store(out_ptr + t[:, None] * E + e[None, :], a + b, mask=msk)
def _run_mm_add(x, state):
    """Router at m without a kernel route: one GEMM on [hi | lo] (N = 512, FP32 out) and the add of its two halves."""
    y = torch.mm(x, state["router_hilo_t"], out_dtype=torch.float32)
    e = y.shape[1] // 2
    out = torch.empty((y.shape[0], e), dtype=torch.float32, device=y.device)
    _hilo_add[(triton.cdiv(y.shape[0], 16),)](y, out, y.shape[0], E=e, BT=16, USE_PDL=USE_PDL, launch_pdl=USE_PDL,
                                             num_warps=4)
    return out
def launch_hilo(x, n, state, cfg):
    """Triton hi + lo GEMM with the row's tile config (arg)."""
    return _run_hilo(x.contiguous(), state["router_hi"], state["router_lo"], *cfg)
def launch_mm_add(x, n, state, arg):
    """One GEMM on [hi | lo] + the add of its halves (arg unused: True)."""
    return _run_mm_add(x, state)
# ==== H1 weight packing + round trips ====
# The packers of every 12-bit format and their CPU / torch round trips (a route is used only where its pack decodes
# back to W bit for bit).
def _bf16_bits(w):
    """BF16 bit patterns of w as int64 in [0, 65535]."""
    return w.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
def bits_to_bf16(bits):
    """BF16 tensor of 16-bit patterns."""
    return (bits & 65535).to(torch.int16).view(torch.bfloat16)
def prmt_bits(a, b, sel):
    """CUDA prmt.b32 on int64 words: byte i of the result = byte sel[4i .. 4i + 2] of the pair (a, b)."""
    out = torch.zeros_like(a)
    for i in range(4):
        src = (sel >> (4 * i)) & 7
        byte = (a >> (8 * src)) & 0xFF if src < 4 else (b >> (8 * (src - 4))) & 0xFF
        out |= byte << (8 * i)
    return out
def _bits3_bf16(La, Lb, Nq):
    """BF16 bits of the four fragment registers a 12-bit word triple (La, Lb, Nq) becomes in the kernels: prmt 0x5140 / 0x7362 of
    (La, Nq) and of (Lb, Nq rotated right by 4), then (v & 0x87FF87FF) | 0x38003800. Returns [..., 4 registers, 2 halves] int64."""
    rot = ((Nq >> 4) | (Nq << 28)) & 0xFFFFFFFF
    regs = [prmt_bits(La, Nq, 0x5140), prmt_bits(La, Nq, 0x7362), prmt_bits(Lb, rot, 0x5140), prmt_bits(Lb, rot, 0x7362)]
    p = (torch.stack(regs, -1) & 0x87FF87FF) | 0x38003800
    return torch.stack([p & 0xFFFF, p >> 16], -1)
def _bytes_word(b):
    """Little-endian 32-bit words from byte groups [..., 4]."""
    b = b.long()
    return b[..., 0] | b[..., 1] << 8 | b[..., 2] << 16 | b[..., 3] << 24
def _word_bytes(v):
    """The 4 bytes of 32-bit words v, low byte first."""
    return torch.stack([v >> 8 * i & 255 for i in range(4)], -1)
MAX_ESCAPE_DENOMINATOR = 200
BASE4_REPLICATE = 16843009
def encode_12bit(bits):
    """The window 12-bit split of BF16 bits (integers 0..0xFFFF, any shape). The hi byte is sign << 7 | e71 (the top 7 exponent bits);
    e71 is coded as a 3-bit offset from the base of the 8-value window holding the most elements (the first such window on ties),
    and the low byte is kept. Elements outside the window are escapes; their offset is clamped to 0 / 7.
    -> (low byte, sign, offset, base, escape mask)."""
    hi = bits >> 8 & 255
    e71, sign = hi & 127, hi >> 7
    base = int(torch.bincount(e71.flatten(), minlength=128).unfold(0, 8, 1).sum(1).argmax())
    return bits & 255, sign, (e71 - base).clamp(0, 7), base, (e71 < base) | (e71 > base + 7)
def encode_12bit_rowmax(w, signed_escape):
    """The row-max 12-bit split of BF16 w [n, k]. E = the row's largest finite exponent (at least 1). An element whose exponent e is
    in 1..254 and at most 15 below E keeps its sign and 7 mantissa bits, with the 4-bit code t = 15 - (E - e). Every other element is
    an escape with mantissa 0: with signed_escape the smallest code t = 0 and w's sign (decodes to +-2^(E-142), below any escaped
    finite |w|), else t = 15 and sign 0 (decodes to 2^(E-127)). -> (low byte (t & 1) << 7 | mantissa, sign, t >> 1, ok, E)."""
    b = _bf16_bits(w)
    s, e, mt = b >> 15, (b >> 7) & 0xFF, b & 0x7F
    E = torch.where(e < 255, e, 0).amax(-1).clamp(min=1)
    r = E[:, None] - e
    ok = (e >= 1) & (e <= 254) & (r <= 15)
    t = torch.where(ok, 15 - r, 0 if signed_escape else 15)
    s = s if signed_escape else torch.where(ok, s, 0)
    return ((t & 1) << 7) | torch.where(ok, mt, 0), s, t >> 1, ok, E
def _sign_code_words(s8, h8):
    """The 32-bit sign / code word of 8 row-max elements (last dim): code bits t >> 1 of element j in nibble j of byte j % 4 (low
    nibble for j < 4), sign of element j < 4 in bit 7 of byte j, of element 4 + j in bit 3 of byte (j + 1) % 4."""
    Nq = torch.zeros(s8.shape[:-1], dtype=torch.int64, device=s8.device)
    for j in range(4):
        Nq |= (s8[..., j] << (8 * j + 7)) | (h8[..., j] << (8 * j))
        Nq |= (h8[..., 4 + j] << (8 * j + 4)) | (s8[..., 4 + j] << (8 * ((j + 1) % 4) + 3))
    return Nq
CG_ROWS = 2  # output rows per cgemv CTA (cgemv_kernel's ROWS)
CG_TABLE_ROWS = 4  # rows per CTA of the K 1024 cgemv instance with one escape table per CTA (<= 31 entries)
def _esc_delta(t, bq):
    """esc_delta: the original BF16 t minus its window decode (sign and low byte kept, exponent clamped to [bq, bq + 7]), in FP32."""
    hi = t >> 8 & 255
    dhi = hi & 128 | torch.where((hi & 127) < bq, bq, bq + 7)
    return bits_to_bf16(t).float() - bits_to_bf16(dhi << 8 | t & 255).float()
def _cg_kernel_weights(L, C, tab, pmax, base4, nth):
    """FP64 [N, K] weights as cgemv_kernel applies them: thread t of a row loads 16-element blocks at
    j * 16 nth + 16 t; element k = low byte L[r, k] and hi byte cg_hib of the code nibble in C byte 4 (k / 8) + k % 4 (low nibble
    for k % 8 < 4, else high): ((c & 7) + base4) | (c & 8) << 4 per 32-bit word. Escapes: CTA c = rows c * CG_ROWS.. reads pmax
    int2 entries at c * pmax; entry 0 = count, entries 1..count = (row << 16 | k, original bits) add esc_delta at (row, k)."""
    N, K = L.shape
    rows = N // tab.shape[0]
    if K % (16 * nth) or N % rows or tuple(C.shape) != (N, K // 2) or pmax < 1:
        return None
    cw = _bytes_word(C.view(N, K // 8, 4))
    hi = _word_bytes(torch.stack([_gemv12_hib(cw & 0x0F0F0F0F, base4), _gemv12_hib(cw >> 4 & 0x0F0F0F0F, base4)], -1)).view(N, K)
    eff = bits_to_bf16(hi << 8 | L.long()).double()
    ncta = N // rows
    tb = tab.reshape(-1, 2)
    if tb.shape[0] < ncta * pmax:
        return None
    tb = tb[:ncta * pmax].view(ncta, pmax, 2).long()
    cnt = tb[:, 0, 0]
    if bool(((cnt < 0) | (cnt >= pmax)).any()):
        return None
    e = tb[:, 1:]
    live = torch.arange(1, pmax, device=tb.device)[None] <= cnt[:, None]
    kk, rl = e[..., 0] & 65535, e[..., 0] >> 16
    if bool((live & (kk >= K)).any()):
        return None
    live &= (rl >= 0) & (rl < rows)
    row = torch.arange(ncta, device=tb.device)[:, None] * rows + rl
    eff.index_put_((row[live], kk[live]), _esc_delta(e[..., 1][live], base4 & 255).double(), accumulate=True)
    return eff
def _cg_roundtrip(cg, w, nth):
    """The cgemv pack cg decodes (as cgemv_kernel with nth threads reads it) plus its escapes back to w exactly."""
    eff = _cg_kernel_weights(cg['L'], cg['C'], cg['tab'], cg['pmax'], cg['base4'], nth)
    return eff is not None and torch.equal(eff, w.double())
def _gemv12_table(blk, nblk, entry, value):
    """The per-block escape table of the window 12-bit kernels (cgemv, cgm1, cgm8, rcg): int32 [nblk][pmax][2], entry 0 of block b
    = (count, 0), entries 1..count = (entry, value) of b's escapes in their given order (blk sorted). -> (table, pmax)."""
    counts = torch.bincount(blk, minlength=nblk)
    pmax = int(counts.max()) + 1 if blk.numel() else 1
    start = torch.cumsum(counts, 0) - counts
    pos = torch.arange(blk.numel(), device=blk.device) - start[blk] + 1
    tab = torch.zeros(nblk, pmax, 2, dtype=torch.int32, device=blk.device)
    tab[:, 0, 0] = counts.to(torch.int32)
    tab[blk, pos, 0] = entry.to(torch.int32)
    tab[blk, pos, 1] = value
    return tab.contiguous(), pmax
def cg_compress(w, rows_per_cta):
    """cgemv pack of w: low bytes L, code nibbles C, escape table (rows_per_cta rows per CTA), base4; None past the escape cap."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    low, sign, o, base, esc = encode_12bit(bits)
    code = (sign << 3 | o).to(torch.uint8)
    if int(esc.sum()) > n * k // MAX_ESCAPE_DENOMINATOR:
        return None
    g = code.view(n, k // 8, 8)
    C = (g[:, :, 0:4] | g[:, :, 4:8] << 4).reshape(n, k // 2).contiguous()
    L = low.to(torch.uint8).contiguous()
    rows, cols = esc.nonzero(as_tuple=True)
    dec = ((sign[rows, cols] << 7 | base + o[rows, cols]) << 8 | low[rows, cols]).to(torch.int16).view(torch.bfloat16).float()
    wtrue = w[rows, cols].float()
    delta = (wtrue - dec).contiguous()
    if not bool((dec + delta == wtrue).all()):
        return None
    cta = rows // rows_per_cta
    tab, pmax = _gemv12_table(cta, n // rows_per_cta, rows - cta * rows_per_cta << 16 | cols, bits[rows, cols].to(torch.int32))
    return {'L': L, 'C': C, 'tab': tab, 'pmax': pmax, 'base4': base * BASE4_REPLICATE}
def _cg3_pack(w, slots=10):
    """(stream, table, base4, n, first escape column); None past 16 slots escapes in a row (16 lanes x slots, 10 or 12)."""
    n, k = w.shape
    nw, b, dev = 8, 8, w.device
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi, low = bits >> 8, bits & 0xFF
    e71, sign = hi & 0x7F, hi >> 7
    h = torch.bincount(e71.flatten(), minlength=128)
    base = int(torch.stack([h[i:i + 4].sum() for i in range(125)]).argmax())
    esc = (e71 < base) | (e71 > base + 3)
    rows, cols = esc.nonzero(as_tuple=True)
    cnt = torch.bincount(rows, minlength=n)
    if int(cnt.max()) > 16 * slots:
        return None
    code = ((sign << 2) | (e71 - base).clamp(0, 3)).masked_fill(esc, 0)
    low = low.masked_fill(esc, 0)
    ar = lambda v: torch.arange(v, device=dev)  # noqa: E731
    P_, W_, B_, L_, E_ = [x_.view(*s) for x_, s in ((ar(n // 2), (-1, 1, 1, 1, 1)), (ar(nw), (1, -1, 1, 1, 1)), (ar(b), (1, 1, -1, 1, 1)),
                                                   (ar(32), (1, 1, 1, -1, 1)), (ar(8), (1, 1, 1, 1, -1)))]
    rsel = torch.tensor([e[0] for e in CGM1_ESEL], device=dev)[E_]
    koff = torch.tensor([e[1] for e in CGM1_ESEL], device=dev)[E_]
    row = 2 * P_ + rsel
    col = (W_ * b + B_) * 128 + (L_ // 4) * 16 + 2 * (L_ % 4) + koff
    lo = low[row, col].to(torch.uint8)
    cg = code[row, col].to(torch.int64).view(n // 2, nw, 2, 4, 32, 8)
    lo2 = lo.view(n // 2, nw, 4, 2, 32, 8).permute(0, 1, 2, 4, 3, 5).reshape(n // 2, nw, -1)
    sh = 4 * ar(8)
    wd = torch.stack([((cg[:, :, :, q] << sh) | (((cg[:, :, :, 3] >> q) & 1) << (sh + 3))).sum(-1) for q in range(3)], 3)   # [P W G q L]
    wd = wd.permute(0, 1, 4, 2, 3).reshape(n // 2, nw, 32, 6)
    by = torch.stack([(wd >> (8 * i)) & 0xFF for i in range(4)], -1).to(torch.uint8)
    pk = torch.cat([lo2, by[:, :, :, :4].reshape(n // 2, nw, -1), by[:, :, :, 4:].reshape(n // 2, nw, -1)], 2).contiguous().view(-1)
    sl = torch.arange(rows.numel(), device=dev) - (torch.cumsum(cnt, 0) - cnt)[rows]
    lane, j = 16 * (rows & 1) + sl % 16, sl // 16
    idx = 128 * (j // 4) + 4 * lane + j % 4 if slots == 12 else torch.where(j < 8, 128 * (j // 4) + 4 * lane + j % 4, 256 + 2 * lane + (j - 8))
    tab = torch.full((n // 2, 32 * slots), base << 8, dtype=torch.int64, device=dev)
    tab[rows // 2, idx] = (cols << 16) | bits[rows, cols].to(torch.int64)
    return pk, ((tab + 2 ** 31) % 2 ** 32 - 2 ** 31).to(torch.int32).contiguous(), base * BASE4_REPLICATE, n, int(cols[0]) if rows.numel() else 5
def _cg3_decode(pk, k):
    """BF16 bits [n, k] (int32) as cg3_kernel reads them: stream element (low byte | PRMT hi byte) at its mma (row, col), the table's t where an entry
    sits; None if an element is not covered exactly once, an entry is not on a placeholder D or a (row, col) has two entries."""
    P, tab, base, n = pk[0], pk[1], pk[2] & 0xFF, pk[3]
    dev = P.device
    ar = lambda v: torch.arange(v, device=dev)  # noqa: E731
    B = P.view(n // 2, 8, 2816).to(torch.int64)
    lo = B[:, :, :2048].reshape(n // 2, 8, 4, 32, 2, 8).permute(0, 1, 3, 2, 4, 5).reshape(n // 2, 8, 32, 8, 8)   # [P W L bb E]
    by = torch.cat([B[:, :, 2048:2560].reshape(n // 2, 8, 32, 16), B[:, :, 2560:].reshape(n // 2, 8, 32, 8)], 3).view(n // 2, 8, 32, 2, 3, 4)
    wd = (by << (8 * ar(4))).sum(-1)   # [P W L G q]: wv[4].x .y .z = G0 q0..2, wv[4].w wt.x wt.y = G1 q0..2
    s3 = ((wd[..., 0] >> 3) & 0x11111111) | ((wd[..., 1] >> 2) & 0x22222222) | ((wd[..., 2] >> 1) & 0x44444444)
    s = torch.cat([wd & 0x77777777, s3[..., None]], -1).reshape(n // 2, 8, 32, 8)   # [P W L bb], bb = 4 G + b
    c = (s[..., None] >> (4 * ar(8))) & 7   # nibble E -> PRMT byte: lutA = base + i, lutB = lutA | 0x80
    val = (((c & 4) << 5) | (base + (c & 3))) << 8 | lo
    P_, W_, L_, B_, E_ = ar(n // 2).view(-1, 1, 1, 1, 1), ar(8).view(1, -1, 1, 1, 1), ar(32).view(1, 1, -1, 1, 1), ar(8).view(1, 1, 1, -1, 1), ar(8)
    row = 2 * P_ + torch.tensor([e[0] for e in CGM1_ESEL], device=dev)[E_]
    col = (W_ * 8 + B_) * 128 + (L_ // 4) * 16 + 2 * (L_ % 4) + torch.tensor([e[1] for e in CGM1_ESEL], device=dev)[E_]
    flat = (row * k + col).expand(val.shape).reshape(-1)
    if not bool((torch.bincount(flat, minlength=n * k) == 1).all()):
        return None
    out = torch.empty(n * k, dtype=torch.int64, device=dev)
    out[flat] = val.reshape(-1)
    e = tab.to(torch.int64) & 0xFFFFFFFF
    i = ar(tab.shape[1])
    lane = (i % 128) // 4 if tab.shape[1] == 384 else torch.where(i < 256, (i % 128) // 4, (i - 256) // 2)
    erow = 2 * ar(n // 2)[:, None] + (lane // 16)[None, :]
    real = (e & 0xFFFF) != (base << 8)
    at = (erow * k + (e >> 16))[real]
    if at.numel() != torch.unique(at).numel() or not bool((out[at] == (base << 8)).all()):
        return None
    out[at] = (e & 0xFFFF)[real]
    return out.view(n, k).to(torch.int32)
GEMV12_WARPS = 8  # compute warps per CTA of cgm1 / cgm8 (256 threads, plus the escape warp)
RCG_WARPS = 16  # compute warps per CTA of rcg (512 threads, plus the escape warp)
def _gemv12_codes_and_low(w):
    """Window 12-bit encoding of w: (low bytes, 4-bit codes sign << 3 | offset)."""
    low, sign, o, _, _ = encode_12bit(_bf16_bits(w))
    return low, (sign << 3) | o
def _gemv12_hib(c, base4):
    """cg_hib on 32-bit words: per byte, the exponent offset (bits 0..2) plus that byte of base4, the code's sign (bit 3) to bit 7."""
    return (((c & 0x07070707) + base4) & 0xFFFFFFFF) | ((c << 4) & 0x80808080)
def _gemv12_f32(v):
    """32-bit words (held in int64) reinterpreted as FP32."""
    v = v & 0xFFFFFFFF
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32).view(torch.float32)
def _gemv12_code_bytes(b):
    """Code bytes [..., 4] (one word: low nibble element j, high nibble element j + 4, sign at nibble bit 3) in cgm1's K 8192 layout: offsets stay, the
    sign of j moves to bit 7, the sign of j + 4 to bit 3 of the next byte, so cg_hib7 needs one mask and one add."""
    c = _bytes_word(b)
    w = (c & 0x77777777) | ((c & 0x08080808) << 4) | ((c & 0x80808080) << 4 & 0xFFFFFFFF) | ((c & 0x80000000) >> 28)
    return _word_bytes(w).to(torch.uint8)
def _gemv12_fragments(P, nblk, nw, nb, base4, sign7=False):
    """The BF16 A fragments the cgm / rcg kernels decode from the pack P: block b, warp q, k step bb, lane l read uint4s
    ((b * nw + q) * CH + j) * 32 + l, CH = nb / 2 + nb / 4; low bytes from uint4 bb / 2 (x, y for even bb, z, w for odd),
    codes from uint4 nb / 2 + bb / 4 (word bb % 4: low nibbles = elements 0..3, high nibbles = 4..7), hi bytes by cg_hib, then
    a0 a1 = byte_perm(lowA, ha, 0x5140 / 0x7362), a2 a3 = the same on (lowB, hb). -> int64 [nblk, nw, nb, 32, 4 (a0..a3), 2 (half)]."""
    q = P.contiguous().view(torch.int32).view(nblk, nw, nb // 2 + nb // 4, 32, 4).to(torch.int64) & 0xFFFFFFFF
    bb = torch.arange(nb, device=P.device)
    lq, cq = q[:, :, bb // 2], q[:, :, nb // 2 + bb // 4]
    odd = (bb & 1).view(1, 1, nb, 1).bool()
    low_a, low_b = torch.where(odd, lq[..., 2], lq[..., 0]), torch.where(odd, lq[..., 3], lq[..., 1])
    cw = cq.gather(-1, (bb & 3).view(1, 1, nb, 1, 1).expand(*cq.shape[:-1], 1)).squeeze(-1)
    if sign7:
        ha, hb = ((cw & 0x87878787) + base4) & 0xFFFFFFFF, ((((cw >> 4) | (cw << 28)) & 0x87878787) + base4) & 0xFFFFFFFF
    else:
        ha, hb = _gemv12_hib(cw & 0x0F0F0F0F, base4), _gemv12_hib((cw >> 4) & 0x0F0F0F0F, base4)
    a = torch.stack([prmt_bits(low_a, ha, 0x5140), prmt_bits(low_a, ha, 0x7362), prmt_bits(low_b, hb, 0x5140),
                     prmt_bits(low_b, hb, 0x7362)], -1)
    return torch.stack([a & 0xFFFF, a >> 16], -1)
def _gemv12_lane_index(nblk, nw, nb, dev):
    """Broadcast indices (block, warp, k step, g = lane / 4, t = lane % 4, register r, half e) over _gemv12_fragments' shape."""
    ar = lambda v, d: torch.arange(v, device=dev).view([v if i == d else 1 for i in range(6)])  # noqa: E731
    lane = ar(32, 3)
    return ar(nblk, 0), ar(nw, 1), ar(nb, 2), lane // 4, lane % 4, ar(4, 4), ar(2, 5)
def _gemv12_escape_entries(tab, pmax, ncta):
    """The escape warp's walk: block c reads entries 1..cnt of its pmax int2 entries (entry 0.x = cnt). -> (c, en.x, en.y)."""
    tb = tab.contiguous().view(-1)[: ncta * pmax * 2].view(ncta, pmax, 2).to(torch.int64)
    cnt = tb[:, 0, 0]
    if bool(((cnt < 0) | (cnt >= pmax)).any()):
        return None
    i = torch.arange(pmax, device=tab.device)
    c, e = ((i[None, :] >= 1) & (i[None, :] <= cnt[:, None])).nonzero(as_tuple=True)
    return c, tb[c, e, 0], tb[c, e, 1] & 0xFFFFFFFF
def _gemv12_effective_equal(w, bits, row, col, tab, pmax, rows_per_cta, base4):
    """Every (row, col) decoded exactly once, plus each escape's FP32 esc_delta(t) = t - its 12-bit decode at (row, col), equals w."""
    n, k = w.shape
    flat = (row * k + col).expand(bits.shape).reshape(-1)
    if flat.numel() != n * k or not bool((torch.bincount(flat, minlength=n * k) == 1).all()):
        return False
    eff = torch.empty(n * k, dtype=torch.float64, device=w.device)
    eff[flat] = _gemv12_f32(bits.reshape(-1) << 16).double()
    ent = _gemv12_escape_entries(tab, pmax, n // rows_per_cta)
    if ent is None:
        return False
    c, ex, t = ent
    rl, ec = ex >> 16, ex & 0xFFFF
    if bool(((rl < 0) | (rl >= rows_per_cta) | (ec >= k)).any()):
        return False
    hi, bq = (t >> 8) & 0xFF, base4 & 0xFF
    dhi = (hi & 0x80) | torch.where((hi & 0x7F) < bq, bq, bq + 7)
    delta = _gemv12_f32(t << 16) - _gemv12_f32(((dhi << 8) | (t & 0xFF)) << 16)
    eff.index_put_(((c * rows_per_cta + rl) * k + ec,), delta.double(), accumulate=True)
    return torch.equal(eff.view(n, k), w.double())
def _gemv12_fragment_pack(low, code, nblk, nb, place, nw=GEMV12_WARPS, sign7=False):
    """The mma A-fragment pack of cgm1 / cgm8 / rcg: [block][warp][nb / 2 low + nb / 4 code uint4][lane 32][16 B]. Lane l = 4 g + t
    of warp q at k step s holds elements e = 0..7 (CGM1_ESEL[e] = (row select, k offset)) of weight (row, col) = place(block, q,
    s, g, t, row select, k offset, nb): low bytes in uint4 s / 2, code nibbles (element e and e + 4 in one byte) in nb / 2 + s / 4."""
    dev = low.device
    ar = lambda v: torch.arange(v, device=dev)  # noqa: E731
    P_, W_, B_, L_, E_ = [x_.view(*s) for x_, s in ((ar(nblk), (-1, 1, 1, 1, 1)), (ar(nw), (1, -1, 1, 1, 1)), (ar(nb), (1, 1, -1, 1, 1)),
                                                   (ar(32), (1, 1, 1, -1, 1)), (ar(8), (1, 1, 1, 1, -1)))]
    rsel = torch.tensor([e[0] for e in CGM1_ESEL], device=dev)[E_]
    koff = torch.tensor([e[1] for e in CGM1_ESEL], device=dev)[E_]
    row, col = place(P_, W_, B_, L_ // 4, L_ % 4, rsel, koff, nb)
    lo = low[row, col].to(torch.uint8)
    cd = code[row, col]
    cb = (cd[..., 0:4] | (cd[..., 4:8] << 4)).to(torch.uint8)
    lo2 = lo.view(nblk, nw, nb // 2, 2, 32, 8).permute(0, 1, 2, 4, 3, 5).reshape(nblk, nw, nb // 2, 32, 16)
    cb4 = cb.view(nblk, nw, nb // 4, 4, 32, 4).permute(0, 1, 2, 4, 3, 5)
    cb4 = (_gemv12_code_bytes(cb4) if sign7 else cb4).reshape(nblk, nw, nb // 4, 32, 16)
    return torch.cat([lo2, cb4], 2).contiguous().view(-1)
def _gemv12_fragment_cells(P, nblk, nb, base4, place, nw=GEMV12_WARPS, sign7=False):
    """Decodes a _gemv12_fragment_pack as the kernels do (_gemv12_fragments) -> (BF16 bits, weight row, weight col) per element."""
    bits = _gemv12_fragments(P, nblk, nw, nb, base4, sign7)
    blk, q, s, g, t, r, e = _gemv12_lane_index(nblk, nw, nb, P.device)
    row, col = place(blk, q, s, g, t, r & 1, 8 * (r >> 1) + e, nb)
    return bits, row, col
def sk2_tileunits(w):
    """w in sk2's unit order: [n / 8 row tiles][k / 64 units][32 lanes][16 values]."""
    n, k = w.shape
    t = w.view(n // 8, 8, k // 64, 4, 2, 4, 2)
    return t.permute(0, 2, 1, 5, 3, 4, 6).reshape(n // 8, k // 64, 32, 16)
def _sk2_main_weights(stream, base4, n_rows, K):
    """FP64 [n_rows, K] in packed row order, as sk2_kernel decodes them (no escapes): stage gs, CTA c, warp, unit uu and tile nt read
    one 768-byte tile unit at ((((gs * n_cta + c) * NW + warp) * UPW + uu) * NT + nt) * 768; lane l takes 16 low bytes at 16 l and
    2 code words at 512 + 8 l. decode8: element p of a code word = low nibble of byte p % 4 for p < 4, else the high nibble;
    hi byte = (code & 7 | sign << 7) + base4 (32-bit add). Lane l, element p is weight (row 8 (warp / WSK * NT + nt) + l / 4,
    k 64 (gs UPS + warp % WSK * UPW + uu) + 8 (p / 2) + 2 (l % 4) + p % 2) (mma m16n8k16 B fragments b[p / 2])."""
    R, NT, WSK, UPW = SK2_R, SK2_NT, SK2_WSK, SK2_UPW
    NW, UPS, ncta = SK2_NWR * WSK, WSK * UPW, n_rows // R
    tst = K // (UPS * 64)
    if n_rows % R or stream.numel() != tst * ncta * NW * UPW * NT * 768:
        return None
    t = stream.view(tst, ncta, NW, UPW, NT, 768)
    lo = t[..., :512].reshape(tst, ncta, NW, UPW, NT, 32, 16).long()
    cw = _bytes_word(t[..., 512:].reshape(tst, ncta, NW, UPW, NT, 32, 2, 4))
    ha = ((cw & 0x07070707 | cw << 4 & 0x80808080) + base4) & 0xFFFFFFFF
    hb = ((cw >> 4 & 0x07070707 | cw & 0x80808080) + base4) & 0xFFFFFFFF
    hi = _word_bytes(torch.stack([ha, hb], -1)).flatten(-3)
    val = bits_to_bf16(hi << 8 | lo).double()
    del lo, cw, ha, hb, hi
    dev = stream.device
    ax = lambda n, i: torch.arange(n, device=dev).view([n if j == i else 1 for j in range(7)])  # noqa: E731
    warp, lane, p = ax(NW, 2), ax(32, 5), ax(16, 6)
    row = ax(ncta, 1) * R + (warp // WSK * NT + ax(NT, 4)) * 8 + lane // 4
    k = (ax(tst, 0) * UPS + warp % WSK * UPW + ax(UPW, 3)) * 64 + p // 2 * 8 + lane % 4 * 2 + p % 2
    flat = (row * K + k).expand(val.shape).reshape(-1)
    if not bool((torch.bincount(flat, minlength=n_rows * K) == 1).all()):
        return None
    out = torch.empty(n_rows * K, dtype=torch.float64, device=dev)
    out[flat] = val.reshape(-1)
    return out.view(n_rows, K)
def _sk2_kernel_weights(stream, tab, pmax, base4, n_rows, K):
    """FP64 [n_rows, K] weights as sk2_kernel applies them; CTA c stores rows c * R .. c * R + R - 1. Escapes: CTA c reads pmax int2
    entries at c * pmax; entry 0 = (count, unused), entries 1..count = (row << 16 | k, original bits), walked in order over the
    stages, an entry applied (x[k] * esc_delta) only in the stage that holds k."""
    R = SK2_R
    eff = _sk2_main_weights(stream, base4, n_rows, K)
    ncta, KST = n_rows // R, SK2_WSK * SK2_UPW * 64
    tst = K // KST
    tb = tab.reshape(-1, 2)
    if eff is None or pmax < 1 or tb.shape[0] < ncta * pmax:
        return None
    tb = tb[:ncta * pmax].view(ncta, pmax, 2).long()
    cnt = tb[:, 0, 0]
    if bool(((cnt < 0) | (cnt >= pmax)).any()):
        return None
    e = tb[:, 1:]
    live = torch.arange(1, pmax, device=tb.device)[None] <= cnt[:, None]
    kk, rl = e[..., 0] & 65535, e[..., 0] >> 16
    f = kk // KST
    use = live & (torch.where(live, f, tst).cummax(1).values == f) & (f < tst)
    if bool((use & ((rl < 0) | (rl >= R))).any()):
        return None
    cta = torch.arange(ncta, device=tb.device)[:, None]
    eff.index_put_(((cta * R + rl)[use], kk[use]), _esc_delta(e[..., 1][use], base4 & 255).double(), accumulate=True)
    return eff
def _sk2_roundtrip(stream, tab, pmax, base4, w):
    """The sk2 stream plus its escape table decodes back to w exactly."""
    eff = _sk2_kernel_weights(stream, tab, pmax, base4, w.shape[0], w.shape[1])
    return eff is not None and torch.equal(eff, w.double())
def sk2_compress(w):
    """sk2 pack of w: 12-bit units (low bytes + codes), escapes with their exact FP32 deltas; None past the escape cap."""
    n, k = w.shape
    tu = sk2_tileunits(w)
    bits = tu.contiguous().view(torch.int16).to(torch.int32) & 65535
    low, sign, o, base, esc = encode_12bit(bits)
    code = sign << 3 | o
    if int(esc.sum()) > n * k // MAX_ESCAPE_DENOMINATOR:
        return None
    T, U = (n // 8, k // 64)
    c8 = code.to(torch.uint8)
    w0 = c8[..., 0:4] | c8[..., 4:8] << 4
    w1 = c8[..., 8:12] | c8[..., 12:16] << 4
    codes = torch.cat([w0, w1], dim=-1)
    packed = torch.cat([low.to(torch.uint8).reshape(T, U, 512), codes.reshape(T, U, 256)], dim=-1).contiguous()
    idx = esc.nonzero()
    dec_bits = ((sign << 7 | base + o) << 8 | low)[esc]
    wdec = dec_bits.to(torch.int16).view(torch.bfloat16).float()
    wtrue = tu[esc].float()
    delta = wtrue - wdec
    if not bool((wdec + delta == wtrue).all()):
        return None
    lane, v = (idx[:, 2], idx[:, 3])
    rows = idx[:, 0] * 8 + (lane >> 2)
    cols = idx[:, 1] * 64 + 16 * (v >> 2) + 8 * (v >> 1 & 1) + 2 * (lane & 3) + (v & 1)
    wbits = (tu[esc].contiguous().view(torch.int16).to(torch.int32) & 65535).contiguous()
    return {'packed': packed, 'base4': base * BASE4_REPLICATE, 'rows': rows, 'cols': cols, 'wbits': wbits}
def sk2_stream(tub):
    """The 12-bit tile units [n / 8, k / 64, 32, 16 + 8] in sk2_kernel's read order: stage, CTA, warp, unit, tile."""
    R, NT, NWR, WSK, UPW = SK2_R, SK2_NT, SK2_NWR, SK2_WSK, SK2_UPW
    n_cfg = tub.shape[0] * 8
    dev = tub.device
    U = tub.shape[1]
    ups = WSK * UPW
    ar = lambda v: torch.arange(v, device=dev)
    s = ar(U // ups).view(-1, 1, 1, 1, 1)
    c = ar(n_cfg // R).view(1, -1, 1, 1, 1)
    w = ar(NWR * WSK).view(1, 1, -1, 1, 1)
    uu = ar(UPW).view(1, 1, 1, -1, 1)
    nt = ar(NT).view(1, 1, 1, 1, -1)
    tile = c * (R // 8) + w // WSK * NT + nt
    unit = s * ups + w % WSK * UPW + uu
    return tub[tile, unit].contiguous()
def sk2_table(comp, n_rows):
    """Per-CTA escape tables [n_rows / SK2_R, pmax, 2] (entry 0 = count; then (row in CTA << 16 | k, original bits), k order)."""
    R = SK2_R
    dev = comp['rows'].device
    rows, cols, delta = (comp['rows'], comp['cols'], comp['wbits'])
    ncta = n_rows // R
    cta = rows // R
    counts = torch.bincount(cta, minlength=ncta)
    pmax = int(counts.max().item()) + 1 if rows.numel() else 1
    pmax += pmax % 2
    order = torch.argsort(cta.long() * 65536 + cols.long())
    cta, rows, cols, delta = (cta[order], rows[order], cols[order], delta[order])
    start = torch.zeros(ncta + 1, dtype=torch.long, device=dev)
    start[1:] = torch.cumsum(counts, 0)
    slot = torch.arange(cta.numel(), device=dev) - start[cta] + 1
    tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=dev)
    tab[:, 0, 0] = counts.to(torch.int32)
    tab[cta, slot, 0] = (rows % R << 16 | cols).to(torch.int32)
    tab[cta, slot, 1] = delta.to(torch.int32)
    return (tab.contiguous(), pmax)
def pack_pkw(w):
    """pkw fields of w (k-permuted): per-row exponent E, 12-bit low / sign / offset words, escapes (row, k, bits)."""
    n, k = w.shape
    assert k % 128 == 0 and n % 16 == 0
    b = _bf16_bits(w)
    low, s, hi, ok, E = encode_12bit_rowmax(w, False)
    N = _sign_code_words(s.view(-1, 4, 8), hi.view(-1, 4, 8))
    nb = torch.stack([(N >> (8 * i)) & 0xFF for i in range(4)], -1).view(-1, 16)
    fields = torch.cat([low.view(-1, 32), nb], 1).to(torch.uint8)
    idx = (~ok).nonzero()
    esc = torch.cat([idx, b[idx[:, 0], idx[:, 1]][:, None]], 1)
    return fields, E.to(torch.uint8), esc
def unpack_pkw(fields, E, esc, n, k):
    """Decodes pkw fields + escapes back to BF16 bit patterns [n, k] (the round-trip check)."""
    wd = fields.view(-1, 12, 4).to(torch.int64)
    words = wd[..., 0] | (wd[..., 1] << 8) | (wd[..., 2] << 16) | (wd[..., 3] << 24)
    h = _bits3_bf16(words[:, 0:8:2], words[:, 1:8:2], words[:, 8:12]).view(n, k)
    x = (h << 16).to(torch.int32).view(torch.float32)
    sc = torch.ldexp(torch.ones(E.shape, dtype=torch.float32, device=x.device), E.to(torch.int32) - 127)
    y = (x * sc[:, None]).view(torch.int32)
    assert not bool((y & 0xFFFF).any()), "inexact scale"
    out = (y >> 16).to(torch.int64) & 0xFFFF
    out[esc[:, 0], esc[:, 1]] = esc[:, 2]
    return out
def _ranges(lo, hi):
    """(owner, index) of every index in the ranges lo[o] .. hi[o] - 1, owners in order."""
    lo, cnt = lo.to(torch.int64), hi.to(torch.int64) - lo.to(torch.int64)
    if bool((cnt < 0).any()):
        raise ValueError("negative range")
    owner = torch.repeat_interleave(torch.arange(cnt.numel(), device=lo.device), cnt)
    first = torch.cumsum(cnt, 0) - cnt
    return owner, lo[owner] + torch.arange(owner.numel(), device=lo.device) - first[owner]
def _scaled_bits(bits, rsc, rows, cols, ent):
    """BF16 bits of the weight a 12-bit kernel applies: BF16(bits) * rsc[row], and at each escape entry (row, col, z, w) that value
    plus (z - w), taken as z when the decoded value equals w exactly (otherwise, or for a repeated position, None)."""
    if bool((bits < 0).any()):
        return None
    v = (bits << 16).to(torch.int64)
    v = torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32).view(torch.float32) * rsc.view(-1, 1)
    v = v.view(torch.int32).reshape(-1).clone()
    pos = rows * bits.shape[1] + cols
    if pos.numel():
        if torch.unique(pos).numel() != pos.numel() or not torch.equal(v[pos], ent[:, 3]):
            return None
        v[pos] = ent[:, 2]
    if bool((v & 0xFFFF).any()):
        return None
    return (v.to(torch.int64) >> 16 & 0xFFFF).view(bits.shape)
def _xa_bits3(lo8, s8, h8):
    """xa 3-word layout (low bytes A, low bytes B, sign / code word) of row-max 12-bit codes."""
    La = sum(lo8[..., i] << (8 * i) for i in range(4))
    Lb = sum(lo8[..., 4 + i] << (8 * i) for i in range(4))
    return torch.stack([La, Lb, _sign_code_words(s8, h8)], -1)
def _xa_pack(w, rt, cw, ks, kc):
    """xa pack of w for one tactic: kernel-order 12-bit words, row scales, escape CSR (eoff, etab)."""
    n, k = w.shape
    R, spw = 8 * rt * cw // ks, kc // (16 * ks)
    nr, ns, nct, nch = cw // ks, k // kc, n // R, rt * spw // 8
    assert n % R == 0 and k % kc == 0
    low, s, hi, ok, E = encode_12bit_rowmax(w, True)
    perm = lambda a: a.view(nct, nr, rt, 8, ns, ks, spw // 2, 2, 2, 4, 2).permute(4, 0, 1, 5, 6, 2, 3, 9, 7, 8, 10).reshape(  # noqa: E731
        ns, nct, nr * ks, nch, 4, 32, 8)
    words = _xa_bits3(perm(low), perm(s), perm(hi))
    words = words.permute(0, 1, 2, 3, 5, 4, 6).reshape(ns, nct, cw, nch, 32, 3, 4).permute(0, 1, 2, 3, 5, 4, 6)
    W = (words & 0xFFFFFFFF).to(torch.int64)
    Wp = torch.where(W >= 2 ** 31, W - 2 ** 32, W).to(torch.int32).reshape(-1).contiguous()
    del words, W
    rsc = (E.to(torch.int32) << 23).view(torch.float32).contiguous()
    ri, ki = (~ok).nonzero(as_tuple=True)
    b = w.contiguous().view(torch.int16).to(torch.int32)
    sph = torch.where(b[ri, ki] < 0, -2.0 ** -15, 2.0 ** -15).float() * rsc[ri]  # escape placeholder as the kernel decodes it
    etab = torch.stack([(ri % R).int(), ki.int(), b[ri, ki] << 16, sph.view(torch.int32)], 1)
    if etab.shape[0] == 0:
        etab = torch.zeros((1, 4), dtype=torch.int32, device=w.device)
    eoff = torch.zeros(nct + 1, dtype=torch.int32, device=w.device)
    eoff[1:] = torch.cumsum(torch.bincount(ri // R, minlength=nct), 0).int()
    return Wp, rsc, eoff, etab.contiguous()
def _xa_ebal(w, R):
    """Escape-balanced 4-row group order (EBAL): greedy, the heaviest group to the least-loaded CTA with room."""
    n, G = w.shape[0], R // 4
    cnt = (~encode_12bit_rowmax(w, True)[3]).view(n // 4, -1).sum(1).tolist()
    load, own = [0] * (n // R), [[] for _ in range(n // R)]
    for g in sorted(range(n // 4), key=lambda g: (-cnt[g], g)):
        c = min((c for c in range(n // R) if len(own[c]) < G), key=lambda c: (load[c], c))
        load[c] += cnt[g]
        own[c].append(g)
    return torch.tensor([g for o in own for g in sorted(o)], dtype=torch.int32)
def _xa_pack_route(w, tac):
    """xa pack of w for tactic tac (EBAL tactics pack the escape-balanced row order)."""
    if len(tac) > 8 and tac[8]:
        gmap = _xa_ebal(w, 8 * tac[0] * tac[1] // tac[2]).to(w.device)
        n, k = w.shape
        Wp, rsc, eoff, etab = _xa_pack(w.view(n // 4, 4, k)[gmap.long()].reshape(n, k), *tac[:4])
    else:
        Wp, rsc, eoff, etab = _xa_pack(w, *tac[:4])
        gmap = torch.empty(0, dtype=torch.int32, device=w.device)
    return {"W": Wp, "rsc": rsc, "eoff": eoff, "etab": etab, "gmap": gmap, "ebal": int(gmap.numel() > 0)}
def _xa_decode(st, tac, n, k):
    """BF16 bits [n, k] of the weight the xa kernel applies, in the output column order. Consumer warp w of CTA c reads at k-chunk
    i the uint4s W[(i * NCTA + c) * WB / 16 + w * NCH * 96 + (ch * 3 + v) * 32 + lane]; word triple ql of chunk ch is the mma B
    fragment of n8 group gi = 4 ch + ql: row tile gi % RT of row group w / KS, k16 steps 2 (gi / RT) + reg / 2 of K part w % KS.
    Escape warps walk etab[eoff[c] .. eoff[c + 1]) and add x * (z - placeholder) in FP32, so that difference must be exact; EBAL
    stores packed row r at column gmap[r / 4] * 4 + r % 4."""
    rt, cw, ks, kc = tac[:4]
    R, spw = 8 * rt * cw // ks, kc // (16 * ks)
    nch, ns, nct = rt * spw // 8, k // kc, n // R
    u = (st["W"].to(torch.int64) & 0xFFFFFFFF).view(ns, nct, cw, nch, 3, 32, 4).permute(0, 1, 2, 3, 5, 4, 6).reshape(ns, nct, cw, nch, 32, 4, 3)
    h = _bits3_bf16(u[..., 0], u[..., 1], u[..., 2])  # [i, c, w, ch, lane, ql, reg, half]
    i_, c_, w_, ch_, l_, q_, r_, e_ = (torch.arange(s, device=u.device).view([1] * d + [-1] + [1] * (7 - d))
                                       for d, s in enumerate(h.shape))
    gi = 4 * ch_ + q_
    row = c_ * R + (w_ // ks) * 8 * rt + (gi % rt) * 8 + (l_ >> 2)
    col = i_ * kc + (w_ % ks) * (kc // ks) + 16 * (2 * (gi // rt) + (r_ >> 1)) + 8 * (r_ & 1) + 2 * (l_ & 3) + e_
    bits = torch.full((n * k,), -1, dtype=torch.int64, device=u.device)
    bits[(row * k + col).expand(h.shape).reshape(-1)] = h.reshape(-1)
    owner, idx = _ranges(st["eoff"][:-1], st["eoff"][1:])
    ent = st["etab"][idx]
    if bool(((ent[:, 0] < 0) | (ent[:, 0] >= R) | (ent[:, 1] < 0) | (ent[:, 1] >= k)).any()):
        return None
    z, ph = ent[:, 2].view(torch.float32), ent[:, 3].view(torch.float32)
    if not bool(((z - ph).double() == z.double() - ph.double()).all()):
        return None
    v = _scaled_bits(bits.view(n, k), st["rsc"], owner * R + ent[:, 0], ent[:, 1].to(torch.int64), ent)
    if v is None or not st["ebal"]:
        return v
    gmap = st["gmap"].to(torch.int64)
    if not torch.equal(torch.sort(gmap).values, torch.arange(n // 4, device=gmap.device)):
        return None
    out = torch.empty_like(v)
    out.view(n // 4, 4, k)[gmap] = v.view(n // 4, 4, k)
    return out
def smallm2_units(w):
    """w in smallm2's unit order: [n / 16 row tiles][k / 64 units][32 lanes][32 values]."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)
def smallm2_to_i32(v):
    """Unsigned 32-bit values as int32 (two's complement)."""
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)
def smallm2_c12_bytes(v, layout):
    """smallm2 12-bit bytes of units v in code layout `layout`: low bytes, codes; with base and escape mask."""
    r, c = v.shape[:2]
    dev = v.device
    lo, sign, d, base, esc = encode_12bit(v)
    d = torch.where(esc, 0, d)
    nib, pos = (torch.tensor(t, device=dev).long() for t in SMALLM2_LAYOUTS[layout])
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = smallm2_to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = esc.nonzero().unbind(1)
    xor7 = (v[er, ec, el, ev] >> 8 & 127) ^ base
    return (data, base, (er, ec, el, ev, xor7))
def smallm2_c12_unpack(data, base, esc, layout):
    """Decodes smallm2 12-bit bytes (base, escapes) back to bit patterns (the round-trip check)."""
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib, pos = (torch.tensor(t, device=dev).long() for t in SMALLM2_LAYOUTS[layout])
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | base + d << 8).to(torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val
def smallm2_table(base, layout):
    """T0:T1 of smallm2_dec: LAYOUT 0 the 8 window bytes base .. base + 7, LAYOUT 1 the base in every byte of T0."""
    if layout:
        return base * 0x01010101
    t0 = base | base + 1 << 8 | base + 2 << 16 | base + 3 << 24
    t1 = base + 4 | base + 5 << 8 | base + 6 << 16 | base + 7 << 24
    v = t0 | t1 << 32
    return v - 2 ** 64 if v >= 2 ** 63 else v
def smallm2_pack_format(w, layout):
    """12-bit pack of w in the code layout (data, T0:T1 table, escapes), or None when it does not decode back to w."""
    v = smallm2_units(w)
    data, base, esc = smallm2_c12_bytes(v, layout)
    if not torch.equal(smallm2_c12_unpack(data, base, esc, layout), v):
        return None
    return {'data': data, 't01': smallm2_table(base, layout), 'esc': esc}
def smallm2_escape_table(w, pk, wr):
    """The escape warp's table (ESCW): int32 [CTA][pmax][2], entry 0 = count, then (row in CTA << 16 | k, FP32 bits of W - its decode);
    None if a difference is not exact."""
    n, k = w.shape
    er, ec, el, ev, x7 = pk['esc']
    pos = torch.arange(n * k, device=w.device).view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(n // 16, k // 64, 32, 32)[er, ec, el, ev]
    row, col = pos // k, pos % k
    true = w[row, col].float()
    dec = bits_to_bf16(smallm2_units(w)[er, ec, el, ev].long() ^ (x7.long() << 8)).float()
    delta = (true - dec).contiguous()
    if not bool((dec + delta == true).all()):
        return None
    rb = 16 * wr
    order = torch.argsort(row // rb, stable=True)
    return _gemv12_table((row // rb)[order], n // rb, ((row % rb) << 16 | col)[order], delta.view(torch.int32)[order])
def smallm2_stream(pk, wr, wk, ku):
    """The pack's 16-row x k64 units in smallm2_gemv's read order (unit si, then global warp gw = CTA * WR WK + warp; one 16-row
    tile per warp, one K slice) and the per-warp escape lists (SMALLM2_ESC_CAP entries, seq order); None if they do not fit."""
    data = pk['data']
    R, C, B = data.shape
    if R % wr or C != wk * ku:
        return None
    gx, nw = R // wr, wr * wk
    G = gx * nw
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1)
    gw = torch.arange(G, device=dev).view(1, G)
    bx, warp = (gw // nw, gw % nw)
    wri, wki = (warp % wr, warp // wr)
    tile = bx * wr + wri
    chunk = wki * ku + si
    idx = (tile * C + chunk).reshape(-1)
    wp = data.view(R * C, B)[idx].contiguous().view(-1)
    esc = torch.full((G, SMALLM2_ESC_CAP), -1, dtype=torch.int32, device=dev)
    if pk['esc'][0].numel():
        er, ec, el, ev, x7 = pk['esc']
        bx_e, wr_e = (er // wr, er % wr)
        wk_e, seq = (ec // ku, ec % ku)
        g_e = bx_e * nw + wk_e * wr + wr_e
        if int(seq.max()) >= (1 << 14) - 1:
            return None
        counts = torch.bincount(g_e, minlength=G)
        if int(counts.max()) > SMALLM2_ESC_CAP:
            return None
        order = torch.argsort(g_e * (1 << 14) + seq)
        g_s, seq_s = (g_e[order], seq[order])
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2
        entry = seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7 | x7[order].long()
        esc[g_s, rank] = smallm2_to_i32(entry)
    return {'wp': wp, 'esc': esc, 't01': pk['t01']}
def pack_olayer(weight) -> torch.Tensor:
    """o W in ol_projection's order: 128 row tiles x 16 k blocks of [64 rows][64 k], 128B-swizzled."""
    columns = torch.arange(64, device=weight.device)[None, :] ^ (torch.arange(64, device=weight.device)[:, None] & 7) * 8
    tiled = weight.reshape(128, 64, 16, 64).permute(0, 2, 1, 3)
    return tiled.gather(-1, columns.expand(128, 16, 64, 64)).contiguous()
def _pack_nat(w):
    """w [N, K] in rq's fragment order: [N / 16][K / 64][4][32 lanes][8]."""
    N, K = w.shape
    W = w.view(N // 16, 2, 8, K // 64, 4, 2, 4, 2)  # T, half, g, c, q, kh, t, e
    return W.permute(0, 3, 4, 2, 6, 5, 1, 7).reshape(N // 16, K // 64, 4, 32, 8).contiguous()
def _c12(fr):
    """rq 12-bit pack of fragment-ordered w: (low-byte / code planes, base4, escapes (index, exponent XOR))."""
    T, KC = fr.shape[:2]
    dev = fr.device
    b = fr.reshape(T, KC, 4, 32, 8).view(torch.int16).int() & 0xffff
    lo, sg, d, B, esc = encode_12bit(b)
    d = torch.where(esc, 0, d).long()
    C = ((d << torch.tensor(_RQ_OS, device=dev)) | (sg.long() << torch.tensor(_RQ_SS, device=dev))).sum(-1)
    C = torch.where(C >= 2 ** 31, C - 2 ** 32, C).int()
    lo = lo.to(torch.uint8)
    p0 = lo[:, :, 0:2].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
    p1 = lo[:, :, 2:4].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
    p2 = C.permute(0, 1, 3, 2).contiguous().view(torch.uint8).view(T, KC, 32, 16)
    data = torch.stack((p0, p1, p2), 2).contiguous()
    ei = esc.nonzero()
    return data, B * 0x01010101, torch.cat((ei, ((b[tuple(ei.t())] >> 8 & 127) ^ B)[:, None].long()), 1)
def _unc12(data, tab, esc):
    """Decodes an rq 12-bit pack + escapes back to bit patterns (the round-trip check)."""
    T, KC = data.shape[:2]
    dev = data.device
    w = data.view(torch.int32).view(T, KC, 3, 32, 4).long() & 0xffffffff
    L = torch.stack((w[:, :, 0, :, 0], w[:, :, 0, :, 1], w[:, :, 0, :, 2], w[:, :, 0, :, 3], w[:, :, 1, :, 0], w[:, :, 1, :, 1], w[:, :, 1, :, 2], w[:, :, 1, :, 3]), 2).view(T, KC, 4, 2, 32)
    C = w[:, :, 2].permute(0, 1, 3, 2)
    off = (C[..., None] >> torch.tensor(_RQ_OS, device=dev)) & 7
    sgn = (C[..., None] >> torch.tensor(_RQ_SS, device=dev)) & 1
    hi = ((tab & 255) + off) | (sgn << 7)
    lob = (L.permute(0, 1, 2, 4, 3)[..., None] >> (8 * torch.arange(4, device=dev))) & 255
    val = (hi << 8) | lob.reshape(T, KC, 4, 32, 8)
    if len(esc):
        t, c, j, l, vv, x = esc.t()
        val[t, c, j, l, vv] ^= x << 8
    return val.int()
def _rqesc2(esc6, NB, KC, KS, dev, skew=0, CAPT=4):
    """rq per-lane escape lists for KS K splits (CAPT entries per lane; split k starts at stage k KC / KS - skew min(k, KS - k), as
    in the rq kernel): (int32 table, max count), or (None, _) past the cap."""
    G = KS * NB * 8
    if not len(esc6):
        return torch.full((G * 32 * CAPT,), 0xffffffff, dtype=torch.int32, device=dev), 0
    tile, ch, q, ln, v, xr = [t.long() for t in esc6.t()]
    nb, wt = tile // 8, tile % 8
    k = torch.arange(KS + 1, device=dev, dtype=torch.long)
    s0 = k * KC // KS - skew * torch.minimum(k, KS - k)
    ks = torch.searchsorted(s0, ch.contiguous(), right=True) - 1
    u = ch - s0[ks]
    ent = (u << 17) | (ln << 12) | ((q * 4 + v // 2) << 8) | ((v % 2) << 7) | xr
    slot = ((ks * NB + nb) * 8 + wt) * 32 + ln
    o = torch.argsort(slot * 65536 + u)
    slot, ent = slot[o], ent[o]
    rank = torch.arange(len(slot), device=dev) - torch.searchsorted(slot, slot)
    mx = int(rank.max()) + 1
    if mx > CAPT:
        return None, mx
    arr = torch.full((G * 32 * CAPT,), 0xffffffff, dtype=torch.long, device=dev)
    arr[slot * CAPT + rank] = ent
    return torch.where(arr >= 2 ** 31, arr - 2 ** 32, arr).int().contiguous(), mx
def _rqpack(w):
    """rq pack of w [N, K] (None unless N % 128 == 0): (lay, tab, esc6). lay holds the 12-bit codes of each 128-row block's 8 tiles
    stage-major, [KC][NB][8][1536 B] in a [NB, KC, 8, 1536] tensor; tab = the base exponent word; esc6 = the escape list."""
    N, K = w.shape
    if N % 128:
        return None
    data, tab, esc = _c12(_pack_nat(w))  # data [N / 16 tiles, KC, 3, 32, 16]
    KC = data.shape[1]
    lay = data.reshape(N // 128, 8, KC, 1536).permute(2, 0, 1, 3).contiguous().view(N // 128, KC, 8, 1536)
    return lay, tab, esc
def _rqunpack(lay, tab, esc, N, K):
    """Inverse of _rqpack: the int32 BF16 bits [N, K] (compare with w.view(int16) & 0xffff)."""
    NB, KC = lay.shape[:2]
    data = lay.contiguous().view(KC, NB, 8, 1536).permute(1, 2, 0, 3).reshape(NB * 8, KC, 3, 32, 16)
    v = _unc12(data, tab, esc)  # [T, KC, 4, 32, 8] int32 bf16 bits
    W = v.view(N // 16, K // 64, 4, 8, 4, 2, 2, 2)  # T, c, q, g, t, kh, half, e
    return W.permute(0, 6, 3, 1, 2, 5, 4, 7).reshape(N, K)
def _routertail_pack(w):
    """routertail_small_kernel<MT> units: 8 ranks x 16 units of 64 k (unit u at plane u % 2, slot u / 2), hi then lo."""
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    def units(v):
        """The [rank][unit][lane][4][8] order of one BF16 part."""
        v = v.view(16, 2, 8, 128, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(16, 128, 32, 4, 8)
        return v.permute(0, 1, 3, 2, 4)
    data = torch.cat([units(hi), units(lo)], dim=2).contiguous()
    return data.view(16, 8, 8, 2, 8, 32, 8).permute(3, 1, 0, 2, 4, 5, 6).contiguous()
def _prepare_rk_tiles(cat):
    """rkt's pre-swizzled W tiles: [kb 128][rt 4][h 2][row 64][slot 8][8 elems], chunk c of row r at slot c ^ (r & 7)."""
    dev = cat.device
    tiles = torch.empty((128, 4, 2, 64, 8, 8), dtype=torch.bfloat16, device=dev)
    slot = torch.arange(8, device=dev).view(1, 8) ^ (torch.arange(64, device=dev).view(64, 1) & 7)
    ix = slot.view(1, 64, 8, 1).expand(128, 64, 8, 8)
    for rt in range(4):
        for h in range(2):
            part = cat[rt * 64:rt * 64 + 64, h * 8192:h * 8192 + 8192].contiguous().view(64, 128, 8, 8).permute(1, 0, 2, 3)
            tiles[:, rt, h] = torch.empty_like(part).scatter_(2, ix, part)
    return tiles.contiguous()
def _prepare_rcg_part(v):
    """rcg 12-bit part of v: low byte, 4-bit code, window base, FP32 delta and FP32 residual (0 except escapes); dec + delta + resid
    == v exactly, else RuntimeError."""
    bits = v.view(torch.int16).to(torch.int32) & 0xFFFF
    low, sign, o, base, _ = encode_12bit(bits)
    dec = (((((sign << 7) | (base + o)) << 8) | low).to(torch.int16)).view(torch.bfloat16).float()
    delta = v.float() - dec
    resid = (v.double() - dec.double() - delta.double()).float()  # 0 unless the FP32 delta is inexact
    if not bool(((dec.double() + delta.double() + resid.double()) == v.double()).all()):
        raise RuntimeError("rcg: escape delta not exact in two FP32 terms")
    return low.to(torch.uint8), ((sign << 3) | o).to(torch.uint8), base, delta, resid
def _rcg_place(p, q, s, g, t, rsel, koff, nb):
    """rcg_kernel's layout (one router row per block): A row g decodes hi, row g + 8 lo (rsel; rows 2 p, 2 p + 1 of the [hi; lo]
    interleave); lane l = 4 g + t of warp q owns K q * 128 nb + 4 nb l .. + 4 nb - 1: A column kk of k step s meets
    x[q * 128 nb + 4 nb l + 4 s + 2 (kk / 8) + kk % 2], kk = 2 t + koff."""
    return 2 * p + rsel, q * (nb * 128) + (4 * g + t) * (4 * nb) + 4 * s + 2 * (koff >> 3) + (koff & 1)
def _rcg_round_trip(w, pk):
    """rcg_kernel (one router row per block, base bytes 0, 1 of base4 for hi / 2, 3 for lo): each escape entry (col, FP32 delta)
    adds delta at that column. The decoded hi + lo + deltas equal hi + lo of w."""
    P, tab, pmax, base4 = pk[:4]
    n, k = w.shape
    bits, row, col = _gemv12_fragment_cells(P, n, k // 128 // RCG_WARPS, base4, _rcg_place, RCG_WARPS, sign7=True)
    flat = (row * k + col).expand(bits.shape).reshape(-1)
    if flat.numel() != 2 * n * k or not bool((torch.bincount(flat, minlength=2 * n * k) == 1).all()):
        return False
    part = torch.empty(2 * n * k, dtype=torch.float64, device=w.device)
    part[flat] = _gemv12_f32(bits.reshape(-1) << 16).double()
    eff = part.view(n, 2, k).sum(1).view(-1)
    ent = _gemv12_escape_entries(tab, pmax, n)
    if ent is None:
        return False
    c, ex, d = ent
    if bool(((ex & 0xFFFF) >= k).any()):
        return False
    eff.index_put_((c * k + (ex & 0xFFFF),), _gemv12_f32(d).double(), accumulate=True)
    hi = w.to(torch.bfloat16)
    return torch.equal(eff.view(n, k), hi.double() + (w - hi.float()).to(torch.bfloat16).double())
def pack_rcg(w):
    """rcg pack of the router W: _gemv12_fragment_pack of the [hi; lo] row interleave + escape table (col, FP32 delta)."""
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    lh, ch, bh, dh, rh = _prepare_rcg_part(hi)
    ll, cl, bl, dl, rl = _prepare_rcg_part(lo)
    n, k = hi.shape
    low = torch.stack([lh, ll], 1).view(2 * n, k)
    code = torch.stack([ch, cl], 1).view(2 * n, k)
    pk = _gemv12_fragment_pack(low, code, n, k // 128 // RCG_WARPS, _rcg_place, RCG_WARPS, sign7=True)
    rs, cs, ds = [], [], []
    for de in (dh, dl, rh, rl):  # rh / rl: second entries of inexact deltas (empty on a fitting draw)
        ri, ci = (de != 0).nonzero(as_tuple=True)
        rs.append(ri)
        cs.append(ci)
        ds.append(de[ri, ci])
    rs, cs, ds = torch.cat(rs), torch.cat(cs), torch.cat(ds)
    order = torch.argsort(rs, stable=True)
    rs, cs, ds = rs[order], cs[order], ds[order]
    tab, pmax = _gemv12_table(rs, n, cs, ds.view(torch.int32))
    return pk, tab, pmax, bh * 0x0101 + (bl * 0x0101 << 16), cs.unique()
# ==== H2 build: the cgemv_sk2_rk module (cgemv + sk2 + rgemv + rk pieces) and the prepare build pool ====
# The cgemv_sk2_rk module text and the prepare build pool (_prep_prebuild / _prep_submit / _built).
CGEMV_SK2_RK_PRELUDE = r"""
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <stdint.h>


__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

""" + DEVICE_PRMT + r"""
__device__ __forceinline__ uint32_t lop3_sel(uint32_t a, uint32_t b, uint32_t c) {
  // c ? b : a, bitwise
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

// Decode 8 weights: low bytes of weights 0..3 in lw0, 4..7 in lw1, codes in nw
// (low nibble of byte b -> weight b, high nibble -> weight 4+b; code = s<<3 | o).
// Output: 4 bf16x2 registers r[0..3] = (w0,w1) (w2,w3) (w4,w5) (w6,w7).
__device__ __forceinline__ void decode8(uint32_t lw0, uint32_t lw1, uint32_t nw, uint32_t base4, uint32_t* r) {
  uint32_t ha = lop3_sel(nw & 0x07070707u, nw << 4, 0x80808080u) + base4;
  uint32_t hb = lop3_sel((nw >> 4) & 0x07070707u, nw, 0x80808080u) + base4;
  r[0] = prmt(lw0, ha, 0x5140);
  r[1] = prmt(lw0, ha, 0x7362);
  r[2] = prmt(lw1, hb, 0x5140);
  r[3] = prmt(lw1, hb, 0x7362);
}

// ------------------------------------------------------------------ mbarrier / bulk copy helpers
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok != 0;
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  while (!mbar_test(bar, parity)) {}
}
""" + GEMV12_ESC_DELTA + r"""// wait with a suspend-time hint: the warp sleeps in hardware until the phase completes instead of re-polling
__device__ __forceinline__ void mbar_wait_sleep(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(bar), "r"(parity), "r"(0x989680u) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared.b64 st, [%0];\n}\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void named_bar(int id, int n) {
  asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared.b64 st, [%0], %1;\n}\n" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}

#include <cudaTypedefs.h>
#include <cstring>
__device__ __forceinline__ void tma_load_3d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
""" + TMAP_HOST + TMAP_BF16_2D + r"""
// x [M, K] bf16 as 3-D {64 (k in unit), M (token), K/64 (unit)}: one TMA brings `units` tiles of [rows x 128 B]
static CUtensorMap make_map_x3d(const void* ptr, uint64_t m, uint64_t k, uint32_t box_rows, uint32_t units) {
  CUtensorMap mp;
  const cuuint64_t dims[3] = {64, m, k / 64}, strides[2] = {k * 2, 128};
  const cuuint32_t box[3] = {64, box_rows, units};
  const int r = tmap_encode(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, ptr, dims, strides, box);
  TORCH_CHECK(r == 0, "cuTensorMapEncodeTiled (3d) failed: ", r);
  return mp;
}

"""
CGEMV_SK2_RK_SRC = CGEMV_SK2_RK_PRELUDE + SK2_CUDA + RGEMV_CUDA + CGEMV_CUDA + RGEMV_HOST + RK_SRC + RK_HOST
CGEMV_SK2_RK_CPP = r"""#include <torch/extension.h>

void sk2(torch::Tensor Ws, torch::Tensor x, torch::Tensor out, torch::Tensor ptab, int64_t pmax, int64_t base4,
         int64_t M, int64_t N, int64_t K);
void rgemv(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t M);
void cgemv(torch::Tensor L, torch::Tensor C, torch::Tensor x, torch::Tensor etab, int64_t pmax, torch::Tensor out, int64_t base4);
void rk(torch::Tensor Wc, torch::Tensor x, torch::Tensor out, int64_t S, torch::Tensor zc);
"""
def _cgemv_sk2_rk_module(state):
    """The cgemv / sk2 / rgemv / rk module, built once per prepare into state["mod"]["cgemv_sk2_rk"]."""
    if "cgemv_sk2_rk" not in state["mod"]:
        state["mod"]["cgemv_sk2_rk"] = _built(_li_cgemv_sk2_rk)
    return state["mod"]["cgemv_sk2_rk"]
def _li_cgemv_sk2_rk():
    """Compiles the cgemv_sk2_rk module."""
    return load_inline("cgemv_sk2_rk_" + hashlib.sha1((CGEMV_SK2_RK_CPP + CGEMV_SK2_RK_SRC).encode()).hexdigest()[:12], cpp_sources=CGEMV_SK2_RK_CPP, cuda_sources=CGEMV_SK2_RK_SRC, functions=['sk2', 'rgemv', 'cgemv', 'rk'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True, verbose=False)
_PREB = {}
def _built(fn, *args):
    """The module fn(*args) from the prepare pool when it was submitted (_prep_submit), else built now."""
    f = _PREB.pop((fn, repr(args)), None)
    return fn(*args) if f is None else f.result()
def _prep_submit(pool, jobs):
    """Submits module builds to the pool; returns their keys (prepare drops the unused ones)."""
    keys = []
    for fn, *args in jobs:
        keys.append((fn, repr(tuple(args))))
        _PREB[keys[-1]] = pool.submit(fn, *args)
    return keys
def _prep_workers():
    """Build threads: the CPUs this process may use, clamped to 4 .. 16."""
    ncpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
    return max(4, min(16, ncpu))
def _prep_prebuild(weights, pool):
    """Submits the cgemv_sk2_rk, routertail, smallm2, olayer, rq, qkvbig, zx and rkt builds (they compile while prepare runs)."""
    jobs = [(_li_cgemv_sk2_rk,), (_li_rt,)]
    jobs.append((smallm2_build,))
    jobs.append((build_olayer,))
    jobs.append((_li_rq,))
    jobs.append((_li_qkvbig,))
    jobs.append((_li_zx,))
    jobs.append((_li_rkt,))
    return _prep_submit(pool, jobs)
# ==== S1 m256: zx (own BF16 GEMM at qkv_gate m256, x[256, K] W[N, K]^T) ====
# 4 token tiles x (N / 72) column tiles of 64 tokens x 72 W rows, one CTA per tile, the whole K in each CTA (no split, no exchange).
# One producer thread fills a 12-stage TMA ring (x and W k64 boxes, 128B swizzle); 2 consumer warpgroups take alternate stages
# (wgmma m64n72k16); each releases its stage (one thread) as soon as that stage's wgmma retire. At the end each warpgroup finishes
# half the rows: the other warpgroup hands its FP32 partial of those rows over through shared memory as BF16, the owner adds it
# in FP32 and rounds once to BF16.
# CTA b -> token tile b % 4, column tile b / 4: each 16 consecutive CTAs share 4 x tiles and 4 W tiles.
ZX_SRC = MODULE_PRELUDE + r"""
#include <cuda_bf16.h>
#include <stdint.h>
""" + TMAP_HOST + TMAP_BF16_2D + r"""
namespace zxc {
constexpr int NWG = 2, ST = 12, TOK = 64, NW = 72, XB = TOK * 128, WB = NW * 128, SB = XB + WB, NA = NW / 2;
constexpr int TH = 128 * (NWG + 1), SMEM = 1024 + ST * SB + 2 * ST * 8;
}  // namespace zxc
__device__ __forceinline__ void zx_wait(uint32_t b, uint32_t ph) {
  asm volatile("{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W;}" ::"r"(b), "r"(ph) : "memory");
}
// mbarrier wait with a suspend-time hint: the warp sleeps on the barrier instead of spinning
__device__ __forceinline__ void zx_wait_hint(uint32_t b, uint32_t ph) {
  asm volatile("{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2; @!p bra W;}" ::"r"(b), "r"(ph), "r"(0x989680) : "memory");
}

__device__ __forceinline__ void zx_load(uint32_t dst, const CUtensorMap* tm, int k, int row, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               ::"r"(dst), "l"((uint64_t)tm), "r"(k), "r"(row), "r"(bar) : "memory");
}
// K-major 128-byte-swizzled operand: stride 1024 B between 8-row groups; + 2 per 16 k (32 B) inside the swizzle atom
__device__ __forceinline__ uint64_t zx_desc(uint32_t a) { return (uint64_t(0x40000040u) << 32) | (((a & 0x3FFFFu) >> 4) | (1u << 16)); }
__device__ __forceinline__ void zx_mma(float* d, uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,"
               "%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, %36, %37, 1, 1, 1, 0, 0;"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
                 "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]),
                 "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
                 "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
               : "l"(da), "l"(db) : "memory");
}
__device__ __forceinline__ uint32_t zx_pack(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__global__ void __launch_bounds__(zxc::TH, 1) zx_gemm(const __grid_constant__ CUtensorMap tx, const __grid_constant__ CUtensorMap tw,
                                                      __nv_bfloat16* __restrict__ out, int nk, int ldo) {
  using namespace zxc;
  extern __shared__ uint8_t zx_smem[];
  uint32_t base = ((uint32_t)__cvta_generic_to_shared(zx_smem) + 1023u) & ~1023u;
  asm volatile("" : "+r"(base));  // computed once: the k loop keeps it in a register
  const uint32_t full = base + ST * SB, empty = full + ST * 8;
  const int tid = threadIdx.x, wg = __shfl_sync(0xffffffffu, tid >> 7, 0), t = tid & 127, b = blockIdx.x;
  const int n0 = (b >> 2) * NW, tok0 = (b & 3) * TOK;
  if (tid == 128 * NWG) {  // the producer thread fetches both tensor maps while the barriers are set up
    asm volatile("prefetch.tensormap [%0];" ::"l"((uint64_t)&tx) : "memory");
    asm volatile("prefetch.tensormap [%0];" ::"l"((uint64_t)&tw) : "memory");
  }
  if (tid == 0) {
    for (int s = 0; s < ST; ++s) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(full + 8 * s) : "memory");
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(empty + 8 * s) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (wg == NWG) {  // producer: x tokens tok0 .. + 64 and W rows n0 .. + 72, 64 k per stage
    if (t == 0) {
      int s = 0;
      uint32_t ph = 0;
      for (int i = 0; i < nk; ++i) {
        if (i >= ST) zx_wait(empty + 8 * s, ph ^ 1);
        zx_load(base + s * SB + XB, &tw, i * 64, n0, full + 8 * s);
        zx_load(base + s * SB, &tx, i * 64, tok0, full + 8 * s);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(full + 8 * s), "r"(SB) : "memory");
        if (++s == ST) {
          s = 0;
          ph ^= 1;
        }
      }
    }
    return;
  }
  float acc[NA];
#pragma unroll
  for (int v = 0; v < NA; ++v) acc[v] = 0.f;
  int s = wg;
  uint32_t ph = 0;
#pragma unroll 1
  for (int i = wg; i < nk; i += NWG) {  // warpgroup wg consumes k64 stages wg, wg + NWG, ..
    zx_wait_hint(full + 8 * s, ph);
    const uint32_t a = base + s * SB;
    const uint64_t da = zx_desc(a), db = zx_desc(a + XB);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int k = 0; k < 4; ++k) zx_mma(acc, da + 2 * k, db + 2 * k);
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    if (t == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(empty + 8 * s) : "memory");  // its wgmma retired: free
    s += NWG;
    if (s >= ST) {
      s -= ST;
      ph ^= 1;
    }
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  const int w = t >> 5, lane = t & 31;
  asm volatile("bar.sync 1, %0;" ::"n"(128 * NWG) : "memory");  // every consumer warpgroup retired its wgmma: the ring is free
  // split epilogue (2 warpgroups): warpgroup 0 finishes rows 0-31 (its warps 0, 1), warpgroup 1 rows 32-63 (its warps 2, 3); the other
  // two warps of each hand their rows over through shared memory as BF16 (slot t: the two halves never overlap). Every element is
  // the FP32 sum of the owner's partial and the other's BF16-held partial, rounded once to BF16.
  const bool own = (w >> 1) == wg;
  if (!own) {
#pragma unroll
    for (int q = 0; q < NA / 4; ++q)
      asm volatile("st.shared.v2.b32 [%0], {%1, %2};"  // BF16 hand-off
                   ::"r"(base + (q * 128 + t) * 8), "r"(zx_pack(acc[4 * q], acc[4 * q + 1])), "r"(zx_pack(acc[4 * q + 2], acc[4 * q + 3])) : "memory");
  }
  asm volatile("bar.sync 1, %0;" ::"n"(128 * NWG) : "memory");
  if (!own) return;
#pragma unroll
  for (int q = 0; q < NA / 4; ++q) {
    uint32_t u0, u1;
    asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];" : "=r"(u0), "=r"(u1) : "r"(base + (q * 128 + t) * 8) : "memory");
    const float p0 = __uint_as_float(u0 << 16), p1 = __uint_as_float(u0 & 0xffff0000u), p2 = __uint_as_float(u1 << 16), p3 = __uint_as_float(u1 & 0xffff0000u);
    acc[4 * q] += p0;
    acc[4 * q + 1] += p1;
    acc[4 * q + 2] += p2;
    acc[4 * q + 3] += p3;
  }
  // the 4 owner warps (thread t: 0-63 in warpgroup 0, 64-127 in warpgroup 1) stage their BF16 rows, then write 16-byte row chunks
  const uint32_t ob = base + NA * 128 * 4;
  const int r0 = 16 * w + (lane >> 2), cl = 2 * (lane & 3);
#pragma unroll
  for (int i = 0; i < NW / 8; ++i) {
    asm volatile("st.shared.b32 [%0], %1;" ::"r"(ob + (r0 * NW + cl + 8 * i) * 2), "r"(zx_pack(acc[4 * i], acc[4 * i + 1])) : "memory");
    asm volatile("st.shared.b32 [%0], %1;" ::"r"(ob + ((r0 + 8) * NW + cl + 8 * i) * 2), "r"(zx_pack(acc[4 * i + 2], acc[4 * i + 3])) : "memory");
  }
  asm volatile("bar.sync 2, 128;" ::: "memory");
  for (int c = t; c < TOK * (NW / 8); c += 128) {
    const int r = c / (NW / 8), q = c % (NW / 8);
    uint32_t v0, v1, v2, v3;
    asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3) : "r"(ob + (r * NW + 8 * q) * 2) : "memory");
    *reinterpret_cast<uint4*>(out + (size_t)(tok0 + r) * ldo + n0 + 8 * q) = make_uint4(v0, v1, v2, v3);
  }
}
// out[256, n] = x[256, k] W[n, k]^T (BF16, row-major, n % 72 == 0, k % 64 == 0): 0, or the first failing CUDA / encode code
int zx_run(int64_t x, int64_t w, int64_t out, int64_t n, int64_t k, int64_t stream) {
  using namespace zxc;
  CUtensorMap tx, tw;
  int rc = tmap_bf16_2d(&tx, (const void*)x, (uint64_t)k, 256, TOK);
  if (!rc) rc = tmap_bf16_2d(&tw, (const void*)w, (uint64_t)k, (uint64_t)n, NW);
  if (!rc) rc = (int)cudaFuncSetAttribute(zx_gemm, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
  if (rc) return rc;
  zx_gemm<<<dim3((unsigned)(n / NW) * 4), TH, SMEM, (cudaStream_t)stream>>>(tx, tw, (__nv_bfloat16*)out, (int)(k / 64), (int)n);
  return (int)cudaGetLastError();
}
"""
ZX_CPP = r"""#include <pybind11/pybind11.h>
#include <stdint.h>
int zx_run(int64_t x, int64_t w, int64_t out, int64_t n, int64_t k, int64_t stream);
"""
def _li_zx():
    """Compiles the zx module."""
    return load_inline("zx_" + hashlib.sha1((ZX_CPP + ZX_SRC).encode()).hexdigest()[:12], cpp_sources=ZX_CPP, cuda_sources=ZX_SRC, functions=["zx_run"], extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"], no_implicit_headers=True, with_pytorch_error_handling=False)
def launch_zx(x, n, state, w):
    """zx at m256 (arg = W; dispatch fixes m 256 and an aligned x): None when the launch fails."""
    x = x.contiguous()
    out = torch.empty((256, n), device=x.device, dtype=torch.bfloat16)
    rc = state["mod"]["zx"].zx_run(x.data_ptr(), w.data_ptr(), out.data_ptr(), n, w.shape[1], torch.cuda.current_stream().cuda_stream)
    return None if rc else out
def prepare_zx(state):
    """Builds the zx module and runs each zx ROUTES row once at m256 on a random x and on one-hot rows: state["ready"][(row, 256, n)] =
    W where both outputs pass the check and a repeat is bitwise equal."""
    with _route_attempt("zx"):
        state["mod"]["zx"] = _built(_li_zx)
        for row in _rows("zx"):
            w = state[row[0]]
            n = w.shape[0]
            x = torch.randn((256, w.shape[1]), device=w.device).to(torch.bfloat16)
            e = torch.zeros_like(x)
            e[torch.arange(256, device=w.device), torch.randint(0, w.shape[1], (256,), device=w.device)] = 2.0
            ys = [launch_zx(v, n, state, w) for v in (x, e, x)]
            if any(y is None for y in ys):
                print(f"route zx not used: launch failed at {row[0]} m256", file=sys.stderr)
                continue
            if _chk(("zx", row[0], 256), torch.equal(ys[0], ys[2]), [(x, ys[0]), (e, ys[1])], w, row[0]):
                state["ready"][(row, 256, n)] = w
# ==== H4 self-checks ====
# _chk: a route serves a shape only if its own check (`old`: exactness, launch return code, counters back to zero, repeat
# equality where the kernel is deterministic) and the output comparison against x @ W^T both pass.
_CHK_REFS = []
_CHK_W = []
def _chk_ref(x, w, n, layer):
    """Reference rows of x @ w[:n]^T (rounded to BF16, FP32 for the router) as FP32, cached per (x base tensor + version,
    w + version, n, layer): checks of several outputs on one x, and row-prefix views xs[:m] of one xs, share one reference.
    x with at most one nonzero per row: v * w column, one product. Router: FP64. BF16 layers: FP32 GEMM of the BF16 operands."""
    b = x if x._base is None else x._base
    if b.dim() != 2 or x.storage_offset() != b.storage_offset() or x.stride() != b.stride() or x.shape[1:] != b.shape[1:]:
        b = x
    for cb, cv, cw, cwv, cn, cl, ref in _CHK_REFS:
        if cb is b and cv == b._version and cw is w and cwv == w._version and cn == n and cl == layer:
            return ref[: x.shape[0]]
    if int((b != 0).sum(-1).max()) <= 1:
        c = b.abs().argmax(-1)
        ref = b.gather(1, c[:, None]).float() * w[:n, c].float().T
    else:
        dt = torch.float64 if layer == "router" or torch.backends.cuda.matmul.allow_tf32 else torch.float32
        if not (_CHK_W and _CHK_W[0] is w and _CHK_W[1] == (w._version, n, dt)):  # one weight conversion per (w, n), not per check
            _CHK_W[:] = [w, (w._version, n, dt), w[:n].to(dt)]
        ref = b.to(dt) @ _CHK_W[2].T
    ref = ref.to(torch.float32 if layer == "router" else torch.bfloat16).float()
    _CHK_REFS[:] = _CHK_REFS[-7:] + [(b, b._version, w, w._version, n, layer, ref)]
    return ref[: x.shape[0]]
def _chk(route, old, pairs, w, layer, extra=True):
    """A route's own check `old` and its outputs: pairs = [(x, y)], y against x @ w[:n]^T rounded to BF16 (FP32 for the router):
    finite and close to the reference in whole-tensor and per-row relative L2 norm; rows of x with one nonzero entry match it.
    extra: non-numeric conjuncts (launch ran, grid counters). A route that fails either check prints one line naming it."""
    old = bool(old)
    why = "the output"
    tol = 1e-4 if layer == "router" else 1e-2
    off, ea, er, ep = bool(extra) and bool(pairs), 0.0, 0.0, 0.0
    try:
        for x, y in pairs:
            ref = _chk_ref(x, w, _out_rows(layer, x.shape[0], w), layer)
            out = y.float()
            if out.shape != ref.shape or not bool(torch.isfinite(out).all()):
                off, ea = False, float("inf")
                continue
            d = out - ref
            ea = max(ea, _rel_err(out, ref))
            rn = ref.norm(dim=-1)
            er = max(er, float((d.norm(dim=-1) / torch.maximum(rn, (0.1 * rn.mean()).clamp(min=1e-12))).max()))
            p = ((x != 0).sum(-1) == 1).nonzero().flatten()
            if len(p):
                rp = ref[p].double()
                ep = max(ep, float(((out[p].double() - rp).norm(dim=-1) / rp.norm(dim=-1).clamp(min=1e-30)).max()))
        off = off and ea <= tol and er <= 5 * tol and ep <= 1e-3
    except Exception as exc:  # noqa: BLE001
        off, why = False, f"the output ({type(exc).__name__})"
    if not (off and old):
        print(f"route {route} not used: {'its own' if off else why} check failed", file=sys.stderr)
    return off and old
def _out_rows(layer, m, w):
    """Output rows a route computes for layer at m tokens: the unpooler slice at m <= UNPOOLER_SLICE[0], else all of w."""
    return UNPOOLER_SLICE[1] if layer == "unpooler" and m <= UNPOOLER_SLICE[0] else w.shape[0]
def _rel_err(y, ref):
    """Whole-tensor relative L2 error of y against ref (a zero ref norm is clamped at 1e-12)."""
    return float((y - ref).norm() / ref.norm().clamp(min=1e-12))
def _check_route(route, x, y, w, layer, n, tol=5e-3):
    """_chk of one (x, y) pair whose own conjunct is: y has the shape of x @ w[:n]^T (FP32), is finite and within tol of it."""
    y = y.float()
    ref = x.float() @ w[:n].float().t()
    return _chk(route, y.shape == ref.shape and bool(torch.isfinite(y).all()) and _rel_err(y, ref) < tol, [(x, y)], w, layer)
@contextlib.contextmanager
def _route_attempt(route):
    """Runs one route's prepare step: an exception prints one line naming the route (which is then not used) and ends the step."""
    try:
        yield
    except Exception as exc:  # noqa: BLE001
        print(f"route {route} not used: {type(exc).__name__}", file=sys.stderr)
def _check_fallback(route, x, y, w, layer):
    """The prepare check of a route kernel_fn reaches without a check of its own (k1r, hilo, the router's mm + add, torch.mm on the
    transposed copies): True when y passes; a failure prints one line and the shape takes the next route."""
    return _chk(route, True, [(x, y)], w, layer)
def check_round_trip(route, check):
    """check() is True when a weight pack decodes back to the original BF16 bits; otherwise one line names the route that reads it."""
    why = ""
    try:
        same = bool(check())
    except Exception as exc:  # noqa: BLE001
        same, why = False, f" ({type(exc).__name__})"
    if not same:
        print(f"route {route} not used: weight pack round trip failed{why}", file=sys.stderr)
    return same
# ==== Dispatch table (last: it holds the launch functions) ====
# route -> launch(x, n, state, arg): the output, or None when it declines (routes in CAN_DECLINE only). The route's prepare step
# stores arg in state["ready"][(row, m, n)] for each row, m and n it checked; _resolve_routes builds the chains from it.
ROUTE_LAUNCH = {
    "addmm": launch_addmm,
    "cg3": launch_cg3,
    "cgemv": launch_cgemv,
    "cgm1": launch_cgm1,
    "cgm8": launch_cgm8,
    "hilo": launch_hilo,
    "k1r": launch_k1r,
    "libt": launch_libt,
    "lt_band": launch_lt,
    "lt_o128": launch_lt,
    "lt_pin": launch_lt,
    "mm_add": launch_mm_add,
    "olayer": launch_olayer,
    "pkw": launch_pkw,
    "qkvbig": launch_qkvbig,
    "rcg": launch_rcg,
    "rgemv": launch_rgemv,
    "rk": launch_rk,
    "rkt": launch_rkt,
    "routertail": launch_routertail,
    "rq128": launch_rq,
    "rq128_ring4": launch_rq,
    "rqb128": launch_rq,
    "rqb128_ring4": launch_rq,
    "rqb32": launch_rq,
    "rqcl": launch_rq,
    "rqph": launch_rq,
    "sk2": launch_sk2,
    "smallm2": launch_smallm2,
    "wsk": launch_wsk,
    "xa": launch_xa,
    "xa_kc512": launch_xa,
    "xt": launch_xt,
    "zx": launch_zx,
}
