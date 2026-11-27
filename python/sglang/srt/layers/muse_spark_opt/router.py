import types
import weakref
import torch
import triton
import triton.language as tl
from sglang.srt.layers.muse_spark_opt.component import Component, check_close, run_in_cuda_graph
try:
    from triton.language.extra import libdevice
except ImportError:
    from triton.language.extra.cuda import libdevice
ENABLED = True
POOL_ROUTE_ENABLED = True
_HIDDEN, _EXPERTS, _POOLED = 8192, 256, 4096
_POOL_ROUTE_MIN_TOKENS, _POOL_ROUTE_MAX_TOKENS = 64, 1024
_POOL_ROUTE_SELF_TEST_TOKENS = (65, 128, 256, 753, 1024)
_SMALL_MAX_TOKENS = 8
_SELF_TEST_SMALL = (1, 2, 5, 8)
_SELF_TEST_TOKENS = (9, 16, 32, 64, 128, 256, 2048)
_TOLERANCE = 2e-5
_state = weakref.WeakKeyDictionary()
def _ready(gate, pooler=None) -> tuple:
    entry = _state.get(gate)
    weight_t = entry[2] if entry is not None else None
    if weight_t is None or gate.weight.data.data_ptr() != weight_t.data_ptr():
        weight_t = gate.weight.data.t().contiguous()
        gate.weight.data = weight_t.t()
        entry = None
    gate._build_split2()
    stale = entry is None or entry[0] != gate._split2_key
    if pooler is not None and not stale and (entry[3] is None or entry[3].data_ptr() != pooler.weight.data_ptr()):
        stale = True
    if stale:
        n = gate._split2_hi.shape[1]
        rows = (gate._split2_hi.t(), gate._split2_lo.t())
        if pooler is not None:
            rows = (pooler.weight.data,) + rows
        stack = torch.cat(rows, dim=0).contiguous()
        hilo = stack[-2 * n:]
        gate._split2_hi, gate._split2_lo = hilo[:n].t(), hilo[n:].t()
        pooled = None
        if pooler is not None:
            pooler.weight.data = stack[: -2 * n]
            pooled = pooler.weight.data
        entry = (gate._split2_key, hilo, weight_t, pooled, stack)
        _state[gate] = entry
    return entry
def _mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.mm(a, b, out_dtype=torch.float32)
def split2_logits(gate, hidden_states: torch.Tensor) -> torch.Tensor:
    x = hidden_states.to(torch.bfloat16)
    hilo = _ready(gate)[1]
    n = hilo.shape[0] // 2
    both = _mm(x, hilo.t())
    return both[:, :n] + both[:, n:]
def small_logits(gate, router_input: torch.Tensor) -> torch.Tensor:
    from sglang.kernels.ops.gemm.muse_spark_router_gemm import router_gemm, router_gemm_supported
    weight_t = _ready(gate)[2]
    if router_gemm_supported(router_input, weight_t):
        return router_gemm(router_input, weight_t)
    return gate(router_input)
def _router_logits(gate, hidden_states: torch.Tensor, router_input, use_split2: bool) -> torch.Tensor:
    return split2_logits(gate, hidden_states) if use_split2 else small_logits(gate, router_input)
def stock_router_logits(gate, hidden_states: torch.Tensor, router_input, use_split2: bool) -> torch.Tensor:
    return gate.forward_split2(hidden_states) if use_split2 else gate(router_input)
def _build():
    return _router_logits
def _self_test(run, **_) -> None:
    from sglang.srt.models.muse_spark import MuseSpark1xRouter
    device = torch.device("cuda", torch.cuda.current_device())
    gate = MuseSpark1xRouter(_HIDDEN, _EXPERTS, torch.float32).to(device)
    with torch.no_grad():
        gate.weight.copy_(torch.randn(_EXPERTS, _HIDDEN, device=device) * 0.02)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        for tokens in _SELF_TEST_SMALL:
            x = torch.randn(tokens, _HIDDEN, dtype=torch.bfloat16, device=device).float()
            what = f"router T={tokens}"
            want = gate(x)
            check_close(run(gate, None, x, False), want, tol=_TOLERANCE, what=what)
            check_close(run_in_cuda_graph(lambda: run(gate, None, x, False)), want, tol=_TOLERANCE, what=what + " in a CUDA graph")
        for tokens in _SELF_TEST_TOKENS:
            x = torch.randn(tokens, _HIDDEN, dtype=torch.bfloat16, device=device)
            what = f"router T={tokens}"
            want = gate.forward_split2(x)
            check_close(run(gate, x, None, True), want, tol=_TOLERANCE, what=what)
            check_close(run_in_cuda_graph(lambda: run(gate, x, None, True)), want, tol=_TOLERANCE, what=what + " in a CUDA graph")
    finally:
        torch.set_float32_matmul_precision(previous)
COMPONENT = Component(name="router", enabled=ENABLED, build=_build, self_test=_self_test, rank_local_fallback=False)
def router_logits(gate, hidden_states: torch.Tensor, router_input, use_split2: bool) -> torch.Tensor:
    return COMPONENT.call(stock_router_logits, gate, hidden_states, router_input, use_split2)
@triton.jit
def _pool_route_kernel(y_ptr, w_ptr, xn_ptr, lg_ptr, eps, H: tl.constexpr, NE: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    ld: tl.constexpr = H + 2 * NE
    offs = tl.arange(0, H)
    x = tl.load(y_ptr + t * ld + offs).to(tl.bfloat16).to(tl.float32)
    ms = tl.sum(x * x, 0) / H
    n = x * libdevice.rsqrt(ms + eps)
    w = tl.load(w_ptr + offs).to(tl.float32)
    tl.store(xn_ptr + t * H + offs, (n * w).to(tl.bfloat16))
    e = tl.arange(0, NE)
    tl.store(lg_ptr + t * NE + e, tl.load(y_ptr + t * ld + H + e) + tl.load(y_ptr + t * ld + H + NE + e))
def _pool_route(moe, hidden_states: torch.Tensor, fuse: bool):
    pooler, norm, gate = moe.pre_expert_proj, moe.pre_expert_norm, moe.gate
    entry = _state.get(gate) if torch.cuda.is_current_stream_capturing() else _ready(gate, pooler)
    tokens = hidden_states.shape[0]
    if not fuse or entry is None or entry[3] is None or entry[3].data_ptr() != pooler.weight.data_ptr() or not _POOL_ROUTE_MIN_TOKENS < tokens <= _POOL_ROUTE_MAX_TOKENS:
        return None
    w = norm._get_effective_weight()
    if not (
        hidden_states.dtype == torch.bfloat16
        and hidden_states.dim() == 2
        and hidden_states.is_contiguous()
        and w is not None
        and w.dtype == torch.bfloat16
        and w.shape == (_POOLED,)
        and w.is_contiguous()
        and entry[4].shape == (_POOLED + 2 * _EXPERTS, _HIDDEN)
    ):
        return None
    y = torch.mm(hidden_states, entry[4].t(), out_dtype=torch.float32)
    xn = torch.empty((tokens, _POOLED), dtype=torch.bfloat16, device=y.device)
    logits = torch.empty((tokens, _EXPERTS), dtype=torch.float32, device=y.device)
    _pool_route_kernel[(tokens,)](y, w, xn, logits, norm.eps, H=_POOLED, NE=_EXPERTS, num_warps=8)
    return xn, logits
def _no_fusion(moe, hidden_states: torch.Tensor, fuse: bool):
    return None
def _pool_route_self_test(run, **_) -> None:
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNorm
    from sglang.srt.models.muse_spark import MuseSpark1xRouter
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device)
    gen.manual_seed(13)
    gate = MuseSpark1xRouter(_HIDDEN, _EXPERTS, torch.float32).to(device)
    pooler = torch.nn.Linear(_HIDDEN, _POOLED, bias=False).to(device=device, dtype=torch.bfloat16)
    norm = MuseSpark1xRMSNorm(_POOLED, eps=1e-5, has_weight=True, zero_centered_gamma=True, residual_id=2).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        gate.weight.copy_(torch.randn(_EXPERTS, _HIDDEN, generator=gen, device=device) * 0.02)
        pooler.weight.copy_((torch.randn(_POOLED, _HIDDEN, generator=gen, device=device) / _HIDDEN**0.5).to(torch.bfloat16))
        norm.weight.copy_(torch.randn(_POOLED, generator=gen, device=device) * 0.1)
    pooler.weight.requires_grad_(False)
    norm.precompute_effective_weight()
    moe = types.SimpleNamespace(pre_expert_proj=pooler, pre_expert_norm=norm, gate=gate)
    for tokens in _POOL_ROUTE_SELF_TEST_TOKENS:
        x = torch.randn(tokens, _HIDDEN, generator=gen, device=device).to(torch.bfloat16)
        what = f"pool_route T={tokens}"
        want_x = norm(torch.nn.functional.linear(x, pooler.weight))
        want_l = gate.forward_split2(x)
        got = run(moe, x, True)
        if got is None:
            raise AssertionError(f"{what}: declined")
        check_close(got[0], want_x, tol=1e-3, what=what + " expert input")
        worst = (got[0].float() - want_x.float()).abs().max().item()
        if not worst <= want_x.float().abs().max().item() * 2.0**-6:
            raise AssertionError(f"{what}: largest difference {worst:.3e} is more than a few ulps")
        check_close(got[1], want_l, tol=_TOLERANCE, what=what + " logits")
        replay = run_in_cuda_graph(lambda: run(moe, x, True))
        check_close(replay[0], got[0], tol=0.0, what=what + " in a CUDA graph")
        check_close(replay[1], got[1], tol=0.0, what=what + " logits in a CUDA graph")
    for tokens in (_POOL_ROUTE_MIN_TOKENS, _POOL_ROUTE_MAX_TOKENS + 1):
        if run(moe, torch.randn(tokens, _HIDDEN, device=device).to(torch.bfloat16), True) is not None:
            raise AssertionError(f"pool_route T={tokens}: not declined")
    if run(moe, torch.randn(128, _HIDDEN, device=device).to(torch.bfloat16), False) is not None:
        raise AssertionError("pool_route fuse=False: not declined")
POOL_ROUTE = Component(
    name="pool_route", enabled=POOL_ROUTE_ENABLED, build=lambda: _pool_route, self_test=_pool_route_self_test, rank_local_fallback=False
)
def pool_route(moe, hidden_states: torch.Tensor, *, fuse: bool):
    return POOL_ROUTE.call(_no_fusion, moe, hidden_states, fuse)
