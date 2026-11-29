"""The decode expert kernel's serving seam: the switch, the per-call predicate, the contract into the
finalize, and the load-time refusals, against a stand-in for the kernel's module (CPU)."""

import sys
import types

import pytest
import torch
from torch import nn

from sglang.srt.layers.muse_spark import muse_spark_fp4_moe as fp4_moe
from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts

MOD = "sglang.kernels.ops.moe.muse_decode_experts"
H, TOP_K = 64, 8


def _fake_module(supported=True, warm_error=None, layer_ok=True):
    m = types.ModuleType(MOD)
    m.MIN_TOKENS, m.MAX_TOKENS = 8, 32
    m.calls = []
    m.prepare_layer = lambda **kw: m.calls.append(("prepare_layer", kw)) or layer_ok
    m.decode_experts_supported = lambda **kw: m.calls.append(("supported", kw["num_tokens"])) or (
        supported(kw["num_tokens"]) if callable(supported) else supported
    )

    def warm(token_counts, **kw):
        m.calls.append(("warm", list(token_counts)))
        if warm_error is not None:
            raise warm_error

    m.warm = warm

    def outputs(**kw):
        m.calls.append(("outputs", kw))
        t = kw["hidden_states"].shape[0]
        out = torch.full((t, TOP_K, H), float("nan"), dtype=torch.bfloat16)
        local = torch.where(kw["topk_ids"] % 2 == 0, kw["topk_ids"] // 2, -1).to(torch.int32)
        out[local >= 0] = 1.0
        return out, local

    m.decode_expert_outputs = outputs
    return m


def _experts(module=None):
    e = MuseSpark1xFp4Experts.__new__(MuseSpark1xFp4Experts)
    nn.Module.__init__(e)
    e.top_k, e.hidden_size, e.global_num_experts, e.num_local_experts = TOP_K, H, 16, 8
    e.intermediate_size_per_partition = 32
    e._expert_map = None
    for name in ("w13_weight", "w13_weight_scale", "w13_weight_scale_2", "w2_weight", "w2_weight_scale", "w2_weight_scale_2"):
        setattr(e, name, torch.zeros(1))
    if module is not None:
        e._decode_experts = module
    return e


def _forward(monkeypatch, e, rows, *, dtype=torch.bfloat16, contiguous=True, top_k=TOP_K):
    seen = {}

    def stock(x, scores, ids):
        seen["stock"] = True
        return torch.zeros(x.shape[0], ids.shape[1], H, dtype=torch.bfloat16), ids.to(torch.int32)

    def finalize(outputs, scores, *, slot_expert_ids, **kw):
        seen["final"] = (outputs, slot_expert_ids)
        return torch.zeros(outputs.shape[0], H)

    monkeypatch.setattr(e, "_marlin_expert_outputs", stock, raising=False)
    monkeypatch.setattr(fp4_moe, "fused_post_expert_norm_weighted_sum", finalize)
    norm = nn.Identity()
    e._post_expert_norm, e._post_expert_norm_weight = norm, torch.ones(H)
    e._post_expert_norm_eps, e._post_expert_norm_weight_first = 1e-6, False
    x = torch.zeros(rows, H * (1 if contiguous else 2), dtype=dtype)[:, :H]
    ids = torch.randint(0, 16, (rows, top_k), dtype=torch.int32)
    e._forward_marlin(x, torch.rand(rows, top_k), ids, norm)
    return seen, ids


def test_switch_defaults_on(monkeypatch):
    # With the env unset the switch reads on, so the kernel runs without any flag.
    monkeypatch.delenv("SGLANG_ENABLE_MUSE_SPARK_DECODE_EXPERTS", raising=False)
    from sglang.srt.environ import envs

    assert envs.SGLANG_ENABLE_MUSE_SPARK_DECODE_EXPERTS.get() is True


def test_switch_off_is_stock_and_never_imports(monkeypatch):
    monkeypatch.setenv("SGLANG_ENABLE_MUSE_SPARK_DECODE_EXPERTS", "0")
    monkeypatch.delitem(sys.modules, MOD, raising=False)
    e = _experts()
    fp4_moe.prepare_decode_experts(e)
    assert e._decode_experts is None and MOD not in sys.modules
    seen, _ = _forward(monkeypatch, e, 8)
    assert seen.get("stock")


@pytest.mark.parametrize("rows, want", [(7, False), (8, True), (32, True), (33, False), (256, False)])
def test_row_edges(monkeypatch, rows, want):
    m = _fake_module()
    seen, _ = _forward(monkeypatch, _experts(m), rows)
    assert ("outputs" in [c[0] for c in m.calls]) is want and bool(seen.get("stock")) is not want


@pytest.mark.parametrize(
    "kw", [dict(dtype=torch.float16), dict(contiguous=False), dict(top_k=4)]
)
def test_refusals_go_to_stock(monkeypatch, kw):
    m = _fake_module()
    seen, _ = _forward(monkeypatch, _experts(m), 8, **kw)
    assert seen.get("stock") and "outputs" not in [c[0] for c in m.calls]


def test_compiling_goes_to_stock(monkeypatch):
    m = _fake_module()
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    seen, _ = _forward(monkeypatch, _experts(m), 8)
    assert seen.get("stock")


def test_module_refusing_a_row_count_goes_to_stock(monkeypatch):
    m = _fake_module(supported=lambda t: t <= 16)
    seen, _ = _forward(monkeypatch, _experts(m), 24)
    assert seen.get("stock") and ("supported", 24) in m.calls


def test_bounds_come_from_the_module(monkeypatch):
    m = _fake_module()
    m.MIN_TOKENS, m.MAX_TOKENS = 16, 16
    for rows, want in ((8, False), (16, True), (24, False)):
        m.calls.clear()
        _forward(monkeypatch, _experts(m), rows)
        assert ("outputs" in [c[0] for c in m.calls]) is want, rows


def test_contract_into_the_finalize(monkeypatch):
    # The kernel's outputs and local ids reach the finalize unchanged, -1 slots included.
    m = _fake_module()
    seen, ids = _forward(monkeypatch, _experts(m), 16)
    call = next(c[1] for c in m.calls if c[0] == "outputs")
    assert call["topk_ids"] is ids and call["num_local_experts"] == 8 and call["intermediate_size"] == 32
    outputs, local = seen["final"]
    assert torch.equal(local, torch.where(ids % 2 == 0, ids // 2, -1).to(torch.int32))
    assert bool(torch.isnan(outputs[local < 0].float()).all()) and bool((outputs[local >= 0] == 1).all())


VOTES = []


def _admit(monkeypatch, module, *, env="1", cuda=True, cap=(9, 0), peer_ok=True):
    monkeypatch.setenv("SGLANG_ENABLE_MUSE_SPARK_DECODE_EXPERTS", env)
    monkeypatch.setattr(fp4_moe, "is_cuda", lambda: cuda)
    monkeypatch.setattr(fp4_moe, "get_device_capability", lambda *a: cap)
    monkeypatch.setattr(fp4_moe, "_decode_experts_warned", False)
    VOTES.clear()

    def all_reduce(flag, op=None, group=None):
        assert flag.device.type == "cpu"
        VOTES.append(int(flag.item()))
        if not peer_ok:
            flag.zero_()

    import torch.distributed as dist

    import sglang.srt.runtime_context as rc

    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    monkeypatch.setattr(rc, "get_parallel", lambda: types.SimpleNamespace(tp_group=types.SimpleNamespace(cpu_group=None)))
    if module is None:
        monkeypatch.setitem(sys.modules, MOD, None)  # import fails
    else:
        monkeypatch.setitem(sys.modules, MOD, module)
    e = _experts()
    with torch.device("meta"):  # the loader may build the model under a device context
        fp4_moe.prepare_decode_experts(e)
    return e


def test_admitted_after_warm_and_the_layer_check(monkeypatch):
    m = _fake_module()
    e = _admit(monkeypatch, m)
    names = [c[0] for c in m.calls]
    warm = next(c[1] for c in m.calls if c[0] == "warm")
    layer = next(c[1] for c in m.calls if c[0] == "prepare_layer")
    assert e._decode_experts is m and warm == list(range(8, 33)) and VOTES == [1]
    assert names.index("warm") < names.index("prepare_layer")
    assert layer["w13"] is e.w13_weight and layer["num_local_experts"] == 8 and layer["intermediate_size"] == 32


@pytest.mark.parametrize(
    "kw",
    [
        dict(env="0"),
        dict(cuda=False),
        dict(cap=(10, 0)),
        dict(module=None),
        dict(module="refuses"),
        dict(module="warm fails"),
        dict(module="layer check fails"),
    ],
)
def test_load_refusals(monkeypatch, kw):
    module = kw.pop("module", "ok")
    local = module
    module = {"ok": _fake_module(), "refuses": _fake_module(supported=False), "warm fails": _fake_module(warm_error=RuntimeError("nvcc")), "layer check fails": _fake_module(layer_ok=False), None: None}[module]
    e = _admit(monkeypatch, module, **kw)
    assert e._decode_experts is None
    # A local failure still votes (no), so the other ranks are not left waiting; a switch or arch
    # refusal is the same on every rank and skips the vote everywhere.
    assert VOTES == ([] if kw else [0]), (local, kw, VOTES)


def test_a_peer_no_keeps_marlin_here(monkeypatch):
    e = _admit(monkeypatch, _fake_module(), peer_ok=False)
    assert e._decode_experts is None and VOTES == [1]
