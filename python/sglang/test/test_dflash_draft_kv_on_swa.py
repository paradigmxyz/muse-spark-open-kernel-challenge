"""DFLASH draft KV on the target's SWA slots."""

import unittest
from types import SimpleNamespace as NS
from unittest import mock

import torch

from sglang.srt import runtime_context as rc
from sglang.srt.environ import envs
from sglang.srt.mem_cache import dflash_draft_swa_pool as m
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.common import free_swa_out_of_window_slots
from sglang.srt.mem_cache.memory_pool import KVWriteLoc, MHATokenToKVPool
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

# On a CUDA host the pools' stores run the CUDA kernels (BF16, head dim 128); else the CPU path.
CUDA = torch.cuda.is_available()
DEV, F, D = ("cuda", torch.bfloat16, 128) if CUDA else ("cpu", torch.float32, 8)
SWA, L, B, W = ComponentType.SWA, 2, 7, 15  # layers, block, window_left
KW = dict(page_size=1, device=DEV, enable_memory_saver=False, head_num=1, head_dim=D)


class _H:  # real SWA allocator, window-space draft pool, full-space reference
    def __init__(self):
        t = SWAKVPool(4096, 1024, dtype=F, swa_attention_layer_ids=[0], full_attention_layer_ids=[1], **KW)
        self.al = SWATokenToKVPoolAllocator(4096, 1024, 1, F, DEV, t, need_sort=False)
        kw = {**KW, "v_head_dim": D, "enable_kv_cache_copy": False, "allocation_label": ""}
        self.d = m.DFlashDraftSWAKVPool(4096, 1024, dtype=F, swa_attention_layer_ids=[0, 1],
                                        full_attention_layer_ids=[], token_to_kv_pool_class=MHATokenToKVPool,
                                        full_kv_pool_kwargs=kw, swa_kv_pool_kwargs=kw, **KW)
        self.m = self.al.full_to_swa_index_mapping
        self.d.register_mapping(self.m)
        self.ref, self.r2t, self.r = torch.zeros(L, 2, 4097, 1, D, dtype=F, device=DEV), torch.zeros(8, 8192, dtype=torch.long, device=DEV), {}

    def bufs(self, l):
        return self.d.swa_kv_pool.get_kv_buffer(l)

    def new(self, rid, s, pre=(), prot=0, ev=0):  # the request state the target's eviction rule reads
        e, n = {SWA: ev}, len(pre)
        self.r2t[s, :n] = torch.as_tensor(pre, dtype=torch.long, device=DEV)
        self.r[rid] = {"s": s, "n": n, "kv": NS(holds_kv=True, req_pool_idx=s, cache_protected_len=prot,
                                                swa_dead_lo=lambda ps: prot, get_evicted_seqlen=lambda c: e.get(c, 0),
                                                set_evicted_seqlen=e.__setitem__)}

    def ext(self, rid, n, seed):
        r = self.r[rid]
        self.r2t[r["s"], r["n"]: r["n"] + n] = self.al.alloc(n)
        r["n"] += n
        self.write(rid, r["n"] - n, n, seed)

    def poison(self, swa):
        for l in range(L):
            for b in self.bufs(l):
                b[torch.cat([swa.long(), torch.tensor([0], device=DEV)])] = float("nan")

    def evict(self, rid):  # pre_len = n: the most the rule may free before the next block
        r, before = self.r[rid], self.m.clone()
        free_swa_out_of_window_slots(NS(kv=r["kv"]), r["n"], sliding_window_size=W, page_size=1,
                                     req_to_token_pool=NS(req_to_token=self.r2t), token_to_kv_pool_allocator=self.al)
        self.poison(before[before != self.m])

    def write(self, rid, a, n, seed, pv=False):
        locs, g = self.r2t[self.r[rid]["s"], a: a + n].clone(), torch.Generator().manual_seed(seed)
        for l in range(L):
            k, v = (torch.randn(n, 1, D, generator=g).to(DEV, F) for _ in "kv")
            ly = NS(layer_id=l)
            # what the pools' stores take: contiguous rows of the pool's dtype, long slot ids on its device
            assert k.is_contiguous() and k.dtype == F and locs.dtype == torch.long and locs.device == k.device
            self.ref[l, 0, locs], self.ref[l, 1, locs] = k, v
            if pv:
                self.d.set_kv_buffer_prefix_valid(ly, locs.view(1, -1), torch.tensor([n], dtype=torch.int32, device=DEV), k, v)
            else:
                self.d.set_kv_buffer(ly, KVWriteLoc(locs, physical=True), k, v)

    def ok(self, rid, p, reach=W):  # the draft's reads for a block at p equal the reference bit for bit
        r = self.r[rid]
        locs = self.r2t[r["s"], max(0, p - reach): r["n"]]
        swa = self.m[locs]
        return bool((swa > 0).all()) and all(
            torch.equal(self.ref[l, i, locs], b[swa]) for l in range(L) for i, b in enumerate(self.bufs(l)))

    def turn(self, rid, s, prompt, chunk, seed):
        self.new(rid, s)
        for a in range(0, prompt, chunk):
            self.ext(rid, min(chunk, prompt - a), seed + a)

    def dec(self, rid, steps, seed):
        for i in range(steps):
            r, sd = self.r[rid], seed + 1000 * i
            p, a = r["n"], (1, 7, 3, 4, 2, 6, 5)[i % 7]
            self.ext(rid, B, sd)  # verify block slots and the draft block's own K/V
            assert self.ok(rid, p)
            self.write(rid, p, a, sd + 1, pv=True)
            r["n"], tail = p + a, self.r2t[r["s"], p + a: p + B].clone()
            self.poison(self.m[tail])
            self.al.free(tail)
            self.evict(rid)


def _chunked_then_decode(h):  # then one position further back than the draft reads is freed
    h.turn("a", 0, 101, 24, 1); h.dec("a", 40, 7); h.ext("a", B, 9)
    assert h.r["a"]["kv"].get_evicted_seqlen(SWA) > 100 and not h.ok("a", h.r["a"]["n"] - B, W + 1)


def _boundary_in_window_and_short(h):  # a chunk boundary 7 back; a request shorter than the window
    h.turn("a", 0, 37, 30, 2); h.dec("a", 10, 3); h.turn("b", 1, 5, 64, 4); h.dec("b", 5, 5)


def _interleaved(h):
    h.turn("a", 0, 60, 17, 10); h.turn("b", 1, 45, 19, 11)
    for i in range(12):
        h.dec("a", 1, 100 + i); h.dec("b", 1, 200 + i)


def _prefix_hit(h):  # the cached turn keeps its trailing window of SWA
    h.turn("a", 0, 80, 32, 20); h.dec("a", 9, 21); n = h.r["a"]["n"]
    h.new("a2", 2, h.r2t[0, :n].clone(), n, h.r["a"]["kv"].get_evicted_seqlen(SWA)); h.ext("a2", 23, 22)
    h.dec("a2", 8, 23)


def _reload(h):  # back up the window by SWA slot, drop, poison, reload elsewhere
    h.turn("a", 0, 70, 32, 30); h.dec("a", 4, 31); n = h.r["a"]["n"]
    win = h.r2t[0, n - W: n].clone(); old = h.m[win].clone()
    host = [[b[old].clone() for b in h.bufs(l)] for l in range(L)]
    h.al.free_swa(win); h.poison(old); new = h.al.swa_attn_allocator.alloc(W)
    h.al.set_full_to_swa_mapping(win, new)
    for l in range(L):
        for b, saved in zip(h.bufs(l), host[l]):
            b[new] = saved
    h.dec("a", 6, 32)


def _reuse(reach):  # freed slots taken at once by another request with plausible values
    h, bad = _H(), False
    h.new("a", 0); h.ext("a", 40, 1); h.new("b", 1)
    for i in range(30):
        p = h.r["a"]["n"]; h.evict("a"); free = h.al.swa_attn_allocator.available_size() - 2 * B
        if free > 0:
            h.ext("b", free, 100 + i)
        bad |= not h.ok("a", p, reach); h.al.free(h.r2t[1, : h.r["b"]["n"]].clone()); h.r["b"]["n"] = 0
        h.ext("a", (3, 1, 7, 2, 5)[i % 5], 200 + i)
    return bad


class TestDraftWindowPool(unittest.TestCase):
    def test_scenarios(self):
        for f in (_chunked_then_decode, _boundary_in_window_and_short, _interleaved, _prefix_hit, _reload):
            with self.subTest(f.__name__):
                f(_H())

    def test_reuse_by_another_request(self):
        self.assertFalse(_reuse(W))
        self.assertTrue(_reuse(W + 1))  # negative control


_f = dict.fromkeys
_ON = dict(  # the proven configuration
    spec=dict(speculative_algorithm="DFLASH", speculative_draft_attention_backend="fa4",
              **_f(["speculative_draft_window_size", "speculative_draft_kv_cache_dtype"])),
    model=dict(kv_cache_dtype="fp8_e4m3"), disagg=dict(disaggregation_mode="null"),
    memory=_f(["enable_unified_memory", "enable_hisparse", "disable_radix_cache", "enable_page_major_kv_layout"], False),
    schedule=dict(prefill_only_disable_kv_cache=False),
    parallel=dict(attn_dcp_size=1, attn_cp_size=1, pp_size=1, attn_tp_size=8, tp_rank=0,
                  **_f(["attn_dp_enabled", "enable_kv_cache_sharding"], False)),
    target=dict(is_hybrid_swa=True, full_attention_layer_ids=[1, 5]),
    args=dict(target_sliding_window_size=2047, draft_attn_tp_size=8, target_kv_dtype=torch.float8_e4m3fn,
              draft_kv_dtype=torch.bfloat16, page_size=1),
    draft=dict(layer_types=["sliding_attention"] * 5, sliding_window=2048),
)
_DECLINE = [(k, f, v) for k, kv in dict(  # one row per decline reason
    disagg=[("disaggregation_mode", "decode")], model=[("kv_cache_dtype", "mxfp8")],
    memory=[(f, True) for f in ("enable_unified_memory", "disable_radix_cache", "enable_page_major_kv_layout",
                                "enable_hisparse", "enable_unified_cache_external_linker")]
    + [("hicache_storage_backend", "file")],
    parallel=[("enable_kv_cache_sharding", True), ("pp_size", 2), ("attn_dp_enabled", True), ("attn_dcp_size", 2)],
    spec=[("speculative_draft_kv_cache_dtype", "fp8_e4m3"), ("speculative_draft_window_size", 512),
          ("speculative_algorithm", "DSPARK")],
    args=[("draft_attn_tp_size", 4), ("target_sliding_window_size", 1023), ("target_kv_dtype", torch.uint8),
          ("target_kv_dtype", None), ("draft_kv_dtype", torch.float8_e4m3fn), ("page_size", 64)],
    target=[("is_hybrid_swa", False), ("full_attention_layer_ids", []), ("is_hybrid_swa_compress", True)],
    draft=[("layer_types", ["sliding_attention", "full_attention"]), ("sliding_window", None)],
    cuda=[(None, False)],
).items() for f, v in kv]


def _ctx(c):
    return mock.patch.multiple(rc, **{"get_" + k: mock.Mock(return_value=NS(**c[k])) for k in list(c)[:6]})


def _reason(row=(None,), switch=True):
    c = {k: dict(v) for k, v in _ON.items()}
    if row[0] not in (None, "cuda"):
        c[row[0]][row[1]] = row[2]
    with _ctx(c), mock.patch.object(m, "_on_cuda", return_value=row[0] != "cuda"), \
            envs.SGLANG_DFLASH_DRAFT_KV_ON_SWA.override(switch):
        return m.decline_reason(target_model_config=NS(**c["target"]), draft_model_config=NS(hf_config=c["draft"]),
                                **c["args"])


class TestGuardAndPricing(unittest.TestCase):
    def test_guard_table(self):
        self.assertIsNone(_reason())
        self.assertIsNotNone(_reason(switch=False))
        for row in _DECLINE:
            with self.subTest(row=row[:2]):
                self.assertIsNotNone(_reason(row))

    def test_fa4_draft_resolves_to_bf16_under_an_fp8_target(self):
        with _ctx(_ON):
            self.assertEqual(m.resolve_draft_kv_dtype(NS(dtype=torch.bfloat16)), torch.bfloat16)

    def test_draft_priced_per_swa_token(self):
        from sglang.srt.model_executor.pool_configurator import HybridSWAPoolConfigurator as C

        c = C.__new__(C)
        c.__dict__.update(_full_layers_num=16, _swa_layers_num=46, _full_per_token=256, _swa_per_token=256,
                          _swa_full_tokens_ratio=0.2, _draft_cell_size=2560,
                          **_f(["_draft_full_layers_num", "_draft_swa_layers_num", "_draft_swa_full_layers_num"], 0),
                          **_f(["_fused_full_entry", "_fused_swa_entry"]))
        for on, want in ((False, 4096 + 0.2 * 11776 + 2560), (True, 4096 + 0.2 * (11776 + 2560))):
            c._draft_cell_on_swa = on
            c._recompute_cell_size()
            self.assertAlmostEqual(c._cell_size, want)
