# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Megatron-style LayerNorm sequence parallelism (SP, arXiv:2205.05198).

Under pure tensor parallelism the row-parallel ``all_reduce`` is algebraically a
``reduce_scatter`` (g-bar) followed by an ``all_gather`` (g). Splitting it that
way lets the LayerNorm / residual regions run on sequence-sharded activations --
each rank holds 1/tp of the tokens -- which cuts the transient activation memory
of long-context prefill with no extra communication volume (all_reduce and
reduce_scatter+all_gather move the same bytes).

Everything SP lives here so the feature stays decoupled from model code and from
``dp_attention.py``:

  - which models opt in (the Qwen3-dense allowlist) and config validation,
  - the per-forward ``sp_active`` flag (a ForwardFlags bool) read at depth by the
    participant linears and the layer-boundary batch selector,
  - the entry-scatter / exit-gather collectives, and
  - the fused matmul + collective fast-paths for the participant linears.

SP runs for prefill (EXTEND) only and is off by default; with the flag off,
nothing in this module executes.
"""

from __future__ import annotations

from typing import Optional

import torch

import sglang.srt.runtime_context as _rc
from sglang.srt.runtime_context import get_flags, get_forward, get_parallel
from sglang.srt.utils.common import ceil_align, ceil_div

# Architectures whose decoder layers route attention/MLP through
# layer boundaries with the standard participant linears, and for which SP
# has been validated. Other models reject --enable-layernorm-sp at construction.
# The mechanism is generic; extend the allowlist as families are validated.
MUSE_SP_ARCHITECTURES = frozenset({"MuseSparkForConditionalGeneration"})
SP_SUPPORTED_ARCHITECTURES = MUSE_SP_ARCHITECTURES | frozenset({"Qwen3ForCausalLM"})


def is_muse_spark_architecture(architecture: Optional[str]) -> bool:
    return architecture in MUSE_SP_ARCHITECTURES


def initialize_layernorm_sp(*, model_config) -> None:
    """Materialize ``flags.sp.enabled``; runs once per worker after distributed
    setup, alongside ``initialize_dp_attention``."""
    architectures = model_config.hf_config.architectures
    get_flags().sp.enabled = bool(
        get_parallel().enable_layernorm_sp
        and architectures
        and architectures[0] in SP_SUPPORTED_ARCHITECTURES
    )
    # fmt: off
    from sglang.srt.environ import envs
    f, p = get_flags().sp, get_parallel()
    f.gather_exchange, f.min_tokens = False, 0
    if (not f.enabled and is_muse_spark_architecture(architectures[0] if architectures else None) and _rc.get_platform().is_sm90
            and model_config.quantization == "modelopt_fp4" and (p.tp_size, p.moe_ep_size) in ((4, 4), (8, 8)) and (p.pp_size, p.attn_dp_size, p.attn_cp_size) == (1, 1, 1)):
        f.enabled, f.gather_exchange, f.min_tokens = True, True, envs.SGLANG_MUSE_SPARK_PREFILL_SP_MIN_TOKENS.get()
    # fmt: on


def uses_gather_exchange():
    return get_flags().sp.gather_exchange


def layernorm_sp_enabled() -> bool:
    return get_flags().sp.enabled


def runs_sp(forward_mode, num_tokens=None) -> bool:
    """Whether this forward runs SP: an enabled model, prefill only.

    Code outside the CUDA-graph-captured region must use this and not
    ``get_forward().sp_active``: Python writes made inside that region do not
    re-execute on graph replay, so the flag is stale there.
    """
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    return layernorm_sp_enabled() and forward_mode == ForwardMode.EXTEND and (num_tokens is None or num_tokens >= get_flags().sp.min_tokens)  # fmt: skip


class _SPForwardState:
    """Real (unpadded) token count of the current SP forward.

    An instance attribute, not a ForwardFlags int slot: this is read inside
    torch.compile-traced linear code, where dynamo gives an attribute-source int
    automatic-dynamic, while a dict-slot int recompiles per sequence length.
    """

    num_tokens: int = 0
    micro_batch_rows: int = 0
    pruned: bool = False


_sp_state = _SPForwardState()


def set_sp_num_tokens(num_tokens: int) -> None:
    _sp_state.num_tokens = num_tokens
    _sp_state.pruned = False


def sp_num_tokens() -> int:
    return _sp_state.num_tokens


# --- entry scatter / exit gather (once per forward, at the boundary) ----------
def sp_entry_scatter(hidden_states: torch.Tensor) -> torch.Tensor:
    """Shard the replicated ``[M, h]`` hidden states along the token dim.

    Pads M up to a multiple of tp_size; the padding rows are dropped by the exit
    gather. The input is replicated across the TP group, so this is a local slice.
    """
    num_tokens = hidden_states.shape[0]
    set_sp_num_tokens(num_tokens)
    _sp_state.micro_batch_rows = 0
    tp_group = get_parallel().tp_group
    tp_size = tp_group.world_size
    if tp_size == 1:
        return hidden_states
    padded = ceil_align(num_tokens, tp_size)
    if padded != num_tokens:
        hidden_states = torch.nn.functional.pad(
            hidden_states, (0, 0, 0, padded - num_tokens)
        )
    return hidden_states.tensor_split(tp_size)[tp_group.rank_in_group].contiguous()


def sp_exit_gather(hidden_states: torch.Tensor, num_tokens: int) -> torch.Tensor:
    """g: all-gather the per-rank shards back to the full sequence along dim 0,
    then narrow to ``num_tokens`` (dropping the entry-scatter padding)."""
    tp_group = get_parallel().tp_group
    tp_size = tp_group.world_size
    if tp_size == 1:
        return hidden_states[:num_tokens]
    hidden_states = hidden_states.contiguous()
    output = hidden_states.new_empty(
        (hidden_states.shape[0] * tp_size, *hidden_states.shape[1:])
    )
    tp_group.all_gather_into_tensor(output, hidden_states)
    rows = _sp_state.micro_batch_rows
    if rows and num_tokens == _sp_state.num_tokens:
        output = output.view(tp_size, 2, rows, -1).transpose(0, 1).reshape(output.shape)
    return output[:num_tokens]


# fmt: off
_pad = torch.nn.functional.pad
def micro_batch_entry_scatter(hs, rows):
    set_sp_num_tokens(hs.shape[0])
    _sp_state.micro_batch_rows, tg = rows, get_parallel().tp_group
    return _pad(hs, (0, 0, 0, 2 * tg.world_size * rows - hs.shape[0])).view(2, tg.world_size, rows, -1)[:, tg.rank_in_group].contiguous()
def sp_embed_reduce_scatter(emb, ids, rows=0):
    n, tg = ids.shape[0], get_parallel().tp_group
    w, pr = tg.world_size, 2 * rows if rows else ceil_div(n, tg.world_size)
    ids = _pad(ids, (0, w * pr - n), value=-1)
    p = emb._embed_local_shard(ids.view(2, w, rows).transpose(0, 1).reshape(-1) if rows else ids)
    tg.reduce_scatter_tensor(sh := p.new_empty((pr, p.shape[1])), p)
    set_sp_num_tokens(n)
    _sp_state.micro_batch_rows = rows
    return sh
def _take(x, idx):
    if isinstance(x, list): return [_take(t, idx) for t in x]
    if not (k := idx.numel()): return x[:0]
    lo = int(idx[0])
    return x[lo : lo + k] if k == 1 or (int(idx[-1]) - lo + 1 == k and (idx[1:] - idx[:-1] == 1).all()) else x[idx.to(x.device, non_blocking=True)]
def _cat2(a, b): return [_cat2(x, y) for x, y in zip(a, b)] if isinstance(a, list) else (b if not a.shape[0] else a if not b.shape[0] else torch.cat((a, b)))
def sp_gather_rows(local, g, n, fn=None):
    tg, g = get_parallel().tp_group, g.to(dtype=torch.int64, device="cpu")
    w, rk, rows = tg.world_size, tg.rank_in_group, _sp_state.micro_batch_rows if n == _sp_state.num_tokens else 0
    if w == 1:
        y = _take(_cat2(*local) if isinstance(local, tuple) else local, g)
        return fn(y) if fn else y
    own, loc = ((g % (wr := w * rows)) // rows, g // wr * rows + g % rows) if rows else (g // (per := ceil_div(n, w)), g % per)
    ml = loc[own == rk]
    my = (_cat2(_take(local[0], ml[m0 := ml < rows]), _take(local[1], ml[~m0] - rows))
        if not ml.numel() or (ml[1:] >= ml[:-1]).all() else _take(_cat2(*local), ml)) if isinstance(local, tuple) else _take(local, ml)
    my, cnt = fn(my) if fn else my, torch.bincount(own, minlength=w)
    m, c = int(cnt.max()), int(cnt[rk])
    send = my.contiguous() if c == m else my.new_zeros((m, *my.shape[1:]))
    if c not in (0, m): send[:c].copy_(my)
    tg.all_gather_into_tensor(recv := send.new_empty((w * m, *send.shape[1:])), send)
    ri = torch.empty_like(own)
    for r in range(w):
        if rc := int(cnt[r]): ri[own == r] = r * m + torch.arange(rc)
    return _take(recv, ri)
# fmt: on


def maybe_exit_gather(
    *,
    hidden_states: torch.Tensor,
    hidden_states_before_norm: Optional[torch.Tensor],
    input_ids: Optional[torch.Tensor],
    forward_mode,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Undo the sequence sharding before the LM head, and leave the region.

    No-op unless this forward runs SP. The token count comes from ``input_ids``
    and the predicate from ``runs_sp``, so this stays correct on CUDA graph
    replay, where the writes made inside the captured region do not re-execute.
    """
    if input_ids is None or not runs_sp(forward_mode, input_ids.shape[0]):
        return hidden_states, hidden_states_before_norm
    if _sp_state.pruned:
        _sp_state.pruned = False
        get_forward().set("sp_active", False)
        return hidden_states, hidden_states_before_norm
    num_tokens = input_ids.shape[0]
    hidden_states = sp_exit_gather(hidden_states, num_tokens=num_tokens)
    if hidden_states_before_norm is not None:
        hidden_states_before_norm = sp_exit_gather(
            hidden_states_before_norm, num_tokens=num_tokens
        )
    get_forward().set("sp_active", False)
    return hidden_states, hidden_states_before_norm


# --- fused matmul + collective fast-paths for the participant linears ---------
# Fused matmul+reduce-scatter (g-bar) and all-gather+matmul (g) overlap the
# collective with the GEMM. Availability is probed once at import; TP groups are
# registered for symmetric memory lazily by the fused ops on first use (the old
# enable_symm_mem_for_group is a deprecated no-op), so we only import the module
# to register the torch.ops.symm_mem namespace the probe checks. NVLink/NVSwitch.
try:
    import torch.distributed._symmetric_memory  # noqa: F401

    _HAS_TORCH_SYMM_MEM_FUSED = hasattr(
        torch.ops.symm_mem, "fused_matmul_reduce_scatter"
    ) and hasattr(torch.ops.symm_mem, "fused_all_gather_matmul")
except Exception:
    _HAS_TORCH_SYMM_MEM_FUSED = False


def sp_fused_matmul_eligible(linear) -> bool:
    """Whether the selected fused matmul+collective path applies.

    Muse Spark selects CUTLASS; other models keep the Torch symmetric-memory
    path. Both require an unquantized, bias-free bf16/fp16 linear. The decision
    depends only on static layer properties and is identical across TP ranks.
    """
    if (
        not (_HAS_TORCH_SYMM_MEM_FUSED or getattr(linear, "_sp_use_cutlass", False))
        or linear.bias is not None
        or getattr(linear, "_sp_unfused", False)
    ):
        return False
    return _is_plain_half_linear(linear)


# fmt: off
def _is_plain_half_linear(l):
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    return l.bias is None and isinstance(l.quant_method, UnquantizedLinearMethod) and l.weight.dtype in (torch.bfloat16, torch.float16)

def _tp_min_reduce(f, tg):
    torch.distributed.all_reduce(f, op=torch.distributed.ReduceOp.MIN, group=tg.cpu_group)
    return f
_sk, _meta = None, lambda r, c, dt: torch.empty((r, c), dtype=dt, device="meta")
def _sum_slots(own):
    if not ((n := own[0].numel() if own.shape[0] else 0) and own.shape[0] >= 2 and own.is_cuda and own.dtype == torch.bfloat16 and own[0].is_contiguous()):
        return own.sum(dim=0)
    import triton
    import triton.language as tl
    global _sk
    if _sk is None:
        globals()["tl"] = tl
        @triton.jit
        def _k(src, dst, st, n, S: tl.constexpr, B: tl.constexpr):
            o = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
            a = tl.load(src + o, mask=o < n, other=0.0).to(tl.float32)
            for s in tl.static_range(1, S): a += tl.load(src + s * st + o, mask=o < n, other=0.0).to(tl.float32)
            tl.store(dst + o, a.to(tl.bfloat16), mask=o < n)
        _sk = _k
    _sk[(ceil_div(n, 2048),)](own, out := torch.empty_like(own[0]), own.stride(0), n, S=own.shape[0], B=2048, num_warps=8)
    return out
def _ce_kw(h): return {"timeout_ms": 300_000} if type(h).__module__.startswith("torch._C") else {}
def _symm_rv(sh, dt, dev, tg):
    import torch.distributed._symmetric_memory as sm
    g, cd, b, err = getattr(tg, "device_group", tg), tg if hasattr(tg, "cpu_group") else getattr(get_parallel(), "tp_group", None), None, None
    try: b = sm.empty(sh, dtype=dt, device=dev)
    except Exception as e: err = e
    if hasattr(cd, "cpu_group") and not _tp_min_reduce(torch.tensor([b is not None], dtype=torch.int32), cd)[0]: raise RuntimeError(err or "symm_mem")
    if b is None: raise err
    return b, (h := sm.rendezvous(b, g)), [h.get_buffer(p, sh, dt) for p in range(g.size())]
class CopyEngineMatmulReduceScatter:
    def __init__(self, tg, max_rows, width, device):
        g = getattr(tg, "device_group", tg)
        self.world_size, self.rank = w, _ = g.size(), g.rank()
        self.recv, self.handle, self.peer_recv = _symm_rv((w, max_rows, width), torch.bfloat16, device, tg)
        self.copy_streams = [torch.cuda.Stream(device=device) for _ in (0, 1)]
    def supports(self, x, weight):
        return (x.dtype, weight.shape[0]) == (torch.bfloat16, self.recv.shape[2]) and x.shape[0] // self.world_size <= self.recv.shape[1]
    def __call__(self, x, weight, sum_slots=True):
        w, rk, wt, m, kw = self.world_size, self.rank, weight.t(), torch.cuda.current_stream(), _ce_kw(self.handle)
        r, sh, ps = x.shape[0] // w, x.chunk(w), []
        self.handle.barrier(channel=0, **kw)
        for s in range(1, w):
            p, st = (rk + s) % w, self.copy_streams[s & 1]
            ps.append(pc := torch.mm(sh[p], wt))
            st.wait_stream(m)
            with torch.cuda.stream(st): self.peer_recv[p][rk, :r].copy_(pc)
        torch.mm(sh[rk], wt, out=self.recv[rk, :r])
        for st in self.copy_streams: m.wait_stream(st)
        self.handle.barrier(channel=0, **kw)
        return _sum_slots(self.recv[:, :r]) if sum_slots else self.recv[:, :r]
class _CopyEngineCollectives:
    all_gather_bytes = 0
    reduce_scatter = None
_copy_engine = _CopyEngineCollectives()
def reserve_copy_engine_collectives(*, hidden_size):
    import torch.distributed._symmetric_memory as sm
    tg, d = get_parallel().tp_group, torch.cuda.current_device()
    r = ceil_div(_rc.max_prefill_buffer_tokens(), tg.world_size)
    ab, gn, pre, pw = r * hidden_size * 2, tg.device_group.group_name, False, None
    ok = torch.tensor([_HAS_TORCH_SYMM_MEM_FUSED, True], dtype=torch.int32) * (r > 0)
    if ok[0] and torch.cuda.is_available() and getattr(sm.get_symm_mem_workspace, "__module__", "").startswith("torch"):
        wm = sm._group_name_to_workspace_tensor
        try:
            assert torch.cuda.mem_get_info(d)[0] >= ab + (64 << 20)
            if (0 if (pw := wm.get(gn)) is None else pw.numel() * pw.element_size()) < ab:
                wm[gn], pre = sm._SymmetricMemory.empty_strided_p2p((ab,), [1], torch.uint8, torch.device("cuda", d), gn), True
        except Exception: ok.zero_()
    if _tp_min_reduce(ok.clone(), tg)[0]:
        try: sm.get_symm_mem_workspace(gn, min_size=ab)
        except Exception: ok.zero_()
    elif ok.__setitem__(0, 0) or pre: wm.pop(gn, None) if pw is None else wm.__setitem__(gn, pw)
    if _tp_min_reduce(ok.clone(), tg)[1]:
        try: _copy_engine.reduce_scatter = CopyEngineMatmulReduceScatter(tg.device_group, r, hidden_size, d)
        except Exception: ok[1] = 0
    a, b = map(bool, _tp_min_reduce(ok, tg))
    ce = _copy_engine
    ce.all_gather_bytes, ce.reduce_scatter = ab if a else 0, ce.reduce_scatter if b else None
    return a, b
class CopyEngineMicroBatchCollectives:
    def __init__(self, group, slot_bytes, device, pipelined_matmul=False, double_buffer=False, copy_streams=1, *, extra_bytes=0):
        s, b = self, 2 if double_buffer else 1
        s.world_size, s.rank, s.pipelined_matmul, s.buffers, s.pushes = group.size(), group.rank(), pipelined_matmul, b, [0, 0]
        _, s.handle, s.slots = _symm_rv((2 * b, ceil_align(slot_bytes, 256) + ceil_align(extra_bytes, 256)), torch.uint8, device, group)
        s.streams = [torch.cuda.Stream(device=device) for _ in range(max(copy_streams, 1))]
        s.stream = s.streams[0]
    def _buf(self, s):
        self.pushes[s] = (c := self.pushes[s]) + 1
        return s * self.buffers + c % self.buffers
    def _prs(self): return [(self.rank + s) % self.world_size for s in range(1, self.world_size)] + [self.rank]
    def _rg(self, p, sl, ts):
        ca, k = self.__dict__.setdefault("_rc", {}), (p, sl, tuple((t.shape, t.dtype) for t in ts))
        if k not in ca:
            rg, o, w = [], 0, self.world_size
            for t in ts:
                sz = t.numel() * t.element_size() * w
                rg.append(self.slots[p][sl, o : o + sz].view(t.dtype).view(w, *t.shape))
                o += ceil_align(sz, 256)
            ca[k] = rg
        return ca[k]
    def _rg1(self, p, s, t): return self._rg(p, s, (t,))[0]
    def _fk(self, pb, qb, fn):
        s, m, dn = self, torch.cuda.current_stream(), torch.cuda.Event()
        f, kw = (ss := s.streams)[0], _ce_kw(s.handle)
        f.wait_stream(m)
        with torch.cuda.stream(f):
            if pb: s.handle.barrier(channel=0, **kw)
        for st in ss[1:]: st.wait_stream(f)
        fn(m, kw)
        for st in ss[1:]: f.wait_stream(st)
        with torch.cuda.stream(f):
            if qb: s.handle.barrier(channel=0, **kw)
            dn.record()
        return m, dn, kw
    def _ps(self, pcs, res, pipe=False):
        sr, ss = [], self.streams
        def fn(m, _):
            for i, (d, x) in enumerate(pcs):
                st = ss[i % len(ss)]
                if pipe: st.wait_stream(m)
                with torch.cuda.stream(st): d.copy_(x)
                sr.append(x)
        m, dn, _ = self._fk(self.buffers == 1, True, fn)
        return lambda: (m.wait_event(dn), sr.clear(), res())[2]
    def all_gather(self, tensors, slot):
        s, r, b, ps = self, self.rank, self._buf(slot), self._prs()
        rg = {p: s._rg(p, b, tensors) for p in ps}
        return s._ps([(rg[p][i][r], t) for i, t in enumerate(tensors) for p in ps], lambda: [x.flatten(0, 1) for x in rg[r]])
    def all_gather_matmul(self, x, slot):
        s, r, w, b, sr, ss = self, self.rank, self.world_size, self._buf(slot), [x], self.streams
        def fn(_, kw):
            for i, p in enumerate(s._prs()[:-1]):
                with torch.cuda.stream(ss[i % len(ss)]):
                    s._rg1(p, b, x)[r].copy_(x)
                    s.handle.put_signal(p, channel=1 + slot, **kw)
        m, dn, kw = s._fk(True, False, fn)
        def mm(weight):
            rw, wt, ld, out = x.shape[0], weight.t(), s._rg1(r, b, x), x.new_empty(w * x.shape[0], weight.shape[0])
            for k in range(w):
                p = (r - k) % w
                if k: s.handle.wait_signal(p, channel=1 + slot, **kw)
                torch.mm(ld[p] if k else x, wt, out=out[p * rw : (p + 1) * rw])
            m.wait_event(dn)
            sr.clear()
            return out
        return mm
    def reduce_scatter(self, tensor, slot, sum_slots=True):
        s, r, sh, b = self, self.rank, tensor.chunk(self.world_size), self._buf(slot)
        own = s._rg1(r, b, sh[0])
        return s._ps([(s._rg1(p, b, sh[0])[r], sh[p]) for p in s._prs()], lambda: _sum_slots(own) if sum_slots else own)
    def matmul_reduce_scatter(self, x, linear, slot, sum_slots=True):
        s, r, w = self, self.rank, self.world_size
        if not (s.pipelined_matmul and x.shape[0] and x.shape[0] % w == 0 and getattr(linear, "weight", None) is not None):
            return s.reduce_scatter(linear.quant_method.apply(linear, x, None), slot, sum_slots)
        mt = _meta((sh := x.chunk(w))[0].shape[0], linear.weight.shape[0], x.dtype)
        own = s._rg1(r, b := s._buf(slot), mt)
        return s._ps(((s._rg1(p, b, mt)[r], linear.quant_method.apply(linear, sh[p], None)) for p in s._prs()), lambda: _sum_slots(own) if sum_slots else own, True)
class _MicroBatchSplit:
    collectives = None
    min_tokens = max_rows = 0
_micro_batch = _MicroBatchSplit()
def reserve_micro_batch_collectives(*, hidden_size, min_tokens):
    from sglang.srt.environ import envs
    tg, ok = get_parallel().tp_group, torch.ones(1, dtype=torch.int32)
    w, rows = tg.world_size, ceil_div(_rc.max_prefill_buffer_tokens(), 2 * tg.world_size)
    try:
        _micro_batch.collectives = CopyEngineMicroBatchCollectives(tg.device_group, w * rows * hidden_size * 2, torch.cuda.current_device(),
            pipelined_matmul=envs.SGLANG_ENABLE_MUSE_SPARK_PREFILL_MICRO_BATCH_PIPELINED_REDUCE_SCATTER.get(),
            double_buffer=envs.SGLANG_ENABLE_MUSE_SPARK_PREFILL_MICRO_BATCH_DOUBLE_BUFFER.get(),
            copy_streams=envs.SGLANG_MUSE_SPARK_PREFILL_MICRO_BATCH_COPY_STREAMS.get(), extra_bytes=w * rows * 256)
    except Exception: ok.zero_()
    if not _tp_min_reduce(ok, tg)[0]: _micro_batch.collectives = None
    _micro_batch.min_tokens, _micro_batch.max_rows = min_tokens, rows
def micro_batch_collectives(): return _micro_batch.collectives
def micro_batch_rows(num_tokens):
    r = ceil_div(num_tokens, 2 * get_parallel().tp_group.world_size)
    return r if _micro_batch.collectives is not None and num_tokens >= _micro_batch.min_tokens and r <= _micro_batch.max_rows else 0
def _copy_engine_linear(l): return getattr(l, "_sp_copy_engine", False) and _is_plain_half_linear(l)
# fmt: on


def column_parallel_g_matmul(
    linear, input_parallel: torch.Tensor, bias
) -> torch.Tensor:
    """Megatron SP g for a ColumnParallelLinear participant (qkv / gate_up).

    The input is this rank's sequence shard ``[M_pad/tp, K]``; all-gather it back
    to the full sequence, matmul, and narrow to the real token count (recorded at
    the entry scatter). Eligible Muse Spark layers use one CUTLASS GEMM with
    tile-gated all-gather; other models retain their existing implementation.
    """
    num_tokens = sp_num_tokens()
    if sp_fused_matmul_eligible(linear) or (_copy_engine_linear(linear) and input_parallel.numel() * input_parallel.element_size() <= _copy_engine.all_gather_bytes):  # fmt: skip
        if getattr(linear, "_sp_use_cutlass", False):
            from sglang.kernels.ops.communication.sp_collective_gemm import (
                all_gather_matmul,
            )
            from sglang.srt.layers.communication.sp_collective_gemm_workspace import (
                sp_collective_gemm_workspace,
            )

            return all_gather_matmul(
                input_parallel.contiguous(),
                linear.weight,
                get_parallel().tp_group.device_group,
                workspace=sp_collective_gemm_workspace,
            )[:num_tokens]
        group_name = get_parallel().tp_group.device_group.group_name
        _, mm_outputs = torch.ops.symm_mem.fused_all_gather_matmul(
            input_parallel.contiguous(),
            [linear.weight.t()],
            gather_dim=0,
            group_name=group_name,
            return_A=False,
        )
        return mm_outputs[0][:num_tokens]
    gathered = sp_exit_gather(input_parallel, num_tokens=num_tokens)
    return linear.quant_method.apply(linear, gathered, bias)


def row_parallel_gbar_matmul(linear, input_: torch.Tensor, bias) -> torch.Tensor:
    """Megatron SP g-bar for a RowParallelLinear participant (o_proj / down).

    Computes ``input_ @ weight.T`` and reduce-scatters (sum) the result across the
    TP group along dim 0, leaving this rank's ``[M_pad/tp, h]`` shard. The token
    dim is padded to a multiple of tp_size (padding rows are zeros, dropped by the
    exit gather). Eligible Muse Spark layers use one CUTLASS GEMM with a
    multicast reduce-scatter epilogue; other models retain their existing path.
    """
    tp_size = linear.tp_group.world_size if linear.tp_group is not None else 1
    x = input_.contiguous()
    num_tokens = x.shape[0]
    padded = ceil_align(num_tokens, tp_size)
    if padded != num_tokens:
        x = torch.nn.functional.pad(x, (0, 0, 0, padded - num_tokens))
    rs = _copy_engine.reduce_scatter
    if rs is not None and _copy_engine_linear(linear) and rs.supports(x, linear.weight):
        return rs(x, linear.weight, sum_slots=not getattr(linear, "_sp_unsummed_slots", False))  # fmt: skip
    if sp_fused_matmul_eligible(linear):
        if getattr(linear, "_sp_use_cutlass", False):
            from sglang.kernels.ops.communication.sp_collective_gemm import (
                matmul_reduce_scatter,
            )
            from sglang.srt.layers.communication.sp_collective_gemm_workspace import (
                sp_collective_gemm_workspace,
            )

            return matmul_reduce_scatter(
                x,
                linear.weight,
                get_parallel().tp_group.device_group,
                workspace=sp_collective_gemm_workspace,
            )
        group_name = get_parallel().tp_group.device_group.group_name
        return torch.ops.symm_mem.fused_matmul_reduce_scatter(
            x,
            linear.weight.t(),
            "sum",
            scatter_dim=0,
            group_name=group_name,
        )
    full = linear.quant_method.apply(linear, x, bias)
    output = full.new_empty((padded // tp_size, *full.shape[1:]))
    get_parallel().tp_group.reduce_scatter_tensor(output, full)
    return output
