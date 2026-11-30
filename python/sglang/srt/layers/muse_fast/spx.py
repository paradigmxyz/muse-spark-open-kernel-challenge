
from __future__ import annotations

from typing import List, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.muse_fast.ops import attn_prefill as ap
from sglang.srt.layers.muse_fast.ops import gemm as gm
from sglang.srt.layers.muse_fast.ops import spx as so

BF16 = torch.bfloat16
_XF, _AF = 0, 32


class _State:

    def __init__(self, comm, o_params: List[torch.Tensor]):
        W, r = comm.world, comm.rank
        self.W, self.rank, self.comm = W, r, comm
        self.s_max = s_max = -(-comm.t_max // W)
        dev = torch.device("cuda", torch.cuda.current_device())
        self.peers = [(r + j) % W for j in range(1, W)]
        self.x = comm.alloc("spx_x", s_max * 8192 * 2)
        self.x_own = self.x.view(BF16, (s_max, 8192))
        self.x_peer = {q: self.x.peer(q, BF16, (s_max, 8192)) for q in self.peers}
        rb = s_max * W * 1024 * 2
        self.recv = comm.alloc("spx_recv", 2 * rb)
        self.recv_local = [self.recv.view(BF16, (s_max, W * 1024), p * rb) for p in range(2)]
        self.flags = comm.alloc("spx_flags", 256)
        self.flags_local = self.flags.view(torch.int32, (64,))
        self.xsig = [self.flags.peer_ptrs[q] for q in self.peers]
        self.asig = [self.flags.peer_ptrs[q] + 4 * _AF for q in range(W)]
        self.ob = 8192 * 1024 * 2
        self.oshard = []
        for i, p in enumerate(o_params):
            b = comm.alloc(f"spx_o{i}", self.ob)
            v = b.view(BF16, (8192, 1024))
            v.copy_(p.data)
            p.data = v
            self.oshard.append(b)
        self.oslot = [torch.empty((8192, W * 1024), dtype=BF16, device=dev) for _ in range(2)]
        self.slot_flag = torch.zeros(2, dtype=torch.int32, device=dev)
        self.epoch = torch.zeros(1, dtype=torch.int32, device=dev)
        self.err = torch.zeros(1, dtype=torch.int32, device=dev)
        self.cs = torch.cuda.Stream(device=dev)
        self.ev_x = [torch.cuda.Event() for _ in self.peers]
        torch.cuda.synchronize()

    def o_view(self, i: int) -> torch.Tensor:
        return self.oshard[i].view(BF16, (8192, 1024))

    def owner_table(self, parity: int, S: int) -> torch.Tensor:
        rb = self.s_max * self.W * 1024 * 2
        base = self.recv.peer_ptrs[self.rank] + parity * rb
        return torch.tensor([(self.recv.peer_ptrs[q] + parity * rb - base) // 2 + self.rank * 1024 for q in range(self.W)],
                            dtype=torch.int64, device=self.epoch.device)


_S: Optional[_State] = None
_TABLES = {}


def min_tokens() -> int:
    return envs.SGLANG_MUSE_FAST_SPX_MIN_TOKENS.get()


def init(lm, comm) -> None:
    global _S
    if _S is not None or min_tokens() > comm.t_max or comm.world == 1:
        return
    params = [layer.self_attn.o_proj.weight for layer in lm.layers]
    assert all(p.shape == (8192, 1024) and p.dtype == BF16 for p in params), "spXq: o weights [8192, 1024] bf16"
    _S = _State(comm, params)
    torch.cuda.empty_cache()


def active(Tp: int) -> bool:
    return _S is not None and Tp >= min_tokens() and Tp // _S.W <= _S.s_max


def x_buffer(S: int) -> torch.Tensor:
    return _S.x_own[:S]


def _table(parity: int, S: int) -> torch.Tensor:
    key = (parity, S)
    if key not in _TABLES:
        _TABLES[key] = _S.owner_table(parity, S)
    return _TABLES[key]


def _gather_o(idx: int, slot: int) -> None:
    st = _S
    so.wait_value(st.slot_flag[slot:], 0)
    dst, pitch, blk = st.oslot[slot].data_ptr(), st.W * 2048, 2048
    so.copy2d(dst + st.rank * blk, pitch, st.o_view(idx).data_ptr(), blk, blk, 8192)
    for q in st.peers:
        so.copy2d(dst + q * blk, pitch, st.oshard[idx].peer_ptrs[q], blk, blk, 8192)
    so.write_value(st.slot_flag[slot:], 1)


def begin(first_idx: int) -> None:
    st = _S
    st.cs.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st.cs):
        _gather_o(first_idx, 0)


def qkv(lw, T: int, S: int) -> torch.Tensor:
    st = _S
    main = torch.cuda.current_stream()
    so.bump(st.epoch)
    so.signal(st.xsig, st.rank, value=1)
    rows = [(q * S, min(T, (q + 1) * S)) for q in range(st.W)]
    xg = st.comm.ag_output(S * st.W, 8192)
    st.cs.wait_stream(main)
    with torch.cuda.stream(st.cs):
        for i, q in enumerate(st.peers):
            a, b = rows[q]
            so.wait_value(st.flags_local[_XF + q:], 1)
            so.write_value(st.flags_local[_XF + q:], 0)
            if b > a:
                xg[a:b].copy_(st.x_peer[q][: b - a], non_blocking=True)
            st.ev_x[i].record(st.cs)
    out = torch.empty((T, 2304), dtype=BF16, device=xg.device)
    a, b = rows[st.rank]
    if b > a:
        gm.gemm(st.x_own[: b - a], lw.qkv_w, out=out[a:b])
    for i, q in enumerate(st.peers):
        main.wait_event(st.ev_x[i])
        a, b = rows[q]
        if b > a:
            gm.gemm(xg[a:b], lw.qkv_w, out=out[a:b])
    return out


def attention_owners(attn_impl, lw, qkv_t: torch.Tensor, fb, layer_pos: int, next_idx: Optional[int], S: int) -> None:
    st = _S
    par = layer_pos % 2
    base = st.recv_local[par]
    attn_impl(lw, qkv_t, base, fb, (_table(par, S), S, st.W * 1024))
    n = fb.global_num_token_non_padded_cpu
    lo = st.rank * S
    if n < lo + S:
        base[max(0, n - lo): S].zero_()
    so.signal(st.asig, st.rank, epoch=st.epoch)
    if next_idx is not None:
        st.cs.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st.cs):
            _gather_o(next_idx, (layer_pos + 1) % 2)


def o_proj(layer_pos: int, S: int) -> torch.Tensor:
    st = _S
    par = slot = layer_pos % 2
    so.wait(st.flags_local[_AF:], st.W, st.epoch, st.err)
    so.wait_value(st.slot_flag[slot:], 1)
    a = gm.gemm(st.recv_local[par][:S], st.oslot[slot])
    so.write_value(st.slot_flag[slot:], 0)
    return a


def error() -> bool:
    return _S is not None and bool(_S.err.item())
