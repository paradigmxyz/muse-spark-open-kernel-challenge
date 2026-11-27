"""DFlash prompt-suffix grafting and ragged speculative verification planner."""

from __future__ import annotations

import itertools

import torch
import triton
import triton.language as tl

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_parallel
from sglang.srt.speculative import dflash_tree_verify as _tv
from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite
from sglang.srt.utils import async_h2d, is_cuda

MAX_MATCH_LEN = 31


# fmt: off
@triton.jit
def _suffix_match_kernel(tok_p, r2t_p, r2t_s, req_p, len_p, out_p, M: tl.constexpr, PK: tl.constexpr = 0):
    row, part = tl.program_id(0), tl.program_id(1)
    n = tl.load(len_p + row).to(tl.int32)
    sl, sp = r2t_p + tl.load(req_p + row) * r2t_s, tl.cdiv(tl.maximum(n - 1, 0), tl.num_programs(1))
    st, ed, best = 1 + part * sp, tl.minimum(1 + (part + 1) * sp, n), tl.zeros((512,), dtype=tl.int32)
    for b in range(st, ed, 512):
        ends = b + tl.arange(0, 512)
        al, mc = ends < ed, tl.zeros((512,), dtype=tl.int32)
        for k in tl.static_range(M):
            if tl.max(al.to(tl.int32), axis=0) > 0:
                p, rp = ends - 1 - k, n - 1 - k
                ok = al & (p >= 0) & (rp >= 0)
                s, rs = tl.load(sl + p, mask=ok, other=0), tl.load(sl + rp, mask=rp >= 0, other=0)
                t = tl.load(tok_p + s, mask=ok & (s > 0), other=-2)
                rf = tl.load(tok_p + rs, mask=(rp >= 0) & (rs > 0), other=-1)
                al = ok & (rf >= 0) & (t == rf)
                mc += al.to(tl.int32)
        best = tl.maximum(best, tl.where(mc > 0, (mc << 26) | ends, 0))
    mx = tl.max(best, axis=0)
    if PK: tl.store(out_p + row * 32 + part, mx)
    else: tl.atomic_max(out_p + row, mx)
@triton.jit
def _suffix_prep_kernel(tok_p, nt, win_p, ws, bon_p, bs, pl_p, ps, ls_p):
    r = tl.program_id(0)
    if r == 0: tl.store(tok_p, -1)
    s = tl.load(win_p + r * ws).to(tl.int64)
    tl.store(tok_p + s, tl.load(bon_p + r * bs).to(tl.int32), mask=(s > 0) & (s < nt))
    tl.store(ls_p + r, tl.load(pl_p + r * ps).to(tl.int64) + 1)
@triton.jit
def _suffix_cont_kernel(tok_p, nt, r2t_p, rs0, rs1, rc, req_p, rqs, ls_p, pk_p, key_p, m_p, cont_p, c2_p, hc2_p, th, cl):
    r, p = tl.program_id(0), tl.arange(0, 32)
    pk = tl.load(pk_p + r * 32 + p)
    k1 = tl.max(pk, axis=0)
    tl.store(key_p + r, k1)
    n, rq, ml1, ed1 = tl.load(ls_p + r), tl.load(req_p + r * rqs).to(tl.int64), k1 >> 26, (k1 & 0x3FFFFFF).to(tl.int64)
    tl.store(m_p + r, ml1 >= th)
    per1, mx = tl.maximum(n - ed1, 1), tl.maximum(n - 1, 0)
    for o in range(0, cl, 32):
        j = (o + tl.arange(0, 32)).to(tl.int64)
        jm, pos = j < cl, tl.minimum(ed1 + (j % per1), mx)
        cs = tl.load(r2t_p + rq * rs0 + pos * rs1, mask=jm & (pos < rc), other=0).to(tl.int64)
        tl.store(cont_p + r * cl + j, tl.maximum(tl.load(tok_p + cs, mask=jm & (cs > 0) & (cs < nt), other=0).to(tl.int64), 0), mask=jm)
    p0, edp = tl.minimum(ed1, mx), (pk & 0x3FFFFFF).to(tl.int64)
    s1 = tl.load(r2t_p + rq * rs0 + p0 * rs1, mask=(k1 > 0) & (p0 < rc), other=0).to(tl.int64)
    t1, cm = tl.maximum(tl.load(tok_p + s1, mask=(s1 > 0) & (s1 < nt), other=0), 0), (pk > 0) & ((pk >> 26) >= tl.maximum(th, ml1 - 3)) & (edp < n)
    sp = tl.load(r2t_p + rq * rs0 + edp * rs1, mask=cm & (edp < rc), other=0).to(tl.int64)
    tp = tl.load(tok_p + sp, mask=cm & (sp > 0) & (sp < nt), other=-1)
    k2 = tl.max(tl.where(cm & (tp >= 0) & (tp != t1), pk, 0), axis=0)
    hc2, ed2 = (ml1 >= th) & (k2 > 0), (k2 & 0x3FFFFFF).to(tl.int64)
    tl.store(hc2_p + r, hc2.to(tl.int32))
    per2, j4 = tl.maximum(n - ed2, 1), tl.arange(0, 4).to(tl.int64)
    pos2 = tl.minimum(ed2 + (j4 % per2), mx)
    cs2 = tl.load(r2t_p + rq * rs0 + pos2 * rs1, mask=hc2 & (pos2 < rc), other=0).to(tl.int64)
    tl.store(c2_p + r * 4 + j4, tl.where(hc2, tl.maximum(tl.load(tok_p + cs2, mask=hc2 & (cs2 > 0) & (cs2 < nt), other=0), 0).to(tl.int64), 0))
@triton.jit
def _record_acc_kernel(tok_p, nt, win_p, ws0, ws1, out_p, os0, os1, acc_p, as0, c):
    r, j = tl.program_id(0), tl.arange(0, 32)
    if r == 0: tl.store(tok_p, -1)
    m = (j < c) & (j < tl.load(acc_p + r * as0))
    s = tl.load(win_p + r * ws0 + (1 + j) * ws1, mask=m, other=0).to(tl.int64)
    tl.store(tok_p + s, tl.load(out_p + r * os0 + j * os1, mask=m, other=0).to(tl.int32), mask=m & (s > 0) & (s < nt))
@triton.jit
def _pack_ragged_window_kernel(cand_p, cs0, pl_p, w2d_p, ws0, qo_p, ids_p, pos_p, loc_p, win_p, bs, ptot, S: tl.constexpr):
    r = tl.program_id(0)
    if r < bs:
        st, ed, j, pl = tl.load(qo_p + r).to(tl.int64), tl.load(qo_p + r + 1).to(tl.int64), tl.arange(0, 16).to(tl.int64), tl.load(pl_p + r).to(tl.int64)
        m = j < (ed - st)
        tl.store(ids_p + st + j, tl.load(cand_p + r * cs0 + j, mask=m, other=0).to(tl.int64), mask=m)
        tl.store(pos_p + st + j, pl + j, mask=m)
        tl.store(loc_p + st + j, tl.load(w2d_p + r * ws0 + j, mask=m, other=0).to(tl.int64), mask=m)
        tl.store(win_p + st + j, r * S + j, mask=m)
    else:
        for o in range(tl.load(qo_p + bs).to(tl.int64), ptot, 128):
            offs = o + tl.arange(0, 128)
            pm = offs < ptot
            tl.store(ids_p + offs, 0, mask=pm)
            tl.store(pos_p + offs, 0, mask=pm)
            tl.store(loc_p + offs, 0, mask=pm)
            tl.store(win_p + offs, -1, mask=pm)
@triton.jit
def _plan_ragged_tree_kernel(
    bon_p, dt_p, ds0, bti_p, bts0, plen_p, key_p, cont_p, c2s_p, hc2s_p, stat_p, st_s, pkt64_p, pkt32_p,
    BN: tl.constexpr, CL: tl.constexpr, S: tl.constexpr, BASE_K: tl.constexpr, MAX_K: tl.constexpr, MIN_K: tl.constexpr,
    MIN_M: tl.constexpr, W_MM: tl.constexpr, HS: tl.constexpr, HP: tl.constexpr, HC2S: tl.constexpr,
    HST: tl.constexpr, HBTI: tl.constexpr, AT: tl.constexpr,
):
    b, j, k = tl.program_id(0), tl.arange(0, 16), tl.arange(0, 16)
    bon, lin_ti = tl.load(bon_p + b).to(tl.int64), (j << 16) | ((2 << j) - 1)
    bcand = tl.where(j == 0, bon, tl.load(dt_p + b * ds0 + j - 1, mask=(j >= 1) & (j < BN), other=0).to(tl.int64))
    bti = tl.where(j < BN, tl.load(bti_p + b * bts0 + j, mask=j < BN, other=lin_ti).to(tl.int32), lin_ti) if (AT and HBTI) else lin_ti
    am = (bti & 0xFFFF) & ((1 << j) - 1)
    bpar = tl.max(tl.where(((am[:, None] >> k[None, :]) & 1) != 0, k[None, :], -1), axis=1)
    kd = tl.minimum(tl.maximum(tl.load(stat_p + b * st_s).to(tl.int32), MIN_K), BASE_K) if HST else tl.full((), BASE_K, tl.int32)
    g0 = tl.load(stat_p + b * st_s + 3).to(tl.float32) if HST else tl.zeros((), tl.float32)
    vl, fcand, fti = kd, bcand, bti
    if HS:
        kv = tl.load(key_p + b).to(tl.int32)
        ml = kv >> 26
        if (kv > 0) & (ml >= MIN_M):
            ed = (kv & 0x3FFFFFF).to(tl.int64)
            per_ok = ((tl.load(plen_p + b).to(tl.int64) + 1 - ed) >= 3) if HP else tl.full((), 1, tl.int1)
            wide = per_ok & (ml >= W_MM)
            cap = tl.where(wide, tl.minimum(MAX_K, S), BASE_K)
            hc2s = (tl.load(hc2s_p + b).to(tl.int32) != 0) & per_ok if (AT and HC2S) else tl.zeros((), tl.int1)
            if AT:
                rkw = tl.where((ml >= 20) & (g0 < -0.8) & ~hc2s, 1, 2)
                rkb = tl.where(ml >= 10, 1, tl.where(ml >= 6, 2, 3))
                keep = tl.maximum(tl.minimum(tl.where(cap > BASE_K, rkw, rkb), kd - 1), 0)
            else:
                keep = tl.zeros((), tl.int32)
            node1, mg1 = tl.zeros((), tl.int32), tl.zeros((), tl.int32)
            for d in tl.static_range(15):
                if (d < CL) & (mg1 == d):
                    hit = (j >= 1) & (j <= keep) & (bpar == node1) & (bcand == tl.load(cont_p + b * CL + d).to(tl.int64))
                    if tl.max(hit.to(tl.int32), axis=0) > 0:
                        node1, mg1 = tl.min(tl.where(hit, j, 16), axis=0), d + 1
            node2, mg2 = tl.zeros((), tl.int32), tl.zeros((), tl.int32)
            if AT and HC2S:
                for d2 in tl.static_range(2):
                    if hc2s & (mg2 == d2):
                        hit2 = (j >= 1) & (j <= keep) & (bpar == node2) & (bcand == tl.load(c2s_p + b * 4 + d2).to(tl.int64))
                        if tl.max(hit2.to(tl.int32), axis=0) > 0:
                            node2, mg2 = tl.min(tl.where(hit2, j, 16), axis=0), d2 + 1
            rem2 = tl.maximum(tl.where(cap > BASE_K, 2, 1) - mg2, 0)
            use_c2 = hc2s & (ml >= W_MM) & (rem2 > 0) & ((keep + 1 + 4 + rem2) <= cap)
            ln2 = tl.where(use_c2, rem2, 0)
            ln1 = tl.maximum(tl.minimum(cap - (keep + 1) - ln2, CL - mg1), 0)
            mm1, mm0 = (MIN_M if MIN_M > 5 else 5), (MIN_M if MIN_M > 6 else 6)
            if (wide | ((ml >= mm0) & per_ok) | ((ml >= mm1) & (mg1 >= 1)) | (mg1 >= 2)) & (ln1 > 0):
                st1 = keep + 1
                st2, vl = st1 + ln1, st1 + ln1 + ln2
                bm1, s1 = tl.sum(tl.where(j == node1, bti & 0xFFFF, 0), axis=0), j - st1
                s1c, wm1 = tl.maximum(s1, 0), (s1 >= 0) & (s1 < ln1)
                fcand = tl.where(wm1, tl.load(cont_p + b * CL + tl.minimum(mg1 + s1c, CL - 1), mask=wm1, other=0).to(tl.int64), fcand)
                fti = tl.where(wm1, ((mg1 + s1c + 1) << 16) | ((((2 << s1c) - 1) << st1) & 0xFFFF) | bm1, fti)
                if AT and HC2S:
                    bm2, s2 = tl.sum(tl.where(j == node2, bti & 0xFFFF, 0), axis=0), j - st2
                    s2c, wm2 = tl.maximum(s2, 0), use_c2 & (s2 >= 0) & (s2 < ln2)
                    fcand = tl.where(wm2, tl.load(c2s_p + b * 4 + tl.minimum(mg2 + s2c, 3), mask=wm2, other=0).to(tl.int64), fcand)
                    fti = tl.where(wm2, ((mg2 + s2c + 1) << 16) | ((((2 << s2c) - 1) << st2) & 0xFFFF) | bm2, fti)
    fcand, fti = tl.where(j < vl, fcand, 0), tl.where(j < vl, fti, lin_ti)
    nl = (tl.max(((j < vl) & (fti != lin_ti)).to(tl.int32), axis=0) > 0).to(tl.int32) if AT else tl.zeros((), tl.int32)
    tl.store(pkt64_p + b * 25 + j, fcand, mask=j < S)
    tl.store(pkt32_p + b * 50 + 32 + j, fti)
    tl.store(pkt32_p + b * 50 + 48, vl)
    tl.store(pkt32_p + b * 50 + 49, nl)
def plan_ragged_candidates(
    *, bonus, draft_next, keys, cont, step_stat, block_size, max_k, min_k, stride,
    min_match=4, wide_min_match=None, prefix_lens=None, cont2=None, has_c2_suf=None,
    tree_bufs=None, allow_tree=False, return_ti=False, pkt_out=None,
):
    bs, dev, rti = draft_next.shape[0], draft_next.device, allow_tree or return_ti
    if bs <= 0:
        z = torch.zeros((0, stride), dtype=torch.int64, device=dev)
        return (z[:, 0].int(), z, z[:, 0].bool(), *((z.new_empty((0, 16), dtype=torch.int32), z.new_zeros((1,), dtype=torch.int32)) if rti else ()))
    w_mm, base_k = (envs.SGLANG_DFLASH_RAGGED_WIDE_MIN_MATCH.get() if wide_min_match is None else int(wide_min_match)), min(block_size, max_k, stride)
    min_k, hs, hp = max(1, min(min_k, base_k)), keys is not None and cont is not None and cont.shape[1] > 0, prefix_lens is not None and prefix_lens.shape[0] >= bs
    hc2s, hst = hs and cont2 is not None and has_c2_suf is not None and cont2.shape[1] >= 4, step_stat is not None and step_stat.shape[0] >= bs and step_stat.shape[1] >= 4
    tb_dt, tb_ti = tree_bufs if (allow_tree and tree_bufs is not None) else (draft_next, None)
    hbti, pkt = allow_tree and tb_ti is not None, (torch.zeros((bs, 25), dtype=torch.int64, device=dev) if pkt_out is None else pkt_out[:bs])
    p32 = pkt.view(torch.int32)
    _plan_ragged_tree_kernel[(bs,)](
        bonus.contiguous(), tb_dt[:bs], int(tb_dt.stride(0)), tb_ti[:bs] if hbti else p32, int(tb_ti.stride(0)) if hbti else 16,
        prefix_lens[:bs].contiguous() if hp else p32, keys[:bs].contiguous() if hs else p32, cont[:bs].contiguous() if hs else pkt,
        cont2[:bs].contiguous() if hc2s else pkt, has_c2_suf[:bs].contiguous() if hc2s else p32, step_stat if hst else p32,
        int(step_stat.stride(0)) if hst else 1, pkt, p32, int(tb_dt.shape[1]) + 1, int(cont.shape[1]) if hs else 1,
        stride, base_k, max_k, min_k, int(min_match), int(w_mm), hs, hp, hc2s, hst, hbti, bool(allow_tree),
    )
    if pkt_out is not None:
        return pkt
    cand, vl = pkt[:, :stride].contiguous(), p32[:, 48].contiguous()
    return (vl, cand, vl > base_k, p32[:, 32:48].contiguous(), p32[:, 49].max().view(1)) if rti else (vl, cand, vl > base_k)
def _fga_wss(w):
    if (wss := getattr(w, "_fga_workspaces", None)) is None:
        from sglang.kernels.ops.attention.muse_spark_gated_fp8_attention import _ragged_tile  # isort: skip
        mdl = getattr(w.target_worker.model_runner, "model", None)
        at = [m._fused_gated_attention for m in (mdl.modules() if mdl is not None else ()) if hasattr(m, "_fused_gated_attention")]
        ok = bool(at) and all(x is not None and x._layer.k_scale is None and x._layer.v_scale is None and not (0 < x._window <= 16) and _ragged_tile(x._layer.tp_q_head_num, x._layer.tp_k_head_num)[0] > 0 for x in at)
        wss = w._fga_workspaces = tuple({id(x._workspace): x._workspace for x in at}.values()) if ok else ()
    return wss
def _fga_backend_ok(w, bs, rs):
    from sglang.srt.layers.muse_spark.muse_spark_gated_attention import _backend_supported  # isort: skip
    from sglang.srt.model_executor.forward_batch_info import ForwardMode  # isort: skip
    b = rs[0] if (rs is not None and bs <= rs[1].max_bs) else getattr(w.target_worker.model_runner, "attn_backend", None)
    return _backend_supported(b._select_backend(ForwardMode.TARGET_VERIFY) if hasattr(b, "_select_backend") else b)
def _wloc(w, b, plen, bs, stride):
    from sglang.kernels.ops.speculative.cache_locs import assign_extend_cache_locs_func  # isort: skip
    return assign_extend_cache_locs_func(req_pool_indices=b.req_pool_indices, req_to_token=w.model_runner.req_to_token_pool.req_to_token, start_offset=plen, end_offset=plen + stride, batch_size=bs, draft_token_num=stride, device=w.device)
def _kv_plan(w, req, sl, slc, loc, ext):
    return w.target_worker.model_runner.kv_index_translator.plan(req_pool_indices=req, seq_lens=sl, seq_lens_cpu=slc, write_virtual=loc, read_extent=ext)
def _tp_bcast(t):
    tpg = get_parallel().tp_group
    if t.is_cuda and torch.distributed.is_initialized() and int(tpg.world_size) > 1: tpg.broadcast(t, src=0)
def _ensure_ragged_buffers(w, bs):
    cap = max(bs, 64)
    pkt = getattr(w, "_rg_pkt_buf", None)
    if pkt is None or pkt.shape[0] < bs:
        with torch.inference_mode(False):
            pin = is_cuda()
            pkt = w._rg_pkt_buf = torch.zeros((cap, 25), dtype=torch.int64, device=w.device)
            w._rg_d2h_pin, w._rg_h2d_pin = torch.zeros((cap,), dtype=torch.int64, pin_memory=pin), torch.zeros((2 * cap + 2,), dtype=torch.int32, pin_memory=pin)
            w._rg_ind_dev, w._ragged_d2h_evt = torch.zeros((2 * cap + 2,), dtype=torch.int32, device=w.device), (torch.cuda.Event() if pin else None)
    return pkt, w._rg_d2h_pin, w._rg_h2d_pin, w._rg_ind_dev, w._ragged_d2h_evt
def begin_ragged_verify_step(w, b, di, block_ids, dn, plen, w2d0, plan0, g_ok=False, *, pre_cont=None):
    from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode  # isort: skip
    from sglang.srt.speculative.dflash_info import DFlashVerifyInput  # isort: skip
    bs, bsz, rs, mk = block_ids.shape[0], w.block_size, w._ragged_verify_state, _tv.ragged_verify_max_tokens(w.block_size)
    s, nk = (_tv.ragged_verify_graph_width(bsz) if rs is not None else mk), max(1, min(bsz, envs.SGLANG_DFLASH_RAGGED_MIN_TOKENS.get()))
    sd, wss = w._suffix_drafter, _fga_wss(w)
    at = w._mixed_extend is None and bool(wss) and s <= 16 and all(bs <= x.max_batch for x in wss) and _fga_backend_ok(w, bs, rs)
    tb = getattr(w._draft_sampler, "tree_builder", None) if g_ok else None
    ok = tb is not None and bs <= tb.max_bs and bsz in tb._buffers
    tbf = (tb.buffers(bsz)[0], tb.buffers(bsz)[3]) if (at and ok) else None
    cont = sd._prop(w, b, w2d0, block_ids[:, 0], plen, max(mk - 1, 1))[1] if (sd is not None and pre_cont is None) else pre_cont
    pkt, d2h_pin, h2d_pin, ind_dev, evt = _ensure_ragged_buffers(w, bs)
    pkt_b = plan_ragged_candidates(
        bonus=block_ids[:, 0], draft_next=dn, keys=sd._lk if sd is not None else None, cont=cont,
        step_stat=tb.step_stat[:bs] if ok else None, block_size=bsz, max_k=mk, min_k=nk, stride=s,
        min_match=sd.min_match if sd is not None else 4, prefix_lens=plen,
        cont2=sd._cont2[:bs] if sd is not None and sd._cont2 is not None else None,
        has_c2_suf=sd._hc2[:bs] if sd is not None and sd._hc2 is not None else None,
        tree_bufs=tbf, allow_tree=at, pkt_out=pkt,
    )
    _tp_bcast(pkt_b)
    d2h_pin[:bs].copy_(pkt_b[:, 24], non_blocking=pkt_b.is_cuda)
    if evt is not None and pkt_b.is_cuda: evt.record()
    plen_i32, p32 = plen[:bs].to(torch.int32), pkt_b.view(torch.int32)
    for x in (x for x in wss if bs <= x.max_batch):
        x.ragged_prefix[:bs].copy_(plen_i32)
        x.ragged_tree[:bs].copy_(p32[:, 32:48])
    if s > bsz:
        wloc = _wloc(w, b, plen, bs, s)
        w2d, wplan = wloc.view(bs, s), _kv_plan(w, b.req_pool_indices, plen, di.nxt_kv_lens_cpu if b.seq_lens_cpu is None else b.seq_lens_cpu, wloc, s)
    else: w2d, wplan = w2d0, plan0
    ph = w2d0.reshape(-1)
    vi = DFlashVerifyInput(draft_token=ph, positions=ph, draft_token_num=s, custom_mask=None, capture_hidden_mode=CaptureHiddenMode.FULL, live_seq_lens_cpu=b.seq_lens_cpu, kv_loc_plan=wplan)
    return vi, s, ph, (bs, s, at, wss, plen, w2d0, plan0, w2d, wplan, pkt_b, vi)
def finalize_ragged_verify_step(w, b, vfb, slc_bak, rctx):
    from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout, round_up_grid  # isort: skip
    bs, s, at, wss, plen, w2d0, plan0, w2d, wplan, pkt_b, vi = rctx
    bsz, d2h_pin, h2d_pin, ind_dev, evt = w.block_size, w._rg_d2h_pin, w._rg_h2d_pin, w._rg_ind_dev, w._ragged_d2h_evt
    if evt is not None and pkt_b.is_cuda: evt.synchronize()
    raw = [int(v) for v in d2h_pin[:bs].numpy()]
    vl_c = [v & 0xFFFF for v in raw]
    tree, tot = any(v >> 32 for v in raw) and at, max(1, sum(vl_c))
    if max(vl_c, default=0) <= bsz < s:
        s, w2d, wplan = bsz, w2d0, plan0
        vi.draft_token_num = vi.num_tokens_per_req = vi.num_tokens_for_logprob_per_req = s
        if slc_bak is not None:
            vfb.seq_lens_cpu = slc8 = slc_bak + s
            vfb.seq_lens_sum = int(slc8.sum())
    n_h = 2 * bs + 2
    h2d_pin[:n_h].copy_(torch.tensor([bs, 0, *itertools.accumulate(vl_c), *vl_c], dtype=torch.int32))
    ind_dev[:n_h].copy_(h2d_pin[:n_h], non_blocking=pkt_b.is_cuda)
    cu_q_dev, qo, es, vl = ind_dev[: bs + 2], ind_dev[1 : bs + 2], ind_dev[1 : bs + 1], ind_dev[bs + 2 : n_h]
    rs, runner = w._ragged_verify_state, w.target_worker.model_runner
    ok_rg = w._mixed_extend is None and rs is not None and bs <= rs[1].max_bs and tot <= rs[1].capture_num_tokens[-1]
    ptot = round_up_grid(tot, rs[1].capture_num_tokens if ok_rg else [tot])
    ly = RaggedVerifyLayout(verify_lens=vl, graph_num_tokens=ptot, extend_start_loc=es, qo_indptr_device=qo, verify_lens_cpu=vl_c, total_verify_tokens=tot)
    for x in (x for x in wss if bs <= x.max_batch):
        x.ragged_cu_q[: bs + 2].copy_(cu_q_dev)
        x.staged_key, x.staged_any_tree = (ly, None), tree
    em = lambda dt=torch.int64: torch.empty(ptot, dtype=dt, device=w.device)
    v_ids, v_pos, v_loc, w_idx, cand_v = em(), em(), em(w2d.dtype), em(), pkt_b[:, :s]
    _pack_ragged_window_kernel[(bs + 1,)](cand_v, int(cand_v.stride(0)), plen.contiguous(), w2d, int(w2d.stride(0)), qo, v_ids, v_pos, v_loc, w_idx, bs, ptot, s)
    vi.draft_token = vfb.input_ids = v_ids
    vi.positions = vfb.positions = v_pos
    b.out_cache_loc = vfb.out_cache_loc = v_loc
    vi.ragged_verify_layout, vi.kv_loc_plan, vi.kv_loc_cols = ly, wplan, w_idx
    wplan.bind(vfb, runner.kv_index_translator, cols=w_idx)
    if not ok_rg: vfb.can_run_decode_cuda_graph = False
    sv_rt = _tv.swap_verify_runtime(runner, rs if ok_rg else (runner.attn_backend, None))
    ti = (wss[0].ragged_tree[:bs] if wss and bs <= wss[0].max_batch else pkt_b.view(torch.int32)[:, 32:48].contiguous()) if tree else None
    return ly, cand_v, s, w2d, wplan, ti, sv_rt
def finish_ragged_verify_step(w, cand, pred, lo, layout, plen, w2d=None, ti=None):
    if pred is None:
        pred, lo.next_token_logits = torch.argmax(lo.next_token_logits, dim=-1), None
    res = _tv.accept_ragged_greedy(candidates=cand, compact_predict=pred, extend_start_loc=layout.extend_start_loc, verify_lens=layout.verify_lens, prefix_lens=plen, tree_info=ti)
    (acc, cl, bon, out, nsl), tp = (res[:5], res[5]) if ti is not None else (res, None)
    if w._tp_sync.enabled(SpecTpSyncSite.DFLASH_ACCEPT_GREEDY):
        k, raw = int(out.shape[1]), torch.cat([out, *([tp] if tp is not None else []), cl[:, None].long(), bon[:, None]], dim=1)
        pkt, o = w._tp_sync.sync(SpecTpSyncSite.DFLASH_ACCEPT_GREEDY, raw), (2 * k if tp is not None else k)
        out, tp, cl, bon = pkt[:, :k].contiguous(), (pkt[:, k:o].contiguous() if tp is not None else None), pkt[:, o].int(), pkt[:, o + 1].contiguous()
        acc, nsl = cl - 1, plen + cl.to(plen.dtype)
    if tp is not None and w2d is not None:
        w.target_worker.model_runner.token_to_kv_pool_allocator.get_kvcache().move_kv_cache(w2d.reshape(-1), w2d.gather(1, tp).reshape(-1))
    return (acc, cl, bon, out, nsl), tp
class DFlashSuffixDrafter:
    def __init__(self, num_slots, block_size, min_match, device):
        s = self
        with torch.inference_mode(False): s.token_ids = torch.full((num_slots,), -1, dtype=torch.int32, device=device)
        s.block_size, s.min_match = int(block_size), int(min_match)
        s._keys = s._pkeys = s._ls = s._cont2_buf = s._hc2_buf = s._lk = s._cont2 = s._hc2 = None
    @classmethod
    def create(cls, w):
        if not (envs.SGLANG_ENABLE_DFLASH_SUFFIX_DRAFT.get() and _tv.can_use_draft_tree(w)): return None
        mr, dev, mm = w.target_worker.model_runner, w.device, envs.SGLANG_DFLASH_SUFFIX_MIN_MATCH.get()
        al = mr.token_to_kv_pool_allocator
        s = cls(getattr(al, "size_full", al.size) + al.page_size, int(w.block_size), mm, dev)
        if s.token_ids.is_cuda:
            b0, b1 = max(s.block_size, 2), max(s.block_size - 1, 1)
            mk, sw, z = _tv.ragged_verify_max_tokens(b0), _tv.ragged_verify_graph_width(b0), lambda *sh, dt=torch.int64: torch.zeros(sh, dtype=dt, device=dev)
            z8, tb = z(1, b0), getattr(w._draft_sampler, "tree_builder", None)
            zc = z8[0, :1]
            s.record_accepted(z8, z8, zc.int())
            _, c15 = s.propose(z8, z8[:, 0], mr.req_to_token_pool.req_to_token, zc, zc + 1, max(mk - 1, b1))
            if envs.SGLANG_ENABLE_DFLASH_RAGGED_VERIFY.get():
                min_k, st0 = max(1, min(b0, envs.SGLANG_DFLASH_RAGGED_MIN_TOKENS.get())), z(1, 3 + max(b1, 1), dt=torch.float32)
                tbf = (tb.buffers(b0)[0][:1], tb.buffers(b0)[3][:1]) if (tb is not None and b0 in tb._buffers) else None
                for at0 in (True, False):
                    plan_ragged_candidates(bonus=z8[:, 0], draft_next=z8[:, 1:], keys=s._lk, cont=c15, step_stat=st0, block_size=b0, max_k=mk, min_k=min_k, stride=sw, min_match=mm, prefix_lens=zc, cont2=s._cont2, has_c2_suf=s._hc2, tree_bufs=tbf if at0 else None, allow_tree=at0)
                qo0 = torch.tensor([0, 1], dtype=torch.int32, device=dev)
                for ws in dict.fromkeys((b0, sw)):
                    zw, zp = z(1, ws), z(8)
                    _pack_ragged_window_kernel[(2,)](zw, ws, zc, zw, ws, qo0, zp, zp.clone(), zp.clone(), zp.clone(), 1, 8, ws)
        return s
    def write(self, slots, token_ids):
        if (f := slots.reshape(-1).long()).numel():
            t = self.token_ids
            t[torch.where((f > 0) & (f < t.shape[0]), f, 0)] = token_ids.reshape(-1).to(torch.int32)
            t[:1].fill_(-1)
    def record_extend(self, w, b):
        if b.input_ids is None: return
        r2t, dev, g = w.model_runner.req_to_token_pool.req_to_token, self.token_ids.device, getattr
        for i, req in enumerate(b.reqs or ()):
            pl, el, sy = int(b.prefix_lens[i]), int(b.extend_lens[i]), g(req, "_suffix_synced_len", 0)
            hl = max(g(req, "host_loaded_length", 0) or 0, g(req, "host_hit_length", 0) or 0)
            if pl > 0 and (sy != pl or hl > 0):
                kv, oi = g(req, "kv", None), req.origin_input_ids or ()
                fl = g(req, "full_untruncated_fill_ids", None) or oi
                st = 0 if hl > 0 or kv is None else max(0, max(sy, pl - 32))
                if len(fl) < pl:
                    fl = list(oi) + list(req.output_ids or ())
                if len(fl) >= pl and st < pl:
                    sl = r2t[rq, st:pl] if (rq := g(kv, "req_pool_idx", None)) is not None else r2t.index_select(0, b.req_pool_indices[i : i + 1].long())[0, st:pl]
                    self.write(sl, async_h2d(list(fl[st:pl]), dtype=torch.int32, device=dev))
            req._suffix_synced_len = pl + el
        self.write(b.out_cache_loc, b.input_ids)

    def record_accepted(self, win, out_tokens, accepted):
        bs, c, t = int(win.shape[0]), min(win.shape[1] - 1, out_tokens.shape[1]), self.token_ids
        if bs > 0 and c > 0:
            if t.is_cuda and c <= 32: _record_acc_kernel[(bs,)](t, t.shape[0], win, win.stride(0), win.stride(1), out_tokens, out_tokens.stride(0), out_tokens.stride(1), accepted, accepted.stride(0), c)
            else: self.write(torch.where(torch.arange(c, device=win.device) < accepted[:, None], win[:, 1 : 1 + c], 0), out_tokens[:, :c])
    def _prop(self, w, b, win, bonus, plen, cl, th=None):
        return self.propose(win, bonus, w.model_runner.req_to_token_pool.req_to_token, b.req_pool_indices, plen, cl, th)
    def propose_async(self, w, b, win, ids, plen, cl):
        if not self.token_ids.is_cuda: return None
        dev = w.device
        if w._suffix_stream is None: w._suffix_stream = torch.cuda.Stream(device=dev)
        st, ms = w._suffix_stream, torch.cuda.current_stream(dev)
        st.wait_stream(ms)
        for t in (win, ids, b.req_pool_indices, plen): t.record_stream(st)
        with torch.cuda.stream(st): _, cont = self._prop(w, b, win, ids[:, 0], plen, cl)
        cont.record_stream(ms)
        return cont
    def propose(self, win_slots, bonus, r2t, req_idx, prefix_lens, num_cont=None, min_match=None):
        s, bs = self, req_idx.shape[0]
        t, cl, th = s.token_ids, int(s.block_size - 1 if num_cont is None else num_cont), (s.min_match if min_match is None else int(min_match))
        dev = t.device
        if t.is_cuda:
            m, cont = torch.empty(bs, dtype=torch.bool, device=dev), torch.empty((bs, cl), dtype=torch.int64, device=dev)
            if bs <= 0:
                s._lk, s._cont2, s._hc2 = t[:0], cont[:, :0], t[:0]
                return m, cont
            if s._keys is None or s._keys.shape[0] < bs:
                cap = max(bs, 256)
                with torch.inference_mode(False):
                    s._keys, s._pkeys, s._hc2_buf = t.new_zeros(cap), t.new_zeros((cap, 32)), t.new_zeros(cap)
                    s._ls, s._cont2_buf = torch.zeros(cap, dtype=torch.int64, device=dev), torch.zeros((cap, 4), dtype=torch.int64, device=dev)
            s._lk = keys = s._keys[:bs]
            s._cont2, s._hc2, pkeys, ls, w0, nt = s._cont2_buf[:bs], s._hc2_buf[:bs], s._pkeys[:bs], s._ls[:bs], win_slots[:, 0], t.shape[0]
            _suffix_prep_kernel[(bs,)](t, nt, w0, w0.stride(0), bonus, bonus.stride(0), prefix_lens, prefix_lens.stride(0), ls)
            _suffix_match_kernel[(bs, 32)](t, r2t, r2t.stride(0), req_idx, ls, pkeys, MAX_MATCH_LEN, 1)
            _suffix_cont_kernel[(bs,)](t, nt, r2t, r2t.stride(0), r2t.stride(1), r2t.shape[1], req_idx, req_idx.stride(0), ls, pkeys, keys, m, cont, s._cont2, s._hc2, th, cl)
            return m, cont
        s.write(win_slots[:, 0], bonus)
        ls, keys = (prefix_lens + 1).long(), torch.zeros(bs, dtype=torch.int32, device=req_idx.device)
        for r, (rq, n) in enumerate(zip(req_idx.numpy(), ls.numpy())):
            n_i, sl = int(n), r2t[int(rq), : int(n)].long()
            h = torch.where(sl > 0, t[sl], -1)
            for m_ in range(1, min(MAX_MATCH_LEN, n_i - 1) + 1):
                hits = (h[: n_i - 1].unfold(0, m_, 1) == h[n_i - m_ :]).all(1)
                if h[n_i - m_] < 0 or not hits.any():
                    break
                keys[r] = (m_ << 26) | (int(hits.nonzero()[-1]) + m_)
        s._lk, s._cont2, s._hc2, ed = keys, None, None, (keys & 0x3FFFFFF).long()
        pos = torch.minimum(ed[:, None] + torch.arange(cl, device=keys.device)[None, :] % (ls - ed).clamp_min(1)[:, None], (ls - 1).clamp_min(0)[:, None])
        cs = r2t[req_idx.long()[:, None], pos.long()].long()
        return (keys >> 26) >= th, torch.where(cs > 0, t[cs], 0).clamp_min(0).long()

    def graft_step(self, w, b, win_slots, plen, draft_tok):
        if not w._can_skip_verify_logits(b, b.sampling_info):
            return self.write(win_slots[:, 0], draft_tok[:, 0])
        m, cont = self._prop(w, b, win_slots, draft_tok[:, 0], plen, self.block_size - 1, max(self.min_match, 5))
        draft_tok[:, 1:] = torch.where(m[:, None], cont[:, : draft_tok.shape[1] - 1], draft_tok[:, 1:])
        w._tp_sync.sync(SpecTpSyncSite.DFLASH_ACCEPT_GREEDY, draft_tok)
        return m
# fmt: on
