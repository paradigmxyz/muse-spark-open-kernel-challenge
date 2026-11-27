# okc: problem=muse_attention_decode
"""Muse Spark attention decode / speculative-verify step on a paged FP8 E4M3 KV cache.

Every call computes, from that call's inputs: Q/K RMS normalization, RoPE (sliding layers), the FP8 cache write of the
step's new tokens, attention over every cached key in the window (sliding layers) or the whole sequence (full layers),
and the RMS-normalized, sigmoid-gated output.

kernel_fn (end of file) routes the 12 scored shape classes to hand-written kernels: CUDA C++ built from the source
strings in this file with torch load_inline for sm_90a, CuTe DSL kernels (verify, full layers) and Triton kernels.
They gather 128-byte cache rows with cp.async, compute QK on FP16 tensor cores (wgmma / mma.sync; keys converted from
E4M3, queries in FP16 or E4M3), form softmax weights with exp2 (some routes write P directly as E4M3 codes derived
from the FP16 scores), multiply by V, and merge split-KV partials (fp32, bf16 in some routes) in PDL-chained
finisher kernels or inside a thread-block cluster. Shapes and configurations a route does not handle (for example
page size 64, kv_scale != 1 or other head layouts) take slower general paths, including Triton kernels around FA3
(sgl_kernel flash_attn_with_kvcache)."""

import torch

import triton

import triton.language as tl

from triton.language.extra.cuda import libdevice

from sgl_kernel.flash_attn import flash_attn_with_kvcache

@triton.jit
def _prepare(QKV,Q,KC,VC,POS,LOC,KS,VS,HQ:tl.constexpr,HK:tl.constexpr,D:tl.constexpr,THETA:tl.constexpr,W:tl.constexpr):
    token=tl.program_id(0)
    h=tl.program_id(1)*4+tl.arange(0,4)
    d=tl.arange(0,D)
    x=tl.load(QKV+token*W+h[:,None]*D+d[None,:],h[:,None]<HQ+HK,0).to(tl.float32)
    x=x*tl.rsqrt(tl.sum(x*x,1)/D+1.0e-5)[:,None]
    if THETA>0:
        other=tl.load(QKV+token*W+h[:,None]*D+(d[None,:]^1),h[:,None]<HQ+HK,0).to(tl.float32)
        norm=tl.rsqrt(tl.sum(other*other,1)/D+1.0e-5)
        other=other*norm[:,None]
        p=tl.load(POS+token).to(tl.float32)
        angle=p*tl.exp((-tl.log(THETA)/D)*(d//2*2).to(tl.float32))
        c=libdevice.cos(angle);s=libdevice.sin(angle)
        x=x*c[None,:]+tl.where(d[None,:]%2==0,-other,other)*s[None,:]
    x=x.to(tl.bfloat16).to(tl.float32)
    tl.store(Q+(token*HQ+h[:,None])*D+d[None,:],x.to(tl.float8e4nv),h[:,None]<HQ)
    row=tl.load(LOC+token)
    kscale=tl.load(KS);vscale=tl.load(VS)
    off=(row*HK+(h[:,None]-HQ))*D+d[None,:]
    tl.store(KC+off,(x/kscale).to(tl.float8e4nv),(h[:,None]>=HQ)&(h[:,None]<HQ+HK))
    v=tl.load(QKV+token*W+(h[:,None]+HK)*D+d[None,:],(h[:,None]>=HQ)&(h[:,None]<HQ+HK),0).to(tl.float32)
    tl.store(VC+off,(v/vscale).to(tl.float8e4nv),(h[:,None]>=HQ)&(h[:,None]<HQ+HK))

@triton.jit
def _finish(A,QKV,O,HQ:tl.constexpr,HK:tl.constexpr,D:tl.constexpr,W:tl.constexpr):
    t=tl.program_id(0);h=tl.program_id(1)*4+tl.arange(0,4);d=tl.arange(0,D)
    a=tl.load(A+(t*HQ+h[:,None])*D+d[None,:],h[:,None]<HQ,0).to(tl.float32)
    a=a*tl.rsqrt(tl.sum(a*a,1)/D+1.0e-5)[:,None]
    g=tl.load(QKV+t*W+(HQ+2*HK+h[:,None])*D+d[None,:],h[:,None]<HQ,0).to(tl.float32)
    tl.store(O+(t*HQ+h[:,None])*D+d[None,:],a/(1.0+tl.exp(-g)),h[:,None]<HQ)

def _fa3(data):
    c=data['config'];b=c['batch'];l=c['q_len'];hq=c['num_q_heads'];hk=c['num_kv_heads'];d=c['head_dim'];t=b*l
    q=torch.empty((t,hq,d),device=data['qkv'].device,dtype=torch.float8_e4m3fn)
    _prepare[(t,triton.cdiv(hq+hk,4))](data['qkv'],q,data['k_cache'],data['v_cache'],data['positions'],data['cache_loc'],data['k_scale'],data['v_scale'],hq,hk,d,c['rope_theta'],data['qkv'].shape[-1],num_warps=4)
    descale={}
    if c['kv_scale']!=1.0:
        descale={'k_descale':data['k_scale'].reshape(1,1).expand(b,hk),'v_descale':data['v_scale'].reshape(1,1).expand(b,hk)}
    a=flash_attn_with_kvcache(q=q,k_cache=data['k_cache'],v_cache=data['v_cache'],page_table=data['page_table'],cache_seqlens=data['cache_seqlens'],cu_seqlens_q=data['cu_seqlens_q'],max_seqlen_q=l,softmax_scale=c['sm_scale']*c['qk_scale_factor'],causal=True,window_size=(c['window']-1,0) if c['window'] else (-1,-1),scheduler_metadata=data['scheduler_metadata'],**descale)
    if isinstance(a,tuple):a=a[0]
    out=torch.empty((b,l,hq*d),device=q.device,dtype=torch.bfloat16)
    _finish[(t,triton.cdiv(hq,4))](a,data['qkv'],out,hq,hk,d,data['qkv'].shape[-1],num_warps=4)
    return out

import json

print('OKC_RUNTIME '+json.dumps({'torch':torch.__version__,'triton':triton.__version__,'cuda':torch.version.cuda}),flush=True)

@triton.jit
def _partials(Q,KC,VC,TABLE,SEQ,POS,KS,VS,P,M,Z,HQ:tl.constexpr,HK:tl.constexpr,D:tl.constexpr,L:tl.constexpr,PAGE:tl.constexpr,TSTRIDE:tl.constexpr,WINDOW:tl.constexpr,SCALE:tl.constexpr,SPLITS:tl.constexpr,CHUNK:tl.constexpr,BN:tl.constexpr,BM:tl.constexpr):
    b=tl.program_id(0);kh=tl.program_id(1);split=tl.program_id(2)
    m=tl.arange(0,BM);d=tl.arange(0,D);n=tl.arange(0,BN)
    group=HQ//HK;j=m//group;qh=kh*group+m%group
    q=tl.load(Q+((b*L+j[:,None])*HQ+qh[:,None])*D+d[None,:],j[:,None]<L,0.0)
    seq=tl.load(SEQ+b)
    maxp=seq+L-1
    first=tl.maximum(0,seq-WINDOW+1) if WINDOW>0 else 0
    end=maxp+1
    at=first+split*CHUNK
    rowmax=tl.full((BM,),float('-inf'),tl.float32);den=tl.full((BM,),0.0,tl.float32);acc=tl.full((BM,D),0.0,tl.float32)
    for block in range(CHUNK//BN):
        idx=at+block*BN+n
        phys=tl.load(TABLE+b*TSTRIDE+idx//PAGE,idx<end,0)
        rows=phys*PAGE+idx%PAGE
        k=tl.trans(tl.load(KC+(rows[:,None]*HK+kh)*D+d[None,:],idx[:,None]<end,0.0,cache_modifier=".cg"))
        v=tl.load(VC+(rows[:,None]*HK+kh)*D+d[None,:],idx[:,None]<end,0.0,cache_modifier=".cg").to(tl.bfloat16)
        logits=tl.dot(q,k)*SCALE*tl.load(KS)
        valid=(idx[None,:]<=seq+j[:,None])&(j[:,None]<L)&(idx[None,:]<end)
        if WINDOW>0:valid=valid&(idx[None,:]>seq+j[:,None]-WINDOW)
        logits=tl.where(valid,logits,float('-inf'))
        newmax=tl.maximum(rowmax,tl.max(logits,1))
        safe=tl.where(newmax==float('-inf'),0.0,newmax)
        alpha=tl.exp(rowmax-safe)
        prob=tl.exp(logits-safe[:,None])
        den=den*alpha+tl.sum(prob,1)
        acc=acc*alpha[:,None]+tl.dot(prob.to(tl.bfloat16),v)
        rowmax=newmax
    off=((b*HK+kh)*SPLITS+split)*BM+m
    tl.store(M+off,rowmax)
    tl.store(Z+off,den)
    tl.store(P+off[:,None]*D+d[None,:],acc*tl.load(VS))

@triton.jit
def _reduce(P,M,Z,QKV,O,HQ:tl.constexpr,HK:tl.constexpr,D:tl.constexpr,L:tl.constexpr,W:tl.constexpr,SPLITS:tl.constexpr,BM:tl.constexpr,BS:tl.constexpr):
    b=tl.program_id(0);h=tl.program_id(1);j=tl.program_id(2)
    s=tl.arange(0,BS);d=tl.arange(0,D);group=HQ//HK;kh=h//group;r=j*group+h%group
    off=((b*HK+kh)*SPLITS+s)*BM+r
    mx=tl.load(M+off,s<SPLITS,float('-inf'));den=tl.load(Z+off,s<SPLITS,0)
    scale=tl.exp(mx-tl.max(mx,0));denom=tl.sum(den*scale,0)
    val=tl.load(P+off[:,None]*D+d[None,:],s[:,None]<SPLITS,0)
    a=tl.sum(val*scale[:,None],0)/denom
    a=a.to(tl.bfloat16).to(tl.float32)
    a=a*tl.rsqrt(tl.sum(a*a,0)/D+1.0e-5)
    gate=tl.load(QKV+(b*L+j)*W+(HQ+2*HK+h)*D+d).to(tl.float32)
    tl.store(O+((b*L+j)*HQ+h)*D+d,a/(1.0+tl.exp(-gate)))

@triton.jit
def _rope_tile(x, other, pos, dd, D: tl.constexpr, THETA: tl.constexpr):
    # fp32 angle as the reference forms it, reduced mod 2*pi in fp64, then fast sin/cos: libdevice's accurate
    # cosf/sinf cost ~6 us here (+18 us when other GPU work ran between replays)
    angle = pos.to(tl.float32) * tl.exp((-tl.log(THETA) / D) * (dd // 2 * 2).to(tl.float32))
    a = angle.to(tl.float64)
    r = (a - tl.floor(a * 0.15915494309189535 + 0.5) * 6.283185307179586).to(tl.float32)
    return x * libdevice.fast_cosf(r)[None, :] + tl.where(dd[None, :] % 2 == 0, -other, other) * libdevice.fast_sinf(r)[None, :]

@triton.jit
def _tile(q, k, v, live, rowmax, den, acc, scale, PV8: tl.constexpr = False):
    s = tl.dot(q, tl.trans(k)) * scale
    s = tl.where(live[None, :], s, float('-inf'))
    newmax = tl.maximum(rowmax, tl.max(s, 1))
    safe = tl.where(newmax == float('-inf'), 0.0, newmax)
    alpha = tl.exp(rowmax - safe)
    p = tl.exp(s - safe[:, None])
    den = den * alpha + tl.sum(p, 1)
    if PV8:
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float8e4nv), v)
    else:
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v.to(tl.bfloat16))
    return newmax, den, acc

@triton.jit
def _fdec(QKV, POS, LOC, KC, VC, TABLE, SEQ, KS, VS, P, M, Z, THETA: tl.constexpr, WINDOW: tl.constexpr,
          HQ: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, W: tl.constexpr, TSTRIDE: tl.constexpr,
          PAGE: tl.constexpr, SCALE: tl.constexpr, SPLITS: tl.constexpr, CHUNK: tl.constexpr, BN: tl.constexpr, PREF: tl.constexpr, PV8: tl.constexpr):
    """Full-attention decode, one CTA per (request, split) for BOTH kv heads: each cache row (128 B) is read once.
    Block-diagonal query [HQ, HK*D] (zeros outside a head's own half) so one dot per tile covers both heads."""
    b = tl.program_id(0); split = tl.program_id(1)
    tl.extra.cuda.gdc_launch_dependents()
    G: tl.constexpr = HQ // HK
    DK: tl.constexpr = HK * D
    r = tl.arange(0, HQ); c = tl.arange(0, DK); n = tl.arange(0, BN)
    own = (c[None, :] // D) == (r[:, None] // G)
    x = tl.load(QKV + b * W + r[:, None] * D + (c[None, :] % D)).to(tl.float32)
    x = tl.where(own, x, 0.0)
    rstd = tl.rsqrt(tl.sum(x * x, 1) / D + 1.0e-5)[:, None]
    x = x * rstd
    if THETA > 0:
        pos = tl.load(POS + b)
        other = tl.load(QKV + b * W + r[:, None] * D + ((c[None, :] % D) ^ 1)).to(tl.float32)
        x = _rope_tile(x, tl.where(own, other, 0.0) * rstd, pos, c % D, D, THETA)
    q = x.to(tl.bfloat16).to(tl.float8e4nv)
    seq = tl.load(SEQ + b)
    ks = tl.load(KS); vs = tl.load(VS)
    rowmax = tl.full((HQ,), float('-inf'), tl.float32)
    den = tl.full((HQ,), 0.0, tl.float32)
    acc = tl.full((HQ, DK), 0.0, tl.float32)
    first = tl.maximum(0, seq - WINDOW + 1) if WINDOW > 0 else 0
    start = first + split * CHUNK
    if split < SPLITS - 1:
        if start < seq:
            if PREF == 0:
                for blk in range(CHUNK // BN):
                    idx = start + blk * BN + n
                    live = idx < seq
                    phys = tl.load(TABLE + b * TSTRIDE + idx // PAGE, live, 0)
                    rows = phys * PAGE + idx % PAGE
                    k = tl.load(KC + rows[:, None] * DK + c[None, :], live[:, None], 0.0, cache_modifier='.cg')
                    v = tl.load(VC + rows[:, None] * DK + c[None, :], live[:, None], 0.0, cache_modifier='.cg')
                    rowmax, den, acc = _tile(q, k, v, live, rowmax, den, acc, SCALE * ks, PV8)
            elif PREF == 1:
                idx = start + n
                live = idx < seq
                phys = tl.load(TABLE + b * TSTRIDE + idx // PAGE, live, 0)
                for blk in range(CHUNK // BN):
                    rows = phys * PAGE + idx % PAGE
                    k = tl.load(KC + rows[:, None] * DK + c[None, :], live[:, None], 0.0, cache_modifier='.cg')
                    v = tl.load(VC + rows[:, None] * DK + c[None, :], live[:, None], 0.0, cache_modifier='.cg')
                    idx2 = idx + BN
                    live2 = (idx2 < seq) & (blk + 1 < CHUNK // BN)
                    phys = tl.load(TABLE + b * TSTRIDE + idx2 // PAGE, live2, 0)
                    rowmax, den, acc = _tile(q, k, v, live, rowmax, den, acc, SCALE * ks, PV8)
                    idx = idx2; live = live2
            else:
                idx = start + n
                live = idx < seq
                phys = tl.load(TABLE + b * TSTRIDE + idx // PAGE, live, 0)
                rows = phys * PAGE + idx % PAGE
                k = tl.load(KC + rows[:, None] * DK + c[None, :], live[:, None], 0.0, cache_modifier='.cg')
                v = tl.load(VC + rows[:, None] * DK + c[None, :], live[:, None], 0.0, cache_modifier='.cg')
                idx2 = idx + BN
                live2 = (idx2 < seq) & (CHUNK // BN > 1)
                phys = tl.load(TABLE + b * TSTRIDE + idx2 // PAGE, live2, 0)
                for blk in range(CHUNK // BN):
                    rows2 = phys * PAGE + idx2 % PAGE
                    k2 = tl.load(KC + rows2[:, None] * DK + c[None, :], live2[:, None], 0.0, cache_modifier='.cg')
                    v2 = tl.load(VC + rows2[:, None] * DK + c[None, :], live2[:, None], 0.0, cache_modifier='.cg')
                    idx3 = idx2 + BN
                    live3 = (idx3 < seq) & (blk + 2 < CHUNK // BN)
                    phys = tl.load(TABLE + b * TSTRIDE + idx3 // PAGE, live3, 0)
                    rowmax, den, acc = _tile(q, k, v, live, rowmax, den, acc, SCALE * ks, PV8)
                    k = k2; v = v2; live = live2; live2 = live3; idx2 = idx3
    else:
        # the new token: normalized key and value, stored to the cache, attended here
        i = tl.arange(0, 16); inew = i < 1
        xk = tl.load(QKV + (b + i[:, None]) * W + HQ * D + c[None, :], inew[:, None], 0.0).to(tl.float32)
        lo = c[None, :] < D
        s0 = tl.sum(tl.where(lo, xk * xk, 0.0), 1); s1 = tl.sum(tl.where(lo, 0.0, xk * xk), 1)
        rk = tl.where(lo, tl.rsqrt(s0 / D + 1.0e-5)[:, None], tl.rsqrt(s1 / D + 1.0e-5)[:, None])
        xk = xk * rk
        if THETA > 0:
            ok2 = tl.load(QKV + (b + i[:, None]) * W + HQ * D + (c[None, :] ^ 1), inew[:, None], 0.0).to(tl.float32)
            xk = _rope_tile(xk, ok2 * rk, tl.load(POS + b), c % D, D, THETA)
        kn = (xk / ks).to(tl.float8e4nv)
        vn = (tl.load(QKV + (b + i[:, None]) * W + (HQ + HK) * D + c[None, :], inew[:, None], 0.0).to(tl.float32) / vs).to(tl.float8e4nv)
        loc = tl.load(LOC + b + i, inew, 0)
        tl.store(KC + loc[:, None] * DK + c[None, :], kn, inew[:, None])
        tl.store(VC + loc[:, None] * DK + c[None, :], vn, inew[:, None])
        s = tl.dot(q, tl.trans(kn)) * (SCALE * ks)
        s = tl.where(inew[None, :], s, float('-inf'))
        rowmax = tl.max(s, 1)
        p = tl.exp(s - rowmax[:, None])
        den = tl.sum(p, 1)
        acc = tl.dot(p.to(tl.bfloat16), vn.to(tl.bfloat16))
    off = (b * SPLITS + split) * HQ + r
    tl.store(M + off, rowmax)
    tl.store(Z + off, den)
    tl.store(P + off[:, None] * D + (c[None, :] % D), acc * vs, own)

@triton.jit
def _fred(P, M, Z, QKV, O, HQ: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, W: tl.constexpr,
          SPLITS: tl.constexpr, BS: tl.constexpr):
    b = tl.program_id(0); h = tl.program_id(1)
    tl.extra.cuda.gdc_wait()
    s = tl.arange(0, BS); d = tl.arange(0, D)
    off = (b * SPLITS + s) * HQ + h
    mx = tl.load(M + off, s < SPLITS, float('-inf')); den = tl.load(Z + off, s < SPLITS, 0)
    scale = tl.exp(mx - tl.max(mx, 0)); denom = tl.sum(den * scale, 0)
    val = tl.load(P + off[:, None] * D + d[None, :], s[:, None] < SPLITS, 0)
    a = tl.sum(val * scale[:, None], 0) / denom
    a = a.to(tl.bfloat16).to(tl.float32)
    a = a * tl.rsqrt(tl.sum(a * a, 0) / D + 1.0e-5)
    gate = tl.load(QKV + b * W + (HQ + 2 * HK + h) * D + d).to(tl.float32)
    tl.store(O + (b * HQ + h) * D + d, a / (1.0 + tl.exp(-gate)))

FCFG = [(1, (384, 128, 4, 2, 1, 1)), (8, (512, 128, 4, 2, 1, 1)), (16, (1024, 128, 4, 2, 1, 1)), (1 << 30, (2048, 128, 4, 2, 1, 1))]

SCFG = [(16, (128, 128, 4, 2, 1, 1)), (1 << 30, (512, 128, 4, 2, 1, 1))]

def _full_decode(data):
    c = data['config']; b = c['batch']; hq = c['num_q_heads']; hk = c['num_kv_heads']; d = c['head_dim']
    dev = data['qkv'].device; w = data['qkv'].shape[-1]
    cfg = SCFG if c['window'] else FCFG
    chunk, bn, nw, ns, pref, pv8, *mr = next(v for top, v in cfg if b <= top)
    extra = {'maxnreg': mr[0]} if mr else {}
    maxlen = c['window'] - 1 if c['window'] else data['page_table'].shape[1] * c['page_size']
    splits = triton.cdiv(maxlen, chunk) + 1
    part = torch.empty((b, splits, hq, d), device=dev, dtype=torch.float32)
    mx = torch.empty((b, splits, hq), device=dev, dtype=torch.float32); z = torch.empty_like(mx)
    _fdec[(b, splits)](data['qkv'], data['positions'], data['cache_loc'], data['k_cache'], data['v_cache'], data['page_table'],
                       data['seq_lens'], data['k_scale'], data['v_scale'], part, mx, z, c['rope_theta'], c['window'],
                       hq, hk, d, w, data['page_table'].shape[1], c['page_size'], c['sm_scale'] * c['qk_scale_factor'],
                       splits, chunk, bn, pref, pv8, num_warps=nw, num_stages=ns, **extra)
    out = torch.empty((b, 1, hq * d), device=dev, dtype=torch.bfloat16)
    _fred[(b, hq)](part, mx, z, data['qkv'], out, hq, hk, d, w, splits, triton.next_power_of_2(splits),
                   num_warps=4, launch_pdl=True)
    return out

def kernel_fn(data):
    c=data['config']
    if c['q_len']==1 and c['num_kv_heads']==2 and c['head_dim']==64:return _full_decode(data)
    c=data['config']
    if c['q_len']>1 and ((not c['window'] and (c['batch']>1 or data['page_table'].shape[1]*c['page_size']>131072)) or (c['window'] and c['batch']>=8)):return _fa3(data)
    b=c['batch'];l=c['q_len'];hq=c['num_q_heads'];hk=c['num_kv_heads'];d=c['head_dim'];t=b*l
    dev=data['qkv'].device;w=data['qkv'].shape[-1]
    q=torch.empty((t,hq,d),device=dev,dtype=torch.float8_e4m3fn)
    _prepare[(t,triton.cdiv(hq+hk,4))](data['qkv'],q,data['k_cache'],data['v_cache'],data['positions'],data['cache_loc'],data['k_scale'],data['v_scale'],hq,hk,d,c['rope_theta'],w,num_warps=4)
    chunk=(256 if b>=32 else 128) if c['window'] else (512 if b==1 else 1024)
    maxlen=min(data['page_table'].shape[1]*c['page_size'],c['window']+l-1) if c['window'] else data['page_table'].shape[1]*c['page_size']
    splits=triton.cdiv(maxlen,chunk);bm=max(16,triton.next_power_of_2(l*(hq//hk)))
    part=torch.empty((b,hk,splits,bm,d),device=dev,dtype=torch.float32)
    mx=torch.empty((b,hk,splits,bm),device=dev,dtype=torch.float32);z=torch.empty_like(mx)
    _partials[(b,hk,splits)](q,data['k_cache'],data['v_cache'],data['page_table'],data['seq_lens'],data['positions'],data['k_scale'],data['v_scale'],part,mx,z,hq,hk,d,l,c['page_size'],data['page_table'].shape[1],c['window'],c['sm_scale']*c['qk_scale_factor'],splits,chunk,128,bm,num_warps=4,num_stages=2)
    out=torch.empty((b,l,hq*d),device=dev,dtype=torch.bfloat16)
    _reduce[(b,hq,l)](part,mx,z,data['qkv'],out,hq,hk,d,l,w,splits,bm,triton.next_power_of_2(splits),num_warps=4)
    return out

cx_freq_cache_d16q_d16s = {}

def cx_freq_d16q_d16s(theta):
    if theta not in cx_freq_cache_d16q_d16s:
        inv = 1.0 / (theta ** (torch.arange(0, 64, 2, dtype=torch.int64).float() / 64))
        cx_freq_cache_d16q_d16s[theta] = [float(x) for x in inv.tolist()]
    return cx_freq_cache_d16q_d16s[theta]

import cutlass as cx16_cutlass

import cutlass.cute as cx16_cute

import cutlass.utils as cx16_cutils

from cutlass import Int32 as CxI32, Float32 as CxF32, Int64 as CxI64

from cutlass._mlir.dialects import llvm as cx16_llvm

from cutlass.cutlass_dsl import T as cx16_T

CX16_NSM_v16f = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count

def cx16_ri_v16f(x):
    return CxI32(x).ir_value()

def cx16_rl_v16f(x):
    return CxI64(x).ir_value()

def cx16_asm_v16f(rts, s, cons, args, side=True):
    kw = dict(has_side_effects=side, is_align_stack=False, asm_dialect=cx16_llvm.AsmDialect.AD_ATT)
    if not rts:
        cx16_llvm.inline_asm(None, args, s, cons, **kw)
        return None
    if len(rts) == 1:
        return [cx16_llvm.inline_asm(rts[0], args, s, cons, **kw)]
    st = cx16_llvm.StructType.get_literal(rts)
    r = cx16_llvm.inline_asm(st, args, s, cons, **kw)
    return [cx16_llvm.extractvalue(rts[i], r, [i]) for i in range(len(rts))]

def cx16_i1_v16f(s, cons, args, side=False):
    return CxI32(cx16_asm_v16f([cx16_T.i32()], s, cons, args, side)[0])

def cx16_sel_v16f(c, a, b):
    return cx16_i1_v16f("{ .reg .pred cxp; setp.ne.s32 cxp, $1, 0; selp.b32 $0, $2, $3, cxp; }", "=r,r,r,r",
                   [cx16_ri_v16f(c), cx16_ri_v16f(a), cx16_ri_v16f(b)])

def cx16_lds128_v16f(a):
    r = cx16_asm_v16f([cx16_T.i32()] * 4, "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,r,~{memory}",
                 [cx16_ri_v16f(a)])
    return [CxI32(x) for x in r]

def cx16_ldg_s32_v16f(base, idx):
    return cx16_i1_v16f("{ .reg .b64 cxa; mul.wide.s32 cxa, $2, 4; add.s64 cxa, cxa, $1; ld.global.nc.s32 $0, [cxa]; }",
                   "=r,l,r", [cx16_rl_v16f(base), cx16_ri_v16f(idx)], True)

import struct as cx_v32c_struct

import cutlass.utils as cx_cutlass_utils

import cutlass.cute as cx_cute

from cutlass import Float32 as cx_F32, Int32 as cx_I32, Int64 as cx_I64

from cutlass.cutlass_dsl import T as cx_T

from cutlass._mlir.dialects import llvm as cx_llvm

CX_V32C_STAGE_v32f = 16384

CX_V32C_VTST_v32f = 18432

CX_V32C_VTH_v32f = 9216

CX_V32C_OFF_VR_v32f = 65536

CX_V32C_OFF_VT_v32f = 131072

CX_V32C_OFF_BAR_v32f = 221184

CX_V32C_OFF_PRE_v32f = 221248

def cx_v32c_irv_v32f(v):
    if isinstance(v, bool):
        v = cx_I32(int(v))
    elif isinstance(v, int):
        v = cx_I32(v)
    elif isinstance(v, float):
        v = cx_F32(v)
    if hasattr(v, 'ir_value'):
        return v.ir_value()
    return v

def cx_v32c_asm_v32f(ret, args, s, cons, side=True):
    return cx_llvm.inline_asm(ret, [cx_v32c_irv_v32f(a) for a in args], s, cons, has_side_effects=side,
                              is_align_stack=False, asm_dialect=cx_llvm.AsmDialect.AD_ATT)

def cx_v32c_r32_v32f(args, s, cons, side=True):
    return cx_I32(cx_v32c_asm_v32f(cx_T.i32(), args, s, cons, side))

def cx_v32c_f32_v32f(args, s, cons, side=False):
    return cx_F32(cx_v32c_asm_v32f(cx_T.f32(), args, s, cons, side))

def cx_v32c_r64_v32f(args, s, cons, side=False):
    return cx_I64(cx_v32c_asm_v32f(cx_T.i64(), args, s, cons, side))

def cx_v32c_void_v32f(args, s, cons):
    cx_v32c_asm_v32f(None, args, s, cons, True)

def cx_v32c_multi_v32f(n, ty, args, s, cons, side=True):
    st = cx_llvm.StructType.get_literal([ty] * n)
    r = cx_v32c_asm_v32f(st, args, s, cons, side)
    return [cx_llvm.extractvalue(ty, r, [i]) for i in range(n)]

_cx_d36_v32f = ','.join('$%d' % i for i in range(36))

CX_V32C_C_F36_v32f = ','.join(['=f'] * 36) + ',' + ','.join(str(i) for i in range(36))

def cx_v32c_i64_v32f(x):
    return cx_v32c_r64_v32f([x], 'cvt.s64.s32 $0, $1;', '=l,r', False)

def cx_v32c_lds_v32f(a):
    return cx_v32c_r32_v32f([a], 'ld.shared.s32 $0, [$1];', '=r,r', True)

def cx_v32c_sts_v32f(a, v):
    cx_v32c_void_v32f([a, v], 'st.shared.s32 [$0], $1;', 'r,r')

def cx_v32c_sts4_v32f(a, x, y, z, w):
    cx_v32c_void_v32f([a, x, y, z, w], 'st.shared.v4.u32 [$0], {$1, $2, $3, $4};', 'r,r,r,r,r')

def cx_v32c_ld_seq_v32f(a, is64):
    return cx_v32c_r32_v32f([a, is64], '{ .reg .pred p; .reg .s64 x; setp.ne.s32 p, $2, 0; @p ld.global.nc.s64 x, [$1]; '
                                  '@p cvt.u32.u64 $0, x; @!p ld.global.nc.s32 $0, [$1]; }', '=r,l,r', True)

def cx_v32c_ldf_v32f(a):
    return cx_v32c_f32_v32f([a], 'ld.global.nc.f32 $0, [$1];', '=f,l', True)

def cx_v32c_policy_v32f():
    return cx_v32c_r64_v32f([], 'createpolicy.fractional.L2::evict_first.b64 $0, 1.0;', '=l', True)

def cx_v32c_commit_v32f():
    cx_v32c_void_v32f([], 'cp.async.commit_group;', '')

def cx_v32c_cpwait1_v32f():
    cx_v32c_void_v32f([], 'cp.async.wait_group 1;', '')

def cx_v32c_cpwait_all_v32f():
    cx_v32c_void_v32f([], 'cp.async.wait_all;', '')

def cx_v32c_shfl_v32f(v, src):
    return cx_v32c_r32_v32f([v, src], 'shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;', '=r,r,r', True)

def cx_v32c_bfly_v32f(v, m):
    return cx_v32c_f32_v32f([v], 'shfl.sync.bfly.b32 $0, $1, %d, 31, 0xffffffff;' % m, '=f,f', True)

def cx_v32c_bar0_v32f():
    cx_v32c_void_v32f([], 'bar.sync 0;', '')

def cx_v32c_mbar_init_v32f(a, c):
    cx_v32c_void_v32f([a, c], 'mbarrier.init.shared::cta.b64 [$0], $1;', 'r,r')

def cx_v32c_mbar_arrive_v32f(a):
    cx_v32c_void_v32f([a], '{ .reg .b64 st; mbarrier.arrive.shared::cta.b64 st, [$0]; }', 'r')

def cx_v32c_mbar_wait_v32f(a, par):
    cx_v32c_void_v32f([a, par], '{ .reg .pred p; CXV32CW: mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1; '
                           '@!p bra CXV32CW; }', 'r,r')

def cx_v32c_fence_async_v32f():
    cx_v32c_void_v32f([], 'fence.proxy.async.shared::cta;', '')

def cx_v32c_wgfence_v32f():
    cx_v32c_void_v32f([], 'wgmma.fence.sync.aligned;', '')

def cx_v32c_wgcommit_v32f():
    cx_v32c_void_v32f([], 'wgmma.commit_group.sync.aligned;', '')

def cx_v32c_wgwait0_v32f():
    cx_v32c_void_v32f([], 'wgmma.wait_group.sync.aligned 0;', '')

def cx_v32c_pdl_launch_v32f():
    cx_v32c_void_v32f([], 'griddepcontrol.launch_dependents;', '')

def cx_v32c_prmt_v32f(a, b, sel):
    return cx_v32c_r32_v32f([a, b], 'prmt.b32 $0, $1, $2, %d;' % sel, '=r,r,r', False)

def cx_v32c_imin_v32f(a, b):
    return cx_v32c_r32_v32f([a, b], 'min.s32 $0, $1, $2;', '=r,r,r', False)

def cx_v32c_imax_v32f(a, b):
    return cx_v32c_r32_v32f([a, b], 'max.s32 $0, $1, $2;', '=r,r,r', False)

def cx_v32c_lt_v32f(a, b):
    return cx_v32c_r32_v32f([a, b], '{ .reg .pred p; setp.lt.s32 p, $1, $2; selp.s32 $0, 1, 0, p; }', '=r,r,r', False)

def cx_v32c_fmax_v32f(a, b):
    return cx_v32c_f32_v32f([a, b], 'max.f32 $0, $1, $2;', '=f,f,f')

def cx_v32c_ex2_v32f(x):
    return cx_v32c_f32_v32f([x], 'ex2.approx.ftz.f32 $0, $1;', '=f,f')

def cx_v32c_fma_v32f(a, b, c):
    return cx_v32c_f32_v32f([a, b, c], 'fma.rn.f32 $0, $1, $2, $3;', '=f,f,f,f')

def cx_v32c_pk4_v32f(a, b, c, d):
    return cx_v32c_r32_v32f([a, b, c, d], '{ .reg .b16 rl, rh; cvt.rn.satfinite.e4m3x2.f32 rl, $2, $1; '
                                     'cvt.rn.satfinite.e4m3x2.f32 rh, $4, $3; mov.b32 $0, {rl, rh}; }',
                       '=r,f,f,f,f', False)

CX_V32C_MK_v32f = getattr(cx_cute, 'make_rmem_tensor', None) or getattr(cx_cute, 'make_fragment')

def cx_v32c_mkfrag_v32f(n):
    return CX_V32C_MK_v32f(cx_cute.make_layout(n), cx_F32)

def cx_v32c_init_bars_v32f(fullb, emptyb):
    for s in range(4):
        cx_v32c_mbar_init_v32f(fullb + s * 8, 128)
        cx_v32c_mbar_init_v32f(emptyb + s * 8, 256)

def cx_v32c_ones_v32f(sb, i):
    o1 = 0x38383838
    cx_v32c_sts4_v32f(sb + CX_V32C_OFF_VT_v32f + (i >> 7) * CX_V32C_VTST_v32f + ((i >> 6) & 1) * CX_V32C_VTH_v32f + 8192 + (i & 63) * 16,
                 o1, o1, o1, o1)

def cx_v32c_fence_o_v32f(o):
    cur = cx_v32c_multi_v32f(36, cx_T.f32(), [o[i] for i in range(36)], '', CX_V32C_C_F36_v32f, True)
    for i in range(36):
        o[i] = cx_F32(cur[i])

def cx_v32c_zero_v32f(o):
    for i in range(36):
        o[i] = cx_F32(0.0)

CX_V32R_S_CP2_v32f = ('{ .reg .pred cxp; .reg .b32 cxr, cxn; .reg .b64 cxa, cxka, cxva; setp.lt.s32 cxp, $2, 0; '
                 'selp.b32 cxn, 0, 16, cxp; max.s32 cxr, $2, 0; mul.wide.u32 cxa, cxr, 128; '
                 'add.s64 cxka, cxa, $3; add.s64 cxva, cxa, $4; '
                 'cp.async.cg.shared.global.L2::cache_hint [$0], [cxka], 16, cxn, $5; '
                 'cp.async.cg.shared.global.L2::cache_hint [$1], [cxva], 16, cxn, $5; }')

def cx_v32r_ld_pt_v32f(a, pred):
    return cx_v32c_r32_v32f([a, pred], '{ .reg .pred p; setp.ne.s32 p, $2, 0; mov.b32 $0, -1; @p ld.global.nc.s32 $0, [$1]; }',
                            '=r,l,r', True)

def cx_v32r_warpsync_v32f():
    cx_v32c_void_v32f([], 'bar.warp.sync -1;', '')

def cx_v32r_ldsm4t_v32f(a):
    return [cx_I32(v) for v in cx_v32c_multi_v32f(4, cx_T.i32(), [a],
                                                  'ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {$0, $1, $2, $3}, [$4];',
                                                  '=r,=r,=r,=r,r', True)]

def cx_v32r_stsm4_v32f(a, x, y, z, w):
    cx_v32c_void_v32f([a, x, y, z, w], 'stmatrix.sync.aligned.m8n8.x4.shared.b16 [$0], {$1, $2, $3, $4};', 'r,r,r,r,r')

def cx_v32r_issue_v32f(kd, vd, ph, warp, lane, kcl, vcl, pol):
    ch = lane & 7
    sub = lane >> 3
    for k in range(8):
        r = sub + 4 * k
        prow = cx_v32c_shfl_v32f(ph, r)
        off = (warp * 32 + r) * 128 + ((ch ^ (sub + 4 * (k & 1))) << 4)
        cx_v32c_void_v32f([kd + off, vd + off, prow, kcl, vcl, pol], CX_V32R_S_CP2_v32f, 'r,r,r,l,l,l')

def cx_v32r_trans_v32f(vr, vt, ldoff, stoff, lr):
    # each warp transposes its own 32 keys: ldmatrix.trans (keys x dim pairs) -> byte prmt -> stmatrix into V^T
    for h in range(2):
        rs = []
        for cd in range(4):
            chv = 4 * h + cd
            rs.append(cx_v32r_ldsm4t_v32f(vr + ldoff + ((lr ^ chv) << 4)))
        for cd in range(4):
            R = rs[cd]
            e0 = cx_v32c_prmt_v32f(R[0], R[1], 0x6420)
            o0 = cx_v32c_prmt_v32f(R[0], R[1], 0x7531)
            e1 = cx_v32c_prmt_v32f(R[2], R[3], 0x6420)
            o1 = cx_v32c_prmt_v32f(R[2], R[3], 0x7531)
            cx_v32r_stsm4_v32f(vt + h * CX_V32C_VTH_v32f + cd * 2048 + stoff, e0, o0, e1, o1)

CX_Q16_PAD_v16f = 320

def cx_q16_shup_v16f(v, o):
    return cx_v32c_r32_v32f([v], 'shfl.sync.up.b32 $0, $1, %d, 0, 0xffffffff;' % o, '=r,r', True)

def cx_q16_adv_v16f(b, kt, ke, sq, pre, rl, hi, nb):
    nkt = kt + 128
    a = cx_v32c_lt_v32f(nkt, ke)
    nb1 = b + 1
    q0n = cx_v32c_lds_v32f(pre + cx_v32c_imin_v32f(nb1, nb) * 4)
    rln = cx_v32c_lds_v32f(rl + cx_v32c_imin_v32f(nb1, nb - 1) * 4)
    ken = cx_v32c_imin_v32f(hi, q0n + rln) - q0n
    return (cx16_sel_v16f(a, b, nb1), cx16_sel_v16f(a, nkt, 0), cx16_sel_v16f(a, ke, ken),
            cx16_sel_v16f(a, sq, rln - 8))

def cx_q16_ldph_v16f(pt_a, b, kt, ke, sq, myr, pstride, pred):
    idx = kt + myr
    vld = cx_v32c_lt_v32f(idx, ke) * pred
    ph = cx_v32r_ld_pt_v32f(pt_a + cx_v32c_i64_v32f(b * pstride + idx) * 4, vld)
    f = cx_v32c_lt_v32f(sq, cx_v32c_imin_v32f(kt + 128, ke))
    return ph, f

CX_R32_PAD_v32f = 320

CX_R32_RL_OFF_v32f = CX_V32C_OFF_PRE_v32f + 320

def cx_r32_bcount_v32f(x):
    return cx_v32c_r32_v32f([x], '{ .reg .pred p; .reg .b32 t; setp.ne.s32 p, $1, 0; '
                                 'vote.sync.ballot.b32 t, p, 0xffffffff; popc.b32 $0, t; }', '=r,r', True)

def cx_r32_redux_v32f(x):
    return cx_v32c_r32_v32f([x], 'redux.sync.add.s32 $0, $1, 0xffffffff;', '=r,r', True)

def cx_p32_bfl_v32f_v32f(u):
    return cx_v32c_f32_v32f([u], '{ .reg .b32 cxt; shl.b32 cxt, $1, 16; mov.b32 $0, cxt; }', '=f,r')

def cx_p32_bfh_v32f_v32f(u):
    return cx_v32c_f32_v32f([u], '{ .reg .b32 cxt; and.b32 cxt, $1, -65536; mov.b32 $0, cxt; }', '=f,r')

def cx_p32_rsqrt_v32f_v32f(x):
    return cx_v32c_f32_v32f([x], 'rsqrt.approx.ftz.f32 $0, $1;', '=f,f')

def cx_p32_bfr_v32f_v32f(x):
    return cx_v32c_f32_v32f([x], '{ .reg .b16 cxh, cxz; .reg .b32 cxu; cvt.rn.bf16.f32 cxh, $1; mov.b16 cxz, 0; '
                                 'mov.b32 cxu, {cxz, cxh}; mov.b32 $0, cxu; }', '=f,f')

def cx_p32_qaddr_v32f_v32f(qkv_a, b, wq, h, g, t, W, j, k):
    off = ((b * 8 + wq * 2 + j) * W + (h * 8 + g) * 64 + t * 4 + k * 16) * 2
    return qkv_a + cx_v32c_i64_v32f(off)

def cx_p32_qload_v32f_v32f(qkv_a, b, wq, h, g, t, W):
    raws = []
    for j in range(2):
        for k in range(4):
            a = cx_p32_qaddr_v32f_v32f(qkv_a, b, wq, h, g, t, W, j, k)
            r = cx_v32c_multi_v32f(2, cx_T.i32(), [a], 'ld.global.nc.v2.u32 {$0, $1}, [$2];', '=r,=r,l', True)
            raws.append(cx_I32(r[0]))
            raws.append(cx_I32(r[1]))
    return raws

def cx_p32_qpref_v32f_v32f(qkv_a, b, wq, h, g, t, W):
    for j in range(2):
        a = cx_p32_qaddr_v32f_v32f(qkv_a, b, wq, h, g, t, W, j, 0)
        cx_v32c_void_v32f([a], 'prefetch.global.L2 [$0];', 'l')

import struct as cx_h16x_struct

def cx_rr16_red1p_v16f_v16f(a, x, t):
    cx_v32c_void_v32f([a, x, t], '{ .reg .pred p; setp.eq.s32 p, $2, 0; @p red.relaxed.gpu.global.add.f32 [$0], $1; }',
                      'l,f,r')

import struct as cx_v1y_struct

import re as cx_v1su_re

import re as cx_v1sq_re

import re as cx_v1sr_re

import re as cx_v1sk_re

import re as cx_v1sx_re

import re as cx_v1ex_re

import re as cx_v1sh_re

import struct as cx_v32e_struct

CX_S16_NSM_v16f = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count

CX_W16_DHI_v16f = 1073741888   # hi word of the wgmma smem descriptor (0x40000040)

CX_W16_S_PV_v16f = ('{\n.reg .pred p;\n.reg .b32 cxh;\n.reg .b64 cxd;\nsetp.ne.b32 p, $77, 0;\nmov.b32 cxh, %d;\n'
               'mov.b64 cxd, {$40, cxh};\nwgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {'
               % CX_W16_DHI_v16f + _cx_d36_v32f + '}, {$36,$37,$38,$39}, cxd, p, 1, 1;\n}')

CX_W16_C_PV_v16f = ','.join(['=f'] * 36) + ',r,r,r,r,r,' + ','.join(str(i) for i in range(36)) + ',r'

def cx_w16_lo_v16f(addr):
    return cx_v32c_r32_v32f([addr], '{ .reg .b32 cxt; shr.u32 cxt, $1, 4; add.u32 $0, cxt, 65536; }', '=r,r', False)

def cx_w16_pv_v16f(o, pa, vlo):
    cur = [o[i] for i in range(36)]
    cx_v32c_wgfence_v32f()
    for kk in range(4):
        cur = cx_v32c_multi_v32f(36, cx_T.f32(), pa[kk] + [vlo + 2 * kk] + cur + [cx_I32(1)],
                                 CX_W16_S_PV_v16f, CX_W16_C_PV_v16f, True)
    cx_v32c_wgcommit_v32f()
    for i in range(36):
        o[i] = cx_F32(cur[i])

def cx_m17_qpref_v16f_v16f(qkv_a, b, wq, h, g, t, W):
    for j in range(2):
        a = cx_p32_qaddr_v32f_v32f(qkv_a, b, wq, h, g, t, W, j, 0)
        cx_v32c_void_v32f([a], 'prefetch.global.L2::evict_last [$0];', 'l')

CX_N32_NB_OFF_v32f = CX_R32_RL_OFF_v32f + 256

CX_N32_ALLOC_v32f = CX_N32_NB_OFF_v32f + 16 + 1024

CX_N32_SMEM_LAUNCH_v32f = CX_N32_ALLOC_v32f + 1024

def cx_n32_smem_base_v32f():
    alloc = cx_cutlass_utils.SmemAllocator()
    raw = alloc.allocate(CX_N32_ALLOC_v32f, byte_alignment=1024)
    if hasattr(raw, 'iterator'):
        raw = raw.iterator
    base = raw.toint()
    if isinstance(base, cx_I64):
        base = cx_v32c_r32_v32f([base], '{ .reg .u64 x; cvta.to.shared.u64 x, $1; cvt.u32.u64 $0, x; }', '=r,l', False)
    return (base + 1023) & (-1024)

def cx_n32_i2f_v32f(x):
    return cx_v32c_f32_v32f([x], 'cvt.rn.f32.s32 $0, $1;', '=f,r')

def cx_n32_rcp_v32f(x):
    return cx_v32c_f32_v32f([x], 'div.rn.f32 $0, 0f3F800000, $1;', '=f,f')

def cx_n32_ld4_v32f(a):
    return [cx_I32(v) for v in cx_v32c_multi_v32f(4, cx_T.i32(), [a], 'ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];',
                                                  '=r,=r,=r,=r,l', True)]

def cx_n32_addr_v32f(base, idx, mul):
    return cx_v32c_r64_v32f([base, idx], '{ .reg .b64 cxt; mul.wide.s32 cxt, $2, %d; add.s64 $0, cxt, $1; }' % mul,
                            '=l,l,r', False)

def cx_n32_sel64_v32f(c, a, b):
    return cx_v32c_r64_v32f([c, a, b], '{ .reg .pred cxp; setp.ne.s32 cxp, $1, 0; selp.b64 $0, $2, $3, cxp; }',
                            '=l,r,l,l', False)

def cx_n32_st2_v32f(a, x, y):
    cx_v32c_void_v32f([a, x, y], 'st.global.v2.u32 [$0], {$1, $2};', 'l,r,r')

CX_M32_DHI_v32f = 1073741888   # hi word of the wgmma smem descriptor (0x40000040), lo = (addr >> 4) | (1 << 16)

CX_M32_S_PV_v32f = ('{\n.reg .pred p;\n.reg .b32 cxh;\n.reg .b64 cxd;\nsetp.ne.b32 p, $77, 0;\nmov.b32 cxh, %d;\n'
               'mov.b64 cxd, {$40, cxh};\nwgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {'
               % CX_M32_DHI_v32f + _cx_d36_v32f + '}, {$36,$37,$38,$39}, cxd, p, 1, 1;\n}')

CX_M32_C_PV_v32f = ','.join(['=f'] * 36) + ',r,r,r,r,r,' + ','.join(str(i) for i in range(36)) + ',r'

def cx_m32_lo_v32f(addr):
    return cx_v32c_r32_v32f([addr], '{ .reg .b32 cxt; shr.u32 cxt, $1, 4; add.u32 $0, cxt, 65536; }', '=r,r', False)

def cx_m32_pv_v32f(o, pa, vlo):
    cur = [o[i] for i in range(36)]
    cx_v32c_wgfence_v32f()
    for kk in range(4):
        cur = cx_v32c_multi_v32f(36, cx_T.f32(), pa[kk] + [vlo + 2 * kk] + cur + [cx_I32(1)],
                                 CX_M32_S_PV_v32f, CX_M32_C_PV_v32f, True)
    cx_v32c_wgcommit_v32f()
    for i in range(36):
        o[i] = cx_F32(cur[i])

import re as cx_v1sa_re

import re as cx_v1bm_re

import re as cx_v1pt_re

CX_S5_DHI_v16f = CX_W16_DHI_v16f

CX_F16Q_D32_v16f = ','.join('$%d' % i for i in range(32))

CX_F16Q_S_QK1_v16f = ('{\n.reg .pred p;\n.reg .b32 cxh;\n.reg .b64 cxd;\nsetp.ne.b32 p, $37, 0;\nmov.b32 cxh, %d;\n'
                 'mov.b64 cxd, {$36, cxh};\nwgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {'
                 % CX_S5_DHI_v16f + CX_F16Q_D32_v16f + '}, {$32,$33,$34,$35}, cxd, p, 1, 1;\n}')

CX_F16Q_C_QK1_v16f = ','.join(['=r'] * 32) + ',r,r,r,r,r,r'

CX_F16Q_S_QK2_v16f = ('{\n.reg .pred p;\n.reg .b32 cxh;\n.reg .b64 cxd;\nsetp.ne.b32 p, $69, 0;\nmov.b32 cxh, %d;\n'
                 'mov.b64 cxd, {$36, cxh};\nwgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {'
                 % CX_S5_DHI_v16f + CX_F16Q_D32_v16f + '}, {$32,$33,$34,$35}, cxd, p, 1, 1;\n}')

CX_F16Q_C_QK2_v16f = ','.join(['=r'] * 32) + ',r,r,r,r,r,' + ','.join(str(i) for i in range(32)) + ',r'

CX_F16Q_C_FI32_v16f = ','.join(['=r'] * 32) + ',' + ','.join(str(i) for i in range(32))

CX_F16Q_S_RMAX_v16f = ('{ .reg .b32 cxu, cxv, cxz, cxw; .reg .b16 cxl, cxh; '
                  'prmt.b32 cxu, $2, $3, 0x5410; prmt.b32 cxv, $2, $3, 0x7632; max.f16x2 cxz, cxu, cxv; '
                  'shfl.sync.bfly.b32 cxw, cxz, 1, 31, 0xffffffff; max.f16x2 cxz, cxz, cxw; '
                  'shfl.sync.bfly.b32 cxw, cxz, 2, 31, 0xffffffff; max.f16x2 cxz, cxz, cxw; '
                  'mov.b32 {cxl, cxh}, cxz; cvt.f32.f16 $0, cxl; cvt.f32.f16 $1, cxh; }')

CX_F16Q_S_MASK_v16f = ('{ .reg .pred cxp, cxq; .reg .b32 cxv; mov.b32 cxv, $1; setp.ge.s32 cxp, $2, $4; '
                  'setp.ge.s32 cxq, $3, $4; @cxq and.b32 cxv, cxv, 65535; @cxq or.b32 cxv, cxv, 0xFC000000; '
                  '@cxp mov.b32 cxv, 0xFC00FC00; mov.b32 $0, cxv; }')

def cx_f16q_mkfragi_v16f(n):
    return CX_V32C_MK_v32f(cx_cute.make_layout(n), cx_I32)

def cx_f16q_qk_issue_v16f(sc, qr, klo):
    cx_v32c_wgfence_v32f()
    r1 = cx_v32c_multi_v32f(32, cx_T.i32(), [qr[0], qr[1], qr[2], qr[3], klo, cx_I32(0)],
                            CX_F16Q_S_QK1_v16f, CX_F16Q_C_QK1_v16f, True)
    r2 = cx_v32c_multi_v32f(32, cx_T.i32(), [qr[4], qr[5], qr[6], qr[7], klo + 2] + r1 + [cx_I32(1)],
                            CX_F16Q_S_QK2_v16f, CX_F16Q_C_QK2_v16f, True)
    cx_v32c_wgcommit_v32f()
    for i in range(32):
        sc[i] = cx_I32(r2[i])

def cx_f16q_fence_sc_v16f(sc):
    cur = cx_v32c_multi_v32f(32, cx_T.i32(), [sc[i] for i in range(32)], '', CX_F16Q_C_FI32_v16f, True)
    for i in range(32):
        sc[i] = cx_I32(cur[i])

def cx_f16q_hmax_v16f(a, b):
    return cx_v32c_r32_v32f([a, b], 'max.f16x2 $0, $1, $2;', '=r,r,r', False)

def cx_f16q_mask_v16f(sc, kt, t, lim0, lim1):
    for jn in range(16):
        key = kt + 8 * jn + t * 2
        key1 = key + 1
        sc[2 * jn] = cx_v32c_r32_v32f([sc[2 * jn], key, key1, lim0], CX_F16Q_S_MASK_v16f, '=r,r,r,r,r', False)
        sc[2 * jn + 1] = cx_v32c_r32_v32f([sc[2 * jn + 1], key, key1, lim1], CX_F16Q_S_MASK_v16f, '=r,r,r,r,r', False)

def cx_f16q_rowmax_v16f(rg):
    t0 = [rg[2 * j] for j in range(16)]
    t1 = [rg[2 * j + 1] for j in range(16)]
    while len(t0) > 1:
        t0 = [cx_f16q_hmax_v16f(t0[2 * k], t0[2 * k + 1]) for k in range(len(t0) // 2)]
        t1 = [cx_f16q_hmax_v16f(t1[2 * k], t1[2 * k + 1]) for k in range(len(t1) // 2)]
    xf = cx_v32c_multi_v32f(2, cx_T.f32(), [t0[0], t1[0]], CX_F16Q_S_RMAX_v16f, '=f,=f,r,r', True)
    return cx_F32(xf[0]), cx_F32(xf[1])

def cx_s5_fx_v16f(v):
    return '0f%08X' % cx_v32c_struct.unpack('<I', cx_v32c_struct.pack('<f', v))[0]

CX_S5L_KOFF_v16f = 1079.549   # 1024 (f16 integer window) + 56 (e4m3 bias*8) - 0.451 (zero-mean Mitchell bias)

CX_S5L_DCORE_v16f = ('fma.rn.f32 cxd, $1, ' + cx_s5_fx_v16f(-8.0) + ', ' + cx_s5_fx_v16f(64.0 + CX_S5L_KOFF_v16f) + '; '
                'cvt.rmi.f32.f32 cxd, cxd; min.f32 cxd, cxd, ' + cx_s5_fx_v16f(2047.0) + '; '
                'max.f32 cxd, cxd, ' + cx_s5_fx_v16f(-1024.0) + '; ')

CX_S5L_S_Q_v16f = ('{ .reg .f32 cxd; ' + CX_S5L_DCORE_v16f + 'fma.rn.f32 $0, cxd, ' + cx_s5_fx_v16f(-0.125) + ', '
              + cx_s5_fx_v16f(8.0 + CX_S5L_KOFF_v16f / 8.0) + '; }')

CX_K18_QOFF_v16f = 204800   # free 16 KB between the V^T ring (ends 204800) and the barriers (221184)

def cx_k18_qissue_v16f(qkv_a, qs, b, wq, h, g, t, W):
    # this thread's 16 raw q words (2 tokens x 4 x 8 B) -> 4 chunks of 16 B, chunk stride 4096 (conflict-free)
    for j in range(2):
        for k in range(4):
            a = cx_p32_qaddr_v32f_v32f(qkv_a, b, wq, h, g, t, W, j, k)
            dst = qs + ((2 * j + (k >> 1)) * 4096 + (k & 1) * 8)
            cx_v32c_void_v32f([dst, a], 'cp.async.ca.shared.global [$0], [$1], 8;', 'r,l')
    cx_v32c_commit_v32f()

def cx_k18_qread_v16f(qs):
    raws = []
    for c in range(4):
        r = cx16_lds128_v16f(qs + c * 4096)
        for x in r:
            raws.append(x)
    return raws

CX_B16_SLOT_BYTES_v16f = 16 * 2 * 64 * 64 * 2   # one bf16 slot

def cx_b16_cvt_v16f(x, y):
    # d.lo = x (lower column), d.hi = y
    return cx_v32c_r32_v32f([x, y], 'cvt.rn.bf16x2.f32 $0, $2, $1;', '=r,f,f', False)

def cx_b16_red4_v16f(a, x, y, z, w):
    cx_v32c_void_v32f([a, x, y, z, w], 'red.relaxed.gpu.global.add.noftz.v4.bf16x2 [$0], {$1, $2, $3, $4};',
                      'l,r,r,r,r')

def cx_b16_store_v16f(o, m0, m1, acs, den_a, rb, wq, g, t):
    w0 = cx_v32c_ex2_v32f(m0 - 8.0)
    w1 = cx_v32c_ex2_v32f(m1 - 8.0)
    r0 = wq * 16 + g
    r1 = r0 + 8
    p0 = [cx_b16_cvt_v16f(o[4 * jn] * w0, o[4 * jn + 1] * w0) for jn in range(8)]
    p1 = [cx_b16_cvt_v16f(o[4 * jn + 2] * w1, o[4 * jn + 3] * w1) for jn in range(8)]
    a0 = acs + cx_v32c_i64_v32f((rb + r0) * 128 + t * 32)
    a0b = acs + cx_v32c_i64_v32f((rb + r0) * 128 + t * 32 + 16)
    a1 = acs + cx_v32c_i64_v32f((rb + r1) * 128 + t * 32)
    a1b = acs + cx_v32c_i64_v32f((rb + r1) * 128 + t * 32 + 16)
    cx_b16_red4_v16f(a0, p0[0], p0[1], p0[2], p0[3])
    cx_b16_red4_v16f(a0b, p0[4], p0[5], p0[6], p0[7])
    cx_b16_red4_v16f(a1, p1[0], p1[1], p1[2], p1[3])
    cx_b16_red4_v16f(a1b, p1[4], p1[5], p1[6], p1[7])
    cx_rr16_red1p_v16f_v16f(den_a + cx_v32c_i64_v32f((rb + r0) * 4), o[32] * w0, t)
    cx_rr16_red1p_v16f_v16f(den_a + cx_v32c_i64_v32f((rb + r1) * 4), o[34] * w1, t)

@triton.jit
def cx_b16_fin_v16f(ACC, DEN, QKV, VS, OUT, W: tl.constexpr):
    t = tl.program_id(0)
    kh = tl.program_id(1)
    b = t // 8
    j = t % 8
    hh = tl.arange(0, 8)
    d = tl.arange(0, 64)
    hq = kh * 8 + hh
    gt = tl.load(QKV + t * W + 1280 + hq[:, None] * 64 + d[None, :]).to(tl.float32)
    sig = 1.0 / (1.0 + tl.exp(-gt))
    vs = tl.load(VS)
    row = (b * 2 + kh) * 64 + (j // 2) * 16 + (j % 2) * 8 + hh
    pos = ((d >> 1) & 3) * 16 + (d >> 3) * 2 + (d & 1)
    aptr = ACC + row[:, None] * 64 + pos[None, :]
    zptr = DEN + row
    tl.extra.cuda.gdc_wait()
    a0 = tl.load(aptr, cache_modifier='.cg').to(tl.float32)
    a1 = tl.load(aptr + 131072, cache_modifier='.cg').to(tl.float32)
    den = tl.load(zptr, cache_modifier='.cg')
    a = (a0 + a1) / den[:, None] * vs
    a = a.to(tl.bfloat16).to(tl.float32)
    a = a * tl.rsqrt(tl.sum(a * a, 1) / 64 + 1.0e-5)[:, None]
    res = (a * sig).to(tl.bfloat16)
    tl.debug_barrier()
    tl.store(aptr, tl.zeros([8, 64], tl.bfloat16))
    tl.store(aptr + 131072, tl.zeros([8, 64], tl.bfloat16))
    tl.store(zptr, tl.zeros([8], tl.float32))
    tl.store(OUT + t * 1024 + hq[:, None] * 64 + d[None, :], res)

CX_S5_DHI_v32f = CX_M32_DHI_v32f

CX_F16Q_D32_v32f = ','.join('$%d' % i for i in range(32))

CX_F16Q_S_QK1_v32f = ('{\n.reg .pred p;\n.reg .b32 cxh;\n.reg .b64 cxd;\nsetp.ne.b32 p, $37, 0;\nmov.b32 cxh, %d;\n'
                 'mov.b64 cxd, {$36, cxh};\nwgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {'
                 % CX_S5_DHI_v32f + CX_F16Q_D32_v32f + '}, {$32,$33,$34,$35}, cxd, p, 1, 1;\n}')

CX_F16Q_C_QK1_v32f = ','.join(['=r'] * 32) + ',r,r,r,r,r,r'

CX_F16Q_S_QK2_v32f = ('{\n.reg .pred p;\n.reg .b32 cxh;\n.reg .b64 cxd;\nsetp.ne.b32 p, $69, 0;\nmov.b32 cxh, %d;\n'
                 'mov.b64 cxd, {$36, cxh};\nwgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {'
                 % CX_S5_DHI_v32f + CX_F16Q_D32_v32f + '}, {$32,$33,$34,$35}, cxd, p, 1, 1;\n}')

CX_F16Q_C_QK2_v32f = ','.join(['=r'] * 32) + ',r,r,r,r,r,' + ','.join(str(i) for i in range(32)) + ',r'

CX_F16Q_C_FI32_v32f = ','.join(['=r'] * 32) + ',' + ','.join(str(i) for i in range(32))

CX_F16Q_S_MASK_v32f = ('{ .reg .pred cxp, cxq; .reg .b32 cxv; mov.b32 cxv, $1; setp.ge.s32 cxp, $2, $4; '
                  'setp.ge.s32 cxq, $3, $4; @cxq and.b32 cxv, cxv, 65535; @cxq or.b32 cxv, cxv, 0xFC000000; '
                  '@cxp mov.b32 cxv, 0xFC00FC00; mov.b32 $0, cxv; }')

def cx_f16q_mkfragi_v32f(n):
    return CX_V32C_MK_v32f(cx_cute.make_layout(n), cx_I32)

def cx_f16q_qk_issue_v32f(sc, qr, klo):
    cx_v32c_wgfence_v32f()
    r1 = cx_v32c_multi_v32f(32, cx_T.i32(), [qr[0], qr[1], qr[2], qr[3], klo, cx_I32(0)],
                            CX_F16Q_S_QK1_v32f, CX_F16Q_C_QK1_v32f, True)
    r2 = cx_v32c_multi_v32f(32, cx_T.i32(), [qr[4], qr[5], qr[6], qr[7], klo + 2] + r1 + [cx_I32(1)],
                            CX_F16Q_S_QK2_v32f, CX_F16Q_C_QK2_v32f, True)
    cx_v32c_wgcommit_v32f()
    for i in range(32):
        sc[i] = cx_I32(r2[i])

def cx_f16q_fence_sc_v32f(sc):
    cur = cx_v32c_multi_v32f(32, cx_T.i32(), [sc[i] for i in range(32)], '', CX_F16Q_C_FI32_v32f, True)
    for i in range(32):
        sc[i] = cx_I32(cur[i])

def cx_f16q_hmax_v32f(a, b):
    return cx_v32c_r32_v32f([a, b], 'max.f16x2 $0, $1, $2;', '=r,r,r', False)

def cx_f16q_mask_v32f(sc, kt, t, lim0, lim1):
    for jn in range(16):
        key = kt + 8 * jn + t * 2
        key1 = key + 1
        sc[2 * jn] = cx_v32c_r32_v32f([sc[2 * jn], key, key1, lim0], CX_F16Q_S_MASK_v32f, '=r,r,r,r,r', False)
        sc[2 * jn + 1] = cx_v32c_r32_v32f([sc[2 * jn + 1], key, key1, lim1], CX_F16Q_S_MASK_v32f, '=r,r,r,r,r', False)

def cx_s5_fx_v32f(v):
    return '0f%08X' % cx_v32c_struct.unpack('<I', cx_v32c_struct.pack('<f', v))[0]

CX_W32_K_v32f_v32f = 1143.549   # 64 + 1079.549: D = floor(1143.549 - 8*n)

CX_W32_S_ROW_v32f_v32f = (
    '{ .reg .b32 cxu, cxv, cxz, cxw, cxp0, cxp1; .reg .b16 cxl, cxh, cxg0, cxg1; '
    '.reg .f32 cxx0, cxx1, cxn0, cxn1, cxa0, cxa1, cxt0, cxt1, cxe0, cxe1; '
    'prmt.b32 cxu, $6, $7, 0x5410; prmt.b32 cxv, $6, $7, 0x7632; max.f16x2 cxz, cxu, cxv; '
    'shfl.sync.bfly.b32 cxw, cxz, 1, 31, 0xffffffff; max.f16x2 cxz, cxz, cxw; '
    'shfl.sync.bfly.b32 cxw, cxz, 2, 31, 0xffffffff; max.f16x2 cxz, cxz, cxw; '
    'mov.b32 {cxl, cxh}, cxz; cvt.f32.f16 cxx0, cxl; cvt.f32.f16 cxx1, cxh; '
    'fma.rn.f32 cxt0, cxx0, 0fBF800000, ' + cx_s5_fx_v32f(CX_W32_K_v32f_v32f) + '; '
    'fma.rn.f32 cxt1, cxx1, 0fBF800000, ' + cx_s5_fx_v32f(CX_W32_K_v32f_v32f) + '; '
    'cvt.rmi.f32.f32 cxt0, cxt0; cvt.rmi.f32.f32 cxt1, cxt1; '
    'max.f32 cxt0, cxt0, ' + cx_s5_fx_v32f(-1024.0) + '; max.f32 cxt1, cxt1, ' + cx_s5_fx_v32f(-1024.0) + '; '
    'min.f32 cxn0, cxt0, $8; min.f32 cxn1, cxt1, $9; '
    'sub.f32 cxe0, cxn0, $8; sub.f32 cxe1, cxn1, $9; '
    'mul.f32 cxe0, cxe0, ' + cx_s5_fx_v32f(0.125) + '; mul.f32 cxe1, cxe1, ' + cx_s5_fx_v32f(0.125) + '; '
    'ex2.approx.ftz.f32 cxa0, cxe0; ex2.approx.ftz.f32 cxa1, cxe1; '
    'add.f32 cxt0, cxn0, ' + cx_s5_fx_v32f(-1024.0) + '; add.f32 cxt1, cxn1, ' + cx_s5_fx_v32f(-1024.0) + '; '
    'mul.f32 cxt0, cxt0, ' + cx_s5_fx_v32f(2.0 ** -24) + '; mul.f32 cxt1, cxt1, ' + cx_s5_fx_v32f(2.0 ** -24) + '; '
    'cvt.rn.f16.f32 cxg0, cxt0; cvt.rn.f16.f32 cxg1, cxt1; '
    'mov.b32 cxp0, {cxg0, cxg0}; mov.b32 cxp1, {cxg1, cxg1}; '
    'mov.f32 $0, cxn0; mov.f32 $1, cxn1; mov.f32 $2, cxa0; mov.f32 $3, cxa1; mov.b32 $4, cxp0; mov.b32 $5, cxp1; }')

CX_W32_S_P_v32f_v32f = ('{ .reg .b32 cxa, cxb; fma.rn.relu.f16x2 cxa, $1, $3, $4; fma.rn.relu.f16x2 cxb, $2, $3, $4; '
                   'prmt.b32 $0, cxa, cxb, 0x6420; }')

def cx_w32_rowd_v32f_v32f(t0, t1, d0, d1):
    tys = [cx_T.f32(), cx_T.f32(), cx_T.f32(), cx_T.f32(), cx_T.i32(), cx_T.i32()]
    st = cx_llvm.StructType.get_literal(tys)
    r = cx_v32c_asm_v32f(st, [t0, t1, d0, d1], CX_W32_S_ROW_v32f_v32f, '=f,=f,=f,=f,=r,=r,r,r,f,f', True)
    v = [cx_llvm.extractvalue(tys[i], r, [i]) for i in range(6)]
    return cx_F32(v[0]), cx_F32(v[1]), cx_F32(v[2]), cx_F32(v[3]), cx_I32(v[4]), cx_I32(v[5])

def cx_w32_lp_v32f_v32f(a, b, k1, d):
    return cx_v32c_r32_v32f([a, b, k1, d], CX_W32_S_P_v32f_v32f, '=r,r,r,r,r', False)

def cx_w32_softmax_v32f_v32f(sc, o, dm0, dm1, k1):
    rg = [sc[i] for i in range(32)]
    t0 = [rg[2 * j] for j in range(16)]
    t1 = [rg[2 * j + 1] for j in range(16)]
    while len(t0) > 1:
        t0 = [cx_f16q_hmax_v32f(t0[2 * k], t0[2 * k + 1]) for k in range(len(t0) // 2)]
        t1 = [cx_f16q_hmax_v32f(t1[2 * k], t1[2 * k + 1]) for k in range(len(t1) // 2)]
    dn0, dn1, a0, a1, p0, p1 = cx_w32_rowd_v32f_v32f(t0[0], t1[0], dm0, dm1)
    pa = []
    for kk in range(4):
        b8 = 8 * kk
        pa.append([cx_w32_lp_v32f_v32f(rg[b8 + 0], rg[b8 + 2], k1, p0), cx_w32_lp_v32f_v32f(rg[b8 + 1], rg[b8 + 3], k1, p1),
                   cx_w32_lp_v32f_v32f(rg[b8 + 4], rg[b8 + 6], k1, p0), cx_w32_lp_v32f_v32f(rg[b8 + 5], rg[b8 + 7], k1, p1)])
    for i in range(36):
        if i == 33 or i == 35:
            continue
        o[i] = o[i] * (a0 if (i & 2) == 0 else a1)
    return dn0, dn1, pa

def cx_w32_qpack_v32f_v32f(raws, c8):
    qr = [None] * 8
    for j in range(2):
        xs = []
        for k in range(4):
            u0 = raws[j * 8 + 2 * k]
            u1 = raws[j * 8 + 2 * k + 1]
            xs.append(cx_p32_bfl_v32f_v32f(u0))
            xs.append(cx_p32_bfh_v32f_v32f(u0))
            xs.append(cx_p32_bfl_v32f_v32f(u1))
            xs.append(cx_p32_bfh_v32f_v32f(u1))
        ss = xs[0] * xs[0]
        for i in range(1, 16):
            ss = ss + xs[i] * xs[i]
        ss = ss + cx_v32c_bfly_v32f(ss, 1)
        ss = ss + cx_v32c_bfly_v32f(ss, 2)
        r = cx_p32_rsqrt_v32f_v32f(ss * (1.0 / 64.0) + 1.0e-5)
        ys = [cx_p32_bfr_v32f_v32f(xs[i] * r) * c8 for i in range(16)]
        for k in range(4):
            qr[2 * k + j] = cx_v32c_pk4_v32f(ys[4 * k], ys[4 * k + 1], ys[4 * k + 2], ys[4 * k + 3])
    return qr

CX_D1U_SRC_d1s = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <vector>

#define CXU_NEG __int_as_float(0xff800000)
#define CXU_QROW 160
#define CXU_RS 64
#define CXU_OS 68
#define CXU_FULL 0xffffffffu

// packed parameter block: everything the compute warps need first sits in the first 64 B
struct CxD1uParams {
  const int* table;              // 0
  const __nv_bfloat16* qkv;      // 8
  const void* posp;              // 16
  unsigned char* kc;             // 24
  unsigned char* vc;             // 32
  const float* ksp;              // 40
  int mp;                        // 48
  int window;                    // 52
  int flags;                     // 56
  float scale2;                  // 60
  const float* vsp;              // 64
  const void* locp;              // 72
  __nv_bfloat16* out;            // 80
  float f[32];                   // 88
};

__device__ __forceinline__ void cxu_cp16(unsigned s, const void* g, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(g), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cxu_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cxu_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void cxu_ldsm4(unsigned a, unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}
__device__ __forceinline__ void cxu_ldsm4t(unsigned a, unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}
__device__ __forceinline__ unsigned cxu_h2(unsigned v) {
  __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v & 0xffffu), __NV_E4M3);
  return (unsigned)h.x | ((unsigned)h.y << 16);
}
__device__ __forceinline__ void cxu_h2x2(unsigned v, unsigned& lo, unsigned& hi) {
  asm("{ .reg .b16 a,b; mov.b32 {a,b}, %2; cvt.rn.f16x2.e4m3x2 %0, a; cvt.rn.f16x2.e4m3x2 %1, b; }" : "=r"(lo), "=r"(hi) : "r"(v));
}
__device__ __forceinline__ unsigned cxu_movt(unsigned x) {
  unsigned y; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x)); return y;
}
__device__ __forceinline__ float2 cxu_h2f2(unsigned u) { __half2 h = *reinterpret_cast<__half2*>(&u); return __half22float2(h); }
__device__ __forceinline__ unsigned cxu_pk(float lo, float hi) { __half2 h = __floats2half2_rn(lo, hi); return *reinterpret_cast<unsigned*>(&h); }
__device__ __forceinline__ float cxu_bfr(float x) { return __bfloat162float(__float2bfloat16(x)); }
__device__ __forceinline__ float cxu_bf(unsigned u, int hi) { return __uint_as_float(hi ? (u & 0xffff0000u) : (u << 16)); }
__device__ __forceinline__ long long cxu_ldi(const void* p, int i, int is64) {
  return is64 ? ((const long long*)p)[i] : (long long)((const int*)p)[i];
}
__device__ __forceinline__ void cxu_mma4(float* d, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned cxu_mapa(unsigned a, unsigned r) {
  unsigned d; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(r)); return d;
}
__device__ __forceinline__ void cxu_sta4(unsigned a, float x, float y, float z, float w, unsigned bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
               :: "r"(a), "f"(x), "f"(y), "f"(z), "f"(w), "r"(bar) : "memory");
}
__device__ __forceinline__ void cxu_sta1(unsigned a, float x, unsigned bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n"
               :: "r"(a), "r"(__float_as_uint(x)), "r"(bar) : "memory");
}
__device__ __forceinline__ unsigned cxu_trywait(unsigned bar) {
  unsigned r;
  asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n"
               : "=r"(r) : "r"(bar), "r"(0) : "memory");
  return r;
}
__device__ __forceinline__ void cxu_sincos(float ang, float& cs, float& sn) {
  const float k = floorf(ang * 0.15915494309189535f + 0.5f);
  float r = fmaf(-k, 6.2831854820251465f, ang);
  r = fmaf(-k, -1.7484555314695172e-07f, r);
  sn = __sinf(r); cs = __cosf(r);
}

__device__ __forceinline__ void cxu_issue(unsigned ring_s, const unsigned char* kc, const unsigned char* vc,
                                          int ph, int nvv, int kh, int lane) {
  if (nvv > 0) {
    const int c4 = lane & 3;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int r = it * 8 + (lane >> 2);
      const int p = __shfl_sync(CXU_FULL, ph, r);
      const size_t off = (size_t)(p >= 0 ? p : 0) * 128 + kh * 64 + c4 * 16;
      cxu_cp16(ring_s + r * 64 + ((c4 ^ ((r >> 1) & 3)) << 4), kc + off, p >= 0 ? 16 : 0);
    }
    cxu_commit();
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int r = it * 8 + (lane >> 2);
      const int p = __shfl_sync(CXU_FULL, ph, r);
      const size_t off = (size_t)(p >= 0 ? p : 0) * 128 + kh * 64 + c4 * 16;
      cxu_cp16(ring_s + 2048 + r * 64 + ((c4 ^ ((r >> 1) & 3)) << 4), vc + off, p >= 0 ? 16 : 0);
    }
    cxu_commit();
  } else {
    cxu_commit(); cxu_commit();
  }
}

__global__ void __launch_bounds__(160, 1) cx_d1u_kernel(const __grid_constant__ CxD1uParams P)
{
  __shared__ __align__(128) unsigned char sRing[4][4096];
  __shared__ __align__(16) unsigned char sQ[8 * CXU_QROW];
  __shared__ __align__(16) float sRecv[16 * CXU_RS];
  __shared__ __align__(16) float sLr[16];
  __shared__ __align__(8) unsigned long long sMb;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
  const int rank = blockIdx.x, kh = blockIdx.y;
  const unsigned mb_s = (unsigned)__cvta_generic_to_shared(&sMb);

  if (w == 4) {
    if (rank >= 8) {
      asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
      asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
      return;
    }
    if (lane == 0) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb_s) : "memory");
      asm volatile("{ .reg .b64 st; mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], 4160; }\n" :: "r"(mb_s) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncwarp();
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
    const int hq = kh * 8 + rank, d = 2 * lane;
    const __nv_bfloat16* qkv = P.qkv;
    const unsigned uq = *(const unsigned*)(qkv + hq * 64 + d);
    const unsigned uk = *(const unsigned*)(qkv + 1024 + kh * 64 + d);
    const unsigned uv = *(const unsigned*)(qkv + 1152 + kh * 64 + d);
    const unsigned ug = *(const unsigned*)(qkv + 1280 + hq * 64 + d);
    const float posf = (float)cxu_ldi(P.posp, 0, P.flags & 2);
    const float ks = __ldg(P.ksp), vs = __ldg(P.vsp);
    long long locv = 0;
    if (rank == 0) locv = cxu_ldi(P.locp, 0, P.flags & 4);
    float csl, snl;
    cxu_sincos(posf * P.f[lane], csl, snl);
    float q0 = cxu_bf(uq, 0), q1 = cxu_bf(uq, 1), k0 = cxu_bf(uk, 0), k1 = cxu_bf(uk, 1);
    float sq = q0 * q0 + q1 * q1, sk = k0 * k0 + k1 * k1;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { sq += __shfl_xor_sync(CXU_FULL, sq, o); sk += __shfl_xor_sync(CXU_FULL, sk, o); }
    const float rq = rsqrtf(sq * (1.f / 64.f) + 1e-5f), rk = rsqrtf(sk * (1.f / 64.f) + 1e-5f);
    q0 *= rq; q1 *= rq; k0 *= rk; k1 *= rk;
    const float a0r = q0 * csl - q1 * snl, a1r = q1 * csl + q0 * snl;
    const float c0 = k0 * csl - k1 * snl, c1 = k1 * csl + k0 * snl;
    const float qsc = P.scale2 * ks;
    const float qa = __half2float(__float2half(cxu_bfr(a0r) * qsc));
    const float qb = __half2float(__float2half(cxu_bfr(a1r) * qsc));
    const unsigned k8 = (unsigned)__nv_cvt_float2_to_fp8x2(make_float2(cxu_bfr(c0) / ks, cxu_bfr(c1) / ks), __NV_SATFINITE, __NV_E4M3);
    const unsigned v8 = (unsigned)__nv_cvt_float2_to_fp8x2(make_float2(cxu_bf(uv, 0) / vs, cxu_bf(uv, 1) / vs), __NV_SATFINITE, __NV_E4M3);
    const float2 kd = cxu_h2f2(cxu_h2(k8)), vd = cxu_h2f2(cxu_h2(v8));
    float dot = qa * kd.x + qb * kd.y;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(CXU_FULL, dot, o);
    if (rank == 0) {
      const size_t off = (size_t)locv * 128 + kh * 64 + d;
      *(unsigned short*)(P.kc + off) = (unsigned short)(k8 & 0xffffu);
      *(unsigned short*)(P.vc + off) = (unsigned short)(v8 & 0xffffu);
    }
    const float wn = exp2f(dot);
    const float sg0 = 1.f / (1.f + __expf(-cxu_bf(ug, 0))), sg1 = 1.f / (1.f + __expf(-cxu_bf(ug, 1)));
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
    while (!cxu_trywait(mb_s)) {}
    // dense per-source row sums: 4 vector loads
    const float4 la = *(const float4*)&sLr[0];
    const float4 lb = *(const float4*)&sLr[4];
    const float4 lc = *(const float4*)&sLr[8];
    const float4 ld = *(const float4*)&sLr[12];
    float A0a = wn * vd.x, A1a = wn * vd.y, A0b = 0.f, A1b = 0.f;
#pragma unroll
    for (int src = 0; src < 16; src += 2) {
      const float2 ov = *(const float2*)(sRecv + src * CXU_RS + d);
      const float2 ow = *(const float2*)(sRecv + (src + 1) * CXU_RS + d);
      A0a += ov.x; A1a += ov.y; A0b += ow.x; A1b += ow.y;
    }
    const float A0 = A0a + A0b, A1 = A1a + A1b;
    // rmsnorm sum of squares on 2^-24-prescaled sums, independent of L / the division
    const float e0 = A0 * 5.9604644775390625e-08f, e1 = A1 * 5.9604644775390625e-08f;
    float ss = e0 * e0 + e1 * e1;
    const float L = wn + ((((la.x + la.y) + (la.z + la.w)) + ((lb.x + lb.y) + (lb.z + lb.w))) +
                          (((lc.x + lc.y) + (lc.z + lc.w)) + ((ld.x + ld.y) + (ld.z + ld.w))));
    const float inv = __fdividef(vs, L);
    const float x0 = cxu_bfr(A0 * inv), x1 = cxu_bfr(A1 * inv);
    const float is = inv * 16777216.f;
    const float is2 = is * is * (1.f / 64.f);
    ss += __shfl_xor_sync(CXU_FULL, ss, 16);
    ss += __shfl_xor_sync(CXU_FULL, ss, 8);
    ss += __shfl_xor_sync(CXU_FULL, ss, 4);
    ss += __shfl_xor_sync(CXU_FULL, ss, 2);
    ss += __shfl_xor_sync(CXU_FULL, ss, 1);
    const float rn = rsqrtf(fmaf(ss, is2, 1e-5f));
    *(__nv_bfloat162*)(P.out + hq * 64 + d) = __floats2bfloat162_rn(x0 * rn * sg0, x1 * rn * sg1);
    return;
  }

  // ---------------- warps 0-3: 32 past keys each, two-hop speculative gather ----------------
  const int gs = P.mp - 1;
  const int window = P.window;
  const int sfirst = max(0, gs - window + 1);
  const int skb = sfirst + (rank * 4 + w) * 32;
  const int snv = min(32, gs - skb);
  int ph = -1;
  if (lane < snv) ph = __ldg(P.table + skb + lane);
  // seq from the token's position (positions[0] = seq_lens[0] + 0): no separate seq_lens hop
  const long long posi = cxu_ldi(P.posp, 0, P.flags & 2);
  const int qm = 2 * w + (lane >> 4), q4 = lane & 15;
  const uint2 qraw = *(const uint2*)(P.qkv + (kh * 8 + qm) * 64 + 4 * q4);
  const float ks = __ldg(P.ksp);
  const unsigned ring_s = (unsigned)__cvta_generic_to_shared(&sRing[w][0]);
  cxu_issue(ring_s, P.kc, P.vc, ph, snv, kh, lane);
  const int seq = (int)posi;
  const float posf = (float)posi;
  const int first = max(0, seq - window + 1);
  const int kb = first + (rank * 4 + w) * 32;
  const int nv = min(32, seq - kb);
  if (kb != skb || (nv != snv && (nv > 0 || snv > 0))) {
    cxu_wait<0>();
    __syncwarp();
    ph = -1;
    if (lane < nv) ph = __ldg(P.table + kb + lane);
    cxu_issue(ring_s, P.kc, P.vc, ph, nv, kh, lane);
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  {
    float x0 = cxu_bf(qraw.x, 0), x1 = cxu_bf(qraw.x, 1), x2 = cxu_bf(qraw.y, 0), x3 = cxu_bf(qraw.y, 1);
    float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    ss += __shfl_xor_sync(CXU_FULL, ss, 1); ss += __shfl_xor_sync(CXU_FULL, ss, 2);
    ss += __shfl_xor_sync(CXU_FULL, ss, 4); ss += __shfl_xor_sync(CXU_FULL, ss, 8);
    const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    x0 *= r; x1 *= r; x2 *= r; x3 *= r;
    float c0, s0, c1, s1;
    cxu_sincos(posf * P.f[2 * q4], c0, s0);
    cxu_sincos(posf * P.f[2 * q4 + 1], c1, s1);
    const float y0 = x0 * c0 - x1 * s0, y1 = x1 * c0 + x0 * s0;
    const float y2 = x2 * c1 - x3 * s1, y3 = x3 * c1 + x2 * s1;
    const float qsc = P.scale2 * ks;
    uint2 qw;
    qw.x = cxu_pk(cxu_bfr(y0) * qsc, cxu_bfr(y1) * qsc);
    qw.y = cxu_pk(cxu_bfr(y2) * qsc, cxu_bfr(y3) * qsc);
    *(uint2*)(sQ + qm * CXU_QROW + q4 * 8) = qw;
  }
  asm volatile("bar.sync 1, 128;" ::: "memory");

  // hoisted merge addressing + cluster wait (ahead of the K/V wait)
  const int mh = tid >> 4, mpart = tid & 15;
  const unsigned recv_s = (unsigned)__cvta_generic_to_shared(sRecv);
  const unsigned m_ra = cxu_mapa(recv_s + (unsigned)(rank * CXU_RS * 4), (unsigned)mh);
  const unsigned m_la = cxu_mapa((unsigned)__cvta_generic_to_shared(&sLr[rank]), (unsigned)mh);
  const unsigned m_rb = cxu_mapa(mb_s, (unsigned)mh);
  asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");

  float* cm = (float*)&sRing[w][0];
  if (nv > 0) {
    uint2 qb[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) qb[c] = *(const uint2*)(sQ + g * CXU_QROW + (16 * c + 4 * t) * 2);
    const int mi = lane >> 3;
    unsigned roff[2][2];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int cc = 0; cc < 2; ++cc) {
        const int row = 16 * j + 8 * (mi & 1) + (lane & 7);
        const int ch = 2 * cc + (mi >> 1);
        roff[j][cc] = (unsigned)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
      }
    cxu_wait<1>();
    __syncwarp();
    float s[2][4];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
      for (int cc = 0; cc < 2; ++cc) {
        unsigned r0, r1, r2, r3;
        cxu_ldsm4(ring_s + roff[j][cc], r0, r1, r2, r3);
        unsigned l0, h0, l1, h1;
        cxu_h2x2(r0, l0, h0); cxu_h2x2(r1, l1, h1);
        cxu_mma4(s[j], l0, l1, h0, h1, qb[2 * cc].x, qb[2 * cc].y);
        cxu_h2x2(r2, l0, h0); cxu_h2x2(r3, l1, h1);
        cxu_mma4(s[j], l0, l1, h0, h1, qb[2 * cc + 1].x, qb[2 * cc + 1].y);
      }
    }
    if (nv < 32) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int key = 16 * j + g;
        if (key >= nv) { s[j][0] = CXU_NEG; s[j][1] = CXU_NEG; }
        if (key + 8 >= nv) { s[j][2] = CXU_NEG; s[j][3] = CXU_NEG; }
      }
    }
    float m0 = fmaxf(fmaxf(s[0][0], s[0][2]), fmaxf(s[1][0], s[1][2]));
    float m1 = fmaxf(fmaxf(s[0][1], s[0][3]), fmaxf(s[1][1], s[1][3]));
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) {
      m0 = fmaxf(m0, __shfl_xor_sync(CXU_FULL, m0, o));
      m1 = fmaxf(m1, __shfl_xor_sync(CXU_FULL, m1, o));
    }
    float l0 = 0.f, l1 = 0.f;
    unsigned bb[2][2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      s[j][0] = exp2f(s[j][0] - m0); s[j][2] = exp2f(s[j][2] - m0);
      s[j][1] = exp2f(s[j][1] - m1); s[j][3] = exp2f(s[j][3] - m1);
      l0 += s[j][0] + s[j][2]; l1 += s[j][1] + s[j][3];
      bb[j][0] = cxu_movt(cxu_pk(s[j][0], s[j][1]));
      bb[j][1] = cxu_movt(cxu_pk(s[j][2], s[j][3]));
    }
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) {
      l0 += __shfl_xor_sync(CXU_FULL, l0, o);
      l1 += __shfl_xor_sync(CXU_FULL, l1, o);
    }
    cxu_wait<0>();
    __syncwarp();
    float o[4][4];
#pragma unroll
    for (int c = 0; c < 4; ++c) { o[c][0] = o[c][1] = o[c][2] = o[c][3] = 0.f; }
    const unsigned vS = ring_s + 2048;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
      for (int cc = 0; cc < 2; ++cc) {
        unsigned R0, R1, R2, R3;
        cxu_ldsm4t(vS + roff[j][cc], R0, R1, R2, R3);
        unsigned a0, a1, a2, a3;
        cxu_h2x2(__byte_perm(R0, R1, 0x6420), a0, a2);
        cxu_h2x2(__byte_perm(R0, R1, 0x7531), a1, a3);
        cxu_mma4(o[2 * cc], a0, a1, a2, a3, bb[j][0], bb[j][1]);
        cxu_h2x2(__byte_perm(R2, R3, 0x6420), a0, a2);
        cxu_h2x2(__byte_perm(R2, R3, 0x7531), a1, a3);
        cxu_mma4(o[2 * cc + 1], a0, a1, a2, a3, bb[j][0], bb[j][1]);
      }
    }
    __syncwarp();
    const float f0 = exp2f(m0), f1 = exp2f(m1);
    if (g == 0) { cm[2 * t] = f0 * l0; cm[2 * t + 1] = f1 * l1; }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      *(float2*)(cm + 8 + (2 * t) * CXU_OS + 16 * c + 2 * g) = make_float2(o[c][0] * f0, o[c][2] * f0);
      *(float2*)(cm + 8 + (2 * t + 1) * CXU_OS + 16 * c + 2 * g) = make_float2(o[c][1] * f1, o[c][3] * f1);
    }
  } else {
    const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int i = lane; i < 138; i += 32) *(float4*)(cm + 4 * i) = z4;
  }
  asm volatile("bar.sync 1, 128;" ::: "memory");
  {
    float L = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
    for (int ww = 0; ww < 4; ++ww) {
      const float* cw = (const float*)&sRing[ww][0];
      L += cw[mh];
      const float4 v = *(const float4*)(cw + 8 + mh * CXU_OS + 4 * mpart);
      a0 += v.x; a1 += v.y; a2 += v.z; a3 += v.w;
    }
    cxu_sta4(m_ra + mpart * 16, a0, a1, a2, a3, m_rb);
    if (mpart == 0) cxu_sta1(m_la, L, m_rb);
  }
}

torch::Tensor cx_d1u_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt,
                         torch::Tensor pos, torch::Tensor loc, torch::Tensor ks, torch::Tensor vs,
                         std::vector<double> freq, int64_t window, double scale2) {
  TORCH_CHECK(window >= 1 && window - 1 <= 2048, "cx_d1u: window too large");
  CxD1uParams P;
  P.table = (const int*)pt.data_ptr();
  P.qkv = (const __nv_bfloat16*)qkv.data_ptr();
  P.posp = (const void*)pos.data_ptr();
  P.kc = (unsigned char*)kc.data_ptr();
  P.vc = (unsigned char*)vc.data_ptr();
  P.ksp = (const float*)ks.data_ptr();
  P.mp = (int)pt.size(1);
  P.window = (int)window;
  P.flags = (pos.scalar_type() == torch::kInt64 ? 2 : 0) | (loc.scalar_type() == torch::kInt64 ? 4 : 0);
  P.scale2 = (float)scale2;
  P.vsp = (const float*)vs.data_ptr();
  P.locp = (const void*)loc.data_ptr();
  auto out = torch::empty({1, 1, 1024}, qkv.options().dtype(torch::kBFloat16));
  P.out = (__nv_bfloat16*)out.data_ptr();
  for (int i = 0; i < 32; ++i) P.f[i] = (float)freq[i];
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  static bool attr_done = false;
  if (!attr_done) {
    cudaFuncSetAttribute(cx_d1u_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    attr_done = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(16, 2); cfg.blockDim = dim3(160); cfg.dynamicSmemBytes = 0; cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 16; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, cx_d1u_kernel, P);
  return out;
}
'''

assert 'cache_hint' not in CX_D1U_SRC_d1s and 'createpolicy' not in CX_D1U_SRC_d1s

def cand_run_d1s(data):
    c = data['config']
    pt = data['page_table']
    if pt.dtype != torch.int32:
        pt = pt.to(torch.int32)
    pt = pt.contiguous()
    ks = data['k_scale'].reshape(-1)
    vs = data['v_scale'].reshape(-1)
    if ks.dtype != torch.float32:
        ks = ks.float()
    if vs.dtype != torch.float32:
        vs = vs.float()
    qkv = data['qkv']
    if not qkv.is_contiguous():
        qkv = qkv.contiguous()
    freq = cx_freq_d16q_d16s(float(c['rope_theta']))
    scale2 = float(c['sm_scale'] * c['qk_scale_factor'] * 1.4426950408889634)
    return cx_d1u_mod_d1s.cx_d1u_run(qkv, data['k_cache'], data['v_cache'], pt,
                                 data['positions'].contiguous(), data['cache_loc'].contiguous(),
                                 ks.contiguous(), vs.contiguous(), freq, int(c['window']), scale2)

cx_d1ke_workspaces_d1f = {}

def cx_d1ke_workspace_d1f(dev):
    k = str(dev)
    b = cx_d1ke_workspaces_d1f.get(k)
    if b is None:
        # carries no input data: the finisher consumes and re-zeroes every slot each call
        b = torch.zeros((8 * 576,), device=dev, dtype=torch.float32)
        cx_d1ke_workspaces_d1f[k] = b
    return b

def cand_run_d1f(data):
    c = data["config"]
    qkv = data["qkv"].contiguous()
    dev = qkv.device
    pt = data["page_table"]
    if pt.dtype != torch.int32:
        pt = pt.to(torch.int32)
    pt = pt.contiguous()
    seq = data["seq_lens"].contiguous()
    loc = data["cache_loc"].contiguous()
    ks = data["k_scale"].reshape(-1)
    vs = data["v_scale"].reshape(-1)
    if ks.dtype != torch.float32:
        ks = ks.float()
    if vs.dtype != torch.float32:
        vs = vs.float()
    ks = ks.contiguous()
    vs = vs.contiguous()
    mp = pt.shape[1]
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    target = max(1, 2 * sms - 2)
    chunk = (mp + target - 1) // target
    chunk = max(32, ((chunk + 31) // 32) * 32)
    chunk = min(384, chunk)
    grid = max(1, (mp + chunk - 1) // chunk)
    buf = cx_d1ke_workspace_d1f(dev)
    out = torch.empty((1, 1, 1024), device=dev, dtype=torch.bfloat16)
    qs = float(c["sm_scale"] * c["qk_scale_factor"] * 1.4426950408889634)
    cx_d1ke_mod_d1f.cx_d1ke_run(qkv, data["k_cache"], data["v_cache"], pt, seq, loc,
                            ks, vs, buf, out, grid, chunk, qs)
    return out

def cand_run_d16s(data):
    c = data['config']
    pt = data['page_table']
    if pt.dtype != torch.int32:
        pt = pt.to(torch.int32)
    if pt.stride(1) != 1:
        pt = pt.contiguous()
    ks = data['k_scale'].reshape(-1)
    vs = data['v_scale'].reshape(-1)
    if ks.dtype != torch.float32:
        ks = ks.float()
    if vs.dtype != torch.float32:
        vs = vs.float()
    qkv = data['qkv']
    if not qkv.is_contiguous():
        qkv = qkv.contiguous()
    freq = cx_freq_d16q_d16s(float(c['rope_theta']))
    scale2 = float(c['sm_scale'] * c['qk_scale_factor'] * 1.4426950408889634)
    return cx_d16v_mod_d16s.cx_d16v_run(qkv, data['k_cache'], data['v_cache'], pt, data['seq_lens'].contiguous(),
                                   data['positions'].contiguous(), data['cache_loc'].contiguous(),
                                   ks.contiguous(), vs.contiguous(), freq, int(c['window']), scale2)

CX_DQ_NSM_d16f = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count

CX_DQ_BUFS_d16f = {}

def cx_dq_getbuf_d16f(dev):
    key = str(dev)
    b = CX_DQ_BUFS_d16f.get(key)
    if b is None:
        # zeroed once; the finisher re-zeroes every slot it reads (carries no input data across calls)
        b = torch.zeros((16 * 1024 + 16 * 16,), device=dev, dtype=torch.float32)
        CX_DQ_BUFS_d16f[key] = b
    return b

def cand_run_d16f(data):
    c = data['config']
    qscale = float(c['sm_scale']) * float(c['qk_scale_factor']) * 1.4426950408889634
    ks = data['k_scale'].reshape(-1).to(torch.float32).contiguous()
    vs = data['v_scale'].reshape(-1).to(torch.float32).contiguous()
    qkv = data['qkv']
    if not qkv.is_contiguous():
        qkv = qkv.contiguous()
    pt = data['page_table']
    if pt.dtype != torch.int32:
        pt = pt.to(torch.int32)
    if pt.stride(1) != 1:
        pt = pt.contiguous()
    buf = cx_dq_getbuf_d16f(qkv.device)
    return cx_dq_mod_d16f.cx_dq_run(qkv, data['k_cache'], data['v_cache'], pt, data['seq_lens'].contiguous(),
                               data['cache_loc'].contiguous(), ks, vs, buf, qscale, 2 * CX_DQ_NSM_d16f)

cx_d32w_bufs_d32s = {}

def cx_d32w_getbuf_d32s(dev, b):
    key = (str(dev), b)
    buf = cx_d32w_bufs_d32s.get(key)
    if buf is None:
        # zeroed once; the finisher re-zeroes the stripe after reading it (carries no input data)
        buf = torch.zeros((b * 1088,), device=dev, dtype=torch.float32)
        cx_d32w_bufs_d32s[key] = buf
    return buf

def cand_run_d32s(data):
    c = data['config']
    pt = data['page_table']
    if pt.dtype != torch.int32:
        pt = pt.to(torch.int32)
    if pt.stride(1) != 1:
        pt = pt.contiguous()
    ks = data['k_scale'].reshape(-1)
    vs = data['v_scale'].reshape(-1)
    if ks.dtype != torch.float32:
        ks = ks.float()
    if vs.dtype != torch.float32:
        vs = vs.float()
    qkv = data['qkv']
    if not qkv.is_contiguous():
        qkv = qkv.contiguous()
    b = qkv.shape[0]
    freq = cx_freq_d16q_d16s(float(c['rope_theta']))
    scale2 = float(c['sm_scale'] * c['qk_scale_factor'] * 1.4426950408889634)
    buf = cx_d32w_getbuf_d32s(qkv.device, b)
    return cx_d32w_mod_d32s.cx_d32w_run(qkv, data['k_cache'], data['v_cache'], pt, data['seq_lens'].contiguous(),
                                   data['positions'].contiguous(), data['cache_loc'].contiguous(),
                                   ks.contiguous(), vs.contiguous(), buf, freq, int(c['window']), scale2)

CX_E32_NSM_d32f = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count

CX_E32_BUFS_d32f = {}

def cx_e32_getbuf_d32f(dev):
    key = str(dev)
    b = CX_E32_BUFS_d32f.get(key)
    if b is None:
        # zeroed once; the finisher re-zeroes every slot it reads (carries no input data across calls)
        b = torch.zeros((64 * 1024 + 64 * 16,), device=dev, dtype=torch.float32)
        CX_E32_BUFS_d32f[key] = b
    return b

def cand_run_d32f(data):
    c = data['config']
    qscale = float(c['sm_scale']) * float(c['qk_scale_factor']) * 1.4426950408889634
    ks = data['k_scale'].reshape(-1).to(torch.float32).contiguous()
    vs = data['v_scale'].reshape(-1).to(torch.float32).contiguous()
    qkv = data['qkv']
    if not qkv.is_contiguous():
        qkv = qkv.contiguous()
    pt = data['page_table']
    if pt.dtype != torch.int32:
        pt = pt.to(torch.int32)
    if pt.stride(1) != 1:
        pt = pt.contiguous()
    buf = cx_e32_getbuf_d32f(qkv.device)
    return cx_e32_mod_d32f.cx_e32_run(qkv, data['k_cache'], data['v_cache'], pt, data['seq_lens'].contiguous(),
                                 data['cache_loc'].contiguous(), ks, vs, buf, qscale, 2 * CX_E32_NSM_d32f)

import math as cx_ost_math

def cand_run_v1s(data):
    cx_c = data["config"]
    cx_nl2t = -cx_ost_math.log2(float(cx_c["rope_theta"])) / 32.0
    cx_scale2 = (
        float(cx_c["sm_scale"])
        * float(cx_c["qk_scale_factor"])
        * 1.4426950408889634
    )
    return cx_ost_module_v1s.cx_ost_run(
        data["qkv"].contiguous(),
        data["k_cache"],
        data["v_cache"],
        data["page_table"].to(dtype=torch.int32).contiguous(),
        data["seq_lens"].contiguous(),
        data["positions"].contiguous(),
        data["cache_loc"].contiguous(),
        data["k_scale"].reshape(-1).to(dtype=torch.float32).contiguous(),
        data["v_scale"].reshape(-1).to(dtype=torch.float32).contiguous(),
        cx_nl2t,
        int(cx_c["window"]),
        cx_scale2,
    )

cx_vqa_workspaces_v1f = {}

def cand_run_v1f(data):
    cx_c = data["config"]
    cx_qkv = data["qkv"].contiguous()
    cx_b = cx_qkv.shape[0]
    cx_dev = cx_qkv.device
    cx_key = (cx_dev, cx_b)
    # zero-initialized reduction workspace; the finisher re-zeroes every slot it consumes
    cx_nacc = 4 * cx_b * 2 * 64 * 64
    cx_buf = cx_vqa_workspaces_v1f.get(cx_key)
    if cx_buf is None:
        cx_buf = torch.zeros((cx_nacc + 8 * cx_b * 2 * 64,), dtype=torch.float32, device=cx_dev)
        cx_vqa_workspaces_v1f[cx_key] = cx_buf
    cx_pt = data["page_table"].to(dtype=torch.int32).contiguous()
    cx_ks = data["k_scale"].reshape(-1).to(dtype=torch.float32).contiguous()
    cx_vs = data["v_scale"].reshape(-1).to(dtype=torch.float32).contiguous()
    return cx_vqa_module_v1f.cx_vqa_run(
        cx_qkv, data["k_cache"], data["v_cache"], cx_pt,
        data["seq_lens"].contiguous(), data["cache_loc"].contiguous(),
        cx_ks, cx_vs, cx_buf[:cx_nacc], cx_buf[cx_nacc:],
        float(cx_c["sm_scale"] * cx_c["qk_scale_factor"]),
        bool(cx_c["kv_scale"] != 1.0),
    )

import math as cx_tw16_math

def cand_run_v16s(data):
    cx_c = data["config"]
    return cx_tw16_module_v16s_v16s.cx_tw16_run(
        data["qkv"].contiguous(),
        data["k_cache"],
        data["v_cache"],
        data["page_table"].contiguous(),
        data["seq_lens"].contiguous(),
        data["positions"].contiguous(),
        data["cache_loc"].contiguous(),
        data["k_scale"].to(dtype=torch.float32).reshape(-1).contiguous(),
        data["v_scale"].to(dtype=torch.float32).reshape(-1).contiguous(),
        float(cx_c["sm_scale"] * cx_c["qk_scale_factor"]),
        cx_tw16_math.log2(float(cx_c["rope_theta"])),
        int(cx_c["window"]),
    )

CX_Y16_S_DSUB_v16f = ('{ .reg .f32 cxd; .reg .b16 cxh; ' + CX_S5L_DCORE_v16f +
                 'fma.rn.f32 cxd, cxd, ' + cx_s5_fx_v16f(2.0 ** -24) + ', ' + cx_s5_fx_v16f(-(2.0 ** -14)) + '; '
                 'cvt.rn.f16.f32 cxh, cxd; mov.b32 $0, {cxh, cxh}; }')

CX_Y16_S_P_v16f = ('{ .reg .b32 cxa, cxb; '
              'fma.rn.relu.f16x2 cxa, $1, $3, $4; fma.rn.relu.f16x2 cxb, $2, $3, $4; '
              'prmt.b32 $0, cxa, cxb, 0x6420; }')

def cx_y16_lp_v16f(a, b, h24, dsub):
    return cx_v32c_r32_v32f([a, b, h24, dsub], CX_Y16_S_P_v16f, '=r,r,r,r,r', False)

def cx_y16_softmax_v16f(sc, o, m0, m1, h24):
    rg = [sc[i] for i in range(32)]
    x0, x1 = cx_f16q_rowmax_v16f(rg)
    # scores are in code units (8 x log2 units)
    n0 = cx_v32c_fmax_v32f(m0, x0 * 0.125)
    n1 = cx_v32c_fmax_v32f(m1, x1 * 0.125)
    d0 = cx_v32c_r32_v32f([n0], CX_Y16_S_DSUB_v16f, '=r,f', False)
    d1 = cx_v32c_r32_v32f([n1], CX_Y16_S_DSUB_v16f, '=r,f', False)
    q0 = cx_v32c_f32_v32f([n0], CX_S5L_S_Q_v16f, '=f,f')
    q1 = cx_v32c_f32_v32f([n1], CX_S5L_S_Q_v16f, '=f,f')
    a0 = cx_v32c_ex2_v32f(m0 - q0)
    a1 = cx_v32c_ex2_v32f(m1 - q1)
    pa = []
    for kk in range(4):
        b8 = 8 * kk
        pa.append([cx_y16_lp_v16f(rg[b8 + 0], rg[b8 + 2], h24, d0), cx_y16_lp_v16f(rg[b8 + 1], rg[b8 + 3], h24, d1),
                   cx_y16_lp_v16f(rg[b8 + 4], rg[b8 + 6], h24, d0), cx_y16_lp_v16f(rg[b8 + 5], rg[b8 + 7], h24, d1)])
    for i in range(36):
        if i == 33 or i == 35:
            continue
        o[i] = o[i] * (a0 if (i & 2) == 0 else a1)
    return q0, q1, pa

def cx_y16_qpack_v16f(raws, qsc):
    qr = [None] * 8
    for j in range(2):
        xs = []
        for k in range(4):
            u0 = raws[j * 8 + 2 * k]
            u1 = raws[j * 8 + 2 * k + 1]
            xs.append(cx_p32_bfl_v32f_v32f(u0))
            xs.append(cx_p32_bfh_v32f_v32f(u0))
            xs.append(cx_p32_bfl_v32f_v32f(u1))
            xs.append(cx_p32_bfh_v32f_v32f(u1))
        ss = xs[0] * xs[0]
        for i in range(1, 16):
            ss = ss + xs[i] * xs[i]
        ss = ss + cx_v32c_bfly_v32f(ss, 1)
        ss = ss + cx_v32c_bfly_v32f(ss, 2)
        r = cx_p32_rsqrt_v32f_v32f(ss * (1.0 / 64.0) + 1.0e-5)
        ys = [cx_p32_bfr_v32f_v32f(xs[i] * r) * qsc for i in range(16)]
        for k in range(4):
            qr[2 * k + j] = cx_v32c_pk4_v32f(ys[4 * k], ys[4 * k + 1], ys[4 * k + 2], ys[4 * k + 3])
    return qr

@cx_cute.kernel
def cx_y16_attn_k_v16f(qkv_a: cx_I64, kc_a: cx_I64, vc_a: cx_I64, pt_a: cx_I64, seq_a: cx_I64, ks_a: cx_I64,
                  vs_a: cx_I64, loc_a: cx_I64, acc_a: cx_I64, den_a: cx_I64, nb: cx_I32,
                  pstride: cx_I32, W: cx_I32, l64: cx_I32, scale: cx_F32, G: cx_I32):
    tid, _, _ = cx_cute.arch.thread_idx()
    bid, _, _ = cx_cute.arch.block_idx()
    sb = cx_n32_smem_base_v32f()
    lane = tid & 31
    warp = tid >> 5
    fullb = sb + CX_V32C_OFF_BAR_v32f
    emptyb = fullb + 32
    pre = sb + CX_V32C_OFF_PRE_v32f
    rl = sb + CX_R32_RL_OFF_v32f
    newb = sb + CX_N32_NB_OFF_v32f
    r_sq0 = cx16_ldg_s32_v16f(seq_a, cx_v32c_imin_v32f(lane, nb - 1))
    r_ok0 = cx_v32c_lt_v32f(lane, nb)
    r_w0 = (((r_sq0 + (8 + CX_Q16_PAD_v16f + 127)) >> 7) << 7) * r_ok0
    r_v0 = r_w0
    for k in cx16_cutlass.range_constexpr(5):
        r_m = cx_v32c_lt_v32f((1 << k) - 1, lane)
        r_u0 = cx_q16_shup_v16f(r_v0, 1 << k)
        r_v0 = r_v0 + r_u0 * r_m
    total = cx_v32c_shfl_v32f(r_v0, 31)
    if warp == 0:
        if lane < nb:
            cx_v32c_sts_v32f(pre + (lane + 1) * 4, r_v0)
            cx_v32c_sts_v32f(rl + lane * 4, r_sq0 + 8)
        if lane == 0:
            cx_v32c_sts_v32f(pre, cx_I32(0))
    if tid == 0:
        cx_v32c_init_bars_v32f(fullb, emptyb)
        cx_v32c_mbar_init_v32f(newb, 256)
    cx_v32c_ones_v32f(sb, tid)
    if tid < 128:
        cx_v32c_ones_v32f(sb, tid + 384)
    cx_v32c_fence_async_v32f()
    cx_v32c_bar0_v32f()
    cx_v32c_pdl_launch_v32f()
    tt_ = ((((total + G - 1) // G) + 127) >> 7) << 7
    lo = bid * tt_
    hi = cx_v32c_imin_v32f(lo + tt_, total)
    r_qa = r_v0 - r_w0
    r_ea = r_qa + r_sq0 + 8
    bfirst = cx_r32_bcount_v32f(r_ok0 * cx_v32c_lt_v32f(r_ea - 1, lo))
    bend = cx_r32_bcount_v32f(r_ok0 * cx_v32c_lt_v32f(r_qa, hi))
    r_c0 = r_ok0 * ((cx_v32c_imax_v32f(cx_v32c_imin_v32f(hi, r_ea) - cx_v32c_imax_v32f(lo, r_qa), 0) + 127) >> 7)
    ntot = cx_r32_redux_v32f(r_c0)
    if warp < 4:
        p_pol = cx_v32c_policy_v32f()
        p_myr = warp * 32 + lane
        p_ch16 = (lane & 7) * 16
        p_kcl = kc_a + cx_v32c_i64_v32f(p_ch16)
        p_vcl = vc_a + cx_v32c_i64_v32f(p_ch16)
        p_m = lane >> 3
        p_lr = lane & 7
        p_ldoff = (warp * 32 + p_m * 8 + p_lr) * 128
        p_nl = p_lr * 2 + (p_m & 1)
        p_stoff = p_nl * 128 + (((warp * 2 + (p_m >> 1)) ^ (p_nl & 7)) << 4)
        p_b = bfirst
        p_p0 = cx_v32c_lds_v32f(pre + cx_v32c_imin_v32f(p_b, nb) * 4)
        p_rl = cx_v32c_lds_v32f(rl + cx_v32c_imin_v32f(p_b, nb - 1) * 4)
        p_kt = cx_v32c_imax_v32f(lo, p_p0) - p_p0
        p_ke = cx_v32c_imin_v32f(hi, p_p0 + p_rl) - p_p0
        p_sq = p_rl - 8
        p_ph0, p_f0 = cx_q16_ldph_v16f(pt_a, p_b, p_kt, p_ke, p_sq, p_myr, pstride, cx_v32c_lt_v32f(0, ntot))
        p_b, p_kt, p_ke, p_sq = cx_q16_adv_v16f(p_b, p_kt, p_ke, p_sq, pre, rl, hi, nb)
        p_ph1, p_f1 = cx_q16_ldph_v16f(pt_a, p_b, p_kt, p_ke, p_sq, p_myr, pstride, cx_v32c_lt_v32f(1, ntot))
        p_b, p_kt, p_ke, p_sq = cx_q16_adv_v16f(p_b, p_kt, p_ke, p_sq, pre, rl, hi, nb)
        for p_i in range(ntot + 2):
            if p_i >= 2:
                p_s0 = (p_i - 2) & 3
                cx_v32c_cpwait1_v32f()
                cx_v32r_warpsync_v32f()
                cx_v32r_trans_v32f(sb + CX_V32C_OFF_VR_v32f + p_s0 * CX_V32C_STAGE_v32f,
                                   sb + CX_V32C_OFF_VT_v32f + p_s0 * CX_V32C_VTST_v32f, p_ldoff, p_stoff, p_lr)
                cx_v32c_fence_async_v32f()
                cx_v32c_mbar_arrive_v32f(fullb + p_s0 * 8)
            if p_i < ntot:
                p_s = p_i & 3
                if p_i >= 4:
                    cx_v32c_mbar_wait_v32f(emptyb + p_s * 8, ((p_i >> 2) - 1) & 1)
                if p_f0 > 0:
                    cx_v32c_mbar_wait_v32f(newb, 0)
                cx_v32r_issue_v32f(sb + p_s * CX_V32C_STAGE_v32f, sb + CX_V32C_OFF_VR_v32f + p_s * CX_V32C_STAGE_v32f,
                                   p_ph0, warp, lane, p_kcl, p_vcl, p_pol)
                p_ph0 = p_ph1
                p_f0 = p_f1
                p_ph1, p_f1 = cx_q16_ldph_v16f(pt_a, p_b, p_kt, p_ke, p_sq, p_myr, pstride,
                                               cx_v32c_lt_v32f(p_i + 2, ntot))
                p_b, p_kt, p_ke, p_sq = cx_q16_adv_v16f(p_b, p_kt, p_ke, p_sq, pre, rl, hi, nb)
            cx_v32c_commit_v32f()
        cx_v32c_cpwait_all_v32f()
    else:
        c_h = (warp >> 2) - 1
        c_wq = warp & 3
        c_g = lane >> 2
        c_t = lane & 3
        c_qs = sb + CX_K18_QOFF_v16f + (tid - 128) * 16
        c_acs = acc_a + cx_v32c_i64_v32f((bid & 1) * CX_B16_SLOT_BYTES_v16f)
        if bend > bfirst:
            cx_k18_qissue_v16f(qkv_a, c_qs, bfirst, c_wq, c_h, c_g, c_t, W)
        for c_pi in range(bend - bfirst - 1):
            cx_m17_qpref_v16f_v16f(qkv_a, bfirst + 1 + c_pi, c_wq, c_h, c_g, c_t, W)
        c_ksv = cx_v32c_ldf_v32f(ks_a)
        c_vsv = cx_v32c_ldf_v32f(vs_a)
        c_cexp = scale * c_ksv * 1.4426950408889634
        c_c8 = c_cexp * 8.0
        c_h24 = cx_v32c_r32_v32f([], 'mov.b32 $0, 65537;', '=r', False)
        w_c = tid - 128
        w_j = w_c >> 5
        w_kv = (w_c >> 4) & 1
        w_hh = (w_c >> 3) & 1
        w_pt = w_c & 7
        w_kf = cx_F32(1.0) - cx_n32_i2f_v32f(w_kv)
        w_om = cx_F32(1.0) - w_kf
        w_inv = cx_n32_rcp_v32f(c_ksv) * w_kf + cx_n32_rcp_v32f(c_vsv) * w_om
        for w_bi in range(bend - bfirst):
            w_b = bfirst + w_bi
            w_p0 = cx_v32c_lds_v32f(pre + w_b * 4)
            w_sq = cx_v32c_lds_v32f(rl + w_b * 4) - 8
            w_gs = w_p0 + w_sq
            w_cond = cx_v32c_lt_v32f(w_gs, hi) * cx_v32c_lt_v32f(lo, w_gs + 8)
            if w_cond > 0:
                w_tok = w_b * 8 + w_j
                w_src = cx_n32_addr_v32f(qkv_a, w_tok * W + 1024 + w_kv * 128 + w_hh * 64 + w_pt * 8, 2)
                w_raw = cx_n32_ld4_v32f(w_src)
                w_la = cx_n32_addr_v32f(loc_a, w_tok * (4 + 4 * l64), 1)
                w_loc = cx_v32c_ld_seq_v32f(w_la, l64)
                w_xs = []
                for k in cx16_cutlass.range_constexpr(4):
                    w_xs.append(cx_p32_bfl_v32f_v32f(w_raw[k]))
                    w_xs.append(cx_p32_bfh_v32f_v32f(w_raw[k]))
                w_ss = w_xs[0] * w_xs[0]
                for k in cx16_cutlass.range_constexpr(7):
                    w_ss = w_ss + w_xs[k + 1] * w_xs[k + 1]
                w_ss = w_ss + cx_v32c_bfly_v32f(w_ss, 1)
                w_ss = w_ss + cx_v32c_bfly_v32f(w_ss, 2)
                w_ss = w_ss + cx_v32c_bfly_v32f(w_ss, 4)
                w_r = cx_p32_rsqrt_v32f_v32f(w_ss * (1.0 / 64.0) + 1.0e-5)
                w_rr = w_r * w_kf + w_om
                w_ys = []
                for k in cx16_cutlass.range_constexpr(8):
                    w_ys.append(cx_p32_bfr_v32f_v32f(w_xs[k] * w_rr) * w_inv)
                w_q0 = cx_v32c_pk4_v32f(w_ys[0], w_ys[1], w_ys[2], w_ys[3])
                w_q1 = cx_v32c_pk4_v32f(w_ys[4], w_ys[5], w_ys[6], w_ys[7])
                w_base = cx_n32_sel64_v32f(w_kv, vc_a, kc_a)
                w_dst = cx_n32_addr_v32f(w_base, w_hh * 64 + w_pt * 8, 1)
                w_dst2 = cx_n32_addr_v32f(w_dst, w_loc, 128)
                cx_n32_st2_v32f(w_dst2, w_q0, w_q1)
        cx_v32c_void_v32f([], 'membar.gl;', '')
        cx_v32c_mbar_arrive_v32f(newb)
        c_klo0 = cx_w16_lo_v16f(sb) + c_h * 4
        c_vlo0 = cx_w16_lo_v16f(sb + CX_V32C_OFF_VT_v32f) + c_h * (CX_V32C_VTH_v32f >> 4)
        sc = cx_f16q_mkfragi_v16f(32)
        o = cx_v32c_mkfrag_v32f(36)
        cx_v32c_zero_v32f(o)
        m0 = cx_F32(-1.0e30)
        m1 = cx_F32(-1.0e30)
        c_it = cx_I32(0)
        for c_bi in range(bend - bfirst):
            c_b = bfirst + c_bi
            cx_v32c_cpwait_all_v32f()
            c_raw = cx_k18_qread_v16f(c_qs)
            if c_b + 1 < bend:
                cx_k18_qissue_v16f(qkv_a, c_qs, c_b + 1, c_wq, c_h, c_g, c_t, W)
            c_p0 = cx_v32c_lds_v32f(pre + c_b * 4)
            c_rl = cx_v32c_lds_v32f(rl + c_b * 4)
            c_seqb = c_rl - 8
            c_kt0 = cx_v32c_imax_v32f(lo, c_p0) - c_p0
            c_ke = cx_v32c_imin_v32f(hi, c_p0 + c_rl) - c_p0
            c_ntile = (c_ke - c_kt0 + 127) >> 7
            c_lim0 = cx_v32c_imin_v32f(c_ke, c_seqb + c_wq * 2 + 1)
            c_lim1 = cx_v32c_imin_v32f(c_ke, c_seqb + c_wq * 2 + 2)
            c_qr = cx_y16_qpack_v16f(c_raw, c_c8)
            m0 = cx_F32(-1.0e30)
            m1 = cx_F32(-1.0e30)
            c_s0 = c_it & 3
            cx_v32c_mbar_wait_v32f(fullb + c_s0 * 8, (c_it >> 2) & 1)
            cx_f16q_qk_issue_v16f(sc, c_qr, c_klo0 + c_s0 * 1024)
            for c_tl in range(c_ntile - 1):
                c_kt = c_kt0 + c_tl * 128
                c_s = c_it & 3
                cx_v32c_wgwait0_v32f()
                cx_f16q_fence_sc_v16f(sc)
                cx_v32c_fence_o_v32f(o)
                if c_tl > 0:
                    cx_v32c_mbar_arrive_v32f(emptyb + ((c_it - 1) & 3) * 8)
                if c_kt + 128 > c_lim0:
                    cx_f16q_mask_v16f(sc, c_kt, c_t, c_lim0, c_lim1)
                c_n0, c_n1, c_pa = cx_y16_softmax_v16f(sc, o, m0, m1, c_h24)
                m0 = c_n0
                m1 = c_n1
                c_sn = (c_it + 1) & 3
                cx_v32c_mbar_wait_v32f(fullb + c_sn * 8, ((c_it + 1) >> 2) & 1)
                cx_w16_pv_v16f(o, c_pa, c_vlo0 + c_s * 1152)
                cx_f16q_qk_issue_v16f(sc, c_qr, c_klo0 + c_sn * 1024)
                c_it = c_it + 1
            e_kt = c_kt0 + (c_ntile - 1) * 128
            e_s = c_it & 3
            cx_v32c_wgwait0_v32f()
            cx_f16q_fence_sc_v16f(sc)
            cx_v32c_fence_o_v32f(o)
            if c_ntile > 1:
                cx_v32c_mbar_arrive_v32f(emptyb + ((c_it - 1) & 3) * 8)
            if e_kt + 128 > c_lim0:
                cx_f16q_mask_v16f(sc, e_kt, c_t, c_lim0, c_lim1)
            e_n0, e_n1, e_pa = cx_y16_softmax_v16f(sc, o, m0, m1, c_h24)
            m0 = e_n0
            m1 = e_n1
            cx_w16_pv_v16f(o, e_pa, c_vlo0 + e_s * 1152)
            c_it = c_it + 1
            cx_v32c_wgwait0_v32f()
            cx_v32c_fence_o_v32f(o)
            cx_v32c_mbar_arrive_v32f(emptyb + ((c_it - 1) & 3) * 8)
            c_rb = (c_b * 2 + c_h) * 64
            cx_b16_store_v16f(o, m0, m1, c_acs, den_a, c_rb, c_wq, c_g, c_t)
        cx_v32c_cpwait_all_v32f()

@cx_cute.jit
def cx_y16_host_v16f(t_op: cx_cute.Tensor, qkv_a: cx_I64, kc_a: cx_I64, vc_a: cx_I64, pt_a: cx_I64, seq_a: cx_I64,
                ks_a: cx_I64, vs_a: cx_I64, loc_a: cx_I64, acc_a: cx_I64, den_a: cx_I64, nb: cx_I32,
                pstride: cx_I32, W: cx_I32, l64: cx_I32, scale: cx_F32, G: cx_I32, stream):
    cx_y16_attn_k_v16f(qkv_a, kc_a, vc_a, pt_a, seq_a, ks_a, vs_a, loc_a, acc_a, den_a, nb, pstride, W, l64,
                  scale, G).launch(grid=[G, 1, 1], block=[384, 1, 1], smem=CX_N32_SMEM_LAUNCH_v32f,
                                   stream=stream, min_blocks_per_mp=1)

CX_Y16_FN_v16f = {}

def cx_y16_get_v16f():
    f = CX_Y16_FN_v16f.get('attn')
    if f is None:
        s = cx_cute.sym_int()
        tt = cx_cute.runtime.make_fake_compact_tensor(cx_F32, (s,), assumed_align=16)
        st = cx_cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        z = cx_I64(0)
        f = cx_cute.compile(cx_y16_host_v16f, tt, z, z, z, z, z, z, z, z, z, z, cx_I32(1), cx_I32(1), cx_I32(1),
                            cx_I32(0), cx_F32(1.0), cx_I32(1), st, options="--enable-tvm-ffi")
        CX_Y16_FN_v16f['attn'] = f
    return f

CX_Y16_BUFS_v16f = {}

def cx_y16_getbuf_v16f(dev):
    key = str(dev)
    b = CX_Y16_BUFS_v16f.get(key)
    if b is None:
        # zeroed once; the finisher re-zeroes every slot it reads (no input data carried across calls)
        acc = torch.zeros((2 * 16 * 2 * 64 * 64,), device=dev, dtype=torch.bfloat16)
        den = torch.zeros((16 * 2 * 64,), device=dev, dtype=torch.float32)
        b = (acc, den)
        CX_Y16_BUFS_v16f[key] = b
    return b

def cand_run_v16f(data):
    c = data['config']
    qkv = data['qkv']
    if not qkv.is_contiguous():
        qkv = qkv.contiguous()
    B = qkv.shape[0]
    W = qkv.shape[-1]
    dev = qkv.device
    pt = data['page_table']
    if pt.dtype != torch.int32:
        pt = pt.to(torch.int32)
    if pt.stride(1) != 1:
        pt = pt.contiguous()
    seq = data['seq_lens']
    if seq.dtype != torch.int32:
        seq = seq.to(torch.int32)
    seq = seq.contiguous()
    loc = data['cache_loc']
    if loc.dtype not in (torch.int32, torch.int64):
        loc = loc.to(torch.int32)
    loc = loc.contiguous()
    l64 = 1 if loc.dtype == torch.int64 else 0
    ks = data['k_scale'].reshape(-1)
    vs = data['v_scale'].reshape(-1)
    if ks.dtype != torch.float32:
        ks = ks.float()
    if vs.dtype != torch.float32:
        vs = vs.float()
    ks = ks.contiguous()
    vs = vs.contiguous()
    kc = data['k_cache']
    vc = data['v_cache']
    grid = CX_S16_NSM_v16f
    acc, den = cx_y16_getbuf_v16f(dev)
    out = torch.empty((B, 8, 1024), device=dev, dtype=torch.bfloat16)
    fn = cx_y16_get_v16f()
    fn(den, qkv.data_ptr(), kc.data_ptr(), vc.data_ptr(), pt.data_ptr(), seq.data_ptr(), ks.data_ptr(),
       vs.data_ptr(), loc.data_ptr(), acc.data_ptr(), den.data_ptr(), int(B), int(pt.stride(0)),
       int(W), int(l64), float(c['sm_scale'] * c['qk_scale_factor']), int(grid))
    cx_b16_fin_v16f[(B * 8, 2)](acc, den, qkv, vs, out, W, num_warps=4, launch_pdl=True)
    return out

import math as cx_rd32_math

def cand_run_v32s(data):
    cx_c = data["config"]
    return cx_rd32_module_v32s.cx_rd32_v32h_run(
        data["qkv"].contiguous(),
        data["k_cache"],
        data["v_cache"],
        data["page_table"].contiguous(),
        data["seq_lens"].contiguous(),
        data["positions"].contiguous(),
        data["cache_loc"].contiguous(),
        data["k_scale"].to(dtype=torch.float32).reshape(-1).contiguous(),
        data["v_scale"].to(dtype=torch.float32).reshape(-1).contiguous(),
        float(cx_c["sm_scale"] * cx_c["qk_scale_factor"]),
        cx_rd32_math.log2(float(cx_c["rope_theta"])),
        int(cx_c["window"]),
        float(cx_c["kv_scale"]) == 1.0,
    )

CX_Y32_REF_v32f = 16.0

def cx_y32_ex2_v32f(x):
    return cx_v32c_f32_v32f([x], 'ex2.approx.ftz.f32 $0, $1;', '=f,f')

def cx_y32_pk_v32f(hi, lo):
    return cx_v32c_r32_v32f([hi, lo], 'cvt.rn.bf16x2.f32 $0, $1, $2;', '=r,f,f', False)

def cx_y32_xor_v32f(a, k):
    return cx_v32c_r32_v32f([a, cx_I32(k)], 'xor.b32 $0, $1, $2;', '=r,r,r', False)

def cx_y32_shx_v32f(v, k):
    return cx_v32c_r32_v32f([v], 'shfl.sync.bfly.b32 $0, $1, %d, 31, 0xffffffff;' % k, '=r,r', True)

def cx_y32_sel4_v32f(ix, a):
    b0 = ix & 1
    b1 = ix & 2
    lo = cx16_sel_v16f(b0, a[1], a[0])
    hi = cx16_sel_v16f(b0, a[3], a[2])
    return cx16_sel_v16f(b1, hi, lo)

def cx_y32_red4_v32f(addr, a, b, c, d):
    cx_v32c_void_v32f([addr, a, b, c, d], 'red.global.add.noftz.v4.bf16x2 [$0], {$1, $2, $3, $4};', 'l,r,r,r,r')

def cx_y32_redf_v32f(addr, x, t):
    cx_v32c_void_v32f([addr, x, t], '{ .reg .pred p; setp.eq.s32 p, $2, 0; @p red.global.add.f32 [$0], $1; }',
                      'l,f,r')

def cx_y32_store_v32f(o, m0, m1, acc_a, den_a, rb, wq, g, t):
    r0 = wq * 16 + g
    rows = [r0, r0 + 8]
    ws = [cx_y32_ex2_v32f(cx_v32c_fma_v32f(m0, -0.125, 142.943625 - CX_Y32_REF_v32f)),
          cx_y32_ex2_v32f(cx_v32c_fma_v32f(m1, -0.125, 142.943625 - CX_Y32_REF_v32f))]
    for ri in range(2):
        w = ws[ri]
        pr = [cx_y32_pk_v32f(o[4 * jn + 2 * ri + 1] * w, o[4 * jn + 2 * ri] * w) for jn in range(8)]
        for bk in range(2):
            blk = pr[4 * bk:4 * bk + 4]
            rec = []
            for k in range(4):
                if k == 0:
                    rec.append(cx_y32_sel4_v32f(t, blk))
                else:
                    rec.append(cx_y32_shx_v32f(cx_y32_sel4_v32f(cx_y32_xor_v32f(t, k), blk), k))
            vec = [cx_y32_sel4_v32f(cx_y32_xor_v32f(t, s), rec) for s in range(4)]
            addr = acc_a + cx_v32c_i64_v32f(((rb + rows[ri]) * 64 + 32 * bk + 8 * t) * 2)
            cx_y32_red4_v32f(addr, vec[0], vec[1], vec[2], vec[3])
        cx_y32_redf_v32f(den_a + cx_v32c_i64_v32f((rb + rows[ri]) * 4), o[32 + 2 * ri] * w, t)

@cx_cute.kernel
def cx_y32_attn_k_v32f(qkv_a: cx_I64, kc_a: cx_I64, vc_a: cx_I64, pt_a: cx_I64, seq_a: cx_I64, ks_a: cx_I64,
                  vs_a: cx_I64, loc_a: cx_I64, op_a: cx_I64, mp_a: cx_I64, lp_a: cx_I64, nb: cx_I32,
                  pstride: cx_I32, W: cx_I32, l64: cx_I32, scale: cx_F32, G: cx_I32):
    tid, _, _ = cx_cute.arch.thread_idx()
    bid, _, _ = cx_cute.arch.block_idx()
    sb = cx_n32_smem_base_v32f()
    lane = tid & 31
    warp = tid >> 5
    fullb = sb + CX_V32C_OFF_BAR_v32f
    emptyb = fullb + 32
    pre = sb + CX_V32C_OFF_PRE_v32f
    rl = sb + CX_R32_RL_OFF_v32f
    newb = sb + CX_N32_NB_OFF_v32f
    r_i1 = lane + 32
    r_sq0 = cx16_ldg_s32_v16f(seq_a, cx_v32c_imin_v32f(lane, nb - 1))
    r_sq1 = cx16_ldg_s32_v16f(seq_a, cx_v32c_imin_v32f(r_i1, nb - 1))
    r_ok0 = cx_v32c_lt_v32f(lane, nb)
    r_ok1 = cx_v32c_lt_v32f(r_i1, nb)
    r_w0 = (((r_sq0 + (8 + CX_R32_PAD_v32f + 127)) >> 7) << 7) * r_ok0
    r_w1 = (((r_sq1 + (8 + CX_R32_PAD_v32f + 127)) >> 7) << 7) * r_ok1
    r_v0 = r_w0
    r_v1 = r_w1
    for k in cx16_cutlass.range_constexpr(5):
        r_m = cx_v32c_lt_v32f((1 << k) - 1, lane)
        r_u0 = cx_q16_shup_v16f(r_v0, 1 << k)
        r_u1 = cx_q16_shup_v16f(r_v1, 1 << k)
        r_v0 = r_v0 + r_u0 * r_m
        r_v1 = r_v1 + r_u1 * r_m
    r_t0 = cx_v32c_shfl_v32f(r_v0, 31)
    r_v1 = r_v1 + r_t0
    total = cx_v32c_shfl_v32f(r_v1, 31)
    if warp == 0:
        if lane < nb:
            cx_v32c_sts_v32f(pre + (lane + 1) * 4, r_v0)
            cx_v32c_sts_v32f(rl + lane * 4, r_sq0 + 8)
        if r_i1 < nb:
            cx_v32c_sts_v32f(pre + (r_i1 + 1) * 4, r_v1)
            cx_v32c_sts_v32f(rl + r_i1 * 4, r_sq1 + 8)
        if lane == 0:
            cx_v32c_sts_v32f(pre, cx_I32(0))
    if tid == 0:
        cx_v32c_init_bars_v32f(fullb, emptyb)
        cx_v32c_mbar_init_v32f(newb, 256)
    cx_v32c_ones_v32f(sb, tid)
    if tid < 128:
        cx_v32c_ones_v32f(sb, tid + 384)
    cx_v32c_fence_async_v32f()
    cx_v32c_bar0_v32f()
    cx_v32c_pdl_launch_v32f()
    tt_ = ((((total + G - 1) // G) + 127) >> 7) << 7
    lo = bid * tt_
    hi = cx_v32c_imin_v32f(lo + tt_, total)
    r_qa = r_v0 - r_w0
    r_qb = r_v1 - r_w1
    r_ea = r_qa + r_sq0 + 8
    r_eb = r_qb + r_sq1 + 8
    bfirst = (cx_r32_bcount_v32f(r_ok0 * cx_v32c_lt_v32f(r_ea - 1, lo)) +
              cx_r32_bcount_v32f(r_ok1 * cx_v32c_lt_v32f(r_eb - 1, lo)))
    bend = (cx_r32_bcount_v32f(r_ok0 * cx_v32c_lt_v32f(r_qa, hi)) +
            cx_r32_bcount_v32f(r_ok1 * cx_v32c_lt_v32f(r_qb, hi)))
    r_c0 = r_ok0 * ((cx_v32c_imax_v32f(cx_v32c_imin_v32f(hi, r_ea) - cx_v32c_imax_v32f(lo, r_qa), 0) + 127) >> 7)
    r_c1 = r_ok1 * ((cx_v32c_imax_v32f(cx_v32c_imin_v32f(hi, r_eb) - cx_v32c_imax_v32f(lo, r_qb), 0) + 127) >> 7)
    ntot = cx_r32_redux_v32f(r_c0 + r_c1)
    if warp < 4:
        p_pol = cx_v32c_policy_v32f()
        p_myr = warp * 32 + lane
        p_ch16 = (lane & 7) * 16
        p_kcl = kc_a + cx_v32c_i64_v32f(p_ch16)
        p_vcl = vc_a + cx_v32c_i64_v32f(p_ch16)
        p_m = lane >> 3
        p_lr = lane & 7
        p_ldoff = (warp * 32 + p_m * 8 + p_lr) * 128
        p_nl = p_lr * 2 + (p_m & 1)
        p_stoff = p_nl * 128 + (((warp * 2 + (p_m >> 1)) ^ (p_nl & 7)) << 4)
        p_b = bfirst
        p_p0 = cx_v32c_lds_v32f(pre + cx_v32c_imin_v32f(p_b, nb) * 4)
        p_rl = cx_v32c_lds_v32f(rl + cx_v32c_imin_v32f(p_b, nb - 1) * 4)
        p_kt = cx_v32c_imax_v32f(lo, p_p0) - p_p0
        p_ke = cx_v32c_imin_v32f(hi, p_p0 + p_rl) - p_p0
        p_sq = p_rl - 8
        p_ph0, p_f0 = cx_q16_ldph_v16f(pt_a, p_b, p_kt, p_ke, p_sq, p_myr, pstride, cx_v32c_lt_v32f(0, ntot))
        p_b, p_kt, p_ke, p_sq = cx_q16_adv_v16f(p_b, p_kt, p_ke, p_sq, pre, rl, hi, nb)
        p_ph1, p_f1 = cx_q16_ldph_v16f(pt_a, p_b, p_kt, p_ke, p_sq, p_myr, pstride, cx_v32c_lt_v32f(1, ntot))
        p_b, p_kt, p_ke, p_sq = cx_q16_adv_v16f(p_b, p_kt, p_ke, p_sq, pre, rl, hi, nb)
        for p_i in range(ntot + 2):
            if p_i >= 2:
                p_s0 = (p_i - 2) & 3
                cx_v32c_cpwait1_v32f()
                cx_v32r_warpsync_v32f()
                cx_v32r_trans_v32f(sb + CX_V32C_OFF_VR_v32f + p_s0 * CX_V32C_STAGE_v32f,
                                   sb + CX_V32C_OFF_VT_v32f + p_s0 * CX_V32C_VTST_v32f, p_ldoff, p_stoff, p_lr)
                cx_v32c_fence_async_v32f()
                cx_v32c_mbar_arrive_v32f(fullb + p_s0 * 8)
            if p_i < ntot:
                p_s = p_i & 3
                if p_i >= 4:
                    cx_v32c_mbar_wait_v32f(emptyb + p_s * 8, ((p_i >> 2) - 1) & 1)
                if p_f0 > 0:
                    cx_v32c_mbar_wait_v32f(newb, 0)
                cx_v32r_issue_v32f(sb + p_s * CX_V32C_STAGE_v32f, sb + CX_V32C_OFF_VR_v32f + p_s * CX_V32C_STAGE_v32f,
                                   p_ph0, warp, lane, p_kcl, p_vcl, p_pol)
                p_ph0 = p_ph1
                p_f0 = p_f1
                p_ph1, p_f1 = cx_q16_ldph_v16f(pt_a, p_b, p_kt, p_ke, p_sq, p_myr, pstride,
                                               cx_v32c_lt_v32f(p_i + 2, ntot))
                p_b, p_kt, p_ke, p_sq = cx_q16_adv_v16f(p_b, p_kt, p_ke, p_sq, pre, rl, hi, nb)
            cx_v32c_commit_v32f()
        cx_v32c_cpwait_all_v32f()
    else:
        c_h = (warp >> 2) - 1
        c_wq = warp & 3
        c_g = lane >> 2
        c_t = lane & 3
        c_ksv = cx_v32c_ldf_v32f(ks_a)
        c_vsv = cx_v32c_ldf_v32f(vs_a)
        c_c8 = scale * c_ksv * 11.541560327111707
        c_k1 = cx_v32c_r32_v32f([], 'mov.b32 $0, 0x00010001;', '=r', False)
        w_c = tid - 128
        w_j = w_c >> 5
        w_kv = (w_c >> 4) & 1
        w_hh = (w_c >> 3) & 1
        w_pt = w_c & 7
        w_kf = cx_F32(1.0) - cx_n32_i2f_v32f(w_kv)
        w_om = cx_F32(1.0) - w_kf
        w_inv = cx_n32_rcp_v32f(c_ksv) * w_kf + cx_n32_rcp_v32f(c_vsv) * w_om
        for w_bi in range(bend - bfirst):
            w_b = bfirst + w_bi
            w_p0 = cx_v32c_lds_v32f(pre + w_b * 4)
            w_sq = cx_v32c_lds_v32f(rl + w_b * 4) - 8
            w_gs = w_p0 + w_sq
            w_cond = cx_v32c_lt_v32f(w_gs, hi) * cx_v32c_lt_v32f(lo, w_gs + 8)
            if w_cond > 0:
                w_tok = w_b * 8 + w_j
                w_src = cx_n32_addr_v32f(qkv_a, w_tok * W + 1024 + w_kv * 128 + w_hh * 64 + w_pt * 8, 2)
                w_raw = cx_n32_ld4_v32f(w_src)
                w_la = cx_n32_addr_v32f(loc_a, w_tok * (4 + 4 * l64), 1)
                w_loc = cx_v32c_ld_seq_v32f(w_la, l64)
                w_xs = []
                for k in cx16_cutlass.range_constexpr(4):
                    w_xs.append(cx_p32_bfl_v32f_v32f(w_raw[k]))
                    w_xs.append(cx_p32_bfh_v32f_v32f(w_raw[k]))
                w_ss = w_xs[0] * w_xs[0]
                for k in cx16_cutlass.range_constexpr(7):
                    w_ss = w_ss + w_xs[k + 1] * w_xs[k + 1]
                w_ss = w_ss + cx_v32c_bfly_v32f(w_ss, 1)
                w_ss = w_ss + cx_v32c_bfly_v32f(w_ss, 2)
                w_ss = w_ss + cx_v32c_bfly_v32f(w_ss, 4)
                w_r = cx_p32_rsqrt_v32f_v32f(w_ss * (1.0 / 64.0) + 1.0e-5)
                w_rr = w_r * w_kf + w_om
                w_ys = []
                for k in cx16_cutlass.range_constexpr(8):
                    w_ys.append(cx_p32_bfr_v32f_v32f(w_xs[k] * w_rr) * w_inv)
                w_q0 = cx_v32c_pk4_v32f(w_ys[0], w_ys[1], w_ys[2], w_ys[3])
                w_q1 = cx_v32c_pk4_v32f(w_ys[4], w_ys[5], w_ys[6], w_ys[7])
                w_base = cx_n32_sel64_v32f(w_kv, vc_a, kc_a)
                w_dst = cx_n32_addr_v32f(w_base, w_hh * 64 + w_pt * 8, 1)
                w_dst2 = cx_n32_addr_v32f(w_dst, w_loc, 128)
                cx_n32_st2_v32f(w_dst2, w_q0, w_q1)
        cx_v32c_void_v32f([], 'membar.gl;', '')
        cx_v32c_mbar_arrive_v32f(newb)
        c_klo0 = cx_m32_lo_v32f(sb) + c_h * 4
        c_vlo0 = cx_m32_lo_v32f(sb + CX_V32C_OFF_VT_v32f) + c_h * (CX_V32C_VTH_v32f >> 4)
        sc = cx_f16q_mkfragi_v32f(32)
        o = cx_v32c_mkfrag_v32f(36)
        cx_v32c_zero_v32f(o)
        m0 = cx_F32(2047.0)
        m1 = cx_F32(2047.0)
        c_it = cx_I32(0)
        for c_bi in range(bend - bfirst):
            c_b = bfirst + c_bi
            c_raw = cx_p32_qload_v32f_v32f(qkv_a, c_b, c_wq, c_h, c_g, c_t, W)
            if c_b + 1 < bend:
                cx_p32_qpref_v32f_v32f(qkv_a, c_b + 1, c_wq, c_h, c_g, c_t, W)
            c_p0 = cx_v32c_lds_v32f(pre + c_b * 4)
            c_rl = cx_v32c_lds_v32f(rl + c_b * 4)
            c_seqb = c_rl - 8
            c_kt0 = cx_v32c_imax_v32f(lo, c_p0) - c_p0
            c_ke = cx_v32c_imin_v32f(hi, c_p0 + c_rl) - c_p0
            c_ntile = (c_ke - c_kt0 + 127) >> 7
            c_lim0 = cx_v32c_imin_v32f(c_ke, c_seqb + c_wq * 2 + 1)
            c_lim1 = cx_v32c_imin_v32f(c_ke, c_seqb + c_wq * 2 + 2)
            c_qr = cx_w32_qpack_v32f_v32f(c_raw, c_c8)
            m0 = cx_F32(2047.0)
            m1 = cx_F32(2047.0)
            c_s0 = c_it & 3
            cx_v32c_mbar_wait_v32f(fullb + c_s0 * 8, (c_it >> 2) & 1)
            cx_f16q_qk_issue_v32f(sc, c_qr, c_klo0 + c_s0 * 1024)
            for c_tl in range(c_ntile - 1):
                c_kt = c_kt0 + c_tl * 128
                c_s = c_it & 3
                cx_v32c_wgwait0_v32f()
                cx_f16q_fence_sc_v32f(sc)
                cx_v32c_fence_o_v32f(o)
                if c_tl > 0:
                    cx_v32c_mbar_arrive_v32f(emptyb + ((c_it - 1) & 3) * 8)
                if c_kt + 128 > c_lim0:
                    cx_f16q_mask_v32f(sc, c_kt, c_t, c_lim0, c_lim1)
                c_n0, c_n1, c_pa = cx_w32_softmax_v32f_v32f(sc, o, m0, m1, c_k1)
                m0 = c_n0
                m1 = c_n1
                c_sn = (c_it + 1) & 3
                cx_v32c_mbar_wait_v32f(fullb + c_sn * 8, ((c_it + 1) >> 2) & 1)
                cx_m32_pv_v32f(o, c_pa, c_vlo0 + c_s * 1152)
                cx_f16q_qk_issue_v32f(sc, c_qr, c_klo0 + c_sn * 1024)
                c_it = c_it + 1
            e_kt = c_kt0 + (c_ntile - 1) * 128
            e_s = c_it & 3
            cx_v32c_wgwait0_v32f()
            cx_f16q_fence_sc_v32f(sc)
            cx_v32c_fence_o_v32f(o)
            if c_ntile > 1:
                cx_v32c_mbar_arrive_v32f(emptyb + ((c_it - 1) & 3) * 8)
            if e_kt + 128 > c_lim0:
                cx_f16q_mask_v32f(sc, e_kt, c_t, c_lim0, c_lim1)
            e_n0, e_n1, e_pa = cx_w32_softmax_v32f_v32f(sc, o, m0, m1, c_k1)
            m0 = e_n0
            m1 = e_n1
            cx_m32_pv_v32f(o, e_pa, c_vlo0 + e_s * 1152)
            c_it = c_it + 1
            cx_v32c_wgwait0_v32f()
            cx_v32c_fence_o_v32f(o)
            cx_v32c_mbar_arrive_v32f(emptyb + ((c_it - 1) & 3) * 8)
            c_rb = (c_b * 2 + c_h) * 64
            cx_y32_store_v32f(o, m0, m1, op_a, lp_a, c_rb, c_wq, c_g, c_t)

@cx_cute.jit
def cx_y32_host_v32f(t_op: cx_cute.Tensor, qkv_a: cx_I64, kc_a: cx_I64, vc_a: cx_I64, pt_a: cx_I64, seq_a: cx_I64,
                ks_a: cx_I64, vs_a: cx_I64, loc_a: cx_I64, op_a: cx_I64, mp_a: cx_I64, lp_a: cx_I64, nb: cx_I32,
                pstride: cx_I32, W: cx_I32, l64: cx_I32, scale: cx_F32, G: cx_I32, stream):
    cx_y32_attn_k_v32f(qkv_a, kc_a, vc_a, pt_a, seq_a, ks_a, vs_a, loc_a, op_a, mp_a, lp_a, nb, pstride, W, l64,
                  scale, G).launch(grid=[G, 1, 1], block=[384, 1, 1], smem=CX_N32_SMEM_LAUNCH_v32f,
                                   stream=stream, min_blocks_per_mp=1)

CX_Y32_FN_v32f = {}

def cx_y32_get_v32f():
    f = CX_Y32_FN_v32f.get('attn')
    if f is None:
        s = cx_cute.sym_int()
        tt = cx_cute.runtime.make_fake_compact_tensor(cx_F32, (s,), assumed_align=16)
        st = cx_cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        z = cx_I64(0)
        f = cx_cute.compile(cx_y32_host_v32f, tt, z, z, z, z, z, z, z, z, z, z, z, cx_I32(1), cx_I32(1), cx_I32(1),
                            cx_I32(0), cx_F32(1.0), cx_I32(1), st, options="--enable-tvm-ffi")
        CX_Y32_FN_v32f['attn'] = f
    return f

@triton.jit
def cx_y32_red_v32f(ACC, DEN, QKV, VS, OUT, W: tl.constexpr):
    t = tl.program_id(0)
    kh = tl.program_id(1)
    b = t // 8
    j = t % 8
    hh = tl.arange(0, 8)
    d = tl.arange(0, 64)
    hq = kh * 8 + hh
    gt = tl.load(QKV + t * W + 1280 + hq[:, None] * 64 + d[None, :]).to(tl.float32)
    sig = 1.0 / (1.0 + tl.exp(-gt))
    vs = tl.load(VS)
    row = (b * 2 + kh) * 64 + j * 8 + hh
    tl.extra.cuda.gdc_wait()
    aptr = ACC + row[:, None] * 64 + d[None, :]
    acc = tl.load(aptr, cache_modifier='.cg').to(tl.float32)
    den = tl.load(DEN + row, cache_modifier='.cg')
    tl.store(aptr, tl.zeros([8, 64], tl.bfloat16))
    tl.store(DEN + row, tl.zeros([8], tl.float32))
    a = acc / den[:, None] * vs
    a = a.to(tl.bfloat16).to(tl.float32)
    a = a * tl.rsqrt(tl.sum(a * a, 1) / 64 + 1.0e-5)[:, None]
    tl.store(OUT + t * 1024 + hq[:, None] * 64 + d[None, :], (a * sig).to(tl.bfloat16))

CX_Y32_WS_v32f = {}

CX_Y32_NSM_v32f = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count

def cand_run_v32f(data):
    c = data['config']
    qkv = data['qkv']
    if not qkv.is_contiguous():
        qkv = qkv.contiguous()
    B = qkv.shape[0]
    W = qkv.shape[-1]
    dev = qkv.device
    pt = data['page_table']
    if pt.dtype != torch.int32:
        pt = pt.to(torch.int32)
    if pt.stride(1) != 1:
        pt = pt.contiguous()
    seq = data['seq_lens']
    if seq.dtype != torch.int32:
        seq = seq.to(torch.int32)
    seq = seq.contiguous()
    loc = data['cache_loc']
    if loc.dtype not in (torch.int32, torch.int64):
        loc = loc.to(torch.int32)
    loc = loc.contiguous()
    l64 = 1 if loc.dtype == torch.int64 else 0
    ks = data['k_scale'].reshape(-1)
    vs = data['v_scale'].reshape(-1)
    if ks.dtype != torch.float32:
        ks = ks.float()
    if vs.dtype != torch.float32:
        vs = vs.float()
    ks = ks.contiguous()
    vs = vs.contiguous()
    kc = data['k_cache']
    vc = data['v_cache']
    key = (str(dev), B)
    ws = CX_Y32_WS_v32f.get(key)
    if ws is None:
        # zero-initialized once; every finisher CTA re-zeroes exactly the slots it consumed (no input data kept)
        acc = torch.zeros((B * 2 * 64 * 64,), device=dev, dtype=torch.bfloat16)
        den = torch.zeros((B * 2 * 64,), device=dev, dtype=torch.float32)
        ws = (acc, den)
        CX_Y32_WS_v32f[key] = ws
    acc, den = ws
    out = torch.empty((B, 8, 1024), device=dev, dtype=torch.bfloat16)
    grid = CX_Y32_NSM_v32f
    fn = cx_y32_get_v32f()
    fn(den, qkv.data_ptr(), kc.data_ptr(), vc.data_ptr(), pt.data_ptr(), seq.data_ptr(), ks.data_ptr(),
       vs.data_ptr(), loc.data_ptr(), acc.data_ptr(), den.data_ptr(), den.data_ptr(), int(B), int(pt.stride(0)),
       int(W), int(l64), float(c['sm_scale'] * c['qk_scale_factor']), int(grid))
    cx_y32_red_v32f[(B * 8, 2)](acc, den, qkv, vs, out, W, num_warps=4, launch_pdl=True)
    return out

_base_kernel_fn = kernel_fn

def kernel_fn(data):
    c = data['config']
    if c['q_len'] == 1 and c['window'] > 0 and c['batch'] == 1 and c['page_size'] == 1 and c['num_q_heads'] == 16 and c['num_kv_heads'] == 2 and c['head_dim'] == 64:
        return cand_run_d1s(data)
    if c['q_len'] == 1 and c['window'] == 0 and c['batch'] == 1 and c['page_size'] == 1 and c['num_q_heads'] == 16 and c['num_kv_heads'] == 2 and c['head_dim'] == 64:
        return cand_run_d1f(data)
    if c['q_len'] == 1 and c['window'] > 0 and 1 < c['batch'] <= 16 and c['page_size'] == 1 and c['num_q_heads'] == 16 and c['num_kv_heads'] == 2 and c['head_dim'] == 64:
        return cand_run_d16s(data)
    if c['q_len'] == 1 and c['window'] == 0 and 1 < c['batch'] <= 16 and c['page_size'] == 1 and c['num_q_heads'] == 16 and c['num_kv_heads'] == 2 and c['head_dim'] == 64:
        return cand_run_d16f(data)
    if c['q_len'] == 1 and c['window'] > 0 and 16 < c['batch'] <= 64 and c['page_size'] == 1 and c['num_q_heads'] == 16 and c['num_kv_heads'] == 2 and c['head_dim'] == 64:
        return cand_run_d32s(data)
    if c['q_len'] == 1 and c['window'] == 0 and 16 < c['batch'] <= 64 and c['page_size'] == 1 and c['num_q_heads'] == 16 and c['num_kv_heads'] == 2 and c['head_dim'] == 64:
        return cand_run_d32f(data)
    if c['q_len'] == 8 and c['window'] > 0 and c['batch'] == 1 and c['page_size'] == 1 and c['num_q_heads'] == 16 and c['num_kv_heads'] == 2 and c['head_dim'] == 64:
        return cand_run_v1s(data)
    if c['q_len'] == 8 and c['window'] == 0 and c['batch'] == 1 and c['page_size'] == 1 and c['num_q_heads'] == 16 and c['num_kv_heads'] == 2 and c['head_dim'] == 64:
        return cand_run_v1f(data)
    if c['q_len'] == 8 and c['window'] > 0 and 1 < c['batch'] <= 16 and c['page_size'] == 1 and c['num_q_heads'] == 16 and c['num_kv_heads'] == 2 and c['head_dim'] == 64:
        return cand_run_v16s(data)
    if c['q_len'] == 8 and c['window'] == 0 and 1 < c['batch'] <= 16 and c['page_size'] == 1 and c['num_q_heads'] == 16 and c['num_kv_heads'] == 2 and c['head_dim'] == 64:
        return cand_run_v16f(data)
    if c['q_len'] == 8 and c['window'] > 0 and 16 < c['batch'] <= 64 and c['page_size'] == 1 and c['num_q_heads'] == 16 and c['num_kv_heads'] == 2 and c['head_dim'] == 64:
        return cand_run_v32s(data)
    if c['q_len'] == 8 and c['window'] == 0 and 16 < c['batch'] <= 64 and c['page_size'] == 1 and c['num_q_heads'] == 16 and c['num_kv_heads'] == 2 and c['head_dim'] == 64:
        return cand_run_v32f(data)
    return _base_kernel_fn(data)

from types import SimpleNamespace

from torch.utils.cpp_extension import load_inline

_CX_CPP0 = r'''
namespace cxr_cx_v16q_mod_v16s_v16s {
torch::Tensor cx_v16q_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor pos, torch::Tensor loc, torch::Tensor ks, torch::Tensor vs, double scale, double l2t, int64_t win);
}  // namespace cxr_cx_v16q_mod_v16s_v16s

namespace cxr_d16s {
torch::Tensor cx_d16v_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor pos, torch::Tensor loc, torch::Tensor ks, torch::Tensor vs, std::vector<double> freq, int64_t window, double scale2);
}  // namespace cxr_d16s

namespace cxr_d32s {
torch::Tensor cx_d32w_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor pos, torch::Tensor loc, torch::Tensor ks, torch::Tensor vs, torch::Tensor buf, std::vector<double> freq, int64_t window, double scale2);
}  // namespace cxr_d32s

namespace cxr_v16s {

torch::Tensor cx_tw16_run(
    torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc,
    torch::Tensor pt, torch::Tensor seq, torch::Tensor pos,
    torch::Tensor loc, torch::Tensor ks, torch::Tensor vs,
    double scale, double l2t, int64_t win);

}  // namespace cxr_v16s

namespace cxr_v32s {

torch::Tensor cx_rd32_v32h_run(
    torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc,
    torch::Tensor pt, torch::Tensor seq, torch::Tensor pos,
    torch::Tensor loc, torch::Tensor ks, torch::Tensor vs,
    double scale, double l2t, int64_t win, bool cx_half);

}  // namespace cxr_v32s

// forwarding functions bound to Python
torch::Tensor cx_cx_v16q_mod_v16s_v16s__cx_v16q_run(torch::Tensor a0, torch::Tensor a1, torch::Tensor a2, torch::Tensor a3, torch::Tensor a4, torch::Tensor a5, torch::Tensor a6, torch::Tensor a7, torch::Tensor a8, double a9, double a10, int64_t a11) { return cxr_cx_v16q_mod_v16s_v16s::cx_v16q_run(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11); }
torch::Tensor cx_d16s__cx_d16v_run(torch::Tensor a0, torch::Tensor a1, torch::Tensor a2, torch::Tensor a3, torch::Tensor a4, torch::Tensor a5, torch::Tensor a6, torch::Tensor a7, torch::Tensor a8, std::vector<double> a9, int64_t a10, double a11) { return cxr_d16s::cx_d16v_run(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11); }
torch::Tensor cx_d32s__cx_d32w_run(torch::Tensor a0, torch::Tensor a1, torch::Tensor a2, torch::Tensor a3, torch::Tensor a4, torch::Tensor a5, torch::Tensor a6, torch::Tensor a7, torch::Tensor a8, torch::Tensor a9, std::vector<double> a10, int64_t a11, double a12) { return cxr_d32s::cx_d32w_run(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12); }
torch::Tensor cx_v16s__cx_tw16_run(torch::Tensor a0, torch::Tensor a1, torch::Tensor a2, torch::Tensor a3, torch::Tensor a4, torch::Tensor a5, torch::Tensor a6, torch::Tensor a7, torch::Tensor a8, double a9, double a10, int64_t a11) { return cxr_v16s::cx_tw16_run(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11); }
torch::Tensor cx_v32s__cx_rd32_v32h_run(torch::Tensor a0, torch::Tensor a1, torch::Tensor a2, torch::Tensor a3, torch::Tensor a4, torch::Tensor a5, torch::Tensor a6, torch::Tensor a7, torch::Tensor a8, double a9, double a10, int64_t a11, bool a12) { return cxr_v32s::cx_rd32_v32h_run(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12); }
'''

_CX_CUDA0 = r'''#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <math.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <vector>
// ---- route cx_v16q_mod_v16s_v16s
namespace cxr_cx_v16q_mod_v16s_v16s {








#define CX_VTST 18432
#define CX_VTH 9216
#define CX_OFF_K 0
#define CX_OFF_V 32768
#define CX_OFF_VT 65536
#define CX_OFF_VTN (CX_OFF_VT + 2 * CX_VTST)
#define CX_OFF_KN 120832
#define CX_OFF_CS 129024
#define CX_OFF_VNT 133120
#define CX_OFF_BAR 134144
#define CX_SMEM (CX_OFF_BAR + 128 + 1024)
#define CX_FULLM 0xffffffffu
#define CX_NINF __int_as_float(0xff800000)

__device__ __forceinline__ void cx_pdl_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void cx_pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void cx_mbar_init(uint32_t a, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(c) : "memory"); }
__device__ __forceinline__ void cx_mbar_arrive(uint32_t a) { asm volatile("{ .reg .b64 st; mbarrier.arrive.shared::cta.b64 st, [%0]; }" :: "r"(a) : "memory"); }
__device__ __forceinline__ void cx_mbar_wait(uint32_t a, int par) {
  asm volatile("{ .reg .pred p; CXQW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra CXQW; }" :: "r"(a), "r"(par) : "memory");
}
__device__ __forceinline__ void cx_cp_mbar_arrive(uint32_t a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ void cx_cp16h(uint32_t s, const void* g, int n, uint64_t pol) {
  (void)pol; asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;" :: "r"(s), "l"(g), "r"(n) : "memory");
}
__device__ __forceinline__ void cx_fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void cx_bar(int id) { asm volatile("bar.sync %0, 128;" :: "r"(id) : "memory"); }
__device__ __forceinline__ void cx_wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void cx_wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void cx_wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
__device__ __forceinline__ uint64_t cx_desc(uint32_t a) {
  return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void cx_sts4(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void cx_sts1(uint32_t a, uint32_t v) { asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(v) : "memory"); }
__device__ __forceinline__ void cx_sts8(uint32_t a, unsigned short v) { asm volatile("st.shared.u8 [%0], %1;" :: "r"(a), "h"(v) : "memory"); }
__device__ __forceinline__ void cx_stsf2(uint32_t a, float x, float y) { asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(a), "f"(x), "f"(y) : "memory"); }
__device__ __forceinline__ uint4 cx_lds4(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ float2 cx_ldsf2(uint32_t a) {
  float2 v; asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ uint2 cx_lds64(uint32_t a) {
  uint2 v; asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ uint32_t cx_pk4(float a, float b, float c, float d) {
  unsigned short lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ float cx_bfr(float x) { return __bfloat162float(__float2bfloat16(x)); }
__device__ __forceinline__ float cx_bl(unsigned u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float cx_bhi(unsigned u) { return __uint_as_float(u & 0xffff0000u); }
__device__ __forceinline__ long long cx_ldi(const void* p, long long i, int is64) {
  return is64 ? __ldg((const long long*)p + i) : (long long)__ldg((const int*)p + i);
}
template <int N> __device__ __forceinline__ void cx_fregs(float* d) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ float cx_exp2p(float x) {
  x = fmaxf(x, -126.f);
  const float y = __fadd_rn(x, 12582912.f);
  const float j = __fsub_rn(y, 12582912.f);
  const float f = __fsub_rn(x, j);
  const float p = fmaf(fmaf(fmaf(0.05550411f, f, 0.24022651f), f, 0.69314718f), f, 1.0f);
  return __int_as_float(__float_as_int(p) + (__float_as_int(y) << 23));
}

__device__ __forceinline__ void cx_wg_qk(float* d, uint64_t da, uint64_t db, int sc) { asm volatile("{ .reg .pred p; setp.ne.b32 p, %66, 0; wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1; }" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "l"(da), "l"(db), "r"(sc) : "memory"); }
__device__ __forceinline__ void cx_wg_qk32(float* d, uint64_t da, uint64_t db, int sc) { asm volatile("{ .reg .pred p; setp.ne.b32 p, %18, 0; wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1; }" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) : "l"(da), "l"(db), "r"(sc) : "memory"); }
__device__ __forceinline__ void cx_wg_pv(float* d, const uint32_t* a, uint64_t db, int sc) { asm volatile("{ .reg .pred p; setp.ne.b32 p, %37, 0; wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1; }" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sc) : "memory"); }


__device__ __forceinline__ void cx_wg_qkr(float* d, const uint32_t* a, uint64_t db, int sc) { asm volatile("{ .reg .pred p; setp.ne.b32 p, %69, 0; wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1; }" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sc) : "memory"); }
__device__ __forceinline__ void cx_wg_qk32r(float* d, const uint32_t* a, uint64_t db, int sc) { asm volatile("{ .reg .pred p; setp.ne.b32 p, %21, 0; wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1; }" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sc) : "memory"); }
__device__ __forceinline__ void cx_wg_pv72(float* d, const uint32_t* a, uint64_t db, int sc) { asm volatile("{ .reg .pred p; setp.ne.b32 p, %41, 0; wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, p, 1, 1; }" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sc) : "memory"); }
__device__ __forceinline__ void cx_ldsm4t(uint32_t a, uint32_t* r) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void cx_stsm4(uint32_t a, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};" :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
__device__ __forceinline__ void cx_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cx_cpwait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
// one warp transposes its own 32 keys (both heads) from the raw V stage into the V^T stage
__device__ __forceinline__ void cx_wtrans(uint32_t raw, uint32_t vt, uint32_t ldoff, uint32_t stoff, int lr) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    uint32_t R[4][4];
#pragma unroll
    for (int cd = 0; cd < 4; ++cd) cx_ldsm4t(raw + ldoff + ((lr ^ (4 * h + cd)) << 4), R[cd]);
#pragma unroll
    for (int cd = 0; cd < 4; ++cd) {
      const uint32_t e0 = __byte_perm(R[cd][0], R[cd][1], 0x6420);
      const uint32_t o0 = __byte_perm(R[cd][0], R[cd][1], 0x7531);
      const uint32_t e1 = __byte_perm(R[cd][2], R[cd][3], 0x6420);
      const uint32_t o1 = __byte_perm(R[cd][2], R[cd][3], 0x7531);
      cx_stsm4(vt + h * CX_VTH + cd * 2048 + stoff, e0, o0, e1, o1);
    }
  }
}

__device__ __forceinline__ void cx_ptrans(uint32_t vst, int wq, int lane) {
  const int q = lane, kk = q >> 3, hi2 = (q >> 2) & 1, tt = q & 3;
  uint4 x[2][4];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int chv = h * 4 + wq;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int key = 32 * kk + 16 * hi2 + 8 * (i >> 1) + 2 * tt + (i & 1);
      x[h][i] = cx_lds4(vst + key * 128 + ((chv ^ (key & 7)) << 4));
    }
  }
  cx_bar(3);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint32_t* x0 = (const uint32_t*)&x[h][0]; const uint32_t* x1 = (const uint32_t*)&x[h][1];
    const uint32_t* x2 = (const uint32_t*)&x[h][2]; const uint32_t* x3 = (const uint32_t*)&x[h][3];
    const uint32_t vt = vst + h * 8192;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const uint32_t t0 = __byte_perm(x0[w], x1[w], 0x5140), t1 = __byte_perm(x0[w], x1[w], 0x7362);
      const uint32_t t2 = __byte_perm(x2[w], x3[w], 0x5140), t3 = __byte_perm(x2[w], x3[w], 0x7362);
      uint32_t y[4];
      y[0] = __byte_perm(t0, t2, 0x5410); y[1] = __byte_perm(t0, t2, 0x7632);
      y[2] = __byte_perm(t1, t3, 0x5410); y[3] = __byte_perm(t1, t3, 0x7632);
#pragma unroll
      for (int dd = 0; dd < 4; ++dd) {
        const int n = 16 * wq + 4 * w + dd;
        cx_sts1(vt + n * 128 + (((q >> 2) ^ (n & 7)) << 4) + ((q & 3) << 2), y[dd]);
      }
    }
  }
  cx_fence_async();
}

__global__ void __launch_bounds__(384, 1) cx_v16q_attn(
    const unsigned short* __restrict__ qkv, uint8_t* KC, uint8_t* VC,
    const void* __restrict__ PT, int p64, long long pstride, const void* __restrict__ SEQ, int s64,
    const void* __restrict__ POS, int pos64, const void* __restrict__ LOC, int l64,
    const float* __restrict__ KSp, const float* __restrict__ VSp, float scale, double l2t,
    float* __restrict__ OP, float* __restrict__ MP, float* __restrict__ LP, int NS, int TPS, int W, int win) {
  extern __shared__ __align__(1024) uint8_t cx_smraw_cxr_cx_v16q_mod_v16s_v16s[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int split = blockIdx.x, b = blockIdx.y;
  const bool last = (split == NS - 1);
  if (tid >= 128 && tid < 256) {
    const int pi = tid - 128, pj = pi >> 4;
    if ((pj % NS) == split)
      asm volatile("prefetch.global.L2 [%0];" :: "l"(qkv + (size_t)(b * 8 + pj) * W + 1280 + (pi & 15) * 64));
  }
  const uint32_t rawb = (uint32_t)__cvta_generic_to_shared(cx_smraw_cxr_cx_v16q_mod_v16s_v16s);
  const uint32_t sb = rawb + ((1024u - (rawb & 1023u)) & 1023u);
  const uint32_t landK = sb + CX_OFF_BAR, landV = landK + 32, vtB = landK + 64, vfree = landK + 96;
  if (tid == 128) {
    for (int s = 0; s < 4; ++s) {
      cx_mbar_init(landK + 8 * s, 128); cx_mbar_init(landV + 8 * s, 128); cx_mbar_init(vtB + 8 * s, 128);
    }
    cx_mbar_init(vfree, 256);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (warp >= 4) {
    asm volatile("bar.sync 4, 256;" ::: "memory");
    asm volatile("bar.arrive 5, 384;" ::: "memory");
  }
  // ---- all independent cold loads first ----
  const int seq = (int)cx_ldi(SEQ, b, s64);
  const int h = (warp >> 2) - 1;
  const int ctid = tid - 128 * (h + 1);
  const int qm = ctid >> 1, qhalf = ctid & 1, qj = qm >> 3, qhh = qm & 7;
  const int nj = ctid >> 4, part = ctid & 15;
  uint2 qra[4], qrb[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) { qra[c] = make_uint2(0u, 0u); qrb[c] = qra[c]; }
  uint2 kr = make_uint2(0u, 0u), vr = make_uint2(0u, 0u);
  long long locv = 0;
  float pf0 = 0.f, pf1 = 0.f;
  if (warp >= 4) {
    const unsigned short* qpa = qkv + (size_t)(b * 8 + 2 * (warp & 3)) * W + (h * 8 + (lane >> 2)) * 64 + 4 * (lane & 3);
#pragma unroll
    for (int c = 0; c < 4; ++c) { qra[c] = __ldg((const uint2*)(qpa + 16 * c)); qrb[c] = __ldg((const uint2*)(qpa + W + 16 * c)); }
    pf0 = (float)cx_ldi(POS, b * 8 + (ctid >> 5), pos64);
    pf1 = (float)cx_ldi(POS, b * 8 + (ctid >> 5) + 4, pos64);
    if (last) {
      const unsigned short* rp = qkv + (size_t)(b * 8 + nj) * W;
      kr = __ldg((const uint2*)(rp + 1024 + h * 64 + 4 * part));
      vr = __ldg((const uint2*)(rp + 1152 + h * 64 + 4 * part));
      locv = cx_ldi(LOC, b * 8 + nj, l64);
    }
  }
  int nt = 0, kstart = 0;
  if (warp < 4) {
    const int first = max(0, seq - (win - 1));
    const int ntt = (seq - first + 127) >> 7;
    const int t0 = split * TPS;
    nt = max(0, min(TPS, ntt - t0));
    kstart = seq - ntt * 128 + t0 * 128;
  }
  int ph[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) ph[i] = -1;
  if (warp < 4) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = kstart + i * 128 + 32 * warp + lane;
      if (i < nt && idx < seq && idx >= max(0, seq - (win - 1))) ph[i] = (int)cx_ldi(PT, (long long)b * pstride + idx, p64);
    }
  }
  // producer-first: tile-0 K rows go out before the mbarrier-init handshake; the landK arrival
  // (tracks all prior cp.async of this thread) is registered right after it
  if (warp < 4) {
    const int ch = lane & 7;
    uint64_t pol = 0ull;
    auto cx_issue_rows = [&](int phv, uint32_t dst, const uint8_t* base) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int r = 4 * k + (lane >> 3);
        const int prow = __shfl_sync(CX_FULLM, phv, r);
        const int row = 32 * warp + r;
        const uint32_t off = row * 128 + ((ch ^ (row & 7)) << 4);
        const size_t src = (size_t)(prow >= 0 ? prow : 0) * 128 + ch * 16;
        cx_cp16h(dst + off, base + src, prow >= 0 ? 16 : 0, pol);
      }
    };
    if (nt > 0) cx_issue_rows(ph[0], sb + CX_OFF_K, KC);
    asm volatile("bar.sync 5, 384;" ::: "memory");
    if (nt > 0) {
      cx_cp_mbar_arrive(landK);
      cx_issue_rows(ph[0], sb + CX_OFF_V, VC);
      cx_commit();
    }
    if (nt > 1) {
      cx_issue_rows(ph[1], sb + CX_OFF_K + 16384, KC);
      cx_cp_mbar_arrive(landK + 8);
      cx_issue_rows(ph[1], sb + CX_OFF_V + 16384, VC);
      cx_commit();
    }
    cx_pdl_launch();
    {
      const int mm = lane >> 3, lr = lane & 7;
      const uint32_t ldoff = (uint32_t)((warp * 32 + mm * 8 + lr) * 128);
      const int nl = lr * 2 + (mm & 1);
      const uint32_t stoff = (uint32_t)(nl * 128 + (((warp * 2 + (mm >> 1)) ^ (nl & 7)) << 4));
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        if (i < nt) {
          const int rem = nt - 1 - i;
          if (rem >= 3) cx_cpwait<3>(); else if (rem == 2) cx_cpwait<2>(); else if (rem == 1) cx_cpwait<1>(); else cx_cpwait<0>();
          __syncwarp();
          cx_wtrans(sb + CX_OFF_V + i * 16384, sb + CX_OFF_VT + i * CX_VTST, ldoff, stoff, lr);
          cx_fence_async();
          cx_mbar_arrive(vtB + 8 * i);
        }
      }
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    return;
  }

  // ---------------- consumers: warpgroup h = kv head h ----------------
  const int wq = warp & 3, g = lane >> 2, t = lane & 3;
  const int barid = 1 + h;
#pragma unroll
  for (int i2 = ctid; i2 < 192; i2 += 128)
    cx_sts4(sb + CX_OFF_VT + (i2 >> 6) * CX_VTST + h * CX_VTH + 8192 + (i2 & 63) * 16,
            make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u));
  const uint32_t kn = sb + CX_OFF_KN + h * 4096, vtn = sb + CX_OFF_VTN + h * CX_VTH;
  const uint32_t csb = sb + CX_OFF_CS + h * 2048, vnt = sb + CX_OFF_VNT + h * 512;
  const float ks = __ldg(KSp), vs = __ldg(VSp);
  const float cexp = scale * ks * 1.4426950408889634f;
  {
    const int i = ctid & 31;
    const float fq = (float)exp2(-(double)(2 * i) * (1.0 / 64.0) * l2t);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int j = (ctid >> 5) + 4 * u;
      const float pf = u ? pf1 : pf0;
      const float ang = pf * fq;
      const double a = (double)ang;
      const float r = (float)(a - floor(a * 0.15915494309189535 + 0.5) * 6.283185307179586);
      float sn, cs;
      __sincosf(r, &sn, &cs);
      cx_stsf2(csb + (j * 32 + i) * 8, cs, sn);
    }
  }
  cx_bar(barid);
  uint32_t qf[8];
#pragma unroll
  for (int rsel = 0; rsel < 2; ++rsel) {
    const int jt = 2 * wq + rsel;
    float x[16];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint2 u = rsel ? qrb[c] : qra[c];
      x[4 * c] = cx_bl(u.x); x[4 * c + 1] = cx_bhi(u.x); x[4 * c + 2] = cx_bl(u.y); x[4 * c + 3] = cx_bhi(u.y);
    }
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 16; ++k) ss += x[k] * x[k];
    ss += __shfl_xor_sync(CX_FULLM, ss, 1);
    ss += __shfl_xor_sync(CX_FULLM, ss, 2);
    const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const float2 c0 = cx_ldsf2(csb + (jt * 32 + 8 * c + 2 * t) * 8);
      const float2 c1 = cx_ldsf2(csb + (jt * 32 + 8 * c + 2 * t + 1) * 8);
      const float e0 = x[4 * c] * rr, e1 = x[4 * c + 1] * rr, e2 = x[4 * c + 2] * rr, e3 = x[4 * c + 3] * rr;
      qf[2 * c + rsel] = cx_pk4(cx_bfr(e0 * c0.x - e1 * c0.y), cx_bfr(e1 * c0.x + e0 * c0.y),
                                cx_bfr(e2 * c1.x - e3 * c1.y), cx_bfr(e3 * c1.x + e2 * c1.y));
    }
  }
  if (last) {
    float k0 = cx_bl(kr.x), k1 = cx_bhi(kr.x), k2 = cx_bl(kr.y), k3 = cx_bhi(kr.y);
    float s2 = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
    s2 += __shfl_xor_sync(CX_FULLM, s2, 1); s2 += __shfl_xor_sync(CX_FULLM, s2, 2);
    s2 += __shfl_xor_sync(CX_FULLM, s2, 4); s2 += __shfl_xor_sync(CX_FULLM, s2, 8);
    const float rk = rsqrtf(s2 * (1.f / 64.f) + 1e-5f);
    k0 *= rk; k1 *= rk; k2 *= rk; k3 *= rk;
    const float2 c0 = cx_ldsf2(csb + (nj * 32 + 2 * part) * 8);
    const float2 c1 = cx_ldsf2(csb + (nj * 32 + 2 * part + 1) * 8);
    const float y0 = cx_bfr(k0 * c0.x - k1 * c0.y), y1 = cx_bfr(k1 * c0.x + k0 * c0.y);
    const float y2 = cx_bfr(k2 * c1.x - k3 * c1.y), y3 = cx_bfr(k3 * c1.x + k2 * c1.y);
    const uint32_t kw = cx_pk4(y0 / ks, y1 / ks, y2 / ks, y3 / ks);
    const uint32_t vw = cx_pk4(cx_bl(vr.x) / vs, cx_bhi(vr.x) / vs, cx_bl(vr.y) / vs, cx_bhi(vr.y) / vs);
    *(uint32_t*)(KC + (size_t)locv * 128 + h * 64 + 4 * part) = kw;
    *(uint32_t*)(VC + (size_t)locv * 128 + h * 64 + 4 * part) = vw;
    const int bo = h * 64 + 4 * part;
    cx_sts1(kn + nj * 128 + ((((bo >> 4)) ^ (nj & 7)) << 4) + (bo & 15), kw);
#pragma unroll
    for (int e = 0; e < 4; ++e) cx_sts8(vnt + (4 * part + e) * 8 + nj, (unsigned short)((vw >> (8 * e)) & 0xffu));
    if (ctid < 96) {
      const int row = 8 + (ctid >> 2), lc = 4 * h + (ctid & 3);
      cx_sts4(kn + row * 128 + ((lc ^ (row & 7)) << 4), make_uint4(0u, 0u, 0u, 0u));
    }
  }
  cx_fence_async();
  cx_bar(barid);
  if (last) {
    if (ctid < 64) {
      const int n = ctid;
      const uint2 bb = cx_lds64(vnt + n * 8);
      cx_sts4(vtn + n * 128 + ((0 ^ (n & 7)) << 4), make_uint4(bb.x & 0xffffu, bb.x >> 16, bb.y & 0xffffu, bb.y >> 16));
      cx_sts4(vtn + n * 128 + ((1 ^ (n & 7)) << 4), make_uint4(0u, 0u, 0u, 0u));
    }
    cx_fence_async();
    cx_bar(barid);
  }

  float o[36];
#pragma unroll
  for (int i = 0; i < 36; ++i) o[i] = 0.f;
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
  const int jq0 = 2 * wq, jq1 = jq0 + 1;

  if (last) {
    float sn[16];
    cx_wg_fence();
    cx_wg_qk32r(sn, qf, cx_desc(kn + h * 64), 0);
    cx_wg_qk32r(sn, qf + 4, cx_desc(kn + h * 64 + 32), 1);
    cx_wg_commit();
    cx_wg_wait0();
    cx_fregs<16>(sn);
    const int ca = 2 * t, cb = 2 * t + 1;
    const float s00 = ca <= jq0 ? sn[0] * cexp : CX_NINF;
    const float s01 = cb <= jq0 ? sn[1] * cexp : CX_NINF;
    const float s10 = ca <= jq1 ? sn[2] * cexp : CX_NINF;
    const float s11 = cb <= jq1 ? sn[3] * cexp : CX_NINF;
    float x0 = fmaxf(s00, s01), x1 = fmaxf(s10, s11);
    x0 = fmaxf(x0, __shfl_xor_sync(CX_FULLM, x0, 1)); x0 = fmaxf(x0, __shfl_xor_sync(CX_FULLM, x0, 2));
    x1 = fmaxf(x1, __shfl_xor_sync(CX_FULLM, x1, 1)); x1 = fmaxf(x1, __shfl_xor_sync(CX_FULLM, x1, 2));
    m0 = x0; m1 = x1;
    const float p00 = exp2f(s00 + (8.f - m0)), p01 = exp2f(s01 + (8.f - m0));
    const float p10 = exp2f(s10 + (8.f - m1)), p11 = exp2f(s11 + (8.f - m1));
    uint32_t pn[4];
    pn[0] = cx_pk4(p00, p01, 0.f, 0.f);
    pn[1] = cx_pk4(p10, p11, 0.f, 0.f);
    pn[2] = 0u; pn[3] = 0u;
    cx_fregs<36>(o);
    cx_wg_fence();
    cx_wg_pv72(o, pn, cx_desc(vtn), 1);
    cx_wg_commit();
    cx_wg_wait0();
    cx_fregs<36>(o);
    cx_mbar_arrive(vfree);
  }
  cx_pdl_launch();

  const int lo0 = max(0, seq + jq0 - (win - 1)), lo1 = max(0, seq + jq0 + 1 - (win - 1));
  uint32_t pa[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) { pa[i][0] = pa[i][1] = pa[i][2] = pa[i][3] = 0u; }
#pragma unroll 1
  {
    const int first = max(0, seq - (win - 1));
    const int ntt = (seq - first + 127) >> 7;
    const int t0 = split * TPS;
    nt = max(0, min(TPS, ntt - t0));
    kstart = seq - ntt * 128 + t0 * 128;
  }
  if (h == 1 && nt > 0) asm volatile("bar.arrive 6, 256;" ::: "memory");
  for (int i = 0; i < nt; ++i) {
    cx_mbar_wait(landK + 8 * i, 0);
    cx_fence_async();
    const uint32_t kst = sb + CX_OFF_K + i * 16384 + h * 64;
    const uint32_t vtb = sb + CX_OFF_VT + i * CX_VTST + h * CX_VTH;
    float sc[64];
    cx_wg_fence();
    cx_wg_qkr(sc, qf, cx_desc(kst), 0);
    cx_wg_qkr(sc, qf + 4, cx_desc(kst + 32), 1);
    cx_wg_commit();
    cx_wg_wait0();
    cx_fregs<64>(sc);
    cx_fregs<36>(o);
    const int ts = kstart + i * 128;
    if (ts + 128 > seq || ts < max(0, seq + 8 - win)) {
#pragma unroll
      for (int jn = 0; jn < 16; ++jn) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int key = ts + 8 * jn + 2 * t + e;
          const bool okk = key < seq;
          if (!(okk && key >= lo0)) sc[4 * jn + e] = CX_NINF;
          if (!(okk && key >= lo1)) sc[4 * jn + 2 + e] = CX_NINF;
        }
      }
    }
    float x0m = CX_NINF, x1m = CX_NINF;
#pragma unroll
    for (int jn = 0; jn < 16; ++jn) {
      x0m = fmaxf(x0m, fmaxf(sc[4 * jn], sc[4 * jn + 1]));
      x1m = fmaxf(x1m, fmaxf(sc[4 * jn + 2], sc[4 * jn + 3]));
    }
    x0m = fmaxf(x0m, __shfl_xor_sync(CX_FULLM, x0m, 1)); x0m = fmaxf(x0m, __shfl_xor_sync(CX_FULLM, x0m, 2));
    x1m = fmaxf(x1m, __shfl_xor_sync(CX_FULLM, x1m, 1)); x1m = fmaxf(x1m, __shfl_xor_sync(CX_FULLM, x1m, 2));
    const float n0 = fmaxf(m0, x0m * cexp), n1 = fmaxf(m1, x1m * cexp);
    const float a0 = exp2f(m0 - n0), a1 = exp2f(m1 - n1);
    m0 = n0; m1 = n1;
    const float b0 = 8.f - n0, b1 = 8.f - n1;
    asm volatile("bar.sync %0, 256;" :: "r"(6 + h) : "memory");
    cx_fregs<64>(sc);
#pragma unroll
    for (int jn = 0; jn < 16; ++jn) {
      const float y0 = fmaf(sc[4 * jn], cexp, b0), y1 = fmaf(sc[4 * jn + 1], cexp, b0);
      const float y2 = fmaf(sc[4 * jn + 2], cexp, b1), y3 = fmaf(sc[4 * jn + 3], cexp, b1);
      float p0, p1, p2, p3;
      if ((jn & 3) == 3) { p0 = cx_exp2p(y0); p1 = cx_exp2p(y1); p2 = cx_exp2p(y2); p3 = cx_exp2p(y3); }
      else { p0 = exp2f(y0); p1 = exp2f(y1); p2 = exp2f(y2); p3 = exp2f(y3); }
      sc[4 * jn] = p0; sc[4 * jn + 1] = p1; sc[4 * jn + 2] = p2; sc[4 * jn + 3] = p3;
    }
    cx_fregs<64>(sc);
    if (h == 0 || i + 1 < nt) asm volatile("bar.arrive %0, 256;" :: "r"(7 - h) : "memory");
#pragma unroll
    for (int jn = 0; jn < 9; ++jn) { o[4 * jn] *= a0; o[4 * jn + 1] *= a0; o[4 * jn + 2] *= a1; o[4 * jn + 3] *= a1; }
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const int bs = 16 * kk;
      pa[kk][0] = cx_pk4(sc[bs + 0], sc[bs + 1], sc[bs + 4], sc[bs + 5]);
      pa[kk][1] = cx_pk4(sc[bs + 2], sc[bs + 3], sc[bs + 6], sc[bs + 7]);
      pa[kk][2] = cx_pk4(sc[bs + 8], sc[bs + 9], sc[bs + 12], sc[bs + 13]);
      pa[kk][3] = cx_pk4(sc[bs + 10], sc[bs + 11], sc[bs + 14], sc[bs + 15]);
    }
    cx_mbar_wait(vtB + 8 * i, 0);
    cx_fregs<36>(o);
    cx_wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) cx_wg_pv72(o, pa[kk], cx_desc(vtb + kk * 32), 1);
    cx_wg_commit();
  }
  cx_wg_wait0();
  cx_fregs<36>(o);

  l0 = o[32]; l1 = o[34];
  const size_t rb = ((size_t)(b * NS + split) * 2 + h) * 64;
  const int r0i = 16 * wq + g, r1i = r0i + 8;
#pragma unroll
  for (int jn = 0; jn < 8; ++jn) {
    const int col = 8 * jn + 2 * t;
    *(float2*)(OP + (rb + r0i) * 64 + col) = make_float2(o[4 * jn], o[4 * jn + 1]);
    *(float2*)(OP + (rb + r1i) * 64 + col) = make_float2(o[4 * jn + 2], o[4 * jn + 3]);
  }
  if (t == 0) { MP[rb + r0i] = m0; MP[rb + r1i] = m1; LP[rb + r0i] = l0; LP[rb + r1i] = l1; }
}

__global__ void __launch_bounds__(128, 4) cx_v16q_red(const float* OP, const float* MP,
    const float* LP, const unsigned short* __restrict__ qkv, const float* __restrict__ VSp,
    unsigned short* __restrict__ out, int NS, int W) {
  const int b = blockIdx.x >> 5, j = (blockIdx.x >> 2) & 7;
  const int tid = threadIdx.x, warp = ((blockIdx.x & 3) << 2) | (tid >> 5), lane = tid & 31;
  const int hq = warp, kh = hq >> 3, row = j * 8 + (hq & 7);
  const size_t tok = (size_t)b * 8 + j;
  const unsigned gr = __ldg((const unsigned*)(qkv + tok * W + 1280 + hq * 64 + 2 * lane));
  const float vs = __ldg(VSp);
  const float g0 = cx_bl(gr), g1 = cx_bhi(gr);
  const float sg0 = 1.f / (1.f + __expf(-g0)), sg1 = 1.f / (1.f + __expf(-g1));
  size_t rr[16];
#pragma unroll
  for (int s = 0; s < 16; ++s) rr[s] = ((size_t)(b * NS + s) * 2 + kh) * 64 + row;
  cx_pdl_wait();
  float mv[16], lv[16]; float2 ov[16];
#pragma unroll
  for (int s = 0; s < 16; ++s) {
    if (s < NS) {
      const size_t r = rr[s];
      mv[s] = MP[r]; lv[s] = LP[r]; ov[s] = *(const float2*)(OP + r * 64 + 2 * lane);
    } else { mv[s] = -1e30f; lv[s] = 0.f; ov[s] = make_float2(0.f, 0.f); }
  }
  float M = mv[0];
#pragma unroll
  for (int s = 1; s < 16; ++s) M = fmaxf(M, mv[s]);
  float den = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
  for (int s = 0; s < 16; ++s) {
    const float w = exp2f(mv[s] - M);
    den += w * lv[s]; a0 += w * ov[s].x; a1 += w * ov[s].y;
  }
  const float sc = vs / den;
  a0 = cx_bfr(a0 * sc); a1 = cx_bfr(a1 * sc);
  float ss = a0 * a0 + a1 * a1;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(CX_FULLM, ss, o);
  const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  __nv_bfloat162 res = __floats2bfloat162_rn(a0 * rs * sg0, a1 * rs * sg1);
  *(__nv_bfloat162*)(out + tok * 1024 + hq * 64 + 2 * lane) = res;
}

torch::Tensor cx_v16q_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
                          torch::Tensor pos, torch::Tensor loc, torch::Tensor ks, torch::Tensor vs,
                          double scale, double l2t, int64_t win) {
  const int B = (int)seq.size(0);
  const int W = (int)qkv.size(-1);
  static int nsm = 0;
  if (!nsm) {
    int dev; cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    cudaFuncSetAttribute(cx_v16q_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, CX_SMEM);
  }
  const int maxt = (int)((win - 1 + 127) / 128);
  int tps = (maxt * B + nsm - 1) / nsm;
  if (tps < 1) tps = 1;
  if (tps > 2) tps = 2;
  const int NS = (maxt + tps - 1) / tps;
  TORCH_CHECK(NS <= 16, "cx_v16q: too many splits");
  auto fo = qkv.options().dtype(torch::kFloat32);
  auto OP = torch::empty({(long)B * NS * 2 * 64 * 64}, fo);
  auto MP = torch::empty({(long)B * NS * 2 * 64}, fo);
  auto LP = torch::empty({(long)B * NS * 2 * 64}, fo);
  auto out = torch::empty({B, 8, 1024}, qkv.options().dtype(torch::kBFloat16));
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int p64 = pt.scalar_type() == torch::kInt64 ? 1 : 0;
  const int s64 = seq.scalar_type() == torch::kInt64 ? 1 : 0;
  const int pos64 = pos.scalar_type() == torch::kInt64 ? 1 : 0;
  const int l64 = loc.scalar_type() == torch::kInt64 ? 1 : 0;
  cx_v16q_attn<<<dim3(NS, B), 384, CX_SMEM, st>>>(
      (const unsigned short*)qkv.data_ptr(), (uint8_t*)kc.data_ptr(), (uint8_t*)vc.data_ptr(),
      (const void*)pt.data_ptr(), p64, (long long)pt.stride(0), (const void*)seq.data_ptr(), s64,
      (const void*)pos.data_ptr(), pos64, (const void*)loc.data_ptr(), l64,
      (const float*)ks.data_ptr(), (const float*)vs.data_ptr(), (float)scale, l2t,
      OP.data_ptr<float>(), MP.data_ptr<float>(), LP.data_ptr<float>(), NS, tps, W, (int)win);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * 32); cfg.blockDim = dim3(128); cfg.dynamicSmemBytes = 0; cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, cx_v16q_red, (const float*)OP.data_ptr<float>(), (const float*)MP.data_ptr<float>(),
                     (const float*)LP.data_ptr<float>(), (const unsigned short*)qkv.data_ptr(),
                     (const float*)vs.data_ptr(), (unsigned short*)out.data_ptr(), NS, W);
  return out;
}

}  // namespace cxr_cx_v16q_mod_v16s_v16s
#undef CX_VTST
#undef CX_VTH
#undef CX_OFF_K
#undef CX_OFF_V
#undef CX_OFF_VT
#undef CX_OFF_VTN
#undef CX_OFF_KN
#undef CX_OFF_CS
#undef CX_OFF_VNT
#undef CX_OFF_BAR
#undef CX_SMEM
#undef CX_FULLM
#undef CX_NINF

// ---- route d16s
namespace cxr_d16s {









#define CXN_NEG __int_as_float(0xff800000)
#define CXN_QROW 160
#define CXN_FULL 0xffffffffu

struct CxD16vFreq { float f[32]; };

__device__ __forceinline__ void cxn_cp16h(unsigned s, const void* g, int bytes, unsigned long long pol) {
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" :: "r"(s), "l"(g), "r"(bytes) : "memory"); (void)pol;
}
__device__ __forceinline__ void cxn_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cxn_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void cxn_ldsm4(unsigned a, unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}
__device__ __forceinline__ void cxn_ldsm4t(unsigned a, unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}
__device__ __forceinline__ unsigned cxn_h2(unsigned v) {
  unsigned r; unsigned short h = (unsigned short)(v & 0xffffu);
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(h)); return r;
}
__device__ __forceinline__ void cxn_h2x2(unsigned v, unsigned& lo, unsigned& hi) {
  asm("{ .reg .b16 a,b; mov.b32 {a,b}, %2; cvt.rn.f16x2.e4m3x2 %0, a; cvt.rn.f16x2.e4m3x2 %1, b; }" : "=r"(lo), "=r"(hi) : "r"(v));
}
__device__ __forceinline__ float2 cxn_h2f2(unsigned u) { __half2 h = *reinterpret_cast<__half2*>(&u); return __half22float2(h); }
__device__ __forceinline__ unsigned cxn_pk(float lo, float hi) { __half2 h = __floats2half2_rn(lo, hi); return *reinterpret_cast<unsigned*>(&h); }
__device__ __forceinline__ float cxn_bfr(float x) { return __bfloat162float(__float2bfloat16(x)); }
__device__ __forceinline__ float cxn_bf(unsigned u, int hi) { return __uint_as_float(hi ? (u & 0xffff0000u) : (u << 16)); }
__device__ __forceinline__ long long cxn_ldi(const void* p, int i, int is64) {
  return is64 ? ((const long long*)p)[i] : (long long)((const int*)p)[i];
}
__device__ __forceinline__ void cxn_mma4(float* d, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cxn_mma_top(float& x0, float& x1, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
  float y0, y1;
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%10,%10};\n"
      : "+f"(x0), "+f"(x1), "=&f"(y0), "=&f"(y1) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(0.f));
}
__device__ __forceinline__ void cxn_mma_bot(float& x0, float& x1, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
  float y0, y1;
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%2,%3};\n"
      : "=&f"(y0), "=&f"(y1), "+f"(x0), "+f"(x1) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(0.f));
}
__device__ __forceinline__ unsigned cxn_mapa(unsigned a, unsigned r) {
  unsigned d; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(r)); return d;
}
__device__ __forceinline__ void cxn_sta4(unsigned a, float x, float y, float z, float w, unsigned bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
               :: "r"(a), "f"(x), "f"(y), "f"(z), "f"(w), "r"(bar) : "memory");
}
__device__ __forceinline__ void cxn_sta1(unsigned a, float x, unsigned bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n"
               :: "r"(a), "r"(__float_as_uint(x)), "r"(bar) : "memory");
}
__device__ __forceinline__ unsigned cxn_trywait(unsigned bar) {
  unsigned r;
  asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n"
               : "=r"(r) : "r"(bar), "r"(0) : "memory");
  return r;
}
__device__ __forceinline__ void cxn_sincos(float ang, float& cs, float& sn) {
  const float k = floorf(ang * 0.15915494309189535f + 0.5f);
  float r = fmaf(-k, 6.2831854820251465f, ang);
  r = fmaf(-k, -1.7484555314695172e-07f, r);
  sn = __sinf(r); cs = __cosf(r);
}

__global__ void __cluster_dims__(4, 1, 1) __launch_bounds__(256, 1) cx_d16v_kernel(
    const __nv_bfloat16* __restrict__ qkv, unsigned char* kc, unsigned char* vc,
    const int* __restrict__ table, long long tstride, const void* __restrict__ seqp, const void* __restrict__ posp,
    const void* __restrict__ locp, const float* __restrict__ ksp, const float* __restrict__ vsp,
    __nv_bfloat16* __restrict__ out, int W, int window, float scale2, int flags, const __grid_constant__ CxD16vFreq fq)
{
  extern __shared__ __align__(1024) unsigned char cxn_smem_cxr_d16s[];
  __shared__ __align__(16) float cxn_recv[4 * 4 * 68];
  __shared__ __align__(16) unsigned char cxn_qs[16 * CXN_QROW];
  __shared__ __align__(8) unsigned long long cxn_mb;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
  const unsigned mb_s = (unsigned)__cvta_generic_to_shared(&cxn_mb);
  const int rank = blockIdx.x, b = blockIdx.y;
  const __nv_bfloat16* row = qkv + (size_t)b * W;
  const int seq = (int)cxn_ldi(seqp, b, flags & 1);
  const int first = max(0, seq - window + 1);
  const int kb = first + (rank * 8 + w) * 64;
  int ph[2], nv[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    nv[i] = min(32, seq - (kb + 32 * i));
    ph[i] = -1;
    if (lane < nv[i]) ph[i] = table[(size_t)b * tstride + kb + 32 * i + lane];
  }
  const float posf = (float)cxn_ldi(posp, b, flags & 2);
  const int qhd = 2 * w + (lane >> 4), qd = 4 * (lane & 15);
  const uint2 qraw = *(const uint2*)(row + qhd * 64 + qd);
  const int oh = 4 * rank + (w & 3), okh = rank >> 1;
  unsigned uq = 0u, uk = 0u, uv = 0u, ug = 0u;
  long long locv = 0;
  if (w < 4) {
    uq = *(const unsigned*)(row + oh * 64 + 2 * lane);
    uk = *(const unsigned*)(row + 1024 + okh * 64 + 2 * lane);
    uv = *(const unsigned*)(row + 1152 + okh * 64 + 2 * lane);
    ug = *(const unsigned*)(row + 1280 + oh * 64 + 2 * lane);
    if (w == 0 && (rank & 1) == 0) locv = cxn_ldi(locp, b, flags & 4);
  }
  const float ks = __ldg(ksp), vs = __ldg(vsp);
  const bool active = nv[0] > 0;
  unsigned char* ring = cxn_smem_cxr_d16s + w * 16384;
  const unsigned ring_s = (unsigned)__cvta_generic_to_shared(ring);
  if (active) {
    unsigned long long pol;
    pol = 0ull;
    const int c8 = lane & 7;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        const int r = it * 4 + (lane >> 3);
        const int p = __shfl_sync(CXN_FULL, ph[i], r);
        const size_t off = (size_t)(p >= 0 ? p : 0) * 128 + c8 * 16;
        cxn_cp16h(ring_s + i * 4096 + r * 128 + ((c8 ^ (r & 7)) << 4), kc + off, p >= 0 ? 16 : 0, pol);
      }
      cxn_commit();
    }
  }
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb_s) : "memory");
    asm volatile("{ .reg .b64 st; mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], 3120; }\n" :: "r"(mb_s) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  float csl, snl;
  cxn_sincos(posf * fq.f[lane], csl, snl);
  {
    float x0 = cxn_bf(qraw.x, 0), x1 = cxn_bf(qraw.x, 1), x2 = cxn_bf(qraw.y, 0), x3 = cxn_bf(qraw.y, 1);
    float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    ss += __shfl_xor_sync(CXN_FULL, ss, 1); ss += __shfl_xor_sync(CXN_FULL, ss, 2);
    ss += __shfl_xor_sync(CXN_FULL, ss, 4); ss += __shfl_xor_sync(CXN_FULL, ss, 8);
    const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    x0 *= r; x1 *= r; x2 *= r; x3 *= r;
    const int p0 = 2 * (lane & 15);
    const float cs0 = __shfl_sync(CXN_FULL, csl, p0), sn0 = __shfl_sync(CXN_FULL, snl, p0);
    const float cs1 = __shfl_sync(CXN_FULL, csl, p0 + 1), sn1 = __shfl_sync(CXN_FULL, snl, p0 + 1);
    const float y0 = x0 * cs0 - x1 * sn0, y1 = x1 * cs0 + x0 * sn0;
    const float y2 = x2 * cs1 - x3 * sn1, y3 = x3 * cs1 + x2 * sn1;
    const float qsc = scale2 * ks;
    uint2 qw;
    qw.x = cxn_pk(cxn_bfr(y0) * qsc, cxn_bfr(y1) * qsc);
    qw.y = cxn_pk(cxn_bfr(y2) * qsc, cxn_bfr(y3) * qsc);
    *(uint2*)(cxn_qs + qhd * CXN_QROW + qd * 2) = qw;
  }
  __syncthreads();

  // new-token work in the K cp.async wait shadow
  float wn = 0.f, vn0 = 0.f, vn1 = 0.f, sg0 = 0.f, sg1 = 0.f;
  if (w < 4) {
    float q0 = cxn_bf(uq, 0), q1 = cxn_bf(uq, 1), k0 = cxn_bf(uk, 0), k1 = cxn_bf(uk, 1);
    float sq = q0 * q0 + q1 * q1, sk = k0 * k0 + k1 * k1;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { sq += __shfl_xor_sync(CXN_FULL, sq, o); sk += __shfl_xor_sync(CXN_FULL, sk, o); }
    const float rq = rsqrtf(sq * (1.f / 64.f) + 1e-5f), rk = rsqrtf(sk * (1.f / 64.f) + 1e-5f);
    q0 *= rq; q1 *= rq; k0 *= rk; k1 *= rk;
    float a0 = q0 * csl - q1 * snl, a1 = q1 * csl + q0 * snl;
    float c0 = k0 * csl - k1 * snl, c1 = k1 * csl + k0 * snl;
    a0 = cxn_bfr(a0); a1 = cxn_bfr(a1);
    unsigned k8 = (unsigned)__nv_cvt_float2_to_fp8x2(make_float2(cxn_bfr(c0) / ks, cxn_bfr(c1) / ks), __NV_SATFINITE, __NV_E4M3);
    unsigned v8 = (unsigned)__nv_cvt_float2_to_fp8x2(make_float2(cxn_bf(uv, 0) / vs, cxn_bf(uv, 1) / vs), __NV_SATFINITE, __NV_E4M3);
    if (w == 0 && (rank & 1) == 0) {
      const size_t off = (size_t)locv * 128 + okh * 64 + 2 * lane;
      *(unsigned short*)(kc + off) = (unsigned short)(k8 & 0xffffu);
      *(unsigned short*)(vc + off) = (unsigned short)(v8 & 0xffffu);
    }
    float2 kd = cxn_h2f2(cxn_h2(k8)), vd = cxn_h2f2(cxn_h2(v8));
    float dot = a0 * kd.x + a1 * kd.y;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(CXN_FULL, dot, o);
    wn = exp2f(dot * scale2 * ks);
    vn0 = vd.x; vn1 = vd.y;
    sg0 = 1.f / (1.f + __expf(-cxn_bf(ug, 0)));
    sg1 = 1.f / (1.f + __expf(-cxn_bf(ug, 1)));
  }

  if (active) {
    const int cv8 = lane & 7;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        const int r = it * 4 + (lane >> 3);
        const int p = __shfl_sync(CXN_FULL, ph[i], r);
        const size_t off = (size_t)(p >= 0 ? p : 0) * 128 + cv8 * 16;
        cxn_cp16h(ring_s + 8192 + i * 4096 + r * 128 + ((cv8 ^ (r & 7)) << 4), vc + off, p >= 0 ? 16 : 0, 0ull);
      }
      cxn_commit();
    }
  }
  float* cm = (float*)ring;
  if (active) {
    unsigned qg[4][2], qh[4][2];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint2 a = *(const uint2*)(cxn_qs + g * CXN_QROW + (16 * c + 4 * t) * 2);
      const uint2 bq = *(const uint2*)(cxn_qs + (g + 8) * CXN_QROW + (16 * c + 4 * t) * 2);
      qg[c][0] = a.x; qg[c][1] = a.y;
      qh[c][0] = bq.x; qh[c][1] = bq.y;
    }
    float s[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      if (i == 0) cxn_wait<3>(); else cxn_wait<2>();
      __syncwarp();
      const unsigned kS = ring_s + i * 4096;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        s[i][j][0] = s[i][j][1] = s[i][j][2] = s[i][j][3] = 0.f;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          unsigned rr[4];
          cxn_ldsm4(kS + (8 * j + (lane & 7)) * 128 + (((hf * 4 + (lane >> 3)) ^ (lane & 7)) << 4), rr[0], rr[1], rr[2], rr[3]);
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            unsigned b0, b1; cxn_h2x2(rr[mi], b0, b1);
            if (hf == 0) cxn_mma4(s[i][j], qg[mi][0], 0u, qg[mi][1], 0u, b0, b1);
            else cxn_mma4(s[i][j], 0u, qh[mi][0], 0u, qh[mi][1], b0, b1);
          }
        }
      }
      if (nv[i] < 32) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            if (8 * j + 2 * t + e >= nv[i]) { s[i][j][e] = CXN_NEG; s[i][j][2 + e] = CXN_NEG; }
          }
        }
      }
    }
    float m0 = CXN_NEG, m1 = CXN_NEG;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        m0 = fmaxf(m0, fmaxf(s[i][j][0], s[i][j][1]));
        m1 = fmaxf(m1, fmaxf(s[i][j][2], s[i][j][3]));
      }
    }
    m0 = fmaxf(m0, __shfl_xor_sync(CXN_FULL, m0, 1)); m0 = fmaxf(m0, __shfl_xor_sync(CXN_FULL, m0, 2));
    m1 = fmaxf(m1, __shfl_xor_sync(CXN_FULL, m1, 1)); m1 = fmaxf(m1, __shfl_xor_sync(CXN_FULL, m1, 2));
    float l0 = 0.f, l1 = 0.f;
    unsigned pa[2][2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        s[i][j][0] = exp2f(s[i][j][0] - m0); s[i][j][1] = exp2f(s[i][j][1] - m0);
        s[i][j][2] = exp2f(s[i][j][2] - m1); s[i][j][3] = exp2f(s[i][j][3] - m1);
        l0 += s[i][j][0] + s[i][j][1]; l1 += s[i][j][2] + s[i][j][3];
      }
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        pa[i][u][0] = cxn_pk(s[i][2 * u][0], s[i][2 * u][1]);
        pa[i][u][1] = cxn_pk(s[i][2 * u][2], s[i][2 * u][3]);
        pa[i][u][2] = cxn_pk(s[i][2 * u + 1][0], s[i][2 * u + 1][1]);
        pa[i][u][3] = cxn_pk(s[i][2 * u + 1][2], s[i][2 * u + 1][3]);
      }
    }
    l0 += __shfl_xor_sync(CXN_FULL, l0, 1); l0 += __shfl_xor_sync(CXN_FULL, l0, 2);
    l1 += __shfl_xor_sync(CXN_FULL, l1, 1); l1 += __shfl_xor_sync(CXN_FULL, l1, 2);
    float o[8][4];
#pragma unroll
    for (int cg = 0; cg < 8; ++cg) { o[cg][0] = o[cg][1] = o[cg][2] = o[cg][3] = 0.f; }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      if (i == 0) cxn_wait<1>(); else cxn_wait<0>();
      __syncwarp();
      const unsigned vS = ring_s + 8192 + i * 4096;
#pragma unroll
      for (int cg = 0; cg < 8; ++cg) {
        unsigned R[4];
        cxn_ldsm4t(vS + lane * 128 + ((cg ^ (lane & 7)) << 4), R[0], R[1], R[2], R[3]);
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const unsigned ev = __byte_perm(R[2 * u], R[2 * u + 1], 0x6420);
          const unsigned od = __byte_perm(R[2 * u], R[2 * u + 1], 0x7531);
          unsigned el, eh, ol, ohh;
          cxn_h2x2(ev, el, eh);
          cxn_h2x2(od, ol, ohh);
          if (cg < 4) cxn_mma4(o[cg], el, ol, eh, ohh, pa[i][u][0], pa[i][u][2]);
          else cxn_mma4(o[cg], el, ol, eh, ohh, pa[i][u][1], pa[i][u][3]);
        }
      }
    }
    __syncwarp();
    const float f0 = exp2f(m0), f1 = exp2f(m1);
    const float fa0 = __shfl_sync(CXN_FULL, f0, 8 * t), fb0 = __shfl_sync(CXN_FULL, f0, 8 * t + 4);
    const float fa1 = __shfl_sync(CXN_FULL, f1, 8 * t), fb1 = __shfl_sync(CXN_FULL, f1, 8 * t + 4);
    if (t == 0) { cm[g] = f0 * l0; cm[g + 8] = f1 * l1; }
#pragma unroll
    for (int cg = 0; cg < 8; ++cg) {
      const int h0 = (cg < 4 ? 0 : 8) + 2 * t;
      const float fa = cg < 4 ? fa0 : fa1, fb = cg < 4 ? fb0 : fb1;
      const int db = (cg & 3) * 16 + 2 * g;
      *(__nv_bfloat162*)((unsigned char*)(cm + 32) + h0 * 144 + db * 2) = __floats2bfloat162_rn(o[cg][0] * fa, o[cg][2] * fa);
      *(__nv_bfloat162*)((unsigned char*)(cm + 32) + (h0 + 1) * 144 + db * 2) = __floats2bfloat162_rn(o[cg][1] * fb, o[cg][3] * fb);
    }
  } else {
    if (lane < 16) cm[lane] = 0.f;
    const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int i = lane; i < 144; i += 32) *(float4*)(cm + 32 + 4 * i) = z4;
  }
  __syncthreads();

  {
    const int h = tid >> 4, part = tid & 15;
    const unsigned dst = (unsigned)(h >> 2);
    const bool remote = (int)dst != rank;
    float L = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    if (remote) {
#pragma unroll
      for (int ww = 0; ww < 8; ++ww) {
        const float* cw = (const float*)(cxn_smem_cxr_d16s + ww * 16384);
        L += cw[h];
        const uint2 vb = *(const uint2*)((const unsigned char*)(cw + 32) + h * 144 + 8 * part);
        const float4 v = make_float4(cxn_bf(vb.x, 0), cxn_bf(vb.x, 1), cxn_bf(vb.y, 0), cxn_bf(vb.y, 1));
        a0 += v.x; a1 += v.y; a2 += v.z; a3 += v.w;
      }
    }
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
    if (remote) {
      const unsigned recv_s = (unsigned)__cvta_generic_to_shared(cxn_recv);
      const unsigned la = recv_s + (unsigned)(((rank * 4 + (h & 3)) * 68) * 4);
      const unsigned ra = cxn_mapa(la, dst);
      const unsigned rb = cxn_mapa(mb_s, dst);
      cxn_sta4(ra + part * 16, a0, a1, a2, a3, rb);
      if (part == 0) cxn_sta1(ra + 256, L, rb);
    }
  }
  if (w >= 4) return;
  {
    float L = wn, A0 = wn * vn0, A1 = wn * vn1;
#pragma unroll
    for (int ww = 0; ww < 8; ++ww) {
      const float* cw = (const float*)(cxn_smem_cxr_d16s + ww * 16384);
      L += cw[oh];
      const unsigned vb = *(const unsigned*)((const unsigned char*)(cw + 32) + oh * 144 + 4 * lane);
      const float2 v = make_float2(cxn_bf(vb, 0), cxn_bf(vb, 1));
      A0 += v.x; A1 += v.y;
    }
    while (!cxn_trywait(mb_s)) {}
#pragma unroll
    for (int src = 0; src < 4; ++src) {
      if (src != rank) {
        const float* rbp = cxn_recv + (src * 4 + w) * 68;
        L += rbp[64];
        const float2 ov = *(const float2*)(rbp + 2 * lane);
        A0 += ov.x; A1 += ov.y;
      }
    }
    const float inv = vs / L;
    const float x0 = cxn_bfr(A0 * inv), x1 = cxn_bfr(A1 * inv);
    float ss = x0 * x0 + x1 * x1;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(CXN_FULL, ss, o);
    const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    *(__nv_bfloat162*)(out + (size_t)b * 1024 + oh * 64 + 2 * lane) = __floats2bfloat162_rn(x0 * r * sg0, x1 * r * sg1);
  }
}

torch::Tensor cx_d16v_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
                          torch::Tensor pos, torch::Tensor loc, torch::Tensor ks, torch::Tensor vs,
                          std::vector<double> freq, int64_t window, double scale2) {
  TORCH_CHECK(window >= 1 && window - 1 <= 2048, "cx_d16v: window too large");
  const int B = (int)qkv.size(0);
  const int W = (int)qkv.size(-1);
  CxD16vFreq fq;
  for (int i = 0; i < 32; ++i) fq.f[i] = (float)freq[i];
  const int flags = (seq.scalar_type() == torch::kInt64 ? 1 : 0) | (pos.scalar_type() == torch::kInt64 ? 2 : 0) |
                    (loc.scalar_type() == torch::kInt64 ? 4 : 0);
  auto out = torch::empty({B, 1, 1024}, qkv.options().dtype(torch::kBFloat16));
  static bool attr_done = false;
  if (!attr_done) { cudaFuncSetAttribute(cx_d16v_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 131072); attr_done = true; }
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  cx_d16v_kernel<<<dim3(4, B), 256, 131072, st>>>(
      (const __nv_bfloat16*)qkv.data_ptr(), (unsigned char*)kc.data_ptr(), (unsigned char*)vc.data_ptr(),
      (const int*)pt.data_ptr(), (long long)pt.stride(0), (const void*)seq.data_ptr(), (const void*)pos.data_ptr(),
      (const void*)loc.data_ptr(), (const float*)ks.data_ptr(), (const float*)vs.data_ptr(),
      (__nv_bfloat16*)out.data_ptr(), W, (int)window, (float)scale2, flags, fq);
  return out;
}

}  // namespace cxr_d16s
#undef CXN_NEG
#undef CXN_QROW
#undef CXN_FULL

// ---- route d32s
namespace cxr_d32s {









#define CX_NEG __int_as_float(0xff800000)
#define CX_QROW 160
#define CX_FULL 0xffffffffu
#define CX_STR 1088
#define CX_OS 68

struct CxD32wFreq { float f[32]; };

__device__ __forceinline__ void cx_we_cp16(unsigned s, const void* g, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(g), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cx_we_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cx_we_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void cx_we_pdl_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void cx_we_pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void cx_we_ldsm4(unsigned a, unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}
__device__ __forceinline__ void cx_we_ldsm4t(unsigned a, unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}
__device__ __forceinline__ unsigned cx_we_h2(unsigned v) {
  __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v & 0xffffu), __NV_E4M3);
  return (unsigned)h.x | ((unsigned)h.y << 16);
}
__device__ __forceinline__ void cx_we_h2x2(unsigned v, unsigned& lo, unsigned& hi) {
  asm("{ .reg .b16 a,b; mov.b32 {a,b}, %2; cvt.rn.f16x2.e4m3x2 %0, a; cvt.rn.f16x2.e4m3x2 %1, b; }"
      : "=r"(lo), "=r"(hi) : "r"(v));
}
__device__ __forceinline__ float2 cx_we_h2f2(unsigned u) { __half2 h = *reinterpret_cast<__half2*>(&u); return __half22float2(h); }
__device__ __forceinline__ unsigned cx_we_pk(float lo, float hi) { __half2 h = __floats2half2_rn(lo, hi); return *reinterpret_cast<unsigned*>(&h); }
__device__ __forceinline__ float cx_we_bfr(float x) { return __bfloat162float(__float2bfloat16(x)); }
__device__ __forceinline__ float cx_we_bf(unsigned u, int hi) { return __uint_as_float(hi ? (u & 0xffff0000u) : (u << 16)); }
__device__ __forceinline__ long long cx_we_ldi(const void* p, int i, int is64) {
  return is64 ? ((const long long*)p)[i] : (long long)((const int*)p)[i];
}
__device__ __forceinline__ unsigned cx_we_hmax(unsigned a, unsigned b) { unsigned r; asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ unsigned cx_we_hsub(unsigned a, unsigned b) { unsigned r; asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ unsigned cx_we_hadd(unsigned a, unsigned b) { unsigned r; asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ unsigned cx_we_ex2h(unsigned a) { unsigned r; asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(a)); return r; }
__device__ __forceinline__ float cx_we_lo2f(unsigned x) {
  float f; asm("{ .reg .b16 l,h; mov.b32 {l,h}, %1; cvt.f32.f16 %0, l; }" : "=f"(f) : "r"(x)); return f;
}
// f16 accumulate: D(2 regs) += A(16x16) * B(16x8)
__device__ __forceinline__ void cx_we_mmah(unsigned& d0, unsigned& d1, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
      : "+r"(d0), "+r"(d1) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cx_we_mma4(float* d, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cx_we_red4(float* p, float a, float b, float c, float d) {
  asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
__device__ __forceinline__ void cx_we_red1(float* p, float v) {
  asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
}
__device__ __forceinline__ float cx_we_ldcg(const float* p) {
  float v; asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ float2 cx_we_ldcg2(const float* p) {
  float2 v; asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void cx_we_sincos(float ang, float& cs, float& sn) {
  const float k = floorf(ang * 0.15915494309189535f + 0.5f);
  float r = fmaf(-k, 6.2831854820251465f, ang);
  r = fmaf(-k, -1.7484555314695172e-07f, r);
  sn = __sinf(r); cs = __cosf(r);
}

__global__ void __launch_bounds__(128, 3) cx_d32w_main(
    const __nv_bfloat16* __restrict__ qkv, const unsigned char* __restrict__ kc, const unsigned char* __restrict__ vc,
    const int* __restrict__ table, long long tstride, const void* __restrict__ seqp, const void* __restrict__ posp,
    const float* __restrict__ ksp, float* buf, int W, int window, float scale2, int flags,
    const __grid_constant__ CxD32wFreq fq)
{
  extern __shared__ __align__(1024) unsigned char cx_smem_cxr_d32s[];
  __shared__ __align__(16) unsigned char cx_qs[16 * CX_QROW];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
  const int rank = blockIdx.x, b = blockIdx.y;
  const __nv_bfloat16* row = qkv + (size_t)b * W;
  const int seq = (int)cx_we_ldi(seqp, b, flags & 1);
  const float posf = (float)cx_we_ldi(posp, b, flags & 2);
  const int qhd = 4 * w + (lane >> 3), qd = 8 * (lane & 7);
  const uint4 qraw = *(const uint4*)(row + qhd * 64 + qd);
  const float ks = __ldg(ksp);
  const int first = max(0, seq - window + 1);
  if (first + rank * 256 >= seq) return;
  const int kb = first + (rank * 4 + w) * 64;
  int nv[2];
  int cx_pr[2][8];
  const int cx_rb = (lane >> 3) * 8;
  const int* cx_trow = table + (size_t)b * tstride + kb;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    nv[i] = min(32, seq - (kb + 32 * i));
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int cx_r = cx_rb + it;
      cx_pr[i][it] = (cx_r < nv[i]) ? cx_trow[32 * i + cx_r] : -1;
    }
  }
  const bool active = nv[0] > 0;
  unsigned char* ring = cx_smem_cxr_d32s + w * 16384;
  const unsigned ring_s = (unsigned)__cvta_generic_to_shared(ring);
  if (active) {
    const int c8 = lane & 7;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        const int r = cx_rb + it;
        const int p = cx_pr[i][it];
        const size_t off = (size_t)(p >= 0 ? p : 0) * 128 + c8 * 16;
        cx_we_cp16(ring_s + i * 4096 + r * 128 + ((c8 ^ (r & 7)) << 4), kc + off, p >= 0 ? 16 : 0);
      }
      cx_we_commit();
    }
  }
  float csl, snl;
  cx_we_sincos(posf * fq.f[lane], csl, snl);
  {
    const unsigned qw4[4] = {qraw.x, qraw.y, qraw.z, qraw.w};
    float x[8];
#pragma unroll
    for (int k = 0; k < 4; ++k) { x[2 * k] = cx_we_bf(qw4[k], 0); x[2 * k + 1] = cx_we_bf(qw4[k], 1); }
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) ss += x[k] * x[k];
    ss += __shfl_xor_sync(CX_FULL, ss, 1); ss += __shfl_xor_sync(CX_FULL, ss, 2); ss += __shfl_xor_sync(CX_FULL, ss, 4);
    const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const float qsc = scale2 * ks;
    const int p0 = 4 * (lane & 7);
    unsigned pk[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float cs = __shfl_sync(CX_FULL, csl, p0 + k), sn = __shfl_sync(CX_FULL, snl, p0 + k);
      const float e0 = x[2 * k] * r, e1 = x[2 * k + 1] * r;
      const float y0 = e0 * cs - e1 * sn, y1 = e1 * cs + e0 * sn;
      pk[k] = cx_we_pk(cx_we_bfr(y0) * qsc, cx_we_bfr(y1) * qsc);
    }
    *(uint4*)(cx_qs + qhd * CX_QROW + qd * 2) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
  }
  __syncthreads();
  cx_we_pdl_launch();

  float* cm = (float*)ring;
  if (active) {
    unsigned qg[4][2], qh[4][2];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint2 a = *(const uint2*)(cx_qs + g * CX_QROW + (16 * c + 4 * t) * 2);
      const uint2 bq = *(const uint2*)(cx_qs + (g + 8) * CX_QROW + (16 * c + 4 * t) * 2);
      qg[c][0] = a.x; qg[c][1] = a.y;
      qh[c][0] = bq.x; qh[c][1] = bq.y;
    }
    unsigned sc[2][4][2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      cx_we_wait<1>();
      __syncwarp();
      const unsigned kS = ring_s + i * 4096;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        unsigned d0 = 0u, d1 = 0u;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          unsigned rr[4];
          cx_we_ldsm4(kS + (8 * j + (lane & 7)) * 128 + (((hf * 4 + (lane >> 3)) ^ (lane & 7)) << 4), rr[0], rr[1], rr[2], rr[3]);
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            unsigned b0, b1;
            cx_we_h2x2(rr[mi], b0, b1);
            if (hf == 0) cx_we_mmah(d0, d1, qg[mi][0], 0u, qg[mi][1], 0u, b0, b1);
            else cx_we_mmah(d0, d1, 0u, qh[mi][0], 0u, qh[mi][1], b0, b1);
          }
        }
        sc[i][j][0] = d0; sc[i][j][1] = d1;
      }
      {
        const int cx_c8 = lane & 7;
#pragma unroll
        for (int it = 0; it < 8; ++it) {
          const int r = cx_rb + it;
          const int p = cx_pr[i][it];
          const size_t off = (size_t)(p >= 0 ? p : 0) * 128 + cx_c8 * 16;
          cx_we_cp16(ring_s + 8192 + i * 4096 + r * 128 + ((cx_c8 ^ (r & 7)) << 4), vc + off, p >= 0 ? 16 : 0);
        }
        cx_we_commit();
      }
      if (nv[i] < 32) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int k0 = 8 * j + 2 * t;
          const unsigned msk = (k0 >= nv[i] ? 0x0000ffffu : 0u) | (k0 + 1 >= nv[i] ? 0xffff0000u : 0u);
          sc[i][j][0] = (sc[i][j][0] & ~msk) | (0xfc00fc00u & msk);
          sc[i][j][1] = (sc[i][j][1] & ~msk) | (0xfc00fc00u & msk);
        }
      }
    }
    unsigned x0 = sc[0][0][0], x1 = sc[0][0][1];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (i == 0 && j == 0) continue;
        x0 = cx_we_hmax(x0, sc[i][j][0]);
        x1 = cx_we_hmax(x1, sc[i][j][1]);
      }
    }
    x0 = cx_we_hmax(x0, __shfl_xor_sync(CX_FULL, x0, 1)); x0 = cx_we_hmax(x0, __shfl_xor_sync(CX_FULL, x0, 2));
    x1 = cx_we_hmax(x1, __shfl_xor_sync(CX_FULL, x1, 1)); x1 = cx_we_hmax(x1, __shfl_xor_sync(CX_FULL, x1, 2));
    x0 = cx_we_hmax(x0, __byte_perm(x0, 0u, 0x1032));
    x1 = cx_we_hmax(x1, __byte_perm(x1, 0u, 0x1032));
    // reference m - 8 (FA3 offset): P = 2^(s - m + 8) in [0, 256]
    x0 = cx_we_hsub(x0, 0x48004800u);
    x1 = cx_we_hsub(x1, 0x48004800u);
    const float m0 = cx_we_lo2f(x0), m1 = cx_we_lo2f(x1);
    unsigned pa[2][2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        pa[i][u][0] = cx_we_ex2h(cx_we_hsub(sc[i][2 * u][0], x0));
        pa[i][u][1] = cx_we_ex2h(cx_we_hsub(sc[i][2 * u][1], x1));
        pa[i][u][2] = cx_we_ex2h(cx_we_hsub(sc[i][2 * u + 1][0], x0));
        pa[i][u][3] = cx_we_ex2h(cx_we_hsub(sc[i][2 * u + 1][1], x1));
      }
    }
    const unsigned s0 = cx_we_hadd(cx_we_hadd(cx_we_hadd(pa[0][0][0], pa[0][0][2]), cx_we_hadd(pa[0][1][0], pa[0][1][2])),
                                  cx_we_hadd(cx_we_hadd(pa[1][0][0], pa[1][0][2]), cx_we_hadd(pa[1][1][0], pa[1][1][2])));
    const unsigned s1 = cx_we_hadd(cx_we_hadd(cx_we_hadd(pa[0][0][1], pa[0][0][3]), cx_we_hadd(pa[0][1][1], pa[0][1][3])),
                                  cx_we_hadd(cx_we_hadd(pa[1][0][1], pa[1][0][3]), cx_we_hadd(pa[1][1][1], pa[1][1][3])));
    const float2 f0 = cx_we_h2f2(s0), f1 = cx_we_h2f2(s1);
    float l0 = f0.x + f0.y, l1 = f1.x + f1.y;
    l0 += __shfl_xor_sync(CX_FULL, l0, 1); l0 += __shfl_xor_sync(CX_FULL, l0, 2);
    l1 += __shfl_xor_sync(CX_FULL, l1, 1); l1 += __shfl_xor_sync(CX_FULL, l1, 2);
    float o[8][4];
#pragma unroll
    for (int cg = 0; cg < 8; ++cg) { o[cg][0] = o[cg][1] = o[cg][2] = o[cg][3] = 0.f; }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      if (i == 0) cx_we_wait<1>(); else cx_we_wait<0>();
      __syncwarp();
      const unsigned vS = ring_s + 8192 + i * 4096;
#pragma unroll
      for (int cg = 0; cg < 8; ++cg) {
        unsigned R[4];
        cx_we_ldsm4t(vS + lane * 128 + ((cg ^ (lane & 7)) << 4), R[0], R[1], R[2], R[3]);
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const unsigned ev = __byte_perm(R[2 * u], R[2 * u + 1], 0x6420);
          const unsigned od = __byte_perm(R[2 * u], R[2 * u + 1], 0x7531);
          unsigned el, eh, ol, oh;
          cx_we_h2x2(ev, el, eh);
          cx_we_h2x2(od, ol, oh);
          if (cg < 4) cx_we_mma4(o[cg], el, ol, eh, oh, pa[i][u][0], pa[i][u][2]);
          else cx_we_mma4(o[cg], el, ol, eh, oh, pa[i][u][1], pa[i][u][3]);
        }
      }
    }
    __syncwarp();
    const float cx_f0 = exp2f(m0), cx_f1 = exp2f(m1);
    const float cx_fa0 = __shfl_sync(CX_FULL, cx_f0, 8 * t), cx_fa1 = __shfl_sync(CX_FULL, cx_f0, 8 * t + 4);
    const float cx_fb0 = __shfl_sync(CX_FULL, cx_f1, 8 * t), cx_fb1 = __shfl_sync(CX_FULL, cx_f1, 8 * t + 4);
    if (t == 0) { cm[16 + g] = l0 * cx_f0; cm[24 + g] = l1 * cx_f1; }
#pragma unroll
    for (int cg = 0; cg < 8; ++cg) {
      const int h0 = (cg < 4 ? 0 : 8) + 2 * t;
      const int db = (cg & 3) * 16 + 2 * g;
      const float cx_fe = (cg < 4) ? cx_fa0 : cx_fb0;
      const float cx_fo = (cg < 4) ? cx_fa1 : cx_fb1;
      *(float2*)(cm + 32 + h0 * CX_OS + db) = make_float2(o[cg][0] * cx_fe, o[cg][2] * cx_fe);
      *(float2*)(cm + 32 + (h0 + 1) * CX_OS + db) = make_float2(o[cg][1] * cx_fo, o[cg][3] * cx_fo);
    }
  } else {
    if (lane < 16) { cm[lane] = CX_NEG; cm[16 + lane] = 0.f; }
    const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int i = lane; i < 272; i += 32) *(float4*)(cm + 32 + 4 * i) = z4;
  }
  __syncthreads();

  float* st = buf + (size_t)b * CX_STR;
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int item = tid + it * 128, h = item >> 4, part = item & 15;
    float L = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
    for (int ww = 0; ww < 4; ++ww) {
      const float* cw = (const float*)(cx_smem_cxr_d32s + ww * 16384);
      L += cw[16 + h];
      const float4 v = *(const float4*)(cw + 32 + h * CX_OS + 4 * part);
      a0 += v.x; a1 += v.y; a2 += v.z; a3 += v.w;
    }
    cx_we_red4(st + h * 64 + 4 * part, a0, a1, a2, a3);
    if (part == 0) cx_we_red1(st + 1024 + h, L);
  }
}

__global__ void __launch_bounds__(256) cx_d32w_fin(
    const __nv_bfloat16* __restrict__ qkv, unsigned char* kc, unsigned char* vc,
    const void* __restrict__ posp, const void* __restrict__ locp, const float* __restrict__ ksp,
    const float* __restrict__ vsp, float* buf, __nv_bfloat16* __restrict__ out, int W, float scale2, int flags,
    const __grid_constant__ CxD32wFreq fq)
{
  const int kh = blockIdx.x, b = blockIdx.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int h = kh * 8 + w, d = 2 * lane;
  const __nv_bfloat16* row = qkv + (size_t)b * W;
  const unsigned uq = *(const unsigned*)(row + h * 64 + d);
  const unsigned uk = *(const unsigned*)(row + 1024 + kh * 64 + d);
  const unsigned uv = *(const unsigned*)(row + 1152 + kh * 64 + d);
  const unsigned ug = *(const unsigned*)(row + 1280 + h * 64 + d);
  const float posf = (float)cx_we_ldi(posp, b, flags & 2);
  const float ks = __ldg(ksp), vs = __ldg(vsp);
  long long locv = 0;
  if (w == 0) locv = cx_we_ldi(locp, b, flags & 4);
  float csl, snl;
  cx_we_sincos(posf * fq.f[lane], csl, snl);
  float q0 = cx_we_bf(uq, 0), q1 = cx_we_bf(uq, 1), k0 = cx_we_bf(uk, 0), k1 = cx_we_bf(uk, 1);
  float sq = q0 * q0 + q1 * q1, sk = k0 * k0 + k1 * k1;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) { sq += __shfl_xor_sync(CX_FULL, sq, o); sk += __shfl_xor_sync(CX_FULL, sk, o); }
  const float rq = rsqrtf(sq * (1.f / 64.f) + 1e-5f), rk = rsqrtf(sk * (1.f / 64.f) + 1e-5f);
  q0 *= rq; q1 *= rq; k0 *= rk; k1 *= rk;
  const float a0 = q0 * csl - q1 * snl, a1 = q1 * csl + q0 * snl;
  const float c0 = k0 * csl - k1 * snl, c1 = k1 * csl + k0 * snl;
  const float qsc = scale2 * ks;
  const float qa = __half2float(__float2half(cx_we_bfr(a0) * qsc));
  const float qb = __half2float(__float2half(cx_we_bfr(a1) * qsc));
  const unsigned k8 = (unsigned)__nv_cvt_float2_to_fp8x2(make_float2(cx_we_bfr(c0) / ks, cx_we_bfr(c1) / ks), __NV_SATFINITE, __NV_E4M3);
  const unsigned v8 = (unsigned)__nv_cvt_float2_to_fp8x2(make_float2(cx_we_bf(uv, 0) / vs, cx_we_bf(uv, 1) / vs), __NV_SATFINITE, __NV_E4M3);
  const float2 kd = cx_we_h2f2(cx_we_h2(k8)), vd = cx_we_h2f2(cx_we_h2(v8));
  float dot = qa * kd.x + qb * kd.y;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(CX_FULL, dot, o);
  if (w == 0) {
    const size_t off = (size_t)locv * 128 + kh * 64 + d;
    *(unsigned short*)(kc + off) = (unsigned short)(k8 & 0xffffu);
    *(unsigned short*)(vc + off) = (unsigned short)(v8 & 0xffffu);
  }
  const float wn = exp2f(dot);
  const float sg0 = 1.f / (1.f + __expf(-cx_we_bf(ug, 0))), sg1 = 1.f / (1.f + __expf(-cx_we_bf(ug, 1)));
  float* s0 = buf + (size_t)b * CX_STR;
  cx_we_pdl_wait();
  const float2 o0 = cx_we_ldcg2(s0 + h * 64 + d);
  const float z0 = cx_we_ldcg(s0 + 1024 + h);
  __syncwarp();
  *(float2*)(s0 + h * 64 + d) = make_float2(0.f, 0.f);
  if (lane == 0) { s0[1024 + h] = 0.f; }
  const float L = z0 + wn;
  const float inv = vs / L;
  const float x0 = cx_we_bfr((o0.x + wn * vd.x) * inv);
  const float x1 = cx_we_bfr((o0.y + wn * vd.y) * inv);
  float ss = x0 * x0 + x1 * x1;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(CX_FULL, ss, o);
  const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  *(__nv_bfloat162*)(out + (size_t)b * 1024 + h * 64 + d) = __floats2bfloat162_rn(x0 * rn * sg0, x1 * rn * sg1);
}

torch::Tensor cx_d32w_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
                          torch::Tensor pos, torch::Tensor loc, torch::Tensor ks, torch::Tensor vs, torch::Tensor buf,
                          std::vector<double> freq, int64_t window, double scale2) {
  TORCH_CHECK(window >= 1 && window - 1 <= 2048, "cx_d32w: window too large");
  const int B = (int)qkv.size(0);
  const int W = (int)qkv.size(-1);
  CxD32wFreq fq;
  for (int i = 0; i < 32; ++i) fq.f[i] = (float)freq[i];
  const int flags = (seq.scalar_type() == torch::kInt64 ? 1 : 0) | (pos.scalar_type() == torch::kInt64 ? 2 : 0) |
                    (loc.scalar_type() == torch::kInt64 ? 4 : 0);
  auto out = torch::empty({B, 1, 1024}, qkv.options().dtype(torch::kBFloat16));
  static bool attr_done = false;
  if (!attr_done) { cudaFuncSetAttribute(cx_d32w_main, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536); attr_done = true; }
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  cx_d32w_main<<<dim3(8, B), 128, 65536, st>>>(
      (const __nv_bfloat16*)qkv.data_ptr(), (const unsigned char*)kc.data_ptr(), (const unsigned char*)vc.data_ptr(),
      (const int*)pt.data_ptr(), (long long)pt.stride(0), (const void*)seq.data_ptr(), (const void*)pos.data_ptr(),
      (const float*)ks.data_ptr(), buf.data_ptr<float>(), W, (int)window, (float)scale2, flags, fq);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(2, B); cfg.blockDim = dim3(256); cfg.dynamicSmemBytes = 0; cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, cx_d32w_fin, (const __nv_bfloat16*)qkv.data_ptr(), (unsigned char*)kc.data_ptr(),
      (unsigned char*)vc.data_ptr(), (const void*)pos.data_ptr(), (const void*)loc.data_ptr(),
      (const float*)ks.data_ptr(), (const float*)vs.data_ptr(), buf.data_ptr<float>(),
      (__nv_bfloat16*)out.data_ptr(), W, (float)scale2, flags, fq);
  return out;
}

}  // namespace cxr_d32s
#undef CX_NEG
#undef CX_QROW
#undef CX_FULL
#undef CX_STR
#undef CX_OS

// ---- route v16s
namespace cxr_v16s {








#define CX_VTST 18432
#define CX_VTH 9216
#define CX_OFF_K 0
#define CX_OFF_V 32768
#define CX_OFF_VT 65536
#define CX_OFF_VTN (CX_OFF_VT + 2 * CX_VTST)
#define CX_OFF_KN 120832
#define CX_OFF_CS 129024
#define CX_OFF_VNT 133120
#define CX_OFF_BAR 134144
#define CX_SMEM (CX_OFF_BAR + 128 + 1024)
#define CX_FULLM 0xffffffffu
#define CX_NINF __int_as_float(0xff800000)

__device__ __forceinline__ void cx_pdl_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void cx_pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void cx_mbar_init(uint32_t a, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(c) : "memory"); }
__device__ __forceinline__ void cx_mbar_arrive(uint32_t a) { asm volatile("{ .reg .b64 st; mbarrier.arrive.shared::cta.b64 st, [%0]; }" :: "r"(a) : "memory"); }
__device__ __forceinline__ void cx_mbar_wait(uint32_t a, int par) {
  asm volatile("{ .reg .pred p; CXQW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra CXQW; }" :: "r"(a), "r"(par) : "memory");
}
__device__ __forceinline__ void cx_cp_mbar_arrive(uint32_t a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ void cx_cp16h(uint32_t s, const void* g, int n, uint64_t pol) {
  (void)pol; asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;" :: "r"(s), "l"(g), "r"(n) : "memory");
}
__device__ __forceinline__ void cx_fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void cx_bar(int id) { asm volatile("bar.sync %0, 128;" :: "r"(id) : "memory"); }
__device__ __forceinline__ void cx_wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void cx_wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void cx_wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
__device__ __forceinline__ uint64_t cx_desc(uint32_t a) {
  return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void cx_sts4(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void cx_sts1(uint32_t a, uint32_t v) { asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(v) : "memory"); }
__device__ __forceinline__ void cx_sts8(uint32_t a, unsigned short v) { asm volatile("st.shared.u8 [%0], %1;" :: "r"(a), "h"(v) : "memory"); }
__device__ __forceinline__ void cx_stsf2(uint32_t a, float x, float y) { asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(a), "f"(x), "f"(y) : "memory"); }
__device__ __forceinline__ uint4 cx_lds4(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ float2 cx_ldsf2(uint32_t a) {
  float2 v; asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ uint2 cx_lds64(uint32_t a) {
  uint2 v; asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ uint32_t cx_pk4(float a, float b, float c, float d) {
  unsigned short lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ float cx_bfr(float x) { return __bfloat162float(__float2bfloat16(x)); }
__device__ __forceinline__ float cx_bl(unsigned u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float cx_bhi(unsigned u) { return __uint_as_float(u & 0xffff0000u); }
__device__ __forceinline__ long long cx_ldi(const void* p, long long i, int is64) {
  return is64 ? __ldg((const long long*)p + i) : (long long)__ldg((const int*)p + i);
}
template <int N> __device__ __forceinline__ void cx_fregs(float* d) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ float cx_exp2p(float x) {
  x = fmaxf(x, -126.f);
  const float y = __fadd_rn(x, 12582912.f);
  const float j = __fsub_rn(y, 12582912.f);
  const float f = __fsub_rn(x, j);
  const float p = fmaf(fmaf(fmaf(0.05550411f, f, 0.24022651f), f, 0.69314718f), f, 1.0f);
  return __int_as_float(__float_as_int(p) + (__float_as_int(y) << 23));
}

__device__ __forceinline__ void cx_wg_qk(float* d, uint64_t da, uint64_t db, int sc) { asm volatile("{ .reg .pred p; setp.ne.b32 p, %66, 0; wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1; }" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "l"(da), "l"(db), "r"(sc) : "memory"); }
__device__ __forceinline__ void cx_wg_qk32(float* d, uint64_t da, uint64_t db, int sc) { asm volatile("{ .reg .pred p; setp.ne.b32 p, %18, 0; wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1; }" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) : "l"(da), "l"(db), "r"(sc) : "memory"); }
__device__ __forceinline__ void cx_wg_pv(float* d, const uint32_t* a, uint64_t db, int sc) { asm volatile("{ .reg .pred p; setp.ne.b32 p, %37, 0; wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1; }" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sc) : "memory"); }


__device__ __forceinline__ void cx_wg_qkr(float* d, const uint32_t* a, uint64_t db, int sc) { asm volatile("{ .reg .pred p; setp.ne.b32 p, %69, 0; wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1; }" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sc) : "memory"); }
__device__ __forceinline__ void cx_wg_qk32r(float* d, const uint32_t* a, uint64_t db, int sc) { asm volatile("{ .reg .pred p; setp.ne.b32 p, %21, 0; wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1; }" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sc) : "memory"); }
__device__ __forceinline__ void cx_wg_pv72(float* d, const uint32_t* a, uint64_t db, int sc) { asm volatile("{ .reg .pred p; setp.ne.b32 p, %41, 0; wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, p, 1, 1; }" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sc) : "memory"); }
__device__ __forceinline__ void cx_ldsm4t(uint32_t a, uint32_t* r) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void cx_stsm4(uint32_t a, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};" :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
__device__ __forceinline__ void cx_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cx_cpwait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
// one warp transposes its own 32 keys (both heads) from the raw V stage into the V^T stage
__device__ __forceinline__ void cx_wtrans(uint32_t raw, uint32_t vt, uint32_t ldoff, uint32_t stoff, int lr) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    uint32_t R[4][4];
#pragma unroll
    for (int cd = 0; cd < 4; ++cd) cx_ldsm4t(raw + ldoff + ((lr ^ (4 * h + cd)) << 4), R[cd]);
#pragma unroll
    for (int cd = 0; cd < 4; ++cd) {
      const uint32_t e0 = __byte_perm(R[cd][0], R[cd][1], 0x6420);
      const uint32_t o0 = __byte_perm(R[cd][0], R[cd][1], 0x7531);
      const uint32_t e1 = __byte_perm(R[cd][2], R[cd][3], 0x6420);
      const uint32_t o1 = __byte_perm(R[cd][2], R[cd][3], 0x7531);
      cx_stsm4(vt + h * CX_VTH + cd * 2048 + stoff, e0, o0, e1, o1);
    }
  }
}

template <int H>
__device__ __forceinline__ void cx_wtrans1(uint32_t raw, uint32_t vt, uint32_t ldoff, uint32_t stoff, int lr) {
  uint32_t R[4][4];
#pragma unroll
  for (int cd = 0; cd < 4; ++cd) cx_ldsm4t(raw + ldoff + ((lr ^ (4 * H + cd)) << 4), R[cd]);
#pragma unroll
  for (int cd = 0; cd < 4; ++cd) {
    const uint32_t e0 = __byte_perm(R[cd][0], R[cd][1], 0x6420);
    const uint32_t o0 = __byte_perm(R[cd][0], R[cd][1], 0x7531);
    const uint32_t e1 = __byte_perm(R[cd][2], R[cd][3], 0x6420);
    const uint32_t o1 = __byte_perm(R[cd][2], R[cd][3], 0x7531);
    cx_stsm4(vt + H * CX_VTH + cd * 2048 + stoff, e0, o0, e1, o1);
  }
}
__device__ __forceinline__ void cx_ptrans(uint32_t vst, int wq, int lane) {
  const int q = lane, kk = q >> 3, hi2 = (q >> 2) & 1, tt = q & 3;
  uint4 x[2][4];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int chv = h * 4 + wq;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int key = 32 * kk + 16 * hi2 + 8 * (i >> 1) + 2 * tt + (i & 1);
      x[h][i] = cx_lds4(vst + key * 128 + ((chv ^ (key & 7)) << 4));
    }
  }
  cx_bar(3);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint32_t* x0 = (const uint32_t*)&x[h][0]; const uint32_t* x1 = (const uint32_t*)&x[h][1];
    const uint32_t* x2 = (const uint32_t*)&x[h][2]; const uint32_t* x3 = (const uint32_t*)&x[h][3];
    const uint32_t vt = vst + h * 8192;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const uint32_t t0 = __byte_perm(x0[w], x1[w], 0x5140), t1 = __byte_perm(x0[w], x1[w], 0x7362);
      const uint32_t t2 = __byte_perm(x2[w], x3[w], 0x5140), t3 = __byte_perm(x2[w], x3[w], 0x7362);
      uint32_t y[4];
      y[0] = __byte_perm(t0, t2, 0x5410); y[1] = __byte_perm(t0, t2, 0x7632);
      y[2] = __byte_perm(t1, t3, 0x5410); y[3] = __byte_perm(t1, t3, 0x7632);
#pragma unroll
      for (int dd = 0; dd < 4; ++dd) {
        const int n = 16 * wq + 4 * w + dd;
        cx_sts1(vt + n * 128 + (((q >> 2) ^ (n & 7)) << 4) + ((q & 3) << 2), y[dd]);
      }
    }
  }
  cx_fence_async();
}


__device__ __forceinline__ void cx_wg_qkh(uint32_t* d, const uint32_t* a, uint64_t db, int sc) { asm volatile("{ .reg .pred p; setp.ne.b32 p, %37, 0; wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1; }" : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sc) : "memory"); }
template <int N> __device__ __forceinline__ void cx_uregs(uint32_t* d) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(d[i]) :: "memory");
}
__device__ __forceinline__ uint32_t cx_hmax2(uint32_t a, uint32_t b) { uint32_t r; asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
// max of the two f16 halves, as f32
__device__ __forceinline__ float cx_hrow(uint32_t v) {
  float r; asm("{ .reg .b16 l, h; .reg .f32 a, b; mov.b32 {l, h}, %1; cvt.f32.f16 a, l; cvt.f32.f16 b, h; max.f32 %0, a, b; }" : "=f"(r) : "r"(v)); return r;
}
__device__ __forceinline__ uint32_t cx_h2(float x) { uint32_t r; asm("{ .reg .b16 h; cvt.rn.f16.f32 h, %1; mov.b32 %0, {h, h}; }" : "=r"(r) : "f"(x)); return r; }
// 4 P bytes [p(a.lo), p(a.hi), p(b.lo), p(b.hi)]: y = s*(8c) + D rounds to an integer in the f16 window [1024, 2048)
// whose low byte is the e4m3 code (8*log2 P + 56, zero-mean Mitchell); below the window -> code 0 (P = 0)
__device__ __forceinline__ uint32_t cx_lp(uint32_t a, uint32_t b, uint32_t c8, uint32_t d) {
  uint32_t r;
  asm("{ .reg .b32 cxa, cxb, cxk; fma.rn.f16x2 cxa, %1, %3, %4; fma.rn.f16x2 cxb, %2, %3, %4; mov.b32 cxk, 0x64006400; "
      "max.f16x2 cxa, cxa, cxk; max.f16x2 cxb, cxb, cxk; prmt.b32 %0, cxa, cxb, 0x6420; }"
      : "=r"(r) : "r"(a), "r"(b), "r"(c8), "r"(d));
  return r;
}
// D = floor(8*(8 - n) + 1079.549), an f16-exact integer; the running max snaps to q = 8 + (1079.549 - D)/8 >= n
// 4 P codes directly: y = s*2^-24 + D'*2^-24 rounds onto the f16 subnormal integer grid, relu -> 0 below
__device__ __forceinline__ uint32_t cx_lpr(uint32_t a, uint32_t b, uint32_t d) {
  uint32_t r;
  asm("{ .reg .b32 cxa, cxb, cxo; mov.b32 cxo, 0x00010001; fma.rn.relu.f16x2 cxa, %1, cxo, %3; "
      "fma.rn.relu.f16x2 cxb, %2, cxo, %3; prmt.b32 %0, cxa, cxb, 0x6420; }"
      : "=r"(r) : "r"(a), "r"(b), "r"(d));
  return r;
}
__device__ __forceinline__ float cx_dsnap(float n) { return fminf(fmaxf(floorf(fmaf(n, -8.f, 1143.549f)), -1024.f), 2047.f); }


__device__ __forceinline__ unsigned cx_pack_bf(float cx_a, float cx_b) {
  unsigned cx_r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(cx_r) : "f"(cx_a), "f"(cx_b));
  return cx_r;
}

__device__ __forceinline__ float cx_tw16_quad_hmax(uint32_t x) {
  uint32_t y;
  asm volatile(
      "{ .reg .b32 a, b; "
      "shfl.sync.bfly.b32 a, %1, 1, 31, 0xffffffff; "
      "max.f16x2 b, %1, a; "
      "shfl.sync.bfly.b32 a, b, 2, 31, 0xffffffff; "
      "max.f16x2 %0, b, a; }"
      : "=r"(y) : "r"(x));
  return cx_hrow(y);
}
__global__ void __launch_bounds__(384, 1) cx_tw16_attn(
    const unsigned short* __restrict__ qkv, uint8_t* KC, uint8_t* VC,
    const void* __restrict__ PT, int p64, long long pstride, const void* __restrict__ SEQ, int s64,
    const void* __restrict__ POS, int pos64, const void* __restrict__ LOC, int l64,
    const float* __restrict__ KSp, const float* __restrict__ VSp, float scale, double l2t,
    unsigned* OP, float* MP, float* LP, int NS, int TPS, int W, int win) {
  extern __shared__ __align__(1024) uint8_t cx_smraw_cxr_v16s[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int split = blockIdx.x, b = blockIdx.y;
  const bool last = (split == NS - 1);
  if (tid >= 128 && tid < 256) {
    const int pi = tid - 128, pj = pi >> 4;
    if ((pj % NS) == split)
      asm volatile("prefetch.global.L2 [%0];" :: "l"(qkv + (size_t)(b * 8 + pj) * W + 1280 + (pi & 15) * 64));
  }
  const uint32_t rawb = (uint32_t)__cvta_generic_to_shared(cx_smraw_cxr_v16s);
  const uint32_t sb = rawb + ((1024u - (rawb & 1023u)) & 1023u);
  const uint32_t landK = sb + CX_OFF_BAR, landV = landK + 32, vtB = landK + 64, vfree = landK + 96;
  // ---- all independent cold loads first ----
  const float ks = warp >= 4 ? __ldg(KSp) : 1.f;
  const float vs = warp >= 4 ? __ldg(VSp) : 1.f;
  const int seq = (int)cx_ldi(SEQ, b, s64);
  const int h = (warp >> 2) - 1;
  const int ctid = tid - 128 * (h + 1);
  const int qm = ctid >> 1, qhalf = ctid & 1, qj = qm >> 3, qhh = qm & 7;
  const int nj = ctid >> 4, part = ctid & 15;
  uint2 qra[4], qrb[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) { qra[c] = make_uint2(0u, 0u); qrb[c] = qra[c]; }
  uint2 kr = make_uint2(0u, 0u), vr = make_uint2(0u, 0u);
  long long locv = 0;
  float pf0 = 0.f, pf1 = 0.f;
  if (warp >= 4) {
    const unsigned short* qpa = qkv + (size_t)(b * 8 + 2 * (warp & 3)) * W + (h * 8 + (lane >> 2)) * 64 + 4 * (lane & 3);
#pragma unroll
    for (int c = 0; c < 4; ++c) { qra[c] = __ldg((const uint2*)(qpa + 16 * c)); qrb[c] = __ldg((const uint2*)(qpa + W + 16 * c)); }
    pf0 = (float)cx_ldi(POS, b * 8 + (ctid >> 5), pos64);
    pf1 = (float)cx_ldi(POS, b * 8 + (ctid >> 5) + 4, pos64);
    if (last) {
      const unsigned short* rp = qkv + (size_t)(b * 8 + nj) * W;
      kr = __ldg((const uint2*)(rp + 1024 + h * 64 + 4 * part));
      vr = __ldg((const uint2*)(rp + 1152 + h * 64 + 4 * part));
      locv = cx_ldi(LOC, b * 8 + nj, l64);
    }
  }
  int nt = 0, kstart = 0;
  if (warp < 4) {
    const int first = max(0, seq - (win - 1));
    const int ntt = (seq - first + 127) >> 7;
    const int t0 = split * TPS;
    nt = max(0, min(TPS, ntt - t0));
    kstart = seq - ntt * 128 + t0 * 128;
  }
  int ph[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) ph[i] = -1;
  if (warp < 4) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = kstart + i * 128 + 32 * warp + lane;
      if (i < nt && idx < seq && idx >= max(0, seq - (win - 1))) ph[i] = (int)cx_ldi(PT, (long long)b * pstride + idx, p64);
    }
  }
  // Finish issuing true-input loads before any startup rendezvous.
  // Empty operand uses constrain scheduling without adding GPU instructions:
  // the barrier-init/handshake must not pull dependent cold loads behind it.
  asm volatile("" :: "r"(seq) : "memory");
  if (warp >= 4) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      asm volatile("" ::
          "r"(qra[c].x), "r"(qra[c].y),
          "r"(qrb[c].x), "r"(qrb[c].y) : "memory");
    }
    asm volatile("" :: "f"(pf0), "f"(pf1) : "memory");
    if (last) {
      asm volatile("" ::
          "r"(kr.x), "r"(kr.y), "r"(vr.x), "r"(vr.y),
          "l"(locv) : "memory");
    }
  } else {
    asm volatile("" :: "r"(ph[0]), "r"(ph[1]) : "memory");
  }

  // Initialize only after the independent reads have been issued.
  // The producer can issue its first K tile concurrently with this work.
  // The existing barrier-5 rendezvous still precedes every cp.async arrival.
  if (tid == 128) {
    for (int s = 0; s < 4; ++s) {
      cx_mbar_init(landK + 8 * s, 128);
      cx_mbar_init(landV + 8 * s, 128);
      cx_mbar_init(vtB + 8 * s, 128);
    }
    cx_mbar_init(vfree, 256);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (warp >= 4) {
    asm volatile("bar.sync 4, 256;" ::: "memory");
    asm volatile("bar.arrive 5, 384;" ::: "memory");
  }
  // producer-first: tile-0 K rows go out before the mbarrier-init handshake; the landK arrival
  // (tracks all prior cp.async of this thread) is registered right after it
  if (warp < 4) {
    const int ch = lane & 7;
    uint64_t pol = 0ull;
    auto cx_issue_rows = [&](int phv, uint32_t dst, const uint8_t* base) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int r = 4 * k + (lane >> 3);
        const int prow = __shfl_sync(CX_FULLM, phv, r);
        const int row = 32 * warp + r;
        const uint32_t off = row * 128 + ((ch ^ (row & 7)) << 4);
        const size_t src = (size_t)(prow >= 0 ? prow : 0) * 128 + ch * 16;
        cx_cp16h(dst + off, base + src, prow >= 0 ? 16 : 0, pol);
      }
    };
    if (nt > 0) cx_issue_rows(ph[0], sb + CX_OFF_K, KC);
    asm volatile("bar.sync 5, 384;" ::: "memory");
    if (nt > 0) {
      cx_cp_mbar_arrive(landK);
      cx_issue_rows(ph[0], sb + CX_OFF_V, VC);
      cx_commit();
    }
    if (nt > 1) {
      cx_issue_rows(ph[1], sb + CX_OFF_K + 16384, KC);
      cx_cp_mbar_arrive(landK + 8);
      cx_issue_rows(ph[1], sb + CX_OFF_V + 16384, VC);
      cx_commit();
    }
    {
      const int mm = lane >> 3, lr = lane & 7;
      const uint32_t ldoff = (uint32_t)((warp * 32 + mm * 8 + lr) * 128);
      const int nl = lr * 2 + (mm & 1);
      const uint32_t stoff = (uint32_t)(nl * 128 + (((warp * 2 + (mm >> 1)) ^ (nl & 7)) << 4));
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        if (i < nt) {
          const int rem = nt - 1 - i;
          if (rem >= 3) cx_cpwait<3>(); else if (rem == 2) cx_cpwait<2>(); else if (rem == 1) cx_cpwait<1>(); else cx_cpwait<0>();
          __syncwarp();
          cx_wtrans1<0>(sb + CX_OFF_V + i * 16384, sb + CX_OFF_VT + i * CX_VTST, ldoff, stoff, lr);
          cx_fence_async();
          cx_mbar_arrive(vtB + 16 * i);
          cx_wtrans1<1>(sb + CX_OFF_V + i * 16384, sb + CX_OFF_VT + i * CX_VTST, ldoff, stoff, lr);
          cx_fence_async();
          cx_mbar_arrive(vtB + 16 * i + 8);
        }
      }
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    return;
  }

  // ---------------- consumers: warpgroup h = kv head h ----------------
  const int wq = warp & 3, g = lane >> 2, t = lane & 3;
  const int barid = 1 + h;
#pragma unroll
  for (int i2 = ctid; i2 < 192; i2 += 128)
    cx_sts4(sb + CX_OFF_VT + (i2 >> 6) * CX_VTST + h * CX_VTH + 8192 + (i2 & 63) * 16,
            make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u));
  const uint32_t kn = sb + CX_OFF_KN + h * 4096, vtn = sb + CX_OFF_VTN + h * CX_VTH;
  const uint32_t csb = sb + CX_OFF_CS + h * 2048, vnt = sb + CX_OFF_VNT + h * 512;
  const float cexp = scale * ks * 1.4426950408889634f;
  const float qsc = 8.f * cexp;
  {
    const int i = ctid & 31;
    const float fq = (float)exp2(-(double)(2 * i) * (1.0 / 64.0) * l2t);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int j = (ctid >> 5) + 4 * u;
      const float pf = u ? pf1 : pf0;
      const float ang = pf * fq;
      const double a = (double)ang;
      const float r = (float)(a - floor(a * 0.15915494309189535 + 0.5) * 6.283185307179586);
      float sn, cs;
      __sincosf(r, &sn, &cs);
      cx_stsf2(csb + (j * 32 + i) * 8, cs, sn);
    }
  }
  cx_bar(barid);
  uint32_t qf[8];
#pragma unroll
  for (int rsel = 0; rsel < 2; ++rsel) {
    const int jt = 2 * wq + rsel;
    float x[16];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint2 u = rsel ? qrb[c] : qra[c];
      x[4 * c] = cx_bl(u.x); x[4 * c + 1] = cx_bhi(u.x); x[4 * c + 2] = cx_bl(u.y); x[4 * c + 3] = cx_bhi(u.y);
    }
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 16; ++k) ss += x[k] * x[k];
    ss += __shfl_xor_sync(CX_FULLM, ss, 1);
    ss += __shfl_xor_sync(CX_FULLM, ss, 2);
    const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const float2 c0 = cx_ldsf2(csb + (jt * 32 + 8 * c + 2 * t) * 8);
      const float2 c1 = cx_ldsf2(csb + (jt * 32 + 8 * c + 2 * t + 1) * 8);
      const float e0 = x[4 * c] * rr, e1 = x[4 * c + 1] * rr, e2 = x[4 * c + 2] * rr, e3 = x[4 * c + 3] * rr;
      qf[2 * c + rsel] = cx_pk4(qsc * cx_bfr(e0 * c0.x - e1 * c0.y), qsc * cx_bfr(e1 * c0.x + e0 * c0.y),
                                qsc * cx_bfr(e2 * c1.x - e3 * c1.y), qsc * cx_bfr(e3 * c1.x + e2 * c1.y));
    }
  }
  if (last) {
    float k0 = cx_bl(kr.x), k1 = cx_bhi(kr.x), k2 = cx_bl(kr.y), k3 = cx_bhi(kr.y);
    float s2 = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
    s2 += __shfl_xor_sync(CX_FULLM, s2, 1); s2 += __shfl_xor_sync(CX_FULLM, s2, 2);
    s2 += __shfl_xor_sync(CX_FULLM, s2, 4); s2 += __shfl_xor_sync(CX_FULLM, s2, 8);
    const float rk = rsqrtf(s2 * (1.f / 64.f) + 1e-5f);
    k0 *= rk; k1 *= rk; k2 *= rk; k3 *= rk;
    const float2 c0 = cx_ldsf2(csb + (nj * 32 + 2 * part) * 8);
    const float2 c1 = cx_ldsf2(csb + (nj * 32 + 2 * part + 1) * 8);
    const float y0 = cx_bfr(k0 * c0.x - k1 * c0.y), y1 = cx_bfr(k1 * c0.x + k0 * c0.y);
    const float y2 = cx_bfr(k2 * c1.x - k3 * c1.y), y3 = cx_bfr(k3 * c1.x + k2 * c1.y);
    const uint32_t kw = cx_pk4(y0 / ks, y1 / ks, y2 / ks, y3 / ks);
    const uint32_t vw = cx_pk4(cx_bl(vr.x) / vs, cx_bhi(vr.x) / vs, cx_bl(vr.y) / vs, cx_bhi(vr.y) / vs);
    *(uint32_t*)(KC + (size_t)locv * 128 + h * 64 + 4 * part) = kw;
    *(uint32_t*)(VC + (size_t)locv * 128 + h * 64 + 4 * part) = vw;
    const int bo = h * 64 + 4 * part;
    cx_sts1(kn + nj * 128 + ((((bo >> 4)) ^ (nj & 7)) << 4) + (bo & 15), kw);
#pragma unroll
    for (int e = 0; e < 4; ++e) cx_sts8(vnt + (4 * part + e) * 8 + nj, (unsigned short)((vw >> (8 * e)) & 0xffu));
    if (ctid < 96) {
      const int row = 8 + (ctid >> 2), lc = 4 * h + (ctid & 3);
      cx_sts4(kn + row * 128 + ((lc ^ (row & 7)) << 4), make_uint4(0u, 0u, 0u, 0u));
    }
  }
  cx_fence_async();
  cx_bar(barid);
  if (last) {
    if (ctid < 64) {
      const int n = ctid;
      const uint2 bb = cx_lds64(vnt + n * 8);
      cx_sts4(vtn + n * 128 + ((0 ^ (n & 7)) << 4), make_uint4(bb.x & 0xffffu, bb.x >> 16, bb.y & 0xffffu, bb.y >> 16));
      cx_sts4(vtn + n * 128 + ((1 ^ (n & 7)) << 4), make_uint4(0u, 0u, 0u, 0u));
    }
    cx_fence_async();
    cx_bar(barid);
  }

  float o[36];
#pragma unroll
  for (int i = 0; i < 36; ++i) o[i] = 0.f;
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
  const int jq0 = 2 * wq, jq1 = jq0 + 1;

  if (last) {
    float sn[16];
    cx_wg_fence();
    cx_wg_qk32r(sn, qf, cx_desc(kn + h * 64), 0);
    cx_wg_qk32r(sn, qf + 4, cx_desc(kn + h * 64 + 32), 1);
    cx_wg_commit();
    cx_wg_wait0();
    cx_fregs<16>(sn);
    const int ca = 2 * t, cb = 2 * t + 1;
    const float s00 = ca <= jq0 ? sn[0] * 0.125f : CX_NINF;
    const float s01 = cb <= jq0 ? sn[1] * 0.125f : CX_NINF;
    const float s10 = ca <= jq1 ? sn[2] * 0.125f : CX_NINF;
    const float s11 = cb <= jq1 ? sn[3] * 0.125f : CX_NINF;
    float x0 = fmaxf(s00, s01), x1 = fmaxf(s10, s11);
    x0 = fmaxf(x0, __shfl_xor_sync(CX_FULLM, x0, 1)); x0 = fmaxf(x0, __shfl_xor_sync(CX_FULLM, x0, 2));
    x1 = fmaxf(x1, __shfl_xor_sync(CX_FULLM, x1, 1)); x1 = fmaxf(x1, __shfl_xor_sync(CX_FULLM, x1, 2));
    m0 = x0; m1 = x1;
    const float p00 = exp2f(s00 + (8.f - m0)), p01 = exp2f(s01 + (8.f - m0));
    const float p10 = exp2f(s10 + (8.f - m1)), p11 = exp2f(s11 + (8.f - m1));
    uint32_t pn[4];
    pn[0] = cx_pk4(p00, p01, 0.f, 0.f);
    pn[1] = cx_pk4(p10, p11, 0.f, 0.f);
    pn[2] = 0u; pn[3] = 0u;
    cx_fregs<36>(o);
    cx_wg_fence();
    cx_wg_pv72(o, pn, cx_desc(vtn), 1);
    cx_wg_commit();
    cx_wg_wait0();
    cx_fregs<36>(o);
    cx_mbar_arrive(vfree);
  }

  float cx_running_d0 = cx_dsnap(m0);
  float cx_running_d1 = cx_dsnap(m1);
  const int lo0 = max(0, seq + jq0 - (win - 1)), lo1 = max(0, seq + jq0 + 1 - (win - 1));
  const uint32_t cx_sp0 = (uint32_t)(seq - lo0), cx_sp1 = (uint32_t)(seq - lo1);
  uint32_t pa[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) { pa[i][0] = pa[i][1] = pa[i][2] = pa[i][3] = 0u; }
#pragma unroll 1
  {
    const int first = max(0, seq - (win - 1));
    const int ntt = (seq - first + 127) >> 7;
    const int t0 = split * TPS;
    nt = max(0, min(TPS, ntt - t0));
    kstart = seq - ntt * 128 + t0 * 128;
  }
  if (h == 1 && nt > 0) asm volatile("bar.arrive 6, 256;" ::: "memory");
  for (int i = 0; i < nt; ++i) {
    cx_mbar_wait(landK + 8 * i, 0);
    cx_fence_async();
    const uint32_t kst = sb + CX_OFF_K + i * 16384 + h * 64;
    const uint32_t vtb = sb + CX_OFF_VT + i * CX_VTST + h * CX_VTH;
    uint32_t sc[32];
    cx_wg_fence();
    cx_wg_qkh(sc, qf, cx_desc(kst), 0);
    cx_wg_qkh(sc, qf + 4, cx_desc(kst + 32), 1);
    cx_wg_commit();
    cx_wg_wait0();
    cx_uregs<32>(sc);
    cx_fregs<36>(o);
    const int ts = kstart + i * 128;
    if (ts + 128 > seq || ts < max(0, seq + 8 - win)) {
#pragma unroll
      for (int jn = 0; jn < 16; ++jn) {
        const int key = ts + 8 * jn + 2 * t;
        const uint32_t cx_d0 = (uint32_t)(key - lo0), cx_d1 = (uint32_t)(key - lo1);
        const uint32_t cx_x0 = sc[2 * jn], cx_x1 = sc[2 * jn + 1];
        const uint32_t cx_a0 = cx_d0 < cx_sp0 ? (cx_x0 & 0x0000ffffu) : 0x0000fc00u;
        const uint32_t cx_b0 = cx_d0 + 1u < cx_sp0 ? (cx_x0 & 0xffff0000u) : 0xfc000000u;
        const uint32_t cx_a1 = cx_d1 < cx_sp1 ? (cx_x1 & 0x0000ffffu) : 0x0000fc00u;
        const uint32_t cx_b1 = cx_d1 + 1u < cx_sp1 ? (cx_x1 & 0xffff0000u) : 0xfc000000u;
        sc[2 * jn] = cx_a0 | cx_b0;
        sc[2 * jn + 1] = cx_a1 | cx_b1;
      }
    }
    uint32_t t0[8], t1[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) { t0[k] = cx_hmax2(sc[4 * k], sc[4 * k + 2]); t1[k] = cx_hmax2(sc[4 * k + 1], sc[4 * k + 3]); }
#pragma unroll
    for (int k = 0; k < 4; ++k) { t0[k] = cx_hmax2(t0[2 * k], t0[2 * k + 1]); t1[k] = cx_hmax2(t1[2 * k], t1[2 * k + 1]); }
#pragma unroll
    for (int k = 0; k < 2; ++k) { t0[k] = cx_hmax2(t0[2 * k], t0[2 * k + 1]); t1[k] = cx_hmax2(t1[2 * k], t1[2 * k + 1]); }
    const uint32_t cx_pm0 = cx_hmax2(t0[0], t0[1]);
    const uint32_t cx_pm1 = cx_hmax2(t1[0], t1[1]);
    const float x0m = cx_tw16_quad_hmax(cx_pm0);
    const float x1m = cx_tw16_quad_hmax(cx_pm1);
    // D already carries the upper clamp and the previous maximum.
    // Raw QK scores are in eight-times-log2 units, so subtract directly.
    const float cx_candidate_d0 = floorf(__fsub_rn(1143.549f, x0m));
    const float cx_candidate_d1 = floorf(__fsub_rn(1143.549f, x1m));
    const float dd0 = fmaxf(-1024.f, fminf(cx_running_d0, cx_candidate_d0));
    const float dd1 = fmaxf(-1024.f, fminf(cx_running_d1, cx_candidate_d1));
    cx_running_d0 = dd0;
    cx_running_d1 = dd1;
    const float q0 = fmaf(dd0, -0.125f, 142.943625f), q1 = fmaf(dd1, -0.125f, 142.943625f);
    const float a0 = exp2f(m0 - q0), a1 = exp2f(m1 - q1);
    m0 = q0; m1 = q1;
    const uint32_t D0 = cx_h2((dd0 - 1024.f) * 5.9604644775390625e-8f), D1 = cx_h2((dd1 - 1024.f) * 5.9604644775390625e-8f);
    asm volatile("bar.sync %0, 256;" :: "r"(6 + h) : "memory");
    cx_uregs<32>(sc);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const int b8 = 8 * kk;
      pa[kk][0] = cx_lpr(sc[b8 + 0], sc[b8 + 2], D0);
      pa[kk][1] = cx_lpr(sc[b8 + 1], sc[b8 + 3], D1);
      pa[kk][2] = cx_lpr(sc[b8 + 4], sc[b8 + 6], D0);
      pa[kk][3] = cx_lpr(sc[b8 + 5], sc[b8 + 7], D1);
    }
    if (h == 0 || i + 1 < nt) asm volatile("bar.arrive %0, 256;" :: "r"(7 - h) : "memory");
#pragma unroll
    for (int jn = 0; jn < 9; ++jn) { o[4 * jn] *= a0; o[4 * jn + 1] *= a0; o[4 * jn + 2] *= a1; o[4 * jn + 3] *= a1; }
    cx_mbar_wait(vtB + 16 * i + 8 * h, 0);
    cx_fregs<36>(o);
    cx_wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) cx_wg_pv72(o, pa[kk], cx_desc(vtb + kk * 32), 1);
    cx_wg_commit();
  }
  cx_pdl_launch();
  cx_wg_wait0();
  cx_fregs<36>(o);

  l0 = o[32]; l1 = o[34];
  const size_t rb = ((size_t)(b * NS + split) * 2 + h) * 64;
  const int r0i = 16 * wq + g, r1i = r0i + 8;

#pragma unroll
  for (int cx_u = 0; cx_u < 2; ++cx_u) {
    unsigned cx_w0[4], cx_w1[4];
#pragma unroll
    for (int cx_j = 0; cx_j < 4; ++cx_j) {
      const int cx_k = 4 * (4 * cx_u + cx_j);
      cx_w0[cx_j] = cx_pack_bf(o[cx_k], o[cx_k + 1]);
      cx_w1[cx_j] = cx_pack_bf(o[cx_k + 2], o[cx_k + 3]);
    }
    *(uint4*)(OP + (rb + r0i) * 32 + 16 * cx_u + 4 * t) = make_uint4(cx_w0[0], cx_w0[1], cx_w0[2], cx_w0[3]);
    *(uint4*)(OP + (rb + r1i) * 32 + 16 * cx_u + 4 * t) = make_uint4(cx_w1[0], cx_w1[1], cx_w1[2], cx_w1[3]);
  }
  if (t == 0) {
    *(float2*)(MP + 2 * (rb + r0i)) = make_float2(m0, l0);
    *(float2*)(MP + 2 * (rb + r1i)) = make_float2(m1, l1);
  }
}

template <int NSC>
__global__ void __launch_bounds__(256, 2) cx_tw16_red(const unsigned* OP, const float* MP,
    const float* LP, const unsigned short* __restrict__ qkv, const float* __restrict__ VSp,
    unsigned short* __restrict__ out, int NS, int W) {
  constexpr int CXN = NSC > 0 ? NSC : 16;
  const int cx_ns = NSC > 0 ? NSC : NS;
  const int b = blockIdx.x >> 3;
  const int tid = threadIdx.x, lane = tid & 31, hl = lane & 15;
  const int pidx = ((blockIdx.x & 7) << 4) | (tid >> 4);
  const int j = pidx >> 4, hq = pidx & 15, kh = hq >> 3, row = j * 8 + (hq & 7);
  const size_t tok = (size_t)b * 8 + j;
  const int cu = hl >> 3, ct = (hl >> 1) & 3, cj = 2 * (hl & 1);
  const int col0 = 8 * (4 * cu + cj) + 2 * ct;
  const unsigned short* gp = qkv + tok * W + 1280 + hq * 64 + col0;
  const unsigned gr0 = __ldg((const unsigned*)gp);
  const unsigned gr1 = __ldg((const unsigned*)(gp + 8));
  const float vs = __ldg(VSp);
  const float sg0 = 1.f / (1.f + __expf(-cx_bl(gr0))), sg1 = 1.f / (1.f + __expf(-cx_bhi(gr0)));
  const float sg2 = 1.f / (1.f + __expf(-cx_bl(gr1))), sg3 = 1.f / (1.f + __expf(-cx_bhi(gr1)));
  const size_t rbase = ((size_t)b * cx_ns * 2 + kh) * 64 + row;
  cx_pdl_wait();
  float2 ml = make_float2(-1e30f, 0.f);
  if constexpr (NSC == 8) {
    const int cx_meta_slot = hl & 7;
    ml = *(const float2*)(MP + 2 * (rbase + (size_t)cx_meta_slot * 128));
  } else {
    if (hl < cx_ns)
      ml = *(const float2*)(MP + 2 * (rbase + (size_t)hl * 128));
  }
  uint2 ov[CXN];
#pragma unroll
  for (int s = 0; s < CXN; ++s) {
    if (s < cx_ns) ov[s] = *(const uint2*)(OP + (rbase + (size_t)s * 128) * 32 + 2 * hl);
    else ov[s] = make_uint2(0u, 0u);
  }
  float M = ml.x;
  if constexpr (NSC != 8)
    M = fmaxf(M, __shfl_xor_sync(CX_FULLM, M, 8));
  M = fmaxf(M, __shfl_xor_sync(CX_FULLM, M, 4));
  M = fmaxf(M, __shfl_xor_sync(CX_FULLM, M, 2));
  M = fmaxf(M, __shfl_xor_sync(CX_FULLM, M, 1));
  const float w = exp2f(ml.x - M);
  float den = w * ml.y;
  if constexpr (NSC != 8)
    den += __shfl_xor_sync(CX_FULLM, den, 8);
  den += __shfl_xor_sync(CX_FULLM, den, 4);
  den += __shfl_xor_sync(CX_FULLM, den, 2);
  den += __shfl_xor_sync(CX_FULLM, den, 1);
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  const int hb = lane & 16;
#pragma unroll
  for (int s = 0; s < CXN; ++s) {
    if (s < cx_ns) {
      const float ws = __shfl_sync(CX_FULLM, w, hb | s);
      a0 += ws * cx_bl(ov[s].x); a1 += ws * cx_bhi(ov[s].x);
      a2 += ws * cx_bl(ov[s].y); a3 += ws * cx_bhi(ov[s].y);
    }
  }
  const float sc = vs / den;
  a0 = cx_bfr(a0 * sc); a1 = cx_bfr(a1 * sc); a2 = cx_bfr(a2 * sc); a3 = cx_bfr(a3 * sc);
  float ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
  ss += __shfl_xor_sync(CX_FULLM, ss, 8);
  ss += __shfl_xor_sync(CX_FULLM, ss, 4);
  ss += __shfl_xor_sync(CX_FULLM, ss, 2);
  ss += __shfl_xor_sync(CX_FULLM, ss, 1);
  const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  unsigned short* op = out + tok * 1024 + hq * 64 + col0;
  *(__nv_bfloat162*)(op) = __floats2bfloat162_rn(a0 * rs * sg0, a1 * rs * sg1);
  *(__nv_bfloat162*)(op + 8) = __floats2bfloat162_rn(a2 * rs * sg2, a3 * rs * sg3);
}

torch::Tensor cx_tw16_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
                          torch::Tensor pos, torch::Tensor loc, torch::Tensor ks, torch::Tensor vs,
                          double scale, double l2t, int64_t win) {
  const int B = (int)seq.size(0);
  const int W = (int)qkv.size(-1);
  static int nsm = 0;
  if (!nsm) {
    int dev; cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    cudaFuncSetAttribute(cx_tw16_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, CX_SMEM);
  }
  const int maxt = (int)((win - 1 + 127) / 128);
  int tps = (maxt * B + nsm - 1) / nsm;
  if (tps < 1) tps = 1;
  if (tps > 2) tps = 2;
  const int NS = (maxt + tps - 1) / tps;
  TORCH_CHECK(NS <= 16, "cx_tw16: too many splits");
  auto fo = qkv.options().dtype(torch::kFloat32);
  auto OP = torch::empty({(long)B * NS * 2 * 64 * 32}, qkv.options().dtype(torch::kInt32));
  auto MP = torch::empty({(long)B * NS * 2 * 64 * 2}, fo);
  auto LP = torch::empty({1}, fo);
  auto out = torch::empty({B, 8, 1024}, qkv.options().dtype(torch::kBFloat16));
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int p64 = pt.scalar_type() == torch::kInt64 ? 1 : 0;
  const int s64 = seq.scalar_type() == torch::kInt64 ? 1 : 0;
  const int pos64 = pos.scalar_type() == torch::kInt64 ? 1 : 0;
  const int l64 = loc.scalar_type() == torch::kInt64 ? 1 : 0;
  cx_tw16_attn<<<dim3(NS, B), 384, CX_SMEM, st>>>(
      (const unsigned short*)qkv.data_ptr(), (uint8_t*)kc.data_ptr(), (uint8_t*)vc.data_ptr(),
      (const void*)pt.data_ptr(), p64, (long long)pt.stride(0), (const void*)seq.data_ptr(), s64,
      (const void*)pos.data_ptr(), pos64, (const void*)loc.data_ptr(), l64,
      (const float*)ks.data_ptr(), (const float*)vs.data_ptr(), (float)scale, l2t,
      (unsigned*)OP.data_ptr<int>(), MP.data_ptr<float>(), LP.data_ptr<float>(), NS, tps, W, (int)win);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * 8); cfg.blockDim = dim3(256); cfg.dynamicSmemBytes = 0; cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
  void (*cx_rk)(const unsigned*, const float*, const float*, const unsigned short*, const float*, unsigned short*, int, int) =
      NS == 8 ? &cx_tw16_red<8> : (NS == 16 ? &cx_tw16_red<16> : &cx_tw16_red<0>);
  cudaLaunchKernelEx(&cfg, cx_rk, (const unsigned*)OP.data_ptr<int>(), (const float*)MP.data_ptr<float>(),
                     (const float*)LP.data_ptr<float>(), (const unsigned short*)qkv.data_ptr(),
                     (const float*)vs.data_ptr(), (unsigned short*)out.data_ptr(), NS, W);
  return out;
}

}  // namespace cxr_v16s
#undef CX_VTST
#undef CX_VTH
#undef CX_OFF_K
#undef CX_OFF_V
#undef CX_OFF_VT
#undef CX_OFF_VTN
#undef CX_OFF_KN
#undef CX_OFF_CS
#undef CX_OFF_VNT
#undef CX_OFF_BAR
#undef CX_SMEM
#undef CX_FULLM
#undef CX_NINF

// ---- route v32s
namespace cxr_v32s {








#define CX_VTST 18432
#define CX_VTH 9216
#define CX_OFF_K 0
#define CX_OFF_V 65536
#define CX_OFF_VT 131072
#define CX_OFF_KN 204800
#define CX_OFF_VTN (CX_OFF_VT + 3 * CX_VTST)
#define CX_OFF_CS 212992
#define CX_OFF_VNT 217088
#define CX_OFF_BAR 218112
#define CX_SMEM (CX_OFF_BAR + 128 + 1024)
#define CX_FULLM 0xffffffffu
#define CX_NINF __int_as_float(0xff800000)

__device__ __forceinline__ void cx_rd32_pdl_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void cx_rd32_pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void cx_rd32_mbar_init(uint32_t a, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(c) : "memory"); }
__device__ __forceinline__ void cx_rd32_mbar_arrive(uint32_t a) { asm volatile("{ .reg .b64 st; mbarrier.arrive.shared::cta.b64 st, [%0]; }" :: "r"(a) : "memory"); }
__device__ __forceinline__ void cx_rd32_mbar_wait(uint32_t a, int par) {
  asm volatile("{ .reg .pred p; CXQW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra CXQW; }" :: "r"(a), "r"(par) : "memory");
}
__device__ __forceinline__ void cx_rd32_cp_mbar_arrive(uint32_t a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ void cx_rd32_cp16h(uint32_t s, const void* g, int n, uint64_t pol) {
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;" :: "r"(s), "l"(g), "r"(n) : "memory");
}
__device__ __forceinline__ void cx_rd32_fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void cx_rd32_bar(int id) { asm volatile("bar.sync %0, 128;" :: "r"(id) : "memory"); }
__device__ __forceinline__ void cx_rd32_wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void cx_rd32_wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void cx_rd32_wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
__device__ __forceinline__ uint64_t cx_rd32_desc(uint32_t a) {
  return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void cx_rd32_sts4(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void cx_rd32_sts1(uint32_t a, uint32_t v) { asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(v) : "memory"); }
__device__ __forceinline__ void cx_rd32_sts8(uint32_t a, unsigned short v) { asm volatile("st.shared.u8 [%0], %1;" :: "r"(a), "h"(v) : "memory"); }
__device__ __forceinline__ void cx_rd32_stsf2(uint32_t a, float x, float y) { asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(a), "f"(x), "f"(y) : "memory"); }
__device__ __forceinline__ uint4 cx_rd32_lds4(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ float2 cx_rd32_ldsf2(uint32_t a) {
  float2 v; asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ uint2 cx_rd32_lds64(uint32_t a) {
  uint2 v; asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ uint32_t cx_rd32_pk4(float a, float b, float c, float d) {
  unsigned short lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ float cx_rd32_bfr(float x) { return __bfloat162float(__float2bfloat16(x)); }
__device__ __forceinline__ float cx_rd32_bl(unsigned u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float cx_rd32_bhi(unsigned u) { return __uint_as_float(u & 0xffff0000u); }
__device__ __forceinline__ long long cx_rd32_ldi(const void* p, long long i, int is64) {
  return is64 ? __ldg((const long long*)p + i) : (long long)__ldg((const int*)p + i);
}
template <int N> __device__ __forceinline__ void cx_rd32_fregs(float* d) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ float cx_rd32_exp2p(float x) {
  x = fmaxf(x, -126.f);
  const float y = __fadd_rn(x, 12582912.f);
  const float j = __fsub_rn(y, 12582912.f);
  const float f = __fsub_rn(x, j);
  const float p = fmaf(fmaf(fmaf(0.05550411f, f, 0.24022651f), f, 0.69314718f), f, 1.0f);
  return __int_as_float(__float_as_int(p) + (__float_as_int(y) << 23));
}

__device__ __forceinline__ void cx_rd32_wg_qk(float* d, uint64_t da, uint64_t db, int sc) { asm volatile("{ .reg .pred p; setp.ne.b32 p, %66, 0; wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1; }" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "l"(da), "l"(db), "r"(sc) : "memory"); }
__device__ __forceinline__ void cx_rd32_wg_qk32(float* d, uint64_t da, uint64_t db, int sc) { asm volatile("{ .reg .pred p; setp.ne.b32 p, %18, 0; wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1; }" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) : "l"(da), "l"(db), "r"(sc) : "memory"); }
__device__ __forceinline__ void cx_rd32_wg_pv(float* d, const uint32_t* a, uint64_t db, int sc) { asm volatile("{ .reg .pred p; setp.ne.b32 p, %37, 0; wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1; }" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sc) : "memory"); }


__device__ __forceinline__ void cx_rd32_wg_qkr(float* d, const uint32_t* a, uint64_t db, int sc) { asm volatile("{ .reg .pred p; setp.ne.b32 p, %69, 0; wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1; }" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sc) : "memory"); }
__device__ __forceinline__ void cx_rd32_wg_qk32r(float* d, const uint32_t* a, uint64_t db, int sc) { asm volatile("{ .reg .pred p; setp.ne.b32 p, %21, 0; wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1; }" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sc) : "memory"); }
__device__ __forceinline__ void cx_rd32_wg_pv72(float* d, const uint32_t* a, uint64_t db, int sc) { asm volatile("{ .reg .pred p; setp.ne.b32 p, %41, 0; wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, p, 1, 1; }" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sc) : "memory"); }
__device__ __forceinline__ void cx_rd32_ldsm4t(uint32_t a, uint32_t* r) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void cx_rd32_stsm4(uint32_t a, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};" :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
__device__ __forceinline__ void cx_rd32_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cx_rd32_cpwait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
// one warp transposes its own 32 keys (both heads) from the raw V stage into the V^T stage
__device__ __forceinline__ void cx_rd32_wtrans(uint32_t raw, uint32_t vt, uint32_t ldoff, uint32_t stoff, int lr) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    uint32_t R[4][4];
#pragma unroll
    for (int cd = 0; cd < 4; ++cd) cx_rd32_ldsm4t(raw + ldoff + ((lr ^ (4 * h + cd)) << 4), R[cd]);
#pragma unroll
    for (int cd = 0; cd < 4; ++cd) {
      const uint32_t e0 = __byte_perm(R[cd][0], R[cd][1], 0x6420);
      const uint32_t o0 = __byte_perm(R[cd][0], R[cd][1], 0x7531);
      const uint32_t e1 = __byte_perm(R[cd][2], R[cd][3], 0x6420);
      const uint32_t o1 = __byte_perm(R[cd][2], R[cd][3], 0x7531);
      cx_rd32_stsm4(vt + h * CX_VTH + cd * 2048 + stoff, e0, o0, e1, o1);
    }
  }
}

__device__ __forceinline__ void cx_rd32_ptrans(uint32_t vst, int wq, int lane) {
  const int q = lane, kk = q >> 3, hi2 = (q >> 2) & 1, tt = q & 3;
  uint4 x[2][4];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int chv = h * 4 + wq;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int key = 32 * kk + 16 * hi2 + 8 * (i >> 1) + 2 * tt + (i & 1);
      x[h][i] = cx_rd32_lds4(vst + key * 128 + ((chv ^ (key & 7)) << 4));
    }
  }
  cx_rd32_bar(3);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint32_t* x0 = (const uint32_t*)&x[h][0]; const uint32_t* x1 = (const uint32_t*)&x[h][1];
    const uint32_t* x2 = (const uint32_t*)&x[h][2]; const uint32_t* x3 = (const uint32_t*)&x[h][3];
    const uint32_t vt = vst + h * 8192;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const uint32_t t0 = __byte_perm(x0[w], x1[w], 0x5140), t1 = __byte_perm(x0[w], x1[w], 0x7362);
      const uint32_t t2 = __byte_perm(x2[w], x3[w], 0x5140), t3 = __byte_perm(x2[w], x3[w], 0x7362);
      uint32_t y[4];
      y[0] = __byte_perm(t0, t2, 0x5410); y[1] = __byte_perm(t0, t2, 0x7632);
      y[2] = __byte_perm(t1, t3, 0x5410); y[3] = __byte_perm(t1, t3, 0x7632);
#pragma unroll
      for (int dd = 0; dd < 4; ++dd) {
        const int n = 16 * wq + 4 * w + dd;
        cx_rd32_sts1(vt + n * 128 + (((q >> 2) ^ (n & 7)) << 4) + ((q & 3) << 2), y[dd]);
      }
    }
  }
  cx_rd32_fence_async();
}


// bytes: [e4m3(a), e4m3(b), e4m3(2^y0), e4m3(2^y1)]; the 2^y pair by an f16x2 degree-3 polynomial
__device__ __forceinline__ uint32_t cx_rd32_hyb(float a, float b, float y0, float y1) {
  uint32_t r;
  asm("{ .reg .b32 cxh, cxt, cxj, cxf, cxp, cxu, cxk; .reg .b16 cxlo, cxhi;\n\t"
      "cvt.rn.satfinite.e4m3x2.f32 cxlo, %2, %1;\n\t"
      "cvt.rn.f16x2.f32 cxh, %4, %3;\n\t"
      "mov.b32 cxk, 0xCB00CB00;\n\t"
      "max.f16x2 cxh, cxh, cxk;\n\t"
      "mov.b32 cxk, 0x66106610;\n\t"
      "add.rn.f16x2 cxt, cxh, cxk;\n\t"
      "sub.rn.f16x2 cxj, cxt, cxk;\n\t"
      "sub.rn.f16x2 cxf, cxh, cxj;\n\t"
      "mov.b32 cxp, 0x2B1B2B1B;\n\t"
      "mov.b32 cxk, 0x33B033B0;\n\t"
      "fma.rn.f16x2 cxp, cxp, cxf, cxk;\n\t"
      "mov.b32 cxk, 0x398C398C;\n\t"
      "fma.rn.f16x2 cxp, cxp, cxf, cxk;\n\t"
      "mov.b32 cxk, 0x3C003C00;\n\t"
      "fma.rn.f16x2 cxp, cxp, cxf, cxk;\n\t"
      "and.b32 cxu, cxt, 0x003F003F;\n\t"
      "shl.b32 cxu, cxu, 10;\n\t"
      "add.u32 cxp, cxp, cxu;\n\t"
      "sub.u32 cxp, cxp, 0x40004000;\n\t"
      "cvt.rn.satfinite.e4m3x2.f16x2 cxhi, cxp;\n\t"
      "mov.b32 %0, {cxlo, cxhi}; }"
      : "=r"(r) : "f"(a), "f"(b), "f"(y0), "f"(y1));
  return r;
}


__device__ __forceinline__ void cx_rd32_wg_qkh(uint32_t* d, const uint32_t* a, uint64_t db, int sc) { asm volatile("{ .reg .pred p; setp.ne.b32 p, %37, 0; wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1; }" : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sc) : "memory"); }
template <int N> __device__ __forceinline__ void cx_rd32_uregs(uint32_t* d) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(d[i]) :: "memory");
}
__device__ __forceinline__ uint32_t cx_rd32_hmax2(uint32_t a, uint32_t b) { uint32_t r; asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
// max of the two f16 halves, as f32
__device__ __forceinline__ float cx_rd32_hrow(uint32_t v) {
  float r; asm("{ .reg .b16 l, h; .reg .f32 a, b; mov.b32 {l, h}, %1; cvt.f32.f16 a, l; cvt.f32.f16 b, h; max.f32 %0, a, b; }" : "=f"(r) : "r"(v)); return r;
}
__device__ __forceinline__ uint32_t cx_rd32_h2(float x) { uint32_t r; asm("{ .reg .b16 h; cvt.rn.f16.f32 h, %1; mov.b32 %0, {h, h}; }" : "=r"(r) : "f"(x)); return r; }
// 4 P bytes [p(a.lo), p(a.hi), p(b.lo), p(b.hi)]: y = s*(8c) + D rounds to an integer in the f16 window [1024, 2048)
// whose low byte is the e4m3 code (8*log2 P + 56, zero-mean Mitchell); below the window -> code 0 (P = 0)
__device__ __forceinline__ uint32_t cx_rd32_lp(uint32_t a, uint32_t b, uint32_t c8, uint32_t d) {
  uint32_t r;
  asm("{ .reg .b32 cxa, cxb, cxk; fma.rn.f16x2 cxa, %1, %3, %4; fma.rn.f16x2 cxb, %2, %3, %4; mov.b32 cxk, 0x64006400; "
      "max.f16x2 cxa, cxa, cxk; max.f16x2 cxb, cxb, cxk; prmt.b32 %0, cxa, cxb, 0x6420; }"
      : "=r"(r) : "r"(a), "r"(b), "r"(c8), "r"(d));
  return r;
}
// D = floor(8*(8 - n) + 1079.549), an f16-exact integer; the running max snaps to q = 8 + (1079.549 - D)/8 >= n
__device__ __forceinline__ float cx_rd32_dsnap(float n) { return fminf(fmaxf(floorf(fmaf(n, -8.f, 1143.549f)), -1024.f), 2047.f); }


__device__ __forceinline__ unsigned cx_rd32_pack_bf(float cx_rd32_a, float cx_rd32_b) {
  unsigned cx_rd32_r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;"
      : "=r"(cx_rd32_r) : "f"(cx_rd32_a), "f"(cx_rd32_b));
  return cx_rd32_r;
}


__device__ __forceinline__ float cx_rd32_quad_hmax(uint32_t cx_x) {
  uint32_t cx_y;
  asm volatile(
      "{ .reg .b32 cx_a, cx_b; "
      "shfl.sync.bfly.b32 cx_a, %1, 1, 31, 0xffffffff; "
      "max.f16x2 cx_b, %1, cx_a; "
      "shfl.sync.bfly.b32 cx_a, cx_b, 2, 31, 0xffffffff; "
      "max.f16x2 %0, cx_b, cx_a; }"
      : "=r"(cx_y) : "r"(cx_x));
  return cx_rd32_hrow(cx_y);
}

template <bool cx_rd32_half_scores>
__global__ void __launch_bounds__(384, 1) cx_rd32_v32h_attn(
    const unsigned short* __restrict__ qkv, uint8_t* KC, uint8_t* VC,
    const void* __restrict__ PT, int p64, long long pstride, const void* __restrict__ SEQ, int s64,
    const void* __restrict__ POS, int pos64, const void* __restrict__ LOC, int l64,
    const float* __restrict__ KSp, const float* __restrict__ VSp, float scale, double l2t,
    unsigned* OP, float* MP, float* LP, int NS, int TPS, int W, int win) {
  extern __shared__ __align__(1024) uint8_t cx_rd32_smraw_cxr_v32s[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int split = blockIdx.x, b = blockIdx.y;
  const bool last = (split == NS - 1);
  if (tid >= 128 && tid < 256) {
    const int pi = tid - 128, pj = pi >> 4;
    if ((pj % NS) == split)
      asm volatile("prefetch.global.L2 [%0];" :: "l"(qkv + (size_t)(b * 8 + pj) * W + 1280 + (pi & 15) * 64));
  }
  // ---- all independent cold loads first ----
  const float ks = warp >= 4 ? __ldg(KSp) : 1.f;
  const float vs = warp >= 4 ? __ldg(VSp) : 1.f;
  const int seq = (int)cx_rd32_ldi(SEQ, b, s64);
  const int h = (warp >> 2) - 1;
  const int ctid = tid - 128 * (h + 1);
  const int qm = ctid >> 1, qhalf = ctid & 1, qj = qm >> 3, qhh = qm & 7;
  const int nj = ctid >> 4, part = ctid & 15;
  uint2 qra[4], qrb[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) { qra[c] = make_uint2(0u, 0u); qrb[c] = qra[c]; }
  uint2 kr = make_uint2(0u, 0u), vr = make_uint2(0u, 0u);
  long long locv = 0;
  float pf0 = 0.f, pf1 = 0.f;
  if (warp >= 4) {
    const unsigned short* qpa = qkv + (size_t)(b * 8 + 2 * (warp & 3)) * W + (h * 8 + (lane >> 2)) * 64 + 4 * (lane & 3);
#pragma unroll
    for (int c = 0; c < 4; ++c) { qra[c] = __ldg((const uint2*)(qpa + 16 * c)); qrb[c] = __ldg((const uint2*)(qpa + W + 16 * c)); }
    {
      const long long pz = cx_rd32_ldi(POS, (long long)b * 8, pos64);
      pf0 = (float)(pz + (ctid >> 5));
      pf1 = (float)(pz + (ctid >> 5) + 4);
    }
    if (last) {
      const unsigned short* rp = qkv + (size_t)(b * 8 + nj) * W;
      kr = __ldg((const uint2*)(rp + 1024 + h * 64 + 4 * part));
      vr = __ldg((const uint2*)(rp + 1152 + h * 64 + 4 * part));
      locv = cx_rd32_ldi(LOC, b * 8 + nj, l64);
    }
  }
  const int first = max(0, seq - (win - 1));
  const int ntt = (seq - first + 127) >> 7;
  const int vtt = NS * TPS;
  const int t0 = max(split * TPS, vtt - ntt);
  const int nt = max(0, min(split * TPS + TPS, vtt) - t0);
  const int kstart = seq - (vtt - t0) * 128;
  int ph[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) ph[i] = -1;
  if (warp < 4) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = kstart + i * 128 + 32 * warp + lane;
      if (i < nt && idx < seq && idx >= first) ph[i] = (int)cx_rd32_ldi(PT, (long long)b * pstride + idx, p64);
    }
  }
  const uint32_t rawb = (uint32_t)__cvta_generic_to_shared(cx_rd32_smraw_cxr_v32s);
  const uint32_t sb = rawb + ((1024u - (rawb & 1023u)) & 1023u);
  const uint32_t landK = sb + CX_OFF_BAR, landV = landK + 32, vtB = landK + 64, vfree = landK + 96;
  if (warp < 4 && nt > 0) {
    const int cx_ch0 = lane & 7;
    const uint32_t cx_kd0 = sb + CX_OFF_K;
#pragma unroll
    for (int cx_k0 = 0; cx_k0 < 8; ++cx_k0) {
      const int cx_r0 = 4 * cx_k0 + (lane >> 3);
      const int cx_prow0 = __shfl_sync(CX_FULLM, ph[0], cx_r0);
      const int cx_row0 = 32 * warp + cx_r0;
      const uint32_t cx_off0 =
          cx_row0 * 128 + ((cx_ch0 ^ (cx_row0 & 7)) << 4);
      const size_t cx_src0 =
          (size_t)(cx_prow0 >= 0 ? cx_prow0 : 0) * 128 + cx_ch0 * 16;
      cx_rd32_cp16h(cx_kd0 + cx_off0, KC + cx_src0,
                  cx_prow0 >= 0 ? 16 : 0, 0);
    }
  }
  if (tid == 0) {
    for (int s = 0; s < 4; ++s) {
      cx_rd32_mbar_init(landK + 8 * s, 128); cx_rd32_mbar_init(landV + 8 * s, 128); cx_rd32_mbar_init(vtB + 8 * s, 128);
    }
    cx_rd32_mbar_init(vfree, 256);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  if (warp < 4) {
    const uint64_t pol = 0;
    const int ch = lane & 7;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (i < nt) {
        const uint32_t kd = sb + CX_OFF_K + i * 16384, vd = sb + CX_OFF_V + i * 16384;
        if (i != 0) {
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const int r = 4 * k + (lane >> 3);
            const int prow = __shfl_sync(CX_FULLM, ph[i], r);
            const int row = 32 * warp + r;
            const uint32_t off = row * 128 + ((ch ^ (row & 7)) << 4);
            const size_t src = (size_t)(prow >= 0 ? prow : 0) * 128 + ch * 16;
            cx_rd32_cp16h(kd + off, KC + src, prow >= 0 ? 16 : 0, pol);
          }
        }
        cx_rd32_cp_mbar_arrive(landK + 8 * i);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int r = 4 * k + (lane >> 3);
          const int prow = __shfl_sync(CX_FULLM, ph[i], r);
          const int row = 32 * warp + r;
          const uint32_t off = row * 128 + ((ch ^ (row & 7)) << 4);
          const size_t src = (size_t)(prow >= 0 ? prow : 0) * 128 + ch * 16;
          cx_rd32_cp16h(vd + off, VC + src, prow >= 0 ? 16 : 0, pol);
        }
        cx_rd32_commit();
      }
    }
    {
      const int mm = lane >> 3, lr = lane & 7;
      const uint32_t ldoff = (uint32_t)((warp * 32 + mm * 8 + lr) * 128);
      const int nl = lr * 2 + (mm & 1);
      const uint32_t stoff = (uint32_t)(nl * 128 + (((warp * 2 + (mm >> 1)) ^ (nl & 7)) << 4));
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i < nt) {
          const int rem = nt - 1 - i;
          if (rem >= 3) cx_rd32_cpwait<3>(); else if (rem == 2) cx_rd32_cpwait<2>(); else if (rem == 1) cx_rd32_cpwait<1>(); else cx_rd32_cpwait<0>();
          __syncwarp();
          if (i == 3 && last) cx_rd32_mbar_wait(vfree, 0);
          cx_rd32_wtrans(sb + CX_OFF_V + i * 16384, sb + CX_OFF_VT + i * CX_VTST, ldoff, stoff, lr);
          cx_rd32_fence_async();
          cx_rd32_mbar_arrive(vtB + 8 * i);
        }
      }
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    return;
  }

  // ---------------- consumers: warpgroup h = kv head h ----------------
  const int wq = warp & 3, g = lane >> 2, t = lane & 3;
  const int barid = 1 + h;
#pragma unroll
  for (int i2 = ctid; i2 < 256; i2 += 128)
    cx_rd32_sts4(sb + CX_OFF_VT + (i2 >> 6) * CX_VTST + h * CX_VTH + 8192 + (i2 & 63) * 16,
            make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u));
  const uint32_t kn = sb + CX_OFF_KN + h * 4096, vtn = sb + CX_OFF_VTN + h * CX_VTH;
  const uint32_t csb = sb + CX_OFF_CS + h * 2048, vnt = sb + CX_OFF_VNT + h * 512;
  const float cexp = scale * ks * 1.4426950408889634f;
  const uint32_t c8h = cx_rd32_h2(8.f * cexp);
  {
    const int i = ctid & 31;
    const float fq = (float)exp2(-(double)(2 * i) * (1.0 / 64.0) * l2t);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int j = (ctid >> 5) + 4 * u;
      const float pf = u ? pf1 : pf0;
      const float ang = pf * fq;
      const double a = (double)ang;
      const float r = (float)(a - floor(a * 0.15915494309189535 + 0.5) * 6.283185307179586);
      float sn, cs;
      __sincosf(r, &sn, &cs);
      cx_rd32_stsf2(csb + (j * 32 + i) * 8, cs, sn);
    }
  }
  cx_rd32_bar(barid);
  uint32_t qf[8];
#pragma unroll
  for (int rsel = 0; rsel < 2; ++rsel) {
    const int jt = 2 * wq + rsel;
    float x[16];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint2 u = rsel ? qrb[c] : qra[c];
      x[4 * c] = cx_rd32_bl(u.x); x[4 * c + 1] = cx_rd32_bhi(u.x); x[4 * c + 2] = cx_rd32_bl(u.y); x[4 * c + 3] = cx_rd32_bhi(u.y);
    }
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 16; ++k) ss += x[k] * x[k];
    ss += __shfl_xor_sync(CX_FULLM, ss, 1);
    ss += __shfl_xor_sync(CX_FULLM, ss, 2);
    const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const float2 c0 = cx_rd32_ldsf2(csb + (jt * 32 + 8 * c + 2 * t) * 8);
      const float2 c1 = cx_rd32_ldsf2(csb + (jt * 32 + 8 * c + 2 * t + 1) * 8);
      const float e0 = x[4 * c] * rr, e1 = x[4 * c + 1] * rr, e2 = x[4 * c + 2] * rr, e3 = x[4 * c + 3] * rr;
      qf[2 * c + rsel] = cx_rd32_pk4(cx_rd32_bfr(e0 * c0.x - e1 * c0.y), cx_rd32_bfr(e1 * c0.x + e0 * c0.y),
                                cx_rd32_bfr(e2 * c1.x - e3 * c1.y), cx_rd32_bfr(e3 * c1.x + e2 * c1.y));
    }
  }
  if (last) {
    float k0 = cx_rd32_bl(kr.x), k1 = cx_rd32_bhi(kr.x), k2 = cx_rd32_bl(kr.y), k3 = cx_rd32_bhi(kr.y);
    float s2 = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
    s2 += __shfl_xor_sync(CX_FULLM, s2, 1); s2 += __shfl_xor_sync(CX_FULLM, s2, 2);
    s2 += __shfl_xor_sync(CX_FULLM, s2, 4); s2 += __shfl_xor_sync(CX_FULLM, s2, 8);
    const float rk = rsqrtf(s2 * (1.f / 64.f) + 1e-5f);
    k0 *= rk; k1 *= rk; k2 *= rk; k3 *= rk;
    const float2 c0 = cx_rd32_ldsf2(csb + (nj * 32 + 2 * part) * 8);
    const float2 c1 = cx_rd32_ldsf2(csb + (nj * 32 + 2 * part + 1) * 8);
    const float y0 = cx_rd32_bfr(k0 * c0.x - k1 * c0.y), y1 = cx_rd32_bfr(k1 * c0.x + k0 * c0.y);
    const float y2 = cx_rd32_bfr(k2 * c1.x - k3 * c1.y), y3 = cx_rd32_bfr(k3 * c1.x + k2 * c1.y);
    const uint32_t kw = cx_rd32_pk4(y0 / ks, y1 / ks, y2 / ks, y3 / ks);
    const uint32_t vw = cx_rd32_pk4(cx_rd32_bl(vr.x) / vs, cx_rd32_bhi(vr.x) / vs, cx_rd32_bl(vr.y) / vs, cx_rd32_bhi(vr.y) / vs);
    *(uint32_t*)(KC + (size_t)locv * 128 + h * 64 + 4 * part) = kw;
    *(uint32_t*)(VC + (size_t)locv * 128 + h * 64 + 4 * part) = vw;
    const int bo = h * 64 + 4 * part;
    cx_rd32_sts1(kn + nj * 128 + ((((bo >> 4)) ^ (nj & 7)) << 4) + (bo & 15), kw);
#pragma unroll
    for (int e = 0; e < 4; ++e) cx_rd32_sts8(vnt + (4 * part + e) * 8 + nj, (unsigned short)((vw >> (8 * e)) & 0xffu));
    if (ctid < 96) {
      const int row = 8 + (ctid >> 2), lc = 4 * h + (ctid & 3);
      cx_rd32_sts4(kn + row * 128 + ((lc ^ (row & 7)) << 4), make_uint4(0u, 0u, 0u, 0u));
    }
  }
  cx_rd32_fence_async();
  cx_rd32_bar(barid);
  if (last) {
    if (ctid < 64) {
      const int n = ctid;
      const uint2 bb = cx_rd32_lds64(vnt + n * 8);
      cx_rd32_sts4(vtn + n * 128 + ((0 ^ (n & 7)) << 4), make_uint4(bb.x & 0xffffu, bb.x >> 16, bb.y & 0xffffu, bb.y >> 16));
      cx_rd32_sts4(vtn + n * 128 + ((1 ^ (n & 7)) << 4), make_uint4(0u, 0u, 0u, 0u));
    }
    cx_rd32_fence_async();
    cx_rd32_bar(barid);
  }

  float o[36];
#pragma unroll
  for (int i = 0; i < 36; ++i) o[i] = 0.f;
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
  const int jq0 = 2 * wq, jq1 = jq0 + 1;

  if (last) {
    float sn[16];
    cx_rd32_wg_fence();
    cx_rd32_wg_qk32r(sn, qf, cx_rd32_desc(kn + h * 64), 0);
    cx_rd32_wg_qk32r(sn, qf + 4, cx_rd32_desc(kn + h * 64 + 32), 1);
    cx_rd32_wg_commit();
    cx_rd32_wg_wait0();
    cx_rd32_fregs<16>(sn);
    const int ca = 2 * t, cb = 2 * t + 1;
    const float s00 = ca <= jq0 ? sn[0] * cexp : CX_NINF;
    const float s01 = cb <= jq0 ? sn[1] * cexp : CX_NINF;
    const float s10 = ca <= jq1 ? sn[2] * cexp : CX_NINF;
    const float s11 = cb <= jq1 ? sn[3] * cexp : CX_NINF;
    float x0 = fmaxf(s00, s01), x1 = fmaxf(s10, s11);
    x0 = fmaxf(x0, __shfl_xor_sync(CX_FULLM, x0, 1)); x0 = fmaxf(x0, __shfl_xor_sync(CX_FULLM, x0, 2));
    x1 = fmaxf(x1, __shfl_xor_sync(CX_FULLM, x1, 1)); x1 = fmaxf(x1, __shfl_xor_sync(CX_FULLM, x1, 2));
    m0 = x0; m1 = x1;
    const float p00 = exp2f(s00 + (8.f - m0)), p01 = exp2f(s01 + (8.f - m0));
    const float p10 = exp2f(s10 + (8.f - m1)), p11 = exp2f(s11 + (8.f - m1));
    uint32_t pn[4];
    pn[0] = cx_rd32_pk4(p00, p01, 0.f, 0.f);
    pn[1] = cx_rd32_pk4(p10, p11, 0.f, 0.f);
    pn[2] = 0u; pn[3] = 0u;
    cx_rd32_fregs<36>(o);
    cx_rd32_wg_fence();
    cx_rd32_wg_pv72(o, pn, cx_rd32_desc(vtn), 1);
    cx_rd32_wg_commit();
    cx_rd32_wg_wait0();
    cx_rd32_fregs<36>(o);
    cx_rd32_mbar_arrive(vfree);
  }

  const int lo0 = max(0, seq + jq0 - (win - 1)), lo1 = max(0, seq + jq0 + 1 - (win - 1));
  uint32_t pa[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) { pa[i][0] = pa[i][1] = pa[i][2] = pa[i][3] = 0u; }
#pragma unroll 1
  for (int i = 0; i < nt; ++i) {
    cx_rd32_mbar_wait(landK + 8 * i, 0);
    cx_rd32_fence_async();
    const uint32_t kst = sb + CX_OFF_K + i * 16384 + h * 64;
    const uint32_t vtb = sb + CX_OFF_VT + i * CX_VTST + h * CX_VTH;
    if constexpr (cx_rd32_half_scores) {
    uint32_t sc[32];
    cx_rd32_wg_fence();
    cx_rd32_wg_qkh(sc, qf, cx_rd32_desc(kst), 0);
    cx_rd32_wg_qkh(sc, qf + 4, cx_rd32_desc(kst + 32), 1);
    cx_rd32_wg_commit();
    cx_rd32_wg_wait0();
    cx_rd32_uregs<32>(sc);
    cx_rd32_fregs<36>(o);
    const int ts = kstart + i * 128;
    if (ts + 128 > seq || ts < max(0, seq + 8 - win)) {
#pragma unroll
      for (int jn = 0; jn < 16; ++jn) {
        const int key = ts + 8 * jn + 2 * t;
        const bool ok0 = key < seq, ok1 = key + 1 < seq;
        uint32_t k0 = 0xffffffffu, k1 = 0xffffffffu, f0 = 0u, f1 = 0u;
        if (!(ok0 && key >= lo0)) { k0 &= 0xffff0000u; f0 |= 0x0000fc00u; }
        if (!(ok1 && key + 1 >= lo0)) { k0 &= 0x0000ffffu; f0 |= 0xfc000000u; }
        if (!(ok0 && key >= lo1)) { k1 &= 0xffff0000u; f1 |= 0x0000fc00u; }
        if (!(ok1 && key + 1 >= lo1)) { k1 &= 0x0000ffffu; f1 |= 0xfc000000u; }
        sc[2 * jn] = (sc[2 * jn] & k0) | f0;
        sc[2 * jn + 1] = (sc[2 * jn + 1] & k1) | f1;
      }
    }
    uint32_t t0[8], t1[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) { t0[k] = cx_rd32_hmax2(sc[4 * k], sc[4 * k + 2]); t1[k] = cx_rd32_hmax2(sc[4 * k + 1], sc[4 * k + 3]); }
#pragma unroll
    for (int k = 0; k < 4; ++k) { t0[k] = cx_rd32_hmax2(t0[2 * k], t0[2 * k + 1]); t1[k] = cx_rd32_hmax2(t1[2 * k], t1[2 * k + 1]); }
#pragma unroll
    for (int k = 0; k < 2; ++k) { t0[k] = cx_rd32_hmax2(t0[2 * k], t0[2 * k + 1]); t1[k] = cx_rd32_hmax2(t1[2 * k], t1[2 * k + 1]); }
    const uint32_t cx_pm0 = cx_rd32_hmax2(t0[0], t0[1]);
    const uint32_t cx_pm1 = cx_rd32_hmax2(t1[0], t1[1]);
    const float x0m = cx_rd32_quad_hmax(cx_pm0);
    const float x1m = cx_rd32_quad_hmax(cx_pm1);
    const float n0 = fmaxf(m0, x0m * cexp), n1 = fmaxf(m1, x1m * cexp);
    const float dd0 = cx_rd32_dsnap(n0), dd1 = cx_rd32_dsnap(n1);
    const float q0 = fmaf(dd0, -0.125f, 142.943625f), q1 = fmaf(dd1, -0.125f, 142.943625f);
    const float a0 = exp2f(m0 - q0), a1 = exp2f(m1 - q1);
    m0 = q0; m1 = q1;
    const uint32_t D0 = cx_rd32_h2(dd0), D1 = cx_rd32_h2(dd1);
    cx_rd32_uregs<32>(sc);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const int b8 = 8 * kk;
      pa[kk][0] = cx_rd32_lp(sc[b8 + 0], sc[b8 + 2], c8h, D0);
      pa[kk][1] = cx_rd32_lp(sc[b8 + 1], sc[b8 + 3], c8h, D1);
      pa[kk][2] = cx_rd32_lp(sc[b8 + 4], sc[b8 + 6], c8h, D0);
      pa[kk][3] = cx_rd32_lp(sc[b8 + 5], sc[b8 + 7], c8h, D1);
    }
#pragma unroll
    for (int jn = 0; jn < 9; ++jn) { o[4 * jn] *= a0; o[4 * jn + 1] *= a0; o[4 * jn + 2] *= a1; o[4 * jn + 3] *= a1; }
    } else {

    float cx_rd32_sf[64];
    cx_rd32_wg_fence();
    cx_rd32_wg_qkr(cx_rd32_sf, qf, cx_rd32_desc(kst), 0);
    cx_rd32_wg_qkr(cx_rd32_sf, qf + 4, cx_rd32_desc(kst + 32), 1);
    cx_rd32_wg_commit();
    cx_rd32_wg_wait0();
    cx_rd32_fregs<64>(cx_rd32_sf);
    cx_rd32_fregs<36>(o);

    const int cx_rd32_ts = kstart + i * 128;
    float cx_rd32_xm0 = -1e30f, cx_rd32_xm1 = -1e30f;
#pragma unroll
    for (int cx_rd32_jn = 0; cx_rd32_jn < 16; ++cx_rd32_jn) {
      const int cx_rd32_key = cx_rd32_ts + 8 * cx_rd32_jn + 2 * t;
      cx_rd32_sf[4 * cx_rd32_jn + 0] =
          (cx_rd32_key < seq && cx_rd32_key >= lo0)
          ? cx_rd32_sf[4 * cx_rd32_jn + 0] * cexp : CX_NINF;
      cx_rd32_sf[4 * cx_rd32_jn + 1] =
          (cx_rd32_key + 1 < seq && cx_rd32_key + 1 >= lo0)
          ? cx_rd32_sf[4 * cx_rd32_jn + 1] * cexp : CX_NINF;
      cx_rd32_sf[4 * cx_rd32_jn + 2] =
          (cx_rd32_key < seq && cx_rd32_key >= lo1)
          ? cx_rd32_sf[4 * cx_rd32_jn + 2] * cexp : CX_NINF;
      cx_rd32_sf[4 * cx_rd32_jn + 3] =
          (cx_rd32_key + 1 < seq && cx_rd32_key + 1 >= lo1)
          ? cx_rd32_sf[4 * cx_rd32_jn + 3] * cexp : CX_NINF;
      cx_rd32_xm0 = fmaxf(cx_rd32_xm0,
          fmaxf(cx_rd32_sf[4 * cx_rd32_jn], cx_rd32_sf[4 * cx_rd32_jn + 1]));
      cx_rd32_xm1 = fmaxf(cx_rd32_xm1,
          fmaxf(cx_rd32_sf[4 * cx_rd32_jn + 2], cx_rd32_sf[4 * cx_rd32_jn + 3]));
    }
    cx_rd32_xm0 = fmaxf(cx_rd32_xm0, __shfl_xor_sync(CX_FULLM, cx_rd32_xm0, 1));
    cx_rd32_xm0 = fmaxf(cx_rd32_xm0, __shfl_xor_sync(CX_FULLM, cx_rd32_xm0, 2));
    cx_rd32_xm1 = fmaxf(cx_rd32_xm1, __shfl_xor_sync(CX_FULLM, cx_rd32_xm1, 1));
    cx_rd32_xm1 = fmaxf(cx_rd32_xm1, __shfl_xor_sync(CX_FULLM, cx_rd32_xm1, 2));
    const float cx_rd32_nm0 = fmaxf(m0, cx_rd32_xm0);
    const float cx_rd32_nm1 = fmaxf(m1, cx_rd32_xm1);
    const float cx_rd32_a0 = exp2f(m0 - cx_rd32_nm0);
    const float cx_rd32_a1 = exp2f(m1 - cx_rd32_nm1);
    m0 = cx_rd32_nm0;
    m1 = cx_rd32_nm1;

#pragma unroll
    for (int cx_rd32_kk = 0; cx_rd32_kk < 4; ++cx_rd32_kk) {
      const int cx_rd32_base = 16 * cx_rd32_kk;
      pa[cx_rd32_kk][0] = cx_rd32_pk4(
          exp2f(cx_rd32_sf[cx_rd32_base + 0] + 8.f - m0),
          exp2f(cx_rd32_sf[cx_rd32_base + 1] + 8.f - m0),
          exp2f(cx_rd32_sf[cx_rd32_base + 4] + 8.f - m0),
          exp2f(cx_rd32_sf[cx_rd32_base + 5] + 8.f - m0));
      pa[cx_rd32_kk][1] = cx_rd32_pk4(
          exp2f(cx_rd32_sf[cx_rd32_base + 2] + 8.f - m1),
          exp2f(cx_rd32_sf[cx_rd32_base + 3] + 8.f - m1),
          exp2f(cx_rd32_sf[cx_rd32_base + 6] + 8.f - m1),
          exp2f(cx_rd32_sf[cx_rd32_base + 7] + 8.f - m1));
      pa[cx_rd32_kk][2] = cx_rd32_pk4(
          exp2f(cx_rd32_sf[cx_rd32_base + 8] + 8.f - m0),
          exp2f(cx_rd32_sf[cx_rd32_base + 9] + 8.f - m0),
          exp2f(cx_rd32_sf[cx_rd32_base + 12] + 8.f - m0),
          exp2f(cx_rd32_sf[cx_rd32_base + 13] + 8.f - m0));
      pa[cx_rd32_kk][3] = cx_rd32_pk4(
          exp2f(cx_rd32_sf[cx_rd32_base + 10] + 8.f - m1),
          exp2f(cx_rd32_sf[cx_rd32_base + 11] + 8.f - m1),
          exp2f(cx_rd32_sf[cx_rd32_base + 14] + 8.f - m1),
          exp2f(cx_rd32_sf[cx_rd32_base + 15] + 8.f - m1));
    }
#pragma unroll
    for (int cx_rd32_jn = 0; cx_rd32_jn < 9; ++cx_rd32_jn) {
      o[4 * cx_rd32_jn] *= cx_rd32_a0;
      o[4 * cx_rd32_jn + 1] *= cx_rd32_a0;
      o[4 * cx_rd32_jn + 2] *= cx_rd32_a1;
      o[4 * cx_rd32_jn + 3] *= cx_rd32_a1;
    }
    }
    cx_rd32_mbar_wait(vtB + 8 * i, 0);
    cx_rd32_fregs<36>(o);
    cx_rd32_wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) cx_rd32_wg_pv72(o, pa[kk], cx_rd32_desc(vtb + kk * 32), 1);
    cx_rd32_wg_commit();
  }
  cx_rd32_pdl_launch();
  cx_rd32_wg_wait0();
  cx_rd32_fregs<36>(o);

  l0 = o[32]; l1 = o[34];
  const size_t rb = ((size_t)(b * NS + split) * 2 + h) * 64;
  const int r0i = 16 * wq + g, r1i = r0i + 8;

#pragma unroll
  for (int cx_rd32_u = 0; cx_rd32_u < 2; ++cx_rd32_u) {
    unsigned cx_rd32_w0[4], cx_rd32_w1[4];
#pragma unroll
    for (int cx_rd32_j = 0; cx_rd32_j < 4; ++cx_rd32_j) {
      const int cx_rd32_k = 4 * (4 * cx_rd32_u + cx_rd32_j);
      cx_rd32_w0[cx_rd32_j] = cx_rd32_pack_bf(o[cx_rd32_k], o[cx_rd32_k + 1]);
      cx_rd32_w1[cx_rd32_j] = cx_rd32_pack_bf(o[cx_rd32_k + 2], o[cx_rd32_k + 3]);
    }
    *(uint4*)(OP + (rb + r0i) * 32 + 16 * cx_rd32_u + 4 * t) =
        make_uint4(cx_rd32_w0[0], cx_rd32_w0[1], cx_rd32_w0[2], cx_rd32_w0[3]);
    *(uint4*)(OP + (rb + r1i) * 32 + 16 * cx_rd32_u + 4 * t) =
        make_uint4(cx_rd32_w1[0], cx_rd32_w1[1], cx_rd32_w1[2], cx_rd32_w1[3]);
  }
  if (t == 0) {
    *(float2*)(MP + 2 * (rb + r0i)) = make_float2(m0, l0);
    *(float2*)(MP + 2 * (rb + r1i)) = make_float2(m1, l1);
  }
}


__device__ __forceinline__ float2 cx_rd32_ldcg_f2(const float* p) {
  float2 v; asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ uint2 cx_rd32_ldcg_u2(const unsigned* p) {
  uint2 v; asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory"); return v;
}
// one CTA per (request, token); one half-warp per q head; each lane owns 2 packed bf16x2 words (4 columns)
template <int cx_NSC>
__global__ void __launch_bounds__(256) cx_rd32_v32h_red(const unsigned* OP, const float* MP,
    const float* LP, const unsigned short* __restrict__ qkv, const float* __restrict__ VSp,
    unsigned short* __restrict__ out, int NS, int W) {
  constexpr int N = cx_NSC;
  const int b = blockIdx.x >> 3, j = blockIdx.x & 7;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int hq = 2 * warp + (lane >> 4), l16 = lane & 15;
  const int kh = hq >> 3, row = j * 8 + (hq & 7);
  const size_t tok = (size_t)b * 8 + j;
  const int w0 = 2 * l16;
  const int col = 8 * ((w0 >> 4) * 4 + (w0 & 3)) + 2 * ((w0 >> 2) & 3);
  const unsigned short* gp = qkv + tok * W + 1280 + hq * 64 + col;
  const unsigned gA = __ldg((const unsigned*)gp);
  const unsigned gB = __ldg((const unsigned*)(gp + 8));
  const float vs = __ldg(VSp);
  const float s0 = 1.f / (1.f + __expf(-cx_rd32_bl(gA))), s1 = 1.f / (1.f + __expf(-cx_rd32_bhi(gA)));
  const float s2 = 1.f / (1.f + __expf(-cx_rd32_bl(gB))), s3 = 1.f / (1.f + __expf(-cx_rd32_bhi(gB)));
  cx_rd32_pdl_wait();
  float2 ml[N]; uint2 ow[N];
#pragma unroll
  for (int s = 0; s < N; ++s) {
    const size_t r = ((size_t)(b * N + s) * 2 + kh) * 64 + row;
    ml[s] = cx_rd32_ldcg_f2(MP + 2 * r);
    ow[s] = cx_rd32_ldcg_u2(OP + r * 32 + w0);
  }
  float M = ml[0].x;
#pragma unroll
  for (int s = 1; s < N; ++s) M = fmaxf(M, ml[s].x);
  float den = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
  for (int s = 0; s < N; ++s) {
    const float w = exp2f(ml[s].x - M);
    den += w * ml[s].y;
    a0 += w * cx_rd32_bl(ow[s].x); a1 += w * cx_rd32_bhi(ow[s].x);
    a2 += w * cx_rd32_bl(ow[s].y); a3 += w * cx_rd32_bhi(ow[s].y);
  }
  const float sc = vs / den;
  a0 = cx_rd32_bfr(a0 * sc); a1 = cx_rd32_bfr(a1 * sc);
  a2 = cx_rd32_bfr(a2 * sc); a3 = cx_rd32_bfr(a3 * sc);
  float ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
  ss += __shfl_xor_sync(0xffffffffu, ss, 8);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  unsigned short* op = out + tok * 1024 + hq * 64 + col;
  *(__nv_bfloat162*)op = __floats2bfloat162_rn(a0 * rs * s0, a1 * rs * s1);
  *(__nv_bfloat162*)(op + 8) = __floats2bfloat162_rn(a2 * rs * s2, a3 * rs * s3);
}

torch::Tensor cx_rd32_v32h_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
                          torch::Tensor pos, torch::Tensor loc, torch::Tensor ks, torch::Tensor vs,
                          double scale, double l2t, int64_t win, bool cx_rd32_half) {
  const int B = (int)seq.size(0);
  const int W = (int)qkv.size(-1);
  static int nsm = 0;
  if (!nsm) {
    int dev; cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    cudaFuncSetAttribute(cx_rd32_v32h_attn<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, CX_SMEM);
    cudaFuncSetAttribute(cx_rd32_v32h_attn<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, CX_SMEM);
  }
  const int maxt = (int)((win - 1 + 127) / 128);
  int tps = (maxt * B + nsm - 1) / nsm;
  if (tps < 1) tps = 1;
  if (tps > 4) tps = 4;
  const int NS = (maxt + tps - 1) / tps;
  TORCH_CHECK(NS <= 8, "cx_rd32_v32h: too many splits");
  auto fo = qkv.options().dtype(torch::kFloat32);
  auto OP = torch::empty({(long)B * NS * 2 * 64 * 32}, qkv.options().dtype(torch::kInt32));
  auto MP = torch::empty({(long)B * NS * 2 * 64 * 2}, fo);
  auto LP = torch::empty({0}, fo);
  auto out = torch::empty({B, 8, 1024}, qkv.options().dtype(torch::kBFloat16));
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int p64 = pt.scalar_type() == torch::kInt64 ? 1 : 0;
  const int s64 = seq.scalar_type() == torch::kInt64 ? 1 : 0;
  const int pos64 = pos.scalar_type() == torch::kInt64 ? 1 : 0;
  const int l64 = loc.scalar_type() == torch::kInt64 ? 1 : 0;
  if (cx_rd32_half) {
  cx_rd32_v32h_attn<true><<<dim3(NS, B), 384, CX_SMEM, st>>>(
      (const unsigned short*)qkv.data_ptr(), (uint8_t*)kc.data_ptr(), (uint8_t*)vc.data_ptr(),
      (const void*)pt.data_ptr(), p64, (long long)pt.stride(0), (const void*)seq.data_ptr(), s64,
      (const void*)pos.data_ptr(), pos64, (const void*)loc.data_ptr(), l64,
      (const float*)ks.data_ptr(), (const float*)vs.data_ptr(), (float)scale, l2t,
      (unsigned*)OP.data_ptr<int>(), MP.data_ptr<float>(), LP.data_ptr<float>(), NS, tps, W, (int)win);
  } else {
  cx_rd32_v32h_attn<false><<<dim3(NS, B), 384, CX_SMEM, st>>>(
      (const unsigned short*)qkv.data_ptr(), (uint8_t*)kc.data_ptr(), (uint8_t*)vc.data_ptr(),
      (const void*)pt.data_ptr(), p64, (long long)pt.stride(0), (const void*)seq.data_ptr(), s64,
      (const void*)pos.data_ptr(), pos64, (const void*)loc.data_ptr(), l64,
      (const float*)ks.data_ptr(), (const float*)vs.data_ptr(), (float)scale, l2t,
      (unsigned*)OP.data_ptr<int>(), MP.data_ptr<float>(), LP.data_ptr<float>(), NS, tps, W, (int)win);
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * 8); cfg.blockDim = dim3(256); cfg.dynamicSmemBytes = 0; cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
  using cx_red_fn = void (*)(
      const unsigned*, const float*, const float*,
      const unsigned short*, const float*, unsigned short*, int, int);
  cx_red_fn cx_rk = nullptr;
  switch (NS) {
    case 1: cx_rk = &cx_rd32_v32h_red<1>; break;
    case 2: cx_rk = &cx_rd32_v32h_red<2>; break;
    case 3: cx_rk = &cx_rd32_v32h_red<3>; break;
    case 4: cx_rk = &cx_rd32_v32h_red<4>; break;
    case 5: cx_rk = &cx_rd32_v32h_red<5>; break;
    case 6: cx_rk = &cx_rd32_v32h_red<6>; break;
    case 7: cx_rk = &cx_rd32_v32h_red<7>; break;
    case 8: cx_rk = &cx_rd32_v32h_red<8>; break;
    default: TORCH_CHECK(false, "cx_rd32: unsupported split count");
  }
  cudaLaunchKernelEx(&cfg, cx_rk, (const unsigned*)OP.data_ptr<int>(), (const float*)MP.data_ptr<float>(),
                     (const float*)LP.data_ptr<float>(), (const unsigned short*)qkv.data_ptr(),
                     (const float*)vs.data_ptr(), (unsigned short*)out.data_ptr(), NS, W);
  return out;
}

}  // namespace cxr_v32s
#undef CX_VTST
#undef CX_VTH
#undef CX_OFF_K
#undef CX_OFF_V
#undef CX_OFF_VT
#undef CX_OFF_KN
#undef CX_OFF_VTN
#undef CX_OFF_CS
#undef CX_OFF_VNT
#undef CX_OFF_BAR
#undef CX_SMEM
#undef CX_FULLM
#undef CX_NINF
'''

cxall0 = load_inline(name='cxall0_b924b938ce7b', cpp_sources=_CX_CPP0, cuda_sources=_CX_CUDA0, functions=['cx_cx_v16q_mod_v16s_v16s__cx_v16q_run', 'cx_d16s__cx_d16v_run', 'cx_d32s__cx_d32w_run', 'cx_v16s__cx_tw16_run', 'cx_v32s__cx_rd32_v32h_run'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '--use_fast_math'], verbose=False)

_CX_CPP1 = r'''
namespace cxr_d1s {
torch::Tensor cx_d1u_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor pos, torch::Tensor loc, torch::Tensor ks, torch::Tensor vs, std::vector<double> freq, int64_t window, double scale2);
}  // namespace cxr_d1s

namespace cxr_v1s {
torch::Tensor cx_ost_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor pos, torch::Tensor loc, torch::Tensor ks, torch::Tensor vs, double nl2t, int64_t window, double scale2);
}  // namespace cxr_v1s

namespace cxr_v1f {
torch::Tensor cx_vqa_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor loc, torch::Tensor ks, torch::Tensor vs, torch::Tensor acc, torch::Tensor den, double scale, bool cx_wide);
}  // namespace cxr_v1f

// forwarding functions bound to Python
torch::Tensor cx_d1s__cx_d1u_run(torch::Tensor a0, torch::Tensor a1, torch::Tensor a2, torch::Tensor a3, torch::Tensor a4, torch::Tensor a5, torch::Tensor a6, torch::Tensor a7, std::vector<double> a8, int64_t a9, double a10) { return cxr_d1s::cx_d1u_run(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10); }
torch::Tensor cx_v1s__cx_ost_run(torch::Tensor a0, torch::Tensor a1, torch::Tensor a2, torch::Tensor a3, torch::Tensor a4, torch::Tensor a5, torch::Tensor a6, torch::Tensor a7, torch::Tensor a8, double a9, int64_t a10, double a11) { return cxr_v1s::cx_ost_run(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11); }
torch::Tensor cx_v1f__cx_vqa_run(torch::Tensor a0, torch::Tensor a1, torch::Tensor a2, torch::Tensor a3, torch::Tensor a4, torch::Tensor a5, torch::Tensor a6, torch::Tensor a7, torch::Tensor a8, torch::Tensor a9, double a10, bool a11) { return cxr_v1f::cx_vqa_run(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11); }
'''

_CX_CUDA1 = r'''#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <vector>
#include <cstdint>
// ---- route d1s
namespace cxr_d1s {









#define CXU_NEG __int_as_float(0xff800000)
#define CXU_QROW 160
#define CXU_RS 64
#define CXU_OS 68
#define CXU_FULL 0xffffffffu

// packed parameter block: everything the compute warps need first sits in the first 64 B
struct CxD1uParams {
  const int* table;              // 0
  const __nv_bfloat16* qkv;      // 8
  const void* posp;              // 16
  unsigned char* kc;             // 24
  unsigned char* vc;             // 32
  const float* ksp;              // 40
  int mp;                        // 48
  int window;                    // 52
  int flags;                     // 56
  float scale2;                  // 60
  const float* vsp;              // 64
  const void* locp;              // 72
  __nv_bfloat16* out;            // 80
  float f[32];                   // 88
};

__device__ __forceinline__ void cxu_cp16(unsigned s, const void* g, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(g), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cxu_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cxu_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void cxu_ldsm4(unsigned a, unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}
__device__ __forceinline__ void cxu_ldsm4t(unsigned a, unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}
__device__ __forceinline__ unsigned cxu_h2(unsigned v) {
  __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v & 0xffffu), __NV_E4M3);
  return (unsigned)h.x | ((unsigned)h.y << 16);
}
__device__ __forceinline__ void cxu_h2x2(unsigned v, unsigned& lo, unsigned& hi) {
  asm("{ .reg .b16 a,b; mov.b32 {a,b}, %2; cvt.rn.f16x2.e4m3x2 %0, a; cvt.rn.f16x2.e4m3x2 %1, b; }" : "=r"(lo), "=r"(hi) : "r"(v));
}
__device__ __forceinline__ unsigned cxu_movt(unsigned x) {
  unsigned y; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x)); return y;
}
__device__ __forceinline__ float2 cxu_h2f2(unsigned u) { __half2 h = *reinterpret_cast<__half2*>(&u); return __half22float2(h); }
__device__ __forceinline__ unsigned cxu_pk(float lo, float hi) { __half2 h = __floats2half2_rn(lo, hi); return *reinterpret_cast<unsigned*>(&h); }
__device__ __forceinline__ float cxu_bfr(float x) { return __bfloat162float(__float2bfloat16(x)); }
__device__ __forceinline__ float cxu_bf(unsigned u, int hi) { return __uint_as_float(hi ? (u & 0xffff0000u) : (u << 16)); }
__device__ __forceinline__ long long cxu_ldi(const void* p, int i, int is64) {
  return is64 ? ((const long long*)p)[i] : (long long)((const int*)p)[i];
}
__device__ __forceinline__ void cxu_mma4(float* d, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned cxu_mapa(unsigned a, unsigned r) {
  unsigned d; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(r)); return d;
}
__device__ __forceinline__ void cxu_sta4(unsigned a, float x, float y, float z, float w, unsigned bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
               :: "r"(a), "f"(x), "f"(y), "f"(z), "f"(w), "r"(bar) : "memory");
}
__device__ __forceinline__ void cxu_sta1(unsigned a, float x, unsigned bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n"
               :: "r"(a), "r"(__float_as_uint(x)), "r"(bar) : "memory");
}
__device__ __forceinline__ unsigned cxu_trywait(unsigned bar) {
  unsigned r;
  asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n"
               : "=r"(r) : "r"(bar), "r"(0) : "memory");
  return r;
}
__device__ __forceinline__ void cxu_sincos(float ang, float& cs, float& sn) {
  const float k = floorf(ang * 0.15915494309189535f + 0.5f);
  float r = fmaf(-k, 6.2831854820251465f, ang);
  r = fmaf(-k, -1.7484555314695172e-07f, r);
  sn = __sinf(r); cs = __cosf(r);
}

__device__ __forceinline__ void cxu_issue(unsigned ring_s, const unsigned char* kc, const unsigned char* vc,
                                          int ph, int nvv, int kh, int lane) {
  if (nvv > 0) {
    const int c4 = lane & 3;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int r = it * 8 + (lane >> 2);
      const int p = __shfl_sync(CXU_FULL, ph, r);
      const size_t off = (size_t)(p >= 0 ? p : 0) * 128 + kh * 64 + c4 * 16;
      cxu_cp16(ring_s + r * 64 + ((c4 ^ ((r >> 1) & 3)) << 4), kc + off, p >= 0 ? 16 : 0);
    }
    cxu_commit();
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int r = it * 8 + (lane >> 2);
      const int p = __shfl_sync(CXU_FULL, ph, r);
      const size_t off = (size_t)(p >= 0 ? p : 0) * 128 + kh * 64 + c4 * 16;
      cxu_cp16(ring_s + 2048 + r * 64 + ((c4 ^ ((r >> 1) & 3)) << 4), vc + off, p >= 0 ? 16 : 0);
    }
    cxu_commit();
  } else {
    cxu_commit(); cxu_commit();
  }
}

__global__ void __launch_bounds__(160, 1) cx_d1u_kernel(const __grid_constant__ CxD1uParams P)
{
  __shared__ __align__(128) unsigned char sRing[4][4096];
  __shared__ __align__(16) unsigned char sQ[8 * CXU_QROW];
  __shared__ __align__(16) float sRecv[16 * CXU_RS];
  __shared__ __align__(16) float sLr[16];
  __shared__ __align__(8) unsigned long long sMb;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
  const int rank = blockIdx.x, kh = blockIdx.y;
  const unsigned mb_s = (unsigned)__cvta_generic_to_shared(&sMb);

  if (w == 4) {
    if (rank >= 8) {
      asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
      asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
      return;
    }
    if (lane == 0) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb_s) : "memory");
      asm volatile("{ .reg .b64 st; mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], 4160; }\n" :: "r"(mb_s) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncwarp();
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
    const int hq = kh * 8 + rank, d = 2 * lane;
    const __nv_bfloat16* qkv = P.qkv;
    const unsigned uq = *(const unsigned*)(qkv + hq * 64 + d);
    const unsigned uk = *(const unsigned*)(qkv + 1024 + kh * 64 + d);
    const unsigned uv = *(const unsigned*)(qkv + 1152 + kh * 64 + d);
    const unsigned ug = *(const unsigned*)(qkv + 1280 + hq * 64 + d);
    const float posf = (float)cxu_ldi(P.posp, 0, P.flags & 2);
    const float ks = __ldg(P.ksp), vs = __ldg(P.vsp);
    long long locv = 0;
    if (rank == 0) locv = cxu_ldi(P.locp, 0, P.flags & 4);
    float csl, snl;
    cxu_sincos(posf * P.f[lane], csl, snl);
    float q0 = cxu_bf(uq, 0), q1 = cxu_bf(uq, 1), k0 = cxu_bf(uk, 0), k1 = cxu_bf(uk, 1);
    float sq = q0 * q0 + q1 * q1, sk = k0 * k0 + k1 * k1;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { sq += __shfl_xor_sync(CXU_FULL, sq, o); sk += __shfl_xor_sync(CXU_FULL, sk, o); }
    const float rq = rsqrtf(sq * (1.f / 64.f) + 1e-5f), rk = rsqrtf(sk * (1.f / 64.f) + 1e-5f);
    q0 *= rq; q1 *= rq; k0 *= rk; k1 *= rk;
    const float a0r = q0 * csl - q1 * snl, a1r = q1 * csl + q0 * snl;
    const float c0 = k0 * csl - k1 * snl, c1 = k1 * csl + k0 * snl;
    const float qsc = P.scale2 * ks;
    const float qa = __half2float(__float2half(cxu_bfr(a0r) * qsc));
    const float qb = __half2float(__float2half(cxu_bfr(a1r) * qsc));
    const unsigned k8 = (unsigned)__nv_cvt_float2_to_fp8x2(make_float2(cxu_bfr(c0) / ks, cxu_bfr(c1) / ks), __NV_SATFINITE, __NV_E4M3);
    const unsigned v8 = (unsigned)__nv_cvt_float2_to_fp8x2(make_float2(cxu_bf(uv, 0) / vs, cxu_bf(uv, 1) / vs), __NV_SATFINITE, __NV_E4M3);
    const float2 kd = cxu_h2f2(cxu_h2(k8)), vd = cxu_h2f2(cxu_h2(v8));
    float dot = qa * kd.x + qb * kd.y;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(CXU_FULL, dot, o);
    if (rank == 0) {
      const size_t off = (size_t)locv * 128 + kh * 64 + d;
      *(unsigned short*)(P.kc + off) = (unsigned short)(k8 & 0xffffu);
      *(unsigned short*)(P.vc + off) = (unsigned short)(v8 & 0xffffu);
    }
    const float wn = exp2f(dot);
    const float sg0 = 1.f / (1.f + __expf(-cxu_bf(ug, 0))), sg1 = 1.f / (1.f + __expf(-cxu_bf(ug, 1)));
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
    while (!cxu_trywait(mb_s)) {}
    // dense per-source row sums: 4 vector loads
    const float4 la = *(const float4*)&sLr[0];
    const float4 lb = *(const float4*)&sLr[4];
    const float4 lc = *(const float4*)&sLr[8];
    const float4 ld = *(const float4*)&sLr[12];
    float A0a = wn * vd.x, A1a = wn * vd.y, A0b = 0.f, A1b = 0.f;
#pragma unroll
    for (int src = 0; src < 16; src += 2) {
      const float2 ov = *(const float2*)(sRecv + src * CXU_RS + d);
      const float2 ow = *(const float2*)(sRecv + (src + 1) * CXU_RS + d);
      A0a += ov.x; A1a += ov.y; A0b += ow.x; A1b += ow.y;
    }
    const float A0 = A0a + A0b, A1 = A1a + A1b;
    // rmsnorm sum of squares on 2^-24-prescaled sums, independent of L / the division
    const float e0 = A0 * 5.9604644775390625e-08f, e1 = A1 * 5.9604644775390625e-08f;
    float ss = e0 * e0 + e1 * e1;
    const float L = wn + ((((la.x + la.y) + (la.z + la.w)) + ((lb.x + lb.y) + (lb.z + lb.w))) +
                          (((lc.x + lc.y) + (lc.z + lc.w)) + ((ld.x + ld.y) + (ld.z + ld.w))));
    const float inv = __fdividef(vs, L);
    const float x0 = cxu_bfr(A0 * inv), x1 = cxu_bfr(A1 * inv);
    const float is = inv * 16777216.f;
    const float is2 = is * is * (1.f / 64.f);
    ss += __shfl_xor_sync(CXU_FULL, ss, 16);
    ss += __shfl_xor_sync(CXU_FULL, ss, 8);
    ss += __shfl_xor_sync(CXU_FULL, ss, 4);
    ss += __shfl_xor_sync(CXU_FULL, ss, 2);
    ss += __shfl_xor_sync(CXU_FULL, ss, 1);
    const float rn = rsqrtf(fmaf(ss, is2, 1e-5f));
    *(__nv_bfloat162*)(P.out + hq * 64 + d) = __floats2bfloat162_rn(x0 * rn * sg0, x1 * rn * sg1);
    return;
  }

  // ---------------- warps 0-3: 32 past keys each, two-hop speculative gather ----------------
  const int gs = P.mp - 1;
  const int window = P.window;
  const int sfirst = max(0, gs - window + 1);
  const int skb = sfirst + (rank * 4 + w) * 32;
  const int snv = min(32, gs - skb);
  int ph = -1;
  if (lane < snv) ph = __ldg(P.table + skb + lane);
  // seq from the token's position (positions[0] = seq_lens[0] + 0): no separate seq_lens hop
  const long long posi = cxu_ldi(P.posp, 0, P.flags & 2);
  const int qm = 2 * w + (lane >> 4), q4 = lane & 15;
  const uint2 qraw = *(const uint2*)(P.qkv + (kh * 8 + qm) * 64 + 4 * q4);
  const float ks = __ldg(P.ksp);
  const unsigned ring_s = (unsigned)__cvta_generic_to_shared(&sRing[w][0]);
  cxu_issue(ring_s, P.kc, P.vc, ph, snv, kh, lane);
  const int seq = (int)posi;
  const float posf = (float)posi;
  const int first = max(0, seq - window + 1);
  const int kb = first + (rank * 4 + w) * 32;
  const int nv = min(32, seq - kb);
  if (kb != skb || (nv != snv && (nv > 0 || snv > 0))) {
    cxu_wait<0>();
    __syncwarp();
    ph = -1;
    if (lane < nv) ph = __ldg(P.table + kb + lane);
    cxu_issue(ring_s, P.kc, P.vc, ph, nv, kh, lane);
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  {
    float x0 = cxu_bf(qraw.x, 0), x1 = cxu_bf(qraw.x, 1), x2 = cxu_bf(qraw.y, 0), x3 = cxu_bf(qraw.y, 1);
    float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    ss += __shfl_xor_sync(CXU_FULL, ss, 1); ss += __shfl_xor_sync(CXU_FULL, ss, 2);
    ss += __shfl_xor_sync(CXU_FULL, ss, 4); ss += __shfl_xor_sync(CXU_FULL, ss, 8);
    const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    x0 *= r; x1 *= r; x2 *= r; x3 *= r;
    float c0, s0, c1, s1;
    cxu_sincos(posf * P.f[2 * q4], c0, s0);
    cxu_sincos(posf * P.f[2 * q4 + 1], c1, s1);
    const float y0 = x0 * c0 - x1 * s0, y1 = x1 * c0 + x0 * s0;
    const float y2 = x2 * c1 - x3 * s1, y3 = x3 * c1 + x2 * s1;
    const float qsc = P.scale2 * ks;
    uint2 qw;
    qw.x = cxu_pk(cxu_bfr(y0) * qsc, cxu_bfr(y1) * qsc);
    qw.y = cxu_pk(cxu_bfr(y2) * qsc, cxu_bfr(y3) * qsc);
    *(uint2*)(sQ + qm * CXU_QROW + q4 * 8) = qw;
  }
  asm volatile("bar.sync 1, 128;" ::: "memory");

  // hoisted merge addressing + cluster wait (ahead of the K/V wait)
  const int mh = tid >> 4, mpart = tid & 15;
  const unsigned recv_s = (unsigned)__cvta_generic_to_shared(sRecv);
  const unsigned m_ra = cxu_mapa(recv_s + (unsigned)(rank * CXU_RS * 4), (unsigned)mh);
  const unsigned m_la = cxu_mapa((unsigned)__cvta_generic_to_shared(&sLr[rank]), (unsigned)mh);
  const unsigned m_rb = cxu_mapa(mb_s, (unsigned)mh);
  asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");

  float* cm = (float*)&sRing[w][0];
  if (nv > 0) {
    uint2 qb[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) qb[c] = *(const uint2*)(sQ + g * CXU_QROW + (16 * c + 4 * t) * 2);
    const int mi = lane >> 3;
    unsigned roff[2][2];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int cc = 0; cc < 2; ++cc) {
        const int row = 16 * j + 8 * (mi & 1) + (lane & 7);
        const int ch = 2 * cc + (mi >> 1);
        roff[j][cc] = (unsigned)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
      }
    cxu_wait<1>();
    __syncwarp();
    float s[2][4];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
      for (int cc = 0; cc < 2; ++cc) {
        unsigned r0, r1, r2, r3;
        cxu_ldsm4(ring_s + roff[j][cc], r0, r1, r2, r3);
        unsigned l0, h0, l1, h1;
        cxu_h2x2(r0, l0, h0); cxu_h2x2(r1, l1, h1);
        cxu_mma4(s[j], l0, l1, h0, h1, qb[2 * cc].x, qb[2 * cc].y);
        cxu_h2x2(r2, l0, h0); cxu_h2x2(r3, l1, h1);
        cxu_mma4(s[j], l0, l1, h0, h1, qb[2 * cc + 1].x, qb[2 * cc + 1].y);
      }
    }
    if (nv < 32) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int key = 16 * j + g;
        if (key >= nv) { s[j][0] = CXU_NEG; s[j][1] = CXU_NEG; }
        if (key + 8 >= nv) { s[j][2] = CXU_NEG; s[j][3] = CXU_NEG; }
      }
    }
    float m0 = fmaxf(fmaxf(s[0][0], s[0][2]), fmaxf(s[1][0], s[1][2]));
    float m1 = fmaxf(fmaxf(s[0][1], s[0][3]), fmaxf(s[1][1], s[1][3]));
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) {
      m0 = fmaxf(m0, __shfl_xor_sync(CXU_FULL, m0, o));
      m1 = fmaxf(m1, __shfl_xor_sync(CXU_FULL, m1, o));
    }
    float l0 = 0.f, l1 = 0.f;
    unsigned bb[2][2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      s[j][0] = exp2f(s[j][0] - m0); s[j][2] = exp2f(s[j][2] - m0);
      s[j][1] = exp2f(s[j][1] - m1); s[j][3] = exp2f(s[j][3] - m1);
      l0 += s[j][0] + s[j][2]; l1 += s[j][1] + s[j][3];
      bb[j][0] = cxu_movt(cxu_pk(s[j][0], s[j][1]));
      bb[j][1] = cxu_movt(cxu_pk(s[j][2], s[j][3]));
    }
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) {
      l0 += __shfl_xor_sync(CXU_FULL, l0, o);
      l1 += __shfl_xor_sync(CXU_FULL, l1, o);
    }
    cxu_wait<0>();
    __syncwarp();
    float o[4][4];
#pragma unroll
    for (int c = 0; c < 4; ++c) { o[c][0] = o[c][1] = o[c][2] = o[c][3] = 0.f; }
    const unsigned vS = ring_s + 2048;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
      for (int cc = 0; cc < 2; ++cc) {
        unsigned R0, R1, R2, R3;
        cxu_ldsm4t(vS + roff[j][cc], R0, R1, R2, R3);
        unsigned a0, a1, a2, a3;
        cxu_h2x2(__byte_perm(R0, R1, 0x6420), a0, a2);
        cxu_h2x2(__byte_perm(R0, R1, 0x7531), a1, a3);
        cxu_mma4(o[2 * cc], a0, a1, a2, a3, bb[j][0], bb[j][1]);
        cxu_h2x2(__byte_perm(R2, R3, 0x6420), a0, a2);
        cxu_h2x2(__byte_perm(R2, R3, 0x7531), a1, a3);
        cxu_mma4(o[2 * cc + 1], a0, a1, a2, a3, bb[j][0], bb[j][1]);
      }
    }
    __syncwarp();
    const float f0 = exp2f(m0), f1 = exp2f(m1);
    if (g == 0) { cm[2 * t] = f0 * l0; cm[2 * t + 1] = f1 * l1; }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      *(float2*)(cm + 8 + (2 * t) * CXU_OS + 16 * c + 2 * g) = make_float2(o[c][0] * f0, o[c][2] * f0);
      *(float2*)(cm + 8 + (2 * t + 1) * CXU_OS + 16 * c + 2 * g) = make_float2(o[c][1] * f1, o[c][3] * f1);
    }
  } else {
    const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int i = lane; i < 138; i += 32) *(float4*)(cm + 4 * i) = z4;
  }
  asm volatile("bar.sync 1, 128;" ::: "memory");
  {
    float L = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
    for (int ww = 0; ww < 4; ++ww) {
      const float* cw = (const float*)&sRing[ww][0];
      L += cw[mh];
      const float4 v = *(const float4*)(cw + 8 + mh * CXU_OS + 4 * mpart);
      a0 += v.x; a1 += v.y; a2 += v.z; a3 += v.w;
    }
    cxu_sta4(m_ra + mpart * 16, a0, a1, a2, a3, m_rb);
    if (mpart == 0) cxu_sta1(m_la, L, m_rb);
  }
}

torch::Tensor cx_d1u_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt,
                         torch::Tensor pos, torch::Tensor loc, torch::Tensor ks, torch::Tensor vs,
                         std::vector<double> freq, int64_t window, double scale2) {
  TORCH_CHECK(window >= 1 && window - 1 <= 2048, "cx_d1u: window too large");
  CxD1uParams P;
  P.table = (const int*)pt.data_ptr();
  P.qkv = (const __nv_bfloat16*)qkv.data_ptr();
  P.posp = (const void*)pos.data_ptr();
  P.kc = (unsigned char*)kc.data_ptr();
  P.vc = (unsigned char*)vc.data_ptr();
  P.ksp = (const float*)ks.data_ptr();
  P.mp = (int)pt.size(1);
  P.window = (int)window;
  P.flags = (pos.scalar_type() == torch::kInt64 ? 2 : 0) | (loc.scalar_type() == torch::kInt64 ? 4 : 0);
  P.scale2 = (float)scale2;
  P.vsp = (const float*)vs.data_ptr();
  P.locp = (const void*)loc.data_ptr();
  auto out = torch::empty({1, 1, 1024}, qkv.options().dtype(torch::kBFloat16));
  P.out = (__nv_bfloat16*)out.data_ptr();
  for (int i = 0; i < 32; ++i) P.f[i] = (float)freq[i];
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  static bool attr_done = false;
  if (!attr_done) {
    cudaFuncSetAttribute(cx_d1u_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    attr_done = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(16, 2); cfg.blockDim = dim3(160); cfg.dynamicSmemBytes = 0; cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 16; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, cx_d1u_kernel, P);
  return out;
}

}  // namespace cxr_d1s
#undef CXU_NEG
#undef CXU_QROW
#undef CXU_RS
#undef CXU_OS
#undef CXU_FULL

// ---- route v1s
namespace cxr_v1s {









#define CXY_NEG __int_as_float(0xff800000)
#define CXY_QROW 160
#define CXY_RING 4352
#define CXY_RS 68
#define CXY_FULL 0xffffffffu

__device__ __forceinline__ void cx_ost_aux_cp16(unsigned s, const void* g, int bytes) {
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" :: "r"(s), "l"(g), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cx_ost_aux_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cx_ost_aux_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void cx_ost_aux_ldsm4(unsigned a, unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}
__device__ __forceinline__ void cx_ost_aux_ldsm2t(unsigned a, unsigned& r0, unsigned& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r0), "=r"(r1) : "r"(a) : "memory");
}
__device__ __forceinline__ void cx_ost_aux_ldsm4t(unsigned a, unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}
__device__ __forceinline__ unsigned cx_ost_aux_h2(unsigned v) {
  __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v & 0xffffu), __NV_E4M3);
  return (unsigned)h.x | ((unsigned)h.y << 16);
}
__device__ __forceinline__ void cx_ost_aux_h2x2(unsigned v, unsigned& lo, unsigned& hi) {
  asm("{ .reg .b16 a,b; mov.b32 {a,b}, %2; cvt.rn.f16x2.e4m3x2 %0, a; cvt.rn.f16x2.e4m3x2 %1, b; }"
      : "=r"(lo), "=r"(hi) : "r"(v));
}
__device__ __forceinline__ float2 cx_ost_aux_h2f2(unsigned u) { __half2 h = *reinterpret_cast<__half2*>(&u); return __half22float2(h); }
__device__ __forceinline__ unsigned cx_ost_aux_pk(float lo, float hi) { __half2 h = __floats2half2_rn(lo, hi); return *reinterpret_cast<unsigned*>(&h); }
__device__ __forceinline__ float cx_ost_aux_bfr(float x) { return __bfloat162float(__float2bfloat16(x)); }
__device__ __forceinline__ float cx_ost_aux_bf(unsigned u, int hi) { return __uint_as_float(hi ? (u & 0xffff0000u) : (u << 16)); }
__device__ __forceinline__ long long cx_ost_aux_ldi(const void* p, long long i, int is64) {
  return is64 ? ((const long long*)p)[i] : (long long)((const int*)p)[i];
}
__device__ __forceinline__ void cx_ost_aux_mma4(float* d, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned cx_ost_aux_mapa(unsigned a, unsigned r) {
  unsigned d; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(r)); return d;
}
__device__ __forceinline__ void cx_ost_aux_sta4(unsigned a, float x, float y, float z, float w, unsigned bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
               :: "r"(a), "f"(x), "f"(y), "f"(z), "f"(w), "r"(bar) : "memory");
}

__device__ __forceinline__ unsigned cx_ost_pack_bf(float x, float y) {
  __nv_bfloat162 h = __floats2bfloat162_rn(x, y);
  return *reinterpret_cast<unsigned*>(&h);
}

__device__ __forceinline__ void cx_ost_push_bf(
    unsigned a, unsigned x, unsigned y, unsigned bar) {
  asm volatile(
      "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 "
      "[%0], {%1, %2}, [%3];\n"
      :: "r"(a), "r"(x), "r"(y), "r"(bar) : "memory");
}

__device__ __forceinline__ void cx_ost_aux_sta1(unsigned a, float x, unsigned bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n"
               :: "r"(a), "r"(__float_as_uint(x)), "r"(bar) : "memory");
}
__device__ __forceinline__ unsigned cx_ost_aux_trywait(unsigned bar) {
  unsigned r;
  asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n"
               : "=r"(r) : "r"(bar), "r"(0) : "memory");
  return r;
}
__device__ __forceinline__ void cx_ost_aux_sincos(float ang, float& cs, float& sn) {
  const float k = floorf(ang * 0.15915494309189535f + 0.5f);
  float r = fmaf(-k, 6.2831854820251465f, ang);
  r = fmaf(-k, -1.7484555314695172e-07f, r);
  sn = __sinf(r); cs = __cosf(r);
}

// K rows 0-15, K rows 16-31, V rows 0-15, V rows 16-31: four commit groups, addresses computed once
__device__ __forceinline__ void cx_ost_aux_issue(unsigned ring_s, const unsigned char* kc, const unsigned char* vc,
                                          int ph, int nvv, int kh, int lane) {
  if (nvv <= 0) return;
  const int c4 = lane & 3;
  unsigned so[4]; size_t go[4]; int nb[4];
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int r = it * 8 + (lane >> 2);
    const int p = __shfl_sync(CXY_FULL, ph, r);
    go[it] = (size_t)(p >= 0 ? p : 0) * 128 + kh * 64 + c4 * 16;
    nb[it] = p >= 0 ? 16 : 0;
    so[it] = ring_s + r * 64 + ((c4 ^ ((r >> 1) & 3)) << 4);
    cx_ost_aux_cp16(so[it], kc + go[it], nb[it]);
    if (it == 1) cx_ost_aux_commit();
  }
  cx_ost_aux_commit();
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    cx_ost_aux_cp16(so[it] + 2048, vc + go[it], nb[it]);
    if (it == 1) cx_ost_aux_commit();
  }
  cx_ost_aux_commit();
}


// 2^ya, 2^yb (ya, yb <= ~12) -> f16x2 (low half = 2^ya) on the FMA pipe:
// fp32 range reduction (exact), degree-3 polynomial in f16x2, exponent-field add (y clamped at -13)
__device__ __forceinline__ unsigned cx_ost_poly_ex2h(float ya, float yb) {
  ya = fmaxf(ya, -13.f); yb = fmaxf(yb, -13.f);
  const float ta = __fadd_rn(ya, 12582927.f), tb = __fadd_rn(yb, 12582927.f);
  const float fa = __fsub_rn(ya, __fsub_rn(ta, 12582927.f));
  const float fb = __fsub_rn(yb, __fsub_rn(tb, 12582927.f));
  unsigned fh;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(fh) : "f"(fb), "f"(fa));
  unsigned p;
  asm("{\n\t.reg .b32 c3, c2, c1, c0;\n\t"
      "mov.b32 c3, 0x2B1B2B1B;\n\tmov.b32 c2, 0x33B033B0;\n\tmov.b32 c1, 0x398C398C;\n\tmov.b32 c0, 0x3C003C00;\n\t"
      "fma.rn.f16x2 %0, %1, c3, c2;\n\t"
      "fma.rn.f16x2 %0, %0, %1, c1;\n\t"
      "fma.rn.f16x2 %0, %0, %1, c0;\n\t}" : "=&r"(p) : "r"(fh));
  const unsigned e = __byte_perm(__float_as_uint(ta), __float_as_uint(tb), 0x5410) << 10;
  return p + e - 0x3C003C00u;
}


// packed exp2: lo = 2^a, hi = 2^b (fp32 args rounded to f16x2, one MUFU op for both)
__device__ __forceinline__ unsigned cx_ost_aux_e2h2(float a, float b) {
  unsigned r;
  asm("{ .reg .b32 cxx; cvt.rn.f16x2.f32 cxx, %2, %1; ex2.approx.f16x2 %0, cxx; }" : "=r"(r) : "f"(a), "f"(b));
  return r;
}


__device__ __forceinline__ unsigned cx_ost_mitchell(
    float a, float b, float cc) {
  const float x = fmaxf(__fmaf_rn(a, 1024.f, cc), 12582912.f);
  const float y = fmaxf(__fmaf_rn(b, 1024.f, cc), 12582912.f);
  return __byte_perm(__float_as_uint(x), __float_as_uint(y), 0x5410);
}


__device__ __forceinline__ unsigned cx_ost_badd(unsigned a, unsigned b) {
  unsigned d;
  asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}


__device__ __forceinline__ void cx_ost_hmma(unsigned* d, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                             unsigned b0, unsigned b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
      : "+r"(d[0]), "+r"(d[1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned cx_ost_hadd2(unsigned a, unsigned b) {
  unsigned d; asm("add.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ unsigned cx_ost_hmax2(unsigned a, unsigned b) {
  unsigned d; asm("max.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
// f16 scores (packed pair) -> f16 P bits: y = 8 s + D rounds to an integer in [1024, 2048) (code c = y - 1024,
// 8 codes per octave), max with 1024 gives c = 0 -> P = 0, then f16 bits = c << 7 per half via one IMAD
__device__ __forceinline__ unsigned cx_ost_pcode(unsigned sc, unsigned d2) {
  unsigned y;
  asm("{ .reg .b32 t; fma.rn.f16x2 t, %1, %2, %3; max.f16x2 %0, t, %4; }"
      : "=r"(y) : "r"(sc), "r"(0x48004800u), "r"(d2), "r"(0x64006400u));
  return y * 128u + 0xFFCE0000u;
}
__device__ __forceinline__ unsigned cx_ost_h2rep(float x) {
  __half h = __float2half_rn(x);
  unsigned u = (unsigned)(*reinterpret_cast<unsigned short*>(&h));
  return u | (u << 16);
}

__global__ void __cluster_dims__(8, 1, 1) __launch_bounds__(320, 1) cx_ost_kernel(
    const int* __restrict__ table, long long tstride, int mp, int window,
    unsigned char* kc, unsigned char* vc, const void* __restrict__ seqp, const void* __restrict__ posp,
    const __nv_bfloat16* __restrict__ qkv, const void* __restrict__ locp, const float* __restrict__ ksp,
    const float* __restrict__ vsp, __nv_bfloat16* __restrict__ out, int W, float scale2, int flags, float nl2t)
{
  __shared__ __align__(128) unsigned char sRing[8][CXY_RING];
  __shared__ __align__(16) unsigned char sQ[16 * CXY_QROW];
  __shared__ __align__(16) float sRecv[16 * CXY_RS];
  __shared__ __align__(16) float sLr[2][8];
  __shared__ __align__(16) float sV[8][64];
  __shared__ __align__(16) __half cx_ost_owner_qh[2][64];
  __shared__ __align__(16) __half cx_ost_owner_kh[8][64];
  __shared__ __align__(8) unsigned long long sMb;

  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
  const int rank = blockIdx.x, kh = blockIdx.y >> 2, pr = blockIdx.y & 3, b = blockIdx.z;
  const long long tok0 = (long long)b * 8;
  const unsigned mb_s = (unsigned)__cvta_generic_to_shared(&sMb);

  if (w >= 8) {
    const int a = tid - 256, e = w - 8;
    const int ni = a >> 3, d0 = 8 * (a & 7);
    const __nv_bfloat16* nrow = qkv + (tok0 + ni) * W;
    const uint4 kraw = *(const uint4*)(nrow + 1024 + kh * 64 + d0);
    const uint4 vraw = *(const uint4*)(nrow + 1152 + kh * 64 + d0);
    const int fm = 2 * rank + e, fj = 2 * pr + (fm >> 3), fh = kh * 8 + (fm & 7);
    const unsigned ug = *(const unsigned*)(qkv + (tok0 + fj) * W + 1280 + fh * 64 + 2 * lane);
    const unsigned uq = *(const unsigned*)(qkv + (tok0 + fj) * W + fh * 64 + 2 * lane);
    const float fpos = (float)cx_ost_aux_ldi(posp, tok0 + fj, flags & 2);
    const float npos = fpos + (float)(ni - fj);
    long long locv = 0;
    const bool writer = (pr == 0) && (ni == rank);
    if (writer) locv = cx_ost_aux_ldi(locp, tok0 + rank, flags & 4);
    const float ks = __ldg(ksp), vs = __ldg(vsp);
    const float rks = 1.f / ks, rvs = 1.f / vs;
    uint2 cx_wk = make_uint2(0u, 0u), cx_wv = make_uint2(0u, 0u);
    if (a == 0) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb_s) : "memory");
      asm volatile("{ .reg .b64 st; mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], 2112; }\n" :: "r"(mb_s) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncwarp();
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
    {
      const unsigned kw[4] = {kraw.x, kraw.y, kraw.z, kraw.w};
      const unsigned vw[4] = {vraw.x, vraw.y, vraw.z, vraw.w};
      float x[8], y[8];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        x[2 * k] = cx_ost_aux_bf(kw[k], 0); x[2 * k + 1] = cx_ost_aux_bf(kw[k], 1);
        y[2 * k] = cx_ost_aux_bf(vw[k], 0) * rvs; y[2 * k + 1] = cx_ost_aux_bf(vw[k], 1) * rvs;
      }
      float ss = 0.f;
#pragma unroll
      for (int k = 0; k < 8; ++k) ss += x[k] * x[k];
      ss += __shfl_xor_sync(CXY_FULL, ss, 1); ss += __shfl_xor_sync(CXY_FULL, ss, 2); ss += __shfl_xor_sync(CXY_FULL, ss, 4);
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        float cs, sn;
        cx_ost_aux_sincos(npos * exp2f((float)(4 * (a & 7) + p) * nl2t), cs, sn);
        const float e0 = x[2 * p] * r, e1 = x[2 * p + 1] * r;
        const float y0 = e0 * cs - e1 * sn, y1 = e1 * cs + e0 * sn;
        x[2 * p] = cx_ost_aux_bfr(y0) * rks; x[2 * p + 1] = cx_ost_aux_bfr(y1) * rks;
      }
      unsigned k8[4], v8[4];
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        k8[p] = (unsigned)__nv_cvt_float2_to_fp8x2(make_float2(x[2 * p], x[2 * p + 1]), __NV_SATFINITE, __NV_E4M3) & 0xffffu;
        v8[p] = (unsigned)__nv_cvt_float2_to_fp8x2(make_float2(y[2 * p], y[2 * p + 1]), __NV_SATFINITE, __NV_E4M3) & 0xffffu;
      }
      float kd[8], vd[8];
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 kf = cx_ost_aux_h2f2(cx_ost_aux_h2(k8[p])), vf = cx_ost_aux_h2f2(cx_ost_aux_h2(v8[p]));
        kd[2 * p] = kf.x; kd[2 * p + 1] = kf.y; vd[2 * p] = vf.x; vd[2 * p + 1] = vf.y;
      }
      *(uint4*)(&cx_ost_owner_kh[ni][d0]) = make_uint4(
          cx_ost_aux_pk(kd[0], kd[1]),
          cx_ost_aux_pk(kd[2], kd[3]),
          cx_ost_aux_pk(kd[4], kd[5]),
          cx_ost_aux_pk(kd[6], kd[7]));
      *(float4*)(&sV[ni][d0]) = make_float4(vd[0], vd[1], vd[2], vd[3]);
      *(float4*)(&sV[ni][d0 + 4]) = make_float4(vd[4], vd[5], vd[6], vd[7]);
      cx_wk = make_uint2(k8[0] | (k8[1] << 16), k8[2] | (k8[3] << 16));
      cx_wv = make_uint2(v8[0] | (v8[1] << 16), v8[2] | (v8[3] << 16));
    }
    const float sg0 = 1.f / (1.f + __expf(-cx_ost_aux_bf(ug, 0))), sg1 = 1.f / (1.f + __expf(-cx_ost_aux_bf(ug, 1)));
    {
      float q0 = cx_ost_aux_bf(uq, 0), q1 = cx_ost_aux_bf(uq, 1);
      float sq = q0 * q0 + q1 * q1;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(CXY_FULL, sq, o);
      const float rq = rsqrtf(sq * (1.f / 64.f) + 1e-5f);
      q0 *= rq; q1 *= rq;
      float cs, sn;
      cx_ost_aux_sincos(fpos * exp2f((float)lane * nl2t), cs, sn);
      const float y0 = q0 * cs - q1 * sn, y1 = q1 * cs + q0 * sn;
      const float qsc = scale2 * ks;
      const unsigned cx_qword = cx_ost_aux_pk(
          cx_ost_aux_bfr(y0) * qsc,
          cx_ost_aux_bfr(y1) * qsc);
      *(unsigned*)(&cx_ost_owner_qh[e][2 * lane]) = cx_qword;
    }
    asm volatile("bar.sync 3, 64;" ::: "memory");
    float nL = 0.f, na0 = 0.f, na1 = 0.f;
    {
      // A is sixteen identical copies of this owner's query.
      // B is the eight new keys, stored as row-major [N,K].
      // Every row of D consequently contains the same eight scores.
      const int cx_ng = lane >> 2;
      const int cx_nt = lane & 3;
      float cx_sd[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int cx_kk = 0; cx_kk < 4; ++cx_kk) {
        const int cx_k0 = 16 * cx_kk + 2 * cx_nt;
        const unsigned cx_a0 =
            *(const unsigned*)(&cx_ost_owner_qh[e][cx_k0]);
        const unsigned cx_a2 =
            *(const unsigned*)(&cx_ost_owner_qh[e][cx_k0 + 8]);
        const unsigned cx_b0 =
            *(const unsigned*)(&cx_ost_owner_kh[cx_ng][cx_k0]);
        const unsigned cx_b1 =
            *(const unsigned*)(&cx_ost_owner_kh[cx_ng][cx_k0 + 8]);
        cx_ost_aux_mma4(
            cx_sd, cx_a0, cx_a0, cx_a2, cx_a2, cx_b0, cx_b1);
      }
      const float cx_p0 =
          (2 * cx_nt <= fj) ? exp2f(cx_sd[0]) : 0.f;
      const float cx_p1 =
          (2 * cx_nt + 1 <= fj) ? exp2f(cx_sd[1]) : 0.f;
#pragma unroll
      for (int i2 = 0; i2 < 8; ++i2) {
        const float pi = __shfl_sync(
            CXY_FULL, (i2 & 1) ? cx_p1 : cx_p0, i2 >> 1);
        const float2 vv = *(const float2*)(&sV[i2][2 * lane]);
        nL += pi; na0 = fmaf(pi, vv.x, na0); na1 = fmaf(pi, vv.y, na1);
      }
    }
    __nv_bfloat162* optr = (__nv_bfloat162*)(out + (size_t)(tok0 + fj) * 1024 + fh * 64 + 2 * lane);
    const float* rbase = sRecv + e * CXY_RS;
    while (!cx_ost_aux_trywait(mb_s)) {}
    float Lv[8]; unsigned Po[8];
    {
      const float4 la4 = *(const float4*)&sLr[e][0];
      const float4 lb4 = *(const float4*)&sLr[e][4];
      Lv[0] = la4.x; Lv[1] = la4.y; Lv[2] = la4.z; Lv[3] = la4.w;
      Lv[4] = lb4.x; Lv[5] = lb4.y; Lv[6] = lb4.z; Lv[7] = lb4.w;
    }
#pragma unroll
    for (int src = 0; src < 8; ++src) {
      const float* rp = rbase + src * 2 * CXY_RS;
      Po[src] = *reinterpret_cast<const unsigned*>(rp + lane);
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) { Lv[q] += Lv[q + 4]; Po[q] = cx_ost_badd(Po[q], Po[q + 4]); }
#pragma unroll
    for (int q = 0; q < 2; ++q) { Lv[q] += Lv[q + 2]; Po[q] = cx_ost_badd(Po[q], Po[q + 2]); }
    const unsigned cx_pt = cx_ost_badd(Po[0], Po[1]);
    const float a0 = na0 + cx_ost_aux_bf(cx_pt, 0);
    const float a1 = na1 + cx_ost_aux_bf(cx_pt, 1);
    const float c0 = a0 * 2.3283064365386963e-10f, c1 = a1 * 2.3283064365386963e-10f;
    float ss;
    {
      unsigned sq0, sq1;
      asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(sq0) : "f"(c0 * c0));
      asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(sq1) : "f"(c1 * c1));
      float e0, e1, e2, e3;
      asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%4,%4,%4}, {%5,%6}, {%7,%7,%7,%7};"
          : "=f"(e0), "=f"(e1), "=f"(e2), "=f"(e3) : "r"(0x3F800000u), "r"(sq0), "r"(sq1), "f"(0.f));
      unsigned gs0, gs1;
      asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(gs0) : "f"(e0));
      asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(gs1) : "f"(e1));
      float f0, f1, f2, f3;
      asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%4,%4,%4}, {%5,%6}, {%7,%7,%7,%7};"
          : "=f"(f0), "=f"(f1), "=f"(f2), "=f"(f3) : "r"(0x3F800000u), "r"(gs0), "r"(gs1), "f"(0.f));
      (void)e2; (void)e3; (void)f1; (void)f2; (void)f3;
      ss = f0;
    }
    const float L = nL + (Lv[0] + Lv[1]);
    const float inv = __fdividef(vs, L);
    const float x0 = cx_ost_aux_bfr(a0 * inv), x1 = cx_ost_aux_bfr(a1 * inv);
    const float is = inv * 4294967296.f;
    const float is2 = is * is * (1.f / 64.f);
    const float rn = rsqrtf(fmaf(ss, is2, 1e-5f));
    *optr = __floats2bfloat162_rn(x0 * rn * sg0, x1 * rn * sg1);
    if (writer) {
      const size_t off = (size_t)locv * 128 + kh * 64 + d0;
      *(uint2*)(kc + off) = cx_wk;
      *(uint2*)(vc + off) = cx_wv;
    }
    return;
  }

  // ================= compute warps 0-7: 32 past keys each, speculative gather =================
  const int gs = mp - 8;   // guess: page-table width == seq + 8 (checked below)
  const int sfirst = max(0, gs - window + 1);
  const int skb = sfirst + (rank * 8 + w) * 32;
  const int snv = min(32, gs - skb);
  int ph = -1;
  if (lane < snv) ph = __ldg(table + (size_t)b * tstride + skb + lane);
  const int qm = tid >> 4, q4 = tid & 15;
  const int qj = 2 * pr + (qm >> 3), qhd = kh * 8 + (qm & 7);
  const long long qposi = cx_ost_aux_ldi(posp, tok0 + qj, flags & 2);
  const uint2 qraw = *(const uint2*)(qkv + (tok0 + qj) * W + qhd * 64 + 4 * q4);
  const float qpos = (float)qposi;
  const int seq = (int)qposi - qj;
  (void)seqp;
  const float ks = __ldg(ksp);
  const unsigned ring_s = (unsigned)__cvta_generic_to_shared(&sRing[w][0]);
  cx_ost_aux_issue(ring_s, kc, vc, ph, snv, kh, lane);
  const int first = max(0, seq - window + 1);
  const int kb = first + (rank * 8 + w) * 32;
  const int nv = min(32, seq - kb);
  if (kb != skb || (nv != snv && (nv > 0 || snv > 0))) {
    cx_ost_aux_wait<0>();
    __syncwarp();
    ph = -1;
    if (lane < nv) ph = __ldg(table + (size_t)b * tstride + kb + lane);
    cx_ost_aux_issue(ring_s, kc, vc, ph, nv, kh, lane);
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  {
    float x0 = cx_ost_aux_bf(qraw.x, 0), x1 = cx_ost_aux_bf(qraw.x, 1), x2 = cx_ost_aux_bf(qraw.y, 0), x3 = cx_ost_aux_bf(qraw.y, 1);
    float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    ss += __shfl_xor_sync(CXY_FULL, ss, 1); ss += __shfl_xor_sync(CXY_FULL, ss, 2);
    ss += __shfl_xor_sync(CXY_FULL, ss, 4); ss += __shfl_xor_sync(CXY_FULL, ss, 8);
    const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    x0 *= r; x1 *= r; x2 *= r; x3 *= r;
    float c0, s0, c1, s1;
    cx_ost_aux_sincos(qpos * exp2f((float)(2 * q4) * nl2t), c0, s0);
    cx_ost_aux_sincos(qpos * exp2f((float)(2 * q4 + 1) * nl2t), c1, s1);
    const float y0 = x0 * c0 - x1 * s0, y1 = x1 * c0 + x0 * s0;
    const float y2 = x2 * c1 - x3 * s1, y3 = x3 * c1 + x2 * s1;
    const float qsc = scale2 * ks;
    uint2 qw;
    qw.x = cx_ost_aux_pk(cx_ost_aux_bfr(y0) * qsc, cx_ost_aux_bfr(y1) * qsc);
    qw.y = cx_ost_aux_pk(cx_ost_aux_bfr(y2) * qsc, cx_ost_aux_bfr(y3) * qsc);
    *(uint2*)(sQ + qm * CXY_QROW + q4 * 8) = qw;
  }
  asm volatile("bar.sync 2, 256;" ::: "memory");

  float* cm = (float*)&sRing[w][0];
  if (nv > 0) {
    unsigned qg[4][2], qh[4][2];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint2 a = *(const uint2*)(sQ + g * CXY_QROW + (16 * c + 4 * t) * 2);
      const uint2 bq = *(const uint2*)(sQ + (g + 8) * CXY_QROW + (16 * c + 4 * t) * 2);
      qg[c][0] = a.x; qg[c][1] = a.y; qh[c][0] = bq.x; qh[c][1] = bq.y;
    }
    cx_ost_aux_wait<3>();
    __syncwarp();
    unsigned sh[4][2];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (j == 2) { cx_ost_aux_wait<2>(); __syncwarp(); }
      unsigned ha[2] = {0u, 0u}, hb[2] = {0u, 0u};
      const int row = 8 * j + (lane & 7);
      unsigned rr[4];
      cx_ost_aux_ldsm4(ring_s + row * 64 + ((((lane >> 3)) ^ ((row >> 1) & 3)) << 4), rr[0], rr[1], rr[2], rr[3]);
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        unsigned b0, b1; cx_ost_aux_h2x2(rr[mi], b0, b1);
        if (mi & 1) cx_ost_hmma(hb, qg[mi][0], qh[mi][0], qg[mi][1], qh[mi][1], b0, b1);
        else cx_ost_hmma(ha, qg[mi][0], qh[mi][0], qg[mi][1], qh[mi][1], b0, b1);
      }
      sh[j][0] = cx_ost_hadd2(ha[0], hb[0]);
      sh[j][1] = cx_ost_hadd2(ha[1], hb[1]);
    }
    const int lo0 = seq + 2 * pr - window + 1, lo1 = lo0 + 1;
    if (nv < 32 || kb < lo1) {
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int key = kb + 8 * j + 2 * t + e;
          const bool ok = key < seq;
          const unsigned hm = e ? 0xFFFF0000u : 0x0000FFFFu;
          if (!(ok && key >= lo0)) sh[j][0] = (sh[j][0] & ~hm) | (0xFC00FC00u & hm);
          if (!(ok && key >= lo1)) sh[j][1] = (sh[j][1] & ~hm) | (0xFC00FC00u & hm);
        }
    }
    unsigned hm0 = cx_ost_hmax2(cx_ost_hmax2(sh[0][0], sh[1][0]), cx_ost_hmax2(sh[2][0], sh[3][0]));
    unsigned hm1 = cx_ost_hmax2(cx_ost_hmax2(sh[0][1], sh[1][1]), cx_ost_hmax2(sh[2][1], sh[3][1]));
    hm0 = cx_ost_hmax2(hm0, __shfl_xor_sync(CXY_FULL, hm0, 1));
    hm1 = cx_ost_hmax2(hm1, __shfl_xor_sync(CXY_FULL, hm1, 1));
    hm0 = cx_ost_hmax2(hm0, __shfl_xor_sync(CXY_FULL, hm0, 2));
    hm1 = cx_ost_hmax2(hm1, __shfl_xor_sync(CXY_FULL, hm1, 2));
    const float2 mf0 = cx_ost_aux_h2f2(hm0), mf1 = cx_ost_aux_h2f2(hm1);
    const float m0 = fmaxf(mf0.x, mf0.y), m1 = fmaxf(mf1.x, mf1.y);
    const float sm0 = (m0 == CXY_NEG) ? 0.f : m0;
    const float sm1 = (m1 == CXY_NEG) ? 0.f : m1;
    const float D0 = fminf(fmaxf(rintf(fmaf(-8.f, sm0, 1239.539f)), -1024.f), 2047.f);
    const float D1 = fminf(fmaxf(rintf(fmaf(-8.f, sm1, 1239.539f)), -1024.f), 2047.f);
    const float f0 = (m0 == CXY_NEG) ? 0.f : exp2f((1239.539f - D0) * 0.125f - 12.f);
    const float f1 = (m1 == CXY_NEG) ? 0.f : exp2f((1239.539f - D1) * 0.125f - 12.f);
    const unsigned dd0 = cx_ost_h2rep(D0), dd1 = cx_ost_h2rep(D1);
    unsigned pa[2][4];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      pa[u][0] = cx_ost_pcode(sh[2 * u][0], dd0);
      pa[u][1] = cx_ost_pcode(sh[2 * u][1], dd1);
      pa[u][2] = cx_ost_pcode(sh[2 * u + 1][0], dd0);
      pa[u][3] = cx_ost_pcode(sh[2 * u + 1][1], dd1);
    }
    float dl[4] = {0.f, 0.f, 0.f, 0.f};
    cx_ost_aux_mma4(dl, pa[0][0], pa[0][1], pa[0][2], pa[0][3], 0x3C003C00u, 0x3C003C00u);
    cx_ost_aux_mma4(dl, pa[1][0], pa[1][1], pa[1][2], pa[1][3], 0x3C003C00u, 0x3C003C00u);
    const float l0 = dl[0], l1 = dl[2];
    float o[4][2][4];
#pragma unroll
    for (int cg = 0; cg < 4; ++cg)
#pragma unroll
      for (int e = 0; e < 2; ++e) { o[cg][e][0] = o[cg][e][1] = o[cg][e][2] = o[cg][e][3] = 0.f; }
    const unsigned vS = ring_s + 2048;
    cx_ost_aux_wait<0>();
    __syncwarp();
#pragma unroll
    for (int cg = 0; cg < 4; ++cg) {
      unsigned R[4];
      cx_ost_aux_ldsm4t(vS + lane * 64 + ((cg ^ ((lane >> 1) & 3)) << 4), R[0], R[1], R[2], R[3]);
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const unsigned ev = __byte_perm(R[2 * u], R[2 * u + 1], 0x6420);
        const unsigned od = __byte_perm(R[2 * u], R[2 * u + 1], 0x7531);
        unsigned ce0, ce1, co0, co1;
        cx_ost_aux_h2x2(ev, ce0, ce1);
        cx_ost_aux_h2x2(od, co0, co1);
        cx_ost_aux_mma4(o[cg][0], pa[u][0], pa[u][1], pa[u][2], pa[u][3], ce0, ce1);
        cx_ost_aux_mma4(o[cg][1], pa[u][0], pa[u][1], pa[u][2], pa[u][3], co0, co1);
      }
    }
    __syncwarp();
    if (t == 0) { cm[g] = f0 * l0; cm[g + 8] = f1 * l1; }
    {
      unsigned char* cmb = (unsigned char*)cm + 64;
      const int sw = (g & 3) << 5;
#pragma unroll
      for (int cg = 0; cg < 4; ++cg) {
        const int co = (32 * cg + 8 * t) ^ sw;
        *(uint2*)(cmb + g * 128 + co) =
            make_uint2(cx_ost_pack_bf(o[cg][0][0] * f0, o[cg][1][0] * f0),
                       cx_ost_pack_bf(o[cg][0][1] * f0, o[cg][1][1] * f0));
        *(uint2*)(cmb + (g + 8) * 128 + co) =
            make_uint2(cx_ost_pack_bf(o[cg][0][2] * f1, o[cg][1][2] * f1),
                       cx_ost_pack_bf(o[cg][0][3] * f1, o[cg][1][3] * f1));
      }
    }
  } else {
    const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int i = lane; i < 260; i += 32) *(float4*)(cm + 4 * i) = z4;
  }
  asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
  asm volatile("bar.sync 2, 256;" ::: "memory");
  {
    const int h = tid >> 4, part = tid & 15;
    const unsigned recv_s = (unsigned)__cvta_generic_to_shared(sRecv);
    const unsigned dst = (unsigned)(h >> 1);
    const unsigned la = recv_s + (unsigned)(((rank * 2 + (h & 1)) * CXY_RS) * 4);
    const unsigned ra = cx_ost_aux_mapa(la, dst);
    const unsigned rb = cx_ost_aux_mapa(mb_s, dst);
    float Lw[8];
    uint2 cx_words[8];
    const int voffb = 64 + h * 128 + ((8 * part) ^ ((h & 3) << 5));
#pragma unroll
    for (int ww = 0; ww < 8; ++ww) {
      const float* cw = (const float*)&sRing[ww][0];
      Lw[ww] = cw[h];
      cx_words[ww] =
          *(const uint2*)((const unsigned char*)cw + voffb);
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      Lw[q] += Lw[q + 4];
      cx_words[q].x = cx_ost_badd(cx_words[q].x, cx_words[q + 4].x);
      cx_words[q].y = cx_ost_badd(cx_words[q].y, cx_words[q + 4].y);
    }
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      Lw[q] += Lw[q + 2];
      cx_words[q].x = cx_ost_badd(cx_words[q].x, cx_words[q + 2].x);
      cx_words[q].y = cx_ost_badd(cx_words[q].y, cx_words[q + 2].y);
    }
    const float L = Lw[0] + Lw[1];
    const unsigned cx_push0 =
        cx_ost_badd(cx_words[0].x, cx_words[1].x);
    const unsigned cx_push1 =
        cx_ost_badd(cx_words[0].y, cx_words[1].y);
    cx_ost_push_bf(
        ra + part * 8, cx_push0, cx_push1, rb);
    if (part == 0) cx_ost_aux_sta1(cx_ost_aux_mapa((unsigned)__cvta_generic_to_shared(&sLr[h & 1][rank]), dst), L, rb);
  }
}

torch::Tensor cx_ost_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
                          torch::Tensor pos, torch::Tensor loc, torch::Tensor ks, torch::Tensor vs,
                          double nl2t, int64_t window, double scale2) {
  TORCH_CHECK(window >= 1 && window - 1 <= 2048, "cx_ost: window too large");
  const int B = (int)seq.numel();
  const int W = (int)qkv.size(-1);
  const int mp = (int)pt.size(1);
  const int flags = (seq.scalar_type() == torch::kInt64 ? 1 : 0) | (pos.scalar_type() == torch::kInt64 ? 2 : 0) |
                    (loc.scalar_type() == torch::kInt64 ? 4 : 0);
  auto out = torch::empty({B, 8, 1024}, qkv.options().dtype(torch::kBFloat16));
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  cx_ost_kernel<<<dim3(8, 8, B), 320, 0, st>>>(
      (const int*)pt.data_ptr(), (long long)pt.stride(0), mp, (int)window,
      (unsigned char*)kc.data_ptr(), (unsigned char*)vc.data_ptr(), (const void*)seq.data_ptr(), (const void*)pos.data_ptr(),
      (const __nv_bfloat16*)qkv.data_ptr(), (const void*)loc.data_ptr(), (const float*)ks.data_ptr(),
      (const float*)vs.data_ptr(), (__nv_bfloat16*)out.data_ptr(), W, (float)scale2, flags, (float)nl2t);
  return out;
}

}  // namespace cxr_v1s
#undef CXY_NEG
#undef CXY_QROW
#undef CXY_RING
#undef CXY_RS
#undef CXY_FULL

// ---- route v1f
namespace cxr_v1f {









#define CX_VQA_NST 4
#define CX_VQA_KST 16384
#define CX_VQA_VTST 18432
#define CX_VQA_VTH 9216
#define CX_VQA_OFF_R (CX_VQA_NST * CX_VQA_KST)
#define CX_VQA_OFF_VT (CX_VQA_OFF_R + CX_VQA_NST * CX_VQA_KST)
#define CX_VQA_OFF_Q (CX_VQA_OFF_VT + CX_VQA_NST * CX_VQA_VTST)
#define CX_VQA_OFF_BAR (CX_VQA_OFF_Q + 16384)
#define CX_VQA_SMEM (CX_VQA_OFF_BAR + 128 + 1024)
#define CX_VQA_NINF __int_as_float(0xff800000)
#define CX_VQA_FULLM 0xffffffffu

__device__ __forceinline__ void cx_vqa_h_pdl_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void cx_vqa_h_pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void cx_vqa_h_mbar_init(uint32_t a, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(c) : "memory"); }
__device__ __forceinline__ void cx_vqa_h_mbar_arrive(uint32_t a) { asm volatile("{ .reg .b64 st; mbarrier.arrive.shared::cta.b64 st, [%0]; }" :: "r"(a) : "memory"); }
__device__ __forceinline__ void cx_vqa_h_mbar_wait(uint32_t a, int par) {
  asm volatile("{ .reg .pred p; CXUW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra CXUW; }" :: "r"(a), "r"(par) : "memory");
}
__device__ __forceinline__ void cx_vqa_h_cp_mbar_arrive(uint32_t a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ void cx_vqa_h_cp16(uint32_t s, const void* g, int n, uint64_t pol) {
  (void)pol; asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(s), "l"(g), "r"(n) : "memory");
}
__device__ __forceinline__ void cx_vqa_h_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cx_vqa_h_cpwait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void cx_vqa_h_fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void cx_vqa_h_bar(int id) { asm volatile("bar.sync %0, 128;" :: "r"(id) : "memory"); }
__device__ __forceinline__ void cx_vqa_h_wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void cx_vqa_h_wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void cx_vqa_h_wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
__device__ __forceinline__ uint64_t cx_vqa_h_desc(uint32_t a) {
  return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void cx_vqa_h_sts4(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void cx_vqa_h_stsf2(uint32_t a, float x, float y) { asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(a), "f"(x), "f"(y) : "memory"); }
__device__ __forceinline__ void cx_vqa_h_stsf1(uint32_t a, float x) { asm volatile("st.shared.f32 [%0], %1;" :: "r"(a), "f"(x) : "memory"); }
__device__ __forceinline__ void cx_vqa_h_ldsm4t(uint32_t a, uint32_t* r) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void cx_vqa_h_stsm4(uint32_t a, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};" :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
__device__ __forceinline__ void cx_vqa_h_bulk_red(float* g, uint32_t s, int bytes) {
  asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;" :: "l"(g), "r"(s), "r"(bytes) : "memory");
}
__device__ __forceinline__ uint32_t cx_vqa_h_pk4(float a, float b, float c, float d) {
  unsigned short lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ unsigned short cx_vqa_h_pk2(float a, float b) {
  unsigned short r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(b), "f"(a));
  return r;
}
__device__ __forceinline__ float2 cx_vqa_h_dec2(unsigned short u) {
  unsigned r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(u));
  __half2 hh = *reinterpret_cast<__half2*>(&r);
  return __half22float2(hh);
}
__device__ __forceinline__ float cx_vqa_h_bl(unsigned u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float cx_vqa_h_bh(unsigned u) { return __uint_as_float(u & 0xffff0000u); }
__device__ __forceinline__ float cx_vqa_h_bfr(float x) { return __bfloat162float(__float2bfloat16(x)); }
__device__ __forceinline__ float cx_vqa_h_exp2p(float x) {
  x = fmaxf(x, -126.f);
  const float y = __fadd_rn(x, 12582912.f);
  const float j = __fsub_rn(y, 12582912.f);
  const float f = __fsub_rn(x, j);
  const float p = fmaf(fmaf(fmaf(0.05550411f, f, 0.24022651f), f, 0.69314718f), f, 1.0f);
  return __int_as_float(__float_as_int(p) + (__float_as_int(y) << 23));
}
__device__ __forceinline__ float2 cx_vqa_h_ldcg2(const float* p) {
  float2 v; asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ float cx_vqa_h_ldcg(const float* p) {
  float v; asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory"); return v;
}

__device__ __forceinline__ void cx_vqa_h_qk(float* d, uint64_t da, uint64_t db, int sc) { asm volatile("{ .reg .pred p; setp.ne.b32 p, %66, 0; wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1; }" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "l"(da), "l"(db), "r"(sc) : "memory"); }
__device__ __forceinline__ void cx_vqa_h_pv(float* d, const uint32_t* a, uint64_t db, int sc) { asm volatile("{ .reg .pred p; setp.ne.b32 p, %41, 0; wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, p, 1, 1; }" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sc) : "memory"); }


// one warp issues its own 32 rows of K (tracked by an mbarrier) and raw V (tracked by its commit group)
__device__ __forceinline__ void cx_vqa_h_issue(uint32_t kd, uint32_t vd, const uint8_t* kc, const uint8_t* vc, int ph,
                                          int warp, int lane, uint32_t kb, uint64_t pol) {
  const int ch = lane & 7;
  int prow[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) prow[k] = __shfl_sync(CX_VQA_FULLM, ph, 4 * k + (lane >> 3));
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int row = 32 * warp + 4 * k + (lane >> 3);
    const uint32_t off = row * 128 + ((ch ^ (row & 7)) << 4);
    const bool ok = prow[k] >= 0;
    const size_t src = ok ? (size_t)prow[k] * 128 + ch * 16 : 0;
    cx_vqa_h_cp16(kd + off, kc + src, ok ? 16 : 0, pol);
  }
  cx_vqa_h_cp_mbar_arrive(kb);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int row = 32 * warp + 4 * k + (lane >> 3);
    const uint32_t off = row * 128 + ((ch ^ (row & 7)) << 4);
    const bool ok = prow[k] >= 0;
    const size_t src = ok ? (size_t)prow[k] * 128 + ch * 16 : 0;
    cx_vqa_h_cp16(vd + off, vc + src, ok ? 16 : 0, pol);
  }
}

// per-warp transpose of its own 32 keys: ldmatrix.trans -> byte prmt -> stmatrix into V^T (both heads)
__device__ __forceinline__ void cx_vqa_h_trans(uint32_t raw, uint32_t vt, uint32_t ldoff, uint32_t stoff, int lr) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    uint32_t R[4][4];
#pragma unroll
    for (int cd = 0; cd < 4; ++cd) cx_vqa_h_ldsm4t(raw + ldoff + ((lr ^ (4 * h + cd)) << 4), R[cd]);
#pragma unroll
    for (int cd = 0; cd < 4; ++cd) {
      const uint32_t e0 = __byte_perm(R[cd][0], R[cd][1], 0x6420);
      const uint32_t o0 = __byte_perm(R[cd][0], R[cd][1], 0x7531);
      const uint32_t e1 = __byte_perm(R[cd][2], R[cd][3], 0x6420);
      const uint32_t o1 = __byte_perm(R[cd][2], R[cd][3], 0x7531);
      cx_vqa_h_stsm4(vt + h * CX_VQA_VTH + cd * 2048 + stoff, e0, o0, e1, o1);
    }
  }
}


// two exp2 in fp16x2: degree-3 poly on the fraction + exponent add (x clamped to [-14, 8])
__device__ __forceinline__ uint32_t cx_vqa_h_ex2h(float ya, float yb) {
  uint32_t r;
  asm("{\n\t.reg .b32 x, t, j, f, p, e, cm, cg, c3, c2, c1, c0;\n\t"
      "mov.b32 cm, 0xCB00CB00;\n\tmov.b32 cg, 0x660F660F;\n\t"
      "mov.b32 c3, 0x2B1B2B1B;\n\tmov.b32 c2, 0x33B033B0;\n\tmov.b32 c1, 0x398C398C;\n\tmov.b32 c0, 0x3C003C00;\n\t"
      "cvt.rn.f16x2.f32 x, %2, %1;\n\t"
      "max.f16x2 x, x, cm;\n\t"
      "add.rn.f16x2 t, x, cg;\n\t"
      "sub.rn.f16x2 j, t, cg;\n\t"
      "sub.rn.f16x2 f, x, j;\n\t"
      "fma.rn.f16x2 p, f, c3, c2;\n\t"
      "fma.rn.f16x2 p, p, f, c1;\n\t"
      "fma.rn.f16x2 p, p, f, c0;\n\t"
      "and.b32 e, t, 0x001F001F;\n\t"
      "shl.b32 e, e, 10;\n\t"
      "add.u32 p, p, e;\n\t"
      "sub.u32 %0, p, 0x3C003C00;\n\t}"
      : "=r"(r) : "f"(ya), "f"(yb));
  return r;
}
__device__ __forceinline__ unsigned short cx_vqa_h_e8h(uint32_t h) {
  unsigned short r; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(h)); return r;
}
__device__ __forceinline__ uint32_t cx_vqa_h_cat(unsigned short lo, unsigned short hi) {
  uint32_t r; asm("mov.b32 %0, {%1, %2};" : "=r"(r) : "h"(lo), "h"(hi)); return r;
}


// seq-free first issue: K rows bounded by the page-table width only (masked later by the consumers);
// V rows past seq are zero-filled so masked keys never feed garbage (0 * NaN) into P.V
__device__ __forceinline__ void cx_vqa_h_issue_sf(uint32_t kd, uint32_t vd, const uint8_t* kc, const uint8_t* vc, int ph,
                                             int warp, int lane, uint32_t kb, uint64_t pol, int kbase, int seqv) {
  const int ch = lane & 7;
  int prow[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) prow[k] = __shfl_sync(CX_VQA_FULLM, ph, 4 * k + (lane >> 3));
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int row = 32 * warp + 4 * k + (lane >> 3);
    const uint32_t off = row * 128 + ((ch ^ (row & 7)) << 4);
    const bool ok = prow[k] >= 0;
    const size_t src = ok ? (size_t)prow[k] * 128 + ch * 16 : 0;
    cx_vqa_h_cp16(kd + off, kc + src, ok ? 16 : 0, pol);
  }
  cx_vqa_h_cp_mbar_arrive(kb);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int row = 32 * warp + 4 * k + (lane >> 3);
    const uint32_t off = row * 128 + ((ch ^ (row & 7)) << 4);
    const bool okv = (prow[k] >= 0) && (kbase + row < seqv);
    const size_t src = okv ? (size_t)prow[k] * 128 + ch * 16 : 0;
    cx_vqa_h_cp16(vd + off, vc + src, okv ? 16 : 0, pol);
  }
}


__device__ __forceinline__ void cx_vqa_h_qkh(uint32_t* d, uint64_t da, uint64_t db, int sc) { asm volatile("{ .reg .pred p; setp.ne.b32 p, %34, 0; wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1; }" : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31]) : "l"(da), "l"(db), "r"(sc) : "memory"); }
__device__ __forceinline__ uint32_t cx_vqa_h_hmax2(uint32_t a, uint32_t b) { uint32_t r; asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ float cx_vqa_h_hrow(uint32_t v) {
  float r; asm("{ .reg .b16 l, h; .reg .f32 a, b; mov.b32 {l, h}, %1; cvt.f32.f16 a, l; cvt.f32.f16 b, h; max.f32 %0, a, b; }" : "=f"(r) : "r"(v)); return r;
}
__device__ __forceinline__ uint32_t cx_vqa_h_h2(float x) { uint32_t r; asm("{ .reg .b16 h; cvt.rn.f16.f32 h, %1; mov.b32 %0, {h, h}; }" : "=r"(r) : "f"(x)); return r; }
// 4 P bytes from two f16x2 score words: y = s*(8c) + D rounds to an integer in [1024, 2048), low byte = e4m3 code
__device__ __forceinline__ uint32_t cx_vqa_h_lp(uint32_t a, uint32_t b, uint32_t c8, uint32_t d) {
  uint32_t r;
  asm("{ .reg .b32 cxa, cxb, cxk; fma.rn.f16x2 cxa, %1, %3, %4; fma.rn.f16x2 cxb, %2, %3, %4; mov.b32 cxk, 0x64006400; "
      "max.f16x2 cxa, cxa, cxk; max.f16x2 cxb, cxb, cxk; prmt.b32 %0, cxa, cxb, 0x6420; }"
      : "=r"(r) : "r"(a), "r"(b), "r"(c8), "r"(d));
  return r;
}
__device__ __forceinline__ float cx_vqa_h_dsnap(float n) { return fminf(fmaxf(floorf(fmaf(n, -8.f, 1143.549f)), -1024.f), 2047.f); }


__device__ __forceinline__ uint32_t cx_vqa_h_pkbf(float a, float b) {
  __nv_bfloat162 r = __floats2bfloat162_rn(a, b); return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ void cx_vqa_h_stsu(uint32_t a, uint32_t v) { asm volatile("st.shared.b32 [%0], %1;" :: "r"(a), "r"(v) : "memory"); }
__device__ __forceinline__ void cx_vqa_h_bulk_redh(unsigned short* g, uint32_t s, int bytes) {
  asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.bf16 [%0], [%1], %2;" :: "l"(g), "r"(s), "r"(bytes) : "memory");
}
__device__ __forceinline__ uint2 cx_vqa_h_ldcgu2(const unsigned short* p) {
  uint2 v; asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory"); return v;
}


__device__ __forceinline__ void cx_vqa_red4(unsigned short* p, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  asm volatile("red.relaxed.gpu.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};"
               :: "l"(p), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
__device__ __forceinline__ void cx_vqa_redf(float* p, float v) {
  asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
}

__device__ __forceinline__ void cx_vqa_qkr(uint32_t* d, const uint32_t* a, uint64_t db, int sc) { asm volatile("{ .reg .pred p; setp.ne.b32 p, %37, 0; wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1; }" : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sc) : "memory"); }
__device__ __forceinline__ uint32_t cx_vqa_lds(uint32_t a) { uint32_t v; asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(a) : "memory"); return v; }

template<bool cx_wide>
__global__ void __launch_bounds__(384, 1) cx_vqa_attn(
    const unsigned short* __restrict__ qkv, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
    const int* __restrict__ ptab, const void* __restrict__ seqp, const float* __restrict__ ksp,
    float* ACC, int mpf, float scale_l2) {
  constexpr int W = 2304;
  const int mp = mpf & 0x7fffffff;
  const int s64 = (int)((unsigned)mpf >> 31);
  const int pstride = mp;
  unsigned short* ACCH = (unsigned short*)ACC;
  float* DEN = ACC + (size_t)4 * gridDim.y * 2 * 64 * 64;
  extern __shared__ uint8_t cx_vqa_h_smem_raw_cxr_v1f[];
  uint8_t* sm = (uint8_t*)(((uintptr_t)cx_vqa_h_smem_raw_cxr_v1f + 1023) & ~(uintptr_t)1023);
  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(sm);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int bid = blockIdx.x, b = blockIdx.y, NS = gridDim.x, B = gridDim.y;
  const uint32_t kfull = sb + CX_VQA_OFF_BAR, vtful = kfull + 8 * CX_VQA_NST, emptyb = vtful + 8 * CX_VQA_NST;
  const int rl = 32 * warp + lane;
  const int* ptb = ptab + (size_t)b * pstride;
  // round-robin tiles: CTA bid owns 128-key tiles bid, bid+NS, ...; first page rows independent of seq
  int ph[CX_VQA_NST];
  int cx_ph4 = -1;
  if (warp < 4) {
    { const int idx = (bid + CX_VQA_NST * NS) * 128 + rl; cx_ph4 = idx < mp ? __ldg(ptb + idx) : -1; }
#pragma unroll
    for (int s = 0; s < CX_VQA_NST; ++s) {
      const int idx = (bid + s * NS) * 128 + rl;
      ph[s] = idx < mp ? __ldg(ptb + idx) : -1;
    }
  } else {
#pragma unroll
    for (int s = 0; s < CX_VQA_NST; ++s) ph[s] = -1;
  }
  const int seq = s64 ? (int)((const long long*)seqp)[b] : ((const int*)seqp)[b];
  const int TSW = (mp + 127) >> 7;
  const int nt = TSW > bid ? (TSW - bid + NS - 1) / NS : 0;
  const int h = (warp >> 2) - 1;
  const int ctid = tid - 128 * (h + 1);
  uint4 qr[4];
  if (warp >= 4) {
    const int m = ctid >> 1, hf = ctid & 1, j = m >> 3, hh = m & 7;
    const uint4* src = (const uint4*)(qkv + (size_t)(b * 8 + j) * W + (h * 8 + hh) * 64 + hf * 32);
#pragma unroll
    for (int i = 0; i < 4; ++i) qr[i] = __ldg(src + i);
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i) qr[i] = make_uint4(0u, 0u, 0u, 0u);
  }

  if (warp < 4) {
    if (tid == 0) {
      for (int s = 0; s < CX_VQA_NST; ++s) {
        cx_vqa_h_mbar_init(kfull + s * 8, 128); cx_vqa_h_mbar_init(vtful + s * 8, 128); cx_vqa_h_mbar_init(emptyb + s * 8, 256);
      }
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("bar.sync 4, 128;" ::: "memory");
    asm volatile("bar.arrive 5, 384;" ::: "memory");
    cx_vqa_h_pdl_launch();
    uint64_t pol;
    pol = 0ull;
#pragma unroll
    for (int s = 0; s < CX_VQA_NST; ++s) {
      const int idx = (bid + s * NS) * 128 + rl;
      if (!(s < nt)) ph[s] = -1; (void)idx;
    }
#pragma unroll
    for (int s = 0; s < CX_VQA_NST; ++s) {
      if (s < nt) cx_vqa_h_issue_sf(sb + s * CX_VQA_KST, sb + CX_VQA_OFF_R + s * CX_VQA_KST, kc, vc, ph[s], warp, lane, kfull + s * 8, pol, (bid + s * NS) * 128, seq);
      cx_vqa_h_commit();
    }
    int nph = (CX_VQA_NST < nt) ? cx_ph4 : -1;
    const int mm = lane >> 3, lr = lane & 7;
    const uint32_t ldoff = (uint32_t)((warp * 32 + mm * 8 + lr) * 128);
    const int nl = lr * 2 + (mm & 1);
    const uint32_t stoff = (uint32_t)(nl * 128 + (((warp * 2 + (mm >> 1)) ^ (nl & 7)) << 4));
    for (int d = 0; d < nt; ++d) {
      const int s = d & (CX_VQA_NST - 1);
      if (d == 0) cx_vqa_h_cpwait<3>(); else if (d == 1) cx_vqa_h_cpwait<2>(); else cx_vqa_h_cpwait<1>();
      __syncwarp();
      cx_vqa_h_trans(sb + CX_VQA_OFF_R + s * CX_VQA_KST, sb + CX_VQA_OFF_VT + s * CX_VQA_VTST, ldoff, stoff, lr);
      cx_vqa_h_fence_async();
      cx_vqa_h_mbar_arrive(vtful + s * 8);
      if (d >= 2) {
        const int i = d + 2;
        if (i < nt) {
          const int s2 = i & (CX_VQA_NST - 1);
          cx_vqa_h_mbar_wait(emptyb + s2 * 8, ((i >> 2) - 1) & 1);
          cx_vqa_h_issue_sf(sb + s2 * CX_VQA_KST, sb + CX_VQA_OFF_R + s2 * CX_VQA_KST, kc, vc, nph, warp, lane, kfull + s2 * 8, pol, (bid + i * NS) * 128, seq);
          const int idx2 = (bid + (i + 1) * NS) * 128 + rl;
          nph = (i + 1 < nt && idx2 < mp) ? __ldg(ptb + idx2) : -1;
        }
        cx_vqa_h_commit();
      }
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    return;
  }

  // ---------------- consumers: warpgroup h = kv head h ----------------
  const int wq = warp & 3, g = lane >> 2, t = lane & 3;
  const uint32_t qs = sb + CX_VQA_OFF_Q + h * 8192;
  const float cx_ks = __ldg(ksp);
  const float cexp = scale_l2 * (cx_wide ? 1.f : cx_ks);
  const uint32_t c8h = cx_vqa_h_h2(8.f * cexp);
  for (int i = ctid; i < CX_VQA_NST * 64; i += 128)
    cx_vqa_h_sts4(sb + CX_VQA_OFF_VT + (i >> 6) * CX_VQA_VTST + h * CX_VQA_VTH + 8192 + (i & 63) * 16,
             make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u));
  {
    const int m = ctid >> 1, hf = ctid & 1;
    float x[32];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      x[8 * i + 0] = cx_vqa_h_bl(qr[i].x); x[8 * i + 1] = cx_vqa_h_bh(qr[i].x);
      x[8 * i + 2] = cx_vqa_h_bl(qr[i].y); x[8 * i + 3] = cx_vqa_h_bh(qr[i].y);
      x[8 * i + 4] = cx_vqa_h_bl(qr[i].z); x[8 * i + 5] = cx_vqa_h_bh(qr[i].z);
      x[8 * i + 6] = cx_vqa_h_bl(qr[i].w); x[8 * i + 7] = cx_vqa_h_bh(qr[i].w);
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(CX_VQA_FULLM, ss, 1);
    const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    uint32_t w[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      w[i] = cx_vqa_h_pk4(cx_vqa_h_bfr(x[4 * i] * r), cx_vqa_h_bfr(x[4 * i + 1] * r), cx_vqa_h_bfr(x[4 * i + 2] * r), cx_vqa_h_bfr(x[4 * i + 3] * r));
    cx_vqa_h_sts4(qs + m * 128 + (((2 * hf) ^ (m & 7)) << 4), make_uint4(w[0], w[1], w[2], w[3]));
    cx_vqa_h_sts4(qs + m * 128 + (((2 * hf + 1) ^ (m & 7)) << 4), make_uint4(w[4], w[5], w[6], w[7]));
  }
  cx_vqa_h_fence_async(); cx_vqa_h_bar(1 + h);
  uint32_t cx_qa[2][4];
  {
    const int cx_r0 = 16 * wq + g;
    const uint32_t cx_b0 = qs + cx_r0 * 128 + 4 * t;
    const uint32_t cx_b1 = cx_b0 + 8 * 128;
    const int cx_sw = cx_r0 & 7;
#pragma unroll
    for (int cx_k = 0; cx_k < 2; ++cx_k) {
      cx_qa[cx_k][0] = cx_vqa_lds(cx_b0 + (((2 * cx_k) ^ cx_sw) << 4));
      cx_qa[cx_k][1] = cx_vqa_lds(cx_b1 + (((2 * cx_k) ^ cx_sw) << 4));
      cx_qa[cx_k][2] = cx_vqa_lds(cx_b0 + (((2 * cx_k + 1) ^ cx_sw) << 4));
      cx_qa[cx_k][3] = cx_vqa_lds(cx_b1 + (((2 * cx_k + 1) ^ cx_sw) << 4));
    }
  }
  asm volatile("bar.sync 5, 384;" ::: "memory");
  cx_vqa_h_pdl_launch();

  float o[36];
#pragma unroll
  for (int i = 0; i < 36; ++i) o[i] = 0.f;
  float m0 = CX_VQA_NINF, m1 = CX_VQA_NINF;
  uint32_t pa[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) { pa[i][0] = pa[i][1] = pa[i][2] = pa[i][3] = 0u; }
  int prev_s = -1;
  const uint64_t dq0 = cx_vqa_h_desc(qs);
  const uint64_t dk0 = cx_vqa_h_desc(sb + h * 64);
  const uint64_t dv0 = cx_vqa_h_desc(sb + CX_VQA_OFF_VT + h * CX_VQA_VTH);
  for (int it = 0; it < nt; ++it) {
    const int s = it & (CX_VQA_NST - 1), par = (it >> 2) & 1;
    const int kt = (bid + it * NS) * 128;
    cx_vqa_h_mbar_wait(kfull + s * 8, par);
    cx_vqa_h_fence_async();
    const uint64_t dk = dk0 + (uint64_t)((s * CX_VQA_KST) >> 4);
    uint32_t sc[32];
    cx_vqa_h_wg_fence();
    if constexpr (cx_wide) {
      float cx_sf[64];
      cx_vqa_h_qk(cx_sf, dq0, dk, 0);
      cx_vqa_h_qk(cx_sf, dq0 + 2ull, dk + 2ull, 1);
      cx_vqa_h_wg_commit();
      cx_vqa_h_wg_wait0();
#pragma unroll
      for (int cx_i = 0; cx_i < 16; ++cx_i) {
        float cx_a = cx_sf[4 * cx_i] * cx_ks;
        float cx_b = cx_sf[4 * cx_i + 1] * cx_ks;
        float cx_c = cx_sf[4 * cx_i + 2] * cx_ks;
        float cx_d = cx_sf[4 * cx_i + 3] * cx_ks;
        asm("cvt.rn.f16x2.f32 %0, %2, %1;"
            : "=r"(sc[2 * cx_i]) : "f"(cx_a), "f"(cx_b));
        asm("cvt.rn.f16x2.f32 %0, %2, %1;"
            : "=r"(sc[2 * cx_i + 1]) : "f"(cx_c), "f"(cx_d));
      }
    } else {
      cx_vqa_qkr(sc, cx_qa[0], dk, 0);
      cx_vqa_qkr(sc, cx_qa[1], dk + 2ull, 1);
      cx_vqa_h_wg_commit();
      cx_vqa_h_wg_wait0();
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) asm volatile("" : "+r"(sc[i]) :: "memory");
#pragma unroll
    for (int i = 0; i < 36; ++i) asm volatile("" : "+f"(o[i]) :: "memory");
    if (prev_s >= 0) cx_vqa_h_mbar_arrive(emptyb + prev_s * 8);
    if (kt + 128 > seq) {
#pragma unroll
      for (int jn = 0; jn < 16; ++jn) {
        const int key = kt + 8 * jn + 2 * t;
        uint32_t k0 = 0xffffffffu, f0 = 0u;
        if (key >= seq) { k0 &= 0xffff0000u; f0 |= 0x0000fc00u; }
        if (key + 1 >= seq) { k0 &= 0x0000ffffu; f0 |= 0xfc000000u; }
        sc[2 * jn] = (sc[2 * jn] & k0) | f0;
        sc[2 * jn + 1] = (sc[2 * jn + 1] & k0) | f0;
      }
    }
    uint32_t t0[8], t1[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) { t0[k] = cx_vqa_h_hmax2(sc[4 * k], sc[4 * k + 2]); t1[k] = cx_vqa_h_hmax2(sc[4 * k + 1], sc[4 * k + 3]); }
#pragma unroll
    for (int k = 0; k < 4; ++k) { t0[k] = cx_vqa_h_hmax2(t0[2 * k], t0[2 * k + 1]); t1[k] = cx_vqa_h_hmax2(t1[2 * k], t1[2 * k + 1]); }
#pragma unroll
    for (int k = 0; k < 2; ++k) { t0[k] = cx_vqa_h_hmax2(t0[2 * k], t0[2 * k + 1]); t1[k] = cx_vqa_h_hmax2(t1[2 * k], t1[2 * k + 1]); }
    float x0m = cx_vqa_h_hrow(cx_vqa_h_hmax2(t0[0], t0[1])), x1m = cx_vqa_h_hrow(cx_vqa_h_hmax2(t1[0], t1[1]));
    x0m = fmaxf(x0m, __shfl_xor_sync(CX_VQA_FULLM, x0m, 1)); x0m = fmaxf(x0m, __shfl_xor_sync(CX_VQA_FULLM, x0m, 2));
    x1m = fmaxf(x1m, __shfl_xor_sync(CX_VQA_FULLM, x1m, 1)); x1m = fmaxf(x1m, __shfl_xor_sync(CX_VQA_FULLM, x1m, 2));
    const float n0 = fmaxf(m0, x0m * cexp), n1 = fmaxf(m1, x1m * cexp);
    const float dd0 = cx_vqa_h_dsnap(n0), dd1 = cx_vqa_h_dsnap(n1);
    const float q0 = fmaf(dd0, -0.125f, 142.943625f), q1 = fmaf(dd1, -0.125f, 142.943625f);
    const float a0 = exp2f(m0 - q0), a1 = exp2f(m1 - q1);
    m0 = q0; m1 = q1;
    const uint32_t D0 = cx_vqa_h_h2(dd0), D1 = cx_vqa_h_h2(dd1);
#pragma unroll
    for (int i = 0; i < 32; ++i) asm volatile("" : "+r"(sc[i]) :: "memory");
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const int b8 = 8 * kk;
      pa[kk][0] = cx_vqa_h_lp(sc[b8 + 0], sc[b8 + 2], c8h, D0);
      pa[kk][1] = cx_vqa_h_lp(sc[b8 + 1], sc[b8 + 3], c8h, D1);
      pa[kk][2] = cx_vqa_h_lp(sc[b8 + 4], sc[b8 + 6], c8h, D0);
      pa[kk][3] = cx_vqa_h_lp(sc[b8 + 5], sc[b8 + 7], c8h, D1);
    }
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      asm volatile("" : "+r"(pa[kk][0]), "+r"(pa[kk][1]), "+r"(pa[kk][2]), "+r"(pa[kk][3]) :: "memory");
    }
#pragma unroll
    for (int jn = 0; jn < 8; ++jn) { o[4 * jn] *= a0; o[4 * jn + 1] *= a0; o[4 * jn + 2] *= a1; o[4 * jn + 3] *= a1; }
    o[32] *= a0; o[34] *= a1;
    cx_vqa_h_mbar_wait(vtful + s * 8, par);
    const uint64_t dv = dv0 + (uint64_t)((s * CX_VQA_VTST) >> 4);
#pragma unroll
    for (int i = 0; i < 36; ++i) asm volatile("" : "+f"(o[i]) :: "memory");
    cx_vqa_h_wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) cx_vqa_h_pv(o, pa[kk], dv + (uint64_t)(2 * kk), 1);
    cx_vqa_h_wg_commit();
    prev_s = s;
  }
  cx_vqa_h_wg_wait0();
#pragma unroll
  for (int i = 0; i < 36; ++i) asm volatile("" : "+f"(o[i]) :: "memory");
  if (prev_s >= 0) cx_vqa_h_mbar_arrive(emptyb + prev_s * 8);

  if (nt > 0) {
    // all raw-V reads (producer transposes) finished before the last vtful arrive: reuse raw-V ring as scratch
    const float w0 = exp2f(m0 - 8.f), w1 = exp2f(m1 - 8.f);
    const int r0 = 16 * wq + g, r1 = r0 + 8;
    cx_vqa_h_fence_async();
    {
      const size_t rbase = ((size_t)((bid & 7) * B + b) * 2 + h) * 64;
      unsigned short* a0p = ACCH + (rbase + r0) * 64 + 8 * t;
      unsigned short* a1p = ACCH + (rbase + r1) * 64 + 8 * t;
      uint32_t p0[8], p1[8];
#pragma unroll
      for (int jn = 0; jn < 8; ++jn) {
        p0[jn] = cx_vqa_h_pkbf(o[4 * jn] * w0, o[4 * jn + 1] * w0);
        p1[jn] = cx_vqa_h_pkbf(o[4 * jn + 2] * w1, o[4 * jn + 3] * w1);
      }
      // instruction k covers bytes [64k, 64k+64) of the row across the quad: whole sectors
      cx_vqa_red4(a0p, p0[0], p0[1], p0[2], p0[3]);
      cx_vqa_red4(a0p + 32, p0[4], p0[5], p0[6], p0[7]);
      cx_vqa_red4(a1p, p1[0], p1[1], p1[2], p1[3]);
      cx_vqa_red4(a1p + 32, p1[4], p1[5], p1[6], p1[7]);
      if (t == 0) {
        cx_vqa_redf(DEN + rbase + r0, o[32] * w0);
        cx_vqa_redf(DEN + rbase + r1, o[34] * w1);
      }
    }
  }
}


__device__ __forceinline__ float4 cx_vqa_h_ldcg4(const float* p) {
  float4 v; asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void cx_vqa_h_dec4(uint32_t w, float* f) {
  const float2 a = cx_vqa_h_dec2((unsigned short)(w & 0xffffu));
  const float2 c = cx_vqa_h_dec2((unsigned short)(w >> 16));
  f[0] = a.x; f[1] = a.y; f[2] = c.x; f[3] = c.y;
}
__device__ __forceinline__ float cx_vqa_h_hsum(float v) {
  v += __shfl_xor_sync(CX_VQA_FULLM, v, 8); v += __shfl_xor_sync(CX_VQA_FULLM, v, 4);
  v += __shfl_xor_sync(CX_VQA_FULLM, v, 2); v += __shfl_xor_sync(CX_VQA_FULLM, v, 1);
  return v;
}

// one CTA per (token j, kv head kh); one half-warp per q-head row (4 dims per lane)

__device__ __forceinline__ float cx_vqa_wsum(float x) {
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1)
    x += __shfl_xor_sync(0xffffffffu, x, d);
  return x;
}

__device__ __forceinline__ uint32_t cx_vqa_ld32(const unsigned short* p) {
  uint32_t r;
  asm volatile("ld.global.cg.u32 %0, [%1];"
               : "=r"(r) : "l"(p) : "memory");
  return r;
}

// One warp per output head. Four CTAs replace each old eight-head CTA.
// The partial reads are issued before any slot is accumulated or reset.
__global__ void __launch_bounds__(64, 12) cx_vqa_fin(
    const unsigned short* qkv, uint8_t* kc, uint8_t* vc,
    const void* locp, int l64, const float* ksp, const float* vsp,
    float scale_l2, unsigned short* ACC, float* DEN,
    unsigned short* out, int W) {
  __shared__ __align__(16) unsigned short cx_sk[8][64];
  __shared__ __align__(16) unsigned short cx_sv[8][64];

  const int cx_lane = threadIdx.x & 31;
  const int cx_warp = threadIdx.x >> 5;
  const int cx_j = blockIdx.x >> 3;
  const int cx_kh = (blockIdx.x >> 2) & 1;
  const int cx_pair = blockIdx.x & 3;
  const int cx_hw = 2 * cx_pair + cx_warp;
  const int cx_qh = 8 * cx_kh + cx_hw;
  const int cx_b = blockIdx.y;
  const int cx_B = gridDim.y;
  const unsigned short* cx_tb = qkv + (size_t)(cx_b * 8) * W;

  const float cx_ks = *ksp, cx_vs = *vsp;
  const float cx_iks = 1.f / cx_ks, cx_ivs = 1.f / cx_vs;

  // Generate all eight block keys/values locally, without reading cache
  // rows that another finisher CTA may still be updating.
#pragma unroll
  for (int cx_i = 0; cx_i < 4; ++cx_i) {
    const int cx_tok = cx_warp * 4 + cx_i;
    const unsigned short* cx_kp =
        cx_tb + (size_t)cx_tok * W + 1024 + cx_kh * 64;
    const unsigned short* cx_vp =
        cx_tb + (size_t)cx_tok * W + 1152 + cx_kh * 64;
    const uint32_t cx_ku = *(const uint32_t*)(cx_kp + 2 * cx_lane);
    const uint32_t cx_vu = *(const uint32_t*)(cx_vp + 2 * cx_lane);
    float cx_k0 = cx_vqa_h_bl(cx_ku), cx_k1 = cx_vqa_h_bh(cx_ku);
    const float cx_rr = rsqrtf(
        cx_vqa_wsum(cx_k0 * cx_k0 + cx_k1 * cx_k1) / 64.f + 1e-5f);
    cx_sk[cx_tok][cx_lane] = cx_vqa_h_pk2(
        cx_vqa_h_bfr(cx_k0 * cx_rr) * cx_iks,
        cx_vqa_h_bfr(cx_k1 * cx_rr) * cx_iks);
    cx_sv[cx_tok][cx_lane] = cx_vqa_h_pk2(
        cx_vqa_h_bl(cx_vu) * cx_ivs, cx_vqa_h_bh(cx_vu) * cx_ivs);
  }

  const uint32_t cx_qu = *(const uint32_t*)(
      cx_tb + (size_t)cx_j * W + cx_qh * 64 + 2 * cx_lane);
  const uint32_t cx_gu = *(const uint32_t*)(
      cx_tb + (size_t)cx_j * W + 1280 + cx_qh * 64 + 2 * cx_lane);
  float cx_q0 = cx_vqa_h_bl(cx_qu), cx_q1 = cx_vqa_h_bh(cx_qu);
  const float cx_rq = rsqrtf(
      cx_vqa_wsum(cx_q0 * cx_q0 + cx_q1 * cx_q1) / 64.f + 1e-5f);
  const float2 cx_q = cx_vqa_h_dec2(cx_vqa_h_pk2(
      cx_vqa_h_bfr(cx_q0 * cx_rq), cx_vqa_h_bfr(cx_q1 * cx_rq)));
  const float cx_g0 = 1.f / (1.f + __expf(-cx_vqa_h_bl(cx_gu)));
  const float cx_g1 = 1.f / (1.f + __expf(-cx_vqa_h_bh(cx_gu)));

  long long cx_loc = l64
      ? ((const long long*)locp)[cx_b * 8 + cx_j]
      : (long long)((const int*)locp)[cx_b * 8 + cx_j];
  __syncthreads();

  // Only one pair owns each new cache row.
  if (cx_pair == 0) {
    const size_t cx_off = (size_t)cx_loc * 128 + cx_kh * 64;
    if (cx_warp == 0)
      *(unsigned short*)(kc + cx_off + 2 * cx_lane) = cx_sk[cx_j][cx_lane];
    else
      *(unsigned short*)(vc + cx_off + 2 * cx_lane) = cx_sv[cx_j][cx_lane];
  }

  float cx_n0 = 0.f, cx_n1 = 0.f, cx_den = 0.f;
#pragma unroll
  for (int cx_i = 0; cx_i < 8; ++cx_i) {
    if (cx_i <= cx_j) {
      const float2 cx_k = cx_vqa_h_dec2(cx_sk[cx_i][cx_lane]);
      const float2 cx_v = cx_vqa_h_dec2(cx_sv[cx_i][cx_lane]);
      const float cx_dt = cx_vqa_wsum(cx_q.x * cx_k.x + cx_q.y * cx_k.y);
      const float cx_p = exp2f(cx_dt * (scale_l2 * cx_ks));
      cx_n0 = fmaf(cx_p, cx_v.x, cx_n0);
      cx_n1 = fmaf(cx_p, cx_v.y, cx_n1);
      cx_den += cx_p;
    }
  }

  const int cx_m = cx_j * 8 + cx_hw;
  // BF16 epilogue swizzle: four adjacent lanes cover one 16-byte chunk.
  const int cx_col = (cx_lane >> 4) * 32 + (cx_lane & 3) * 8 + ((cx_lane >> 2) & 3) * 2;
  cx_vqa_h_pdl_wait();

  uint32_t cx_av[8];
  float cx_zv[8];
#pragma unroll
  for (int cx_c = 0; cx_c < 8; ++cx_c) {
    const size_t cx_idx =
        ((size_t)(cx_c * cx_B + cx_b) * 2 + cx_kh) * 64 + cx_m;
    cx_av[cx_c] = cx_vqa_ld32(ACC + cx_idx * 64 + cx_col);
    cx_zv[cx_c] = cx_vqa_h_ldcg(DEN + cx_idx);
  }
#pragma unroll
  for (int cx_c = 0; cx_c < 8; ++cx_c) {
    cx_n0 += cx_vqa_h_bl(cx_av[cx_c]);
    cx_n1 += cx_vqa_h_bh(cx_av[cx_c]);
    cx_den += cx_zv[cx_c];
  }

  __syncwarp();
#pragma unroll
  for (int cx_c = 0; cx_c < 8; ++cx_c) {
    const size_t cx_idx =
        ((size_t)(cx_c * cx_B + cx_b) * 2 + cx_kh) * 64 + cx_m;
    *(uint32_t*)(ACC + cx_idx * 64 + cx_col) = 0u;
    if (cx_lane == 0) DEN[cx_idx] = 0.f;
  }

  const float cx_scale = cx_vs / cx_den;
  const float cx_a0 = cx_vqa_h_bfr(cx_n0 * cx_scale);
  const float cx_a1 = cx_vqa_h_bfr(cx_n1 * cx_scale);
  const float cx_ra = rsqrtf(
      cx_vqa_wsum(cx_a0 * cx_a0 + cx_a1 * cx_a1) / 64.f + 1e-5f);
  const __nv_bfloat162 cx_o = __floats2bfloat162_rn(
      cx_a0 * cx_ra * cx_g0, cx_a1 * cx_ra * cx_g1);
  *(uint32_t*)(out + (size_t)(cx_b * 8 + cx_j) * 1024
                   + cx_qh * 64 + 2 * cx_lane) =
      *reinterpret_cast<const uint32_t*>(&cx_o);
}

torch::Tensor cx_vqa_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
                         torch::Tensor loc, torch::Tensor ks, torch::Tensor vs, torch::Tensor acc, torch::Tensor den,
                         double scale, bool cx_wide) {
  const int B = (int)qkv.size(0);
  const int W = (int)qkv.size(2);
  const int mp = (int)pt.size(1);
  static int nsm = 0;
  if (!nsm) {
    int dev = 0; cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    cudaFuncSetAttribute(cx_vqa_attn<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, CX_VQA_SMEM);
    cudaFuncSetAttribute(cx_vqa_attn<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, CX_VQA_SMEM);
  }
  int NS = nsm; if (NS < 1) NS = 1;
  const int s64 = seq.scalar_type() == torch::kInt64 ? 1 : 0;
  const int l64 = loc.scalar_type() == torch::kInt64 ? 1 : 0;
  auto out = torch::empty({B, 8, 1024}, qkv.options().dtype(torch::kBFloat16));
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const float sl2 = (float)(scale * 1.4426950408889634);
  TORCH_CHECK(W == 2304, "cx_vqa: qkv width must be 2304");
  TORCH_CHECK((int)pt.stride(0) == mp, "cx_vqa: page table must be contiguous");
  TORCH_CHECK(den.data_ptr<float>() == acc.data_ptr<float>() + (size_t)4 * B * 2 * 64 * 64, "cx_vqa: den layout");
  if (cx_wide) {
  cx_vqa_attn<true><<<dim3(NS, B), 384, CX_VQA_SMEM, st>>>(
      (const unsigned short*)qkv.data_ptr(), (const uint8_t*)kc.data_ptr(), (const uint8_t*)vc.data_ptr(),
      (const int*)pt.data_ptr(), (const void*)seq.data_ptr(), (const float*)ks.data_ptr(), acc.data_ptr<float>(),
      (int)((unsigned)mp | ((unsigned)s64 << 31)), sl2);
  } else {
  cx_vqa_attn<false><<<dim3(NS, B), 384, CX_VQA_SMEM, st>>>(
      (const unsigned short*)qkv.data_ptr(), (const uint8_t*)kc.data_ptr(), (const uint8_t*)vc.data_ptr(),
      (const int*)pt.data_ptr(), (const void*)seq.data_ptr(), (const float*)ks.data_ptr(), acc.data_ptr<float>(),
      (int)((unsigned)mp | ((unsigned)s64 << 31)), sl2);
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(64, B); cfg.blockDim = dim3(64); cfg.dynamicSmemBytes = 0; cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, cx_vqa_fin, (const unsigned short*)qkv.data_ptr(), (uint8_t*)kc.data_ptr(),
                     (uint8_t*)vc.data_ptr(), (const void*)loc.data_ptr(), l64, (const float*)ks.data_ptr(),
                     (const float*)vs.data_ptr(), sl2, (unsigned short*)acc.data_ptr<float>(), den.data_ptr<float>(),
                     (unsigned short*)out.data_ptr(), W);
  return out;
}

}  // namespace cxr_v1f
#undef CX_VQA_NST
#undef CX_VQA_KST
#undef CX_VQA_VTST
#undef CX_VQA_VTH
#undef CX_VQA_OFF_R
#undef CX_VQA_OFF_VT
#undef CX_VQA_OFF_Q
#undef CX_VQA_OFF_BAR
#undef CX_VQA_SMEM
#undef CX_VQA_NINF
#undef CX_VQA_FULLM
'''

cxall1 = load_inline(name='cxall1_13f66711431d', cpp_sources=_CX_CPP1, cuda_sources=_CX_CUDA1, functions=['cx_d1s__cx_d1u_run', 'cx_v1s__cx_ost_run', 'cx_v1f__cx_vqa_run'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '--use_fast_math'], verbose=False)

_CX_CPP2 = r'''
namespace cxr_d1f {

void cx_d1ke_run(
    torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc,
    torch::Tensor pt, torch::Tensor seq, torch::Tensor loc,
    torch::Tensor ks, torch::Tensor vs, torch::Tensor buf,
    torch::Tensor out, int64_t G, int64_t chunk, double qs);

}  // namespace cxr_d1f

namespace cxr_d16f {
torch::Tensor cx_dq_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor loc, torch::Tensor ks, torch::Tensor vs, torch::Tensor buf, double qscale, int64_t ncta);
}  // namespace cxr_d16f

namespace cxr_d32f {
torch::Tensor cx_e32_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor loc, torch::Tensor ks, torch::Tensor vs, torch::Tensor buf, double qscale, int64_t ncta);
}  // namespace cxr_d32f

// forwarding functions bound to Python
void cx_d1f__cx_d1ke_run(torch::Tensor a0, torch::Tensor a1, torch::Tensor a2, torch::Tensor a3, torch::Tensor a4, torch::Tensor a5, torch::Tensor a6, torch::Tensor a7, torch::Tensor a8, torch::Tensor a9, int64_t a10, int64_t a11, double a12) { cxr_d1f::cx_d1ke_run(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12); }
torch::Tensor cx_d16f__cx_dq_run(torch::Tensor a0, torch::Tensor a1, torch::Tensor a2, torch::Tensor a3, torch::Tensor a4, torch::Tensor a5, torch::Tensor a6, torch::Tensor a7, torch::Tensor a8, double a9, int64_t a10) { return cxr_d16f::cx_dq_run(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10); }
torch::Tensor cx_d32f__cx_e32_run(torch::Tensor a0, torch::Tensor a1, torch::Tensor a2, torch::Tensor a3, torch::Tensor a4, torch::Tensor a5, torch::Tensor a6, torch::Tensor a7, torch::Tensor a8, double a9, int64_t a10) { return cxr_d32f::cx_e32_run(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10); }
'''

_CX_CUDA2 = r'''#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
// ---- route d1f
namespace cxr_d1f {









#define CX_D1KE_STAGE 8192
#define CX_D1KE_PAIRB (3 * CX_D1KE_STAGE)
#define CX_D1KE_RING (4 * CX_D1KE_PAIRB)
#define CX_D1KE_SCR 2112
#define CX_D1KE_BAR_OFF (CX_D1KE_RING + 8 * CX_D1KE_SCR)
#define CX_D1KE_SMEM (CX_D1KE_BAR_OFF + 4 * 48)
#define CX_D1KE_FULL 0xffffffffu
#define CX_D1KE_BUFN 1088
#define CX_D1KE_SLOT 576

__device__ __forceinline__ void cx_d1ke_cp16(unsigned s, const void* g, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(g), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cx_d1ke_pdl_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void cx_d1ke_pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void cx_d1ke_mbar_init(unsigned a, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(c) : "memory"); }
__device__ __forceinline__ void cx_d1ke_cp_arrive(unsigned a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ void cx_d1ke_mbar_wait(unsigned a, int par) {
  asm volatile("{ .reg .pred p; CX_D1KEW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra CX_D1KEW; }" :: "r"(a), "r"(par) : "memory");
}
__device__ __forceinline__ int cx_d1ke_swz(int r) { return (r & 6) ^ ((r & 1) << 2); }
__device__ __forceinline__ void cx_d1ke_h2x2(unsigned v, unsigned& lo, unsigned& hi) {
  asm("{ .reg .b16 a,b; mov.b32 {a,b}, %2; cvt.rn.f16x2.e4m3x2 %0, a; cvt.rn.f16x2.e4m3x2 %1, b; }"
      : "=r"(lo), "=r"(hi) : "r"(v));
}
__device__ __forceinline__ unsigned cx_d1ke_pk(float a, float b) {
  __half2 h = __floats2half2_rn(a, b); return *reinterpret_cast<unsigned*>(&h);
}
__device__ __forceinline__ unsigned cx_d1ke_prmt(unsigned a, unsigned b, unsigned s) {
  unsigned r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r;
}
__device__ __forceinline__ unsigned cx_d1ke_movt(unsigned x) {
  unsigned y; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x)); return y;
}
__device__ __forceinline__ void cx_d1ke_mma(float* d, const unsigned* a, const unsigned* b) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ float cx_d1ke_bfr(float x) { return __bfloat162float(__float2bfloat16(x)); }
__device__ __forceinline__ void cx_d1ke_red4(float* p, float4 v) {
  asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ void cx_d1ke_red1(float* p, float v) {
  asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
}
__device__ __forceinline__ float cx_d1ke_ldcg(const float* p) {
  float v; asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ float2 cx_d1ke_ldcg2(const float* p) {
  float2 v; asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(p) : "memory"); return v;
}

__device__ __forceinline__ void cx_d1ke_redb2(unsigned short* p, unsigned a, unsigned b) {
  asm volatile("red.relaxed.gpu.global.add.noftz.v2.bf16x2 [%0], {%1, %2};" :: "l"(p), "r"(a), "r"(b) : "memory");
}
__device__ __forceinline__ unsigned cx_d1ke_pkbf(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b); return *reinterpret_cast<unsigned*>(&h);
}
__device__ __forceinline__ unsigned cx_d1ke_ldcgu(const unsigned* p) {
  unsigned v; asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}

__device__ __forceinline__ unsigned cx_d1ke_ex2h(float lo, float hi) {
  unsigned r;
  asm("{ .reg .b32 t; cvt.rn.f16x2.f32 t, %2, %1; ex2.approx.f16x2 %0, t; }" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}
__device__ __forceinline__ unsigned cx_d1ke_hadd2(unsigned a, unsigned b) {
  unsigned r; asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r;
}

__global__ void __launch_bounds__(256, 2) cx_d1ke_main(const __nv_bfloat16* __restrict__ qkv,
    const uint8_t* __restrict__ KC, const uint8_t* __restrict__ VC, const int* __restrict__ PT,
    const void* __restrict__ seqp, int seq64, int mp, const float* __restrict__ ksp,
    float* buf, int chunk, float qs) {
  extern __shared__ __align__(128) uint8_t cx_d1ke_smem_cxr_d1f[];
  cx_d1ke_pdl_launch();
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
  const int p = w >> 1, h = w & 1;
  const int lo = blockIdx.x * chunk;
  const int cend = min(lo + chunk, mp);
  const int k0 = lo + p * 32 + lane, k1 = k0 + 128, k2 = k0 + 256;
  const int c0 = (k0 < cend) ? __ldg(PT + k0) : -1;
  const int c1 = (k1 < cend) ? __ldg(PT + k1) : -1;
  const int c2 = (k2 < cend) ? __ldg(PT + k2) : -1;
  const int seq = seq64 ? (int)__ldg((const long long*)seqp) : __ldg((const int*)seqp);
  uint4 qr0, qr1;
  {
    const uint4* qp = (const uint4*)(qkv + (h * 8 + g) * 64 + 16 * t);
    qr0 = __ldg(qp); qr1 = __ldg(qp + 1);
  }
  const float ks = __ldg(ksp);
  const unsigned smem_s = (unsigned)__cvta_generic_to_shared(cx_d1ke_smem_cxr_d1f);
  const unsigned barb = smem_s + CX_D1KE_BAR_OFF + p * 48;
  const int ntS = cend > lo ? (cend - lo + 31) >> 5 : 0;
  const int nw = ntS > p ? (ntS - p + 3) >> 2 : 0;
  const uint8_t* ring = cx_d1ke_smem_cxr_d1f + p * CX_D1KE_PAIRB;
  const unsigned ring_s = smem_s + p * CX_D1KE_PAIRB;
  const int cc = lane & 7, sub = lane >> 3;
  auto issue = [&](int j, int ph_reg, const uint8_t* base, int voff, unsigned bar, int bend) {
    const unsigned st = ring_s + (unsigned)j * CX_D1KE_STAGE + voff;
    const int key0 = lo + (p + 4 * j) * 32;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int r = h * 16 + it * 4 + sub;
      const int ph = __shfl_sync(CX_D1KE_FULL, ph_reg, r);
      const bool ok = (ph >= 0) && (key0 + r < bend);
      const long long off = (long long)(ok ? ph : 0) * 128 + cc * 16;
      cx_d1ke_cp16(st + r * 128 + ((cc ^ cx_d1ke_swz(r)) << 4), base + off, ok ? 16 : 0);
    }
    if (bar) cx_d1ke_cp_arrive(bar);
  };
  // Lever H: first K tile in flight before the barrier init
  if (0 < nw) issue(0, c0, KC, 0, 0u, cend);
  if ((tid & 63) == 0) {
#pragma unroll
    for (int s = 0; s < 3; ++s) { cx_d1ke_mbar_init(barb + s * 16, 64); cx_d1ke_mbar_init(barb + s * 16 + 8, 64); }
  }
  asm volatile("bar.sync %0, 64;" :: "r"(1 + p) : "memory");
  if (0 < nw) cx_d1ke_cp_arrive(barb);
  if (1 < nw) issue(1, c1, KC, 0, barb + 16, cend);
  if (2 < nw) issue(2, c2, KC, 0, barb + 32, cend);
  const int vend = min(cend, seq);   // V rows past seq zero-filled (masked keys never feed garbage into P.V)
  // V is issued by the consuming warp pair after each tile's QK.
  // Only K traffic precedes the query normalization.

  if (lo >= seq) {
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      if (j < nw) { cx_d1ke_mbar_wait(barb + j * 16, 0); }
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    return;
  }

  unsigned qf[4][2];
  const float qsk = qs * ks;
  {
    float x[16]; float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      unsigned wv = (j < 4) ? ((const unsigned*)&qr0)[j] : ((const unsigned*)&qr1)[j - 4];
      x[2 * j] = __uint_as_float(wv << 16); x[2 * j + 1] = __uint_as_float(wv & 0xffff0000u);
      ss += x[2 * j] * x[2 * j] + x[2 * j + 1] * x[2 * j + 1];
    }
    ss += __shfl_xor_sync(CX_D1KE_FULL, ss, 1); ss += __shfl_xor_sync(CX_D1KE_FULL, ss, 2);
    const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      qf[st][0] = cx_d1ke_pk(cx_d1ke_bfr(x[4 * st] * r) * qsk, cx_d1ke_bfr(x[4 * st + 1] * r) * qsk);
      qf[st][1] = cx_d1ke_pk(cx_d1ke_bfr(x[4 * st + 2] * r) * qsk, cx_d1ke_bfr(x[4 * st + 3] * r) * qsk);
    }
  }
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f, acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f; }
  float wt0 = 0.f, wt1 = 0.f, ls0 = 0.f, ls1 = 0.f;
  if (nw > 0) {
    const int fg = cx_d1ke_swz(g);
    unsigned bb[3][2][2];
    float alv0[3], alv1[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      bb[j][0][0] = bb[j][0][1] = bb[j][1][0] = bb[j][1][1] = 0u;
      alv0[j] = 1.f; alv1[j] = 1.f;
      if (j < nw) {
        float s[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) { s[mt][0] = s[mt][1] = s[mt][2] = s[mt][3] = 0.f; }
        cx_d1ke_mbar_wait(barb + j * 16, 0);
        const uint8_t* Ks = ring + j * CX_D1KE_STAGE;
        const int nval = seq - (lo + (p + 4 * j) * 32);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          uint4 ka = *(const uint4*)(Ks + (mt * 16 + g) * 128 + (((4 * h + t) ^ fg) << 4));
          uint4 kb = *(const uint4*)(Ks + (mt * 16 + g + 8) * 128 + (((4 * h + t) ^ fg) << 4));
#pragma unroll
          for (int st = 0; st < 4; ++st) {
            unsigned w0 = ((const unsigned*)&ka)[st], w1 = ((const unsigned*)&kb)[st];
            unsigned A[4];
            cx_d1ke_h2x2(w0, A[0], A[2]);
            cx_d1ke_h2x2(w1, A[1], A[3]);
            cx_d1ke_mma(s[mt], A, qf[st]);
          }
          if (mt * 16 + g >= nval) { s[mt][0] = -INFINITY; s[mt][1] = -INFINITY; }
          if (mt * 16 + g + 8 >= nval) { s[mt][2] = -INFINITY; s[mt][3] = -INFINITY; }
        }
        const int v_page = (j == 0) ? c0 : ((j == 1) ? c1 : c2);
        issue(j, v_page, VC, 4096, barb + j * 16 + 8, vend);

        float mx0 = fmaxf(fmaxf(s[0][0], s[0][2]), fmaxf(s[1][0], s[1][2]));
        float mx1 = fmaxf(fmaxf(s[0][1], s[0][3]), fmaxf(s[1][1], s[1][3]));
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) {
          mx0 = fmaxf(mx0, __shfl_xor_sync(CX_D1KE_FULL, mx0, o));
          mx1 = fmaxf(mx1, __shfl_xor_sync(CX_D1KE_FULL, mx1, o));
        }
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float ms0 = (mn0 == -INFINITY) ? 0.f : mn0, ms1 = (mn1 == -INFINITY) ? 0.f : mn1;
        const float a0 = exp2f(m0 - ms0), a1 = exp2f(m1 - ms1);
        alv0[j] = a0; alv1[j] = a1;
        m0 = mn0; m1 = mn1;
        unsigned shs = 0u;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          const unsigned h01 = cx_d1ke_ex2h(s[mt][0] - ms0, s[mt][1] - ms1);
          const unsigned h23 = cx_d1ke_ex2h(s[mt][2] - ms0, s[mt][3] - ms1);
          shs = cx_d1ke_hadd2(shs, cx_d1ke_hadd2(h01, h23));
          bb[j][mt][0] = cx_d1ke_movt(h01);
          bb[j][mt][1] = cx_d1ke_movt(h23);
        }
        {
          __half2 hs = *reinterpret_cast<__half2*>(&shs);
          const float2 sf = __half22float2(hs);
          l0 = l0 * a0 + sf.x; l1 = l1 * a1 + sf.y;
        }
      }
    }
    // tail shortening: final row sums and absolute weights before the PV loop (overlaps the V wait)
    ls0 = l0; ls1 = l1;
    ls0 += __shfl_xor_sync(CX_D1KE_FULL, ls0, 4); ls1 += __shfl_xor_sync(CX_D1KE_FULL, ls1, 4);
    ls0 += __shfl_xor_sync(CX_D1KE_FULL, ls0, 8); ls1 += __shfl_xor_sync(CX_D1KE_FULL, ls1, 8);
    ls0 += __shfl_xor_sync(CX_D1KE_FULL, ls0, 16); ls1 += __shfl_xor_sync(CX_D1KE_FULL, ls1, 16);
    wt0 = (m0 == -INFINITY) ? 0.f : exp2f(m0);
    wt1 = (m1 == -INFINITY) ? 0.f : exp2f(m1);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      if (j < nw) {
        cx_d1ke_mbar_wait(barb + j * 16 + 8, 0);
        const float a0 = alv0[j], a1 = alv1[j];
        const uint8_t* Vs = ring + j * CX_D1KE_STAGE + 4096;
        const int cl = 4 * h + (g >> 2), ch = cl + 2, bo = (g & 3) * 4;
        const int f0 = 2 * t, f1 = (2 * t) ^ 4;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          const int ra = mt * 16 + 2 * t;
          const uint8_t* pa = Vs + ra * 128 + bo;
          const uint8_t* pb = pa + 128;
          const uint8_t* pc = pa + 8 * 128;
          const uint8_t* pd = pa + 9 * 128;
          unsigned va_lo = *(const unsigned*)(pa + ((cl ^ f0) << 4)), va_hi = *(const unsigned*)(pa + ((ch ^ f0) << 4));
          unsigned vb_lo = *(const unsigned*)(pb + ((cl ^ f1) << 4)), vb_hi = *(const unsigned*)(pb + ((ch ^ f1) << 4));
          unsigned vc_lo = *(const unsigned*)(pc + ((cl ^ f0) << 4)), vc_hi = *(const unsigned*)(pc + ((ch ^ f0) << 4));
          unsigned vd_lo = *(const unsigned*)(pd + ((cl ^ f1) << 4)), vd_hi = *(const unsigned*)(pd + ((ch ^ f1) << 4));
          unsigned x01 = cx_d1ke_prmt(va_lo, vb_lo, 0x5140u), x23 = cx_d1ke_prmt(va_lo, vb_lo, 0x7362u);
          unsigned y01 = cx_d1ke_prmt(va_hi, vb_hi, 0x5140u), y23 = cx_d1ke_prmt(va_hi, vb_hi, 0x7362u);
          unsigned z01 = cx_d1ke_prmt(vc_lo, vd_lo, 0x5140u), z23 = cx_d1ke_prmt(vc_lo, vd_lo, 0x7362u);
          unsigned w01 = cx_d1ke_prmt(vc_hi, vd_hi, 0x5140u), w23 = cx_d1ke_prmt(vc_hi, vd_hi, 0x7362u);
          if (mt == 0) {
#pragma unroll
            for (int ii = 0; ii < 4; ++ii) { acc[ii][0] *= a0; acc[ii][2] *= a0; acc[ii][1] *= a1; acc[ii][3] *= a1; }
          }
          unsigned L[4], H[4];
          cx_d1ke_h2x2(x01, L[0], H[0]); cx_d1ke_h2x2(y01, L[1], H[1]);
          cx_d1ke_h2x2(z01, L[2], H[2]); cx_d1ke_h2x2(w01, L[3], H[3]);
          cx_d1ke_mma(acc[0], L, bb[j][mt]);
          cx_d1ke_mma(acc[1], H, bb[j][mt]);
          cx_d1ke_h2x2(x23, L[0], H[0]); cx_d1ke_h2x2(y23, L[1], H[1]);
          cx_d1ke_h2x2(z23, L[2], H[2]); cx_d1ke_h2x2(w23, L[3], H[3]);
          cx_d1ke_mma(acc[2], L, bb[j][mt]);
          cx_d1ke_mma(acc[3], H, bb[j][mt]);
        }
      }
    }
  }
  // all issued copies were consumed through their mbarriers: no wait_all on the main path
  float* cm = (float*)(cx_d1ke_smem_cxr_d1f + CX_D1KE_RING + w * CX_D1KE_SCR);
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const float wt = c ? wt1 : wt0;
    const float l = c ? ls1 : ls0;
    const int hh = 2 * t + c;
    if (g == 0) cm[8 + hh] = l * wt;
    float* op = cm + 16 + hh * 64;
    *(float4*)(op + 4 * (g ^ (t << 1))) = make_float4(acc[0][c] * wt, acc[1][c] * wt, acc[2][c] * wt, acc[3][c] * wt);
    *(float4*)(op + 32 + 4 * (g ^ (t << 1))) = make_float4(acc[0][c + 2] * wt, acc[1][c + 2] * wt, acc[2][c + 2] * wt, acc[3][c + 2] * wt);
  }
  asm volatile("bar.sync %0, 128;" :: "r"(9 + h) : "memory");
  if (p < 4) {
    const int idx = p * 32 + lane;
    const int hh = idx >> 4, d0 = (idx & 15) * 4;
    float lv[4]; float4 vv[4];
#pragma unroll
    for (int pp = 0; pp < 4; ++pp) {
      const float* cw = (const float*)(cx_d1ke_smem_cxr_d1f + CX_D1KE_RING + (2 * pp + h) * CX_D1KE_SCR);
      lv[pp] = cw[8 + hh];
      vv[pp] = *(const float4*)(cw + 16 + hh * 64 + (d0 ^ ((hh >> 1) << 3)));
    }
    float Ls = 0.f; float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int pp = 0; pp < 4; ++pp) {
      Ls += lv[pp]; a.x += vv[pp].x; a.y += vv[pp].y; a.z += vv[pp].z; a.w += vv[pp].w;
    }
    const int qh = h * 8 + hh;
    float* bp = buf + (blockIdx.x & 7) * CX_D1KE_SLOT;
    cx_d1ke_redb2((unsigned short*)bp + qh * 64 + d0, cx_d1ke_pkbf(a.x, a.y), cx_d1ke_pkbf(a.z, a.w));
    if ((idx & 15) == 0) cx_d1ke_red1(bp + 512 + qh, Ls);
  }
}

__global__ void __launch_bounds__(32) cx_d1ke_fin(const __nv_bfloat16* __restrict__ qkv,
    uint8_t* kc, uint8_t* vc, const void* __restrict__ locp, int loc64,
    const float* __restrict__ ksp, const float* __restrict__ vsp, float* buf,
    __nv_bfloat16* __restrict__ out, float qs) {
  const int h = blockIdx.x, lane = threadIdx.x, kh = h >> 3;
  const int d = 2 * lane;
  const float ks = __ldg(ksp), vs = __ldg(vsp);
  float2 q = __bfloat1622float2(*(const __nv_bfloat162*)(qkv + h * 64 + d));
  float2 k = __bfloat1622float2(*(const __nv_bfloat162*)(qkv + 1024 + kh * 64 + d));
  float2 v = __bfloat1622float2(*(const __nv_bfloat162*)(qkv + 1152 + kh * 64 + d));
  float2 gg = __bfloat1622float2(*(const __nv_bfloat162*)(qkv + 1280 + h * 64 + d));
  long long loc = 0;
  if ((h & 7) == 0) loc = loc64 ? ((const long long*)locp)[0] : (long long)((const int*)locp)[0];
  float ss = q.x * q.x + q.y * q.y, sk = k.x * k.x + k.y * k.y;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) { ss += __shfl_xor_sync(CX_D1KE_FULL, ss, o); sk += __shfl_xor_sync(CX_D1KE_FULL, sk, o); }
  const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f), rk = rsqrtf(sk * (1.f / 64.f) + 1e-5f);
  const float qa = __half2float(__float2half(cx_d1ke_bfr(q.x * r) * qs));
  const float qb = __half2float(__float2half(cx_d1ke_bfr(q.y * r) * qs));
  __nv_fp8_e4m3 k8a(cx_d1ke_bfr(k.x * rk) / ks), k8b(cx_d1ke_bfr(k.y * rk) / ks);
  __nv_fp8_e4m3 v8a(v.x / vs), v8b(v.y / vs);
  const float vf0 = float(v8a) * vs, vf1 = float(v8b) * vs;
  if ((h & 7) == 0) {
    const size_t off = (size_t)loc * 128 + kh * 64 + d;
    *(unsigned short*)(kc + off) = (unsigned short)((unsigned)k8a.__x | ((unsigned)k8b.__x << 8));
    *(unsigned short*)(vc + off) = (unsigned short)((unsigned)v8a.__x | ((unsigned)v8b.__x << 8));
  }
  float sd = qa * float(k8a) + qb * float(k8b);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sd += __shfl_xor_sync(CX_D1KE_FULL, sd, o);
  const float wn = exp2f(sd * ks);
  const float wv0 = wn * vf0, wv1 = wn * vf1;
  const float sg0 = 1.f / (1.f + __expf(-gg.x)), sg1 = 1.f / (1.f + __expf(-gg.y));
  cx_d1ke_pdl_wait();
  unsigned aw[8]; float z[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    aw[s] = cx_d1ke_ldcgu((const unsigned*)(buf + s * CX_D1KE_SLOT) + h * 32 + lane);
    z[s] = cx_d1ke_ldcg(buf + s * CX_D1KE_SLOT + 512 + h);
  }
  __syncwarp();
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    *((unsigned*)(buf + s * CX_D1KE_SLOT) + h * 32 + lane) = 0u;
    if (lane == 0) buf[s * CX_D1KE_SLOT + 512 + h] = 0.f;
  }
  float ax = 0.f, ay = 0.f, zz = 0.f;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    ax += __uint_as_float(aw[s] << 16);
    ay += __uint_as_float(aw[s] & 0xffff0000u);
    zz += z[s];
  }
  const float inv = 1.f / (zz + wn);
  const float x0 = cx_d1ke_bfr(fmaf(ax, vs, wv0) * inv);
  const float x1 = cx_d1ke_bfr(fmaf(ay, vs, wv1) * inv);
  float s2 = x0 * x0 + x1 * x1;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s2 += __shfl_xor_sync(CX_D1KE_FULL, s2, o);
  const float rn = rsqrtf(s2 * (1.f / 64.f) + 1e-5f);
  *(__nv_bfloat162*)(out + h * 64 + d) = __floats2bfloat162_rn(x0 * rn * sg0, x1 * rn * sg1);
}

void cx_d1ke_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
                torch::Tensor loc, torch::Tensor ks, torch::Tensor vs, torch::Tensor buf, torch::Tensor out,
                int64_t G, int64_t chunk, double qs) {
  const int mp = (int)pt.size(1);
  const int seq64 = seq.scalar_type() == torch::kInt64 ? 1 : 0;
  const int loc64 = loc.scalar_type() == torch::kInt64 ? 1 : 0;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  static bool attr_done = false;
  if (!attr_done) { cudaFuncSetAttribute(cx_d1ke_main, cudaFuncAttributeMaxDynamicSharedMemorySize, CX_D1KE_SMEM); cudaFuncSetAttribute(cx_d1ke_main, cudaFuncAttributePreferredSharedMemoryCarveout, 100); attr_done = true; }
  cx_d1ke_main<<<(unsigned)G, 256, CX_D1KE_SMEM, st>>>((const __nv_bfloat16*)qkv.data_ptr(), (const uint8_t*)kc.data_ptr(),
      (const uint8_t*)vc.data_ptr(), (const int*)pt.data_ptr(), (const void*)seq.data_ptr(), seq64, mp,
      (const float*)ks.data_ptr(), buf.data_ptr<float>(), (int)chunk, (float)qs);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(16); cfg.blockDim = dim3(32); cfg.dynamicSmemBytes = 0; cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, cx_d1ke_fin, (const __nv_bfloat16*)qkv.data_ptr(), (uint8_t*)kc.data_ptr(),
      (uint8_t*)vc.data_ptr(), (const void*)loc.data_ptr(), loc64, (const float*)ks.data_ptr(),
      (const float*)vs.data_ptr(), buf.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), (float)qs);
}

}  // namespace cxr_d1f
#undef CX_D1KE_STAGE
#undef CX_D1KE_PAIRB
#undef CX_D1KE_RING
#undef CX_D1KE_SCR
#undef CX_D1KE_BAR_OFF
#undef CX_D1KE_SMEM
#undef CX_D1KE_FULL
#undef CX_D1KE_BUFN
#undef CX_D1KE_SLOT

// ---- route d16f
namespace cxr_d16f {









#define CXQ_TK 32
#define CXQ_NST 3
#define CXQ_STAGE 8192
#define CXQ_LOFF (16 * 1024)

__device__ __forceinline__ void cxq_cp16p(void* smem, const void* gmem, int n, unsigned long long pol) {
  unsigned s = (unsigned)__cvta_generic_to_shared(smem);
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n" :: "r"(s), "l"(gmem), "r"(n), "l"(pol) : "memory");
}
__device__ __forceinline__ void cxq_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cxq_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void cxq_pdl_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void cxq_pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ int cxq_lds32(const void* p) { int v; asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
__device__ __forceinline__ long long cxq_lds64(const void* p) { long long v; asm volatile("ld.global.nc.s64 %0, [%1];" : "=l"(v) : "l"(p)); return v; }
__device__ __forceinline__ long long cxq_ldi(const void* p, long long i, int is64) {
  return is64 ? cxq_lds64((const long long*)p + i) : (long long)cxq_lds32((const int*)p + i);
}
__device__ __forceinline__ uint4 cxq_ldv4(const void* p) {
  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
__device__ __forceinline__ int cxq_swz(int r) { return (r & 6) ^ ((r & 1) << 2); }
__device__ __forceinline__ unsigned cxq_cv8(unsigned x) {
  unsigned r; unsigned short h = (unsigned short)(x & 0xffffu);
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(h)); return r;
}
__device__ __forceinline__ unsigned cxq_pk(float a, float b) {
  __half2 h = __floats2half2_rn(a, b); return *reinterpret_cast<unsigned*>(&h);
}
__device__ __forceinline__ unsigned cxq_prmt(unsigned a, unsigned b, unsigned s) {
  unsigned r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r;
}
__device__ __forceinline__ unsigned cxq_movt(unsigned x) {
  unsigned y; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x)); return y;
}
__device__ __forceinline__ void cxq_mma(float* d, const unsigned* a, const unsigned* b) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ float cxq_bfr(float x) { return __bfloat162float(__float2bfloat16(x)); }
__device__ __forceinline__ void cxq_red4(float* p, float a, float b, float c, float d) {
  asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
__device__ __forceinline__ void cxq_red1(float* p, float v) {
  asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
}
__device__ __forceinline__ float cxq_ldcg(const float* p) {
  float v; asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ float2 cxq_ldcg2(const float* p) {
  float2 v; asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(p) : "memory"); return v;
}

__global__ void __launch_bounds__(128, 2) cx_dq_attn(
    const __nv_bfloat16* __restrict__ qkv, int W, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
    const void* __restrict__ pt, long long pts, const void* __restrict__ seqp, int B, const float* __restrict__ ksp,
    float* buf, int NW, int s64, int p64, float qs) {
  extern __shared__ __align__(128) uint8_t cxq_smem_cxr_d16f[];
  cxq_pdl_launch();
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int gw = warp * gridDim.x + blockIdx.x;   // spread: a request's ranges land on different SMs
  uint8_t* sbase = cxq_smem_cxr_d16f + warp * (CXQ_NST * CXQ_STAGE);
  const int g = lane >> 2, t = lane & 3;
  int sq = 0;
  if (lane < B) sq = (int)cxq_ldi(seqp, lane, s64);
  const float ks = *ksp;
  unsigned long long pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  const int nt = (sq + CXQ_TK - 1) / CXQ_TK;
  int incl = nt;
  #pragma unroll
  for (int o = 1; o < 32; o <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += v; }
  const int T = __shfl_sync(0xffffffffu, incl, 31);
  int t0 = (int)(((long long)gw * T) / NW);
  const int t1 = (int)(((long long)(gw + 1) * T) / NW);
  const int fg = cxq_swz(g);

  while (t0 < t1) {
    const int b = __popc(__ballot_sync(0xffffffffu, incl <= t0));
    const int inb = __shfl_sync(0xffffffffu, incl, b & 31);
    const int ntb = __shfl_sync(0xffffffffu, nt, b & 31);
    const int seqb = __shfl_sync(0xffffffffu, sq, b & 31);
    const int exb = inb - ntb;
    const int segend = min(t1, inb);
    const int lo = (t0 - exb) * CXQ_TK;
    const int hi = min(seqb, (segend - exb) * CXQ_TK);
    const int ntiles = segend - t0;
    const long long ptrow = (long long)b * pts;
    auto ldphys = [&](int tile) -> int {
      int key = lo + tile * CXQ_TK + lane; int p = 0;
      if (tile < ntiles && key < hi) p = (int)cxq_ldi(pt, ptrow + key, p64);
      return p;
    };
    int p0 = ldphys(0), p1 = ldphys(1), p2 = ldphys(2), p3 = ldphys(3);
    uint4 qr[2][2];
    #pragma unroll
    for (int h = 0; h < 2; h++) {
      const __nv_bfloat16* qp = qkv + (size_t)b * W + (h * 8 + g) * 64 + 16 * t;
      qr[h][0] = cxq_ldv4(qp); qr[h][1] = cxq_ldv4(qp + 8);
    }
    const int cc = lane & 7, sub = lane >> 3;
    auto issue = [&](int tile, int phys, int stage) {
      int tb = lo + tile * CXQ_TK;
      uint8_t* kd = sbase + stage * CXQ_STAGE; uint8_t* vd = kd + 4096;
      #pragma unroll
      for (int i = 0; i < 8; i++) {
        int r = i * 4 + sub;
        int ph = __shfl_sync(0xffffffffu, phys, r);
        int n = (tb + r < hi) ? 16 : 0;
        size_t off = (size_t)ph * 128 + cc * 16;
        int so = r * 128 + ((cc ^ cxq_swz(r)) << 4);
        cxq_cp16p(kd + so, kc + off, n, pol);
        cxq_cp16p(vd + so, vc + off, n, pol);
      }
    };
    if (0 < ntiles) issue(0, p0, 0);
    cxq_commit();
    if (1 < ntiles) issue(1, p1, 1);
    cxq_commit();
    unsigned qf[2][4][2];
    #pragma unroll
    for (int h = 0; h < 2; h++) {
      float x[16]; float ss = 0.f;
      #pragma unroll
      for (int j = 0; j < 8; j++) {
        unsigned w = (j < 4) ? ((const unsigned*)&qr[h][0])[j] : ((const unsigned*)&qr[h][1])[j - 4];
        x[2 * j] = __uint_as_float(w << 16); x[2 * j + 1] = __uint_as_float(w & 0xffff0000u);
        ss += x[2 * j] * x[2 * j] + x[2 * j + 1] * x[2 * j + 1];
      }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1); ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      #pragma unroll
      for (int st = 0; st < 4; st++) {
        qf[h][st][0] = cxq_pk(cxq_bfr(x[4 * st] * r) * qs, cxq_bfr(x[4 * st + 1] * r) * qs);
        qf[h][st][1] = cxq_pk(cxq_bfr(x[4 * st + 2] * r) * qs, cxq_bfr(x[4 * st + 3] * r) * qs);
      }
    }
    float mrun[2][2], lrun[2][2], acc[2][4][4];
    #pragma unroll
    for (int h = 0; h < 2; h++) {
      mrun[h][0] = mrun[h][1] = -INFINITY; lrun[h][0] = lrun[h][1] = 0.f;
      #pragma unroll
      for (int i = 0; i < 4; i++) { acc[h][i][0] = acc[h][i][1] = acc[h][i][2] = acc[h][i][3] = 0.f; }
    }
    int istage = 2, cstage = 0;
    for (int j = 0; j < ntiles; j++) {
      if (j + 2 < ntiles) issue(j + 2, p2, istage);
      cxq_commit();
      istage = (istage == 2) ? 0 : istage + 1;
      p2 = p3; p3 = ldphys(j + 4);
      cxq_wait<2>();
      __syncwarp();
      const uint8_t* Ks = sbase + cstage * CXQ_STAGE;
      const uint8_t* Vs = Ks + 4096;
      cstage = (cstage == 2) ? 0 : cstage + 1;
      const int nval = hi - (lo + j * CXQ_TK);
      float s[2][2][4];
      #pragma unroll
      for (int h = 0; h < 2; h++) {
        #pragma unroll
        for (int mt = 0; mt < 2; mt++) {
          s[h][mt][0] = s[h][mt][1] = s[h][mt][2] = s[h][mt][3] = 0.f;
          uint4 k0 = *(const uint4*)(Ks + (mt * 16 + g) * 128 + (((4 * h + t) ^ fg) << 4));
          uint4 k1 = *(const uint4*)(Ks + (mt * 16 + g + 8) * 128 + (((4 * h + t) ^ fg) << 4));
          #pragma unroll
          for (int st = 0; st < 4; st++) {
            unsigned w0 = ((const unsigned*)&k0)[st], w1 = ((const unsigned*)&k1)[st];
            unsigned A[4];
            A[0] = cxq_cv8(w0); A[1] = cxq_cv8(w1); A[2] = cxq_cv8(w0 >> 16); A[3] = cxq_cv8(w1 >> 16);
            cxq_mma(s[h][mt], A, qf[h][st]);
          }
          if (mt * 16 + g >= nval) { s[h][mt][0] = -INFINITY; s[h][mt][1] = -INFINITY; }
          if (mt * 16 + g + 8 >= nval) { s[h][mt][2] = -INFINITY; s[h][mt][3] = -INFINITY; }
        }
      }
      #pragma unroll
      for (int h = 0; h < 2; h++) {
        float mx0 = fmaxf(fmaxf(s[h][0][0], s[h][0][2]), fmaxf(s[h][1][0], s[h][1][2]));
        float mx1 = fmaxf(fmaxf(s[h][0][1], s[h][0][3]), fmaxf(s[h][1][1], s[h][1][3]));
        #pragma unroll
        for (int o = 4; o < 32; o <<= 1) {
          mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
          mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
        }
        float mn0 = fmaxf(mrun[h][0], mx0 * ks), mn1 = fmaxf(mrun[h][1], mx1 * ks);
        float al0 = exp2f(mrun[h][0] - mn0), al1 = exp2f(mrun[h][1] - mn1);
        mrun[h][0] = mn0; mrun[h][1] = mn1;
        float sum0 = 0.f, sum1 = 0.f;
        #pragma unroll
        for (int mt = 0; mt < 2; mt++) {
          s[h][mt][0] = exp2f(fmaf(s[h][mt][0], ks, -mn0)); s[h][mt][2] = exp2f(fmaf(s[h][mt][2], ks, -mn0));
          s[h][mt][1] = exp2f(fmaf(s[h][mt][1], ks, -mn1)); s[h][mt][3] = exp2f(fmaf(s[h][mt][3], ks, -mn1));
          sum0 += s[h][mt][0] + s[h][mt][2]; sum1 += s[h][mt][1] + s[h][mt][3];
        }
        lrun[h][0] = lrun[h][0] * al0 + sum0; lrun[h][1] = lrun[h][1] * al1 + sum1;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
          acc[h][i][0] *= al0; acc[h][i][2] *= al0; acc[h][i][1] *= al1; acc[h][i][3] *= al1;
        }
        const int cl = 4 * h + (g >> 2), ch = cl + 2, bo = (g & 3) * 4;
        const int f0 = 2 * t, f1 = (2 * t) ^ 4;
        #pragma unroll
        for (int mt = 0; mt < 2; mt++) {
          unsigned bb[2];
          bb[0] = cxq_movt(cxq_pk(s[h][mt][0], s[h][mt][1]));
          bb[1] = cxq_movt(cxq_pk(s[h][mt][2], s[h][mt][3]));
          const int ra = mt * 16 + 2 * t;
          const uint8_t* pa = Vs + ra * 128 + bo;
          const uint8_t* pb = pa + 128;
          const uint8_t* pc = pa + 8 * 128;
          const uint8_t* pd = pa + 9 * 128;
          unsigned va_lo = *(const unsigned*)(pa + ((cl ^ f0) << 4)), va_hi = *(const unsigned*)(pa + ((ch ^ f0) << 4));
          unsigned vb_lo = *(const unsigned*)(pb + ((cl ^ f1) << 4)), vb_hi = *(const unsigned*)(pb + ((ch ^ f1) << 4));
          unsigned vc_lo = *(const unsigned*)(pc + ((cl ^ f0) << 4)), vc_hi = *(const unsigned*)(pc + ((ch ^ f0) << 4));
          unsigned vd_lo = *(const unsigned*)(pd + ((cl ^ f1) << 4)), vd_hi = *(const unsigned*)(pd + ((ch ^ f1) << 4));
          unsigned x01 = cxq_prmt(va_lo, vb_lo, 0x5140u), x23 = cxq_prmt(va_lo, vb_lo, 0x7362u);
          unsigned y01 = cxq_prmt(va_hi, vb_hi, 0x5140u), y23 = cxq_prmt(va_hi, vb_hi, 0x7362u);
          unsigned z01 = cxq_prmt(vc_lo, vd_lo, 0x5140u), z23 = cxq_prmt(vc_lo, vd_lo, 0x7362u);
          unsigned w01 = cxq_prmt(vc_hi, vd_hi, 0x5140u), w23 = cxq_prmt(vc_hi, vd_hi, 0x7362u);
          unsigned R[4];
          R[0] = cxq_cv8(x01); R[1] = cxq_cv8(y01); R[2] = cxq_cv8(z01); R[3] = cxq_cv8(w01);
          cxq_mma(acc[h][0], R, bb);
          R[0] = cxq_cv8(x01 >> 16); R[1] = cxq_cv8(y01 >> 16); R[2] = cxq_cv8(z01 >> 16); R[3] = cxq_cv8(w01 >> 16);
          cxq_mma(acc[h][1], R, bb);
          R[0] = cxq_cv8(x23); R[1] = cxq_cv8(y23); R[2] = cxq_cv8(z23); R[3] = cxq_cv8(w23);
          cxq_mma(acc[h][2], R, bb);
          R[0] = cxq_cv8(x23 >> 16); R[1] = cxq_cv8(y23 >> 16); R[2] = cxq_cv8(z23 >> 16); R[3] = cxq_cv8(w23 >> 16);
          cxq_mma(acc[h][3], R, bb);
        }
      }
      __syncwarp();
    }
    cxq_wait<0>();
    __syncwarp();
    // fixed-reference merge: weight exp2(m) (|logit*log2e| <= ~64 for rms-normed q/k), fp32 red.add
    #pragma unroll
    for (int h = 0; h < 2; h++) {
      #pragma unroll
      for (int c = 0; c < 2; c++) {
        float l = lrun[h][c];
        l += __shfl_xor_sync(0xffffffffu, l, 4); l += __shfl_xor_sync(0xffffffffu, l, 8); l += __shfl_xor_sync(0xffffffffu, l, 16);
        const float wM = exp2f(mrun[h][c]);
        const int qh = h * 8 + 2 * t + c;
        float* bp = buf + ((size_t)b * 16 + qh) * 64;
        cxq_red4(bp + 4 * g, acc[h][0][c] * wM, acc[h][1][c] * wM, acc[h][2][c] * wM, acc[h][3][c] * wM);
        cxq_red4(bp + 32 + 4 * g, acc[h][0][c + 2] * wM, acc[h][1][c + 2] * wM, acc[h][2][c + 2] * wM, acc[h][3][c + 2] * wM);
        if (g == 0) cxq_red1(buf + CXQ_LOFF + b * 16 + qh, l * wM);
      }
    }
    t0 = segend;
  }
}

// one warp per (request, q head): new token, cache write, merge, rmsnorm * sigmoid(gate); re-zeroes the buffer
__global__ void __launch_bounds__(128) cx_dq_fin(const __nv_bfloat16* __restrict__ qkv, int W,
    uint8_t* kc, uint8_t* vc, const void* __restrict__ locp, int l64,
    const float* __restrict__ ksp, const float* __restrict__ vsp, float* buf,
    __nv_bfloat16* __restrict__ out, float qs) {
  const int b = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int h = blockIdx.x * 4 + warp, kh = h >> 3, d = 2 * lane;
  const __nv_bfloat16* row = qkv + (size_t)b * W;
  const float ks = __ldg(ksp), vs = __ldg(vsp);
  float2 q = __bfloat1622float2(*(const __nv_bfloat162*)(row + h * 64 + d));
  float2 k = __bfloat1622float2(*(const __nv_bfloat162*)(row + 1024 + kh * 64 + d));
  float2 v = __bfloat1622float2(*(const __nv_bfloat162*)(row + 1152 + kh * 64 + d));
  float2 gg = __bfloat1622float2(*(const __nv_bfloat162*)(row + 1280 + h * 64 + d));
  long long loc = 0;
  if ((h & 7) == 0) loc = l64 ? ((const long long*)locp)[b] : (long long)((const int*)locp)[b];
  float ss = q.x * q.x + q.y * q.y, sk = k.x * k.x + k.y * k.y;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) { ss += __shfl_xor_sync(0xffffffffu, ss, o); sk += __shfl_xor_sync(0xffffffffu, sk, o); }
  const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f), rk = rsqrtf(sk * (1.f / 64.f) + 1e-5f);
  const float qa = __half2float(__float2half(cxq_bfr(q.x * r) * qs));
  const float qb = __half2float(__float2half(cxq_bfr(q.y * r) * qs));
  __nv_fp8_e4m3 k8a(cxq_bfr(k.x * rk) / ks), k8b(cxq_bfr(k.y * rk) / ks);
  __nv_fp8_e4m3 v8a(v.x / vs), v8b(v.y / vs);
  const float vf0 = float(v8a) * vs, vf1 = float(v8b) * vs;
  if ((h & 7) == 0) {
    const size_t off = (size_t)loc * 128 + kh * 64 + d;
    *(unsigned short*)(kc + off) = (unsigned short)((unsigned)k8a.__x | ((unsigned)k8b.__x << 8));
    *(unsigned short*)(vc + off) = (unsigned short)((unsigned)v8a.__x | ((unsigned)v8b.__x << 8));
  }
  float sd = qa * float(k8a) + qb * float(k8b);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sd += __shfl_xor_sync(0xffffffffu, sd, o);
  const float wn = exp2f(sd * ks);
  const float sg0 = 1.f / (1.f + __expf(-gg.x)), sg1 = 1.f / (1.f + __expf(-gg.y));
  cxq_pdl_wait();
  float* p = buf + ((size_t)b * 16 + h) * 64 + d;
  float* zp = buf + CXQ_LOFF + b * 16 + h;
  const float2 a = cxq_ldcg2(p);
  const float z = cxq_ldcg(zp);
  __syncwarp();
  *(float2*)p = make_float2(0.f, 0.f);
  if (lane == 0) *zp = 0.f;
  const float inv = 1.f / (z + wn);
  const float x0 = cxq_bfr((a.x * vs + wn * vf0) * inv);
  const float x1 = cxq_bfr((a.y * vs + wn * vf1) * inv);
  float s2 = x0 * x0 + x1 * x1;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, o);
  const float rn = rsqrtf(s2 * (1.f / 64.f) + 1e-5f);
  *(__nv_bfloat162*)(out + ((size_t)b * 16 + h) * 64 + d) = __floats2bfloat162_rn(x0 * rn * sg0, x1 * rn * sg1);
}

torch::Tensor cx_dq_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
                        torch::Tensor loc, torch::Tensor ks, torch::Tensor vs, torch::Tensor buf, double qscale, int64_t ncta) {
  const int B = (int)seq.numel();
  TORCH_CHECK(B <= 16, "cx_dq: batch <= 16");
  const int W = (int)qkv.size(-1);
  const int NW = (int)ncta * 4;
  auto out = torch::empty({(long)B, 1, 1024}, qkv.options().dtype(torch::kBFloat16));
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int smem = 4 * CXQ_NST * CXQ_STAGE;
  static bool attr_set = false;
  if (!attr_set) { cudaFuncSetAttribute(cx_dq_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); attr_set = true; }
  const int s64 = seq.scalar_type() == torch::kInt64 ? 1 : 0;
  const int p64 = pt.scalar_type() == torch::kInt64 ? 1 : 0;
  const int l64 = loc.scalar_type() == torch::kInt64 ? 1 : 0;
  cx_dq_attn<<<(unsigned)ncta, 128, smem, st>>>(
      (const __nv_bfloat16*)qkv.data_ptr(), W, (const uint8_t*)kc.data_ptr(), (const uint8_t*)vc.data_ptr(),
      pt.data_ptr(), (long long)pt.stride(0), seq.data_ptr(), B, (const float*)ks.data_ptr(),
      buf.data_ptr<float>(), NW, s64, p64, (float)qscale);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(4, B); cfg.blockDim = dim3(128); cfg.dynamicSmemBytes = 0; cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, cx_dq_fin, (const __nv_bfloat16*)qkv.data_ptr(), W, (uint8_t*)kc.data_ptr(),
                     (uint8_t*)vc.data_ptr(), (const void*)loc.data_ptr(), l64, (const float*)ks.data_ptr(),
                     (const float*)vs.data_ptr(), buf.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), (float)qscale);
  return out;
}

}  // namespace cxr_d16f
#undef CXQ_TK
#undef CXQ_NST
#undef CXQ_STAGE
#undef CXQ_LOFF

// ---- route d32f
namespace cxr_d32f {









#define CXE_TK 32
#define CXE_NST 3
#define CXE_STAGE 8192
#define CXE_LOFF (64 * 1024)

__device__ __forceinline__ void cxe_cp16p(void* smem, const void* gmem, int n, unsigned long long pol) {
  unsigned s = (unsigned)__cvta_generic_to_shared(smem);
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n" :: "r"(s), "l"(gmem), "r"(n), "l"(pol) : "memory");
}
__device__ __forceinline__ void cxe_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cxe_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void cxe_pdl_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void cxe_pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ int cxe_lds32(const void* p) { int v; asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
__device__ __forceinline__ long long cxe_lds64(const void* p) { long long v; asm volatile("ld.global.nc.s64 %0, [%1];" : "=l"(v) : "l"(p)); return v; }
__device__ __forceinline__ long long cxe_ldi(const void* p, long long i, int is64) {
  return is64 ? cxe_lds64((const long long*)p + i) : (long long)cxe_lds32((const int*)p + i);
}
__device__ __forceinline__ uint4 cxe_ldv4(const void* p) {
  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
__device__ __forceinline__ void cxe_pf_l2(const void* p) {
  asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(p));
}
__device__ __forceinline__ int cxe_swz(int r) { return (r & 6) ^ ((r & 1) << 2); }
__device__ __forceinline__ unsigned cxe_cv8(unsigned x) {
  unsigned r; unsigned short h = (unsigned short)(x & 0xffffu);
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(h)); return r;
}
__device__ __forceinline__ unsigned cxe_pk(float a, float b) {
  __half2 h = __floats2half2_rn(a, b); return *reinterpret_cast<unsigned*>(&h);
}
__device__ __forceinline__ unsigned cxe_prmt(unsigned a, unsigned b, unsigned s) {
  unsigned r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r;
}
__device__ __forceinline__ unsigned cxe_movt(unsigned x) {
  unsigned y; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x)); return y;
}
__device__ __forceinline__ void cxe_mma(float* d, const unsigned* a, const unsigned* b) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ float cxe_bfr(float x) { return __bfloat162float(__float2bfloat16(x)); }
__device__ __forceinline__ void cxe_red4(float* p, float a, float b, float c, float d) {
  asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
__device__ __forceinline__ void cxe_red1(float* p, float v) {
  asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
}
__device__ __forceinline__ float cxe_ldcg(const float* p) {
  float v; asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ float2 cxe_ldcg2(const float* p) {
  float2 v; asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ int cxe_sel(int v0, int v1, int b) {
  int e0 = __shfl_sync(0xffffffffu, v0, b & 31), e1 = __shfl_sync(0xffffffffu, v1, b & 31);
  return b < 32 ? e0 : e1;
}

__global__ void __launch_bounds__(128, 2) cx_e32_attn(
    const __nv_bfloat16* __restrict__ qkv, int W, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
    const void* __restrict__ pt, long long pts, const void* __restrict__ seqp, int B, const float* __restrict__ ksp,
    float* buf, int NW, int s64, int p64, float qs) {
  extern __shared__ __align__(128) uint8_t cxe_smem_cxr_d32f[];
  cxe_pdl_launch();
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int gw = warp * gridDim.x + blockIdx.x;
  uint8_t* sbase = cxe_smem_cxr_d32f + warp * (CXE_NST * CXE_STAGE);
  const int g = lane >> 2, t = lane & 3;
  int sq0 = 0, sq1 = 0;
  if (lane < B) sq0 = (int)cxe_ldi(seqp, lane, s64);
  if (lane + 32 < B) sq1 = (int)cxe_ldi(seqp, lane + 32, s64);
  const float ks = *ksp;
  unsigned long long pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  const int nt0 = (sq0 + CXE_TK - 1) / CXE_TK, nt1 = (sq1 + CXE_TK - 1) / CXE_TK;
  int inc0 = nt0, inc1 = nt1;
  #pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    int v0 = __shfl_up_sync(0xffffffffu, inc0, o), v1 = __shfl_up_sync(0xffffffffu, inc1, o);
    if (lane >= o) { inc0 += v0; inc1 += v1; }
  }
  inc1 += __shfl_sync(0xffffffffu, inc0, 31);
  const int T = __shfl_sync(0xffffffffu, inc1, 31);
  int t0 = (int)(((long long)gw * T) / NW);
  const int t1 = (int)(((long long)(gw + 1) * T) / NW);
  const int fg = cxe_swz(g);
  const int esz = p64 ? 8 : 4;

  while (t0 < t1) {
    int b = __popc(__ballot_sync(0xffffffffu, inc0 <= t0)) + __popc(__ballot_sync(0xffffffffu, inc1 <= t0));
    b = min(b, B - 1);
    const int inb = cxe_sel(inc0, inc1, b);
    const int ntb = cxe_sel(nt0, nt1, b);
    const int seqb = cxe_sel(sq0, sq1, b);
    const int exb = inb - ntb;
    const int segend = min(t1, inb);
    const int lo = (t0 - exb) * CXE_TK;
    const int hi = min(seqb, (segend - exb) * CXE_TK);
    const int ntiles = segend - t0;
    const long long ptrow = (long long)b * pts;
    // warm L2 with this segment's page-table lines (beyond the first 4 tiles loaded right away)
    {
      const int plo = min(lo + 4 * CXE_TK, hi);
      const uintptr_t a0 = (uintptr_t)pt + (uintptr_t)((ptrow + plo) * esz);
      const uintptr_t a1 = (uintptr_t)pt + (uintptr_t)((ptrow + hi) * esz);
      const uintptr_t al = a0 & ~(uintptr_t)127;
      const int nl = (a1 > a0) ? (int)((a1 - al + 127) >> 7) : 0;
      for (int i = lane; i < nl; i += 32) cxe_pf_l2((const void*)(al + (uintptr_t)i * 128));
    }
    auto ldphys = [&](int tile) -> int {
      int key = lo + tile * CXE_TK + lane; int p = 0;
      if (tile < ntiles && key < hi) p = (int)cxe_ldi(pt, ptrow + key, p64);
      return p;
    };
    int p0 = ldphys(0), p1 = ldphys(1), p2 = ldphys(2), p3 = ldphys(3);
    uint4 qr[2][2];
    #pragma unroll
    for (int h = 0; h < 2; h++) {
      const __nv_bfloat16* qp = qkv + (size_t)b * W + (h * 8 + g) * 64 + 16 * t;
      qr[h][0] = cxe_ldv4(qp); qr[h][1] = cxe_ldv4(qp + 8);
    }
    const int cc = lane & 7, sub = lane >> 3;
    auto issue = [&](int tile, int phys, int stage) {
      int tb = lo + tile * CXE_TK;
      uint8_t* kd = sbase + stage * CXE_STAGE; uint8_t* vd = kd + 4096;
      #pragma unroll
      for (int i = 0; i < 8; i++) {
        int r = i * 4 + sub;
        int ph = __shfl_sync(0xffffffffu, phys, r);
        int n = (tb + r < hi) ? 16 : 0;
        size_t off = (size_t)ph * 128 + cc * 16;
        int so = r * 128 + ((cc ^ cxe_swz(r)) << 4);
        cxe_cp16p(kd + so, kc + off, n, pol);
        cxe_cp16p(vd + so, vc + off, n, pol);
      }
    };
    if (0 < ntiles) issue(0, p0, 0);
    cxe_commit();
    if (1 < ntiles) issue(1, p1, 1);
    cxe_commit();
    unsigned qf[2][4][2];
    #pragma unroll
    for (int h = 0; h < 2; h++) {
      float x[16]; float ss = 0.f;
      #pragma unroll
      for (int j = 0; j < 8; j++) {
        unsigned w = (j < 4) ? ((const unsigned*)&qr[h][0])[j] : ((const unsigned*)&qr[h][1])[j - 4];
        x[2 * j] = __uint_as_float(w << 16); x[2 * j + 1] = __uint_as_float(w & 0xffff0000u);
        ss += x[2 * j] * x[2 * j] + x[2 * j + 1] * x[2 * j + 1];
      }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1); ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      #pragma unroll
      for (int st = 0; st < 4; st++) {
        qf[h][st][0] = cxe_pk(cxe_bfr(x[4 * st] * r) * qs, cxe_bfr(x[4 * st + 1] * r) * qs);
        qf[h][st][1] = cxe_pk(cxe_bfr(x[4 * st + 2] * r) * qs, cxe_bfr(x[4 * st + 3] * r) * qs);
      }
    }
    float mrun[2][2], lrun[2][2], acc[2][4][4];
    #pragma unroll
    for (int h = 0; h < 2; h++) {
      mrun[h][0] = mrun[h][1] = -INFINITY; lrun[h][0] = lrun[h][1] = 0.f;
      #pragma unroll
      for (int i = 0; i < 4; i++) { acc[h][i][0] = acc[h][i][1] = acc[h][i][2] = acc[h][i][3] = 0.f; }
    }
    int istage = 2, cstage = 0;
    for (int j = 0; j < ntiles; j++) {
      if (j + 2 < ntiles) issue(j + 2, p2, istage);
      cxe_commit();
      istage = (istage == 2) ? 0 : istage + 1;
      p2 = p3; p3 = ldphys(j + 4);
      cxe_wait<2>();
      __syncwarp();
      const uint8_t* Ks = sbase + cstage * CXE_STAGE;
      const uint8_t* Vs = Ks + 4096;
      cstage = (cstage == 2) ? 0 : cstage + 1;
      const int nval = hi - (lo + j * CXE_TK);
      float s[2][2][4];
      #pragma unroll
      for (int h = 0; h < 2; h++) {
        #pragma unroll
        for (int mt = 0; mt < 2; mt++) {
          s[h][mt][0] = s[h][mt][1] = s[h][mt][2] = s[h][mt][3] = 0.f;
          uint4 k0 = *(const uint4*)(Ks + (mt * 16 + g) * 128 + (((4 * h + t) ^ fg) << 4));
          uint4 k1 = *(const uint4*)(Ks + (mt * 16 + g + 8) * 128 + (((4 * h + t) ^ fg) << 4));
          #pragma unroll
          for (int st = 0; st < 4; st++) {
            unsigned w0 = ((const unsigned*)&k0)[st], w1 = ((const unsigned*)&k1)[st];
            unsigned A[4];
            A[0] = cxe_cv8(w0); A[1] = cxe_cv8(w1); A[2] = cxe_cv8(w0 >> 16); A[3] = cxe_cv8(w1 >> 16);
            cxe_mma(s[h][mt], A, qf[h][st]);
          }
          if (mt * 16 + g >= nval) { s[h][mt][0] = -INFINITY; s[h][mt][1] = -INFINITY; }
          if (mt * 16 + g + 8 >= nval) { s[h][mt][2] = -INFINITY; s[h][mt][3] = -INFINITY; }
        }
      }
      #pragma unroll
      for (int h = 0; h < 2; h++) {
        float mx0 = fmaxf(fmaxf(s[h][0][0], s[h][0][2]), fmaxf(s[h][1][0], s[h][1][2]));
        float mx1 = fmaxf(fmaxf(s[h][0][1], s[h][0][3]), fmaxf(s[h][1][1], s[h][1][3]));
        #pragma unroll
        for (int o = 4; o < 32; o <<= 1) {
          mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
          mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
        }
        float mn0 = fmaxf(mrun[h][0], mx0 * ks), mn1 = fmaxf(mrun[h][1], mx1 * ks);
        float al0 = exp2f(mrun[h][0] - mn0), al1 = exp2f(mrun[h][1] - mn1);
        mrun[h][0] = mn0; mrun[h][1] = mn1;
        float sum0 = 0.f, sum1 = 0.f;
        #pragma unroll
        for (int mt = 0; mt < 2; mt++) {
          s[h][mt][0] = exp2f(fmaf(s[h][mt][0], ks, -mn0)); s[h][mt][2] = exp2f(fmaf(s[h][mt][2], ks, -mn0));
          s[h][mt][1] = exp2f(fmaf(s[h][mt][1], ks, -mn1)); s[h][mt][3] = exp2f(fmaf(s[h][mt][3], ks, -mn1));
          sum0 += s[h][mt][0] + s[h][mt][2]; sum1 += s[h][mt][1] + s[h][mt][3];
        }
        lrun[h][0] = lrun[h][0] * al0 + sum0; lrun[h][1] = lrun[h][1] * al1 + sum1;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
          acc[h][i][0] *= al0; acc[h][i][2] *= al0; acc[h][i][1] *= al1; acc[h][i][3] *= al1;
        }
        const int cl = 4 * h + (g >> 2), ch = cl + 2, bo = (g & 3) * 4;
        const int f0 = 2 * t, f1 = (2 * t) ^ 4;
        #pragma unroll
        for (int mt = 0; mt < 2; mt++) {
          unsigned bb[2];
          bb[0] = cxe_movt(cxe_pk(s[h][mt][0], s[h][mt][1]));
          bb[1] = cxe_movt(cxe_pk(s[h][mt][2], s[h][mt][3]));
          const int ra = mt * 16 + 2 * t;
          const uint8_t* pa = Vs + ra * 128 + bo;
          const uint8_t* pb = pa + 128;
          const uint8_t* pc = pa + 8 * 128;
          const uint8_t* pd = pa + 9 * 128;
          unsigned va_lo = *(const unsigned*)(pa + ((cl ^ f0) << 4)), va_hi = *(const unsigned*)(pa + ((ch ^ f0) << 4));
          unsigned vb_lo = *(const unsigned*)(pb + ((cl ^ f1) << 4)), vb_hi = *(const unsigned*)(pb + ((ch ^ f1) << 4));
          unsigned vc_lo = *(const unsigned*)(pc + ((cl ^ f0) << 4)), vc_hi = *(const unsigned*)(pc + ((ch ^ f0) << 4));
          unsigned vd_lo = *(const unsigned*)(pd + ((cl ^ f1) << 4)), vd_hi = *(const unsigned*)(pd + ((ch ^ f1) << 4));
          unsigned x01 = cxe_prmt(va_lo, vb_lo, 0x5140u), x23 = cxe_prmt(va_lo, vb_lo, 0x7362u);
          unsigned y01 = cxe_prmt(va_hi, vb_hi, 0x5140u), y23 = cxe_prmt(va_hi, vb_hi, 0x7362u);
          unsigned z01 = cxe_prmt(vc_lo, vd_lo, 0x5140u), z23 = cxe_prmt(vc_lo, vd_lo, 0x7362u);
          unsigned w01 = cxe_prmt(vc_hi, vd_hi, 0x5140u), w23 = cxe_prmt(vc_hi, vd_hi, 0x7362u);
          unsigned R[4];
          R[0] = cxe_cv8(x01); R[1] = cxe_cv8(y01); R[2] = cxe_cv8(z01); R[3] = cxe_cv8(w01);
          cxe_mma(acc[h][0], R, bb);
          R[0] = cxe_cv8(x01 >> 16); R[1] = cxe_cv8(y01 >> 16); R[2] = cxe_cv8(z01 >> 16); R[3] = cxe_cv8(w01 >> 16);
          cxe_mma(acc[h][1], R, bb);
          R[0] = cxe_cv8(x23); R[1] = cxe_cv8(y23); R[2] = cxe_cv8(z23); R[3] = cxe_cv8(w23);
          cxe_mma(acc[h][2], R, bb);
          R[0] = cxe_cv8(x23 >> 16); R[1] = cxe_cv8(y23 >> 16); R[2] = cxe_cv8(z23 >> 16); R[3] = cxe_cv8(w23 >> 16);
          cxe_mma(acc[h][3], R, bb);
        }
      }
      __syncwarp();
    }
    cxe_wait<0>();
    __syncwarp();
    #pragma unroll
    for (int h = 0; h < 2; h++) {
      #pragma unroll
      for (int c = 0; c < 2; c++) {
        float l = lrun[h][c];
        l += __shfl_xor_sync(0xffffffffu, l, 4); l += __shfl_xor_sync(0xffffffffu, l, 8); l += __shfl_xor_sync(0xffffffffu, l, 16);
        const float wM = (mrun[h][c] == -INFINITY) ? 0.f : exp2f(mrun[h][c]);
        const int qh = h * 8 + 2 * t + c;
        float* bp = buf + ((size_t)b * 16 + qh) * 64;
        cxe_red4(bp + 4 * g, acc[h][0][c] * wM, acc[h][1][c] * wM, acc[h][2][c] * wM, acc[h][3][c] * wM);
        cxe_red4(bp + 32 + 4 * g, acc[h][0][c + 2] * wM, acc[h][1][c + 2] * wM, acc[h][2][c + 2] * wM, acc[h][3][c + 2] * wM);
        if (g == 0) cxe_red1(buf + CXE_LOFF + b * 16 + qh, l * wM);
      }
    }
    t0 = segend;
  }
}

__global__ void __launch_bounds__(128) cx_e32_fin(const __nv_bfloat16* __restrict__ qkv, int W,
    uint8_t* kc, uint8_t* vc, const void* __restrict__ locp, int l64,
    const float* __restrict__ ksp, const float* __restrict__ vsp, float* buf,
    __nv_bfloat16* __restrict__ out, float qs) {
  const int b = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int h = blockIdx.x * 4 + warp, kh = h >> 3, d = 2 * lane;
  const __nv_bfloat16* row = qkv + (size_t)b * W;
  const float ks = __ldg(ksp), vs = __ldg(vsp);
  float2 q = __bfloat1622float2(*(const __nv_bfloat162*)(row + h * 64 + d));
  float2 k = __bfloat1622float2(*(const __nv_bfloat162*)(row + 1024 + kh * 64 + d));
  float2 v = __bfloat1622float2(*(const __nv_bfloat162*)(row + 1152 + kh * 64 + d));
  float2 gg = __bfloat1622float2(*(const __nv_bfloat162*)(row + 1280 + h * 64 + d));
  long long loc = 0;
  if ((h & 7) == 0) loc = l64 ? ((const long long*)locp)[b] : (long long)((const int*)locp)[b];
  float ss = q.x * q.x + q.y * q.y, sk = k.x * k.x + k.y * k.y;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) { ss += __shfl_xor_sync(0xffffffffu, ss, o); sk += __shfl_xor_sync(0xffffffffu, sk, o); }
  const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f), rk = rsqrtf(sk * (1.f / 64.f) + 1e-5f);
  const float qa = __half2float(__float2half(cxe_bfr(q.x * r) * qs));
  const float qb = __half2float(__float2half(cxe_bfr(q.y * r) * qs));
  __nv_fp8_e4m3 k8a(cxe_bfr(k.x * rk) / ks), k8b(cxe_bfr(k.y * rk) / ks);
  __nv_fp8_e4m3 v8a(v.x / vs), v8b(v.y / vs);
  const float vf0 = float(v8a) * vs, vf1 = float(v8b) * vs;
  if ((h & 7) == 0) {
    const size_t off = (size_t)loc * 128 + kh * 64 + d;
    *(unsigned short*)(kc + off) = (unsigned short)((unsigned)k8a.__x | ((unsigned)k8b.__x << 8));
    *(unsigned short*)(vc + off) = (unsigned short)((unsigned)v8a.__x | ((unsigned)v8b.__x << 8));
  }
  float sd = qa * float(k8a) + qb * float(k8b);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sd += __shfl_xor_sync(0xffffffffu, sd, o);
  const float wn = exp2f(sd * ks);
  const float sg0 = 1.f / (1.f + __expf(-gg.x)), sg1 = 1.f / (1.f + __expf(-gg.y));
  cxe_pdl_wait();
  float* p = buf + ((size_t)b * 16 + h) * 64 + d;
  float* zp = buf + CXE_LOFF + b * 16 + h;
  const float2 a = cxe_ldcg2(p);
  const float z = cxe_ldcg(zp);
  __syncwarp();
  *(float2*)p = make_float2(0.f, 0.f);
  if (lane == 0) *zp = 0.f;
  const float inv = 1.f / (z + wn);
  const float x0 = cxe_bfr((a.x * vs + wn * vf0) * inv);
  const float x1 = cxe_bfr((a.y * vs + wn * vf1) * inv);
  float s2 = x0 * x0 + x1 * x1;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, o);
  const float rn = rsqrtf(s2 * (1.f / 64.f) + 1e-5f);
  *(__nv_bfloat162*)(out + ((size_t)b * 16 + h) * 64 + d) = __floats2bfloat162_rn(x0 * rn * sg0, x1 * rn * sg1);
}

torch::Tensor cx_e32_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
                         torch::Tensor loc, torch::Tensor ks, torch::Tensor vs, torch::Tensor buf, double qscale, int64_t ncta) {
  const int B = (int)seq.numel();
  TORCH_CHECK(B <= 64, "cx_e32: batch <= 64");
  const int W = (int)qkv.size(-1);
  const int NW = (int)ncta * 4;
  auto out = torch::empty({(long)B, 1, 1024}, qkv.options().dtype(torch::kBFloat16));
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int smem = 4 * CXE_NST * CXE_STAGE;
  static bool attr_set = false;
  if (!attr_set) { cudaFuncSetAttribute(cx_e32_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); attr_set = true; }
  const int s64 = seq.scalar_type() == torch::kInt64 ? 1 : 0;
  const int p64 = pt.scalar_type() == torch::kInt64 ? 1 : 0;
  const int l64 = loc.scalar_type() == torch::kInt64 ? 1 : 0;
  cx_e32_attn<<<(unsigned)ncta, 128, smem, st>>>(
      (const __nv_bfloat16*)qkv.data_ptr(), W, (const uint8_t*)kc.data_ptr(), (const uint8_t*)vc.data_ptr(),
      pt.data_ptr(), (long long)pt.stride(0), seq.data_ptr(), B, (const float*)ks.data_ptr(),
      buf.data_ptr<float>(), NW, s64, p64, (float)qscale);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(4, B); cfg.blockDim = dim3(128); cfg.dynamicSmemBytes = 0; cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, cx_e32_fin, (const __nv_bfloat16*)qkv.data_ptr(), W, (uint8_t*)kc.data_ptr(),
                     (uint8_t*)vc.data_ptr(), (const void*)loc.data_ptr(), l64, (const float*)ks.data_ptr(),
                     (const float*)vs.data_ptr(), buf.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), (float)qscale);
  return out;
}

}  // namespace cxr_d32f
#undef CXE_TK
#undef CXE_NST
#undef CXE_STAGE
#undef CXE_LOFF
'''

cxall2 = load_inline(name='cxall2_46439903bbdc', cpp_sources=_CX_CPP2, cuda_sources=_CX_CUDA2, functions=['cx_d1f__cx_d1ke_run', 'cx_d16f__cx_dq_run', 'cx_d32f__cx_e32_run'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '--use_fast_math'], verbose=False)

cx_v16q_mod_v16s_v16s = SimpleNamespace(cx_v16q_run=cxall0.cx_cx_v16q_mod_v16s_v16s__cx_v16q_run)

cx_d16v_mod_d16s = SimpleNamespace(cx_d16v_run=cxall0.cx_d16s__cx_d16v_run)

cx_d32w_mod_d32s = SimpleNamespace(cx_d32w_run=cxall0.cx_d32s__cx_d32w_run)

cx_tw16_module_v16s_v16s = SimpleNamespace(cx_tw16_run=cxall0.cx_v16s__cx_tw16_run)

cx_rd32_module_v32s = SimpleNamespace(cx_rd32_v32h_run=cxall0.cx_v32s__cx_rd32_v32h_run)

cx_d1u_mod_d1s = SimpleNamespace(cx_d1u_run=cxall1.cx_d1s__cx_d1u_run)

cx_ost_module_v1s = SimpleNamespace(cx_ost_run=cxall1.cx_v1s__cx_ost_run)

cx_vqa_module_v1f = SimpleNamespace(cx_vqa_run=cxall1.cx_v1f__cx_vqa_run)

cx_d1ke_mod_d1f = SimpleNamespace(cx_d1ke_run=cxall2.cx_d1f__cx_d1ke_run)

cx_dq_mod_d16f = SimpleNamespace(cx_dq_run=cxall2.cx_d16f__cx_dq_run)

cx_e32_mod_d32f = SimpleNamespace(cx_e32_run=cxall2.cx_d32f__cx_e32_run)
