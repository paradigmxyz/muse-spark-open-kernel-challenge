"""Muse Hopper grouped BF16 experts from one losslessly packed NVFP4 bank.

N1024 output-column tiles retain the complete K reduction and BF16 boundaries.
All row counts and column offsets are runtime arguments. Scratch is call-local.
"""
import torch
import triton
import triton.language as tl
from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size

PREFILL_TILE_N = 1024


@triton.jit
def _mark_active(EXPERTS, NPAD, ACTIVE, LEN, BLOCK: tl.constexpr):
    e=tl.program_id(0)
    i=tl.arange(0,BLOCK)
    ids=tl.load(EXPERTS+i,(i<LEN)&(i*64<tl.load(NPAD)),-1)
    live=tl.sum((ids==e).to(tl.int32),0)>0
    tl.store(ACTIVE+e,live)

@triton.jit
def _compact_offsets(EXPERTS,NPAD,OFFS,META,LEN,BLOCK:tl.constexpr):
    e=tl.program_id(0)
    i=tl.arange(0,BLOCK)
    ids=tl.load(EXPERTS+i,(i<LEN)&(i*64<tl.load(NPAD)),-2)
    total=tl.sum(((ids>=0)&(ids<=e)).to(tl.int32),0)*64
    remote=tl.sum((ids==-1).to(tl.int32),0)*64
    tl.store(OFFS+e,total)
    if e==31:
        tl.store(META,remote)
        tl.store(META+1,total)

@triton.jit
def _pack_inputs(X,IDS,META,P,INV,M,GRID:tl.constexpr):
    c=tl.arange(0,4096)
    total=tl.load(META+1)
    remote=tl.load(META)
    for row in range(tl.program_id(0),total,GRID):
        pair=tl.load(IDS+remote+row)
        token=pair//8
        x=tl.load(X+token*4096+c,token<M,0.0)
        tl.store(P+row*4096+c,x)
        tl.store(INV+pair,row,pair<M*8)

@triton.jit
def _packed_norm(Y,INV,IDS,TW,W,O):
    t=tl.program_id(0)
    col=tl.arange(0,4096)
    w=tl.load(W+col).to(tl.float32)
    acc=tl.zeros((4096,),tl.float32)
    for slot in tl.static_range(8):
        e=tl.load(IDS+t*8+slot)
        if (e>=0)&(e<32):
            row=tl.load(INV+t*8+slot)
            v=tl.load(Y+row*4096+col).to(tl.float32)*w
            inv=tl.rsqrt(tl.sum(v*v,0)/4096+1e-8)
            acc+=v*(inv*tl.load(TW+t*8+slot))
    tl.store(O+t*4096+col,acc)

def _grouped_capacity(cap=0):
    return max(cap,triton.cdiv(16384*8+32*63,64)*64+64)

@triton.jit(do_not_specialize=["COL"])
def _tile_swiglu(X,Y,META,COL,TILE:tl.constexpr,GRID:tl.constexpr):
    c=tl.arange(0,TILE//2)
    total=tl.load(META+1)
    for row in range(tl.program_id(0),total,GRID):
        gate=tl.load(X+row*TILE+2*c).to(tl.float32)
        up=tl.load(X+row*TILE+2*c+1).to(tl.float32)
        tl.store(Y+row*4096+COL//2+c,gate*tl.sigmoid(gate)*up)

@triton.jit(do_not_specialize=["COL"])
def _tile_scatter(X,Y,META,COL,TILE:tl.constexpr,GRID:tl.constexpr):
    c=tl.arange(0,TILE)
    total=tl.load(META+1)
    for row in range(tl.program_id(0),total,GRID):
        tl.store(Y+row*4096+COL+c,tl.load(X+row*TILE+c))

def _cutlass_tiled_chunk(x,tw,local_ids,state,out=None):
    expand_slice=getattr(state['expand_module'],'expand_slice',None)
    m,k=x.shape
    local_ids=torch.where(local_ids<32,local_ids,-1).to(torch.int32)
    ids,es,npad=moe_align_block_size(local_ids,64,32,ignore_invalid_expert=True)
    offs=torch.empty((32,),device=x.device,dtype=torch.int32)
    meta=torch.empty((2,),device=x.device,dtype=torch.int32)
    active=torch.empty((32,),device=x.device,dtype=torch.int32)
    _compact_offsets[(32,)](es,npad,offs,meta,es.numel(),triton.next_power_of_2(es.numel()),num_warps=4)
    _mark_active[(32,)](es,npad,active,es.numel(),triton.next_power_of_2(es.numel()),num_warps=4)
    cap=es.numel()*64
    tile=PREFILL_TILE_N
    # One flat, fixed-size allocation across captured prefill sizes avoids
    # splitting the largest capture's scratch into incompatible smaller blocks.
    capacity=_grouped_capacity(cap)
    packed=capacity*4096
    weight=32*tile*4096
    arena=torch.empty((2*packed+weight,),device=x.device,dtype=torch.bfloat16)
    xp=arena[:packed].view(capacity,4096)
    activation=arena[packed:2*packed].view(capacity,4096)
    scratch=arena[2*packed:2*packed+weight].view(32,tile,4096)
    inv=torch.empty((m*8,),device=x.device,dtype=torch.int32)
    _pack_inputs[(528,)](x,ids,meta,xp,inv,m,528,num_warps=4)
    raw=state['global_scales'];bank=state['bank']
    for col in range(0,8192,tile):
        expand_slice(bank['w13'],bank['w13_s'].view(torch.uint8),raw['w13_gs'],scratch,active,8192,col,tile)
        gemm_out=torch._grouped_mm(xp,scratch.transpose(1,2),offs=offs)
        _tile_swiglu[(528,)](gemm_out,activation,meta,col,tile,528,num_warps=4)
        del gemm_out
    # All W13 reads have finished. Its packed input now holds the W2 output;
    # each token/slot row is fully rewritten before the existing RMSNorm reads it.
    for col in range(0,4096,tile):
        expand_slice(bank['w2'],bank['w2_s'].view(torch.uint8),raw['w2_gs'],scratch,active,4096,col,tile)
        gemm_out=torch._grouped_mm(activation,scratch.transpose(1,2),offs=offs)
        _tile_scatter[(528,)](gemm_out,xp,meta,col,tile,528,num_warps=4)
        del gemm_out
    # The last GEMM tile is dead before the norm. Allocate its output here
    # so the allocator may reuse that tile instead of keeping both live.
    if out is None:
        out = torch.empty_like(x)
    _packed_norm[(m,)](xp,inv,local_ids,tw,state['post_expert_w'],out,num_warps=4)
    return out

def cutlass_experts(x, tw, local_ids, state):
    return _cutlass_tiled_chunk(x, tw, local_ids, state)


def prepare_expert_state(layer, expand_module):
    """Weight-only setup after stock Marlin repacking, before SAB rebinding."""
    return {
        "bank": {
            "w13": layer.w13_weight, "w13_s": layer.w13_weight_scale,
            "w2": layer.w2_weight, "w2_s": layer.w2_weight_scale,
        },
        "global_scales": {
            "w13_gs": (layer.w13_weight_scale_2.float() * 2.0**-119).contiguous(),
            "w2_gs": (layer.w2_weight_scale_2.float() * 2.0**-119).contiguous(),
        },
        "expand_module": expand_module,
        "interleaved": True,
    }
