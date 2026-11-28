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

from sglang.kernels.ops.communication.sp_collective_gemm import RowParallelWeightGather,_cublas_ag_workspaces,_mm_fp32_split,all_gather_matmul_cublas,matmul_reduce_scatter_weight_gather
from sglang.srt.runtime_context import (
    get_flags,
    get_forward,
    get_parallel,
    get_platform,
    get_schedule,
)
from sglang.srt.utils.common import ceil_align

# Architectures whose decoder layers route attention/MLP through
# layer boundaries with the standard participant linears, and for which SP
# has been validated. Other models reject --enable-layernorm-sp at construction.
# The mechanism is generic; extend the allowlist as families are validated.
MUSE_SP_ARCHITECTURES = frozenset({"MuseSparkForConditionalGeneration"})
SP_SUPPORTED_ARCHITECTURES = MUSE_SP_ARCHITECTURES | frozenset({"Qwen3ForCausalLM"})


def is_muse_spark_architecture(architecture: Optional[str]) -> bool:
    return architecture in MUSE_SP_ARCHITECTURES

HOPPER_SP_MIN_TOKENS=1024
def _hopper_sp_supported(model_config):
	ar,pa=model_config.hf_config.architectures,get_parallel()
	return bool(ar and is_muse_spark_architecture(ar[0]) and get_platform().is_sm90 and pa.tp_size==pa.moe_ep_size>1 and (get_schedule().chunked_prefill_size or 0)>0)

def initialize_layernorm_sp(*, model_config) -> None:
    """Materialize ``flags.sp.enabled``; runs once per worker after distributed
    setup, alongside ``initialize_dp_attention``."""
    architectures = model_config.hf_config.architectures
    get_flags().sp.enabled = bool(
        get_parallel().enable_layernorm_sp
        and architectures
        and architectures[0] in SP_SUPPORTED_ARCHITECTURES
    )

    if not layernorm_sp_enabled() and _hopper_sp_supported(model_config):
      get_flags().sp.enabled=True
      _sp_state.nccl_collectives=True
      _sp_state.min_tokens=HOPPER_SP_MIN_TOKENS

def layernorm_sp_enabled() -> bool:
    return get_flags().sp.enabled


def sp_nccl_collectives():
	return _sp_state.nccl_collectives
def runs_sp(forward_mode,num_tokens=None):
    """Whether this forward runs SP: an enabled model, prefill only.

    Code outside the CUDA-graph-captured region must use this and not
    ``get_forward().sp_active``: Python writes made inside that region do not
    re-execute on graph replay, so the flag is stale there.
    """
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    if not (layernorm_sp_enabled() and forward_mode==ForwardMode.EXTEND): return False
    return num_tokens is None or num_tokens>=_sp_state.min_tokens


class _SPForwardState:
    """Real (unpadded) token count of the current SP forward.

    An instance attribute, not a ForwardFlags int slot: this is read inside
    torch.compile-traced linear code, where dynamo gives an attribute-source int
    automatic-dynamic, while a dict-slot int recompiles per sequence length.
    """

    num_tokens: int = 0

    nccl_collectives=False
    min_tokens=0
    early_rows=None
    early_src=None
    early_storage=None
    early_handle=None
    early_stream=None
    early_help=None
    early_count=0
    routing_storage=None
    routing_handle=None
    qkv_alt=False

_sp_state = _SPForwardState()


def set_sp_num_tokens(num_tokens: int) -> None:
    _sp_state.num_tokens = num_tokens
    _sp_state.qkv_alt=False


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


def sp_embed_scatter(embed,input_ids):
	tg=get_parallel().tp_group
	wo=tg.world_size
	set_sp_num_tokens(input_ids.shape[0])
	pe=getattr(embed,"_sp_peer_embedding",None)
	if pe is not None and pe.weight.data_ptr()==embed.weight.data_ptr() and embed._use_triton_embedding(input_ids): return pe(input_ids)
	fu=embed._embed_local_shard(input_ids)
	pa=ceil_align(fu.shape[0],wo)
	if pa!=fu.shape[0]: fu=torch.nn.functional.pad(fu,(0,0,0,pa-fu.shape[0]))
	ou=fu.new_empty((pa//wo,fu.shape[1]))
	tg.reduce_scatter_tensor(ou,fu)
	return ou
def sp_local_rows(rows,shard):
    return (rows-get_parallel().tp_group.rank_in_group*shard).clamp(0,shard-1)


def sp_gather_rows(x,rows):
    tp,sh,n=get_parallel().tp_group,x.shape[0],rows.shape[0]
    g=x.new_empty((tp.world_size*n,x.shape[1]))
    tp.all_gather_into_tensor(g,x[sp_local_rows(rows,sh)])
    return g.view(tp.world_size,n,-1)[rows//sh,torch.arange(n,device=rows.device)]


def sp_kv_proj(linear,x,q_size,kv_size):
    lo,hi,w=q_size,q_size+2*kv_size,linear.weight
    if x.shape[1]!=w.shape[1] or not _bf16_unquantized(linear): return None
    if not get_forward().sp_active or get_parallel().tp_size<2: return _mm_fp32_split(x,w[lo:hi].t())
    if not sp_copy_engine_gather_eligible(linear): return None
    tp,sh=get_parallel().tp_group,x.shape[0]
    wo=tp.world_size
    if getattr(linear,"_sp_kv_all",None) is None:
        linear._sp_kv_all=w.new_empty((wo* (hi-lo),w.shape[1]))
        tp.all_gather_into_tensor(linear._sp_kv_all,w[lo:hi].contiguous())
    kv=_mm_fp32_split(x,linear._sp_kv_all.t()).view(sh,wo,hi-lo).transpose(0,1).contiguous()
    re=torch.empty_like(kv)
    torch.distributed.all_to_all_single(re,kv,group=tp.device_group)
    return re.view(wo*sh,-1)[:sp_num_tokens()]


def sp_rows_qkv(linear,x,read,q_size,kv_size):
    n,m=len(read),sp_num_tokens()
    if 2*n>m or not sp_copy_engine_gather_eligible(linear): return None
    kv=sp_kv_proj(linear,x,q_size,kv_size)
    if kv is None: return None
    qkv=x.new_empty((m,linear.weight.shape[0]))
    qkv.index_fill_(0,(read[:,None]-torch.arange(24,device=read.device)).clamp_min(0).view(-1),0)
    qkv[read]=_mm_fp32_split(sp_gather_rows(x,read),linear.weight.t())
    qkv[:,q_size:q_size+2*kv_size]=kv
    return qkv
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
    return output[:num_tokens]

def sp_all_gather(shard):
	tg=get_parallel().tp_group
	if shard is _sp_state.early_rows: return shard
	shard=shard.contiguous()
	ou=shard.new_empty((shard.shape[0]*tg.world_size,*shard.shape[1:]))
	tg.all_gather_into_tensor(ou,shard)
	return ou
SP_POOL_LEAD_MIN_ROWS=4096
def _pool_pieces(rows):
	lead=768 if rows>=SP_POOL_LEAD_MIN_ROWS else 0
	n=5 if lead else min(4,rows//512 or 1)
	pcs= [lead]*bool(lead)+ [(rows-lead)//n+ (i< (rows-lead)%n) for i in range(n)]
	if lead: pcs[-1:]=pcs[-1]-256,256
	return pcs,max(1,len(pcs)-2+bool(lead)) if n>1 else 0
def sp_early_gather(shard,norm,pool,route,produce=None):
	tg=get_parallel().tp_group
	wo,ro,me=tg.world_size,shard.shape[0],tg.rank_in_group
	stt,ca=_sp_state,torch.cuda.is_current_stream_capturing()
	if produce is not None and (ca or wo<2 or ro<SP_POOL_LEAD_MIN_ROWS):
		produce(0,ro)
		produce=None
	if ca and stt.early_storage is None: return None
	if stt.early_storage is None:
		import torch.distributed._symmetric_memory as symm_mem
		stt.early_storage=symm_mem.empty((max(ro,_max_shard_rows(wo))*wo,norm.hidden_size),dtype=shard.dtype,device=shard.device)
		stt.early_handle=symm_mem.rendezvous(stt.early_storage,tg.device_group)
		stt.early_stream,stt.early_help= (torch.cuda.Stream(device=shard.device) for _ in range(2))
	sto,ha,st2,he=stt.early_storage,stt.early_handle,stt.early_stream,stt.early_help
	if ro*wo>sto.shape[0] or not ha.multicast_ptr:
		if produce is not None: produce(0,ro)
		return None
	from sglang.srt.layers.muse_spark_kernels import r6_moe
	ext,na,ma=r6_moe.build(),tg.device_group.group_name,torch.cuda.current_stream()
	at,srcs,r0=me*ro*sto[0].nbytes,[],0
	fn=norm.hidden_size==4096 and hasattr(norm,"_get_effective_weight")
	if fn and ro<=1280:
		route()
		sr,y=r6_moe._route_store,pool(shard).contiguous()
		w,z=norm._get_effective_weight(),y[:0]
		if sr is not None and sr.world==wo:
			ext.norm_mc_store(y,w,norm.eps,ha.multicast_ptr+at,sr.bar_peers,sr.bar_arr,sr.cta_st,sr.rank)
		else:
			ext.norm_mc_store(y,w,norm.eps,ha.multicast_ptr+at,z,z,z,0)
			ha.barrier(channel=3)
		stt.early_rows,stt.early_src=sto[:ro*wo],None
		return stt.early_rows
	pi,br=_pool_pieces(ro)
	pe,coa=wo>1 and len(pi)>1 and not ca,ha.signal_pad_size-4
	if pe and me:
		ra=ha.get_remote_tensor(0,sto.shape,sto.dtype)
		he.wait_stream(ma)
	if not br and produce is None: route()
	for i,x in enumerate(shard.split(pi),1):
		n=x.shape[0]
		if produce is not None and i<len(pi): produce(r0,n+pi[-1]*(i==len(pi)-1))
		src=norm(y:=pool(x).contiguous(),out=sto[r0:r0+n] if pe and not me else y)
		if pe: stt.early_count=co=stt.early_count+1&0xFFFFFFFF
		st2.wait_stream(ma)
		with torch.cuda.stream(st2):
			if not pe or me:
				torch.ops.symm_mem.memcpy_to_multicast_(sto,src,at,na)
			else:
				for p in range(1,wo): ext.memop(ha.signal_pad_ptrs[p]+coa,co,False)
		if pe and me:
			lo,hi=r0+ (me-1)*n//(wo-1),r0+me*n//(wo-1)
			with torch.cuda.stream(he):
				ext.memop(ha.signal_pad_ptrs[me]+coa,co,True)
				torch.ops.symm_mem.memcpy_to_multicast_(sto,ra[lo:hi],lo*sto[0].nbytes,na)
		at+=src.nbytes
		r0+=n
		srcs.append(src)
		if i==br: route()
	if pe: st2.wait_stream(he)
	with torch.cuda.stream(st2):
		ha.barrier(channel=3)
	stt.early_rows,stt.early_src=sto[:ro*wo],srcs
	return stt.early_rows
def sp_early_gather_join():
	if _sp_state.early_rows is not None:
		if _sp_state.early_src is not None: torch.cuda.current_stream().wait_stream(_sp_state.early_stream)
		_sp_state.early_rows=_sp_state.early_src=None
def sp_all_gather_routing(topk_weights,topk_ids,ids_only=False):
	ib=topk_ids.contiguous().view(torch.uint8)
	if ids_only:
		sh=ib
	else:
		wb=topk_weights.contiguous().view(torch.uint8)
		sh=torch.cat((wb,ib),dim=1)
	out=_sp_routing_gather_target(sh)
	pa=sp_all_gather(sh) if out is None else torch.ops.symm_mem.multimem_all_gather_out(sh,get_parallel().tp_group.device_group.group_name,out)
	if ids_only:
		out=topk_weights,pa.contiguous().view(topk_ids.dtype).view(-1,topk_ids.shape[1])
	else:
		sp=wb.shape[1]
		out=pa[:,:sp].contiguous().view(topk_weights.dtype),pa[:,sp:].contiguous().view(topk_ids.dtype)
	return out
def _sp_routing_gather_target(shard):
	tg=get_parallel().tp_group
	wo,stt=tg.world_size,_sp_state
	if stt.routing_storage is None:
		if torch.cuda.is_current_stream_capturing(): return None
		import torch.distributed._symmetric_memory as symm_mem
		ro=max(shard.shape[0],_max_shard_rows(wo)+1)
		stt.routing_storage=symm_mem.empty(ro*wo*max(shard.shape[1],64),dtype=torch.uint8,device=shard.device)
		stt.routing_handle=symm_mem.rendezvous(stt.routing_storage,tg.device_group)
	nu=shard.numel()*wo
	if nu>stt.routing_storage.numel() or not stt.routing_handle.multicast_ptr: return None
	return stt.routing_storage[:nu].view(-1,shard.shape[1])
def sp_reduce_scatter(full):
	tg=get_parallel().tp_group
	full=full.contiguous()
	ho=sp_nccl_collectives()
	ou=full.new_empty((full.shape[0]//tg.world_size,*full.shape[1:]),dtype=torch.float32 if ho else None)
	tg.reduce_scatter_tensor(ou,full.float() if ho else full)
	return ou.to(full.dtype)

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
    if input_ids is None or not runs_sp(forward_mode,input_ids.shape[0]):
        return hidden_states, hidden_states_before_norm
    num_tokens = input_ids.shape[0]
    if hidden_states.shape[0]!=num_tokens: hidden_states=sp_exit_gather(hidden_states,num_tokens=num_tokens)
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
    if sp_nccl_collectives(): return False
    if (
        not (_HAS_TORCH_SYMM_MEM_FUSED or getattr(linear, "_sp_use_cutlass", False))
        or linear.bias is not None
    ):
        return False
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    if not isinstance(linear.quant_method, UnquantizedLinearMethod):
        return False
    return linear.weight.dtype in (torch.bfloat16, torch.float16)

def _max_shard_rows(tp_size):
	return -(-get_schedule().chunked_prefill_size//tp_size)
SP_COPY_ENGINE_MIN_TOKENS=2049


def sp_qkv_stage(rows,width,device):
    tp=get_parallel().tp_group
    if rows*tp.world_size<SP_COPY_ENGINE_MIN_TOKENS: return None
    if _sp_state.qkv_alt:
        st,n=_sp_state.early_storage,rows*width
        if st is not None and n<=st.numel(): return st.view(-1)[:n].view(rows,width)
    pool=_cublas_ag_workspaces.get((tp.device_group,width,torch.bfloat16,device),())
    return next((w.storage[:rows] for w in pool if w.capacity>=-(-rows//64)*64),None)


def _bf16_unquantized(linear):
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    return linear.bias is None and isinstance(linear.quant_method,UnquantizedLinearMethod) and linear.weight.dtype==torch.bfloat16


def sp_copy_engine_gather_eligible(linear):
    return sp_nccl_collectives() and _bf16_unquantized(linear) and linear.weight.shape[0]%128==0 and linear.weight.shape[1]%8==0


def sp_dma_matmul(linear,shard,bias,num_tokens):
    tp=get_parallel().tp_group
    ro,k=shard.shape
    n=ro*tp.world_size*k
    st=_sp_state.early_storage
    if st is None or n>st.numel() or not _sp_state.early_handle.multicast_ptr: return None
    g=torch.ops.symm_mem.multimem_all_gather_out(shard.contiguous(),tp.device_group.group_name,st.view(-1)[:n].view(-1,k))[:num_tokens]
    return linear.quant_method.apply(linear,g,bias)

def column_parallel_g_matmul(
    linear, input_parallel: torch.Tensor, bias
) -> torch.Tensor:
    """Megatron SP g for a ColumnParallelLinear participant (qkv / gate_up).

    The input is this rank's sequence shard [M_pad/tp, K]; all-gather it back
    to the full sequence, matmul, and narrow to the real token count (recorded at
    the entry scatter). Eligible Muse Spark layers use one CUTLASS GEMM with
    tile-gated all-gather; other models retain their existing implementation.
    """
    num_tokens = sp_num_tokens()
    tp=get_parallel().tp_group
    if input_parallel.shape[0]*tp.world_size>=SP_COPY_ENGINE_MIN_TOKENS and sp_copy_engine_gather_eligible(linear):
        x=input_parallel.contiguous()
        rows,k=x.shape
        st=_sp_state.early_storage
        pool=_cublas_ag_workspaces.get((tp.device_group,k,x.dtype,x.device),())
        use_alt=st is not None and rows*k<=st.numel() and (x.data_ptr()==st.data_ptr() or (_sp_state.qkv_alt and not any(x.data_ptr()==w.storage.data_ptr() for w in pool)))
        _sp_state.qkv_alt = not use_alt
        alt= (st.view(-1)[:rows*k].view(rows,k),_sp_state.early_handle) if use_alt else None
        return all_gather_matmul_cublas(x,linear.weight,tp.device_group,capacity_rows=_max_shard_rows(tp.world_size),alt=alt)[:num_tokens]
    if sp_copy_engine_gather_eligible(linear) and (out:=sp_dma_matmul(linear,input_parallel,bias,num_tokens)) is not None: return out
    if sp_fused_matmul_eligible(linear):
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
        )
        return mm_outputs[0][:num_tokens]
    gathered = sp_exit_gather(input_parallel, num_tokens=num_tokens)
    return linear.quant_method.apply(linear, gathered, bias)

SP_WEIGHT_GATHER_MIN_ROWS=128
def prepare_route_store():
	from sglang.srt.layers.muse_spark_kernels import r6_moe
	tg=get_parallel().tp_group
	mr=_max_shard_rows(tg.world_size)
	if r6_moe.ROUTE_STORE_MIN_ROWS<=mr<=0xFFFF//r6_moe.TOPK: r6_moe._route_store=r6_moe.RouteStore(tg.device_group,mr)
def prepare_row_parallel_weight_gather(linears):
	if hasattr(linears[0],"_sp_weight_gather"): return
	tg=get_parallel().tp_group
	stt=RowParallelWeightGather([linear.weight for linear in linears],tg.device_group,_max_shard_rows(tg.world_size))
	for la,linear in enumerate(linears): linear._sp_weight_gather=stt,la
def sp_row_store_target(linear,num_rows):
	wg=getattr(linear,"_sp_weight_gather",None)
	if wg is None or torch.cuda.is_current_stream_capturing(): return None
	from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import is_in_breakable_cuda_graph
	bcg=is_in_breakable_cuda_graph()
	if bcg:
		if get_flags().dp.capturing_prefill_graph or not (layernorm_sp_enabled() and num_rows>=_sp_state.min_tokens): return None
	elif not get_forward().sp_active: return None
	stt=wg[0]
	ro=-(-num_rows//stt.world)
	if (bcg and num_rows%stt.world) or not SP_WEIGHT_GATHER_MIN_ROWS<=ro<=stt.max_rows: return None
	return stt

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
    weight_gather=getattr(linear,"_sp_weight_gather",None)
    if weight_gather is not None and bias is None and SP_WEIGHT_GATHER_MIN_ROWS<=padded//tp_size<=weight_gather[0].max_rows:
      return matmul_reduce_scatter_weight_gather(x,*weight_gather,padded)
    if padded != num_tokens:
        x = torch.nn.functional.pad(x, (0, 0, 0, padded - num_tokens))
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
    return sp_reduce_scatter(linear.quant_method.apply(linear,x,bias))
