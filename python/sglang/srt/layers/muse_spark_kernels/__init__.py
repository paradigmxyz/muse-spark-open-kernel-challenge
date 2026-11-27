from __future__ import annotations
import functools
from dataclasses import dataclass
from typing import Any,Callable,Dict,Optional
import torch
from sglang.srt.runtime_context import get_platform
@dataclass(frozen=True)
class ExpertLayout:
	name:str
	encode:Callable[[torch.nn.Module],Dict[str,torch.Tensor]]
	supports_layer:Callable[[torch.nn.Module],bool]
@dataclass(frozen=True)
class ExpertEngine:
	name:str
	layout:str
	build:Callable[[],Any]
	forward:Callable[...,torch.Tensor]
	supports:Callable[[],bool]
	supports_layer:Callable[[torch.nn.Module],bool]
	route:Optional[Callable[...,Any]]=None
	max_tokens:Optional[int]=None
	priority:int=0
@dataclass(frozen=True)
class KernelOp:
	name:str
	op:str
	build:Callable[[],Any]
	forward:Callable[...,Any]
	supports:Callable[[],bool]
	max_tokens:Optional[int]=None
	min_tokens:int=1
	priority:int=0
_layouts= {}
_engines= {}
_ops= {}
def register(provider):
	ta=_layouts if isinstance(provider,ExpertLayout) else _engines if isinstance(provider,ExpertEngine) else _ops
	ta[provider.name]=provider
@functools.cache
def _load_providers():
	from .providers import attention,gemm  # noqa: F401
def expert_layouts():
	_load_providers()
	return _layouts
def expert_engines():
	_load_providers()
	return _engines
def kernel_ops():
	_load_providers()
	return _ops
_table= {}
_by_tokens= {}
def bind(kernels,built):
	for ke in sorted(kernels,key=lambda k: (-k.priority,k.name)):
		if ke.name in built: _table.setdefault(ke.op,[]).append((ke,built[ke.name]))
	_by_tokens.clear()
def _with_live_forward_batch(kernel):
	from sglang.srt.model_executor.forward_batch_info import ForwardBatch
	from sglang.srt.model_executor.runner_backend_utils import tc_piecewise_cuda_graph
	def run(*args,**kwargs):
		co=tc_piecewise_cuda_graph.get_tc_piecewise_forward_context()
		live=getattr(co,"forward_batch",None)
		if live is not None:
			args=tuple(live if isinstance(a,ForwardBatch) else a for a in args)
			kwargs= {k:live if isinstance(v,ForwardBatch) else v for k,v in kwargs.items()}
		return kernel(*args,**kwargs)
	return run
def lookup(op,num_tokens,_=None,*,graph_break=False):
	key=op,num_tokens,graph_break
	if key not in _by_tokens:
		kernel=next(
			(functools.partial(kernel.forward,module) for kernel,module in _table.get(op,())
			if kernel.min_tokens<=num_tokens and (kernel.max_tokens is None or num_tokens<=kernel.max_tokens)),None)
		if kernel is not None and graph_break:
			from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import eager_on_graph
			kernel=eager_on_graph(True)(_with_live_forward_batch(kernel))
		_by_tokens[key]=kernel
	return _by_tokens[key]
def sm90():
	return get_platform().is_sm90
def attn_layer_common(attn,backend,pool):
	la,rp=attn.attn,attn.rotary_emb
	if la.sliding_window_size>0:
		ro=la.sliding_window_size==2047 and rp is not None and not rp.is_neox_style and float(rp.base)==500000.0 and rp.rotary_dim==64
	else:
		ro=rp is None
	return (
		ro and type(backend).__name__=="FlashAttentionBackend" and backend.page_size==1 and not backend.use_mla
		and not getattr(backend,"fa_skip_kv_cache",False) and type(pool).__name__ in ("SWAKVPool","MHATokenToKVPool")
		and pool.dtype==torch.float8_e4m3fn and (attn.num_heads,attn.num_kv_heads,attn.head_dim)== (16,2,64)
		and attn.use_qk_norm and attn.use_o_norm and attn.use_o_gate and attn.norm_eps==1e-5 and la.k_scale is None
		and la.v_scale is None and not la.logit_cap)
