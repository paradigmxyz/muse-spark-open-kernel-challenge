import concurrent.futures
import logging
import time
import torch
from . import bind,expert_engines,expert_layouts,kernel_ops,r6_moe
logger=logging.getLogger(__name__)
_BUILD_THREADS=2
JOIN_TIMEOUT_S=600.0
_futures= {}
_built=None
_started=False
def rank_min(flags):
	from sglang.srt.distributed import get_tp_group
	values=torch.tensor([1 if f else 0 for f in flags],dtype=torch.int32)
	if values.numel(): torch.distributed.all_reduce(values,op=torch.distributed.ReduceOp.MIN,group=get_tp_group().cpu_group)
	return [bool(v) for v in values.tolist()]
def _on_device(build,device):
	def run():
		torch.cuda.set_device(device)
		return build()
	return run
def _launch_builds(builds):
	global _started
	if _started or not builds: return
	_started=True
	na=sorted(builds)
	sh=torch.distributed.get_rank()%len(na)
	de=torch.cuda.current_device()
	po=concurrent.futures.ThreadPoolExecutor(max_workers=_BUILD_THREADS,thread_name_prefix="muse-kernel-build")
	for nm in na[sh:]+na[:sh]: _futures[nm]=po.submit(_on_device(builds[nm],de))
	po.shutdown(wait=False)
def _join_builds():
	global _built
	if _built is not None: return _built
	de=time.perf_counter()+JOIN_TIMEOUT_S
	names=sorted(_futures)
	local= {}
	for name in names:
		try:
			local[name]=_futures[name].result(timeout=max(0.0,de-time.perf_counter()))
		except Exception as exc:
			logger.warning("Muse Spark kernel %s is unavailable (%s: %s); its layers use the stock path",name,type(exc).__name__,str(exc) or "no build within the join timeout")
	agreed=rank_min([name in local for name in names])
	_built= {name:local[name] for name,ok in zip(names,agreed) if ok}
	if names: logger.info("Muse Spark kernels usable on every rank: %s of %s",sorted(_built) or "none",names)
	return _built
_eligible=None
_eligible_ops= []
DEFERRED=object()
def _gate(check,subject,name):
	try:
		return bool(check(subject) if subject is not None else check())
	except Exception:
		logger.exception("Muse Spark kernel %s: gate raised; not used",name)
		return False
def start_builds():
	global _eligible
	if _eligible is not None: return
	_eligible= [e for e in sorted(expert_engines().values(),key=lambda e:e.name) if _gate(e.supports,None,e.name)]
	_eligible_ops.extend(op for op in sorted(kernel_ops().values(),key=lambda k:k.name) if _gate(op.supports,None,op.name))
	_launch_builds({k.name:k.build for k in [*_eligible,*_eligible_ops]})
def defer_marlin_repack(experts):
	if not _eligible: return False
	layouts=expert_layouts()
	if not any(_gate(layouts[e.layout].supports_layer,experts,e.layout) for e in _eligible): return False
	experts.kernel_experts=DEFERRED
	experts._forward_marlin=DEFERRED
	return True
class KernelExperts:
	def __init__(self,experts,engines,tensor_names):
		self.experts=experts
		self.local_start=experts.local_expert_offset
		self.tensor_names=tuple(tensor_names)
		self._engines=list(engines)
		self._by_tokens= {}
		self._planned=None
	def tensor(self,name):
		return getattr(self.experts,name)
	@property
	def norm_weight(self):
		return self.experts._post_expert_norm_weight
	def engine_for(self,num_tokens):
		hit=self._by_tokens.get(num_tokens)
		if hit is None:
			hit=next((engine,module) for engine,module in self._engines if _serves(engine,num_tokens))
			self._by_tokens[num_tokens]=hit
		return hit
	def plan_routes(self,topk_ids,stream):
		en,mo=self.engine_for(topk_ids.shape[0])
		if en.route is not None:
			stream.wait_stream(torch.cuda.current_stream())
			with torch.cuda.stream(stream):
				ro=en.route(mo,topk_ids,self)
			if ro is not None: self._planned=topk_ids,ro,stream
	def __call__(self,hidden_states,topk_scores,topk_ids,post_expert_norm,pre_expert_norm=None):
		ex=self.experts
		if pre_expert_norm is not None: hidden_states=pre_expert_norm(hidden_states)
		if ex._post_expert_norm is not post_expert_norm: ex.set_post_expert_norm(post_expert_norm)
		en,mo=self.engine_for(hidden_states.shape[0])
		return en.forward(mo,hidden_states,topk_ids,topk_scores,self,routes=r6_moe.take_routes(self,topk_ids))
def _serves(engine,num_tokens):
	return engine.max_tokens is None or num_tokens<=engine.max_tokens
def _plan(experts,built,layouts,engines):
	be=None
	for layout in sorted(layouts.values(),key=lambda lay:lay.name):
		if not _gate(layout.supports_layer,experts,layout.name): continue
		usable=sorted(
			(e for e in engines.values() if e.layout==layout.name and e.name in built
			and _gate(e.supports_layer,experts,e.name)),key=lambda e: (-e.priority,e.name))
		if not any(e.max_tokens is None for e in usable): continue
		cut=next(i for i,e in enumerate(usable) if e.max_tokens is None)
		if be is None or usable[0].priority>be[1][0].priority: be=layout,usable[:cut+1]
	return be
def _commit(experts,engines,built,tensors):
	for _,na in experts.quant_method._MARLIN_PARAM_ALIASES:
		if na in experts._parameters:
			del experts._parameters[na]
		elif hasattr(experts,na): delattr(experts,na)
	for nm,te in tensors.items(): experts.register_buffer(nm,te,persistent=False)
	experts.kernel_experts=KernelExperts(experts,[(e,built[e.name]) for e in engines],tensors)
	experts._forward_marlin=experts.kernel_experts
	experts._expert_map=None
@torch.no_grad()
def finish(model):
	pending= [m for m in model.modules() if getattr(m,"kernel_experts",None) is DEFERRED]
	if not (pending or _eligible_ops): return
	built=_join_builds()
	bind(_eligible_ops,built)
	if not pending: return
	layouts,engines=expert_layouts(),expert_engines()
	for index,experts in enumerate(pending):
		norm=getattr(experts,"post_expert_norm",None)
		if norm is not None and experts._post_expert_norm is not norm: experts.set_post_expert_norm(norm)
		plan=_plan(experts,built,layouts,engines)
		tensors=None
		if plan is not None:
			try:
				tensors=plan[0].encode(experts)
			except Exception as exc:
				tensors=None
				logger.warning("Muse Spark experts layer %d: layout %s refused (%s: %s)",index,plan[0].name,type(exc).__name__,exc)
		if rank_min([tensors is not None])[0]:
			_commit(experts,plan[1],built,tensors)
		else:
			tensors=None
			experts.kernel_experts=None
			del experts._forward_marlin
			experts.quant_method._process_weights_for_marlin(experts)
		torch.cuda.empty_cache()
