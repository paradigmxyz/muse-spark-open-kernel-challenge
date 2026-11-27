import torch
_ARENA = None
class Arena:
	def __init__(self,tokens,padding,device):
		self.tokens,self.padding = int(tokens),int(padding)
		rows = 8*self.tokens+(32+4)*(self.padding+256)
		self.work = torch.empty((2,rows,4096),dtype=torch.bfloat16,device=device)
		self.output_plane = 0
		self.tiles = torch.empty((self.tokens*8//32+104,4),dtype=torch.int32,device=device)
		self.ntiles = torch.empty(2,dtype=torch.int32,device=device)
		self.rrow = torch.empty((self.tokens,8),dtype=torch.int32,device=device)
		self.done = torch.cuda.Event()
		self.used = False
		self.calls = 0
	def acquire(self,tokens):
		if not 0<tokens<=self.tokens:
			raise RuntimeError(tokens)
		if self.used:
			torch.cuda.current_stream().wait_event(self.done)
		self.calls += 1
		rows = 8*tokens+(32+4)*(self.padding+256)
		return (self.tiles[:tokens*8//32+104],self.ntiles,
			self.work[0,:rows],self.rrow[:tokens],self.work[1,:rows],self.work[self.output_plane,:rows])
	def release(self):
		self.done.record(torch.cuda.current_stream())
		self.used = True
_LOAD_RESTORE = None
def protect_loading(runner):
	global _LOAD_RESTORE
	import os
	if (runner.device!='cuda' or runner.is_draft_worker or _LOAD_RESTORE is not None
		or os.environ.get('PYTORCH_CUDA_ALLOC_CONF') or os.environ.get('PYTORCH_ALLOC_CONF')
		or 'MuseSparkForConditionalGeneration' not in (getattr(runner.model_config.hf_config,'architectures',None) or ())):
		return
	torch.cuda.memory._set_allocator_settings('max_split_size_mb:32')
	_LOAD_RESTORE = 'max_split_size_mb:%d'%(1<<40)
def finish_loading():
	global _LOAD_RESTORE
	if not _LOAD_RESTORE:
		return
	torch.cuda.synchronize()
	torch.cuda.empty_cache()
	torch.cuda.memory._set_allocator_settings(_LOAD_RESTORE)
	_LOAD_RESTORE = ''
def prepare(config):
	from . import serving as S
	global _ARENA
	finish_loading()
	if config.device!='cuda' or config.is_draft_worker or S._STATE.get('dec') is None:
		return
	from sglang.srt.arg_groups.overrides import max_prefill_buffer_tokens
	cap = max_prefill_buffer_tokens(config.server_args)
	if cap<=0:
		cap = config.server_args.context_length or config.server_args.max_prefill_tokens
	cap = max(1,int(cap))
	if _ARENA is not None:
		if _ARENA.tokens!=cap:
			raise RuntimeError('arena')
		return
	_,H = S.kernels()
	_ARENA = Arena(cap,H.MAX_PADDED_ROWS_PER_EXPERT,torch.device('cuda',config.gpu_id))
	if S.SP and cap>=S.SP_MIN_T:
		group = S._tp()
		if group.world_size>1:
			S._sp_comm(group,cap,torch.device('cuda',config.gpu_id))
def acquire(tokens,padding,device):
	if _ARENA is None:
		raise RuntimeError('arena')
	if _ARENA.padding!=padding or _ARENA.work.device!=torch.device(device):
		raise RuntimeError('arena')
	return _ARENA.acquire(tokens)
def release():
	_ARENA.release()
