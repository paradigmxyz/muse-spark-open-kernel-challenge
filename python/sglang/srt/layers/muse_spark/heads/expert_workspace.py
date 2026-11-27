from contextlib import contextmanager
import threading
import sys
import torch
class Workspace:
	def __init__(self,device,grid):
		self.device,self.grid=device,grid
		self.lock=threading.RLock()
		self.local=threading.local()
		self.done=torch.cuda.Event()
		self.used=False
		self.last_stream=None
		self.poisoned=False
	@contextmanager
	def use(self,capture=False):
		if self.poisoned:
			raise RuntimeError('expert workspace')
		depth=getattr(self.local,'depth',0)
		if torch.cuda.is_current_stream_capturing() and not depth:
			raise RuntimeError('capture scope')
		with self.lock:
			if self.poisoned:
				raise RuntimeError('expert workspace')
			self.local.depth=depth+1
			try:
				if depth==0:
					if capture:
						torch.cuda.synchronize(self.device)
					else:
						stream=torch.cuda.current_stream(self.device)
						if self.used and stream.cuda_stream!=self.last_stream:
							stream.wait_event(self.done)
				yield
				if depth==0:
					if capture:
						torch.cuda.synchronize(self.device)
					stream=torch.cuda.current_stream(self.device)
					self.done.record(stream)
					self.used=True
					self.last_stream=stream.cuda_stream
			except BaseException:
				self.poisoned=True
				raise
			finally:
				self.local.depth=depth
@contextmanager
def scope(capture=False):
	serving=sys.modules.get(__package__+'.serving')
	allocations=None if serving is None else serving._STATE.get('expert_allocations')
	if allocations is None:
		yield
	else:
		with allocations['guard'].use(capture=capture):
			yield
