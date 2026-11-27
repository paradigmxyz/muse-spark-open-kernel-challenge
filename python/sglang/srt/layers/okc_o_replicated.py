import torch
from sglang.srt.distributed.parallel_state import init_model_parallel_group
class ReplicatedO:
 def __init__(self, group, replication):
  self.p = replication
  tp = 8 // replication
  ranks = group.ranks
  kw = dict(local_rank=group.local_rank, backend="nccl", use_pynccl=True,
   use_custom_allreduce=False, use_mscclpp=False,
   use_torch_symm_mem_allreduce=False)
  self.exchange = init_model_parallel_group(
   [[ranks[r+k*tp] for k in range(replication)] for r in range(tp)],
   group_name="okc_o_exchange", **kw)
  self.reduction = init_model_parallel_group(
   [ranks[q*tp:(q+1)*tp] for q in range(replication)],
   group_name="okc_o_reduction", **kw)
 def refresh(self, attention):
  weight = attention.o_proj.weight
  g = self.exchange
  bank = weight.new_empty((self.p, *weight.shape))
  with g.pynccl_comm.change_state(enable=True):
   g.all_gather_into_tensor(bank.flatten(0, 1), weight)
  peers = getattr(attention, "_okc_o_peers", None)
  if peers is None:
   peers = [None if k == g.rank_in_group else torch.empty_like(weight)
    for k in range(self.p)]
   attention._okc_o_peers = peers
  for k, peer in enumerate(peers):
   if peer is not None:
    peer.copy_(bank[k])
  attention._okc_o_replication = self
 def project(self, attention, x):
  g, reduce = self.exchange, self.reduction
  panels = x.new_empty((self.p, x.shape[0] // self.p, x.shape[1]))
  with g.pynccl_comm.change_state(enable=True):
   g.all_to_all_single(panels.flatten(), x.flatten())
  weights = [attention.o_proj.weight if w is None else w
   for w in attention._okc_o_peers]
  partial = torch.mm(panels[0], weights[0].t())
  for k in range(1, self.p):
   torch.addmm(partial, panels[k], weights[k].t(), out=partial)
  local = x.new_empty((x.shape[0] // 8, weights[0].shape[0]))
  with reduce.pynccl_comm.change_state(enable=True):
   reduce.reduce_scatter_tensor(local, partial)
  return local
