import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
@triton.jit
def _score_transition_tiles(
    ids, unary, proj, anchor, pred, succ, lattice,
    SLOTS: tl.constexpr, RANK: tl.constexpr, ANCHOR_STRIDE: tl.constexpr, K: tl.constexpr,
):
  slot = tl.program_id(0)
  edge = slot % SLOTS
  p = tl.arange(0, 16)
  r = tl.arange(0, RANK)
  anchor_id = tl.load(anchor + (slot // SLOTS) * ANCHOR_STRIDE)
  prev_id = tl.load(ids + (slot - 1) * K + p, (edge > 0) & (p < K), anchor_id)
  next_id = tl.load(ids + slot * K + p, p < K, 0)
  h = tl.load(proj + slot * RANK + r).to(tl.float32)
  a = tl.load(pred + prev_id[:, None] * RANK + r[None, :], p[:, None] < K, 0)
  b = tl.load(succ + next_id[None, :] * RANK + r[:, None], p[None, :] < K, 0)
  weighted = (a.to(tl.float32) * h[None, :]).to(tl.bfloat16)
  dots = tl.dot(weighted, b).to(tl.bfloat16).to(tl.float32)
  logits = tl.load(unary + slot * K + p, p < K, 0)
  tl.store(lattice + slot * K * K + p[:, None] * K + p[None, :], dots + logits[None, :],
           (p[:, None] < K) & (p[None, :] < K))
@triton.jit
def _walk_transitions(
    ids, unary, proj, anchor, pred, succ, lattice, uniforms, temperatures, greedy_mask,
    tokens, proposals, distributions, confidence,
    SLOTS: tl.constexpr, RANK: tl.constexpr, ANCHOR_STRIDE: tl.constexpr, K: tl.constexpr,
    SCORE_ON_PATH: tl.constexpr,
):
  row = tl.program_id(0)
  cols = tl.arange(0, K)
  temperature = tl.load(temperatures + row)
  greedy = tl.load(greedy_mask + row)
  previous = 0
  previous_id = tl.load(anchor + row * ANCHOR_STRIDE)
  for edge in range(SLOTS):
    slot = row * SLOTS + edge
    base = slot * K
    candidates = tl.load(ids + base + cols)
    if SCORE_ON_PATH:
      rank = tl.arange(0, RANK)
      h = tl.load(proj + slot * RANK + rank).to(tl.float32)
      a = tl.load(pred + previous_id * RANK + rank).to(tl.float32)
      b = tl.load(succ + candidates[:, None] * RANK + rank[None, :]).to(tl.float32)
      weighted = (a * h).to(tl.bfloat16).to(tl.float32)
      dots = tl.sum(b * weighted[None, :], 1).to(tl.bfloat16).to(tl.float32)
      scores = dots + tl.load(unary + base + cols)
    else:
      scores = tl.load(lattice + (base + previous) * K + cols)
    if greedy:
            # Match the stock Triton walk, including first-NaN and first-max ties.
      is_nan = scores != scores
      best = tl.max(tl.where(is_nan, -float("inf"), scores), 0)
      hit = tl.where(tl.max(is_nan.to(tl.int32), 0) > 0, is_nan, scores == best)
      index = tl.min(tl.where(hit, cols, K), 0)
      q = tl.where(cols == index, 1.0, 0.0)
    else:
      scaled = scores / temperature
      exponentials = tl.exp(scaled - tl.max(scaled, 0))
      q = exponentials / tl.sum(exponentials, 0)
      uniform = tl.load(uniforms + slot)
      index = tl.minimum(tl.sum((uniform >= tl.cumsum(q, 0)).to(tl.int32), 0), K - 1)
    token = tl.sum(tl.where(cols == index, candidates, 0), 0)
    tl.store(tokens + slot, token)
    tl.store(proposals + base + cols, candidates)
    tl.store(distributions + base + cols, q)
        # Confidence uses the first matching ID, while the walk carries its index.
        # Multiple predecessor rows for the same ID have identical lattice values.
    first = tl.min(tl.where(candidates == token, cols, K), 0)
    exp = libdevice.exp(scores - tl.max(scores, 0))
    total = exp
    for shift in tl.static_range(tl.constexpr(3 if K == 16 else 2), -1, -1):
      total += tl.gather(total, cols ^ (1 << shift), 0)
    prob = tl.div_rn(exp, total)
    tl.store(confidence + slot + tl.full((K,), 0, tl.int32), prob, cols == first)
    previous = index
    previous_id = token
def walk_transitions(ids,unary,projected,anchors,selector,sampler,batch,*,mode="path",warps=4,scores=None):
	_,slots,candidates = ids.shape
	rank = projected.shape[-1]
	pred,succ = selector.predecessor_codebook,selector.successor_codebook
	lattice = unary if scores is None else scores.contiguous()
	if mode=="tiles":
		lattice = unary.new_empty((batch,slots,candidates,candidates))
		_score_transition_tiles[(batch*slots,)](
			ids,unary,projected,anchors,pred,succ,lattice,
			slots,rank,anchors.stride(0),candidates,num_warps=4,
		)
	_walk_transitions[(batch,)](
			ids,unary,projected,anchors,pred,succ,lattice,
			sampler.uniforms[:batch].uniform_(),sampler.temperatures,sampler.greedy_mask,
			sampler.out,sampler.candidate_out,sampler.q_out,sampler.conf,
			slots,rank,anchors.stride(0),candidates,mode=="path",
			num_warps=warps if mode=="path" else 1,enable_fp_fusion=False,
	)
