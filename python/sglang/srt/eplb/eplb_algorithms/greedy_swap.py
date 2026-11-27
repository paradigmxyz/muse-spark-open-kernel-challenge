import torch

MAX_SWAPS = 8
MIN_GAP_DIVISOR = 32


def rebalance_experts(weight, physical_to_logical_map, num_local_physical_experts):
	weight = weight.to(device="cpu", dtype=torch.int64)
	placement = physical_to_logical_map.to(device="cpu", dtype=torch.int64).clone()
	if placement.shape != weight.shape:
		raise ValueError("greedy_swap needs --ep-num-redundant-experts 0")
	slots = num_local_physical_experts
	num_ranks = weight.shape[1] // slots
	for layer in range(weight.shape[0]):
		rank_map = placement[layer].view(num_ranks, slots)
		count = weight[layer][rank_map]
		load = count.sum(dim=1)
		total = int(load.sum())
		for _ in range(MAX_SWAPS):
			high, low = int(load.argmax()), int(load.argmin())
			gap = int(load[high] - load[low])
			if gap * MIN_GAP_DIVISOR <= total // num_ranks:
				break
			gain = count[high, :, None] - count[low, None, :]
			admissible = (gain > 0) & (gain < gap)
			objective = (2 * gain - gap).abs()
			objective[~admissible] = torch.iinfo(torch.int64).max
			a, b = divmod(int(objective.argmin()), slots)
			if not admissible[a, b]:
				break
			moved = int(gain[a, b])
			expert_a, expert_b = int(rank_map[high, a]), int(rank_map[low, b])
			rank_map[high, a], rank_map[low, b] = expert_b, expert_a
			count[high, a] -= moved
			count[low, b] += moved
			load[high] -= moved
			load[low] += moved

	inverse = torch.empty_like(placement)
	inverse.scatter_(1, placement, torch.arange(weight.shape[1]).expand_as(placement))
	return placement, inverse.unsqueeze(-1), torch.ones_like(weight)
