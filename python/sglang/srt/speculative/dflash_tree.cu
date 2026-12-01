struct Offer {
  const float *row;
  float parent_cost;
  float max_score;
  float log_normalizer;
  float cost;
  unsigned remaining;
  unsigned long long prefix_key;
  unsigned long long key;
  int depth;
  int choice;
};

__device__ void refresh(Offer &offer) {
  float highest = -__int_as_float(0x7f800000);
  for (unsigned remaining = offer.remaining; remaining;
       remaining &= remaining - 1) {
    const int slot = __ffs(remaining) - 1;
    if (offer.row[slot] > highest) {
      offer.choice = slot;
      highest = offer.row[slot];
    }
  }
  offer.cost =
      offer.parent_cost + offer.log_normalizer + (offer.max_score - highest);
  offer.key =
      offer.prefix_key | (static_cast<unsigned long long>(offer.choice + 1)
                          << (5 * (7 - offer.depth)));
}

__device__ bool open_row(Offer &offer, const float *row, int depth,
                         float parent_cost, unsigned long long prefix_key) {
  float highest = -__int_as_float(0x7f800000);
  for (int i = 0; i < 16; ++i) {
    if (!isfinite(row[i]))
      return false;
    highest = fmaxf(highest, row[i]);
  }
  float sum = 0.f;
  for (int i = 0; i < 16; ++i)
    sum += expf(row[i] - highest);
  offer = {row,    parent_cost, highest, logf(sum), 0.f,
           65535u, prefix_key,  0,       depth,     0};
  refresh(offer);
  return true;
}

extern "C" __global__ void dflash_plan_selector_tree(
    const long long *anchors, const long long *candidate_ids,
    const float *scores, const long long *greedy,
    const long long *prefix_lengths, long long *tokens, long long *positions,
    long long *child, long long *sibling, unsigned char *ancestors) {
  if (threadIdx.x != 0)
    return;
  const int request = blockIdx.x;
  const int dest = request * 8;
  const float *lattice = scores + request * 7 * 16 * 16;
  const long long *candidates = candidate_ids + request * 7 * 16;
  tokens[dest] = anchors[dest];
  positions[dest] = prefix_lengths[request];
  ancestors[dest] = 1;
  for (int i = 0; i < 8; ++i) {
    child[dest + i] = -1;
    sibling[dest + i] = -1;
  }
  Offer frontier[7];
  bool finite = open_row(frontier[0], lattice, 1, 0.f, 0);
  for (int i = 1; i < 8 && finite; ++i) {
    int best = -1;
    for (int p = 0; p < i; ++p) {
      if (frontier[p].remaining &&
          (best < 0 || frontier[p].cost < frontier[best].cost ||
           (frontier[p].cost == frontier[best].cost &&
            frontier[p].key < frontier[best].key))) {
        best = p;
      }
    }
    Offer chosen = frontier[best];
    frontier[best].remaining &= ~(1u << chosen.choice);
    if (frontier[best].remaining)
      refresh(frontier[best]);
    tokens[dest + i] = candidates[(chosen.depth - 1) * 16 + chosen.choice];
    positions[dest + i] = prefix_lengths[request] + chosen.depth;
    ancestors[dest + i] = ancestors[dest + best] | (1u << i);
    sibling[dest + i] = child[dest + best];
    child[dest + best] = i;
    if (i < 7) {
      frontier[i].remaining = 0;
      if (chosen.depth < 7) {
        const float *next = lattice + (chosen.depth * 16 + chosen.choice) * 16;
        finite = open_row(frontier[i], next, chosen.depth + 1, chosen.cost,
                          chosen.key);
      }
    }
  }
  if (!finite) {
    child[dest] = 1;
    for (int i = 1; i < 8; ++i) {
      tokens[dest + i] = greedy[request * 7 + i - 1];
      positions[dest + i] = prefix_lengths[request] + i;
      ancestors[dest + i] = (2u << i) - 1;
      child[dest + i] = i < 7 ? i + 1 : -1;
      sibling[dest + i] = -1;
    }
  }
}

extern "C" __global__ void build_tree_attention_pages(
    const int *__restrict__ full_prefix, const int *__restrict__ prefix_lengths,
    const long long *__restrict__ proposal_slots,
    const unsigned char *__restrict__ ancestry,
    const long long *__restrict__ full_to_swa,
    int *__restrict__ full_prefix_lengths, int *__restrict__ swa_prefix,
    int *__restrict__ swa_prefix_lengths, int *__restrict__ full_suffix,
    int *__restrict__ full_suffix_lengths, int *__restrict__ swa_suffix,
    int *__restrict__ swa_suffix_lengths, int prefix_stride, int window,
    int active_requests) {
  constexpr int width = 8;
  const int request = blockIdx.x;
  const int lane = threadIdx.x;
  const int row = request * width + lane;
  const int prefix = prefix_lengths[request];
  const int common_capacity = window - width;
  const bool live = request < active_requests && ancestry[request * width];
  const int common_length = live ? min(prefix, common_capacity) : 0;
  const int *request_pages = full_prefix + request * prefix_stride;
  const int col = blockIdx.y * blockDim.x + lane;
  if (col < common_capacity) {
    swa_prefix[request * common_capacity + col] =
        col < common_length
            ? full_to_swa[request_pages[prefix - common_length + col]]
            : 0;
  }
  if (blockIdx.y != 0 || lane >= width)
    return;

  if (lane == 0) {
    full_prefix_lengths[request] = live ? prefix : 0;
    swa_prefix_lengths[request] = common_length;
  }
  unsigned bits = live ? ancestry[row] : 0;
  const int ancestors = __popc(bits);
  const int visible = bits ? min(prefix, window - ancestors) : 0;
  const int older = visible - common_length;
  full_suffix_lengths[row] = bits ? ancestors : 1;
  swa_suffix_lengths[row] = bits ? older + ancestors : 1;
  for (int i = 0; i < width; ++i) {
    full_suffix[row * width + i] = 0;
    swa_suffix[row * width + i] = 0;
  }
  if (!bits)
    return;
  for (int i = 0; i < older; ++i) {
    swa_suffix[row * width + i] =
        full_to_swa[request_pages[prefix - visible + i]];
  }
  for (int i = 0; bits; ++i, bits &= bits - 1) {
    const int offset = __ffs(bits) - 1;
    const int slot = proposal_slots[request * width + offset];
    full_suffix[row * width + i] = slot;
    swa_suffix[row * width + older + i] = full_to_swa[slot];
  }
}
