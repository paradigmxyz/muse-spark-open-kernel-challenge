# okc: problem=muse_attention_decode
# Native source below: a "// name" line opens each part, a section label of this one file, not a file to open.
"""Fused gated attention decode / verify step for Muse Spark Open (FP8 E4M3 paged KV cache, GQA 16/2, head dim 64).
A call is one kernel launch: QK-norm (+RoPE), FP8 cache write, attention, merge, RMSNorm * sigmoid(gate). Only
_split_kv_pieces_kernel_fn's shapes launch several, one per block.

Kernel families:
  cluster:     batch 1 sliding. CTAs in 16-CTA clusters exchange partials through distributed shared memory (DSMEM).
  self-gather: each CTA gathers its own tiles, no producer warps. Plan N: a variant number in _SELF_GATHER_PLANS.
  one wave:    a producer warpgroup feeds consumer warpgroups, every CTA resident, at most one per SM, one pass over the tiles.
  split-KV:    each output is split by keys over CTAs, which merge partials in FP32 through a global workspace.
               flat: one grid over all requests' keys laid end to end. per request: a grid of splits x requests, where
               MODE 1 is the plain merge (last CTA finalizes), MODE 3 the cooperative one (every CTA finalizes a slice of
               the rows). Three builds of one source (split_kv_attention.cuh): split_kv_decode (q_len 1),
               split_kv_verify (q_len 8, code-space P), split_kv_fallback (q_len 8, exp2 rounded to E4M3).
  code-space P: P written straight as E4M3 codes without exp2 (attention_common.cuh).
Grids, tile counts and split factors are sized for the scored shapes (batch 1, 16, 32; context 80,000), and a shape off
the table below changes kernel family: decode 1 full past 80,640 keys (252 CTAs x 5 tiles) leaves self-gather.

One specialized kernel per shape of the main layout (16 q / 2 kv heads, head dim 64, page size 1, window 2048 or full):
  decode 1   sliding  cluster_decode_attention.cuh `attention::cluster::decode::ClusterDecodeAttentionKernel` (one 16-CTA cluster x 2 tiles, DSMEM
                      reduce-scatter merge)
  decode 1   full     decode_attention.cuh `attention::self_gather::DecodeAttentionKernel`, plan 282
  decode 16  sliding  decode_attention.cuh `attention::self_gather::DecodeAttentionKernel`, plan 201
  decode 16  full     split_kv_attention.cuh flat `SplitKvAttentionKernel<1, true>`
  decode 32  sliding  split_kv_attention.cuh `SplitKvAttentionKernel<1, false, 1>`
  decode 32  full     split_kv_attention.cuh flat `SplitKvAttentionKernel<1, true>`
  verify 1   sliding  cluster_verify_attention.cuh `attention::cluster::verify::ClusterVerifyAttentionKernel` (one 16-CTA cluster per kv head,
                      code-space P, new keys in the newest warpgroup's tensor-core tile)
  verify 1   full     single_request_verify_full_attention.cuh `SingleRequestVerifyFullKernel<false>` (one wave, code-space P)
  verify 16  sliding  batched_verify_sliding_attention.cuh `BatchedVerifySlidingKernel<8, 4>` (the verify 1 full design on the window, 128 CTAs, code-space P)
  verify 16  full     batched_verify_full_attention.cuh `BatchedVerifyFullKernel` (the verify 1 full design over many requests, code-space P)
  verify 32  sliding  batched_verify_sliding_attention.cuh `BatchedVerifySlidingKernel<4, 8>`
  verify 32  full     batched_verify_full_attention.cuh `BatchedVerifyFullKernel`
Every other shape, first kernel that takes the call (main layout, page size 1 unless stated):
  verify sliding, batch 2..15    sliding_verify_attention.cuh `attention::self_gather::verify::SlidingVerifyAttentionKernel` (code-space P)
  verify sliding, batch 16       batched sliding verify, then the same sliding verify kernel
  verify sliding, other batches  split_kv_verify, `SplitKvAttentionKernel<8, false, 3>` (MODE 3, code-space P)
  verify full, batch 3..31       batched full verify
  verify full, batch 2, 33..64   split_kv_verify, flat `SplitKvAttentionKernel<8, true>`, up to _SPLIT_KV_VERIFY_FULL_KEYS (batch x keys)
  q_len 8, another power-of-two page size, or a call the above refuse   split_kv_verify
  decode full, batch 10..64, at least 40,000 keys   split_kv_decode, flat `SplitKvAttentionKernel<1, true>`
  every other q_len 8 call       split_kv_fallback, `_split_kv_fallback_kernel_fn`, MODE 1, P not in code space
  every other q_len 1 call       split_kv_decode, `_split_kv_fallback_kernel_fn`, MODE 1
  another q_len or page size     in pieces on all of these (`_split_kv_pieces_kernel_fn`)
  outside that layout            plain torch (`_torch_kernel_fn`)
All five extensions are compiled at import, concurrently, each holding only its dispatched instantiations."""

# Approximations in this file that affect accuracy or determinism, and failure paths that can return wrong output.
#
# Under a published rule or an organizer answer, quoted:
# - Queries rounded to FP8 E4M3 in the verify (q_len 8) kernels, by way of FP16 in flat split-KV q_len 8; to FP16 in the
#   decode (q_len 1) kernels. Rule: "attention's queries can be rounded to FP8 E4M3, but nothing coarser."
# - QK^T accumulated in FP16 in the code-space verify kernels (cluster verify, sliding verify, single-request and
#   batched full verify, batched sliding verify, the split_kv_verify build). Elsewhere QK^T and, everywhere, P*V accumulate
#   in FP32; the decode kernels' P and V are FP16 operands: o from P rounded to FP16 (0 below about 2^-25), l from the
#   FP32 P. Rule: "attention can accumulate QK^T and P*V in FP16."
# - P in FP8 E4M3 by bit-level exp2 from an FP16-rounded score in the same code-space kernels: linear between powers of
#   two (+0..6.1% over 2^z), rounded to the nearest code (a step is 1/8 of its power of two: up to about 6%), and linear
#   to 0 below 2^-6. The slope 8 * scale is FP16-rounded too, at most 2^-11 relative. Row sums l use the same codes, so
#   the scale cancels in o / l. The split_kv_fallback build's q_len 8 rounds a fast exp2 to E4M3: see its floor below.
#   Rule: "P in attention can be stored in FP8 E4M3, at any power-of-two scale, and its exp2 can be approximated, for
#   example with a polynomial or bit manipulation."
#   Organizer answer, answered in #muse-open-kernel-challenge on Slack, Nov 3, to "for attention P, within the error
#   bounds, may we compute it with a cheaper exp2 approximation (polynomial or bit-level, from an FP16-rounded score) and
#   store it in E4M3 at a different power-of-two scale than FA3, with QK, PV and all partials staying FP32?": "yes for
#   the kernels challenge". Here QK is not always FP32 and some partials are BF16: the rules on FP16 accumulation
#   above and on partial sums below cover those.
# - Fast exp2 and exp, rsqrt and divide for softmax, sigmoid and norms in every kernel (ex2.approx, __expf, rsqrtf,
#   __fdividef), accurate to BF16 precision; RoPE sin and cos by the fast __sincosf on an angle reduced mod 2 pi, about
#   FP32 precision. Rule: "You can use approximate math as long as it's accurate to BF16 precision. This permits the
#   GPU's fast exp, tanh, rsqrt and the like."
# - Split-KV partial sums held in BF16: o in sliding verify, in the parity hand-off and tagged words of single-request
#   full verify, batched full verify and batched sliding verify. Rule: "Partial sums (split-K, split-KV) can be held in
#   BF16 or FP16 before they're combined".
# - Values kept in FP32 where SGLang rounds to BF16: q and new keys through rmsnorm and RoPE, o through normalization and
#   rmsnorm up to the final BF16 store. Rule: "Activations stay in BF16 or FP32 wherever SGLang's kernel keeps them in
#   BF16".
# - Run-to-run differences from merge order: FP32 atomic merges in DecodeAttentionKernel and the split-KV kernels, and
#   batched full verify's dynamically claimed pool tiles. Organizer answer, answered in #muse-open-kernel-challenge on
#   Slack, Nov 3: "run-to-run nondeterminism as fine as long as calls are within the tolerances".
#
# Our reading of the rules, which no rule or answer states:
# - Code-space P's scale and floor. As in FA3, P is relative to a max, but here it is the max of the first tile a
#   warpgroup takes in its CTA share (per segment on flat grids) that holds keys of the row, not the row's, rounded up to a
#   multiple of 1/8 log2 units so the FP16 bias is exact: the scale is 2^(k/8), not always a whole power of two, and the
#   merge undoes it.
#   CODE_HEADROOM = -2 sets where that max lands: 2^8, where FA3 maps the row max. The offset rises, with a
#   rescale, only when a later key would pass code 126, 0.75 log2 units above that max. Keys about 15 log2 units below
#   the current reference get P = 0: they are still multiplied, and add nothing to o or l. We read this as "any
#   power-of-two scale", and as not "skipping values by their attention weight" because every key is multiplied.
# - What falls below that floor depends on the scores, the grid and where keys sit. A code-space reference is the max of
#   a first tile, usually more than 3 log2 units below the row's max, so its floor lands lower than the whole-row frame's
#   (figures below) and fewer keys read 0. The lost mass grows with the keys a full layer folds into one CTA, so
#   _SPLIT_KV_VERIFY_FULL_KEYS caps the split_kv_verify build's flat grid at 2^22 keys per call.
#   Scored cases, emulated on CPU (16 inputs each): 26-74% of keys at P = 0, 0.01-0.36% of softmax mass lost, at most
#   0.85% in a row. One whole-row frame with the max at 2^8 and zero 18 log2 units below it, on the same scores: 46-81%
#   and 0.03-0.40%. Run on these kernels: error at most 0.50 of the bound on scored cases, and 0.38 on flat scores
#   (sigma 2.5-3.5 log2) with a coherent tail of 30-70K keys.
#   Off the scored batches, the same kinds of data at 80,000 keys per request: at most 0.46 of the bound at batch 15 and 17,
#   0.53 at batch 33 and 0.63 at batch 48, all on code-space kernels.
# - The split_kv_fallback build's P, on q_len 8 calls no other kernel takes (above all full layers past 2^22 keys per
#   call or batch 64). A CTA share's first-tile max maps to 2^0, not 2^8, and E4M3 rounds to 0 below 2^-10, so keys more
#   than 10 log2 units below the offset get P = 0 and are still multiplied. The offset rises only past 2^8, so that can
#   be 18 below a later max.
#   A request takes at least 8 CTAs here. Run on this build at batches 53 to 256, 80,000 keys per request, normal, soft
#   and coherent keys and flat scores (sigma 0.25-1 log2, and 1-3 with a coherent tail): at most 0.61 of the bound (0.55
#   on the flat scores), every case within it. With about 2 CTAs per SM alone, 1 to 4 per request at these batches, it
#   went past the bound from batch 96 up, to 1.83 at batch 256. 8 CTAs also run 1.00 to 1.78x faster than that grid,
#   most at batches 96 (1.33) and 133 to 180 (1.46-1.78).
#
# Failure paths:
# - The tagged-word polls of the one-wave kernels stop at 2^22 polls (about 270 ms) and go on: the finalizer uses what the
#   words hold, which can be the previous call's data, with no signal. The cluster kernels write NaN on a receive
#   timeout. Sliding verify and split-KV's cooperative waits trap.
# - No bound, so a lost CTA hangs the launch: every other stage hand-off of the one-wave and flat kernels (tile and
#   record mbarriers, named barriers, CTA 0's scan of the l tags) and barrier.cluster.wait in the cluster kernels.

import torch

# Extension building.
import concurrent.futures as _extension_futures

from torch.utils.cpp_extension import load_inline as _extension_load_inline

_extension_SM90A = "-gencode=arch=compute_90a,code=sm_90a"
# Host symbols of CUDA translation units stay private to their .so: an extern template's function-local static is
# STB_GNU_UNIQUE otherwise, one copy for every extension in the process, and a second module that builds the same
# launcher skips its once-only setup. Host-only flag: device code is unaffected.
_extension_HIDDEN = "-Xcompiler=-fvisibility=hidden"


def _extension_build(name, cpp, cuda=None, functions=None, nvcc=("-O3", _extension_SM90A), **kw):
    """One extension. `cpp` holds the declarations / bindings (g++), `cuda` the device code (nvcc with `nvcc` flags,
    which decide the generated code and so stay the caller's choice); any other load_inline keyword passes through.
    """
    if cuda:
        kw["cuda_sources"] = cuda
        kw["extra_cuda_cflags"] = [*nvcc, _extension_HIDDEN]

    # The g++ binding TUs include the same shared headers (inline launchers with function-local statics), so they are
    # hidden too; pybind11's module entry point is explicitly exported and stays visible.
    kw["extra_cflags"] = [*kw.get("extra_cflags", ()), "-fvisibility=hidden"]

    return _extension_load_inline(name=name, cpp_sources=cpp, functions=functions, verbose=False, **kw)


def _extension_build_all(problem, jobs):
    """{key: build callable taking the extension name} -> {key: module}, all built concurrently (each nvcc / g++ is
    its own process, so threads overlap them); called once at import, so no extension compiles later. The extension of
    `key` is named f"{problem}_{key}"."""
    with _extension_futures.ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = {key: pool.submit(job, f"{problem}_{key}") for key, job in jobs.items()}
        return {key: future.result() for key, future in futures.items()}


# Host side of the split-KV attention kernels: launch plan, workspace, launch.
#
# Workspace contract: ws_acc [rows][64] / ws_l [rows] are FP32 partial sums in the
# absolute frame (o * 2^m, l * 2^m, m a row's softmax max) and ws_cnt the per-(request,
# pair) tickets and cooperative counters / epochs; all zero at creation. The partial sums and tickets are zero again after
# every launch (whoever finalizes a row resets them); the epochs persist and count launches, and each launch's last arrival
# zeroes the next launch's counter. Every split-KV build of a module can thus share one workspace per device.

_split_kv_attention_HEAD_DIM = 64  # head_dim of the supported layout
_split_kv_attention_Q_HEADS_PER_PAIR = 16  # query heads per KV-head pair (the kernel's unit of work)
_split_kv_attention_MAX_FLAT_BATCH = (
    64  # flat partition: requests per call (the kernels' MAX_SEGMENTS: a CTA keeps <= 64 segments)
)
_split_kv_attention_TILE_KEYS = 64  # keys per pipeline tile
_split_kv_attention_MAX_PAIRS = 4096  # (request, KV pair) slots of the ticket workspace
_split_kv_attention_INDEX_LIMIT = 1 << 31  # 32-bit indexing bound checked by _split_kv_attention_fits
_split_kv_attention_WORKSPACE_MIN_ROWS = (
    1 << 15
)  # _split_kv_attention_workspace grows to at least this many rows
_split_kv_attention_LOG2E = 1.4426950408889634  # log2(e), to full double precision
# the per-request grids of one long request run below the CTA target by this ratio: 2 x 132 SMs gives 252 CTAs
_split_kv_attention_HEADROOM_NUM = 21
_split_kv_attention_HEADROOM_DEN = 22

_split_kv_attention_INV_FREQ = {}
_split_kv_attention_WORKSPACES = {}
_split_kv_attention_NUM_SMS = {}


def _split_kv_attention_cached(cache, key, make):
    """Memoized builder for device properties and small derived tensors."""
    value = cache.get(key)
    if value is None:
        value = make()
        cache[key] = value
    return value


def _split_kv_attention_inv_freq(theta, device):
    """RoPE inverse frequencies, 1 / theta^(2i / head_dim), one per pair (zeros without RoPE)."""

    def make():
        if theta:
            inv_freq = 1.0 / (
                theta
                ** (
                    torch.arange(0, _split_kv_attention_HEAD_DIM, 2, device=device).float()
                    / _split_kv_attention_HEAD_DIM
                )
            )
        else:
            inv_freq = torch.zeros(_split_kv_attention_HEAD_DIM // 2, device=device)
        return inv_freq.float().contiguous()

    return _split_kv_attention_cached(_split_kv_attention_INV_FREQ, (float(theta), str(device)), make)


def _split_kv_attention_workspace(n_rows, device):
    """Persistent FP32 accumulators and int32 counters (see the contract above)."""
    key = str(device)
    workspace = _split_kv_attention_WORKSPACES.get(key)
    if workspace is None or workspace[0].numel() < n_rows * _split_kv_attention_HEAD_DIM:
        n = max(n_rows, _split_kv_attention_WORKSPACE_MIN_ROWS)
        workspace = (
            torch.zeros(n * _split_kv_attention_HEAD_DIM, dtype=torch.float32, device=device),
            torch.zeros(n, dtype=torch.float32, device=device),
            torch.zeros(n, dtype=torch.int32, device=device),
        )
        _split_kv_attention_WORKSPACES[key] = workspace
    return workspace


def _split_kv_attention_num_sms(device):
    return _split_kv_attention_cached(
        _split_kv_attention_NUM_SMS,
        str(device),
        lambda: torch.cuda.get_device_properties(device).multi_processor_count,
    )


def _split_kv_attention_splits(tiles, quota):
    """Splits per (request, KV pair): at least 1, at most one per tile."""
    return max(1, min(tiles, quota))


def _split_kv_attention_copies(n, cap):
    """Workspace copies: at least 1, at most cap."""
    return max(1, min(n, cap))


def _split_kv_attention_tiles(q_len, window, max_pages, page_size):
    """64-key tiles of the longest request the page table allows (sliding: the window plus the block)."""
    keys = max_pages * page_size
    keys_max = min(window + q_len - 1, keys) if window else keys
    return max(1, (keys_max + _split_kv_attention_TILE_KEYS - 1) // _split_kv_attention_TILE_KEYS)


def _split_kv_attention_plan(batch, pairs, q_len, window, max_pages, page_size, device, has_flat_verify=True):
    """Launch plan: n_splits CTAs per (request, KV pair) or, flat, per KV pair over all requests; workspace_copies of the workspace;
    cooperative_finalize = the cooperative finalize (Launch drops it when the grid is not resident). has_flat_verify: the module has the flat
    q_len 8 kernel (else full q_len 8 layers run per request)."""
    num_sms = _split_kv_attention_num_sms(device)
    target = 2 * num_sms
    if not window and 1 < batch <= _split_kv_attention_MAX_FLAT_BATCH and (q_len == 1 or has_flat_verify):
        # Full layer, several requests: equal shares of all requests' keys, about 2 CTAs per SM; q_len 8
        # finalizes grid-wide after all segments.
        return dict(
            n_splits=max(1, target // pairs), flat=1, workspace_copies=1, cooperative_finalize=int(q_len == 8)
        )
    tiles = _split_kv_attention_tiles(q_len, window, max_pages, page_size)
    request_pairs = batch * pairs
    if not window:
        # Long requests: split-KV over 2 CTAs per SM with headroom. Cooperative finalize for q_len 8 and for the long
        # grids (>= 64 splits), whose last-CTA finalize would read and zero tens of KB from one SM.
        n = _split_kv_attention_splits(
            tiles,
            (target * _split_kv_attention_HEADROOM_NUM) // _split_kv_attention_HEADROOM_DEN // request_pairs,
        )
        return dict(
            n_splits=n,
            flat=0,
            workspace_copies=_split_kv_attention_copies(n, 8),
            cooperative_finalize=int(q_len == 8 or n >= 64),
        )
    if q_len == 8:
        # Sliding, q_len 8: about one CTA per SM, plain split-KV plus the cooperative finalize (every CTA normalizes a
        # slice of the rows).
        return dict(
            n_splits=_split_kv_attention_splits(tiles, num_sms // request_pairs),
            flat=0,
            workspace_copies=1,
            cooperative_finalize=1,
        )
    # Sliding, q_len 1: plain split-KV, a single workspace copy.
    return dict(
        n_splits=_split_kv_attention_splits(tiles, target // request_pairs),
        flat=0,
        workspace_copies=1,
        cooperative_finalize=0,
    )


def _split_kv_attention_fits(data):
    """Sizes the kernels' 32-bit indexing and ticket slots cover (caches of any size are fine: 64-bit offsets past 4 GB)."""
    cfg = data["config"]
    out_elems = cfg["batch"] * cfg["q_len"] * cfg["num_q_heads"] * cfg["head_dim"]
    return (
        data["qkv"].numel() < _split_kv_attention_INDEX_LIMIT
        and data["page_table"].numel() < _split_kv_attention_INDEX_LIMIT
        and out_elems < _split_kv_attention_INDEX_LIMIT
        and cfg["batch"] * (cfg["num_kv_heads"] // 2) <= _split_kv_attention_MAX_PAIRS
    )


def _split_kv_attention_run(
    data, extension, n_splits, flat, workspace_copies, cooperative_finalize, pdl=False
):
    """One split_kv_attention_run() of a split-KV build (`extension`); Launch drops cooperative_finalize when the grid is not resident. None when `extension` lacks the
    instantiation the plan implies (nothing enqueued)."""
    cfg = data["config"]
    batch, q_len = cfg["batch"], cfg["q_len"]
    query_heads, kv_heads, head_dim, page_size = (
        cfg["num_q_heads"],
        cfg["num_kv_heads"],
        cfg["head_dim"],
        cfg["page_size"],
    )
    qkv = data["qkv"]
    device = qkv.device
    out = torch.empty((batch, q_len, query_heads * head_dim), dtype=torch.bfloat16, device=device)
    ws_acc, ws_l, ws_cnt = _split_kv_attention_workspace(
        batch * (kv_heads // 2) * workspace_copies * q_len * _split_kv_attention_Q_HEADS_PER_PAIR, device
    )
    scale_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * _split_kv_attention_LOG2E
    ok = extension.split_kv_attention_run(
        qkv,
        data["seq_lens"],
        data["cache_loc"],
        data["k_cache"],
        data["v_cache"],
        data["page_table"],
        data["k_scale"],
        data["v_scale"],
        _split_kv_attention_inv_freq(cfg["rope_theta"], device),
        out,
        ws_acc,
        ws_l,
        ws_cnt,
        batch,
        q_len,
        query_heads,
        kv_heads,
        page_size,
        cfg["window"],
        1 if cfg["rope_theta"] else 0,
        n_splits,
        flat,
        workspace_copies,
        scale_log2,
        bool(cooperative_finalize),
        bool(pdl),
    )
    return out if ok else None


def _split_kv_attention_launch(data, extension, has_flat_verify=True, pdl=False):
    """_split_kv_attention_plan for the shape, then split_kv_attention_run()."""
    cfg = data["config"]
    plan = _split_kv_attention_plan(
        cfg["batch"],
        cfg["num_kv_heads"] // 2,
        cfg["q_len"],
        cfg["window"],
        data["page_table"].shape[1],
        cfg["page_size"],
        data["qkv"].device,
        has_flat_verify,
    )
    return _split_kv_attention_run(
        data,
        extension,
        plan["n_splits"],
        plan["flat"],
        plan["workspace_copies"],
        plan["cooperative_finalize"],
        pdl,
    )


def _split_kv_attention_try(data, extension):
    """_split_kv_attention_launch, or None when the shape exceeds 32-bit indexing or its launch mode is not built in `extension` (decided on
    the host from shapes alone, before anything is enqueued): the caller falls back."""
    return _split_kv_attention_launch(data, extension) if _split_kv_attention_fits(data) else None


# Host side of the self-gather kernels: plan check and workspace. The plan table maps
#   (batch, q_len, sliding) -> (variant, CTAs per request, tiles per CTA (the kernel's compile-time bound)).
#
# Workspace: ws = decode's merge rows (FP32), cnt = tickets and counters (int32); both zero
# at creation. The merge rows and tickets are zero again after every launch (the finalizing
# CTA resets what it used). A verify kernel's epochs persist.
# Its partials are a separate buffer, rewritten every call, and each launch's last arrival
# zeroes the next launch's arrival counter.

_self_gather_WORKSPACE_FLOATS = 1 << 20
_self_gather_COUNTERS = 4096
_self_gather_TILE_KEYS = 64


def _self_gather_plan(data, plans):
    """The plan of this call in `plans`, or None: the self-gather kernels take 16 q / 2 kv heads, head dim 64, page size 1, RoPE
    exactly on sliding layers, and a CTA's share of the longest window / context within the plan's tiles per CTA.
    """
    cfg = data["config"]
    window = cfg["window"]
    if (
        cfg["num_q_heads"] != 16
        or cfg["num_kv_heads"] != 2
        or cfg["head_dim"] != 64
        or cfg["page_size"] != 1
        or bool(window) != bool(cfg["rope_theta"])
    ):
        return None
    q_len = cfg["q_len"]
    plan = plans.get((cfg["batch"], q_len, bool(window)))
    if plan is None:
        return None
    max_pages = data["page_table"].shape[1]
    tiles = -(-(min(window + q_len - 1, max_pages) if window else max_pages) // _self_gather_TILE_KEYS)
    return None if -(-tiles // plan[1]) > plan[2] else plan


def _self_gather_workspace(device):
    """(ws, cnt): the FP32 workspace and int32 counters every self-gather kernel of a module shares, zero at creation."""
    return (
        torch.zeros(_self_gather_WORKSPACE_FLOATS, dtype=torch.float32, device=device),
        torch.zeros(_self_gather_COUNTERS, dtype=torch.int32, device=device),
    )

_ATTENTION_ATTENTION_CALL_TENSORS_H = r'''// attention/attention_call_tensors.h
// The tensors of an attention call, as every torch binding hands them to its kernel's parameters.

#include <cuda_bf16.h>
#include <type_traits>

namespace attention
{
	template<class Params>
	void SetCallTensors(Params& params, const torch::Tensor& qkv, const torch::Tensor& seq_lens, const torch::Tensor& cache_loc,
		const torch::Tensor& k_cache, const torch::Tensor& v_cache, const torch::Tensor& page_table, const torch::Tensor& k_scale,
		const torch::Tensor& v_scale, const torch::Tensor& out)
	{
		using Qkv = std::remove_cv_t<std::remove_pointer_t<decltype(params.qkv)>>;
		params.qkv = reinterpret_cast<const Qkv*>(qkv.data_ptr());
		params.seq_lens = seq_lens.data_ptr<int>();
		params.cache_loc = cache_loc.data_ptr<int64_t>();
		params.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
		params.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
		params.page_table = page_table.data_ptr<int>();
		params.k_scale = k_scale.data_ptr<float>();
		params.v_scale = v_scale.data_ptr<float>();
		params.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
		params.max_pages = static_cast<int>(page_table.size(1));
	}
}

'''
_CORE_TYPES_H = r'''// core/types.h
// Integer aliases for host and device code, standalone: no project or
// third-party includes.

#include <cstdint>

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using i32 = std::int32_t;
using u64 = std::uint64_t;
using i64 = std::int64_t;

using f32 = float;
using f64 = double;

static_assert(sizeof(u64) == 8 && sizeof(i64) == 8 && sizeof(u32) == 4 && sizeof(u16) == 2);

'''
_CORE_CONVERT_CUH = r'''// core/convert.cuh
// Register-only conversions and bit manipulation, sm_90a. Plain asm (ptxas schedules, merges or drops it like ordinary
// arithmetic).

namespace okc::ptx
{
	// {lo, hi} -> one register, lo in the low half (round to nearest).
	__device__ __forceinline__ u32 PackBf16(f32 lo, f32 hi)
	{
		u32 packed;
		asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(packed) : "f"(hi), "f"(lo));
		return packed;
	}

	__device__ __forceinline__ u32 PackF16(f32 lo, f32 hi)
	{
		u32 packed;
		asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(packed) : "f"(hi), "f"(lo));
		return packed;
	}

	// Two floats -> two saturated e4m3 bytes, lo in the low byte.
	__device__ __forceinline__ u16 PackE4m3x2(f32 lo, f32 hi)
	{
		u16 packed;
		asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(packed) : "f"(lo), "f"(hi));
		return packed;
	}

	// Four floats -> four saturated e4m3 bytes in memory order a b c d.
	__device__ __forceinline__ u32 PackE4m3x4(f32 a, f32 b, f32 c, f32 d)
	{
		u32 packed;
		asm("{\n.reg .b16 lo, hi;\ncvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\ncvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
			"mov.b32 %0, {lo, hi};\n}"
			: "=r"(packed)
			: "f"(a), "f"(b), "f"(c), "f"(d));
		return packed;
	}

	// Four e4m3 bytes -> two f16x2 (bytes 0, 1 -> lo; 2, 3 -> hi).
	__device__ __forceinline__ void E4m3x4ToF16(u32 word, u32& lo, u32& hi)
	{
		asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.rn.f16x2.e4m3x2 %0, a;\ncvt.rn.f16x2.e4m3x2 %1, b;\n}"
			: "=r"(lo), "=r"(hi)
			: "r"(word));
	}

	// The two e4m3 bytes of the low / high half of x -> f16x2 (ptxas folds the half select into the operand of F2FP, the
	// SASS instruction of this cvt).
	__device__ __forceinline__ u32 E4m3x2LowToF16(u32 x)
	{
		u32 halves;
		asm("{\n.reg .b16 t;\nmov.b32 {t, _}, %1;\ncvt.rn.f16x2.e4m3x2 %0, t;\n}" : "=r"(halves) : "r"(x));
		return halves;
	}

	__device__ __forceinline__ u32 E4m3x2HighToF16(u32 x)
	{
		u32 halves;
		asm("{\n.reg .b16 t;\nmov.b32 {_, t}, %1;\ncvt.rn.f16x2.e4m3x2 %0, t;\n}" : "=r"(halves) : "r"(x));
		return halves;
	}

	// prmt with one source (bytes of a selected by selector).
	__device__ __forceinline__ u32 Permute(u32 a, u32 selector)
	{
		u32 result;
		asm("prmt.b32 %0, %1, %1, %2;" : "=r"(result) : "r"(a), "r"(selector));
		return result;
	}

	// prmt with two sources.
	__device__ __forceinline__ u32 Permute(u32 a, u32 b, u32 selector)
	{
		u32 result;
		asm("prmt.b32 %0, %1, %2, %3;" : "=r"(result) : "r"(a), "r"(b), "r"(selector));
		return result;
	}

	__device__ __forceinline__ f32 Ex2(f32 x)
	{
		f32 y;
		asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
		return y;
	}
}

'''
_CORE_COPY_CUH = r'''// core/copy.cuh
// Asynchronous copies and L2 cache hints, sm_90a. Shared addresses are u32; completion of the mbarrier forms is
// counted in bytes on the barrier.
// cp.async carries the memory clobber unless named Unfenced (no clobber: ptxas may move ordinary loads / stores across
// the copy).

namespace okc::ptx
{
	// cp.async: src_bytes < 16 zero-fills the rest of the 16 bytes (0: no global read).
	__device__ __forceinline__ void CpAsync16(u32 dst, const void* src, u32 src_bytes)
	{
		asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(src_bytes) : "memory");
	}

	// 16 zero bytes through the cp.async path (no global read; any_src must be a valid global address).
	__device__ __forceinline__ void CpAsync16ZeroUnfenced(u32 dst, const void* any_src)
	{
		asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;" ::"r"(dst), "l"(any_src));
	}

	// With an L2 cache policy (a createpolicy value).
	__device__ __forceinline__ void CpAsync16Hint(u32 dst, const void* src, u32 src_bytes, u64 policy)
	{
		asm volatile(
			"cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;" ::"r"(dst), "l"(src), "r"(src_bytes), "l"(policy)
			: "memory");
	}

	__device__ __forceinline__ void CpAsync4Unfenced(u32 dst, const void* src)
	{
		asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(dst), "l"(src));
	}

	__device__ __forceinline__ void CpAsync8Unfenced(u32 dst, const void* src)
	{
		asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(dst), "l"(src));
	}

	__device__ __forceinline__ void CpAsyncCommit()
	{
		asm volatile("cp.async.commit_group;" ::: "memory");
	}

	// Waits until at most PENDING of this thread's committed groups are still in flight.
	template<i32 PENDING>
	__device__ __forceinline__ void CpAsyncWait()
	{
		asm volatile("cp.async.wait_group %0;" ::"n"(PENDING) : "memory");
	}

	// Bulk copies (contiguous, 16-byte aligned, size a multiple of 16).
	__device__ __forceinline__ void BulkLoad(u32 dst, const void* src, u32 bytes, u32 barrier)
	{
		asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst), "l"(src),
			"r"(bytes), "r"(barrier)
			: "memory");
	}

	// shared -> global, tracked per thread with bulk groups.

	__device__ __forceinline__ void BulkReduceAddF32(f32* dst, u32 src, u32 bytes)
	{
		asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;" ::"l"(dst), "r"(src), "r"(bytes)
			: "memory");
	}

	__device__ __forceinline__ void BulkCommitWaitAll()
	{
		asm volatile("cp.async.bulk.commit_group;\ncp.async.bulk.wait_group 0;" ::: "memory");
	}

	// L2 cache policies for the *Hint forms. Volatile: ptxas keeps one per call site (Pure: it may CSE / hoist).

	__device__ __forceinline__ u64 EvictFirstPolicyPure()
	{
		u64 policy;
		asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
		return policy;
	}

	// Remote shared-memory stores that complete bytes on the receiving CTA's mbarrier (both addresses from MapShared).
	__device__ __forceinline__ void StAsync(u32 cluster_dst, u32 value, u32 cluster_barrier)
	{
		asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(cluster_dst), "r"(value),
			"r"(cluster_barrier)
			: "memory");
	}

	__device__ __forceinline__ void StAsync(u32 cluster_dst, uint4 value, u32 cluster_barrier)
	{
		asm volatile(
			"st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(cluster_dst),
			"r"(value.x), "r"(value.y), "r"(value.z), "r"(value.w), "r"(cluster_barrier)
			: "memory");
	}

	// Line prefetches (hints: no ordering).
	__device__ __forceinline__ void PrefetchL2(const void* address)
	{
		asm volatile("prefetch.global.L2 [%0];" ::"l"(address));
	}
}

'''
_CORE_MEMORY_CUH = r'''// core/memory.cuh
// Global-memory loads / stores with explicit cache or ordering semantics, and other single instructions on memory order,
// launch order and special registers, sm_90a.
// The .s32 / .u32 / .b32 spellings of one access are the same instruction; overloads pick the type.

namespace okc::ptx
{
	// Non-coherent (read-only path) loads, volatile: kept in program order relative to each other.

	__device__ __forceinline__ i32 LoadNcUnfenced(const i32* address)
	{
		i32 value;
		asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(value) : "l"(address));
		return value;
	}

	// GPU-scope acquire loads.
	__device__ __forceinline__ i32 LoadAcquire(const i32* address)
	{
		i32 value;
		asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
		return value;
	}

	// GPU-scope relaxed loads / stores (atomic, no ordering).

	__device__ __forceinline__ u64 LoadRelaxed(const u64* address)
	{
		u64 value;
		asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(value) : "l"(address) : "memory");
		return value;
	}

	__device__ __forceinline__ void StoreRelaxed(u64* address, u64 value)
	{
		asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" ::"l"(address), "l"(value) : "memory");
	}

	// Atomics returning the old value; the template forms take the addend as an immediate.
	__device__ __forceinline__ i32 AtomicAddAcqRel(i32* address, i32 value)
	{
		i32 old;
		asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(address), "r"(value) : "memory");
		return old;
	}

	// Reductions (no return value).

	__device__ __forceinline__ void RedAdd(f32* address, f32 value)
	{
		asm volatile("red.global.add.f32 [%0], %1;" ::"l"(address), "f"(value) : "memory");
	}

	// The v4 form from four scalars: a float4 argument built for the call (make_float4) is not always free, it
	// can change the code NVVM generates around the call.
	__device__ __forceinline__ void RedAdd(f32* address, f32 x, f32 y, f32 z, f32 w)
	{
		asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(address), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
	}

	// Fences.

	__device__ __forceinline__ void MembarCta()
	{
		asm volatile("membar.cta;" ::: "memory");
	}

	// Orders generic-proxy shared accesses before later async-proxy (TMA / bulk / wgmma) accesses.
	__device__ __forceinline__ void FenceProxyAsync()
	{
		asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
	}

	// PDL: wait for the predecessor grid (no-op without the launch attribute) / let the successor launch.
	__device__ __forceinline__ void PdlWait()
	{
		asm volatile("griddepcontrol.wait;" ::: "memory");
	}

	__device__ __forceinline__ void PdlLaunchDependents()
	{
		asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	}
}

'''
_CORE_MMA_CUH = r'''// core/mma.cuh
// Warp-level matrix primitives, sm_90a.
// mma.sync (m16n8k16) updates FP32 accumulators in place and is register-only: plain asm (ptxas schedules it freely).

namespace okc::ptx
{
	__device__ __forceinline__ void LdMatrixX4(u32* fragments, u32 address)
	{
		asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
			: "=r"(fragments[0]), "=r"(fragments[1]), "=r"(fragments[2]), "=r"(fragments[3])
			: "r"(address)
			: "memory");
	}

	__device__ __forceinline__ void LdMatrixX4Trans(u32* fragments, u32 address)
	{
		asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
			: "=r"(fragments[0]), "=r"(fragments[1]), "=r"(fragments[2]), "=r"(fragments[3])
			: "r"(address)
			: "memory");
	}

	__device__ __forceinline__ void StMatrixX4(u32 address, u32 r0, u32 r1, u32 r2, u32 r3)
	{
		asm volatile(
			"stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(address), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
			: "memory");
	}

	// D (4 x f32) += A (4 x bf16x2, row) * B (2 x bf16x2, col).

	__device__ __forceinline__ void MmaF16(f32* acc, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1)
	{
		asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
			: "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
			: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
	}
}

'''
_CORE_SMEM_CUH = r'''// core/smem.cuh
// Shared memory and barrier primitives, sm_90a.
// Addresses are 32-bit shared-window addresses (SharedAddress).
// Cluster addresses come from MapShared.
// Memory wrappers here are asm volatile with a memory clobber; Unfenced means no clobber.

namespace okc::ptx
{
	__device__ __forceinline__ u32 SharedAddress(const void* ptr)
	{
		return static_cast<u32>(__cvta_generic_to_shared(ptr));
	}

	// Named barriers: id 0..15 (0 is __syncthreads), thread count a multiple of 32.
	// The template forms put the id and / or the count into the instruction as immediates.
	__device__ __forceinline__ void NamedBarrierSync(u32 id, u32 threads)
	{
		asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(threads) : "memory");
	}

	template<u32 THREADS>
	__device__ __forceinline__ void NamedBarrierSync(u32 id)
	{
		asm volatile("bar.sync %0, %1;" ::"r"(id), "n"(THREADS) : "memory");
	}

	template<u32 ID, u32 THREADS>
	__device__ __forceinline__ void NamedBarrierSync()
	{
		asm volatile("bar.sync %0, %1;" ::"n"(ID), "n"(THREADS) : "memory");
	}

	__device__ __forceinline__ void NamedBarrierArrive(u32 id, u32 threads)
	{
		asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(threads) : "memory");
	}

	// Cluster identity and address mapping.
	__device__ __forceinline__ u32 ClusterRank()
	{
		u32 rank;
		asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
		return rank;
	}

	__device__ __forceinline__ u32 MapShared(u32 address, u32 rank)
	{
		u32 mapped;
		asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(mapped) : "r"(address), "r"(rank));
		return mapped;
	}

	// Cluster barrier halves and the combined forms.
	__device__ __forceinline__ void ClusterArriveRelaxed()
	{
		asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
	}

	__device__ __forceinline__ void ClusterWait()
	{
		asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
	}
}

'''
_CORE_WARP_CUH = r'''// core/warp.cuh
// Warp-level reductions and warpgroup register reconfiguration, sm_90a.

namespace okc::ptx
{
	// Reductions over the 4 lanes of an aligned quad / the 8 lanes of an aligned octet (mma.sync row groups).
	__device__ __forceinline__ f32 QuadMax(f32 v)
	{
		v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
		v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
		return v;
	}

	__device__ __forceinline__ f32 QuadSum(f32 v)
	{
		v += __shfl_xor_sync(0xffffffffu, v, 1);
		v += __shfl_xor_sync(0xffffffffu, v, 2);
		return v;
	}

	__device__ __forceinline__ f32 OctSum(f32 v)
	{
		v += __shfl_xor_sync(0xffffffffu, v, 1);
		v += __shfl_xor_sync(0xffffffffu, v, 2);
		v += __shfl_xor_sync(0xffffffffu, v, 4);
		return v;
	}

	// setmaxnreg: the warpgroup's per-thread register budget (multiple of 8, 24..256). Warp-specialized kernels
	// shrink producers and grow consumers.
	template<u32 REGISTERS>
	__device__ __forceinline__ void SetMaxNRegInc()
	{
		asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(REGISTERS));
	}

	template<u32 REGISTERS>
	__device__ __forceinline__ void SetMaxNRegDec()
	{
		asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(REGISTERS));
	}
}

'''
_CORE_TRACE_HANDLE_CUH = r'''// core/trace_handle.cuh
// The kernels' and launchers' trace parameters: empty types, nothing is recorded and no code reads them.

namespace okc
{
	template<i32 LANES>
	struct TraceHandle
	{
		static constexpr u32 num_lanes = static_cast<u32>(LANES);
	};
}

'''
_ATTENTION_ATTENTION_COMMON_CUH = r'''// attention/attention_common.cuh
// The fused per-token steps shared by the attention kernels (decode / verify attention on mma.sync, wgmma, 16 q / 2 kv
// heads, head dim 64): the qkv row layout and its loads, q / new-key rmsnorm + RoPE, the new token's e4m3 cache write,
// the KV gather, code-space P and the rmsnorm * sigmoid(gate) finalize.
//
// Terms used by all the attention kernels:
//   tile:   64 consecutive keys, the unit of a gather and of one QK / PV step. K and V tiles in shared memory have
//           128-B rows (both KV heads of a key); 16-B chunk c of row r sits at c ^ (r & 7), the 128-B swizzle.
//   o, l:   a row's softmax numerator (sum of P V) and denominator (sum of P). The output is o / l.
//   g:      in fragment comments, the thread's quad (lane >> 2): it holds accumulator rows g and g + 8.
//   online softmax: P is computed tile by tile relative to a running row max in log2 units; when the max rises, o and l
//           are rescaled.
//   absolute frame: o * 2^m, l * 2^m with m the row's max in log2 units, or in a code-space kernel its offset (clamped
//           to 126). QK-norm bounds the logits, so partials of different keys merge by plain addition, without
//           exchanging their maxima.
//           Cluster verify does not clamp.
//   code-space P: P written straight as FP8 E4M3 codes, without exp2. With z = s * scale - offset in log2 units,
//           code = 56 + 8 z is the e4m3 code of 2^z at integer z >= -6 and linear in between (mantissa = 8 frac(z), so
//           +0..6.1% over 2^z, the same for o and for l within a share). Below code 8 the codes are subnormal, linear to
//           code 0 at z = -7. One HFMA2 per two f16 scores computes
//           v = s * (8 scale) + (1080 - 8 offset): values in [1024, 2048) are the integers 1024 + code (ulp 1), so the
//           HFMA2's own rounding rounds the code and the low byte of v is the code. Scores below code 0 clamp to it
//           (P = 0); codes above 126 raise the offset. The offset is a multiple of 1/8, so the f16 bias is exact.
//   ones rows: 8 extra V^T rows of e4m3 1.0 in the PV wgmma: its columns 64..71 are the row sums of the codes, so l
//           matches exactly what was multiplied.
//
// Hardware names in these comments:
//   HFMA2:  the SM's paired FP16 fused multiply-add, one instruction on a pair of halves. F2FP: packs two values into
//           a pair of narrower ones.
//   MUFU:   the SM's multi-function unit, a slow shared path that serves exp2, rcp and sqrt.
//   IMAD.HI: the high 32 bits of an integer multiply, one instruction.
//   TMA:    the tensor memory accelerator, the hardware behind bulk cp.async copies and mbarrier arrivals.
//   USETMAXREG.TRY_ALLOC: what setmaxnreg.inc spins on until the warpgroup's registers are free.
//   issue-bound: the code's speed is limited by the rate the SM issues instructions, not by memory.

namespace attention
{
	namespace ptx = okc::ptx;

	// qkv row of one token: q 16x64 | k 2x64 | v 2x64 | gate 16x64
	constexpr i32 QKV_ROW = 36 * 64;
	constexpr i32 QKV_K = 1024;
	constexpr i32 QKV_V = 1152;
	constexpr i32 QKV_GATE = 1280;
	constexpr f32 MAX_INIT = -1e30f;
	constexpr f32 LOG2_E = 1.4426950408889634f;
	// Four e4m3 bytes of 1.0: the ones rows of V^T, whose PV columns give the row sums of P.
	constexpr u32 E4M3_ONES = 0x38383838u;
	// lazy online softmax: the running max is only raised when a score passes it by more than this (log2 units)
	constexpr f32 LAZY_MAX_SLACK = 6.f;

	// 8 / 2 consecutive qkv values as bf16 (uint4 / u32). A bf16 row is never written by these kernels: read-only
	// (non-coherent) loads.
	__device__ __forceinline__ uint4 LoadQkv8(const __nv_bfloat16* address)
	{
		return __ldg(reinterpret_cast<const uint4*>(address));
	}

	__device__ __forceinline__ u32 LoadQkv2(const __nv_bfloat16* address)
	{
		return __ldg(reinterpret_cast<const unsigned int*>(address));
	}

	// Bytes from a shared-window address up to the next 1024-B boundary, the 128-B swizzle's pattern: a kernel's layout base
	// (the layouts' ALLOC holds the 1024 B of slack).
	__device__ __forceinline__ u32 PadTo1024(u32 shared_address)
	{
		return (1024u - (shared_address & 1023u)) & 1023u;
	}

	// KV gather; EVICT_FIRST tags the lines L2 evict_first, so a burst of consumed (clean) cache rows is replaced
	// before the L2's other, possibly dirty, lines: fewer write-backs when the L2 is full of dirty data.
	template<bool EVICT_FIRST>
	__device__ __forceinline__ void CpAsync16Gather(u32 dst, const void* src, u32 src_bytes)
	{
		if constexpr (EVICT_FIRST)
		{
			ptx::CpAsync16Hint(dst, src, src_bytes, ptx::EvictFirstPolicyPure());
		}
		else
		{
			ptx::CpAsync16(dst, src, src_bytes);
		}
	}

	// cp.async.wait_group whose pending count folds to a constant in an unrolled loop.
	template<i32 MAX_PENDING>
	__device__ __forceinline__ void CpAsyncWaitPending(i32 pending)
	{
		if constexpr (MAX_PENDING == 0)
		{
			ptx::CpAsyncWait<0>();
		}
		else if (pending == MAX_PENDING)
		{
			ptx::CpAsyncWait<MAX_PENDING>();
		}
		else
		{
			CpAsyncWaitPending<MAX_PENDING - 1>(pending);
		}
	}

	// A branch on every index value: ptxas must issue all index loads before the gathers that follow (it reorders
	// independent loads freely and interleaved them otherwise, adding dependent round trips).
	template<i32 OUTER, i32 INNER>
	__device__ __forceinline__ void IndexBarrier(const i32 (&values)[OUTER][INNER])
	{
		i32 any = 0;
#pragma unroll
		for (i32 i = 0; i < OUTER; ++i)
		{
#pragma unroll
			for (i32 k = 0; k < INNER; ++k)
			{
				any |= values[i][k];
			}
		}

		if (any == 0x7fffffff)
		{
			ptx::MembarCta();
		}
	}

	// Code-space P helpers (see the terms above): QK^T accumulates in f16, scores map to codes.
	__device__ __forceinline__ __half2 AsHalf2(u32 bits)
	{
		return *reinterpret_cast<const __half2*>(&bits);
	}

	__device__ __forceinline__ u32 AsU32(__half2 pair)
	{
		return *reinterpret_cast<const u32*>(&pair);
	}

	// Code-space frame of a warp's rows g and g + 8: the f16 bias 1080 - 8 offset of each (both halves equal), from a max m
	// of the caller's first keyed tile, per CTA share, not the row's: the offset is a multiple of 1/8 mapping m to
	// 2^(6 - CODE_HEADROOM) = 2^8 (code 120), FA3's place for the row max. A later tile may pass m by 0.75 log2 units before
	// code 126 (the largest finite e4m3) raises the offset, and keys about 15 log2 units below m get code 0. A row with no key
	// yet holds CODE_BIAS_NONE, the largest finite f16: its first key overflows at once, a masked key stays -inf, and the
	// offset, -8053 log2 units, gives a partial with no key the absolute-frame factor 0.
	constexpr u32 CODE_BIAS_NONE = 0x7bff7bffu;
	constexpr f32 CODE_HEADROOM = -2.f; // the max sits near the top of the range: the floor stays far below it, and later tiles rescale more often
	constexpr f32 CODE_BIAS_OF_MAX = 1128.f - 8.f * CODE_HEADROOM; // code 120 at H = -2: 1024 + 120 = 8 m + bias

	__device__ __forceinline__ f32 CodeOffset(__half2 bias)
	{
		return (1080.f - __low2float(bias)) * 0.125f;
	}

	// f16 -inf in the score halves selected by mask.
	__device__ __forceinline__ u32 MaskScoreF16(u32 score, u32 mask)
	{
		return (score & ~mask) | (0xfc00fc00u & mask);
	}

	// Each lane's largest f16 score of rows g and g + 8 of an m64n64 tile (wgmma fragment), per half.
	__device__ __forceinline__ void LaneMax(const u32 (&score)[16], __half2& lo_pair, __half2& hi_pair)
	{
		lo_pair = AsHalf2(score[0]);
		hi_pair = AsHalf2(score[1]);
#pragma unroll
		for (i32 n_tile = 1; n_tile < 8; ++n_tile)
		{
			lo_pair = __hmax2(lo_pair, AsHalf2(score[2 * n_tile]));
			hi_pair = __hmax2(hi_pair, AsHalf2(score[2 * n_tile + 1]));
		}
	}

	// The f16 biases of rows g (low half) and g + 8 for the lanes' LaneMax pairs, quad-reduced. A raise costs its dependent
	// chain's latency, not its instruction count: both rows share one reduction, its three shuffles side by side instead of
	// two in a row, and stay in f16. CODE_BIAS_OF_MAX + 512 - 8 m - 1/2 rounds to a whole number in [1024, 2048), where f16's
	// step is 1 (m from -49 to 79 log2 units; a masked row: +inf): the bias is the whole number at or below
	// CODE_BIAS_OF_MAX - 8 m, the offset rounded up to a multiple of 1/8.
	__device__ __forceinline__ __half2 RowBiases(__half2 lo_pair, __half2 hi_pair, __half2 slope)
	{
		const u32 low_halves = ptx::Permute(AsU32(lo_pair), AsU32(hi_pair), 0x5410u);
		const u32 high_halves = ptx::Permute(AsU32(lo_pair), AsU32(hi_pair), 0x7632u);
		const u32 top = AsU32(__hmax2(AsHalf2(low_halves), AsHalf2(high_halves)));
		const u32 side1 = __shfl_xor_sync(0xffffffffu, top, 1);
		const u32 side2 = __shfl_xor_sync(0xffffffffu, top, 2);
		const u32 side3 = __shfl_xor_sync(0xffffffffu, top, 3);
		const __half2 quad_top = __hmax2(__hmax2(AsHalf2(top), AsHalf2(side1)), __hmax2(AsHalf2(side2), AsHalf2(side3)));
		const __half2 half_below = __hfma2(quad_top, __hneg2(slope), AsHalf2(0xb800b800u));
		return __hsub2(__hadd2(half_below, __float2half2_rn(CODE_BIAS_OF_MAX + 512.f)), __float2half2_rn(512.f));
	}

	// The f16 code-space values of a warp's tile (low byte = e4m3 code of P), for rows g, g + 8 of biases bias_lo, bias_hi:
	// first the warp's rows raise their offsets to the tile's max if a code passes 126. Their o (acc[4 n], acc[4 n + 1] for g,
	// + 2, 3 for g + 8) and row sums rescale, the previous tile's PV having finished; a row's first key always overflows, so
	// the first tile takes that path too and there is no other path to fetch. A tile's largest code is that of its largest
	// score: the check needs only the tile's max (HFMA2's rounding is monotonic in the score), so the max comes first and a
	// raise never computes the codes twice. v > 1150 = 0x647e: code 127 is NaN. Warp-uniform. row_sums: acc's ones-row sums of
	// rows g (row_sums[0]) and g + 8 (row_sums[2]), the registers a finalize reads.
	__device__ __forceinline__ void TileCodes(
		const u32 (&score)[16], __half2 slope, __half2& bias_lo, __half2& bias_hi, f32* acc, f32* row_sums, u32 (&codes)[16])
	{
		__half2 lo_pair;
		__half2 hi_pair;
		LaneMax(score, lo_pair, hi_pair);
		const __half2 top_code = __hmax2(__hfma2(lo_pair, slope, bias_lo), __hfma2(hi_pair, slope, bias_hi));
		if (__any_sync(0xffffffffu, !__hble2(top_code, AsHalf2(0x647e647eu))))
		{
			const u32 old_biases = ptx::Permute(AsU32(bias_lo), AsU32(bias_hi), 0x5410u);
			const __half2 new_biases = __hmin2(AsHalf2(old_biases), RowBiases(lo_pair, hi_pair, slope));
			const __half2 raise = __hmul2(__hsub2(new_biases, AsHalf2(old_biases)), AsHalf2(0x30003000u));
			const f32 rescale_lo = ptx::Ex2(__low2float(raise));
			const f32 rescale_hi = ptx::Ex2(__high2float(raise));
#pragma unroll
			for (i32 n_tile = 0; n_tile < 8; ++n_tile)
			{
				acc[4 * n_tile] *= rescale_lo;
				acc[4 * n_tile + 1] *= rescale_lo;
				acc[4 * n_tile + 2] *= rescale_hi;
				acc[4 * n_tile + 3] *= rescale_hi;
			}
			row_sums[0] *= rescale_lo;
			row_sums[2] *= rescale_hi;
			bias_lo = AsHalf2(ptx::Permute(AsU32(new_biases), 0x1010u));
			bias_hi = AsHalf2(ptx::Permute(AsU32(new_biases), 0x3232u));
		}
		const __half2 floor1024 = AsHalf2(0x64006400u);
#pragma unroll
		for (i32 n_tile = 0; n_tile < 8; ++n_tile)
		{
			codes[2 * n_tile] = AsU32(__hmax2(__hfma2(AsHalf2(score[2 * n_tile]), slope, bias_lo), floor1024));
			codes[2 * n_tile + 1] = AsU32(__hmax2(__hfma2(AsHalf2(score[2 * n_tile + 1]), slope, bias_hi), floor1024));
		}
	}

	// Score mask of a warp's tile: keys tile_base + 8 n_tile + 2 quad_lane + {0, 1} outside token_keys(token_lo + half) = (first, last)
	// (token token_lo + half on score[2 n_tile + half]) become f16 -inf.
	template<class TokenKeys>
	__device__ __forceinline__ void MaskKeysOutside(u32 (&score)[16], i32 tile_base, i32 quad_lane, i32 token_lo, TokenKeys token_keys)
	{
#pragma unroll
		for (i32 half = 0; half < 2; ++half)
		{
			const int2 keys = token_keys(token_lo + half);
#pragma unroll
			for (i32 n_tile = 0; n_tile < 8; ++n_tile)
			{
				const i32 pos = tile_base + 8 * n_tile + 2 * quad_lane;
				const u32 mask = ((pos < keys.x || pos > keys.y) ? 0x0000ffffu : 0u)
					| ((pos + 1 < keys.x || pos + 1 > keys.y) ? 0xffff0000u : 0u);
				score[2 * n_tile + half] = MaskScoreF16(score[2 * n_tile + half], mask);
			}
		}
	}

	// A fragments of the two 32-key k-steps of an FP8 RS wgmma: the f16 low bytes (codes) of keys 2 quad_lane, 2 quad_lane + 1 of two
	// n-tiles per register.
	__device__ __forceinline__ void CodeFragments(const u32 (&codes)[16], u32 (&fragments)[2][4])
	{
#pragma unroll
		for (i32 k = 0; k < 2; ++k)
		{
			fragments[k][0] = ptx::Permute(codes[8 * k + 0], codes[8 * k + 2], 0x6420u);
			fragments[k][1] = ptx::Permute(codes[8 * k + 1], codes[8 * k + 3], 0x6420u);
			fragments[k][2] = ptx::Permute(codes[8 * k + 4], codes[8 * k + 6], 0x6420u);
			fragments[k][3] = ptx::Permute(codes[8 * k + 5], codes[8 * k + 7], 0x6420u);
		}
	}

	// V (e4m3, KV head kv_head) -> V^T for the FP8 PV wgmma: warp wg_warp of the warpgroup transposes keys 16 wg_warp .. 16 wg_warp + 15
	// of the 64-key V tile at v_tile (128-B rows, chunk ^ (row & 7)) into 16-B chunk transpose_chunk of the V^T rows (one per
	// dim, same swizzle) at v_transpose, keys within each 16 in the P fragment order (2 quad_lane, 2 quad_lane + 1, 8 + 2 quad_lane, 9 + 2 quad_lane):
	// ldmatrix.trans + prmt + stmatrix.
	__device__ __forceinline__ void TransposeV16(u32 v_tile, u32 v_transpose, i32 kv_head, i32 wg_warp, i32 transpose_chunk, i32 lane)
	{
#pragma unroll
		for (i32 j = 0; j < 2; ++j)
		{
			u32 words[4];
			const i32 matrix = lane >> 3;
			const i32 key = 16 * wg_warp + 8 * (matrix & 1) + (lane & 7);
			const i32 chunk = 4 * kv_head + 2 * j + (matrix >> 1);
			ptx::LdMatrixX4Trans(words, v_tile + key * 128 + ((chunk ^ (key & 7)) << 4));
			const u32 even0 = ptx::Permute(words[0], words[1], 0x6420);
			const u32 odd0 = ptx::Permute(words[0], words[1], 0x7531);
			const u32 even1 = ptx::Permute(words[2], words[3], 0x6420);
			const u32 odd1 = ptx::Permute(words[2], words[3], 0x7531);
			// this lane's stmatrix row: matrix m, row lane & 7
			const i32 dim = 16 * (2 * j + (matrix >> 1)) + 2 * (lane & 7) + (matrix & 1);
			ptx::StMatrixX4(v_transpose + dim * 128 + ((transpose_chunk ^ (dim & 7)) << 4), even0, odd0, even1, odd1);
		}
	}

	// The V^T transpose with its lane math hoisted (loop invariants pinned in registers by the caller): warp wg_warp of the
	// warpgroup transposes keys 16 wg_warp .. of KV head kv_head, tile-relative V offsets load_offsets, absolute V^T addresses store_offsets.
	__device__ __forceinline__ void TransposeOffsets(u32 v_transpose, i32 kv_head, i32 wg_warp, i32 lane, u32 (&load_offsets)[2], u32 (&store_offsets)[2])
	{
		const i32 matrix = lane >> 3;
		const i32 key = 16 * wg_warp + 8 * (matrix & 1) + (lane & 7);
		const i32 transpose_chunk = 4 * kv_head + wg_warp;
#pragma unroll
		for (i32 j = 0; j < 2; ++j)
		{
			const i32 chunk = 4 * kv_head + 2 * j + (matrix >> 1);
			load_offsets[j] = 8192 + key * 128 + ((chunk ^ (key & 7)) << 4);
			const i32 dim = 16 * (2 * j + (matrix >> 1)) + 2 * (lane & 7) + (matrix & 1);
			store_offsets[j] = v_transpose + dim * 128 + ((transpose_chunk ^ (dim & 7)) << 4);
		}
	}

	__device__ __forceinline__ void TransposeHoisted(u32 kv_tile, const u32 (&load_offsets)[2], const u32 (&store_offsets)[2])
	{
#pragma unroll
		for (i32 j = 0; j < 2; ++j)
		{
			u32 words[4];
			ptx::LdMatrixX4Trans(words, kv_tile + load_offsets[j]);
			ptx::StMatrixX4(store_offsets[j], ptx::Permute(words[0], words[1], 0x6420), ptx::Permute(words[0], words[1], 0x7531),
				ptx::Permute(words[2], words[3], 0x6420), ptx::Permute(words[2], words[3], 0x7531));
		}
	}

	__device__ __forceinline__ void Bf16x8ToF32(const uint4& word, f32* dims)
	{
		const __nv_bfloat162* halves = reinterpret_cast<const __nv_bfloat162*>(&word);
#pragma unroll
		for (i32 i = 0; i < 4; ++i)
		{
			const float2 pair = __bfloat1622float2(halves[i]);
			dims[2 * i] = pair.x;
			dims[2 * i + 1] = pair.y;
		}
	}

	// (cos, sin) of the FP32 RoPE angle pos * inv_freq, reduced mod 2 pi by Cody-Waite (3-part 2 pi,
	// exact products for |k| < 2^19), then the hardware sin / cos on [-pi, pi].
	__device__ __forceinline__ float2 RopeCosSin(f32 pos, f32 inv_freq)
	{
		const f32 angle = __fmul_rn(pos, inv_freq);
		const f32 turns = rintf(angle * 0.15915493667125702f);
		f32 reduced = fmaf(-turns, 6.25f, angle);
		reduced = fmaf(-turns, 0.03318530693650246f, reduced);
		reduced = fmaf(-turns, 2.430837753308879e-10f, reduced);
		f32 sine;
		f32 cosine;
		__sincosf(reduced, &sine, &cosine);
		return make_float2(cosine, sine);
	}

	// RoPE on 8 dims (4 pairs) from their (cos, sin).
	__device__ __forceinline__ void RopeFromTable(f32* dims, const float2* table)
	{
#pragma unroll
		for (i32 i = 0; i < 4; ++i)
		{
			const float2 cos_sin = table[i];
			const f32 even = dims[2 * i];
			const f32 odd = dims[2 * i + 1];
			dims[2 * i] = even * cos_sin.x - odd * cos_sin.y;
			dims[2 * i + 1] = even * cos_sin.y + odd * cos_sin.x;
		}
	}

	// RoPE on dims 8 p .. 8 p + 7 (pairs 4 p + i) at position pos.
	__device__ __forceinline__ void Rope8(f32* dims, f32 pos, const f32* inv_freq)
	{
		float2 table[4];
#pragma unroll
		for (i32 i = 0; i < 4; ++i)
		{
			table[i] = RopeCosSin(pos, inv_freq[i]);
		}
		RopeFromTable(dims, table);
	}

	__device__ __forceinline__ f32 Sigmoid(f32 logit)
	{
		return __fdividef(1.f, 1.f + __expf(-logit));
	}

	// rmsnorm factor of a 64-dim head spread over 8 consecutive lanes (8 dims each). Every lane of the warp calls it
	// (shuffles).
	__device__ __forceinline__ f32 RmsScale8(const f32* dims)
	{
		f32 sum_squares = 0.f;
#pragma unroll
		for (i32 i = 0; i < 8; ++i)
		{
			sum_squares += dims[i] * dims[i];
		}
		sum_squares = ptx::OctSum(sum_squares);
		return rsqrtf(sum_squares * (1.f / 64.f) + 1e-5f);
	}

	// A lane's 8 q (or new-key) dims: bf16 -> rmsnorm -> RoPE (`rope(x)`, a no-op on full layers), in place.
	template<class Rope>
	__device__ __forceinline__ void NormRope8(const uint4& raw, f32* dims, Rope rope)
	{
		Bf16x8ToF32(raw, dims);
		const f32 rms_scale = RmsScale8(dims);
#pragma unroll
		for (i32 i = 0; i < 8; ++i)
		{
			dims[i] *= rms_scale;
		}
		rope(dims);
	}

	__device__ __forceinline__ uint2 PackE4m3x8(const f32* dims)
	{
		return make_uint2(ptx::PackE4m3x4(dims[0], dims[1], dims[2], dims[3]), ptx::PackE4m3x4(dims[4], dims[5], dims[6], dims[7]));
	}

	// The new token's 8 dims of k (is_key: rmsnorm + RoPE) or v as the cache's e4m3 (x / scale). Every lane of the warp
	// calls it (the rmsnorm shuffles); is_key is uniform over each 8-lane group. x * (1 / scale) rounds like x / scale
	// for power-of-two cache scales; for any other scale it may differ by one f32 ulp before the e4m3 rounding.
	template<class Rope>
	__device__ __forceinline__ uint2 NewKvE4m3x8(const uint4& raw, bool is_key, f32 scale, Rope rope)
	{
		f32 dims[8];
		Bf16x8ToF32(raw, dims);
		const f32 rms_scale = RmsScale8(dims);
		if (is_key)
		{
#pragma unroll
			for (i32 i = 0; i < 8; ++i)
			{
				dims[i] *= rms_scale;
			}
			rope(dims);
		}
		const f32 inv_scale = __frcp_rn(scale);
#pragma unroll
		for (i32 i = 0; i < 8; ++i)
		{
			dims[i] *= inv_scale;
		}
		return PackE4m3x8(dims);
	}

	// The new token's 8 e4m3 bytes (kv head kv_head, dims 8 part ..) to its cache row and to row tile_row of a K or V
	// tile in shared memory (128-B rows, 16-B chunk c at c ^ (row & 7)), so the tile needs no gather of that row.
	__device__ __forceinline__ void StoreNewKv(uint2 packed, u8* cache, i64 cache_row, i32 kv_head, i32 part, u8* tile, i32 tile_row)
	{
		*reinterpret_cast<uint2*>(cache + cache_row * 128 + kv_head * 64 + part * 8) = packed;
		const i32 chunk = kv_head * 4 + (part >> 1);
		*reinterpret_cast<uint2*>(tile + tile_row * 128 + ((chunk ^ (tile_row & 7)) << 4) + (part & 1) * 8) = packed;
	}

	// Finalize of one head row spread over a warp (lane: dims 2 lane, 2 lane + 1): y * normalizer (the softmax normalization),
	// rmsnorm, * sigmoid(gate); returns the lane's two outputs as bf16x2.
	__device__ __forceinline__ u32 GatedRmsNorm2(f32 out_even, f32 out_odd, f32 normalizer, u32 gate_word)
	{
		out_even *= normalizer;
		out_odd *= normalizer;
		f32 sum_squares = out_even * out_even + out_odd * out_odd;
#pragma unroll
		for (i32 offset = 1; offset < 32; offset <<= 1)
		{
			sum_squares += __shfl_xor_sync(0xffffffffu, sum_squares, offset);
		}
		const f32 rms_scale = rsqrtf(sum_squares * (1.f / 64.f) + 1e-5f);
		const float2 gate = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gate_word));
		return ptx::PackBf16(out_even * rms_scale * Sigmoid(gate.x), out_odd * rms_scale * Sigmoid(gate.y));
	}

	// Decode (q_len 1) on mma.sync m16n8k16, block diagonal over the two KV heads (self-gather and cluster decode):

	// q of head thread >> 3, dims 8 (thread & 7) ..: rmsnorm (+ RoPE) -> f16 [16 heads][64] at q_smem.
	template<class Rope>
	__device__ __forceinline__ void StageQF16(u8* q_smem, i32 thread, const uint4& raw, Rope rope)
	{
		f32 dims[8];
		NormRope8(raw, dims, rope);
		const uint4 packed =
			make_uint4(ptx::PackF16(dims[0], dims[1]), ptx::PackF16(dims[2], dims[3]), ptx::PackF16(dims[4], dims[5]), ptx::PackF16(dims[6], dims[7]));
		*reinterpret_cast<uint4*>(q_smem + (thread >> 3) * 128 + (thread & 7) * 16) = packed;
	}

	// Q A-fragments (block diagonal): logical k (2q, 2q + 1) <-> dims (4q, 4q + 1), (8 + 2q, 9 + 2q) <-> (4q + 2, 4q + 3);
	// q_lo: rows g = heads 0-7 (KV head 0's dims), q_hi: rows g + 8 = heads 8-15 (KV head 1's), per 16-dim chunk.
	__device__ __forceinline__ void LoadQFragments(const u8* q_smem, i32 quad, i32 quad_lane, u32 (&q_lo)[4][2], u32 (&q_hi)[4][2])
	{
#pragma unroll
		for (i32 chunk = 0; chunk < 4; ++chunk)
		{
			const uint2 words_lo = *reinterpret_cast<const uint2*>(q_smem + quad * 128 + (16 * chunk + 4 * quad_lane) * 2);
			const uint2 words_hi = *reinterpret_cast<const uint2*>(q_smem + (8 + quad) * 128 + (16 * chunk + 4 * quad_lane) * 2);
			q_lo[chunk][0] = words_lo.x;
			q_lo[chunk][1] = words_lo.y;
			q_hi[chunk][0] = words_hi.x;
			q_hi[chunk][1] = words_hi.y;
		}
	}

	// O += P V over a warp's 16 keys (rows first_row .. first_row + 15 of the e4m3 V tile at v_tile, 128-B rows, swizzled):
	// P rows g x KV head 0 dims (p_lo0, p_lo2: keys 2 quad_lane.., 8 + 2 quad_lane..), rows g + 8 x KV head 1 dims (p_hi1, p_hi3); V e4m3 ->
	// f16 after ldmatrix.trans + prmt. The thread holds dims 16 j + 4 quad_lane + {0..3} of rows g (o[8j], o[8j+4], o[8j+1],
	// o[8j+5]) and g + 8 (o[8j+2], o[8j+6], o[8j+3], o[8j+7]).
	__device__ __forceinline__ void PvMmaF16(f32* acc, u32 v_tile, i32 first_row, i32 lane, u32 p_lo0, u32 p_lo2, u32 p_hi1, u32 p_hi3)
	{
#pragma unroll
		for (i32 j = 0; j < 4; ++j)
		{
			u32 words[4];
			const i32 matrix = lane >> 3;
			const i32 row = first_row + 8 * (matrix & 1) + (lane & 7);
			const i32 chunk = j + 4 * (matrix >> 1);
			ptx::LdMatrixX4Trans(words, v_tile + row * 128 + ((chunk ^ (row & 7)) << 4));
			u32 even[4];
			u32 odd[4];
#pragma unroll
			for (i32 k = 0; k < 4; ++k)
			{
				ptx::E4m3x4ToF16(ptx::Permute(words[k], 0x3120), even[k], odd[k]);
			}
			ptx::MmaF16(acc + 8 * j, p_lo0, 0u, p_lo2, 0u, even[0], even[1]);
			ptx::MmaF16(acc + 8 * j, 0u, p_hi1, 0u, p_hi3, even[2], even[3]);
			ptx::MmaF16(acc + 8 * j + 4, p_lo0, 0u, p_lo2, 0u, odd[0], odd[1]);
			ptx::MmaF16(acc + 8 * j + 4, 0u, p_hi1, 0u, p_hi3, odd[2], odd[3]);
		}
	}
}

'''
_CORE_MBARRIER_CUH = r'''// core/mbarrier.cuh
// mbarrier primitives, sm_90a: init, arrivals, try_wait probes and the wait loops built from them. Barrier arguments are
// shared-window addresses (u32).
//
// Wait forms (not interchangeable: ptxas schedules each differently, so a kernel's code depends on the form it uses):
//   MbarWait                     unbounded, the whole retry loop inside one asm block (branch in PTX, no C++ loop)
//   MbarTryWait*                 one probe returning bool; callers write their own loop, bounded or not
//   MbarWaitBounded<LIMIT>       C++ loop of at most LIMIT probes, false on timeout

namespace okc::ptx
{
	__device__ __forceinline__ void MbarInit(u32 barrier, u32 count)
	{
		asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(barrier), "r"(count) : "memory");
	}

	// Makes barrier initializations visible to the async proxy and to the other CTAs of the cluster.
	__device__ __forceinline__ void FenceMbarrierInit()
	{
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}

	__device__ __forceinline__ void MbarArrive(u32 barrier)
	{
		asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(barrier) : "memory");
	}

	__device__ __forceinline__ void MbarArriveExpectTx(u32 barrier, u32 bytes)
	{
		asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(barrier), "r"(bytes) : "memory");
	}

	// One arrival once all of this thread's earlier cp.async copies have landed (noinc: counted in the init count).
	__device__ __forceinline__ void CpAsyncMbarArrive(u32 barrier)
	{
		asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(barrier) : "memory");
	}

	__device__ __forceinline__ bool MbarTryWait(u32 barrier, u32 parity)
	{
		u32 done;
		asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}"
			: "=r"(done)
			: "r"(barrier), "r"(parity)
			: "memory");
		return done != 0;
	}

	// Unbounded: the retry branch lives inside the asm block. Only for hand-offs whose producer always arrives.
	__device__ __forceinline__ void MbarWait(u32 barrier, u32 parity)
	{
		asm volatile(
			"{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}" ::"r"(barrier),
			"r"(parity)
			: "memory");
	}

	// At most LIMIT probes; false on timeout, and what a timeout means is the caller's choice.
	template<i32 LIMIT>
	__device__ __forceinline__ bool MbarWaitBounded(u32 barrier, u32 parity)
	{
		for (i32 i = 0; i < LIMIT; ++i)
		{
			if (MbarTryWait(barrier, parity))
			{
				return true;
			}
		}
		return false;
	}

	// Generic-pointer overloads: they convert.
	__device__ __forceinline__ void MbarInit(u64* barrier, u32 count)
	{
		MbarInit(SharedAddress(barrier), count);
	}

	__device__ __forceinline__ void MbarArrive(u64* barrier)
	{
		MbarArrive(SharedAddress(barrier));
	}

	__device__ __forceinline__ void MbarArriveExpectTx(u64* barrier, u32 bytes)
	{
		MbarArriveExpectTx(SharedAddress(barrier), bytes);
	}

	__device__ __forceinline__ void MbarWait(u64* barrier, u32 parity)
	{
		MbarWait(SharedAddress(barrier), parity);
	}
}

'''
_CORE_FATAL_H = r'''// core/fatal.h
// Host fatal-error macros: they abort the process.
// OKC_FATAL prints its arguments as source text (error paths only, a formatter isn't worth its code).

#include <cstdio>
#include <cstdlib>

#include <cuda_runtime.h>

#define OKC_FATAL(...)                                                                                                 \
	do                                                                                                                 \
	{                                                                                                                  \
		std::fprintf(stderr, "fatal: %s at %s:%d\n", #__VA_ARGS__, __FILE__, __LINE__);                                 \
		std::abort();                                                                                                  \
	} while (0)

#define OKC_CUDA_CHECK(call)                                                                                           \
	do                                                                                                                 \
	{                                                                                                                  \
		const cudaError_t okc_status_ = (call);                                                                        \
		if (okc_status_ != cudaSuccess)                                                                                \
		{                                                                                                              \
			std::fprintf(stderr, "fatal: %s: %s at %s:%d\n", #call, cudaGetErrorString(okc_status_), __FILE__, __LINE__); \
			std::abort();                                                                                              \
		}                                                                                                              \
	} while (0)

'''
_CORE_LAUNCH_H = r'''// core/launch.h
// Host-side kernel launches through cudaLaunchKernelEx, plus the once-per-kernel function attributes. One place for the
// launch attributes, so every kernel launches the same way.
//   okc::Launch(Kernel, okc::LaunchSpec{ grid, block, smem, stream, true }, args...);
//   okc::Launch<Kernel>(okc::LaunchSpec{ ... }, args...);   // also sets the kernel's function attributes

namespace okc
{
	struct LaunchSpec
	{
		dim3 grid;
		dim3 block;
		u64 smem = 0;
		cudaStream_t stream = nullptr;
		bool pdl = false;           // cudaLaunchAttributeProgrammaticStreamSerialization: the kernel orders itself with
									// griddepcontrol.wait
		dim3 cluster = { 1, 1, 1 }; // CTAs per cluster (attribute only when more than 1; a u32 is a cluster along x)
		bool cooperative = false;   // cudaLaunchAttributeCooperative: the whole grid is co-resident (grid barriers)
	};

	// The arguments convert to the kernel's parameter types (e.g. non-const buffers into const pointer parameters).
	template<class... Params, class... Args>
	cudaError_t Launch(void (*kernel)(Params...), const LaunchSpec& spec, Args... args)
	{
		cudaLaunchConfig_t config = {};
		config.gridDim = spec.grid;
		config.blockDim = spec.block;
		config.dynamicSmemBytes = spec.smem;
		config.stream = spec.stream;
		cudaLaunchAttribute attributes[3];
		u32 count = 0;
		if (spec.pdl)
		{
			attributes[count].id = cudaLaunchAttributeProgrammaticStreamSerialization;
			attributes[count].val.programmaticStreamSerializationAllowed = 1;
			++count;
		}

		if (spec.cluster.x * spec.cluster.y * spec.cluster.z > 1)
		{
			attributes[count].id = cudaLaunchAttributeClusterDimension;
			attributes[count].val.clusterDim.x = spec.cluster.x;
			attributes[count].val.clusterDim.y = spec.cluster.y;
			attributes[count].val.clusterDim.z = spec.cluster.z;
			++count;
		}

		if (spec.cooperative)
		{
			attributes[count].id = cudaLaunchAttributeCooperative;
			attributes[count].val.cooperative = 1;
			++count;
		}

		config.attrs = attributes;
		config.numAttrs = count;
		return cudaLaunchKernelEx(&config, kernel, static_cast<Params>(args)...);
	}

	// cudaFuncAttributeMaxDynamicSharedMemorySize, set only when a launch needs more than any earlier one of this
	// kernel (one host thread launches; the setting is per device and one device is used). 48 KB is the limit without
	// the attribute.
	// Internal linkage on purpose: an extern template's function-local static is STB_GNU_UNIQUE, i.e. one copy for
	// every extension .so in the process, so a second module building the same kernel would skip its attribute call
	// and fail its launch with "invalid argument".
	template<auto KERNEL>
	static void ReserveDynamicSmem(u64 bytes)
	{
		static u64 reserved = 48 * 1024;
		if (bytes > reserved)
		{
			OKC_CUDA_CHECK(cudaFuncSetAttribute(KERNEL, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<i32>(bytes)));
			reserved = bytes;
		}
	}

	// cudaFuncAttributeNonPortableClusterSizeAllowed, set once (clusters of more than 8 CTAs; same linkage rule).
	template<auto KERNEL>
	static void AllowNonPortableCluster()
	{
		static bool allowed = false;
		if (!allowed)
		{
			OKC_CUDA_CHECK(cudaFuncSetAttribute(KERNEL, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
			allowed = true;
		}
	}

	template<auto KERNEL, class... Args>
	cudaError_t Launch(const LaunchSpec& spec, Args... args)
	{
		ReserveDynamicSmem<KERNEL>(spec.smem);
		if (spec.cluster.x * spec.cluster.y * spec.cluster.z > 8)
		{
			AllowNonPortableCluster<KERNEL>();
		}
		return Launch(KERNEL, spec, args...);
	}
}

'''
_CORE_WGMMA_CUH = r'''// core/wgmma.cuh
// wgmma group control and shared-memory matrix descriptors, sm_90a. The mma_async wrappers themselves are in
// wgmma_ops.cuh.
//
// Register pins are empty asm statements that bind registers as in/out operands: with the memory clobber (base
// name) they also order against memory operations; volatile keeps them in program order, so ptxas cannot move a
// use of the bound registers across an asynchronous wgmma boundary (fence / commit / wait) or rematerialize them
// elsewhere.

namespace okc::ptx
{
	__device__ __forceinline__ void WgmmaFence()
	{
		asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
	}

	__device__ __forceinline__ void WgmmaCommit()
	{
		asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
	}

	// Waits until at most PENDING committed wgmma groups of this warpgroup are in flight.
	template<i32 PENDING>
	__device__ __forceinline__ void WgmmaWait()
	{
		asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(PENDING) : "memory");
	}

	enum class Swizzle : u32
	{
		None = 0,
		B128 = 1,
		B64 = 2,
		B32 = 3
	};

	// Shared-memory matrix descriptor: start address, leading / stride byte offsets (bytes, multiples of 16) and the
	// swizzle mode. K-major swizzled tiles ignore the leading byte offset (pass 0, or 16 for an encoded 1).
	template<Swizzle SWIZZLE>
	__device__ __forceinline__ u64 SmemDescriptor(u32 address, u32 leading_bytes, u32 stride_bytes)
	{
		return static_cast<u64>((address & 0x3FFFF) >> 4) | (static_cast<u64>((leading_bytes & 0x3FFFF) >> 4) << 16)
			| (static_cast<u64>((stride_bytes & 0x3FFFF) >> 4) << 32) | (static_cast<u64>(SWIZZLE) << 62);
	}

	__device__ __forceinline__ void PinF32(f32& x)
	{
		asm volatile("" : "+f"(x)::"memory");
	}

	__device__ __forceinline__ void PinU32(u32& x)
	{
		asm volatile("" : "+r"(x)::"memory");
	}

	// Two int values computed at this point (volatile asm keeps program order: e.g. divisions kept above a spin-wait).
	__device__ __forceinline__ void PinI32Unfenced(i32& x, i32& y)
	{
		asm volatile("" : "+r"(x), "+r"(y));
	}

	// 16 registers in one statement (f16 accumulators of an m64n64 tile).
	__device__ __forceinline__ void PinU32x16Unfenced(u32* x)
	{
		asm volatile(""
			: "+r"(x[0]), "+r"(x[1]), "+r"(x[2]), "+r"(x[3]), "+r"(x[4]), "+r"(x[5]), "+r"(x[6]), "+r"(x[7]), "+r"(x[8]),
			"+r"(x[9]), "+r"(x[10]), "+r"(x[11]), "+r"(x[12]), "+r"(x[13]), "+r"(x[14]), "+r"(x[15]));
	}
}

'''
_CORE_WGMMA_OPS_CUH = r'''// core/wgmma_ops.cuh
// wgmma.mma_async wrappers, sm_90a: D[64 x N] (+)= A[64 x K] * B[K x N], one wrapper per (family, N). Every
// accumulator element is bound as its own asm operand, so the register allocator keeps the whole tile in registers
// across the asynchronous group.
//
// Families (Rs: A from registers; B always a descriptor):
//   (Ss: A from a shared-memory descriptor)
//   WgmmaE4m3Rs<N>          e4m3 (K = 32), D += A * B
//   WgmmaE4m3Rs72Split      the same at N = 72, accumulators in two arrays
//   WgmmaE4m3RsScaled<N>    e4m3, scale_d at run time
//   WgmmaE4m3SsScaled<N>    e4m3, both in shared memory, scale_d at run time
//   WgmmaE4m3SsF16Scaled<N> e4m3, both in shared memory, f16 accumulators (N / 4 packed f16x2 registers)
// B operands are K-major unless noted. Accumulator layout: the PTX wgmma fragment order.
// One instantiation per OKC_WGMMA_* line below.

// Operand-string and operand-list tables: OKC_WG_L<n> = "%0, ..., %n-1", OKC_WG_OPS<n>(C, X) = C(X[0]), ...

#define OKC_WG_S0 "%0, %1, %2, %3"
#define OKC_WG_S4 "%4, %5, %6, %7"
#define OKC_WG_S8 "%8, %9, %10, %11"
#define OKC_WG_S12 "%12, %13, %14, %15"
#define OKC_WG_S16 "%16, %17, %18, %19"
#define OKC_WG_S20 "%20, %21, %22, %23"
#define OKC_WG_S24 "%24, %25, %26, %27"
#define OKC_WG_S28 "%28, %29, %30, %31"
#define OKC_WG_S32 "%32, %33, %34, %35"
#define OKC_WG_L2 "%0, %1"
#define OKC_WG_O2(C, X, I) C(X[I]), C(X[I + 1])
#define OKC_WG_O4(C, X, I) C(X[I]), C(X[I + 1]), C(X[I + 2]), C(X[I + 3])
#define OKC_WG_OPS2(C, X) OKC_WG_O2(C, X, 0)
#define OKC_WG_L4 OKC_WG_S0
#define OKC_WG_OPS4(C, X) OKC_WG_O4(C, X, 0)
#define OKC_WG_L8 OKC_WG_L4 ", " OKC_WG_S4
#define OKC_WG_OPS8(C, X) OKC_WG_OPS4(C, X), OKC_WG_O4(C, X, 4)
#define OKC_WG_L12 OKC_WG_L8 ", " OKC_WG_S8
#define OKC_WG_OPS12(C, X) OKC_WG_OPS8(C, X), OKC_WG_O4(C, X, 8)
#define OKC_WG_L16 OKC_WG_L12 ", " OKC_WG_S12
#define OKC_WG_OPS16(C, X) OKC_WG_OPS12(C, X), OKC_WG_O4(C, X, 12)
#define OKC_WG_L20 OKC_WG_L16 ", " OKC_WG_S16
#define OKC_WG_OPS20(C, X) OKC_WG_OPS16(C, X), OKC_WG_O4(C, X, 16)
#define OKC_WG_L24 OKC_WG_L20 ", " OKC_WG_S20
#define OKC_WG_OPS24(C, X) OKC_WG_OPS20(C, X), OKC_WG_O4(C, X, 20)
#define OKC_WG_L28 OKC_WG_L24 ", " OKC_WG_S24
#define OKC_WG_OPS28(C, X) OKC_WG_OPS24(C, X), OKC_WG_O4(C, X, 24)
#define OKC_WG_L32 OKC_WG_L28 ", " OKC_WG_S28
#define OKC_WG_OPS32(C, X) OKC_WG_OPS28(C, X), OKC_WG_O4(C, X, 28)
#define OKC_WG_L36 OKC_WG_L32 ", " OKC_WG_S32
#define OKC_WG_OPS36(C, X) OKC_WG_OPS32(C, X), OKC_WG_O4(C, X, 32)

namespace okc::ptx
{
	template<i32 N>
	__device__ __forceinline__ void WgmmaE4m3Rs(f32* acc, const u32* a, u64 desc_b);

#define OKC_WGMMA_E4M3_RS(N, COUNT, TAIL) \
	template<> \
	__device__ __forceinline__ void WgmmaE4m3Rs<N>(f32* acc, const u32* a, u64 desc_b) \
	{ \
		asm volatile("wgmma.mma_async.sync.aligned.m64n" #N "k32.f32.e4m3.e4m3 {" OKC_WG_L##COUNT "}, " TAIL ";" \
			: OKC_WG_OPS##COUNT("+f", acc) \
			: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b)); \
	}
	OKC_WGMMA_E4M3_RS(72, 36, "{%36, %37, %38, %39}, %40, 1, 1, 1")

	template<i32 N>
	__device__ __forceinline__ void WgmmaE4m3RsScaled(f32* acc, const u32* a, u64 desc_b, i32 scale_d);

#define OKC_WGMMA_E4M3_RS_SCALED(N, COUNT, SCALE, TAIL) \
	template<> \
	__device__ __forceinline__ void WgmmaE4m3RsScaled<N>(f32* acc, const u32* a, u64 desc_b, i32 scale_d) \
	{ \
		asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, " SCALE ", 0;\n" \
			"wgmma.mma_async.sync.aligned.m64n" #N "k32.f32.e4m3.e4m3 {" OKC_WG_L##COUNT "}, " TAIL ";\n}" \
			: OKC_WG_OPS##COUNT("+f", acc) \
			: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b), "r"(scale_d)); \
	}
	OKC_WGMMA_E4M3_RS_SCALED(72, 36, "%41", "{%36, %37, %38, %39}, %40, p, 1, 1")

	template<i32 N>
	__device__ __forceinline__ void WgmmaE4m3SsScaled(f32* acc, u64 desc_a, u64 desc_b, i32 scale_d);

#define OKC_WGMMA_E4M3_SS_SCALED(N, COUNT, SCALE, TAIL) \
	template<> \
	__device__ __forceinline__ void WgmmaE4m3SsScaled<N>(f32* acc, u64 desc_a, u64 desc_b, i32 scale_d) \
	{ \
		asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, " SCALE ", 0;\n" \
			"wgmma.mma_async.sync.aligned.m64n" #N "k32.f32.e4m3.e4m3 {" OKC_WG_L##COUNT "}, " TAIL ";\n}" \
			: OKC_WG_OPS##COUNT("+f", acc) \
			: "l"(desc_a), "l"(desc_b), "r"(scale_d)); \
	}
	OKC_WGMMA_E4M3_SS_SCALED(64, 32, "%34", "%32, %33, p, 1, 1")

	template<i32 N>
	__device__ __forceinline__ void WgmmaE4m3SsF16Scaled(u32* acc, u64 desc_a, u64 desc_b, i32 scale_d);

#define OKC_WGMMA_E4M3_SS_F16_SCALED(N, COUNT, SCALE, TAIL) \
	template<> \
	__device__ __forceinline__ void WgmmaE4m3SsF16Scaled<N>(u32* acc, u64 desc_a, u64 desc_b, i32 scale_d) \
	{ \
		asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, " SCALE ", 0;\n" \
			"wgmma.mma_async.sync.aligned.m64n" #N "k32.f16.e4m3.e4m3 {" OKC_WG_L##COUNT "}, " TAIL ";\n}" \
			: OKC_WG_OPS##COUNT("+r", acc) \
			: "l"(desc_a), "l"(desc_b), "r"(scale_d)); \
	}
	OKC_WGMMA_E4M3_SS_F16_SCALED(8, 2, "%4", "%2, %3, p, 1, 1")
	OKC_WGMMA_E4M3_SS_F16_SCALED(64, 16, "%18", "%16, %17, p, 1, 1")

	// The e4m3 wgmma at N = 72 with the accumulators in two arrays: acc[32] (columns 0..63) and extra[4] (columns 64..71, e.g.
	// the row sums of a ones column).
	__device__ __forceinline__ void WgmmaE4m3Rs72Split(f32* acc, f32* extra, const u32* a, u64 desc_b)
	{
		asm volatile("wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {" OKC_WG_L36 "}, {%36, %37, %38, %39}, %40, 1, 1, 1;"
			: OKC_WG_OPS32("+f", acc), OKC_WG_O4("+f", extra, 0)
			: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b));
	}
}

'''
_SELF_GATHER_VERIFY_FULL_SOURCE = (
    r'''#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
'''
    + _ATTENTION_ATTENTION_CALL_TENSORS_H
    + _CORE_TYPES_H
    + _CORE_CONVERT_CUH
    + r'''#include <cuda.h>
'''
    + _CORE_COPY_CUH
    + _CORE_MEMORY_CUH
    + _CORE_MMA_CUH
    + _CORE_SMEM_CUH
    + _CORE_WARP_CUH
    + _CORE_TRACE_HANDLE_CUH
    + r'''#include <cuda_fp16.h>
#include <cuda_runtime.h>
'''
    + _ATTENTION_ATTENTION_COMMON_CUH
    + r'''// attention/self_gather_attention_common.cuh
// The self-gather kernels (split-KV without producer warps: each CTA gathers its own tiles and computes on them):
// parameters, workspace layouts and the decode merge / finalize helpers. Qkv = the qkv row's element type.
//
// Fixed layout: 16 query heads, 2 KV heads (one pair), head dim 64, page size 1, FP8 E4M3 cache rows of 128 bytes
// (both KV heads of one token). Keys are counted in tiles of 64 from the NEWEST: tile t covers positions
// [E - 64 (t + 1), E - 64 t) with E = seq + q_len, so the block's new tokens are always the last rows of tile 0.
// Partials are kept in the absolute frame (see attention_common.cuh), so splits merge by plain addition.

namespace attention::self_gather
{
	constexpr i32 MERGE_ROW = 72; // f32 workspace row: o[64] | l | 7 pad (288 B, 16-B multiple)

	template<i32 TRACE_LANES, class Qkv = __nv_bfloat16>
	struct Params
	{
		const Qkv* qkv;
		const i32* seq_lens;
		const i64* cache_loc;
		u8* k_cache;
		u8* v_cache;
		const i32* page_table;
		const f32* k_scale;
		const f32* v_scale;
		const f32* inv_freq;
		__nv_bfloat16* out;
		f32* workspace;   // decode: merge rows, zero between calls (the finalizing CTA zeroes what it read)
		f32* partials; // verify: per-split partials [batch * splits][128 rows][64] bf16, then [batch * splits][128] f32 l
		i32* counters;  // decode tickets / verify epochs and arrival counters (zero at allocation)
		// No code reads this. It stays because it puts the scalars at offset 112 instead of 104: at 104 the compiler builds
		// the sliding verify kernel's masks per thread (about 720 more instructions) and gives decode 1 full 4 more
		// registers. One pad here or before counters is enough.
		const void* pad;
		i32 batch;
		i32 max_pages; // page_table row width
		i32 splits;    // decode: CTAs per request (verify: a compile-time count)
		i32 window;    // 0 on full layers
		f32 qk_scale;  // sm_scale * qk_scale_factor
	};

	// Last CTA of a decode request: sum the COPIES workspace copies of row `row` (dims 8 part .. 8 part + 7), normalize,
	// rmsnorm * sigmoid(gate), store, zero the copies and reset the request's ticket for the next launch. Out of line:
	// once-per-launch code, kept off the main loop's instruction footprint.
	template<i32 COPIES>
	__device__ __noinline__ void DecodeFinalize(
		f32* workspace, __nv_bfloat16* out, i32* counters, i32 request, i32 row, i32 part, uint4 gate_raw, f32 v_scale)
	{
		float4 dims_lo[COPIES];
		float4 dims_hi[COPIES];
		f32 row_sums[COPIES];
#pragma unroll
		for (i32 copy = 0; copy < COPIES; ++copy)
		{
			const f32* src = workspace + static_cast<u64>(request * COPIES + copy) * (16 * MERGE_ROW) + row * MERGE_ROW;
			dims_lo[copy] = __ldcg(reinterpret_cast<const float4*>(src + part * 8));
			dims_hi[copy] = __ldcg(reinterpret_cast<const float4*>(src + part * 8 + 4));
			row_sums[copy] = __ldcg(src + 64);
		}

		f32 output[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
		f32 row_sum = 0.f;
#pragma unroll
		for (i32 copy = 0; copy < COPIES; ++copy)
		{
			output[0] += dims_lo[copy].x;
			output[1] += dims_lo[copy].y;
			output[2] += dims_lo[copy].z;
			output[3] += dims_lo[copy].w;
			output[4] += dims_hi[copy].x;
			output[5] += dims_hi[copy].y;
			output[6] += dims_hi[copy].z;
			output[7] += dims_hi[copy].w;
			row_sum += row_sums[copy];
			f32* dst = workspace + static_cast<u64>(request * COPIES + copy) * (16 * MERGE_ROW) + row * MERGE_ROW;
			*reinterpret_cast<float4*>(dst + part * 8) = make_float4(0.f, 0.f, 0.f, 0.f);
			*reinterpret_cast<float4*>(dst + part * 8 + 4) = make_float4(0.f, 0.f, 0.f, 0.f);
			if (part == 0)
			{
				dst[64] = 0.f;
			}
		}

		const f32 normalizer = __fdividef(v_scale, row_sum);
		f32 sum_squares = 0.f;
#pragma unroll
		for (i32 k = 0; k < 8; ++k)
		{
			output[k] *= normalizer;
			sum_squares += output[k] * output[k];
		}
		sum_squares = ptx::OctSum(sum_squares);
		const f32 rms_scale = rsqrtf(sum_squares * (1.f / 64.f) + 1e-5f);
		f32 gate[8];
		Bf16x8ToF32(gate_raw, gate);
		uint4 packed;
		packed.x = ptx::PackBf16(output[0] * rms_scale * Sigmoid(gate[0]), output[1] * rms_scale * Sigmoid(gate[1]));
		packed.y = ptx::PackBf16(output[2] * rms_scale * Sigmoid(gate[2]), output[3] * rms_scale * Sigmoid(gate[3]));
		packed.z = ptx::PackBf16(output[4] * rms_scale * Sigmoid(gate[4]), output[5] * rms_scale * Sigmoid(gate[5]));
		packed.w = ptx::PackBf16(output[6] * rms_scale * Sigmoid(gate[6]), output[7] * rms_scale * Sigmoid(gate[7]));
		*reinterpret_cast<uint4*>(out + static_cast<u64>(request) * 1024 + row * 64 + part * 8) = packed;
		if (threadIdx.x == 0)
		{
			counters[request] = 0;
		}
	}
}

'''
    + _CORE_MBARRIER_CUH
    + r'''// attention/decode_attention.cuh
// Decode attention (q_len 1) on the self-gather kernel: one template, one Config per shape (see the Config structs below):
// decode 16 sliding, decode 1 full.
//
// Operating model (one launch, grid = batch x splits CTAs of THREADS = 128, no clusters, no grid barrier):
//   * CTA (b, s) owns the contiguous tiles [first_tile, first_tile + tile_count) of request b (64-key tiles counted from the newest, see
//     self_gather_attention_common.cuh; tile_count <= TILES): first_tile = s T / splits with T = ceil((E - window_start) / 64), window_start = max(0, E - window) on
//     sliding layers, 0 on full ones;
//   * all four warps play the same role: warp w gathers AND computes rows 16 w .. 16 w + 15 of every tile, so a tile
//     slice is ready after the warp's own cp.async wait plus __syncwarp (no CTA barrier in the main loop). The 8 lanes
//     of a row group copy one 128-byte K row and one V row (16 bytes each), rows swizzled chunk ^ (row & 7);
//   * gather issue: without RING every tile of the CTA is issued at kernel start (one commit group per tile); with
//     RING (decode 1 full, TILES = 5) three slots, tiles 0-1 issued up front and tile i + 2 issued at the start of tile i into
//     the slot this warp consumed in iteration i - 1;
//   * page indices are loaded first, as volatile asm, so all of them leave before the first gather; INDEX_BARRIER
//     adds a branch on every index value (ptxas must then issue every index load before any gather);
//   * the new token (position seq) is row 63 of tile 0: its owner's warp 3 normalizes / ropes / quantizes it, writes
//     it to the cache (cache_loc) and straight into the tile slot (the gather skips that row);
//   * math per warp and tile: S = Q K^T on f16 mma.sync m16n8k16, block diagonal over the two KV heads (A rows g:
//     q heads 0-7 against KV head 0 dims, rows g + 8: heads 8-15 against KV head 1); K / V e4m3 -> f16 in registers
//     (ldmatrix, ldmatrix.trans + prmt); lazy online softmax in log2 units (max raised only when a score passes it by
//     LAZY_MAX_SLACK); O += P V on mma.sync;
//   * merge: the four warps' absolute-frame partials are summed in shared memory into [16 rows][72] f32 and added to
//     the request's workspace copy (s % COPIES) by ONE bulk reduction (cp.reduce.async.bulk .add.f32); then thread 0
//     takes an acq_rel ticket; the CTA drawing splits - 1 is the last of its request and runs DecodeFinalize (sum of
//     the copies, rmsnorm * sigmoid(gate), store, zero the copies, reset the ticket);
//   * SPECULATE (batch 1): the page table's width is a shape, and SGLang's is exactly seq + q_len wide, so
//     seq = width - 1 is used to issue the index loads in the same trip as seq_lens. The real length is checked before
//     any write; a miss (any other width) drains the gathers and redoes the issue with it: correct, only slower.
// Invariants: workspace rows are zero at entry and the last CTA re-zeroes them; the bulk
// reduction completes (wait_group 0) before the ticket; the finalize reads the copies with ld.global.cg (L2).

namespace attention::self_gather
{
	constexpr i32 DECODE_THREADS = 128;
	constexpr i32 DECODE_WARPS = 4;
	constexpr i32 DECODE_TRACE_LANES = DECODE_WARPS;

	using DecodeParams = Params<DECODE_TRACE_LANES>;

	// Shared memory: tile slots (K at slot * 16384, V at + 8192, 64 rows of 128 B, swizzled), f16 q, the warps' merge
	// partials, the bulk-reduction source rows
	template<i32 SLOTS>
	struct DecodeSmem
	{
		static constexpr i32 KV = 0;
		static constexpr i32 Q_TILE = SLOTS * 16384;                            // f16 q [16 heads][64]
		static constexpr i32 MERGE = Q_TILE + 2048;                             // [4 warps][16 rows][64] f32
		static constexpr i32 MERGE_SUMS = MERGE + DECODE_WARPS * 16 * 64 * 4; // [4 warps][16] l
		static constexpr i32 LAST_FLAG = MERGE_SUMS + DECODE_WARPS * 64;
		// bulk-reduction source [16][MERGE_ROW] f32
		static constexpr i32 REDUCE_ROWS = LAST_FLAG + 256;
		static constexpr i32 TOTAL = REDUCE_ROWS + 16 * MERGE_ROW * 4;
	};

	// Compile-time choices of a DecodeAttentionKernel instantiation (the operating model above says what each one does).
	struct DecodeConfigDefaults
	{
		using Qkv = __nv_bfloat16;
		static constexpr bool SPECULATE = false;
		static constexpr bool ROPE = false;
		static constexpr i32 COPIES = 1;
		static constexpr bool INDEX_BARRIER = false;
		static constexpr bool EVICT_FIRST = false;
		static constexpr bool RING = false;
	};

	// decode 16 sliding: both tiles of a CTA issued at start
	struct Decode16SlidingConfig : DecodeConfigDefaults
	{
		static constexpr i32 TILES = 2;
		static constexpr bool ROPE = true;
		static constexpr bool INDEX_BARRIER = true;
	};

	// decode 1 full: 5 tiles through a 3-slot ring, 2 workspace copies
	struct Decode1FullConfig : DecodeConfigDefaults
	{
		static constexpr i32 TILES = 5;
		static constexpr bool SPECULATE = true;
		static constexpr i32 COPIES = 2;
		static constexpr bool EVICT_FIRST = true;
		static constexpr bool RING = true;
	};

	template<class Config>
	using DecodeSmemFor = DecodeSmem<((Config::RING && Config::TILES > 3) ? 3 : Config::TILES)>;

	template<class Config>
	__global__ __launch_bounds__(DECODE_THREADS) void DecodeAttentionKernel(const Params<DECODE_TRACE_LANES, typename Config::Qkv> params)
	{
		using Qkv = typename Config::Qkv;
		constexpr i32 TILES = Config::TILES;
		constexpr bool SPECULATE = Config::SPECULATE;
		constexpr bool ROPE = Config::ROPE;
		constexpr i32 COPIES = Config::COPIES;
		constexpr bool INDEX_BARRIER = Config::INDEX_BARRIER;
		constexpr bool EVICT_FIRST = Config::EVICT_FIRST;
		constexpr bool USE_RING = Config::RING && TILES > 3;
		constexpr i32 SLOTS = USE_RING ? 3 : TILES;
		constexpr i32 PREISSUED = USE_RING ? 2 : TILES;
		using Smem = DecodeSmemFor<Config>;
		extern __shared__ __align__(1024) u8 smem[];
		const i32 thread = threadIdx.x;
		const i32 lane = thread & 31;
		const i32 warp = thread >> 5;
		const i32 quad = lane >> 2;
		const i32 quad_lane = lane & 3;
		const i32 request = blockIdx.x / params.splits;
		const i32 split = blockIdx.x - request * params.splits;
		const Qkv* qkv_row = params.qkv + static_cast<u64>(request) * QKV_ROW;

		// Independent loads, all issued up front.
		const i32 seq_real = __ldg(params.seq_lens + request);
		// (thread & 127: the explicit range lets ptxas fold the row / part address arithmetic)
		const i32 q_thread = thread & 127;
		uint4 q_raw = make_uint4(0, 0, 0, 0);
		uint4 gate_raw = make_uint4(0, 0, 0, 0);
		{
			q_raw = LoadQkv8(qkv_row + (q_thread >> 3) * 64 + (q_thread & 7) * 8);
			gate_raw = LoadQkv8(qkv_row + QKV_GATE + (q_thread >> 3) * 64 + (q_thread & 7) * 8);
		}
		const f32 k_scale = __ldg(params.k_scale);
		const f32 v_scale = __ldg(params.v_scale);
		// tile 0 belongs to split 0 unless there are fewer tiles than splits: split 0's warp 3 loads the new k / v
		// rows up front, another owner of tile 0 (tiny contexts only) loads them late
		uint4 new_raw = make_uint4(0, 0, 0, 0);
		i64 new_row = 0;
		const Qkv* new_src = qkv_row + QKV_K + (lane >> 4) * 128 + ((lane >> 3) & 1) * 64 + (lane & 7) * 8;
		if (warp == 3 && split == 0)
		{
			{
				new_raw = LoadQkv8(new_src);
			}
			new_row = __ldg(params.cache_loc + request);
		}
		f32 inv_freq[4] = { 0.f, 0.f, 0.f, 0.f };
		if constexpr (ROPE)
		{
			const float4 freq = __ldg(reinterpret_cast<const float4*>(params.inv_freq) + (thread & 7));
			inv_freq[0] = freq.x;
			inv_freq[1] = freq.y;
			inv_freq[2] = freq.z;
			inv_freq[3] = freq.w;
		}
		const i32* page_row = params.page_table + static_cast<u64>(request) * params.max_pages;
		const u32 smem_base = ptx::SharedAddress(smem);
		const i32 chunk = lane & 7;
		const i32 gather_row = 16 * warp + (lane >> 3); // + 4 k, k < 4

		i32 seq = SPECULATE ? params.max_pages - 1 : seq_real;
		i32 end;
		i32 window_start;
		i32 first_tile;
		i32 tile_count;
		i32 index[TILES][4];
		// tile i's K / V gathers of this thread into its slot (rows before window_start zero-filled, the new token's row skipped)
		const auto issue_tile = [&](i32 i, i32 slot)
		{
#pragma unroll
			for (i32 k = 0; k < 4; ++k)
			{
				const i32 row = gather_row + 4 * k;
				const i32 pos = end - 64 * (first_tile + i + 1) + row;
				if (pos != seq)
				{
					const u32 dst = smem_base + Smem::KV + slot * 16384 + row * 128 + ((chunk ^ (row & 7)) << 4);
					const u64 src = static_cast<u64>(index[i][k]) * 128 + chunk * 16;
					const i32 bytes = (pos >= window_start) ? 16 : 0;
					CpAsync16Gather<EVICT_FIRST>(dst, params.k_cache + src, bytes);
					CpAsync16Gather<EVICT_FIRST>(dst + 8192, params.v_cache + src, bytes);
				}
			}
		};
		for (;;)
		{
			end = seq + 1;
			window_start = params.window ? max(0, end - params.window) : 0;
			const i32 tiles = (end - window_start + 63) >> 6;
			first_tile = static_cast<i32>((static_cast<i64>(split) * tiles) / params.splits);
			tile_count = static_cast<i32>((static_cast<i64>(split + 1) * tiles) / params.splits) - first_tile;
			// page indices of this thread's rows (the 8 lanes of a row share one broadcast load)
#pragma unroll
			for (i32 i = 0; i < TILES; ++i)
			{
#pragma unroll
				for (i32 k = 0; k < 4; ++k)
				{
					const i32 pos = end - 64 * (first_tile + i + 1) + gather_row + 4 * k;
					index[i][k] = (i < tile_count && pos >= window_start && pos < seq) ? ptx::LoadNcUnfenced(page_row + pos) : 0;
				}
			}

			if constexpr (INDEX_BARRIER)
			{
				IndexBarrier(index);
			}

			// K/V gathers, one commit group per tile
#pragma unroll
			for (i32 i = 0; i < PREISSUED; ++i)
			{
				if (i < tile_count)
				{
					issue_tile(i, i);
				}
				ptx::CpAsyncCommit();
			}

			if (!SPECULATE || seq == seq_real)
			{
				break;
			}

			// the speculated length missed: drain, redo with the real one (nothing global written yet)
			ptx::CpAsyncWait<0>();
			__syncthreads();
			seq = seq_real;
		}

		// q: rmsnorm (+ RoPE) -> f16 [16 heads][64] in shared memory
		const auto rope = [&](f32* dims)
		{
			if constexpr (ROPE)
			{
				Rope8(dims, static_cast<f32>(seq), inv_freq);
			}
		};
		StageQF16(smem + Smem::Q_TILE, thread, q_raw, rope);

		// the new token (owner of tile 0, warp 3): k = rmsnorm (+ RoPE) / k_scale, v / v_scale -> e4m3; to the cache
		// and to row 63 of tile 0
		if (warp == 3 && first_tile == 0 && tile_count > 0)
		{
			if (split != 0)
			{
				new_raw = LoadQkv8(new_src);
				new_row = __ldg(params.cache_loc + request);
			}
			const i32 kind = lane >> 4;
			const uint2 packed = NewKvE4m3x8(new_raw, kind == 0, kind ? v_scale : k_scale, rope);
			StoreNewKv(packed, kind ? params.v_cache : params.k_cache, new_row, (lane >> 3) & 1, lane & 7, smem + Smem::KV + kind * 8192, 63);
		}
		__syncthreads(); // q visible to every warp

		u32 q_lo[4][2];
		u32 q_hi[4][2];
		LoadQFragments(smem + Smem::Q_TILE, quad, quad_lane, q_lo, q_hi);
		const f32 scale_log2 = params.qk_scale * k_scale * LOG2_E;
		f32 acc[32];
#pragma unroll
		for (i32 i = 0; i < 32; ++i)
		{
			acc[i] = 0.f;
		}
		f32 max_lo = MAX_INIT;
		f32 max_hi = MAX_INIT;
		f32 row_sum_lo = 0.f;
		f32 row_sum_hi = 0.f;
		const i32 warp_row = 16 * warp;
#pragma unroll
		for (i32 i = 0; i < TILES; ++i)
		{
			if (i >= tile_count)
			{
				break;
			}

			if constexpr (USE_RING)
			{
				if (i + 2 < TILES)
				{
					// refill: tile i + 2 into tile i - 1's slot (consumed by this warp in the last iteration)
					__syncwarp();
					if (i + 2 < tile_count)
					{
						issue_tile(i + 2, (i + 2) % 3);
					}
					ptx::CpAsyncCommit();
				}
				CpAsyncWaitPending<2>(min(2, TILES - 1 - i));
			}
			else
			{
				CpAsyncWaitPending<TILES - 1>(TILES - 1 - i);
			}
			__syncwarp();
			const u32 k_tile = smem_base + Smem::KV + (USE_RING ? i % 3 : i) * 16384;
			const u32 v_tile = k_tile + 8192;
			const i32 tile_base = end - 64 * (first_tile + i + 1); // position of row 0

			// S = Q K^T: 16 heads x 16 keys (two n-tiles of 8 keys)
			f32 score[2][4];
#pragma unroll
			for (i32 n_tile = 0; n_tile < 2; ++n_tile)
			{
				score[n_tile][0] = score[n_tile][1] = score[n_tile][2] = score[n_tile][3] = 0.f;
				u32 k_frag[8];
				const i32 row = warp_row + 8 * n_tile + (lane & 7);
				const i32 matrix = lane >> 3;
				ptx::LdMatrixX4(k_frag, k_tile + row * 128 + ((matrix ^ (row & 7)) << 4));
				ptx::LdMatrixX4(k_frag + 4, k_tile + row * 128 + (((4 + matrix) ^ (row & 7)) << 4));
#pragma unroll
				for (i32 fragment = 0; fragment < 8; ++fragment)
				{
					u32 b0;
					u32 b1;
					ptx::E4m3x4ToF16(k_frag[fragment], b0, b1);
					if (fragment < 4)
					{
						ptx::MmaF16(score[n_tile], q_lo[fragment][0], 0u, q_lo[fragment][1], 0u, b0, b1);
					}
					else
					{
						ptx::MmaF16(score[n_tile], 0u, q_hi[fragment - 4][0], 0u, q_hi[fragment - 4][1], b0, b1);
					}
				}
			}

			// keys before the window / context start (only in the oldest tile)
			if (tile_base + warp_row < window_start)
			{
#pragma unroll
				for (i32 n_tile = 0; n_tile < 2; ++n_tile)
				{
#pragma unroll
					for (i32 element = 0; element < 4; ++element)
					{
						if (tile_base + warp_row + 8 * n_tile + 2 * quad_lane + (element & 1) < window_start)
						{
							score[n_tile][element] = -INFINITY;
						}
					}
				}
			}

			// online softmax in log2 units (rows g: head g, g + 8: head 8 + g); lazy max after the first tile
			f32 tile_max_lo = fmaxf(fmaxf(score[0][0], score[0][1]), fmaxf(score[1][0], score[1][1])) * scale_log2;
			f32 tile_max_hi = fmaxf(fmaxf(score[0][2], score[0][3]), fmaxf(score[1][2], score[1][3])) * scale_log2;
			if (i == 0 || __any_sync(0xffffffffu, (tile_max_lo > max_lo + LAZY_MAX_SLACK) || (tile_max_hi > max_hi + LAZY_MAX_SLACK)))
			{
				tile_max_lo = fmaxf(tile_max_lo, __shfl_xor_sync(0xffffffffu, tile_max_lo, 1));
				tile_max_lo = fmaxf(tile_max_lo, __shfl_xor_sync(0xffffffffu, tile_max_lo, 2));
				tile_max_hi = fmaxf(tile_max_hi, __shfl_xor_sync(0xffffffffu, tile_max_hi, 1));
				tile_max_hi = fmaxf(tile_max_hi, __shfl_xor_sync(0xffffffffu, tile_max_hi, 2));
				const f32 new_lo = fmaxf(max_lo, tile_max_lo);
				const f32 new_hi = fmaxf(max_hi, tile_max_hi);
				if (i > 0)
				{
					const f32 rescale_lo = ptx::Ex2(max_lo - new_lo);
					const f32 rescale_hi = ptx::Ex2(max_hi - new_hi);
#pragma unroll
					for (i32 k = 0; k < 32; k += 4)
					{
						acc[k] *= rescale_lo;
						acc[k + 1] *= rescale_lo;
						acc[k + 2] *= rescale_hi;
						acc[k + 3] *= rescale_hi;
					}
					row_sum_lo *= rescale_lo;
					row_sum_hi *= rescale_hi;
				}
				max_lo = new_lo;
				max_hi = new_hi;
			}
			f32 p_values[2][4];
#pragma unroll
			for (i32 n_tile = 0; n_tile < 2; ++n_tile)
			{
				p_values[n_tile][0] = ptx::Ex2(fmaf(score[n_tile][0], scale_log2, -max_lo));
				p_values[n_tile][1] = ptx::Ex2(fmaf(score[n_tile][1], scale_log2, -max_lo));
				p_values[n_tile][2] = ptx::Ex2(fmaf(score[n_tile][2], scale_log2, -max_hi));
				p_values[n_tile][3] = ptx::Ex2(fmaf(score[n_tile][3], scale_log2, -max_hi));
			}
			row_sum_lo += (p_values[0][0] + p_values[0][1]) + (p_values[1][0] + p_values[1][1]);
			row_sum_hi += (p_values[0][2] + p_values[0][3]) + (p_values[1][2] + p_values[1][3]);
			const u32 p_lo0 = ptx::PackF16(p_values[0][0], p_values[0][1]);
			const u32 p_lo2 = ptx::PackF16(p_values[1][0], p_values[1][1]);
			const u32 p_hi1 = ptx::PackF16(p_values[0][2], p_values[0][3]);
			const u32 p_hi3 = ptx::PackF16(p_values[1][2], p_values[1][3]);

			// O += P V (block diagonal: rows g x KV head 0 dims, rows g + 8 x KV head 1 dims)
			PvMmaF16(acc, v_tile, warp_row, lane, p_lo0, p_lo2, p_hi1, p_hi3);
		}

		// CTA merge in the absolute frame: the thread holds dims 16 j + 4 quad_lane + {0..3} of rows g (o[8j], o[8j+4],
		// o[8j+1], o[8j+5]) and g + 8 (o[8j+2], o[8j+6], o[8j+3], o[8j+7])
		row_sum_lo += __shfl_xor_sync(0xffffffffu, row_sum_lo, 1);
		row_sum_lo += __shfl_xor_sync(0xffffffffu, row_sum_lo, 2);
		row_sum_hi += __shfl_xor_sync(0xffffffffu, row_sum_hi, 1);
		row_sum_hi += __shfl_xor_sync(0xffffffffu, row_sum_hi, 2);
		{
			const f32 abs_lo = ptx::Ex2(fminf(max_lo, 126.f));
			const f32 abs_hi = ptx::Ex2(fminf(max_hi, 126.f));
			f32* merge = reinterpret_cast<f32*>(smem + Smem::MERGE) + warp * 1024;
#pragma unroll
			for (i32 j = 0; j < 4; ++j)
			{
				*reinterpret_cast<float4*>(merge + quad * 64 + 16 * j + 4 * quad_lane) =
					make_float4(acc[8 * j] * abs_lo, acc[8 * j + 4] * abs_lo, acc[8 * j + 1] * abs_lo, acc[8 * j + 5] * abs_lo);
				*reinterpret_cast<float4*>(merge + (8 + quad) * 64 + 16 * j + 4 * quad_lane) =
					make_float4(acc[8 * j + 2] * abs_hi, acc[8 * j + 6] * abs_hi, acc[8 * j + 3] * abs_hi, acc[8 * j + 7] * abs_hi);
			}
			if (quad_lane == 0)
			{
				f32* merge_sums = reinterpret_cast<f32*>(smem + Smem::MERGE_SUMS) + warp * 16;
				merge_sums[quad] = row_sum_lo * abs_lo;
				merge_sums[8 + quad] = row_sum_hi * abs_hi;
			}
		}
		__syncthreads();
		const i32 row = thread >> 3;
		const i32 part = thread & 7;
		const i32 copy = (COPIES > 1) ? (split % COPIES) : 0;
		f32* workspace_rows = params.workspace + static_cast<u64>(request * COPIES + copy) * (16 * MERGE_ROW);
		{
			const f32* merge = reinterpret_cast<const f32*>(smem + Smem::MERGE);
			float4 merged_lo = *reinterpret_cast<const float4*>(merge + row * 64 + part * 8);
			float4 merged_hi = *reinterpret_cast<const float4*>(merge + row * 64 + part * 8 + 4);
#pragma unroll
			for (i32 src_warp = 1; src_warp < DECODE_WARPS; ++src_warp)
			{
				const float4 warp_lo = *reinterpret_cast<const float4*>(merge + src_warp * 1024 + row * 64 + part * 8);
				const float4 warp_hi = *reinterpret_cast<const float4*>(merge + src_warp * 1024 + row * 64 + part * 8 + 4);
				merged_lo.x += warp_lo.x;
				merged_lo.y += warp_lo.y;
				merged_lo.z += warp_lo.z;
				merged_lo.w += warp_lo.w;
				merged_hi.x += warp_hi.x;
				merged_hi.y += warp_hi.y;
				merged_hi.z += warp_hi.z;
				merged_hi.w += warp_hi.w;
			}
			f32* rows = reinterpret_cast<f32*>(smem + Smem::REDUCE_ROWS); // [16][MERGE_ROW]
			*reinterpret_cast<float4*>(rows + row * MERGE_ROW + part * 8) = merged_lo;
			*reinterpret_cast<float4*>(rows + row * MERGE_ROW + part * 8 + 4) = merged_hi;
			if (part == 0)
			{
				const f32* merge_sums = reinterpret_cast<const f32*>(smem + Smem::MERGE_SUMS);
				*reinterpret_cast<float4*>(rows + row * MERGE_ROW + 64) =
					make_float4(merge_sums[row] + merge_sums[16 + row] + merge_sums[32 + row] + merge_sums[48 + row], 0.f, 0.f, 0.f);
				*reinterpret_cast<float4*>(rows + row * MERGE_ROW + 68) = make_float4(0.f, 0.f, 0.f, 0.f);
			}
			ptx::FenceProxyAsync(); // the rows are read by the async (bulk) proxy
		}
		__syncthreads();
		i32* last_flag = reinterpret_cast<i32*>(smem + Smem::LAST_FLAG);
		if (thread == 0)
		{
			ptx::BulkReduceAddF32(workspace_rows, ptx::SharedAddress(smem + Smem::REDUCE_ROWS), 16 * MERGE_ROW * 4);
			ptx::BulkCommitWaitAll(); // the reduction performed (visible to this thread) before the ticket
			*last_flag = (ptx::AtomicAddAcqRel(params.counters + request, 1) == params.splits - 1);
		}
		__syncthreads();
		if (!*last_flag)
		{
			return;
		}

		// last CTA of the request: sum the copies, normalize, rmsnorm * sigmoid(gate), store, reset
		DecodeFinalize<COPIES>(params.workspace, params.out, params.counters, request, row, part, gate_raw, v_scale);
	}
}

'''
    + _CORE_FATAL_H
    + r'''#include <cuda_runtime.h>
'''
    + _CORE_LAUNCH_H
    + r'''// attention/self_gather_attention_launch.cuh
// Host side of the self-gather kernels for the torch extensions: parameters from tensors and LaunchDecode. Fixed
// layout: 16 / 2 heads, dim 64, page size 1 (the Python plans check it).

namespace attention::self_gather
{
	// Every field but splits / window (set by the caller or the launcher); batch = seq_lens.size(0).
	template<class ParamsType>
	ParamsType MakeParams(const torch::Tensor& qkv, const torch::Tensor& seq_lens, const torch::Tensor& cache_loc,
		const torch::Tensor& k_cache, const torch::Tensor& v_cache, const torch::Tensor& page_table, const torch::Tensor& k_scale,
		const torch::Tensor& v_scale, const torch::Tensor& inv_freq, const torch::Tensor& out, const torch::Tensor& workspace,
		const torch::Tensor& partial, const torch::Tensor& counters, f64 qk_scale)
	{
		ParamsType params{};
		SetCallTensors(params, qkv, seq_lens, cache_loc, k_cache, v_cache, page_table, k_scale, v_scale, out);
		params.inv_freq = inv_freq.data_ptr<f32>();
		params.workspace = workspace.data_ptr<f32>();
		params.partials = partial.data_ptr<f32>();
		params.counters = counters.data_ptr<i32>();
		params.batch = static_cast<i32>(seq_lens.size(0));
		params.qk_scale = static_cast<f32>(qk_scale);
		return params;
	}

	// batch x splits CTAs (params.splits set by the caller).
	template<class Config>
	void LaunchDecode(const Params<DECODE_TRACE_LANES, typename Config::Qkv>& params)
	{
		constexpr void (*kernel)(Params<DECODE_TRACE_LANES, typename Config::Qkv>) = DecodeAttentionKernel<Config>;
		const okc::LaunchSpec spec{ dim3(params.batch * params.splits), dim3(DECODE_THREADS), DecodeSmemFor<Config>::TOTAL,
			at::cuda::getCurrentCUDAStream(),
			false
		};
		OKC_CUDA_CHECK(okc::Launch<kernel>(spec, params));
	}
}

'''
    + _CORE_WGMMA_CUH
    + _CORE_WGMMA_OPS_CUH
    + r'''// code_space_verify_steps.cuh
// Tile and merge steps of the code-space verify kernels (sliding verify, single-request and batched full verify,
// batched sliding verify).
//
// Terms used by the one-wave verify kernels:
//   one wave: at most one CTA per SM, every CTA resident, each CTA's tiles processed once with no re-launch.
//   parity:   a KV head has two consumer warpgroups taking alternate tiles (tile parity), so a tile's QK and PV never
//             wait for the previous tile's. Parity 1 hands its partial to parity 0 of the head in shared memory.
//   tagged word: a 64-bit word {epoch + 1 | payload} written with one plain store. A finalizer polls until a word
//             carries this launch's tag: no fence and no arrival counter is needed, and the words persist across calls.

namespace attention
{
	// MaskKeysOutside without a lower bound: keys after last_key(half) for tokens on score[2 n_tile + half].
	template<class LastKey>
	__device__ __forceinline__ void MaskKeysAfter(u32 (&score)[16], i32 tile_base, i32 quad_lane, LastKey last_key)
	{
#pragma unroll
		for (i32 half = 0; half < 2; ++half)
		{
			const i32 last = last_key(half);
#pragma unroll
			for (i32 n_tile = 0; n_tile < 8; ++n_tile)
			{
				const i32 pos = tile_base + 8 * n_tile + 2 * quad_lane;
				const u32 mask = (pos > last ? 0x0000ffffu : 0u) | (pos + 1 > last ? 0xffff0000u : 0u);
				score[2 * n_tile + half] = MaskScoreF16(score[2 * n_tile + half], mask);
			}
		}
	}

	// A q thread's 8 dims (token j, q head, dims 8 part ..): rmsnorm, `rope(x)`, e4m3, into the e4m3 Q tile: row 16 (j >> 1)
	// + 8 (j & 1) + (head & 7), chunk 4 (head >> 3) + part / 2 (128-B rows, 128-B swizzle).
	template<class Rope>
	__device__ __forceinline__ void StageQE4m3(u8* q_tile, const uint4& raw, i32 j, i32 query_head, i32 part, Rope rope)
	{
		f32 dims[8];
		NormRope8(raw, dims, rope);
		const uint2 packed = PackE4m3x8(dims);
		const i32 row = 16 * (j >> 1) + 8 * (j & 1) + (query_head & 7);
		const i32 chunk = 4 * (query_head >> 3) + (part >> 1);
		*reinterpret_cast<uint2*>(q_tile + row * 128 + ((chunk ^ (row & 7)) << 4) + (part & 1) * 8) = packed;
	}

	// The parity-0 warpgroup's half of a merge: its partial o (o[4 n + {0, 1}] of row g, + {2, 3} of row g + 8) plus parity 1's
	// bf16x4 hand-off, as self-tagged words {tag | bf16x2} with plain 8-B stores, word 4 n + quad_lane of rows g and g + 8 from row_words.
	__device__ __forceinline__ void StoreTaggedOutputWords(u64* row_words, const f32* acc, const uint2* hand_off, i32 wg_thread, u64 tag)
	{
#pragma unroll
		for (i32 n_tile = 0; n_tile < 8; ++n_tile)
		{
			const uint2 handed = hand_off[n_tile * 128 + wg_thread];
			ptx::StoreRelaxed(row_words + 4 * n_tile,
				tag | ptx::PackBf16(acc[4 * n_tile] + __uint_as_float(handed.x << 16), acc[4 * n_tile + 1] + __uint_as_float(handed.x & 0xFFFF0000u)));
			ptx::StoreRelaxed(row_words + 8 * 32 + 4 * n_tile,
				tag | ptx::PackBf16(acc[4 * n_tile + 2] + __uint_as_float(handed.y << 16), acc[4 * n_tile + 3] + __uint_as_float(handed.y & 0xFFFF0000u)));
		}
	}

	// A tile's V -> V^T (pinned offsets), then QK on FP8 wgmma with f16 accumulators (the first k-step overwrites score: no zero
	// stores, ptxas C7515) to completion. One fence covers the V^T rows and the landed K.
	__device__ __forceinline__ void TileQk(
		u32 (&score)[16], u32 kv_tile, const u32 (&load_offsets)[2], const u32 (&store_offsets)[2], u64 q_desc, u64 q_desc2, u64 k_desc)
	{
		TransposeHoisted(kv_tile, load_offsets, store_offsets);
		ptx::FenceProxyAsync();
		ptx::WgmmaFence();
		ptx::WgmmaE4m3SsF16Scaled<64>(score, q_desc, k_desc, 0);
		ptx::WgmmaE4m3SsF16Scaled<64>(score, q_desc2, k_desc + 2, 1);
		ptx::WgmmaCommit();
		ptx::WgmmaWait<0>();
#pragma unroll
		for (i32 k = 0; k < 16; ++k)
		{
			ptx::PinU32(score[k]);
		}
	}

	// O += P V on FP8 wgmma m64n72k32 x 2, the warpgroup's first tile overwriting o (no zero stores), to completion. Every tile
	// issues both k-steps: skipping one on a partial tile is C7520, every wgmma serialized.
	__device__ __forceinline__ void TilePv(f32 (&acc)[36], const u32 (&p_frag)[2][4], u64 v_desc, u64 v_desc2, bool first_tile)
	{
#pragma unroll
		for (i32 k = 0; k < 36; ++k)
		{
			ptx::PinF32(acc[k]);
		}
		ptx::WgmmaFence();
		ptx::WgmmaE4m3RsScaled<72>(acc, p_frag[0], v_desc, first_tile ? 0 : 1);
		ptx::WgmmaE4m3RsScaled<72>(acc, p_frag[1], v_desc2, 1);
		ptx::WgmmaCommit();
		ptx::WgmmaWait<0>();
#pragma unroll
		for (i32 k = 0; k < 36; ++k)
		{
			ptx::PinF32(acc[k]);
		}
	}

	// A warpgroup's partial to the absolute frame: o and the row sums times 2^offset (clamped, the partials still add).
	__device__ __forceinline__ void ToAbsoluteFrame(f32* acc, f32& row_sum_lo, f32& row_sum_hi, __half2 bias_lo, __half2 bias_hi)
	{
		const f32 abs_lo = ptx::Ex2(fminf(CodeOffset(bias_lo), 126.f));
		const f32 abs_hi = ptx::Ex2(fminf(CodeOffset(bias_hi), 126.f));
#pragma unroll
		for (i32 n_tile = 0; n_tile < 8; ++n_tile)
		{
			acc[4 * n_tile] *= abs_lo;
			acc[4 * n_tile + 1] *= abs_lo;
			acc[4 * n_tile + 2] *= abs_hi;
			acc[4 * n_tile + 3] *= abs_hi;
		}
		row_sum_lo *= abs_lo;
		row_sum_hi *= abs_hi;
	}

	// Parity 1's half of a merge: its partial as bf16x4 [8 n][128 threads] and its row sums, for parity 0 of the head.
	__device__ __forceinline__ void StoreParityHandOff(
		uint2* hand_off, f32* hand_sums, const f32* acc, f32 row_sum_lo, f32 row_sum_hi, i32 wg_thread, i32 row_in_group, i32 quad_lane)
	{
#pragma unroll
		for (i32 n_tile = 0; n_tile < 8; ++n_tile)
		{
			hand_off[n_tile * 128 + wg_thread] = make_uint2(ptx::PackBf16(acc[4 * n_tile], acc[4 * n_tile + 1]), ptx::PackBf16(acc[4 * n_tile + 2], acc[4 * n_tile + 3]));
		}
		if (quad_lane == 0)
		{
			hand_sums[row_in_group] = row_sum_lo;
			hand_sums[row_in_group + 8] = row_sum_hi;
		}
	}

	// A finalizer's l words: lanes with row_sum_lane poll load() until every one carries the launch's tag (64-ns back-off).
	// At 2^22 polls it returns what it has: the words persist across calls, so that can be the previous call's l, unflagged.
	template<class Load>
	__device__ __forceinline__ u64 WaitTaggedRowSum(bool row_sum_lane, u32 want, i32 backoff_ns, Load load)
	{
		u64 row_sum_word = 0;
#pragma unroll 1
		for (i32 attempt = 0; attempt < (1 << 22); ++attempt)
		{
			if (row_sum_lane)
			{
				row_sum_word = load();
			}
			if (__all_sync(0xffffffffu, !row_sum_lane || static_cast<u32>(row_sum_word >> 32) == want))
			{
				break;
			}
			__nanosleep(backoff_ns);
		}
		return row_sum_word;
	}

	// The finalize's words of N partials, first loads done: reload only the stale ones with a back-off until every lane's words
	// carry the launch's tag (an l word can land before its CTA's o words). At 2^22 polls it returns what it has, which can be
	// the previous call's o, unflagged.
	template<i32 COUNT, class Load>
	__device__ __forceinline__ void WaitTaggedWords(u64 (&words)[COUNT], u32 want, Load load)
	{
#pragma unroll 1
		for (i32 attempt = 0; attempt < (1 << 22); ++attempt)
		{
			bool all_tagged = true;
#pragma unroll
			for (i32 k = 0; k < COUNT; ++k)
			{
				all_tagged &= static_cast<u32>(words[k] >> 32) == want;
			}
			if (__all_sync(0xffffffffu, all_tagged))
			{
				break;
			}
			__nanosleep(64);
#pragma unroll
			for (i32 k = 0; k < COUNT; ++k)
			{
				if (static_cast<u32>(words[k] >> 32) != want)
				{
					words[k] = load(k);
				}
			}
		}
	}
}

// sliding_verify_attention.cuh
// Verify attention (q_len 8, causal inside the block) on the self-gather kernel, sliding window, batches up to 16:
// SlidingVerifyAttentionKernel, bf16 qkv, plain launch.
//
// Operating model (one launch, grid = batch x SPLITS CTAs of THREADS = 256, all resident: the merge is cooperative):
//   * CTA (b, s) owns tiles [first_tile, first_tile + tile_count) of request b (64-key tiles counted from the newest, E = seq + 8, window
//     WINDOW + 7 keys: T = 33 tiles over SPLITS splits, 4 or 5 <= TILES at SPLITS = 8);
//   * warpgroup kv_head = KV head kv_head: its 64 accumulator rows are the 8 tokens x its 8 query heads (row 16 (j >> 1) +
//     8 (j & 1) + head); it gathers only its head's 64-byte half rows (thread: one chunk of 2 rows 32 apart), so a
//     tile needs a warpgroup named barrier (1 + kv_head), never a CTA barrier;
//   * gathers: tiles 0-1 issued at kernel start (PREISSUED), tile i + 2 right after tile i's QK wgmma is issued (every tile has
//     its own slot, no reuse); page indices first (volatile loads + the index barrier);
//   * QK: FP8 wgmma m64n64k32 SS (Q e4m3 tile, 128-B swizzle, two head groups side by side; K tile in place);
//   * while it runs, each warp transposes its 16 keys of V (e4m3) into V^T [72 rows: 64 dims + 8 rows of e4m3 1.0]
//     with ldmatrix.trans + prmt + stmatrix; keys within each 16 in the P fragment order (2 quad_lane, 2 quad_lane + 1,
//     8 + 2 quad_lane, 9 + 2 quad_lane);
//   * code-space P (attention_common.cuh): QK accumulates in f16; the offset per row comes from its first keyed tile's max,
//     raised (and o / l rescaled) only when a later tile would overflow code 126; PV: FP8 wgmma m64n72k32 RS with the
//     ones rows;
//   * the 8 new tokens are rows 56..63 of tile 0: its owner normalizes / ropes / quantizes them, writes the cache and
//     the tile slot (gather skips them);
//   * merge: absolute-frame partial (bf16 o [128][64] + f32 l [128]) staged in smem, stored with full-line stores to
//     this split's slot of `partials`; thread 0 arrives on the request's epoch-parity counter (acq_rel) and spins (bounded,
//     2^22 x 32 ns, then a trap) until all SPLITS splits arrived; the last arrival zeroes the other parity's counter and bumps the
//     epoch; then every split finalizes its 16 rows (VerifyFinalize: sum of the 8 partials, rmsnorm * sigmoid(gate)).
// Invariants: the whole grid resident (at most 128 CTAs of about 107 KB, at least one per SM);
// every V^T write fenced to the async proxy before the named barrier that precedes its wgmma; the QK accumulators and
// o pinned (ptx::PinU32 / PinF32) around every wgmma wait; Q read by wgmma from shared memory (ptxas reuses the
// registers of an A operand kept across iterations).

namespace attention::self_gather::verify
{
	constexpr i32 VERIFY_THREADS = 256;
	constexpr i32 VERIFY_TILES = 5;     // tiles per CTA (compile-time bound; tile_count <= 5)
	constexpr i32 VERIFY_SPLITS = 8;    // CTAs per request
	constexpr i32 VERIFY_PREISSUED = 2; // tiles issued at kernel start
	constexpr i32 VERIFY_FINALIZE_ROWS = 128 / VERIFY_SPLITS;
	constexpr i32 VERIFY_ROWS_PER_WARP = VERIFY_FINALIZE_ROWS / 8;
	constexpr i32 VERIFY_WINDOW = 2048;
	constexpr i32 VERIFY_TRACE_LANES = 8;

	using VerifyParams = Params<VERIFY_TRACE_LANES>;
	constexpr i32 VERIFY_EPOCH = 1024; // counters[VERIFY_EPOCH + 32 b]: epoch, + 1 + parity: arrival counters

	struct VerifySmem
	{
		static constexpr i32 KV = 0;                   // tile i: K at i * 16384, V at + 8192 (chunk ^ (row & 7))
		static constexpr i32 Q_TILE = VERIFY_TILES * 16384; // e4m3 Q tile [64 rows][128 B], 128-B swizzle
		static constexpr i32 V_TRANSPOSE = Q_TILE + 8192;            // e4m3 V^T [72 rows][128 B: head 0 keys | head 1 keys]
		static constexpr i32 ROPE_TABLE = V_TRANSPOSE + 16384;  // (cos, sin) [8 positions][32 pairs]
		static constexpr i32 TOTAL = ROPE_TABLE + 2048;
		static constexpr i32 ALLOC = TOTAL + 1024; // 1024-B alignment slack
	};

	// Cooperative verify finalize (every split finalizes its own slice of the request's 128 rows, after all splits
	// arrived): rows [first_row, first_row + VERIFY_FINALIZE_ROWS) of request b, warp per row, lane = dims 2 lane, 2 lane + 1. Each lane sums
	// its bf16x2 word of every split's partial (coalesced 128 B per partial row, all loads in flight together); l by
	// lane-distributed loads + one butterfly; rmsnorm by one butterfly.
	__device__ __forceinline__ void VerifyFinalize(const VerifyParams& params, i32 request, i32 first_row, const u32* gate_raw, f32 v_scale)
	{
		const i32 lane = threadIdx.x & 31;
		const i32 warp = threadIdx.x >> 5;
		const u32* partial_words = reinterpret_cast<const u32*>(params.partials); // bf16x2 words
		const f32* partial_sums = params.partials + static_cast<u64>(params.batch) * VERIFY_SPLITS * 4096;
#pragma unroll
		for (i32 warp_row = 0; warp_row < VERIFY_ROWS_PER_WARP; ++warp_row)
		{
			const i32 row = first_row + warp + 8 * warp_row;
			u32 words[VERIFY_SPLITS];
#pragma unroll
			for (i32 src_split = 0; src_split < VERIFY_SPLITS; ++src_split)
			{
				words[src_split] = __ldcg(partial_words + static_cast<u64>(request * VERIFY_SPLITS + src_split) * 4096 + row * 32 + lane);
			}
			f32 row_sum = lane < VERIFY_SPLITS ? __ldcg(partial_sums + static_cast<u64>(request * VERIFY_SPLITS + lane) * 128 + row) : 0.f;

			f32 out_even = 0.f;
			f32 out_odd = 0.f;
#pragma unroll
			for (i32 src_split = 0; src_split < VERIFY_SPLITS; ++src_split)
			{
				out_even += __uint_as_float(words[src_split] << 16);
				out_odd += __uint_as_float(words[src_split] & 0xFFFF0000u);
			}
#pragma unroll
			for (i32 offset = 1; offset < 32; offset <<= 1)
			{
				row_sum += __shfl_xor_sync(0xffffffffu, row_sum, offset);
			}

			const u32 packed = GatedRmsNorm2(out_even, out_odd, __fdividef(v_scale, row_sum), gate_raw[warp_row]);
			*reinterpret_cast<u32*>(params.out + (static_cast<u64>(request) * 8 + (row >> 4)) * 1024 + (row & 15) * 64 + 2 * lane) = packed;
		}
	}

	__global__ __launch_bounds__(VERIFY_THREADS, 1) void SlidingVerifyAttentionKernel(const VerifyParams params)
	{
		constexpr i32 WINDOW = VERIFY_WINDOW;
		constexpr i32 TILES = VERIFY_TILES;
		constexpr i32 SPLITS = VERIFY_SPLITS;
		constexpr i32 PREISSUED = VERIFY_PREISSUED;
		using Smem = VerifySmem;
		extern __shared__ u8 smem_raw[];
		u8* smem = smem_raw + PadTo1024(ptx::SharedAddress(smem_raw));
		const i32 thread = threadIdx.x;
		const i32 lane = thread & 31;
		const i32 warp = thread >> 5;
		const i32 kv_head = warp >> 2;
		const i32 wg_warp = warp & 3;
		const i32 quad = lane >> 2;
		const i32 quad_lane = lane & 3;
		const i32 wg_thread = thread & 127;
		const i32 request = blockIdx.x / SPLITS;
		const i32 split = blockIdx.x - request * SPLITS;
		const __nv_bfloat16* qkv_block = params.qkv + static_cast<u64>(request) * 8 * QKV_ROW;

		// Independent loads up front.
		const i32 seq = __ldg(params.seq_lens + request);
		const i32 epoch = __ldcg(params.counters + VERIFY_EPOCH + 32 * request); // the counters share its 128-B line (now in L2)
		// (the q and gate loads are issued from lambdas: inlined in place, the compiler computes their addresses in
		// 64-bit and schedules the prologue differently)
		uint4 q_raw[4];
		const auto load_q = [&]()
		{
#pragma unroll
			for (i32 k = 0; k < 4; ++k)
			{
				const i32 item = k * 256 + thread;
				const i32 row = item >> 3;
				const i32 part = item & 7;
				q_raw[k] = LoadQkv8(qkv_block + (row >> 4) * QKV_ROW + (row & 15) * 64 + part * 8);
			}
		};
		load_q();
		const f32 k_scale = __ldg(params.k_scale);
		const f32 v_scale = __ldg(params.v_scale);
		// tile 0 (rows 56..63: the block's 8 new tokens) belongs to split 0 unless there are fewer tiles than splits
		// (then its owner loads the new rows late)
		uint4 new_raw = make_uint4(0, 0, 0, 0);
		i64 new_row = 0;
		const __nv_bfloat16* new_src =
			qkv_block + ((thread >> 4) & 7) * QKV_ROW + ((thread >> 7) ? QKV_V : QKV_K) + ((thread >> 3) & 1) * 64 + (thread & 7) * 8;
		const i64* new_loc = params.cache_loc + request * 8 + ((thread >> 4) & 7);
		if (split == 0)
		{
			new_raw = LoadQkv8(new_src);
			new_row = __ldg(new_loc);
		}
		const f32 inv_freq = __ldg(params.inv_freq + (thread & 31));
		// finalize slice: warp w takes rows first_row + w + 8 u; lane = dims 2 lane, 2 lane + 1
		const i32 first_row = split * VERIFY_FINALIZE_ROWS;
		const i32 gate_chunk = lane >> 3;
		const i32 gate_pair = lane & 7;
		u32 gate_raw[VERIFY_ROWS_PER_WARP];
		const auto load_gate = [&]()
		{
#pragma unroll
			for (i32 warp_row = 0; warp_row < VERIFY_ROWS_PER_WARP; ++warp_row)
			{
				const i32 row = first_row + warp + 8 * warp_row;
				gate_raw[warp_row] = LoadQkv2(qkv_block + (row >> 4) * QKV_ROW + QKV_GATE + (row & 15) * 64 + 16 * gate_chunk + 2 * gate_pair);
			}
		};
		load_gate();
		const i32* page_row = params.page_table + static_cast<u64>(request) * params.max_pages;
		const u32 smem_base = ptx::SharedAddress(smem);
		const i32 gather_chunk = wg_thread & 3; // chunk of head kv_head's half row
		const i32 gather_row = wg_thread >> 2;  // rows gather_row, gather_row + 32

		i32 index[TILES][2];
		const i32 end = seq + 8;
		const i32 window_start = max(0, seq + 1 - WINDOW);
		const i32 tiles = (end - window_start + 63) >> 6;
		const i32 first_tile = static_cast<i32>((static_cast<i64>(split) * tiles) / SPLITS);
		const i32 tile_count = static_cast<i32>((static_cast<i64>(split + 1) * tiles) / SPLITS) - first_tile;
#pragma unroll
		for (i32 i = 0; i < TILES; ++i)
		{
#pragma unroll
			for (i32 k = 0; k < 2; ++k)
			{
				const i32 pos = end - 64 * (first_tile + i + 1) + gather_row + 32 * k;
				index[i][k] = (i < tile_count && pos >= window_start && pos < seq) ? ptx::LoadNcUnfenced(page_row + pos) : 0;
			}
		}
		IndexBarrier(index);
		// tile i's gathers into its own slot (this warpgroup's half rows), one commit group
		const auto issue_tile = [&](i32 i)
		{
			if (i < tile_count)
			{
#pragma unroll
				for (i32 k = 0; k < 2; ++k)
				{
					const i32 row = gather_row + 32 * k;
					const i32 pos = end - 64 * (first_tile + i + 1) + row;
					if (pos < seq)
					{
						const u32 dst = smem_base + Smem::KV + i * 16384 + row * 128 + (((4 * kv_head + gather_chunk) ^ (row & 7)) << 4);
						const u64 src = static_cast<u64>(index[i][k]) * 128 + kv_head * 64 + gather_chunk * 16;
						const i32 bytes = (pos >= window_start) ? 16 : 0;
						ptx::CpAsync16(dst, params.k_cache + src, bytes);
						ptx::CpAsync16(dst + 8192, params.v_cache + src, bytes);
					}
				}
			}
			ptx::CpAsyncCommit();
		};
#pragma unroll
		for (i32 i = 0; i < PREISSUED; ++i)
		{
			issue_tile(i);
		}

		// (cos, sin) of position seq + (thread >> 5), pair thread & 31
		float2* rope_table = reinterpret_cast<float2*>(smem + Smem::ROPE_TABLE);
		rope_table[thread] = RopeCosSin(static_cast<f32>(seq + (thread >> 5)), inv_freq);
		__syncthreads();

		// Q: rmsnorm + RoPE at seq + j -> e4m3 A tile: row 16 (j >> 1) + 8 (j & 1) + (head & 7), 128-B rows holding
		// the two head groups side by side (chunk 4 (head >> 3) + part / 2), 128-B swizzle
		u8* q_tile = smem + Smem::Q_TILE;
#pragma unroll
		for (i32 k = 0; k < 4; ++k)
		{
			const i32 item = k * 256 + thread;
			const i32 row = item >> 3;
			const i32 part = item & 7;
			const i32 j = row >> 4;
			const i32 query_head = row & 15;
			f32 dims[8];
			NormRope8(q_raw[k], dims,
				[&](f32* rope_dims)
				{
					RopeFromTable(rope_dims, rope_table + j * 32 + 4 * part);
				});
			const uint2 packed = PackE4m3x8(dims);
			const i32 q_row = 16 * (j >> 1) + 8 * (j & 1) + (query_head & 7);
			const i32 q_chunk = 4 * (query_head >> 3) + (part >> 1);
			*reinterpret_cast<uint2*>(q_tile + q_row * 128 + ((q_chunk ^ (q_row & 7)) << 4) + (part & 1) * 8) = packed;
		}

		// the 8 new tokens (owner of tile 0): k = rmsnorm + RoPE / k_scale, v / v_scale -> e4m3; to the cache and to
		// rows 56 + j of tile 0
		if (first_tile == 0 && tile_count > 0)
		{
			if (split != 0)
			{
				new_raw = LoadQkv8(new_src);
				new_row = __ldg(new_loc);
			}
			const i32 item = thread >> 3;
			const i32 kind = item >> 4;
			const i32 j = (item >> 1) & 7;
			const i32 part = thread & 7;
			const uint2 packed = NewKvE4m3x8(new_raw, kind == 0, kind ? v_scale : k_scale,
				[&](f32* rope_dims)
				{
					RopeFromTable(rope_dims, rope_table + j * 32 + 4 * part);
				});
			StoreNewKv(packed, kind ? params.v_cache : params.k_cache, new_row, item & 1, part, smem + Smem::KV + kind * 8192, 56 + j);
		}
		ptx::FenceProxyAsync();
		__syncthreads();

		const f32 scale_log2 = params.qk_scale * k_scale * LOG2_E;
		const __half2 slope = __float2half2_rn(8.f * scale_log2);
		const u32 q_address = smem_base + Smem::Q_TILE;
		f32 acc[36]; // 32 output registers + the ones-row sums
#pragma unroll
		for (i32 k = 0; k < 36; ++k)
		{
			acc[k] = 0.f;
		}
		__half2 bias_lo = AsHalf2(CODE_BIAS_NONE);
		__half2 bias_hi = AsHalf2(CODE_BIAS_NONE);
		const u32 v_transpose = smem_base + Smem::V_TRANSPOSE;
		// this head's half of the ones rows 64..71 (e4m3 1.0 = 0x38); fenced with the first tile's V^T
		if (wg_thread < 32)
		{
			const i32 ones_row = 64 + (wg_thread >> 2);
			const i32 ones_chunk = 4 * kv_head + (wg_thread & 3);
			*reinterpret_cast<uint4*>(smem + Smem::V_TRANSPOSE + ones_row * 128 + ((ones_chunk ^ (ones_row & 7)) << 4)) =
				make_uint4(E4M3_ONES, E4M3_ONES, E4M3_ONES, E4M3_ONES);
		}
		const i32 token_lo = 2 * wg_warp; // tokens of rows g and g + 8
		const i32 token_hi = 2 * wg_warp + 1;
#pragma unroll
		for (i32 i = 0; i < TILES; ++i)
		{
			if (i >= tile_count)
			{
				break;
			}

			// groups in flight: two tiles ahead until the last refill, then the last tile alone
			if (i < TILES - 1)
			{
				ptx::CpAsyncWait<PREISSUED - 1>();
			}
			else
			{
				ptx::CpAsyncWait<0>();
			}
			ptx::FenceProxyAsync();
			ptx::NamedBarrierSync(1 + kv_head, 128); // this head's half rows of tile i landed (gathered by this warpgroup)
			const u32 tile_address = smem_base + Smem::KV + i * 16384;
			u32 score[16];
#pragma unroll
			for (i32 k = 0; k < 16; ++k)
			{
				score[k] = 0u;
			}
			ptx::WgmmaFence();
#pragma unroll
			for (i32 k_step = 0; k_step < 2; ++k_step)
			{
				ptx::WgmmaE4m3SsF16Scaled<64>(score, ptx::SmemDescriptor<ptx::Swizzle::B128>(q_address + 64 * kv_head + 32 * k_step, 16, 1024),
					ptx::SmemDescriptor<ptx::Swizzle::B128>(tile_address + 64 * kv_head + 32 * k_step, 16, 1024), k_step);
			}
			ptx::WgmmaCommit();
			if (i + PREISSUED < TILES)
			{
				issue_tile(i + PREISSUED);
			}

			// V (e4m3, head kv_head) -> V^T while the QK wgmma runs
			TransposeV16(tile_address + 8192, v_transpose, kv_head, wg_warp, 4 * kv_head + wg_warp, lane);
			ptx::FenceProxyAsync();
			ptx::WgmmaWait<0>();
#pragma unroll
			for (i32 k = 0; k < 16; ++k)
			{
				ptx::PinU32(score[k]);
			}

			// masks: key position tile_base + 8 n_tile + 2 quad_lane + {0, 1}; token token_lo (score[2 n_tile]) or token_hi (score[2 n_tile + 1])
			const i32 tile_base = end - 64 * (first_tile + i + 1);
			const bool interior = tile_base >= window_start && tile_base + 63 <= seq && tile_base >= seq + 7 - WINDOW + 1;
			if (!interior)
			{
				MaskKeysOutside(score, tile_base, quad_lane, token_lo,
					[&](i32 j)
					{
						return make_int2(max(window_start, seq + j - WINDOW + 1), seq + j);
					});
			}

			// code-space P: offsets from the row's first key's tile max; a later tile raises them only on overflow
			u32 codes[16];
			TileCodes(score, slope, bias_lo, bias_hi, acc, acc + 32, codes);
			u32 p_frag[2][4];
			CodeFragments(codes, p_frag);
			ptx::NamedBarrierSync(1 + kv_head, 128); // this head's V^T rows written (and fenced)
#pragma unroll
			for (i32 k = 0; k < 36; ++k)
			{
				ptx::PinF32(acc[k]);
			}
			ptx::WgmmaFence();
#pragma unroll
			for (i32 k_step = 0; k_step < 2; ++k_step)
			{
				ptx::WgmmaE4m3Rs<72>(acc, p_frag[k_step], ptx::SmemDescriptor<ptx::Swizzle::B128>(v_transpose + 64 * kv_head + 32 * k_step, 16, 1024));
			}
			ptx::WgmmaCommit();
			ptx::WgmmaWait<0>();
#pragma unroll
			for (i32 k = 0; k < 36; ++k)
			{
				ptx::PinF32(acc[k]);
			}
		}

		// absolute-frame partial of this split (bf16 o, f32 l): rows j * 16 + 8 kv_head + g, dims 8 n + 2 quad_lane + {0, 1};
		// the row sums of the rounded P come from the ones rows (complete over the warpgroup's keys)
		const f32 row_sum_lo = acc[32];
		const f32 row_sum_hi = acc[34];
		__nv_bfloat16* partial_words = reinterpret_cast<__nv_bfloat16*>(params.partials);
		f32* partial_sums = params.partials + static_cast<u64>(params.batch) * SPLITS * 4096; // l after the bf16 o block
		{
			// stage in smem (the V^T and Q regions are free once every warp's PV is done), then full-line stores
			__syncthreads();
			const f32 abs_lo = ptx::Ex2(fminf(CodeOffset(bias_lo), 126.f));
			const f32 abs_hi = ptx::Ex2(fminf(CodeOffset(bias_hi), 126.f));
			u32* staged_words = reinterpret_cast<u32*>(smem + Smem::V_TRANSPOSE); // [128 rows][64] bf16, row-major
			f32* staged_sums = reinterpret_cast<f32*>(smem + Smem::Q_TILE);
			const i32 row_lo = token_lo * 16 + 8 * kv_head + quad;
			const i32 row_hi = token_hi * 16 + 8 * kv_head + quad;
#pragma unroll
			for (i32 n_tile = 0; n_tile < 8; ++n_tile)
			{
				// (swizzled chunks)
				staged_words[row_lo * 32 + ((n_tile ^ (row_lo & 7)) << 2) + quad_lane] = ptx::PackBf16(acc[4 * n_tile] * abs_lo, acc[4 * n_tile + 1] * abs_lo);
				staged_words[row_hi * 32 + ((n_tile ^ (row_hi & 7)) << 2) + quad_lane] = ptx::PackBf16(acc[4 * n_tile + 2] * abs_hi, acc[4 * n_tile + 3] * abs_hi);
			}
			if (quad_lane == 0)
			{
				staged_sums[row_lo] = row_sum_lo * abs_lo;
				staged_sums[row_hi] = row_sum_hi * abs_hi;
			}
			__syncthreads();
		}
		{
			const f32* staged_sums = reinterpret_cast<const f32*>(smem + Smem::Q_TILE);
			uint4* dst = reinterpret_cast<uint4*>(partial_words + static_cast<u64>(request * SPLITS + split) * 8192);
			const uint4* staged = reinterpret_cast<const uint4*>(smem + Smem::V_TRANSPOSE);
#pragma unroll
			for (i32 k = 0; k < 4; ++k)
			{
				const i32 item = k * 256 + thread;
				const i32 row = item >> 3;
				dst[item] = staged[(row << 3) | ((item & 7) ^ (row & 7))];
			}
			if (thread < 32)
			{
				reinterpret_cast<uint4*>(partial_sums + static_cast<u64>(request * SPLITS + split) * 128)[thread] =
					reinterpret_cast<const uint4*>(staged_sums)[thread];
			}
		}
		__syncthreads();
		if (thread == 0)
		{
			i32* counter = params.counters + VERIFY_EPOCH + 32 * request + 1 + (epoch & 1);
			const i32 old = ptx::AtomicAddAcqRel(counter, 1);
			if (old == SPLITS - 1)
			{
				// last arrival: the other parity's counter is free (its launch is complete): zero it for the next
				// launch, then publish the new epoch
				params.counters[VERIFY_EPOCH + 32 * request + 1 + ((epoch & 1) ^ 1)] = 0;
				params.counters[VERIFY_EPOCH + 32 * request] = epoch + 1;
			}
			else
			{
#pragma unroll 1
				for (i32 attempt = 0; ptx::LoadAcquire(counter) < SPLITS; ++attempt)
				{
					if (attempt == (1 << 22))
					{
						__trap();
					}
					__nanosleep(32);
				}
			}
		}
		__syncthreads();
		VerifyFinalize(params, request, first_row, gate_raw, v_scale);
	}
}

// single_request_verify_full_attention.cuh
// Single-request full verify: batch 1, q_len 8, full layer (no RoPE), page 1, 16 q / 2 KV heads, head dim 64, FP8 cache,
// bf16 qkv. Terms: attention_common.cuh, code_space_verify_steps.cuh.
//
// One wave, one CTA per SM (G CTAs, cooperative: every CTA resident) of 4 consumer warpgroups + 1 producer warpgroup.
// CTA c owns contiguous 64-key tiles of the key range [0, max_pages) (page 1: the page table width bounds seq + 8).
// Consumer warpgroup w: KV head h = w & 1, tiles i = w >> 1, w >> 1 + 2, ... (parity)
//   * producers: their page indices first (5 coalesced loads per lane straight into registers, rows reach their
//     issuing lanes by shuffle; no CTA barrier, no smem staging), mbarrier init under the index trip, a producer-only
//     barrier; then setmaxnreg.dec (it waits for the index loads, which the first gather needs anyway) and the K / V
//     row gathers (full 128-B rows, both heads, 8 lanes per row, cp.async 16 B, no L2 policy, no per-row conditions on
//     full tiles) in a window of TILE_WINDOW tiles, one cp.async.mbarrier.arrive.noinc per thread and tile; then exit;
//   * consumers: their entry loads after the producers' index loads are out (bar 8), Q (both heads) rmsnorm -> e4m3,
//     the owner CTA's 8 new K / V rows, ones rows; setmaxnreg.inc just before the loop (an inc at entry spun until the
//     producers' dec);
//   * tile loop per consumer warpgroup: one warp polls the tile's mbarrier with a back-off while the others wait in
//     bar.sync, V -> V^T (ldmatrix.trans / prmt / stmatrix), FP8 QK wgmma (f16 accumulators), mask only on the tile
//     crossing seq, code-space P with the max at code 120 (overflow rescales at code 126), FP8 PV wgmma m64n72k32 x 2
//     with the ones rows. The loop is instruction-latency bound: invariants pinned in registers, roles
//     warp-uniform (so ptxas gives the setmaxnreg region its own budget);
//   * merge: absolute-frame partials: parity 1 hands its O (bf16) and l to
//     parity 0 of the same head through its own smem region on a per-head named barrier; parity 0 stores row-contiguous
//     self-tagged 64-bit words {epoch + 1 | bf16x2} [split][head][row][32] and {epoch + 1 | f32 l}, no fence. After a
//     consumer barrier (no warp polls before its own CTA's partial is out), CTA c < 128 finalizes output row c: its 16
//     consumer warps poll the l words of G / 16 splits each (64-ns back-off), then read the o words once (one line per
//     split), reloading only stale ones; smem reduce, rmsnorm * sigmoid(gate). CTA 0 bumps the epoch at the end.
// Named barriers: 1 + w consumer warpgroup w (V^T written, slot landed); 5 all consumers; 6 producers (mbarriers
// initialized); 7 all threads (the mbarriers are ready); 8 all threads (consumers' entry loads behind the producers'
// index loads); 9 + h the hand-off of head h from parity 1 to parity 0.
// Invariants: every CTA resident (finalizers poll the others' words); the producers' index loads first, the
// consumers' entry loads behind them; setmaxnreg.dec after the mbarrier init and .inc just before the loop; no
// non-wgmma definition of the wgmma accumulators (ptxas C7515 serializes every wgmma).

namespace attention::single_request_verify_full
{
	constexpr i32 CONSUMERS = 512; // 4 warpgroups
	constexpr i32 PRODUCER_WARPS = 4;
	constexpr i32 THREADS = CONSUMERS + 32 * PRODUCER_WARPS;
	constexpr i32 CONSUMER_WARPS = CONSUMERS / 32; // 16
	constexpr i32 TILE_SLOTS = 10;                 // tile slots (a ring: tile i in slot i % TILE_SLOTS; any tile count)
	constexpr i32 EPOCH = 0;               // counters[EPOCH]
	constexpr i32 SUM_POLL_NS = 64;           // back-off of the l-word poll
	constexpr i32 SPIN_NS = 64;            // the tile-wait polling warp sleeps this long between probes
	constexpr i32 PRODUCER_REGS = 32;              // setmaxnreg: producer warpgroup (exits after issuing)
	constexpr i32 CONSUMER_REGS = 112;             // consumer warpgroups: 128 x (96 - 32) freed >= 512 x (112 - 96)
	constexpr i32 TILE_WINDOW =
		3; // tiles each producer thread keeps in flight (2, 3 and 4 run alike; 1 is slower)
	constexpr i32 TRACE_LANES = 5; // lane count of the empty trace field

	struct Smem
	{
		static constexpr i32 KV = 0;              // tile i: K [64][128 B] at 16384 i, V at + 8192 (128-B swizzle)
		static constexpr i32 Q_TILE = TILE_SLOTS * 16384;      // e4m3 Q [64 rows][128 B]: row 16 (j >> 1) + 8 (j & 1) + g, chunk 4 h + ..
		static constexpr i32 V_TRANSPOSE = Q_TILE + 8192;       // e4m3 V^T [2 parities][72 rows][128 B: head 0 keys | head 1 keys]
		static constexpr i32 MBARRIERS = V_TRANSPOSE + 2 * 9216; // TILE_SLOTS "full" tile mbarriers, then TILE_SLOTS "empty" ones
		static constexpr i32 STASH = MBARRIERS + 256;   // the 8 new tokens' e4m3 K / V rows [kind][j][h][part] uint2 (2 KB)
		static constexpr i32 HAND_OFF = STASH + 2048; // parity hand-off O [2 heads][8 n][128 threads] bf16x4 (own region:
												  // no CTA barrier, the other head may still read the tiles)
		static constexpr i32 HAND_SUMS = HAND_OFF + 2 * 8 * 128 * 8; // pair merge l [2 heads][64 rows] f32
		static constexpr i32 REDUCTION = HAND_SUMS + 512;              // finalize reduction [16 warps][3][32] f32
		static constexpr i32 TOTAL = REDUCTION + CONSUMER_WARPS * 96 * 4;
		static constexpr i32 ALLOC = TOTAL + 1024;
	};

	struct Params
	{
		// the producers' first reads together (one line of a cold constant cache)
		const i32* page_table;
		const i32* seq_lens;
		u8* k_cache;
		u8* v_cache;
		i32 max_pages;
		i32 qkv_stride;
		const __nv_bfloat16* qkv;
		const i64* cache_loc;
		const f32* k_scale;
		const f32* v_scale;
		__nv_bfloat16* out;
		u64* output_words; // [G][2 heads][64 rows][32] tagged bf16x2 words
		u64* row_sum_words; // [G][2 heads][64 rows] tagged f32 l words
		i32* counters;  // [EPOCH]
		okc::TraceHandle<TRACE_LANES> trace;
		f32 qk_scale; // sm_scale * qk_scale_factor
	};

	// RING = false: every tile of the CTA has its own slot (<= TILE_SLOTS tiles per CTA): straight-line issue,
	// new rows written into their slot at entry. RING = true: any tile count, tile i in slot i % TILE_SLOTS behind a per-slot
	// release barrier, page indices streamed through a register ring, new rows copied in from a stash. (Two instantiations:
	// from a cold instruction cache, one kernel carrying both paths is slower than the ring alone, itself slower than the straight line.)
	template<bool RING>
	__global__ __launch_bounds__(THREADS, 1) void SingleRequestVerifyFullKernel(const Params params)
	{
		extern __shared__ u8 smem_raw[];
		u8* smem = smem_raw + PadTo1024(ptx::SharedAddress(smem_raw));
		const u32 smem_base = ptx::SharedAddress(smem);
		const i32 thread = threadIdx.x;
		const i32 lane = thread & 31;
		// warp / warpgroup indices broadcast from lane 0: ptxas sees them warp-uniform,
		// which it needs to give the setmaxnreg.inc region its own register budget
		const i32 warp = __shfl_sync(0xffffffffu, thread >> 5, 0);
		const bool producer = warp >= CONSUMER_WARPS;
		const i32 warpgroup = warp >> 2; // consumer warpgroup (4 for the producer warps)
		const i32 wg_warp = warp & 3;
		const i32 wg_thread = thread & 127;
		const i32 quad = lane >> 2;
		const i32 quad_lane = lane & 3;
		const i32 grid_size = gridDim.x;
		const i32 cta = blockIdx.x;

		// CTA c owns keys [first_key, end_key) of the speculated range [0, max_pages), as 64-key tiles from first_key (the last may be partial)
		const i32 total_tiles = (params.max_pages + 63) >> 6;
		const i32 first_key = 64 * ((cta * total_tiles) / grid_size); // (the product fits in i32 up to about 2^29 keys; nothing checks that)
		const i32 end_key = 64 * (((cta + 1) * total_tiles) / grid_size);
		const i32 tile_count = (end_key - first_key + 63) >> 6;
		if (producer)
		{
			// producers: the critical path to the first gather is entry -> page indices -> gathers. No CTA barrier,
			// no smem staging: producer warp producer_warp owns rows 16 producer_warp .. + 15 of every tile and loads their indices into
			// registers (5 coalesced loads per lane), every load issued before any use; the mbarrier init and a
			// producer-only barrier run while they fly, then tile 0's gathers wait only for their own indices.
			const i32 producer_warp = warp - CONSUMER_WARPS;   // producer warp: rows 16 producer_warp .. 16 producer_warp + 15 of every tile
			const i32 producer_thread = thread - CONSUMERS; // 0 .. 127
			const i32 chunk = lane & 7;
			const i32 seq = __ldg(params.seq_lens);
			// the warp's 160 indices in 5 coalesced loads: v[k] of lane l = row 16 producer_warp + q of tile i, m = 32 k + l,
			// i = m >> 4, q = m & 15 (two 64-B runs per load); rows reach their issuing lanes by shuffle
			// a register ring of TILE_SLOTS / 2 tile pairs: pair P lives in v[P % (TILE_SLOTS / 2)] and is refilled with pair P + TILE_SLOTS / 2
			// right after its two tiles are issued (TILE_SLOTS tiles ahead)
			constexpr i32 PAIRS = TILE_SLOTS / 2;
			const i32 lane_offset = 16 * producer_warp + (lane & 15) + 64 * (lane >> 4);
			i32 index_regs[PAIRS];
#pragma unroll
			for (i32 k = 0; k < PAIRS; ++k)
			{
				const i32 pos = first_key + 128 * k + lane_offset;
				index_regs[k] = (pos < end_key && pos < params.max_pages) ? ptx::LoadNcUnfenced(params.page_table + pos) : 0;
			}
			ptx::NamedBarrierArrive(8, CONSUMERS + 32 * PRODUCER_WARPS); // consumers' entry loads queue behind these
			if (producer_thread < TILE_SLOTS)
			{
				ptx::MbarInit(smem_base + Smem::MBARRIERS + 8 * producer_thread, 32 * PRODUCER_WARPS); // one noinc arrive per producer thread
			}
			else if (RING && producer_thread < 2 * TILE_SLOTS)
			{
				ptx::MbarInit(smem_base + Smem::MBARRIERS + 8 * producer_thread, 2); // slot free: both heads' warpgroups of the tile's parity
			}
			ptx::FenceMbarrierInit();
			ptx::NamedBarrierSync(6, 32 * PRODUCER_WARPS);               // every producer's arrive sees initialized mbarriers
			ptx::NamedBarrierArrive(7, CONSUMERS + 32 * PRODUCER_WARPS); // consumers wait on the mbarriers after bar 7
			// the producer warpgroup's registers go to the consumers. Not earlier: the dec waits for the warp's loads
			// in flight (the page indices), so before the mbarrier init it serialized the index trip with the init
			ptx::SetMaxNRegDec<PRODUCER_REGS>();
			const i32 end = seq + 8;
			const i32 cached_end = min(seq, end_key); // rows [first_key, cached_end) come from the cache
			const i32 zero_start = min(end, end_key);   // rows from here on are zero (masked; no NaN reaches PV)
			const u8* const k_cache = params.k_cache;
			const u8* const v_cache = params.v_cache;
			// lane constants of the fast path: row 16 producer_warp + 4 r + (lane >> 3) is + 512 r bytes from r = 0, and its
			// swizzle term chunk ^ (row & 7) depends only on r & 1 (row & 7 = 4 (r & 1) + (lane >> 3))
			const u8* const k_chunk = k_cache + chunk * 16;
			const u8* const v_chunk = v_cache + chunk * 16;
			const u32 row_base = smem_base + Smem::KV + (16 * producer_warp + (lane >> 3)) * 128;
			const u32 row_dst_even = row_base + ((chunk ^ (lane >> 3)) << 4);
			const u32 row_dst_odd = row_base + ((chunk ^ (4 + (lane >> 3))) << 4);
			// tile i's K / V gathers of this thread into its slot; rows via the index register `index_reg` (half 16 half .. of it).
			// A full tile (every tile but the CTA's last): no per-row conditions, no L2 policy
			const auto issue_tile = [&](i32 i, i32 slot, i32 index_reg, i32 half)
			{
				if (first_key + 64 * i + 64 <= cached_end)
				{
#pragma unroll
					for (i32 row_group = 0; row_group < 4; ++row_group)
					{
						const i32 page = __shfl_sync(0xffffffffu, index_reg, 16 * half + 4 * row_group + (lane >> 3));
						const u32 dst = ((row_group & 1) ? row_dst_odd : row_dst_even) + slot * 16384 + row_group * 512;
						const u64 src = static_cast<u64>(static_cast<u32>(page)) * 128;
						ptx::CpAsync16(dst, k_chunk + src, 16);
						ptx::CpAsync16(dst + 8192, v_chunk + src, 16);
					}
				}
				else
				{
#pragma unroll
					for (i32 row_group = 0; row_group < 4; ++row_group)
					{
						const i32 row = 16 * producer_warp + 4 * row_group + (lane >> 3);
						const i32 pos = first_key + 64 * i + row;
						const i32 page = __shfl_sync(0xffffffffu, index_reg, 16 * half + 4 * row_group + (lane >> 3));
						const u32 dst = smem_base + Smem::KV + slot * 16384 + row * 128 + ((chunk ^ (row & 7)) << 4);
						if (pos < cached_end)
						{
							const u64 src = static_cast<u64>(page) * 128 + chunk * 16;
							ptx::CpAsync16(dst, k_cache + src, 16);
							ptx::CpAsync16(dst + 8192, v_cache + src, 16);
						}
						else if (pos >= zero_start)
						{
							ptx::CpAsync16(dst, k_cache, 0); // zero rows past the block
							ptx::CpAsync16(dst + 8192, v_cache, 0);
						}
						// rows seq .. seq + 7: new-token rows, not gathered
					}
				}
			};
			if constexpr (!RING)
			{
				// every tile has its own slot: the straight-line issue, no ring bookkeeping
#pragma unroll
				for (i32 i = 0; i < TILE_SLOTS; ++i)
				{
					if (i < tile_count)
					{
						if (i >= TILE_WINDOW)
						{
							ptx::CpAsyncWait<TILE_WINDOW - 1>();
						}
						issue_tile(i, i, index_regs[i >> 1], i & 1);
						ptx::CpAsyncMbarArrive(smem_base + Smem::MBARRIERS + 8 * i);
						ptx::CpAsyncCommit();
					}
				}
			}
			else
			{
#pragma unroll 1
				for (i32 round = 0; TILE_SLOTS * round < tile_count; ++round)
				{
#pragma unroll
					for (i32 pair = 0; pair < PAIRS; ++pair)
					{
#pragma unroll
						for (i32 half = 0; half < 2; ++half)
						{
							const i32 slot = 2 * pair + half; // slot (static: a round is exactly TILE_SLOTS tiles)
							const i32 i = TILE_SLOTS * round + slot;
							if (i < tile_count)
							{
								if (i >= TILE_WINDOW)
								{
									// sliding window: this thread's rows of tile i - TILE_WINDOW landed before tile i is issued
									ptx::CpAsyncWait<TILE_WINDOW - 1>();
								}
								if (round > 0)
								{
									// the slot's previous tile (i - TILE_SLOTS) released by both heads' warpgroups
									while (!ptx::MbarTryWait(smem_base + Smem::MBARRIERS + 8 * (TILE_SLOTS + slot), (round - 1) & 1))
									{
										__nanosleep(SPIN_NS);
									}
								}
								issue_tile(i, slot, index_regs[pair], half);
								ptx::CpAsyncMbarArrive(smem_base + Smem::MBARRIERS + 8 * slot);
								ptx::CpAsyncCommit();
							}
						}
						// refill the pair's registers with pair + PAIRS (its tiles are TILE_SLOTS ahead)
						const i32 pos = first_key + 128 * (PAIRS * round + pair + PAIRS) + lane_offset;
						index_regs[pair] = (pos < end_key && pos < params.max_pages) ? ptx::LoadNcUnfenced(params.page_table + pos) : 0;
					}
				}
			}
			// nothing left for the producers (no CTA barrier follows): let the copies land, close the lane, leave
			ptx::CpAsyncWait<0>();
			return;
		}

		// consumer entry loads (producers skip them), issue order = priority
		ptx::NamedBarrierSync(8, CONSUMERS + 32 * PRODUCER_WARPS);
		const f32 k_scale = __ldg(params.k_scale);
		const f32 v_scale = __ldg(params.v_scale);
		uint4 q_raw[2] = { make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0) };
#pragma unroll
		for (i32 k = 0; k < 2; ++k)
		{
			const i32 row = (k * CONSUMERS + thread) >> 3; // token j = row >> 4, q head = row & 15
			q_raw[k] = LoadQkv8(params.qkv + (row >> 4) * params.qkv_stride + (row & 15) * 64 + (thread & 7) * 8);
		}
		const bool finalizer = cta < 128;
		const i32 final_kv_head = cta >> 6; // finalize row R = c = 64 h + r, r = 16 wg_warp + 8 up + g: token 2 wg_warp + up, q head 8 h + g
		const i32 head_row = cta & 63;
		const i32 final_token = 2 * (head_row >> 4) + ((head_row >> 3) & 1);
		const i32 final_q_head = 8 * final_kv_head + (head_row & 7);
		const u32 gate_raw = (finalizer && warp == 0) ? LoadQkv2(params.qkv + final_token * params.qkv_stride + QKV_GATE + final_q_head * 64 + 2 * lane) : 0;
		// new tokens (threads < 256): kind (k / v) = thread >> 7, token (thread >> 4) & 7, head (thread >> 3) & 1, dims 8 (thread & 7)
		const i32 new_kind = (thread >> 7) & 1;
		const i32 new_token = (thread >> 4) & 7;
		const i32 new_head = (thread >> 3) & 1;
		const i32 new_part = thread & 7;
		const uint4 new_raw = thread < 256 ? LoadQkv8(params.qkv + new_token * params.qkv_stride + (new_kind ? QKV_V : QKV_K) + new_head * 64 + new_part * 8)
									   : make_uint4(0, 0, 0, 0);
		const i64 new_row = thread < 256 ? __ldg(params.cache_loc + new_token) : 0;

		const i32 seq = __ldg(params.seq_lens);
		const i32 epoch = __ldcg(params.counters + EPOCH);
		const i32 end = seq + 8;

		// consumer-only state
		const i32 kv_head = warpgroup & 1;
		const i32 parity = warpgroup >> 1;
		const f32 scale_log2 = params.qk_scale * k_scale * LOG2_E;
		f32 acc[36];         // 32 output registers + the ones-row sums: defined by the first PV (scale-d 0), never zero-stored
						   // (a non-wgmma definition outside the pipeline stage serializes every wgmma: ptxas C7515)
		__half2 bias_lo = AsHalf2(CODE_BIAS_NONE); // code biases of rows g, g + 8
		__half2 bias_hi = AsHalf2(CODE_BIAS_NONE);
		{
			// Q (both heads) -> e4m3 [64 rows][128 B], chunk 4 h + part / 2
#pragma unroll
			for (i32 k = 0; k < 2; ++k)
			{
				const i32 row = (k * CONSUMERS + thread) >> 3;
				const i32 part = thread & 7;
				const i32 query_head = row & 15;
				StageQE4m3(smem + Smem::Q_TILE, q_raw[k], row >> 4, query_head, part, [](f32*) {});
			}
			// the 8 new tokens: the CTA owning their positions writes the cache and its smem tile rows
			if (seq < end_key && end > first_key && thread < 256)
			{
				const uint2 packed = NewKvE4m3x8(new_raw, new_kind == 0, new_kind ? v_scale : k_scale, [](f32*) {});
				const i32 pos = seq + new_token;
				if (pos >= first_key && pos < end_key)
				{
					// the cache row, and the stash (the tile's slot may still hold an older tile: copied in after its
					// tile lands, by the polling warp of each head)
					if constexpr (RING)
					{
						*reinterpret_cast<uint2*>((new_kind ? params.v_cache : params.k_cache) + new_row * 128 + new_head * 64 + new_part * 8) =
							packed;
						reinterpret_cast<uint2*>(smem + Smem::STASH)[((new_kind * 8 + new_token) * 2 + new_head) * 8 + new_part] = packed;
					}
					else
					{
						StoreNewKv(packed, new_kind ? params.v_cache : params.k_cache, new_row, new_head, new_part,
							smem + Smem::KV + ((pos - first_key) >> 6) * 16384 + new_kind * 8192, (pos - first_key) & 63);
					}
				}
			}
			// this head's half of the ones rows 64..71 of this parity's V^T (e4m3 1.0)
			if (wg_thread < 32)
			{
				const i32 ones_row = 64 + (wg_thread >> 2);
				const i32 ones_chunk = 4 * kv_head + (wg_thread & 3);
				*reinterpret_cast<uint4*>(smem + Smem::V_TRANSPOSE + parity * 9216 + ones_row * 128 + ((ones_chunk ^ (ones_row & 7)) << 4)) =
					make_uint4(E4M3_ONES, E4M3_ONES, E4M3_ONES, E4M3_ONES);
			}
			ptx::FenceProxyAsync();
			ptx::NamedBarrierSync(5, CONSUMERS); // Q, new rows, ones rows written (the producer is still issuing)
			ptx::NamedBarrierSync(7, CONSUMERS + 32 * PRODUCER_WARPS); // the producers initialized the tile mbarriers
			// grow only now: the producers' dec waits for their index loads to land, and an inc at entry makes every
			// consumer warpgroup spin (USETMAXREG.TRY_ALLOC) before its Q preparation
			ptx::SetMaxNRegInc<CONSUMER_REGS>();

			// tile loop: warpgroup = (head h, parity); code-space P (attention/attention_common.cuh). The loop is issue-bound:
			// every address, descriptor and transpose offset is loop-invariant and computed here; per tile only the tile
			// offset is added (descriptor start field: 16-B units, smem < 256 KB, so + 1024 per 16-KB tile never carries).
			const u32 v_transpose = smem_base + Smem::V_TRANSPOSE + parity * 9216; // [72 rows][128 B: head 0 | head 1 keys]
			const u64 q_desc0 = ptx::SmemDescriptor<ptx::Swizzle::B128>(smem_base + Smem::Q_TILE + 64 * kv_head, 16, 1024);
			const u64 q_desc1 = q_desc0 + 2;
			const u64 k_desc0 = ptx::SmemDescriptor<ptx::Swizzle::B128>(smem_base + Smem::KV + 64 * kv_head, 16, 1024);
			const u64 v_desc0 = ptx::SmemDescriptor<ptx::Swizzle::B128>(v_transpose + 64 * kv_head, 16, 1024);
			const u64 v_desc1 = v_desc0 + 2;
			// V -> V^T (attention/attention_common.cuh TransposeV16 with its lane math hoisted): warp wg_warp transposes keys 16 wg_warp .. of
			// head h into chunk 4 h + wg_warp of the V^T rows
			u32 load_offsets[2];
			u32 store_offsets[2];
			TransposeOffsets(v_transpose, kv_head, wg_warp, lane, load_offsets, store_offsets);
			// keep the loop invariants in registers: ptxas otherwise rematerializes every offset and descriptor per tile
			// (about 40 of 150 loop instructions), and the consumers have registers to spare after setmaxnreg
			asm volatile("" : "+r"(load_offsets[0]), "+r"(load_offsets[1]), "+r"(store_offsets[0]), "+r"(store_offsets[1]));
			const __half2 slope = __float2half2_rn(8.f * scale_log2);
			const i32 token_lo = 2 * wg_warp; // tokens of accumulator rows g (score[2 n_tile]) and g + 8 (score[2 n_tile + 1])
			const i32 token_hi = 2 * wg_warp + 1;
			i32 slot = parity; // tile i's ring slot (i % TILE_SLOTS) and the slot's round (i / TILE_SLOTS): its full-barrier parity
			i32 round = 0;
#pragma unroll 1
			for (i32 i = parity; i < tile_count; i += 2)
			{
				// one warp of the warpgroup polls the tile's mbarrier; the other three park in the hardware barrier
				// (they issue nothing, where spinning on all warps would take issue slots on an issue-bound SM); bar.sync orders
				// the landed data for them after warp 0's acquire
				if (wg_warp == 0)
				{
					// back off between probes: the suspend hint returns at once (about 25 probes per wait), and every
					// probe is an issue slot taken from the warpgroups that compute on this SM
					while (!ptx::MbarTryWait(smem_base + Smem::MBARRIERS + 8 * slot, round & 1))
					{
						__nanosleep(SPIN_NS);
					}
					// the new tokens' rows of this head, if this tile holds any of seq .. seq + 7 (from the stash)
					const i32 tile_base = first_key + 64 * i;
					if (RING && seq < tile_base + 64 && end > tile_base)
					{
						const uint2* stash = reinterpret_cast<const uint2*>(smem + Smem::STASH);
#pragma unroll
						for (i32 group = 0; group < 4; ++group)
						{
							const i32 item = lane + 32 * group; // kind item >> 6, token (item >> 3) & 7, part item & 7
							const i32 kind = item >> 6;
							const i32 token = (item >> 3) & 7;
							const i32 part = item & 7;
							const i32 row = seq + token - tile_base;
							if (row >= 0 && row < 64 && seq + token >= first_key && seq + token < end_key)
							{
								const i32 chunk = 4 * kv_head + (part >> 1);
								*reinterpret_cast<uint2*>(smem + Smem::KV + slot * 16384 + kind * 8192 + row * 128
									+ ((chunk ^ (row & 7)) << 4) + (part & 1) * 8) = stash[((kind * 8 + token) * 2 + kv_head) * 8 + part];
							}
						}
					}
				}
				ptx::NamedBarrierSync(1 + warpgroup, 128);
				const u32 kv_tile = smem_base + Smem::KV + slot * 16384;
				const i32 tile_base = first_key + 64 * i;
				u32 score[16]; // overwritten by the first k-step (no zero stores: ptxas C7515)
				const u64 k_desc = k_desc0 + static_cast<u64>(slot * 1024);
				TileQk(score, kv_tile, load_offsets, store_offsets, q_desc0, q_desc1, k_desc);
				if (tile_base + 63 > min(seq, end_key - 1))
				{
					// key tile_base + 8 n_tile + 2 quad_lane + {0, 1} is visible to token j iff key <= seq + j and key < end_key: else f16 -inf
					MaskKeysAfter(score, tile_base, quad_lane,
						[&](i32 half)
						{
							return min(seq + (half ? token_hi : token_lo), end_key - 1);
						});
				}
				u32 codes[16];
				TileCodes(score, slope, bias_lo, bias_hi, acc, acc + 32, codes);
				u32 p_frag[2][4];
				CodeFragments(codes, p_frag);
				ptx::NamedBarrierSync(1 + warpgroup, 128); // every warp's V^T chunk of this tile written (and fenced)
				if (RING && wg_thread == 0)
				{
					// the slot is free for this warpgroup: K read by the completed QK, V transposed into V^T
					ptx::MbarArrive(smem_base + Smem::MBARRIERS + 8 * (TILE_SLOTS + slot));
				}
				slot += 2;
				if (RING && slot >= TILE_SLOTS)
				{
					slot -= TILE_SLOTS;
					++round;
				}
				TilePv(acc, p_frag, v_desc0, v_desc1, i == parity);
			}
		}

		// absolute frame (l = the ones-row sums); parity 1 hands its partial to parity 0 (KV is free)
		f32 row_sum_lo = acc[32];
		f32 row_sum_hi = acc[34];
		ToAbsoluteFrame(acc, row_sum_lo, row_sum_hi, bias_lo, bias_hi);
		// parity 1 -> parity 0 of the same head through the hand-off region, synchronized per head pair only (named
		// barrier 9 + h, 256 threads: parity 1 arrives, parity 0 syncs); the producer and the other head never wait
		uint2* hand_off = reinterpret_cast<uint2*>(smem + Smem::HAND_OFF) + kv_head * 1024; // [h][8 n][128 threads] bf16x4
		f32* hand_sums = reinterpret_cast<f32*>(smem + Smem::HAND_SUMS) + kv_head * 64;
		if (parity == 1)
		{
			StoreParityHandOff(hand_off, hand_sums, acc, row_sum_lo, row_sum_hi, wg_thread, 16 * wg_warp + quad, quad_lane);
			ptx::NamedBarrierArrive(9 + kv_head, 256);
		}
		const u32 want = static_cast<u32>(epoch + 1);
		if (parity == 0)
		{
			ptx::NamedBarrierSync(9 + kv_head, 256);
			const u64 tag = static_cast<u64>(want) << 32;
			// row-contiguous words, plain 8-B stores (no pair shuffle): word 4n + quad_lane of rows g and g + 8
			StoreTaggedOutputWords(params.output_words + ((cta * 2 + kv_head) * 64 + 16 * wg_warp + quad) * 32 + quad_lane, acc, hand_off, wg_thread, tag);
			if (quad_lane == 0)
			{
				u64* word_lo = params.row_sum_words + (cta * 2 + kv_head) * 64 + 16 * wg_warp + quad;
				u64* word_hi = word_lo + 8;
				ptx::StoreRelaxed(word_lo, tag | __float_as_uint(row_sum_lo + hand_sums[16 * wg_warp + quad]));
				ptx::StoreRelaxed(word_hi, tag | __float_as_uint(row_sum_hi + hand_sums[16 * wg_warp + 8 + quad]));
			}
		}
		// no warp polls before this CTA's own partial is out: every row needs this CTA's split anyway, and early polls
		// from sibling warps fill the SM's outstanding-request slots that the partial's stores queue behind
		ptx::NamedBarrierSync(5, CONSUMERS);

		// finalize row c: consumer warp w polls the l words of splits w, w + 16, ... then reads their o words once;
		// lane L = dims 2 L, 2 L + 1 (n = L >> 2, quad_lane = L & 3)
		if (finalizer)
		{
			constexpr i32 WARP_SPLITS = 9; // ceil(132 / 16)
			// this finalizer warp's k-th split, and the words of split s for the CTA's row (final_kv_head, head_row)
			const auto split_of = [&](i32 k) -> i32
			{
				return warp + CONSUMER_WARPS * k;
			};
			const auto sum_index = [&](i32 split) -> i32
			{
				return (split * 2 + final_kv_head) * 64 + head_row;
			};
			const auto out_word = [&](i32 split) -> u64*
			{
				return params.output_words + sum_index(split) * 32 + lane;
			};
			const i32 lane_split = split_of(lane);
			const bool row_sum_lane = lane < WARP_SPLITS && lane_split < grid_size;
			// poll the l words (lanes < WARP_SPLITS) until tagged, then load the o words once (re-polling any still untagged)
			const u64 row_sum_word = WaitTaggedRowSum(row_sum_lane, want, SUM_POLL_NS,
				[&]()
				{
					return ptx::LoadRelaxed(params.row_sum_words + sum_index(lane_split));
				});
			u64 words[WARP_SPLITS];
			// every o word once; then only the stale ones again, with a back-off (the l word of a split can land
			// before the o words its other threads wrote; reloading all WARP_SPLITS words of every warp in a tight loop
			// floods L2 while the last stores are still landing)
#pragma unroll
			for (i32 k = 0; k < WARP_SPLITS; ++k)
			{
				const i32 split = split_of(k);
				words[k] = split < grid_size ? ptx::LoadRelaxed(out_word(split)) : (static_cast<u64>(want) << 32);
			}
			WaitTaggedWords(words, want,
				[&](i32 k)
				{
					return ptx::LoadRelaxed(out_word(split_of(k)));
				});
			f32 out_even = 0.f;
			f32 out_odd = 0.f;
#pragma unroll
			for (i32 k = 0; k < WARP_SPLITS; ++k)
			{
				const u32 word = static_cast<u32>(words[k]);
				out_even += __uint_as_float(word << 16);
				out_odd += __uint_as_float(word & 0xFFFF0000u);
			}
			f32 row_sum = row_sum_lane ? __uint_as_float(static_cast<u32>(row_sum_word)) : 0.f;
#pragma unroll
			for (i32 offset = 1; offset < 32; offset <<= 1)
			{
				row_sum += __shfl_xor_sync(0xffffffffu, row_sum, offset);
			}
			f32* reduction = reinterpret_cast<f32*>(smem + Smem::REDUCTION);
			reduction[warp * 96 + lane] = out_even;
			reduction[warp * 96 + 32 + lane] = out_odd;
			if (lane == 0)
			{
				reduction[warp * 96 + 64] = row_sum;
			}
			ptx::NamedBarrierSync(5, CONSUMERS);
			if (warp == 0)
			{
				f32 cta_even = 0.f;
				f32 cta_odd = 0.f;
				f32 cta_row_sum = 0.f;
#pragma unroll
				for (i32 src_warp = 0; src_warp < CONSUMER_WARPS; ++src_warp)
				{
					cta_even += reduction[src_warp * 96 + lane];
					cta_odd += reduction[src_warp * 96 + 32 + lane];
					cta_row_sum += reduction[src_warp * 96 + 64];
				}
				const u32 packed = GatedRmsNorm2(cta_even, cta_odd, __fdividef(v_scale, cta_row_sum), gate_raw);
				*reinterpret_cast<u32*>(params.out + final_token * 1024 + final_q_head * 64 + 2 * lane) = packed;
			}
			__syncwarp();
		}
		if (cta == 0 && thread == 0)
		{
			params.counters[EPOCH] = epoch + 1; // CTA 0 saw every split's tags: every CTA read the epoch
		}
	}
}

// batched_verify_full_attention.cuh
// Batched full verify: batch B (<= 32), q_len 8, full layer (no RoPE), page 1, 16 q / 2 KV heads, head dim 64, FP8 cache,
// bf16 qkv: the single-request full verify design generalized to many requests
// (terms: attention_common.cuh, code_space_verify_steps.cuh).
//
// One wave, one CTA per SM (G CTAs, cooperative: every CTA resident) of 4 consumer warpgroups + 1 producer warpgroup.
// Partition (see CtaShare): request b is ceil((seq_b + 8) / 64) whole 64-key tiles (no tile crosses a request); its last
// POOL_PERCENT are a pool, the static tiles of all requests laid end to end are cut into G equal contiguous ranges of at
// most MAX_SEGMENTS requests (segments). The producers derive it from seq_lens (one coalesced load, a warp scan) and publish it
// in a shared control block before bar 7: a consumers' copy of the partition is slower through register pressure.
//   * producers: warp producer_warp issues tile (producer_warp + j) % 4 of chunk j whole (16 rows x 8 lanes x 16 B, K and V), the next chunk's
//     page indices in registers (2 per lane per tile, rows reach their issuing lanes by shuffle), at most TILE_WINDOW tiles in
//     flight per warp, one cp.async.mbarrier.arrive.noinc per lane and tile into the tile's slot of a TILE_SLOTS-slot ring (a
//     slot is reused after both heads' warpgroups of its parity released it);
//   * consumers: Q of every segment (rmsnorm -> e4m3), the new K / V rows the CTA owns (cache write + stash), ones rows;
//   * tile loop per consumer warpgroup (KV head h = w & 1, tile parity w >> 1): one warp polls the tile's mbarrier,
//     V -> V^T, FP8 QK wgmma (f16 acc), mask only on a request's last tiles, code-space P with the max at code 120, FP8 PV
//     m64n72k32 x 2 with ones rows (row sums). At a segment boundary the warpgroup flushes its partial and restarts;
//   * flush: absolute-frame partials: parity 1 hands its O (bf16) and l to parity 0 of the same head
//     in smem (named barriers), parity 0 stores self-tagged words {epoch + 1 | bf16x2} [c][seg][head][row][32] and
//     {epoch + 1 | f32 l}, no fence;
//   * finalize: the B x 128 output rows (request, head, row) are cut into G contiguous ranges; consumer warp w of CTA c
//     finalizes rows start + w, start + w + 16, ...: polls the l words of the request's contributing CTAs (lane k: CTA
//     first_cta + k), then reads their o words once, gated rmsnorm, store. CTA 0 bumps the epoch once every CTA's first
//     partial carries the tag.
// A pool is what evens out slower SMs: its chunks go to whichever contributor asks first.
// Named barriers: 1 + w consumer warpgroup w; 5 all consumers; 6 producers; 7 all threads (partition and mbarriers
// ready); 9 + h the hand-off of head h from parity 1 to parity 0, 11 + h the hand-off region free again.
// Invariants: every CTA resident (finalizers poll the others' words); the claim counters reset one call ahead,
// per batch (one workspace per batch); the claim epoch read before any claim; no non-wgmma definition of the wgmma
// accumulators (ptxas C7515 serializes every wgmma).

namespace attention::batched_verify_full
{
	constexpr i32 CONSUMERS = 512; // 4 warpgroups
	constexpr i32 PRODUCER_WARPS = 4;
	constexpr i32 THREADS = CONSUMERS + 32 * PRODUCER_WARPS;
	constexpr i32 CONSUMER_WARPS = CONSUMERS / 32; // 16
	constexpr i32 TILE_SLOTS = 10;                 // tile slots (ring: tile i in slot i % TILE_SLOTS)
	constexpr i32 MAX_SEGMENTS = 2;              // requests per CTA range
	constexpr i32 PASS_CTAS = 16;                // CTAs contributing to one request (finalize: one o word per CTA and lane)
	constexpr i32 FINAL_ROWS = 2;               // finalize rows per consumer warp (B x 128 / G / 16)
	constexpr i32 EPOCH = 0;               // counters[EPOCH]
	constexpr i32 SPIN_NS = 64;            // tile-wait poll back-off
	constexpr i32 SUM_POLL_NS = 64;           // l-word poll back-off
	constexpr i32 PRODUCER_REGS = 64;              // setmaxnreg: producer warpgroup / consumer warpgroups
	constexpr i32 CONSUMER_REGS = 104;             // 128 x (96 - 64) >= 512 x (104 - 96)
	constexpr i32 TILE_WINDOW = 2;                 // tiles in flight per producer warp (cp.async groups): 4 x TILE_WINDOW per CTA
	constexpr i32 POOL_PERCENT = 8;        // of each request's tiles (its last ones), claimed dynamically by its contributors: more evens out slower SMs, and costs a claim per chunk
	// Producer warp producer_warp issues tile (producer_warp + j) % ISSUE_WARPS of chunk j: every warp feeds both parities.
	// 8 lanes per 128-B row: 4 lanes x 2 warps gather faster on their own but lose in this kernel.
	constexpr i32 ISSUE_WARPS = 4;
	constexpr i32 CHUNK_TILES = ISSUE_WARPS; // tiles per chunk
	constexpr i32 RECORD_SLOTS = 4;  // chunk-record ring
	constexpr u32 RECORD_END = 0xFFFFFFFFu;
	constexpr u32 RECORD_SKIP = 0xFFFFFFFEu;
	constexpr i32 TRACE_LANES = 5; // lane count of the empty trace field

	struct Smem
	{
		static constexpr i32 KV = 0;                       // slot s: K [64][128 B] at 16384 s, V at + 8192 (128-B swizzle)
		static constexpr i32 Q_TILE = TILE_SLOTS * 16384;               // per segment: e4m3 Q [64 rows][128 B]
		static constexpr i32 V_TRANSPOSE = Q_TILE + MAX_SEGMENTS * 8192;       // e4m3 V^T [2 parities][72 rows][128 B: head 0 | head 1 keys]
		static constexpr i32 MBARRIERS = V_TRANSPOSE + 2 * 9216;          // full [TILE_SLOTS], empty [TILE_SLOTS], record full [RECORD_SLOTS], record empty [RECORD_SLOTS]
		static constexpr i32 CHUNK_RECORDS = MBARRIERS + 256;              // chunk records [RECORD_SLOTS] {segment (or -1: end), first tile, tiles}
		static constexpr i32 SLOT_RECORDS = CHUNK_RECORDS + RECORD_SLOTS * 16;         // per slot: RECORD_END / RECORD_SKIP / segment << 28 | request tile
		static constexpr i32 STASH = SLOT_RECORDS + 64;            // per segment: new e4m3 K / V rows [kind][j][h][part] uint2
		static constexpr i32 HAND_OFF = STASH + MAX_SEGMENTS * 2048; // parity hand-off O [2 heads][8 n][128 threads] bf16x4
		static constexpr i32 HAND_SUMS = HAND_OFF + 2 * 8 * 128 * 8;  // hand-off l [2 heads][64 rows] f32
		static constexpr i32 CONTROL = HAND_SUMS + 512; // consumer control block: [0] all static tiles, [32 + b] / [64 + b] request
											 // b's static flat range (the finalize's inputs, kept out of the loop's registers)
		static constexpr i32 TOTAL = CONTROL + 512;
		static constexpr i32 ALLOC = TOTAL + 1024;
		static_assert((2 * TILE_SLOTS + 2 * RECORD_SLOTS) * 8 <= 256 && TILE_SLOTS <= 16, "mbarriers, slot records");
	};

	struct Params
	{
		const i32* page_table;
		const i32* seq_lens;
		u8* k_cache;
		u8* v_cache;
		i32 max_pages;
		i32 qkv_stride;
		i32 batch;
		const __nv_bfloat16* qkv;
		const i64* cache_loc;
		const f32* k_scale;
		const f32* v_scale;
		__nv_bfloat16* out;
		u64* output_words; // [G][MAX_SEGMENTS][2 heads][64 rows][32] tagged bf16x2 words
		u64* row_sum_words; // [G][MAX_SEGMENTS][2 heads][64 rows] tagged f32 l words
		i32* counters;  // [EPOCH], claim counters [32 + 32 (epoch & 1) + b] (128 words)
		okc::TraceHandle<TRACE_LANES> trace;
		f32 qk_scale; // sm_scale * qk_scale_factor
	};

	// A CTA's share. Request b: nt_b = ceil((seq_b + 8) / 64) whole tiles, the last pool_b (a multiple of CHUNK_TILES, POOL_PERCENT
	// percent) its pool, the first st_b its static tiles. The static tiles of all requests laid end to end are cut into G
	// equal contiguous ranges; a range spans <= MAX_SEGMENTS requests (segments). A segment's pool mode: CLAIM (the CTA's
	// last segment: chunks claimed with an atomic once its static tiles are out), ALL (the CTA owns the request's
	// whole static part and has a later segment: nobody else would claim it) or NONE (other contributors claim it).
	// The producers compute it, one lane per request (lane b keeps request b's static flat range).
	struct CtaShare
	{
		i32 total_static; // all requests' static tiles
		i32 segments;
		i32 request[MAX_SEGMENTS];
		i32 seq[MAX_SEGMENTS];
		i32 tile_lo[MAX_SEGMENTS]; // the CTA's static request tiles [tile_lo, tile_hi) of the segment
		i32 tile_hi[MAX_SEGMENTS];
		i32 static_tiles[MAX_SEGMENTS]; // the request's static tiles (its pool starts here)
		i32 tiles[MAX_SEGMENTS]; // the request's tiles
		i32 mode[MAX_SEGMENTS];
		bool aligned; // request-aligned partition (the flat one would give a CTA > MAX_SEGMENTS requests or no tiles)
		i32 flat_start; // lane b: first static flat tile of request b (aligned: its first CTA)
		i32 flat_end; // lane b: one past its last (aligned: one past its last CTA)
	};
	constexpr i32 MODE_NONE = 0;
	constexpr i32 MODE_ALL = 1;
	constexpr i32 MODE_CLAIM = 2;

	// values[segment] for a warp-uniform run-time segment without local memory
	__device__ __forceinline__ i32 SelectSegment(const i32 (&values)[MAX_SEGMENTS], i32 segment)
	{
		i32 value = values[0];
#pragma unroll
		for (i32 k = 1; k < MAX_SEGMENTS; ++k)
		{
			value = segment == k ? values[k] : value;
		}
		return value;
	}

	__device__ __forceinline__ i32 RangeStart(i32 cta, i32 count, i32 grid_size)
	{
		return (cta * count) / grid_size;
	}
	// the CTA owning flat tile t: the largest c with c count / G <= t
	__device__ __forceinline__ i32 TileOwner(i32 tile, i32 count, i32 grid_size)
	{
		return ((tile + 1) * grid_size - 1) / count;
	}

	__device__ __forceinline__ CtaShare Partition(i32 batch, i32 lane_seq, i32 lane, i32 cta, i32 grid_size)
	{
		CtaShare share;
		const i32 lane_tiles = lane < batch ? (lane_seq + 8 + 63) >> 6 : 0;
		const i32 pool = min(CHUNK_TILES * ((lane_tiles * POOL_PERCENT / 100) / CHUNK_TILES), CHUNK_TILES * ((lane_tiles - 1) / CHUNK_TILES));
		const i32 lane_static = lane_tiles - (lane < batch ? max(pool, 0) : 0);
		i32 flat_end = lane_static;
#pragma unroll
		for (i32 offset = 1; offset < 32; offset <<= 1)
		{
			const i32 shifted = __shfl_up_sync(0xffffffffu, flat_end, offset);
			if (lane >= offset)
			{
				flat_end += shifted;
			}
		}
		const i32 flat_start = flat_end - lane_static;
		share.flat_start = flat_start;
		share.flat_end = flat_end;
		share.total_static = __shfl_sync(0xffffffffu, flat_end, 31);
		// the flat cut is safe when every CTA gets a tile and no CTA range (<= ceil(static tiles / G) tiles) can hold a whole
		// request plus parts of two others: every request has more static tiles than a range. Else (very short contexts,
		// very uneven lengths) request-aligned groups: request b gets CTAs [b + (G - B) (static tiles before b) / (all static tiles), ..), at least
		// one, sized by its static tiles; a CTA then has exactly one segment
		const i32 range = (share.total_static + grid_size - 1) / grid_size;
		share.aligned = !(share.total_static >= grid_size && __all_sync(0xffffffffu, lane >= batch || lane_static > range));
		if (share.aligned)
		{
			// (32-bit: (G - B) * flat_start < 132 * 2^24; a 64-bit division is a subroutine call: ABI spills on the common path)
			const i32 first_cta =
				lane < batch ? lane + static_cast<i32>(static_cast<u32>((grid_size - batch) * flat_start) / static_cast<u32>(share.total_static)) : grid_size;
			const i32 next_first = __shfl_down_sync(0xffffffffu, first_cta, 1);
			const i32 end_cta = lane + 1 < batch ? next_first : grid_size;
			const u32 owner_mask = __ballot_sync(0xffffffffu, lane < batch && first_cta <= cta && cta < end_cta);
			const i32 owner = __ffs(owner_mask) - 1;
			const i32 group_first = __shfl_sync(0xffffffffu, first_cta, owner);
			const i32 group_ctas = __shfl_sync(0xffffffffu, end_cta, owner) - group_first;
			const i32 static_tiles = __shfl_sync(0xffffffffu, lane_static, owner);
			const i32 request_seq = __shfl_sync(0xffffffffu, lane_seq, owner);
			const i32 request_tiles = __shfl_sync(0xffffffffu, lane_tiles, owner);
			const i32 group_index = cta - group_first;
			share.segments = 1;
#pragma unroll
			for (i32 segment = 0; segment < MAX_SEGMENTS; ++segment)
			{
				share.request[segment] = owner;
				share.seq[segment] = request_seq;
				share.tile_lo[segment] = (group_index * static_tiles) / group_ctas;
				share.tile_hi[segment] = ((group_index + 1) * static_tiles) / group_ctas;
				share.static_tiles[segment] = static_tiles;
				share.tiles[segment] = request_tiles;
				share.mode[segment] = MODE_CLAIM;
			}
			share.flat_start = first_cta;
			share.flat_end = end_cta;
			return share;
		}
		const i32 range_start = RangeStart(cta, share.total_static, grid_size);
		const i32 range_end = RangeStart(cta + 1, share.total_static, grid_size);
		const u32 segment_mask = __ballot_sync(0xffffffffu, lane < batch && flat_end > range_start && flat_start < range_end);
		const i32 first_request = __ffs(segment_mask) - 1;
		share.segments = __popc(segment_mask);
#pragma unroll
		for (i32 segment = 0; segment < MAX_SEGMENTS; ++segment)
		{
			const i32 segment_request = min(first_request + segment, 31);
			const i32 seg_start = __shfl_sync(0xffffffffu, flat_start, segment_request);
			const i32 seg_end = __shfl_sync(0xffffffffu, flat_end, segment_request);
			share.request[segment] = segment_request;
			share.seq[segment] = __shfl_sync(0xffffffffu, lane_seq, segment_request);
			share.tile_lo[segment] = max(range_start, seg_start) - seg_start;
			share.tile_hi[segment] = min(range_end, seg_end) - seg_start;
			share.static_tiles[segment] = __shfl_sync(0xffffffffu, lane_static, segment_request);
			share.tiles[segment] = __shfl_sync(0xffffffffu, lane_tiles, segment_request);
			share.mode[segment] = segment + 1 >= share.segments ? MODE_CLAIM : (range_start <= seg_start ? MODE_ALL : MODE_NONE);
		}
		return share;
	}

	__global__ __launch_bounds__(THREADS, 1) void BatchedVerifyFullKernel(const Params params)
	{
		extern __shared__ u8 smem_raw[];
		u8* smem = smem_raw + PadTo1024(ptx::SharedAddress(smem_raw));
		const u32 smem_base = ptx::SharedAddress(smem);
		const i32 thread = threadIdx.x;
		const i32 lane = thread & 31;
		const i32 warp = __shfl_sync(0xffffffffu, thread >> 5, 0);
		const bool producer = warp >= CONSUMER_WARPS;
		const i32 warpgroup = warp >> 2;
		const i32 wg_warp = warp & 3;
		const i32 wg_thread = thread & 127;
		const i32 quad = lane >> 2;
		const i32 quad_lane = lane & 3;
		const i32 grid_size = gridDim.x;
		const i32 cta = blockIdx.x;

		if (producer)
		{
			const i32 lane_seq = lane < params.batch ? __ldg(params.seq_lens + lane) : 0;
			// this call's epoch for the claims. It must be read here: the bump only waits for every CTA's first partial, so
			// a CTA with a later segment can reach its first claim after it
			const i32 claim_epoch = thread == CONSUMERS ? __ldcg(params.counters + EPOCH) : 0;
			const i32 producer_warp = warp - CONSUMER_WARPS;
			const i32 producer_thread = thread - CONSUMERS;
			const i32 chunk = lane & 7;
			const i32 row_offset = lane >> 3; // row 4 r + row_offset of a tile
			const u32 bar_full = smem_base + Smem::MBARRIERS;
			const u32 bar_empty = smem_base + Smem::MBARRIERS + 8 * TILE_SLOTS;
			const u32 bar_rec_full = smem_base + Smem::MBARRIERS + 16 * TILE_SLOTS;
			const u32 bar_rec_empty = smem_base + Smem::MBARRIERS + 16 * TILE_SLOTS + 8 * RECORD_SLOTS;
			// everything that needs no data first: it runs (and its instructions arrive from a cold cache) under the
			// seq_lens trip
			if (producer_thread < TILE_SLOTS)
			{
				ptx::MbarInit(bar_full + 8 * producer_thread, 33); // 32 noinc arrives of the issuing warp + its lane 0's record arrive
				ptx::MbarInit(bar_empty + 8 * producer_thread, 2); // slot free: both heads' warpgroups of the tile's parity
			}
			else if (producer_thread < TILE_SLOTS + RECORD_SLOTS)
			{
				ptx::MbarInit(bar_rec_full + 8 * (producer_thread - TILE_SLOTS), 1);
				ptx::MbarInit(bar_rec_empty + 8 * (producer_thread - TILE_SLOTS), ISSUE_WARPS);
			}
			ptx::FenceMbarrierInit();
			ptx::NamedBarrierSync(6, 32 * PRODUCER_WARPS);
			// the producers' dec comes after the partition and the first index loads, not here: partition + record generator
			// + issue loop do not fit 64 registers and a spill lands in the issue loop (the consumers' loop starts before
			// tile 0 can land anyway)
			const CtaShare share = Partition(params.batch, lane_seq, lane, cta, grid_size);
			if (producer_warp == 0)
			{
				// the partition for the consumers (they read it after bar 7 instead of computing it: the partition and
				// its fallback stay out of their prologue and registers)
				i32* const control = reinterpret_cast<i32*>(smem + Smem::CONTROL);
				control[32 + lane] = share.flat_start;
				control[64 + lane] = share.flat_end;
				if (lane == 0)
				{
					control[0] = share.total_static;
					control[1] = share.aligned ? 1 : 0;
					control[2] = share.segments;
#pragma unroll
					for (i32 segment = 0; segment < MAX_SEGMENTS; ++segment)
					{
						control[4 + segment] = share.request[segment];
						control[6 + segment] = share.seq[segment];
						control[8 + segment] = share.tile_lo[segment];
						control[10 + segment] = share.tile_hi[segment];
						control[12 + segment] = share.static_tiles[segment];
						control[14 + segment] = share.tiles[segment];
						control[16 + segment] = share.mode[segment];
					}
				}
			}
			ptx::NamedBarrierArrive(7, CONSUMERS + 32 * PRODUCER_WARPS);

			// the CTA's tile sequence in chunks of <= CHUNK_TILES tiles of one segment: each segment's static tiles, then its
			// pool (ALL: every pool tile; NONE: nothing; CLAIM, the last segment: chunks claimed with an atomic). Chunks
			// before the claims are deterministic: every warp computes them from the partition (no smem, no barrier, no
			// cold bookkeeping ahead of the first gathers); only the claimed chunks go through records (warp 0 claims one
			// atomic ahead and writes them two chunks ahead into a RECORD_SLOTS-slot ring)
			i32 seg_chunks[MAX_SEGMENTS]; // deterministic chunks per segment
			i32 fixed_chunks = 0;     // all deterministic chunks
#pragma unroll
			for (i32 segment = 0; segment < MAX_SEGMENTS; ++segment)
			{
				const i32 static_chunks = (share.tile_hi[segment] - share.tile_lo[segment] + CHUNK_TILES - 1) / CHUNK_TILES;
				const i32 pool_chunks = share.mode[segment] == MODE_ALL ? (share.tiles[segment] - share.static_tiles[segment] + CHUNK_TILES - 1) / CHUNK_TILES : 0;
				seg_chunks[segment] = segment < share.segments ? static_chunks + pool_chunks : 0;
				fixed_chunks += seg_chunks[segment];
			}
			const i32 claim_segment = share.segments - 1; // (mode CLAIM)
			auto fixed_chunk = [&](i32 j) -> int4
			{
				int4 entry = make_int4(-1, 0, 0, 0);
#pragma unroll
				for (i32 segment = 0; segment < MAX_SEGMENTS; ++segment)
				{
					if (entry.x < 0 && j < seg_chunks[segment])
					{
						const i32 static_chunks = (share.tile_hi[segment] - share.tile_lo[segment] + CHUNK_TILES - 1) / CHUNK_TILES;
						const i32 tile = j < static_chunks ? share.tile_lo[segment] + CHUNK_TILES * j : share.static_tiles[segment] + CHUNK_TILES * (j - static_chunks);
						const i32 limit = j < static_chunks ? share.tile_hi[segment] : share.tiles[segment];
						entry = make_int4(segment, tile, min(CHUNK_TILES, limit - tile), 0);
					}
					j -= seg_chunks[segment];
				}
				return entry;
			};
			i32 pending = 0; // lane 0: the claim in flight (chunk index of the pool)
			i32* const claim = params.counters + 32 + 32 * (claim_epoch & 1) + SelectSegment(share.request, claim_segment); // lane 0: its counter in this call
			bool claim_done = false; // a claim failed: every later record is the end
			i32 next_record = 0;        // warp 0: the next claim record
			auto put_record = [&](i32 record)
			{
				if (record >= RECORD_SLOTS)
				{
					while (!ptx::MbarTryWait(bar_rec_empty + 8 * (record % RECORD_SLOTS), ((record / RECORD_SLOTS) - 1) & 1))
					{
						__nanosleep(SPIN_NS);
					}
				}
				if (record == 0 && lane == 0)
				{
					pending = atomicAdd(claim, 1);
				}
				int4 entry = make_int4(-1, 0, 0, 0);
				if (!claim_done)
				{
					const i32 request_tiles = SelectSegment(share.tiles, claim_segment);
					const i32 tile = SelectSegment(share.static_tiles, claim_segment) + CHUNK_TILES * __shfl_sync(0xffffffffu, pending, 0);
					if (tile < request_tiles)
					{
						if (lane == 0)
						{
							pending = atomicAdd(claim, 1); // the next chunk's claim, one record ahead
						}
						entry = make_int4(claim_segment, tile, min(CHUNK_TILES, request_tiles - tile), 0);
					}
					else
					{
						claim_done = true;
					}
				}
				if (lane == 0)
				{
					*reinterpret_cast<int4*>(smem + Smem::CHUNK_RECORDS + 16 * (record % RECORD_SLOTS)) = entry;
					ptx::MbarArrive(bar_rec_full + 8 * (record % RECORD_SLOTS));
				}
			};
			auto get_record = [&](i32 record) -> int4
			{
				while (!ptx::MbarTryWait(bar_rec_full + 8 * (record % RECORD_SLOTS), (record / RECORD_SLOTS) & 1))
				{
					__nanosleep(32);
				}
				const volatile i32* words = reinterpret_cast<const volatile i32*>(smem + Smem::CHUNK_RECORDS + 16 * (record % RECORD_SLOTS));
				const int4 entry = make_int4(words[0], words[1], words[2], 0);
				__syncwarp();
				if (lane == 0)
				{
					ptx::MbarArrive(bar_rec_empty + 8 * (record % RECORD_SLOTS));
				}
				return entry;
			};
			// chunk j: deterministic, or claim record j - fixed_chunks
			auto chunk_at = [&](i32 j) -> int4
			{
				if (j < fixed_chunks)
				{
					return fixed_chunk(j);
				}
				if (producer_warp == 0)
				{
					while (next_record <= j - fixed_chunks + 1) // (records one chunk ahead of the warp's own use)
					{
						put_record(next_record++);
					}
				}
				return get_record(j - fixed_chunks);
			};
			// chunk j's tile of this warp: both parities from every warp
			auto warp_tile = [&](i32 j) -> i32
			{
				return (producer_warp + j) % ISSUE_WARPS;
			};
			// page indices of this warp's tile of a chunk: lane l holds rows l and l + 32 (cached rows only)
			auto load_indices = [&](const int4& entry, i32 j, i32(&indices)[2])
			{
				indices[0] = 0;
				indices[1] = 0;
				if (entry.x >= 0 && warp_tile(j) < entry.z)
				{
					const i32 tile_base = 64 * (entry.y + warp_tile(j));
					const i32 seq = SelectSegment(share.seq, entry.x);
					const i32* row = params.page_table + SelectSegment(share.request, entry.x) * params.max_pages + tile_base + lane;
					if (tile_base + lane < seq)
					{
						indices[0] = ptx::LoadNcUnfenced(row);
					}
					if (tile_base + lane + 32 < seq)
					{
						indices[1] = ptx::LoadNcUnfenced(row + 32);
					}
				}
			};
			int4 cur_chunk = chunk_at(0); // (a CTA without static tiles starts with its claims)
			i32 indices[2];
			load_indices(cur_chunk, 0, indices);
			// chunk 1 and its page indices in the same trip (chunk 0's issue then follows the dec directly, and chunk
			// 1's gathers follow chunk 0's without an index trip in between)
			int4 next_chunk = make_int4(-1, 0, 0, 0);
			i32 next_indices[2] = { 0, 0 };
			if (cur_chunk.x >= 0)
			{
				next_chunk = chunk_at(1);
				load_indices(next_chunk, 1, next_indices);
			}
			ptx::SetMaxNRegDec<PRODUCER_REGS>(); // (waits for these index loads, which chunk 0 needs anyway)
			const u8* const k_chunk = params.k_cache + chunk * 16;
			const u8* const v_chunk = params.v_cache + chunk * 16;
			const u32 row_base = smem_base + Smem::KV + row_offset * 128;
			const u32 dst_even = row_base + ((chunk ^ row_offset) << 4);
			const u32 dst_odd = row_base + ((chunk ^ (4 + row_offset)) << 4);
			u32* const slot_records = reinterpret_cast<u32*>(smem + Smem::SLOT_RECORDS);
#pragma unroll 1
			for (i32 j = 0;; ++j)
			{
				// the next chunk and its page indices, one chunk ahead (chunk 1: loaded before the loop)
				if (j > 0)
				{
					next_chunk = make_int4(-1, 0, 0, 0);
					next_indices[0] = 0;
					next_indices[1] = 0;
					if (cur_chunk.x >= 0)
					{
						next_chunk = chunk_at(j + 1);
						load_indices(next_chunk, j + 1, next_indices);
					}
				}
				{
					const i32 chunk_tile = warp_tile(j);
					const i32 i = CHUNK_TILES * j + chunk_tile; // sequence position
					const i32 slot = i % TILE_SLOTS;
					const i32 round = i / TILE_SLOTS;
					if (j > 0 && cur_chunk.x >= 0)
					{
						ptx::CpAsyncWait<TILE_WINDOW - 1>();
					}
					if (round > 0)
					{
						while (!ptx::MbarTryWait(bar_empty + 8 * slot, (round - 1) & 1))
						{
							__nanosleep(SPIN_NS);
						}
					}
					const bool has_tile = cur_chunk.x >= 0 && chunk_tile < cur_chunk.z;
					if (has_tile)
					{
						const i32 request_tile = cur_chunk.y + chunk_tile;
						const i32 tile_base = 64 * request_tile;
						const i32 seq = SelectSegment(share.seq, cur_chunk.x);
						const u32 slot_offset = slot * 16384;
						if (tile_base + 64 <= seq)
						{
							// (partly rolled: the first tile's issue runs from a cold instruction cache, ~13 lines fully
							// unrolled; the steady state is memory-paced). Rows 8 index_half + half_row: index register indices[index_half]
#pragma unroll
							for (i32 index_half = 0; index_half < 2; ++index_half)
							{
								const i32 index_reg = indices[index_half];
// row unroll 4: unrolling all 8 is slower from the cold instruction cache, no unrolling slower still
#pragma unroll 4
								for (i32 half_row = 0; half_row < 8; ++half_row)
								{
									const i32 row_group = 8 * index_half + half_row;
									const i32 page = __shfl_sync(0xffffffffu, index_reg, (4 * half_row + row_offset) & 31);
									const u32 dst = ((half_row & 1) ? dst_odd : dst_even) + slot_offset + row_group * 512;
									const u64 src = static_cast<u64>(static_cast<u32>(page)) * 128;
									ptx::CpAsync16(dst, k_chunk + src, 16);
									ptx::CpAsync16(dst + 8192, v_chunk + src, 16);
								}
							}
						}
						else
						{
#pragma unroll
							for (i32 row_group = 0; row_group < 16; ++row_group)
							{
								const i32 row = 4 * row_group + row_offset;
								const i32 pos = tile_base + row;
								const i32 page = __shfl_sync(0xffffffffu, indices[row_group >> 3], row & 31);
								const u32 dst = ((row_group & 1) ? dst_odd : dst_even) + slot_offset + row_group * 512;
								if (pos < seq)
								{
									const u64 src = static_cast<u64>(static_cast<u32>(page)) * 128;
									ptx::CpAsync16(dst, k_chunk + src, 16);
									ptx::CpAsync16(dst + 8192, v_chunk + src, 16);
								}
								else if (pos >= seq + 8)
								{
									ptx::CpAsync16(dst, params.k_cache, 0); // zero rows past the request
									ptx::CpAsync16(dst + 8192, params.v_cache, 0);
								}
								// rows seq .. seq + 7: the consumers copy them from the stash once the tile landed
							}
						}
						if (lane == 0)
						{
							slot_records[slot] = (static_cast<u32>(cur_chunk.x) << 28) | static_cast<u32>(request_tile);
						}
						ptx::CpAsyncMbarArrive(bar_full + 8 * slot);
						ptx::CpAsyncCommit();
					}
					else
					{
						if (lane == 0)
						{
							slot_records[slot] = cur_chunk.x >= 0 ? RECORD_SKIP : RECORD_END;
						}
						ptx::MbarArrive(bar_full + 8 * slot);
					}
					if (lane == 0)
					{
						ptx::MbarArrive(bar_full + 8 * slot); // releases the slot record
					}
				}
				if (cur_chunk.x < 0)
				{
					break;
				}
				cur_chunk = next_chunk;
				indices[0] = next_indices[0];
				indices[1] = next_indices[1];
			}
			ptx::CpAsyncWait<0>();
			return;
		}

		// consumers: entry loads, issue order = priority; no barrier behind the producers' first page-index loads (one
		// gains nothing here)
		const f32 k_scale = __ldg(params.k_scale);
		const f32 v_scale = __ldg(params.v_scale);
		const i32 epoch = __ldcg(params.counters + EPOCH);
		// request c's claim counter for the next call, which has this batch size: the host keeps one workspace per batch
		// size (the slots of a larger batch would stay stale here)
		if (thread == 0 && cta < params.batch)
		{
			params.counters[32 + 32 * ((epoch + 1) & 1) + cta] = 0;
		}
		ptx::NamedBarrierSync(7, CONSUMERS + 32 * PRODUCER_WARPS); // the producers' partition is in the control block
		CtaShare share;
		{
			const volatile i32* const control = reinterpret_cast<const volatile i32*>(smem + Smem::CONTROL);
			share.total_static = control[0];
			share.aligned = control[1] != 0;
			share.segments = control[2];
#pragma unroll
			for (i32 segment = 0; segment < MAX_SEGMENTS; ++segment)
			{
				share.request[segment] = control[4 + segment];
				share.seq[segment] = control[6 + segment];
				share.tile_lo[segment] = control[8 + segment];
				share.tile_hi[segment] = control[10 + segment];
				share.static_tiles[segment] = control[12 + segment];
				share.tiles[segment] = control[14 + segment];
				share.mode[segment] = control[16 + segment];
			}
			share.flat_start = 0;
			share.flat_end = 0;
		}
		// q rows: (k * 512 + thread) >> 3 = token j (row >> 4), q head (row & 15); part thread & 7
		uint4 q_raw[MAX_SEGMENTS][2];
#pragma unroll
		for (i32 segment = 0; segment < MAX_SEGMENTS; ++segment)
		{
#pragma unroll
			for (i32 k = 0; k < 2; ++k)
			{
				const i32 row = (k * CONSUMERS + thread) >> 3;
				q_raw[segment][k] = segment < share.segments
					? LoadQkv8(params.qkv + (share.request[segment] * 8 + (row >> 4)) * params.qkv_stride + (row & 15) * 64 + (thread & 7) * 8)
					: make_uint4(0, 0, 0, 0);
			}
		}
		// new tokens (threads < 256): kind (k / v) = thread >> 7, token (thread >> 4) & 7, head (thread >> 3) & 1, dims 8 (thread & 7)
		const i32 new_kind = (thread >> 7) & 1;
		const i32 new_token = (thread >> 4) & 7;
		const i32 new_head = (thread >> 3) & 1;
		const i32 new_part = thread & 7;
		uint4 new_raw[MAX_SEGMENTS];
		i64 new_row[MAX_SEGMENTS];
		bool new_stash[MAX_SEGMENTS];   // the segment's new rows to the stash (the CTA may process their tile)
		bool new_write[MAX_SEGMENTS]; // and to the cache (the owner of the request's last static tile: exactly one CTA)
#pragma unroll
		for (i32 segment = 0; segment < MAX_SEGMENTS; ++segment)
		{
			const i32 seg_seq = share.seq[segment];
			const bool in_static = 64 * share.tile_lo[segment] < seg_seq + 8 && 64 * share.tile_hi[segment] > seg_seq;
			new_write[segment] = segment < share.segments && thread < 256 && share.tile_hi[segment] == share.static_tiles[segment];
			new_stash[segment] = segment < share.segments && thread < 256 && (share.mode[segment] != MODE_NONE || in_static || new_write[segment]);
			new_raw[segment] = new_stash[segment]
				? LoadQkv8(params.qkv + (share.request[segment] * 8 + new_token) * params.qkv_stride + (new_kind ? QKV_V : QKV_K) + new_head * 64 + new_part * 8)
				: make_uint4(0, 0, 0, 0);
			new_row[segment] = new_write[segment] ? __ldg(params.cache_loc + share.request[segment] * 8 + new_token) : 0;
		}
		const i32 kv_head = warpgroup & 1;
		const i32 parity = warpgroup >> 1;
		const f32 scale_log2 = params.qk_scale * k_scale * LOG2_E;
		f32 acc[36];
		__half2 bias_lo = AsHalf2(CODE_BIAS_NONE);
		__half2 bias_hi = AsHalf2(CODE_BIAS_NONE);
		{
			// Q of every segment -> e4m3 [64 rows][128 B], chunk 4 h + part / 2
#pragma unroll
			for (i32 segment = 0; segment < MAX_SEGMENTS; ++segment)
			{
				if (segment < share.segments)
				{
#pragma unroll
					for (i32 k = 0; k < 2; ++k)
					{
						const i32 row = (k * CONSUMERS + thread) >> 3;
						const i32 query_head = row & 15;
						StageQE4m3(smem + Smem::Q_TILE + segment * 8192, q_raw[segment][k], row >> 4, query_head, thread & 7, [](f32*) {});
					}
				}
				if (new_stash[segment])
				{
					const uint2 packed = NewKvE4m3x8(new_raw[segment], new_kind == 0, new_kind ? v_scale : k_scale, [](f32*) {});
					if (new_write[segment])
					{
						*reinterpret_cast<uint2*>((new_kind ? params.v_cache : params.k_cache) + new_row[segment] * 128 + new_head * 64 + new_part * 8) =
							packed;
					}
					reinterpret_cast<uint2*>(smem + Smem::STASH + segment * 2048)[((new_kind * 8 + new_token) * 2 + new_head) * 8 + new_part] =
						packed;
				}
			}
			if (wg_thread < 32)
			{
				const i32 ones_row = 64 + (wg_thread >> 2);
				const i32 ones_chunk = 4 * kv_head + (wg_thread & 3);
				*reinterpret_cast<uint4*>(smem + Smem::V_TRANSPOSE + parity * 9216 + ones_row * 128 + ((ones_chunk ^ (ones_row & 7)) << 4)) =
					make_uint4(E4M3_ONES, E4M3_ONES, E4M3_ONES, E4M3_ONES);
			}
			ptx::FenceProxyAsync();
			ptx::NamedBarrierSync(5, CONSUMERS);
			ptx::SetMaxNRegInc<CONSUMER_REGS>();
		}

		const u32 want = static_cast<u32>(epoch + 1);
		i32 first_row = 0;
		i32 end_row = 0;
		u32 gate_raw[FINAL_ROWS];
		f32 final_v_scale = 0.f;
		const u64 tag = static_cast<u64>(want) << 32;
		uint2* hand_off = reinterpret_cast<uint2*>(smem + Smem::HAND_OFF) + kv_head * 1024;
		f32* hand_sums = reinterpret_cast<f32*>(smem + Smem::HAND_SUMS) + kv_head * 64;
		// segment s's partial of this warpgroup -> absolute frame -> parity 0 of the head stores the pair's sum
		auto flush = [&](i32 segment, bool has_partial)
		{
			f32 row_sum_lo = has_partial ? acc[32] : 0.f;
			f32 row_sum_hi = has_partial ? acc[34] : 0.f;
			{
				const f32 abs_lo = has_partial ? ptx::Ex2(fminf(CodeOffset(bias_lo), 126.f)) : 0.f;
				const f32 abs_hi = has_partial ? ptx::Ex2(fminf(CodeOffset(bias_hi), 126.f)) : 0.f;
#pragma unroll
				for (i32 n_tile = 0; n_tile < 8; ++n_tile)
				{
					acc[4 * n_tile] = has_partial ? acc[4 * n_tile] * abs_lo : 0.f;
					acc[4 * n_tile + 1] = has_partial ? acc[4 * n_tile + 1] * abs_lo : 0.f;
					acc[4 * n_tile + 2] = has_partial ? acc[4 * n_tile + 2] * abs_hi : 0.f;
					acc[4 * n_tile + 3] = has_partial ? acc[4 * n_tile + 3] * abs_hi : 0.f;
				}
				row_sum_lo *= abs_lo;
				row_sum_hi *= abs_hi;
			}
			if (parity == 1)
			{
				if (segment > 0)
				{
					ptx::NamedBarrierSync(11 + kv_head, 256); // parity 0 read the previous hand-off
				}
				StoreParityHandOff(hand_off, hand_sums, acc, row_sum_lo, row_sum_hi, wg_thread, 16 * wg_warp + quad, quad_lane);
				ptx::NamedBarrierArrive(9 + kv_head, 256);
			}
			else
			{
				ptx::NamedBarrierSync(9 + kv_head, 256);
				StoreTaggedOutputWords(params.output_words + (((cta * MAX_SEGMENTS + segment) * 2 + kv_head) * 64 + 16 * wg_warp + quad) * 32 + quad_lane, acc, hand_off, wg_thread, tag);
				if (quad_lane == 0)
				{
					u64* word_lo = params.row_sum_words + ((cta * MAX_SEGMENTS + segment) * 2 + kv_head) * 64 + 16 * wg_warp + quad;
					ptx::StoreRelaxed(word_lo, tag | __float_as_uint(row_sum_lo + hand_sums[16 * wg_warp + quad]));
					ptx::StoreRelaxed(word_lo + 8, tag | __float_as_uint(row_sum_hi + hand_sums[16 * wg_warp + 8 + quad]));
				}
				if (segment + 1 < share.segments)
				{
					ptx::NamedBarrierArrive(11 + kv_head, 256); // the hand-off region is free again
				}
			}
		};

		{
			// tile loop: warpgroup (head h, parity)
			const u32 v_transpose = smem_base + Smem::V_TRANSPOSE + parity * 9216;
			const u64 q_desc0 = ptx::SmemDescriptor<ptx::Swizzle::B128>(smem_base + Smem::Q_TILE + 64 * kv_head, 16, 1024);
			const u64 k_desc0 = ptx::SmemDescriptor<ptx::Swizzle::B128>(smem_base + Smem::KV + 64 * kv_head, 16, 1024);
			const u64 v_desc0 = ptx::SmemDescriptor<ptx::Swizzle::B128>(v_transpose + 64 * kv_head, 16, 1024);
			const u64 v_desc1 = v_desc0 + 2;
			u32 load_offsets[2];
			u32 store_offsets[2];
			TransposeOffsets(v_transpose, kv_head, wg_warp, lane, load_offsets, store_offsets);
			u64 q_pinned = q_desc0;
			u64 k_pinned = k_desc0;
			u64 v_pinned = v_desc0;
			asm volatile("" : "+l"(q_pinned), "+l"(k_pinned), "+l"(v_pinned));
			asm volatile("" : "+r"(load_offsets[0]), "+r"(load_offsets[1]), "+r"(store_offsets[0]), "+r"(store_offsets[1]));
			const __half2 slope = __float2half2_rn(8.f * scale_log2);
			const i32 token_lo = 2 * wg_warp;
			const i32 token_hi = 2 * wg_warp + 1;
			i32 slot = parity;
			i32 round = 0;
			i32 cur_segment = 0;       // segment of the warpgroup's partial
			bool first_tile = true; // no tile of segment cur_segment yet
			i32 seq = share.seq[0];
			u64 q_desc = q_pinned;
			const volatile u32* const slot_records = reinterpret_cast<const volatile u32*>(smem + Smem::SLOT_RECORDS);
#pragma unroll 1
			for (i32 i = parity;; i += 2)
			{
				// one warp polls the slot's mbarrier and copies the new rows in; the others park in bar.sync
				if (wg_warp == 0)
				{
					while (!ptx::MbarTryWait(smem_base + Smem::MBARRIERS + 8 * slot, round & 1))
					{
						__nanosleep(SPIN_NS);
					}
					const u32 slot_rec = slot_records[slot];
					if (slot_rec < RECORD_SKIP)
					{
						const i32 rec_segment = static_cast<i32>(slot_rec >> 28);
						const i32 rec_seq = SelectSegment(share.seq, rec_segment);
						const i32 rec_base = 64 * static_cast<i32>(slot_rec & 0x0FFFFFFFu);
						if (rec_seq < rec_base + 64 && rec_seq + 8 > rec_base)
						{
							const uint2* stash = reinterpret_cast<const uint2*>(smem + Smem::STASH + rec_segment * 2048);
#pragma unroll
							for (i32 group = 0; group < 4; ++group)
							{
								const i32 item = lane + 32 * group; // kind item >> 6, token (item >> 3) & 7, part item & 7
								const i32 kind = item >> 6;
								const i32 token = (item >> 3) & 7;
								const i32 part = item & 7;
								const i32 row = rec_seq + token - rec_base;
								if (row >= 0 && row < 64)
								{
									const i32 chunk = 4 * kv_head + (part >> 1);
									*reinterpret_cast<uint2*>(smem + Smem::KV + slot * 16384 + kind * 8192 + row * 128
										+ ((chunk ^ (row & 7)) << 4) + (part & 1) * 8) = stash[((kind * 8 + token) * 2 + kv_head) * 8 + part];
								}
							}
						}
					}
				}
				ptx::NamedBarrierSync(1 + warpgroup, 128);
				const u32 slot_rec = slot_records[slot];
				if (slot_rec == RECORD_END)
				{
					break;
				}
				if (slot_rec == RECORD_SKIP)
				{
					if (wg_thread == 0)
					{
						ptx::MbarArrive(smem_base + Smem::MBARRIERS + 8 * (TILE_SLOTS + slot));
					}
					slot += 2;
					if (slot >= TILE_SLOTS)
					{
						slot -= TILE_SLOTS;
						++round;
					}
					continue;
				}
				const i32 rec_segment = static_cast<i32>(slot_rec >> 28);
				if (rec_segment != cur_segment)
				{
					// the warpgroup's first tile of a later segment: flush the current one (in order, empty ones too)
					flush(cur_segment, !first_tile);
#pragma unroll 1
					for (++cur_segment; cur_segment < rec_segment; ++cur_segment)
					{
						flush(cur_segment, false);
					}
					first_tile = true;
					bias_lo = AsHalf2(CODE_BIAS_NONE);
					bias_hi = AsHalf2(CODE_BIAS_NONE);
					seq = SelectSegment(share.seq, cur_segment);
					q_desc = q_pinned + static_cast<u64>(cur_segment * 512);
				}
				const i32 tile_base = 64 * static_cast<i32>(slot_rec & 0x0FFFFFFFu); // the tile's first key in its request
				const u32 kv_tile = smem_base + Smem::KV + slot * 16384;
				u32 score[16];
				const u64 k_desc = k_pinned + static_cast<u64>(slot * 1024);
				TileQk(score, kv_tile, load_offsets, store_offsets, q_desc, q_desc + 2, k_desc);
				if (tile_base + 63 > seq)
				{
					// key tile_base + 8 n_tile + 2 quad_lane + {0, 1} is visible to token j iff key <= seq + j: else f16 -inf
					MaskKeysAfter(score, tile_base, quad_lane,
						[&](i32 half)
						{
							return seq + (half ? token_hi : token_lo);
						});
				}
				u32 codes[16];
				TileCodes(score, slope, bias_lo, bias_hi, acc, acc + 32, codes);
				u32 p_frag[2][4];
				CodeFragments(codes, p_frag);
				ptx::NamedBarrierSync(1 + warpgroup, 128); // every warp's V^T chunk of this tile written (and fenced)
				if (wg_thread == 0)
				{
					ptx::MbarArrive(smem_base + Smem::MBARRIERS + 8 * (TILE_SLOTS + slot)); // K read, V transposed: the slot is free
				}
				slot += 2;
				if (slot >= TILE_SLOTS)
				{
					slot -= TILE_SLOTS;
					++round;
				}
				TilePv(acc, p_frag, v_pinned, v_desc1, first_tile);
				first_tile = false;
			}
			// the finalize's inputs, loaded now (nothing of the finalize stays live through the tile loop: a value kept
			// from the prologue spilled, and its reload after the stream was a DRAM trip on the critical tail)
			{
				const i32 total_rows = params.batch * 128;
				first_row = RangeStart(cta, total_rows, grid_size);
				end_row = RangeStart(cta + 1, total_rows, grid_size);
#pragma unroll
				for (i32 k = 0; k < FINAL_ROWS; ++k)
				{
					const i32 final_row = first_row + warp + CONSUMER_WARPS * k;
					const i32 final_request = final_row >> 7;
					const i32 final_kv_head = (final_row >> 6) & 1;
					const i32 head_row = final_row & 63;
					const i32 final_token = 2 * (head_row >> 4) + ((head_row >> 3) & 1);
					const i32 final_q_head = 8 * final_kv_head + (head_row & 7);
					gate_raw[k] = final_row < end_row ? LoadQkv2(params.qkv + (final_request * 8 + final_token) * params.qkv_stride + QKV_GATE + final_q_head * 64 + 2 * lane) : 0;
				}
				final_v_scale = __ldg(params.v_scale);
			}
			flush(cur_segment, !first_tile);
			for (++cur_segment; cur_segment < share.segments; ++cur_segment)
			{
				flush(cur_segment, false);
			}
		}
		// no warp polls before this CTA's own partials are out
		ptx::NamedBarrierSync(5, CONSUMERS);
		// finalize rows R = first_row + warp + 16 k: lane L = dims 2 L, 2 L + 1 (o word L of the row). Any number of
		// partials per request: l words in groups of 32 lanes, o words PASS_CTAS per pass
#pragma unroll 1
		for (i32 k = 0; k < FINAL_ROWS; ++k)
		{
			const i32 final_row = first_row + warp + CONSUMER_WARPS * k;
			if (final_row >= end_row)
			{
				break;
			}
			const i32 final_request = final_row >> 7;
			const i32 final_kv_head = (final_row >> 6) & 1;
			const i32 head_row = final_row & 63;
			const i32* const control = reinterpret_cast<const i32*>(smem + Smem::CONTROL);
			const i32 total_static = control[0];
			const bool aligned = control[1] != 0;
			const i32 req_start = control[32 + final_request];
			const i32 req_end = control[64 + final_request];
			// the request's partials: flat partition: the CTAs owning its static tiles (first_cta's in its segment 1 iff first_cta's
			// range starts in an earlier request); request-aligned: its CTA group [req_start, req_end), segment 0 each
			const i32 first_cta = aligned ? req_start : TileOwner(req_start, total_static, grid_size);
			const i32 contributors = aligned ? req_end - req_start : TileOwner(req_end - 1, total_static, grid_size) - first_cta + 1;
			const i32 first_segment = (!aligned && RangeStart(first_cta, total_static, grid_size) < req_start) ? 1 : 0;
			auto word_index = [&](i32 contributor) -> i32
			{
				return (((first_cta + contributor) * MAX_SEGMENTS + (contributor == 0 ? first_segment : 0)) * 2 + final_kv_head) * 64 + head_row;
			};
			f32 row_sum = 0.f;
#pragma unroll 1
			for (i32 lane_group = 0; lane_group < contributors; lane_group += 32)
			{
				const bool row_sum_lane = lane_group + lane < contributors;
				const u64 row_sum_word = WaitTaggedRowSum(row_sum_lane, want, SUM_POLL_NS,
					[&]()
					{
						return ptx::LoadRelaxed(params.row_sum_words + word_index(lane_group + lane));
					});
				row_sum += row_sum_lane ? __uint_as_float(static_cast<u32>(row_sum_word)) : 0.f;
			}
			f32 out_even = 0.f;
			f32 out_odd = 0.f;
#pragma unroll 1
			for (i32 pass_base = 0; pass_base < contributors; pass_base += PASS_CTAS)
			{
				u64 words[PASS_CTAS];
#pragma unroll
				for (i32 contributor = 0; contributor < PASS_CTAS; ++contributor)
				{
					words[contributor] = pass_base + contributor < contributors ? ptx::LoadRelaxed(params.output_words + word_index(pass_base + contributor) * 32 + lane) : tag;
				}
				// (an l word can land before its CTA's o words: stale ones reloaded with a back-off)
				WaitTaggedWords(words, want,
					[&](i32 contributor)
					{
						return ptx::LoadRelaxed(params.output_words + word_index(pass_base + contributor) * 32 + lane);
					});
#pragma unroll
				for (i32 contributor = 0; contributor < PASS_CTAS; ++contributor)
				{
					const u32 word = static_cast<u32>(words[contributor]);
					out_even += pass_base + contributor < contributors ? __uint_as_float(word << 16) : 0.f;
					out_odd += pass_base + contributor < contributors ? __uint_as_float(word & 0xFFFF0000u) : 0.f;
				}
			}
#pragma unroll
			for (i32 offset = 1; offset < 32; offset <<= 1)
			{
				row_sum += __shfl_xor_sync(0xffffffffu, row_sum, offset);
			}
			const i32 final_token = 2 * (head_row >> 4) + ((head_row >> 3) & 1);
			const i32 final_q_head = 8 * final_kv_head + (head_row & 7);
			const u32 gate = k == 0 ? gate_raw[0] : gate_raw[FINAL_ROWS - 1];
			*reinterpret_cast<u32*>(params.out + (final_request * 8 + final_token) * 1024 + final_q_head * 64 + 2 * lane) =
				GatedRmsNorm2(out_even, out_odd, __fdividef(final_v_scale, row_sum), gate);
		}
		if (cta == 0 && warp == 0)
		{
			// every CTA's segment-0 partial tagged: every CTA read this epoch; the next call may bump it. No bound: a CTA
			// that never writes its word hangs the call here.
#pragma unroll 1
			for (i32 scan_cta = lane; scan_cta < grid_size; scan_cta += 32)
			{
				while (static_cast<u32>(ptx::LoadRelaxed(params.row_sum_words + scan_cta * MAX_SEGMENTS * 2 * 64) >> 32) != want)
				{
					__nanosleep(SUM_POLL_NS);
				}
			}
			__syncwarp();
			if (lane == 0)
			{
				params.counters[EPOCH] = epoch + 1;
			}
		}
	}
}

// batched_verify_sliding_attention.cuh
// Batched sliding verify: batch B = 128 / SPLITS, q_len 8, sliding window 2048 (RoPE), page 1, 16 q / 2 KV heads, head
// dim 64, FP8 cache, bf16 qkv: the single-request full verify design on a window instead of a whole context. Batch 16
// is BatchedVerifySlidingKernel<8, 4>, batch 32 BatchedVerifySlidingKernel<4, 8>.
// Terms: attention_common.cuh, code_space_verify_steps.cuh.
//
// One wave, at most one CTA per SM, cooperative (G = B x SPLITS = 128 CTAs on 128 SMs or more, every CTA resident), 4 consumer warpgroups + 1 producer warpgroup.
// Keys: the cached slots [seq - 2048, seq - 1] as 32 tiles of 64, oldest first: split s of a request owns tiles s TILES ..
// s TILES + TILES - 1, every split the same count. Slot seq - 2048 is outside every token's window (masked); positions
// below 0 are zero-filled and masked. The 8 new keys are a 33rd tile of split SPLITS - 1 (rows 0..7, the rest zero and masked),
// which needs no gather: it runs first, before the first cached tile lands, so it adds no step to the split's chain.
//   * producers: seq, mbarrier init under its trip, then 2 tiles' page indices per coalesced load per lane into registers,
//     K / V gathers (8 lanes per row, cp.async 16 B) in a window of TILE_WINDOW tiles, one noinc arrive per thread and tile;
//   * consumers: entry loads behind the producers' index loads, RoPE table, Q (both heads) rmsnorm + RoPE -> e4m3, the
//     new K / V rows on the owner split, ones rows; setmaxnreg.inc just before the loop;
//   * tile loop per consumer warpgroup: (KV head h = w & 1, tile parity w >> 1): one warp polls the tile's mbarrier with a
//     back-off, the others park in bar.sync, V -> V^T, FP8 QK wgmma, mask only on the oldest and the new tile, code-space
//     P, FP8 PV m64n72k32 x 2 with ones rows (row sums);
//   * merge: absolute-frame partials: parity 1 hands its O (bf16) and l to parity 0 of the head, parity 0 stores self-tagged
//     64-bit words {epoch + 1 | bf16x2} [c][head][row][32] and {epoch + 1 | f32 l}. Consumer warp w of split s finalizes
//     rows s 128 / SPLITS + w + 16 k of its request: polls the l words of the request's SPLITS splits, reads their o words once,
//     gated rmsnorm, store. Split 0 bumps the request's epoch, having seen every split's tag.
// Named barriers: 1 + w consumer warpgroup w; 5 all consumers; 6 producers; 7 all threads (mbarriers ready); 8 all
// threads (consumers' entry loads behind the producers' index loads); 9 + h the hand-off of head h, parity 1 to parity 0.
// Invariants: the grid resident (one wave, host-checked SM count); the epoch per request, so one workspace per
// batch; the new tile's other V rows zero and its other K rows masked; no non-wgmma definition of the wgmma accumulators.

namespace attention::batched_verify_sliding
{
	constexpr i32 CONSUMERS = 512; // 4 warpgroups
	constexpr i32 PRODUCER_WARPS = 4;
	constexpr i32 THREADS = CONSUMERS + 32 * PRODUCER_WARPS;
	constexpr i32 CONSUMER_WARPS = CONSUMERS / 32; // 16
	constexpr i32 WINDOW_KEYS = 2048;
	constexpr i32 GRID = 128;      // B x SPLITS
	constexpr i32 SUM_POLL_NS = 64;   // back-off of the l-word poll
	constexpr i32 SPIN_NS = 64;    // the tile-wait polling warp sleeps this long between probes
	constexpr i32 PRODUCER_REGS = 32;      // setmaxnreg: producer warpgroup (exits after issuing)
	constexpr i32 CONSUMER_REGS = 112;     // consumer warpgroups: 128 x (96 - 32) freed >= 512 x (112 - 96)
	constexpr i32 TILE_WINDOW = 3;      // tiles each producer thread keeps in flight
	constexpr i32 TRACE_LANES = 5; // lane count of the empty trace field

	template<i32 TILES>
	struct Smem
	{
		static constexpr i32 KV = 0;                  // slot i: K [64][128 B] at 16384 i, V at + 8192; slot TILES: the new keys
		static constexpr i32 Q_TILE = (TILES + 1) * 16384; // e4m3 Q [64 rows][128 B]: row 16 (j >> 1) + 8 (j & 1) + g, chunk 4 h + ..
		static constexpr i32 V_TRANSPOSE = Q_TILE + 8192;           // e4m3 V^T [2 parities][72 rows][128 B: head 0 keys | head 1 keys]
		static constexpr i32 MBARRIERS = V_TRANSPOSE + 2 * 9216;     // TILES "full" tile mbarriers
		static constexpr i32 ROPE_TABLE = MBARRIERS + 256;        // RoPE (cos, sin) [8 positions][32 pairs]
		static constexpr i32 HAND_OFF = ROPE_TABLE + 2048;      // parity hand-off O [2 heads][8 n][128 threads] bf16x4
		static constexpr i32 HAND_SUMS = HAND_OFF + 2 * 8 * 128 * 8; // hand-off l [2 heads][64 rows] f32
		static constexpr i32 TOTAL = HAND_SUMS + 512;
		static constexpr i32 ALLOC = TOTAL + 1024;
		static_assert(TILES * 8 <= 256, "mbarriers");
	};

	struct Params
	{
		const i32* page_table;
		const i32* seq_lens;
		u8* k_cache;
		u8* v_cache;
		i32 max_pages;
		i32 qkv_stride;
		const __nv_bfloat16* qkv;
		const i64* cache_loc;
		const f32* k_scale;
		const f32* v_scale;
		const f32* inv_freq;
		__nv_bfloat16* out;
		u64* output_words; // [GRID][2 heads][64 rows][32] tagged bf16x2 words
		u64* row_sum_words; // [GRID][2 heads][64 rows] tagged f32 l words
		i32* counters;  // [32]: request epochs
		okc::TraceHandle<TRACE_LANES> trace;
		f32 qk_scale; // sm_scale * qk_scale_factor
	};

	template<i32 SPLITS, i32 TILES>
	__global__ __launch_bounds__(THREADS, 1) void BatchedVerifySlidingKernel(const Params params)
	{
		static_assert(SPLITS * TILES == 32 && (SPLITS & (SPLITS - 1)) == 0 && (TILES & 1) == 0, "32 cached tiles, in pairs");
		constexpr i32 FINAL_ROWS = (128 / SPLITS) / CONSUMER_WARPS; // finalize rows per consumer warp
		using Layout = Smem<TILES>;
		extern __shared__ u8 smem_raw[];
		u8* smem = smem_raw + PadTo1024(ptx::SharedAddress(smem_raw));
		const u32 smem_base = ptx::SharedAddress(smem);
		const i32 thread = threadIdx.x;
		const i32 lane = thread & 31;
		// warp / warpgroup indices broadcast from lane 0: ptxas sees them warp-uniform,
		// which it needs to give the setmaxnreg.inc region its own register budget
		const i32 warp = __shfl_sync(0xffffffffu, thread >> 5, 0);
		const bool producer = warp >= CONSUMER_WARPS;
		const i32 warpgroup = warp >> 2; // consumer warpgroup (4 for the producer warps)
		const i32 wg_warp = warp & 3;
		const i32 wg_thread = thread & 127;
		const i32 quad = lane >> 2;
		const i32 quad_lane = lane & 3;
		const i32 cta = blockIdx.x;
		const i32 request = cta / SPLITS;
		const i32 split = cta & (SPLITS - 1);

		if (producer)
		{
			const i32 producer_warp = warp - CONSUMER_WARPS;   // producer warp: rows 16 producer_warp .. 16 producer_warp + 15 of every tile
			const i32 producer_thread = thread - CONSUMERS; // 0 .. 127
			const i32 chunk = lane & 7;
			const i32 seq = __ldg(params.seq_lens + request);
			// everything that needs no data first: it runs under the seq_lens trip
			if (producer_thread < TILES)
			{
				ptx::MbarInit(smem_base + Layout::MBARRIERS + 8 * producer_thread, 32 * PRODUCER_WARPS); // one noinc arrive per producer thread
			}
			ptx::FenceMbarrierInit();
			ptx::NamedBarrierSync(6, 32 * PRODUCER_WARPS);
			ptx::NamedBarrierArrive(7, THREADS); // consumers wait on the mbarriers after bar 7
			// the warp's indices in TILES / 2 coalesced loads: v[k] of lane l = row 16 producer_warp + (l & 15) of tile 2 k + (l >> 4)
			const i32 first = seq - WINDOW_KEYS + 64 * TILES * split; // the CTA's first key
			const i32* const page_row = params.page_table + request * params.max_pages;
			const i32 lane_offset = 16 * producer_warp + (lane & 15) + 64 * (lane >> 4);
			i32 index_regs[TILES / 2];
#pragma unroll
			for (i32 k = 0; k < TILES / 2; ++k)
			{
				const i32 pos = first + 128 * k + lane_offset;
				index_regs[k] = pos >= 0 ? ptx::LoadNcUnfenced(page_row + pos) : 0;
			}
			ptx::NamedBarrierArrive(8, THREADS); // consumers' entry loads queue behind these
			// (the dec waits for the warp's loads in flight, which the first gather needs anyway)
			ptx::SetMaxNRegDec<PRODUCER_REGS>();
			const u8* const k_cache = params.k_cache;
			const u8* const v_cache = params.v_cache;
			const u8* const k_chunk = k_cache + chunk * 16;
			const u8* const v_chunk = v_cache + chunk * 16;
			const u32 row_base = smem_base + Layout::KV + (16 * producer_warp + (lane >> 3)) * 128;
			const u32 row_dst_even = row_base + ((chunk ^ (lane >> 3)) << 4);
			const u32 row_dst_odd = row_base + ((chunk ^ (4 + (lane >> 3))) << 4);
#pragma unroll
			for (i32 i = 0; i < TILES; ++i)
			{
				if (i >= TILE_WINDOW)
				{
					ptx::CpAsyncWait<TILE_WINDOW - 1>();
				}
				const i32 index_reg = index_regs[i >> 1];
				const i32 half = i & 1;
				if (first + 64 * i >= 0)
				{
#pragma unroll
					for (i32 row_group = 0; row_group < 4; ++row_group)
					{
						const i32 page = __shfl_sync(0xffffffffu, index_reg, 16 * half + 4 * row_group + (lane >> 3));
						const u32 dst = ((row_group & 1) ? row_dst_odd : row_dst_even) + i * 16384 + row_group * 512;
						const u64 src = static_cast<u64>(static_cast<u32>(page)) * 128;
						ptx::CpAsync16(dst, k_chunk + src, 16);
						ptx::CpAsync16(dst + 8192, v_chunk + src, 16);
					}
				}
				else
				{
					// a context shorter than the window: positions below 0 are zero (masked; no NaN reaches PV)
#pragma unroll
					for (i32 row_group = 0; row_group < 4; ++row_group)
					{
						const i32 row = 16 * producer_warp + 4 * row_group + (lane >> 3);
						const i32 page = __shfl_sync(0xffffffffu, index_reg, 16 * half + 4 * row_group + (lane >> 3));
						const u32 dst = smem_base + Layout::KV + i * 16384 + row * 128 + ((chunk ^ (row & 7)) << 4);
						const u64 src = static_cast<u64>(static_cast<u32>(page)) * 128 + chunk * 16;
						const i32 bytes = first + 64 * i + row >= 0 ? 16 : 0;
						ptx::CpAsync16(dst, k_cache + src, bytes);
						ptx::CpAsync16(dst + 8192, v_cache + src, bytes);
					}
				}
				ptx::CpAsyncMbarArrive(smem_base + Layout::MBARRIERS + 8 * i);
				ptx::CpAsyncCommit();
			}
			ptx::CpAsyncWait<0>();
			return;
		}

		// consumer entry loads (producers skip them), issue order = priority
		ptx::NamedBarrierSync(8, THREADS);
		const __nv_bfloat16* const qkv_block = params.qkv + request * 8 * params.qkv_stride;
		const f32 k_scale = __ldg(params.k_scale);
		const f32 v_scale = __ldg(params.v_scale);
		uint4 q_raw[2];
#pragma unroll
		for (i32 k = 0; k < 2; ++k)
		{
			const i32 row = (k * CONSUMERS + thread) >> 3; // token j = row >> 4, q head = row & 15
			q_raw[k] = LoadQkv8(qkv_block + (row >> 4) * params.qkv_stride + (row & 15) * 64 + (thread & 7) * 8);
		}
		const f32 inv_freq = thread < 256 ? __ldg(params.inv_freq + lane) : 0.f;
		// new tokens (threads < 256 of the owner split): kind (k / v) = thread >> 7, token (thread >> 4) & 7, head (thread >> 3) & 1
		const bool owner = split == SPLITS - 1;
		const i32 new_kind = (thread >> 7) & 1;
		const i32 new_token = (thread >> 4) & 7;
		const i32 new_head = (thread >> 3) & 1;
		const i32 new_part = thread & 7;
		const bool new_thread = owner && thread < 256;
		const uint4 new_raw = new_thread ? LoadQkv8(qkv_block + new_token * params.qkv_stride + (new_kind ? QKV_V : QKV_K) + new_head * 64 + new_part * 8)
									 : make_uint4(0, 0, 0, 0);
		const i64 new_row = new_thread ? __ldg(params.cache_loc + request * 8 + new_token) : 0;
		const i32 seq = __ldg(params.seq_lens + request);
		const i32 epoch = __ldcg(params.counters + request);

		// consumer-only state
		const i32 kv_head = warpgroup & 1;
		const i32 parity = warpgroup >> 1;
		const f32 scale_log2 = params.qk_scale * k_scale * LOG2_E;
		const i32 first = seq - WINDOW_KEYS + 64 * TILES * split; // the CTA's first cached key
		f32 acc[36];         // 32 output registers + the ones-row sums: defined by the first PV (scale-d 0), never zero-stored
						   // (a non-wgmma definition outside the pipeline stage serializes every wgmma: ptxas C7515)
		__half2 bias_lo = AsHalf2(CODE_BIAS_NONE); // code biases of rows g, g + 8
		__half2 bias_hi = AsHalf2(CODE_BIAS_NONE);
		{
			float2* const rope_table = reinterpret_cast<float2*>(smem + Layout::ROPE_TABLE);
			if (thread < 256)
			{
				rope_table[thread] = RopeCosSin(static_cast<f32>(seq + (thread >> 5)), inv_freq);
			}
			ptx::NamedBarrierSync(5, CONSUMERS);
			// Q (both heads) -> e4m3 [64 rows][128 B], chunk 4 h + part / 2
#pragma unroll
			for (i32 k = 0; k < 2; ++k)
			{
				const i32 row = (k * CONSUMERS + thread) >> 3;
				const i32 part = thread & 7;
				const i32 j = row >> 4;
				const i32 query_head = row & 15;
				StageQE4m3(smem + Layout::Q_TILE, q_raw[k], j, query_head, part,
					[&](f32* rope_dims)
					{
						RopeFromTable(rope_dims, rope_table + j * 32 + 4 * part);
					});
			}
			if (owner)
			{
				// the 8 new tokens: the cache rows and rows 0..7 of the new tile; its other V rows zero (their P is 0, a
				// NaN pattern left in shared memory would still reach PV), its other K rows are masked out of S
				u8* const new_tile = smem + Layout::KV + TILES * 16384;
				if (thread < 256)
				{
					const uint2 packed = NewKvE4m3x8(new_raw, new_kind == 0, new_kind ? v_scale : k_scale,
						[&](f32* rope_dims)
						{
							RopeFromTable(rope_dims, rope_table + new_token * 32 + 4 * new_part);
						});
					StoreNewKv(packed, new_kind ? params.v_cache : params.k_cache, new_row, new_head, new_part, new_tile + new_kind * 8192, new_token);
				}
				if (thread < 448)
				{
					const i32 zero_row = 8 + (thread >> 3);
					*reinterpret_cast<uint4*>(new_tile + 8192 + zero_row * 128 + (((thread & 7) ^ (zero_row & 7)) << 4)) = make_uint4(0, 0, 0, 0);
				}
			}
			// this head's half of the ones rows 64..71 of this parity's V^T (e4m3 1.0)
			if (wg_thread < 32)
			{
				const i32 ones_row = 64 + (wg_thread >> 2);
				const i32 ones_chunk = 4 * kv_head + (wg_thread & 3);
				*reinterpret_cast<uint4*>(smem + Layout::V_TRANSPOSE + parity * 9216 + ones_row * 128 + ((ones_chunk ^ (ones_row & 7)) << 4)) =
					make_uint4(E4M3_ONES, E4M3_ONES, E4M3_ONES, E4M3_ONES);
			}
			ptx::FenceProxyAsync();
			ptx::NamedBarrierSync(5, CONSUMERS); // Q, new rows, ones rows written (the producer is still issuing)
			ptx::NamedBarrierSync(7, THREADS);   // the producers initialized the tile mbarriers
			// grow only now: the producers' dec waits for their index loads to land
			ptx::SetMaxNRegInc<CONSUMER_REGS>();

			// tile loop: warpgroup = (head h, parity); sequence position i: the owner's position 0 is the new tile
			// (slot TILES), position 1 + k its cached tile k; another split's position k is its cached tile k
			const u32 v_transpose = smem_base + Layout::V_TRANSPOSE + parity * 9216; // [72 rows][128 B: head 0 | head 1 keys]
			const u64 q_desc0 = ptx::SmemDescriptor<ptx::Swizzle::B128>(smem_base + Layout::Q_TILE + 64 * kv_head, 16, 1024);
			const u64 q_desc1 = q_desc0 + 2;
			const u64 k_desc0 = ptx::SmemDescriptor<ptx::Swizzle::B128>(smem_base + Layout::KV + 64 * kv_head, 16, 1024);
			const u64 v_desc0 = ptx::SmemDescriptor<ptx::Swizzle::B128>(v_transpose + 64 * kv_head, 16, 1024);
			const u64 v_desc1 = v_desc0 + 2;
			u32 load_offsets[2];
			u32 store_offsets[2];
			TransposeOffsets(v_transpose, kv_head, wg_warp, lane, load_offsets, store_offsets);
			// keep the loop invariants in registers (ptxas otherwise rematerializes them per tile)
			asm volatile("" : "+r"(load_offsets[0]), "+r"(load_offsets[1]), "+r"(store_offsets[0]), "+r"(store_offsets[1]));
			const __half2 slope = __float2half2_rn(8.f * scale_log2);
			const i32 token_lo = 2 * wg_warp; // tokens of accumulator rows g (score[2 n_tile]) and g + 8 (score[2 n_tile + 1])
			const i32 token_hi = 2 * wg_warp + 1;
			const i32 new_tiles = owner ? 1 : 0;
			const i32 tile_count = TILES + new_tiles;
			// masks only where some token sees part of the tile: the oldest cached tile (or a window reaching below 0) and
			// the new tile
			const i32 interior_lo = max(0, seq + 7 - WINDOW_KEYS + 1);
			// A warpgroup's first tile is its first holding keys: at short contexts its earlier cached tiles are all below
			// position 0, masked, and leave o zero, so a later overwrite loses nothing. The new tile always holds keys.
			const i32 keyed = ((-first) >> 6) + new_tiles; // the first i whose cached tile reaches position 0
			const i32 first_keyed = (new_tiles != 0 && parity == 0) ? 0 : max(parity, keyed + ((keyed ^ parity) & 1));
#pragma unroll 1
			for (i32 i = parity; i < tile_count; i += 2)
			{
				const bool is_new = new_tiles != 0 && i == 0;
				const i32 slot = is_new ? TILES : i - new_tiles;
				// one warp of the warpgroup polls the tile's mbarrier; the other three park in the hardware barrier
				if (wg_warp == 0 && !is_new)
				{
					while (!ptx::MbarTryWait(smem_base + Layout::MBARRIERS + 8 * slot, 0))
					{
						__nanosleep(SPIN_NS);
					}
				}
				ptx::NamedBarrierSync(1 + warpgroup, 128);
				const u32 kv_tile = smem_base + Layout::KV + slot * 16384;
				const i32 tile_base = is_new ? seq : first + 64 * slot;
				u32 score[16]; // overwritten by the first k-step (no zero stores: ptxas C7515)
				const u64 k_desc = k_desc0 + static_cast<u64>(slot * 1024);
				TileQk(score, kv_tile, load_offsets, store_offsets, q_desc0, q_desc1, k_desc);
				if (tile_base < interior_lo || tile_base + 63 >= seq)
				{
					// key tile_base + 8 n_tile + 2 quad_lane + {0, 1} is visible to token j iff seq + j - 2047 <= key <= seq + j, key >= 0
					MaskKeysOutside(score, tile_base, quad_lane, token_lo,
						[&](i32 j)
						{
							return make_int2(max(0, seq + j - WINDOW_KEYS + 1), seq + j);
						});
				}
				u32 codes[16];
				const bool first_tile = i <= first_keyed;
				TileCodes(score, slope, bias_lo, bias_hi, acc, acc + 32, codes);
				u32 p_frag[2][4];
				CodeFragments(codes, p_frag);
				ptx::NamedBarrierSync(1 + warpgroup, 128); // every warp's V^T chunk of this tile written (and fenced)
				TilePv(acc, p_frag, v_desc0, v_desc1, first_tile);
			}
		}

		// finalize rows of this warp: their gate words in flight behind the partial
		const i32 first_row = (128 / SPLITS) * split + warp;
		u32 gate_raw[FINAL_ROWS];
#pragma unroll
		for (i32 k = 0; k < FINAL_ROWS; ++k)
		{
			const i32 final_row = first_row + CONSUMER_WARPS * k;
			const i32 head_row = final_row & 63;
			const i32 final_token = 2 * (head_row >> 4) + ((head_row >> 3) & 1);
			const i32 final_q_head = 8 * (final_row >> 6) + (head_row & 7);
			gate_raw[k] = LoadQkv2(qkv_block + final_token * params.qkv_stride + QKV_GATE + final_q_head * 64 + 2 * lane);
		}

		// absolute frame (l = the ones-row sums); parity 1 hands its partial to parity 0 (KV is free)
		f32 row_sum_lo = acc[32];
		f32 row_sum_hi = acc[34];
		ToAbsoluteFrame(acc, row_sum_lo, row_sum_hi, bias_lo, bias_hi);
		uint2* hand_off = reinterpret_cast<uint2*>(smem + Layout::HAND_OFF) + kv_head * 1024; // [h][8 n][128 threads] bf16x4
		f32* hand_sums = reinterpret_cast<f32*>(smem + Layout::HAND_SUMS) + kv_head * 64;
		const u32 want = static_cast<u32>(epoch + 1);
		if (parity == 1)
		{
			StoreParityHandOff(hand_off, hand_sums, acc, row_sum_lo, row_sum_hi, wg_thread, 16 * wg_warp + quad, quad_lane);
			ptx::NamedBarrierArrive(9 + kv_head, 256);
		}
		if (parity == 0)
		{
			ptx::NamedBarrierSync(9 + kv_head, 256);
			const u64 tag = static_cast<u64>(want) << 32;
			// row-contiguous words, plain 8-B stores: word 4n + quad_lane of rows g and g + 8
			StoreTaggedOutputWords(params.output_words + ((cta * 2 + kv_head) * 64 + 16 * wg_warp + quad) * 32 + quad_lane, acc, hand_off, wg_thread, tag);
			if (quad_lane == 0)
			{
				u64* word_lo = params.row_sum_words + (cta * 2 + kv_head) * 64 + 16 * wg_warp + quad;
				ptx::StoreRelaxed(word_lo, tag | __float_as_uint(row_sum_lo + hand_sums[16 * wg_warp + quad]));
				ptx::StoreRelaxed(word_lo + 8, tag | __float_as_uint(row_sum_hi + hand_sums[16 * wg_warp + 8 + quad]));
			}
		}
		// no warp polls before this CTA's own partial is out: every row needs this CTA's split anyway, and early polls
		// from sibling warps fill the SM's outstanding-request slots that the partial's stores queue behind
		ptx::NamedBarrierSync(5, CONSUMERS);

		// finalize: lane L = dims 2 L, 2 L + 1 (word L of the row)
		const u64 tag = static_cast<u64>(want) << 32;
#pragma unroll 1
		for (i32 k = 0; k < FINAL_ROWS; ++k)
		{
			const i32 final_row = first_row + CONSUMER_WARPS * k;
			const i32 final_kv_head = final_row >> 6;
			const i32 head_row = final_row & 63;
			const auto word_index = [&](i32 src_split) -> i32
			{
				return (((request * SPLITS + src_split) * 2 + final_kv_head) * 64 + head_row);
			};
			const bool row_sum_lane = lane < SPLITS;
			const u64 row_sum_word = WaitTaggedRowSum(row_sum_lane, want, SUM_POLL_NS,
				[&]()
				{
					return ptx::LoadRelaxed(params.row_sum_words + word_index(lane));
				});
			u64 words[SPLITS];
#pragma unroll
			for (i32 src_split = 0; src_split < SPLITS; ++src_split)
			{
				words[src_split] = ptx::LoadRelaxed(params.output_words + word_index(src_split) * 32 + lane);
			}
			// (an l word can land before its CTA's o words: stale ones reloaded with a back-off)
			WaitTaggedWords(words, want,
				[&](i32 src_split)
				{
					return ptx::LoadRelaxed(params.output_words + word_index(src_split) * 32 + lane);
				});
			f32 out_even = 0.f;
			f32 out_odd = 0.f;
#pragma unroll
			for (i32 src_split = 0; src_split < SPLITS; ++src_split)
			{
				const u32 word = static_cast<u32>(words[src_split]);
				out_even += __uint_as_float(word << 16);
				out_odd += __uint_as_float(word & 0xFFFF0000u);
			}
			f32 row_sum = row_sum_lane ? __uint_as_float(static_cast<u32>(row_sum_word)) : 0.f;
#pragma unroll
			for (i32 offset = 1; offset < 32; offset <<= 1)
			{
				row_sum += __shfl_xor_sync(0xffffffffu, row_sum, offset);
			}
			const i32 final_token = 2 * (head_row >> 4) + ((head_row >> 3) & 1);
			const i32 final_q_head = 8 * final_kv_head + (head_row & 7);
			*reinterpret_cast<u32*>(params.out + (request * 8 + final_token) * 1024 + final_q_head * 64 + 2 * lane) =
				GatedRmsNorm2(out_even, out_odd, __fdividef(v_scale, row_sum), gate_raw[k]);
		}
		if (split == 0 && thread == 0)
		{
			params.counters[request] = epoch + 1; // this warp saw every split's tag: every CTA of the request read the epoch
		}
	}
}

// self_gather_verify_full_binding.cu
// Torch bindings of the self-gather kernels, bf16 qkv: DecodeAttentionKernel (decode 1 full and decode 16 sliding,
// plan variants 282 / 201), SlidingVerifyAttentionKernel (verify sliding below batch 16), and the one-wave verify
// kernels (at most one CTA per SM, cooperative): single-request full verify, batched full verify (the same design over many
// requests) and batched sliding verify (on a window).

namespace
{
	// SMs of the current device (queried once).
	i32 SmCount()
	{
		static i32 sm_count = -1;
		if (sm_count < 0)
		{
			i32 device = 0;
			OKC_CUDA_CHECK(cudaGetDevice(&device));
			OKC_CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device));
		}
		return sm_count;
	}

	// Every CTA of a one-wave kernel resident, at most one per SM; its finalizers poll the others' tagged partials.
	okc::LaunchSpec OneWaveSpec(u32 grid, i32 threads, u64 shared_bytes)
	{
		return okc::LaunchSpec{
			dim3(grid), dim3(threads), shared_bytes, at::cuda::getCurrentCUDAStream(), false, { 1, 1, 1 },
				 true
		};
	}

	// SM counts the one-wave kernels are sized for (finalize words per warp).
	bool OneWaveFits(i32 sm_count)
	{
		return sm_count >= 128 && sm_count <= 136;
	}

	// Every one-wave parameter but batched full verify's batch and batched sliding verify's inv_freq.
	template<class Params>
	Params OneWaveParams(const torch::Tensor& qkv, const torch::Tensor& seq_lens, const torch::Tensor& cache_loc,
		const torch::Tensor& k_cache, const torch::Tensor& v_cache, const torch::Tensor& page_table, const torch::Tensor& k_scale,
		const torch::Tensor& v_scale, const torch::Tensor& out, const torch::Tensor& output_words, const torch::Tensor& row_sum_words,
		const torch::Tensor& counters, f64 qk_scale)
	{
		Params params{};
		attention::SetCallTensors(params, qkv, seq_lens, cache_loc, k_cache, v_cache, page_table, k_scale, v_scale, out);
		params.qkv_stride = static_cast<i32>(qkv.size(-1));
		params.output_words = reinterpret_cast<u64*>(output_words.data_ptr());
		params.row_sum_words = reinterpret_cast<u64*>(row_sum_words.data_ptr());
		params.counters = counters.data_ptr<i32>();
		params.qk_scale = static_cast<f32>(qk_scale);
		return params;
	}
}

// Decode plans (_SELF_GATHER_PLANS in the Python host): 201 = decode 16 sliding (2 tiles per CTA, RoPE, index barrier),
// 282 = decode 1 full (5 tiles through a 3-slot ring, speculative length, evict_first gathers, 2 workspace copies).
void decode_attention_run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache,
	torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out,
	torch::Tensor workspace, torch::Tensor partials, torch::Tensor counters, int64_t splits, int64_t window, double qk_scale, int64_t variant)
{
	using attention::self_gather::LaunchDecode;
	attention::self_gather::DecodeParams params = attention::self_gather::MakeParams<attention::self_gather::DecodeParams>(
		qkv, seq_lens, cache_loc, k_cache, v_cache, page_table, k_scale, v_scale, inv_freq, out, workspace, partials, counters, qk_scale);
	params.splits = static_cast<i32>(splits);
	params.window = static_cast<i32>(window);
	switch (variant)
	{
	case 201:
		LaunchDecode<attention::self_gather::Decode16SlidingConfig>(params);
		break;
	case 282:
		LaunchDecode<attention::self_gather::Decode1FullConfig>(params);
		break;
	default:
		OKC_FATAL("decode_attention_run: unknown variant {}", variant);
	}
}

void sliding_verify_attention_run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache,
	torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out,
	torch::Tensor workspace, torch::Tensor partials, torch::Tensor counters, double qk_scale)
{
	namespace verify = attention::self_gather::verify;
	constexpr void (*kernel)(verify::VerifyParams) = verify::SlidingVerifyAttentionKernel;
	constexpr i32 SHARED_BYTES = verify::VerifySmem::ALLOC;
	verify::VerifyParams params = attention::self_gather::MakeParams<verify::VerifyParams>(
		qkv, seq_lens, cache_loc, k_cache, v_cache, page_table, k_scale, v_scale, inv_freq, out, workspace, partials, counters, qk_scale);
	// the merge waits for every split: cooperative, the whole grid resident (at most 16 x 8 = 128 CTAs of ~107 KB)
	OKC_CUDA_CHECK(okc::Launch<kernel>(OneWaveSpec(params.batch * verify::VERIFY_SPLITS, verify::VERIFY_THREADS, SHARED_BYTES), params));
}

// Single-request full verify (batch 1, q_len 8, full, page 1): one CTA per SM, cooperative (every CTA resident: its finalizers poll the
// others' tagged partials). output_words: tagged o words [G][2][64][32] u64, row_sum_words: tagged l words [G][2][64] u64, counters: [64] i32
// (counters[0] = epoch); all zero at creation, persistent across calls. Returns false when the call does not fit the kernel
// (tile count per CTA), so the host can fall back.
bool single_request_verify_full_run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache,
	torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor out, torch::Tensor output_words, torch::Tensor row_sum_words,
	torch::Tensor counters, double qk_scale)
{
	namespace single_request_verify_full = attention::single_request_verify_full;
	const i32 sm_count = SmCount();
	const i32 total_tiles = (static_cast<i32>(page_table.size(1)) + 63) / 64;
	if (!OneWaveFits(sm_count) || total_tiles / sm_count < 2)
	{
		return false;
	}
	const single_request_verify_full::Params params = OneWaveParams<single_request_verify_full::Params>(
		qkv, seq_lens, cache_loc, k_cache, v_cache, page_table, k_scale, v_scale, out, output_words, row_sum_words, counters, qk_scale);
	// every tile in its own slot when it fits, else the slot ring (any context length)
	const okc::LaunchSpec spec = OneWaveSpec(sm_count, single_request_verify_full::THREADS, single_request_verify_full::Smem::ALLOC);
	if ((total_tiles + sm_count - 1) / sm_count > single_request_verify_full::TILE_SLOTS)
	{
		OKC_CUDA_CHECK(okc::Launch<single_request_verify_full::SingleRequestVerifyFullKernel<true>>(spec, params));
	}
	else
	{
		OKC_CUDA_CHECK(okc::Launch<single_request_verify_full::SingleRequestVerifyFullKernel<false>>(spec, params));
	}
	return true;
}

// Batched full verify (batch <= 32, q_len 8, full, page 1): one CTA per SM, cooperative. Workspace: tagged partials (o words
// [SMs][2 segments][2 heads][64 rows][32] u64, l words [SMs][2][2][64] u64) and the counter block (epoch, claim counters:
// 128 int32), zero at creation, persistent (the kernel tags with an epoch it bumps itself and re-zeroes the claim
// counters of the next call). Any length mix: the kernel falls back to a request-aligned partition when the flat cut
// would give a CTA more than 2 requests at once.
bool batched_verify_full_run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache,
	torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor out, torch::Tensor output_words, torch::Tensor row_sum_words,
	torch::Tensor counters, double qk_scale)
{
	namespace batched_verify_full = attention::batched_verify_full;
	const i32 sm_count = SmCount();
	if (!OneWaveFits(sm_count) || static_cast<i64>(page_table.size(1)) * 64 * sm_count >= (static_cast<i64>(1) << 31))
	{
		return false;
	}
	batched_verify_full::Params params = OneWaveParams<batched_verify_full::Params>(
		qkv, seq_lens, cache_loc, k_cache, v_cache, page_table, k_scale, v_scale, out, output_words, row_sum_words, counters, qk_scale);
	params.batch = static_cast<i32>(seq_lens.size(0));
	OKC_CUDA_CHECK(okc::Launch<batched_verify_full::BatchedVerifyFullKernel>(OneWaveSpec(sm_count, batched_verify_full::THREADS, batched_verify_full::Smem::ALLOC), params));
	return true;
}

// Batched sliding verify (batch 16 / 32, q_len 8, sliding window 2048, page 1): at most one CTA per SM, cooperative, batch x splits = 128 CTAs. Workspace:
// tagged partials (o words [128][2 heads][64 rows][32] u64, l words [128][2][64] u64), request epochs (counters [64] i32), zero at
// creation, persistent; one workspace per batch (the epochs are per request). False when the grid is not resident (host
// falls back).
bool batched_verify_sliding_run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache,
	torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out,
	torch::Tensor output_words, torch::Tensor row_sum_words, torch::Tensor counters, double qk_scale)
{
	namespace batched_verify_sliding = attention::batched_verify_sliding;
	const i32 batch = static_cast<i32>(seq_lens.size(0));
	if (SmCount() < batched_verify_sliding::GRID || (batch != 16 && batch != 32))
	{
		return false;
	}
	batched_verify_sliding::Params params = OneWaveParams<batched_verify_sliding::Params>(
		qkv, seq_lens, cache_loc, k_cache, v_cache, page_table, k_scale, v_scale, out, output_words, row_sum_words, counters, qk_scale);
	params.inv_freq = inv_freq.data_ptr<f32>();
	constexpr void (*kernel16)(batched_verify_sliding::Params) = batched_verify_sliding::BatchedVerifySlidingKernel<8, 4>;
	constexpr void (*kernel32)(batched_verify_sliding::Params) = batched_verify_sliding::BatchedVerifySlidingKernel<4, 8>;
	if (batch == 16)
	{
		OKC_CUDA_CHECK(okc::Launch<kernel16>(OneWaveSpec(batched_verify_sliding::GRID, batched_verify_sliding::THREADS, batched_verify_sliding::Smem<4>::ALLOC), params));
	}
	else
	{
		OKC_CUDA_CHECK(okc::Launch<kernel32>(OneWaveSpec(batched_verify_sliding::GRID, batched_verify_sliding::THREADS, batched_verify_sliding::Smem<8>::ALLOC), params));
	}
	return true;
}

'''
)

# Self-gather and one-wave kernels: one extension
_SELF_GATHER_VERIFY_FULL_DECLARATIONS = r'''// self_gather_verify_full_declarations.cpp
void decode_attention_run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache,
	torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out,
	torch::Tensor ws, torch::Tensor part, torch::Tensor cnt, int64_t nsplit, int64_t window, double qk_scale, int64_t variant);
void sliding_verify_attention_run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache,
	torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out,
	torch::Tensor ws, torch::Tensor part, torch::Tensor cnt, double qk_scale);
bool single_request_verify_full_run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache,
	torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor out, torch::Tensor part,
	torch::Tensor lw, torch::Tensor cnt, double qk_scale);
bool batched_verify_full_run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache,
	torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor out, torch::Tensor part,
	torch::Tensor lw, torch::Tensor cnt, double qk_scale);
bool batched_verify_sliding_run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache,
	torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out,
	torch::Tensor part, torch::Tensor lw, torch::Tensor cnt, double qk_scale);

'''

# (batch, q_len, sliding) -> (decode_attention_run variant (0: sliding_verify_attention_run), CTAs per request, tiles per CTA (compile-time bound));
# _self_gather_plan checks a call against its plan
_SELF_GATHER_PLANS = {
    (16, 1, True): (201, 16, 2),  # bulk merge, index barrier
    (1, 1, False): (282, 252, 5),  # 3-slot tile ring, evict_first, bulk merge into 2 copies
    # sliding_verify_attention_run: code-space P, 256 thr, tiles issued 2 ahead, coop merge (its grid is B x 8 CTAs: any smaller batch fits)
    **{(b, 8, True): (0, 8, 5) for b in range(2, 17)},
}


def _call_tensors(data):
    """The call's tensors every native kernel takes first, in its binding's order."""
    return (
        data["qkv"],
        data["seq_lens"],
        data["cache_loc"],
        data["k_cache"],
        data["v_cache"],
        data["page_table"],
        data["k_scale"],
        data["v_scale"],
    )


# One workspace for every self-gather kernel: _self_gather_workspace's ws = decode merge rows [B][copies][16][72] and counters[b < 1024] = decode
# tickets, counters[1024 + 32 b ...] = sliding verify's epoch and arrival counters; the second tensor = sliding verify's partials (bf16 o [B * splits][128][64],
# then f32 l [B * splits][128]), rewritten every call.
_SELF_GATHER_WORKSPACES = {}
_SELF_GATHER_PARTIAL_FLOATS = 16 * 8 * (128 * 64 // 2 + 128)


def _self_gather_workspaces(device):
    def make():
        workspace, counters = _self_gather_workspace(device)
        return (
            workspace,
            torch.empty(_SELF_GATHER_PARTIAL_FLOATS, dtype=torch.float32, device=device),
            counters,
        )

    return _split_kv_attention_cached(_SELF_GATHER_WORKSPACES, str(device), make)


def _self_gather_kernel_fn(data):
    """The self-gather route of a (batch, q_len, sliding) in _SELF_GATHER_PLANS; None when the call does not fit its plan."""
    plan = _self_gather_plan(data, _SELF_GATHER_PLANS)
    if plan is None:
        return None
    variant, n_splits, _ = plan
    cfg = data["config"]
    batch, q_len, window = cfg["batch"], cfg["q_len"], cfg["window"]
    dev = data["qkv"].device
    out = torch.empty((batch, q_len, 1024), dtype=torch.bfloat16, device=dev)
    args = (
        *_call_tensors(data),
        _split_kv_attention_inv_freq(cfg["rope_theta"], dev),
        out,
        *_self_gather_workspaces(dev),
    )
    scale = cfg["sm_scale"] * cfg["qk_scale_factor"]
    if variant == 0:
        _SELF_GATHER_VERIFY_FULL.sliding_verify_attention_run(*args, scale)
    else:
        _SELF_GATHER_VERIFY_FULL.decode_attention_run(*args, n_splits, window, scale, variant)
    return out


_ONE_WAVE_WORKSPACES = {}
_SPLIT_KV_VERIFY_FULL_KEYS = 1 << 22


def _one_wave_workspace(device, batch, segments, counters):
    """Single-request / batched full verify: tagged partials (o words [SMs][segments][2][64][32] u64, l words [SMs][segments][2][64] u64) and the
    counter block (single-request: epoch; batched: epoch, per-request claim counters): zero at creation, persistent (the kernels tag
    with an epoch they bump themselves and keep the counters consistent). One per batch size: batched full verify resets the next call's
    claim counters of its own batch only, so a shared block would leave a batch 32 call's counts stale for the next batch
    32 call after an odd number of batch 16 calls, and that call would skip the pools of requests 16..31."""

    def make():
        num_sms = _split_kv_attention_num_sms(device)
        return (
            torch.zeros(num_sms * segments * 2 * 64 * 32, dtype=torch.int64, device=device),
            torch.zeros(num_sms * segments * 2 * 64, dtype=torch.int64, device=device),
            torch.zeros(counters, dtype=torch.int32, device=device),
        )

    return _split_kv_attention_cached(_ONE_WAVE_WORKSPACES, (str(device), batch), make)


def _one_wave_kernel_fn(data, run, segments, counters):
    """One launch of a one-wave verify-full kernel; None when the call does not fit it."""
    cfg = data["config"]
    dev = data["qkv"].device
    out = torch.empty((cfg["batch"], 8, 1024), dtype=torch.bfloat16, device=dev)
    ok = run(
        *_call_tensors(data),
        out,
        *_one_wave_workspace(dev, cfg["batch"], segments, counters),
        cfg["sm_scale"] * cfg["qk_scale_factor"]
    )
    return out if ok else None


def _batched_verify_full_kernel_fn(data):
    """verify full, batches 3..32 (batched_verify_full_attention.cuh): one wave, one CTA per SM, flat partition of all requests' tiles with
    per-request pools claimed dynamically; None when the call does not fit (then split-KV flat). (With very uneven lengths
    its request-aligned fallback partition runs: a little slower than split-KV there.)"""
    return _one_wave_kernel_fn(data, _SELF_GATHER_VERIFY_FULL.batched_verify_full_run, 2, 128)


def _batched_verify_sliding_kernel_fn(data):
    """verify 16 / 32 sliding (batched_verify_sliding_attention.cuh): one wave, 128 CTAs, at most one per SM; None when the grid would not be resident (then the
    self-gather or split-KV route). One workspace per batch: the epochs are per request."""
    cfg = data["config"]
    batch = cfg["batch"]
    dev = data["qkv"].device
    out = torch.empty((batch, 8, 1024), dtype=torch.bfloat16, device=dev)

    def make():
        return (
            torch.zeros(128 * 2 * 64 * 32, dtype=torch.int64, device=dev),
            torch.zeros(128 * 2 * 64, dtype=torch.int64, device=dev),
            torch.zeros(64, dtype=torch.int32, device=dev),
        )

    ok = _SELF_GATHER_VERIFY_FULL.batched_verify_sliding_run(
        *_call_tensors(data),
        _split_kv_attention_inv_freq(cfg["rope_theta"], dev),
        out,
        *_split_kv_attention_cached(_ONE_WAVE_WORKSPACES, (str(dev), "batched_sliding", batch), make),
        cfg["sm_scale"] * cfg["qk_scale_factor"]
    )
    return out if ok else None


def _split_kv_verify_kernel_fn(data):
    """A verify block on the SPLIT_KV_ATTENTION_CODE_SPACE_P split-KV build; None when it does not fit. Code-space P's lost softmax mass grows with the keys a
    full layer folds into one CTA, so a flat grid stops at _SPLIT_KV_VERIFY_FULL_KEYS keys per call: an accuracy limit, not capacity.
    """
    cfg = data["config"]
    batch, keys = cfg["batch"], data["page_table"].shape[1] * cfg["page_size"]
    if not cfg["window"] and (
        batch > _split_kv_attention_MAX_FLAT_BATCH or batch * keys > _SPLIT_KV_VERIFY_FULL_KEYS
    ):
        return None
    return _split_kv_attention_try(data, _SPLIT_KV_VERIFY)


def _single_request_verify_full_kernel_fn(data):
    """verify 1 full (single_request_verify_full_attention.cuh): one wave, one CTA per SM; None when the call does not fit (then the split_kv_verify build)."""
    return _one_wave_kernel_fn(data, _SELF_GATHER_VERIFY_FULL.single_request_verify_full_run, 1, 64)


# Split-KV kernels
# Per-request split (MODE m) and flat persistent attention for q_len 1 and 8. Three builds of one source, each holding only the instantiations its SPLIT_KV_ATTENTION_DECODE_MODES / SPLIT_KV_ATTENTION_VERIFY_MODES select; -DSPLIT_KV_ATTENTION_CODE_SPACE_P (q_len 8):
# QK^T on FP8 wgmma with f16 accumulators and P written straight as e4m3 codes by one HFMA2 per two scores (no MUFU).
_SPLIT_KV_ATTENTION_SOURCE = (
    r'''#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
'''
    + _ATTENTION_ATTENTION_CALL_TENSORS_H
    + r'''#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <algorithm>
'''
    + _CORE_TYPES_H
    + _CORE_CONVERT_CUH
    + r'''#include <cuda.h>
'''
    + _CORE_COPY_CUH
    + r'''#include <cuda_runtime.h>
'''
    + _CORE_FATAL_H
    + _CORE_LAUNCH_H
    + _CORE_SMEM_CUH
    + _CORE_MBARRIER_CUH
    + _CORE_MEMORY_CUH
    + _CORE_MMA_CUH
    + _CORE_WARP_CUH
    + _CORE_WGMMA_CUH
    + _CORE_WGMMA_OPS_CUH
    + r'''#include <cuda_fp16.h>
#include <cuda_runtime.h>
'''
    + _ATTENTION_ATTENTION_COMMON_CUH
    + r'''// attention/split_kv_attention.cuh
// Split-KV attention: one source, several builds. SplitKvAttentionKernel<L, FLAT, MODE>, q_len L = 1 (decode) or
// 8 (verify), any power-of-two number of KV head pairs, head dim 64, 16 query heads per pair, FP8 cache of any
// power-of-two page size. Each output is split by keys: CTAs process tiles independently and merge absolute-frame partials
// (attention_common.cuh) in FP32 in a global workspace.
//
// Operating model:
//   FLAT:     one persistent grid over equal shares of all requests' keys laid end to end (full layers, several
//             requests). About 2 CTAs per SM. A CTA's share is cut into segments, one per request it touches.
//             Warp-specialized: 128 producer threads issue every K/V copy (cp.async) into a ring of STAGES 64-key stages,
//             so the consumers never stall on issue; each stage is handed over with mbarriers (stage_full: copies
//             landed; stage_empty: one arrival per consumer warp).
//   per-request: grid (n_splits, batch, pairs), consumers only: each warp issues its own copies, STAGES = 3. MODE picks
//             the merge: 1 plain (red.add, then a ticket; the last CTA finalizes), 3 cooperative (every CTA resident,
//             an arrival counter, each CTA finalizes a slice of the rows).
//             Each build's flags name the modes and macros it uses; others are not built.
//   math:     q_len 1: warp = (KV head, key half), f16 mma.sync, online softmax. q_len 8: warpgroup = KV head, QK on
//             FP8 wgmma, V -> V^T by each warp, PV on FP8 wgmma with the ones rows. With
//             -DSPLIT_KV_ATTENTION_CODE_SPACE_P, QK accumulates in f16 and P is code-space; without it (per-request
//             only: a static_assert stops a flat build) P is exp2 rounded to e4m3 with the share's first-tile max at 2^0:
//             keys more than 10 log2 units below the offset round to 0, which is up to 18 below a later max, as the offset
//             rises only past 2^8.
//   barriers: named barrier per warpgroup (3 + wg), consumers (1), producers (2); the stage mbarriers; a CTA barrier at
//             the end of each segment, because the next segment reuses shared memory.
// Invariants: workspace rows and tickets zero between launches (whoever finalizes resets them); the
// cooperative modes only when the whole grid is resident (Launch drops them otherwise); stage.shared writes read by a
// wgmma fenced to the async proxy; no non-wgmma definition of wgmma accumulators (ptxas C7515 serializes every wgmma).
//
// Build macros: SPLIT_KV_ATTENTION_DECODE_MODES / SPLIT_KV_ATTENTION_VERIFY_MODES pick the instantiations per q_len (bit
// 16 flat, bit m per-request MODE m).
// Launch<L> launches the mode the host plan implies;
// a mode not built returns false before anything is enqueued.
//
// Everything stays in one anonymous namespace: internal linkage changes what the inliner does, and the kernels'
// instruction sequences depend on it.

namespace
{
	namespace ptx = okc::ptx;

	__device__ __noinline__ void SpinFail()
	{
		__trap();
	} // (out of line: keeps the trap off the polling loop's code)
	template<int Q_LEN, bool FLAT>
	struct Config
	{
		static constexpr int CONSUMERS = (Q_LEN == 1) ? 128 : 256; // consumer threads per CTA
		// flat kernel on sm_90: one extra producer warp issues every K/V copy (warp specialization), so the
		// consumers never stall in cp.async issue; the stages are handed over with mbarriers
		static constexpr bool WARP_SPEC = FLAT;
		static constexpr int PRODUCERS = WARP_SPEC ? 128 : 0; // producer threads
		static constexpr int CTA_THREADS = CONSUMERS + PRODUCERS;     // threads per CTA
		static constexpr int MIN_CTAS_PER_SM = 2;          // CTAs per SM the registers must allow
		// setmaxnreg split of the CTA's registers (launch: 65536 / (MIN_CTAS_PER_SM * CTA_THREADS), rounded down to 8)
		static constexpr int BASE_REGISTERS = (65536 / (MIN_CTAS_PER_SM * CTA_THREADS)) / 8 * 8 > 255 ? 248 : (65536 / (MIN_CTAS_PER_SM * CTA_THREADS)) / 8 * 8;
		// the producers only issue copies, so they need few registers; setmaxnreg gives the rest to the consumers
		static constexpr int PRODUCER_REGS = (Q_LEN == 1) ? 56 : 32;
		static constexpr int CONSUMER_REGS = ((BASE_REGISTERS * CTA_THREADS - PRODUCER_REGS * PRODUCERS) / (CONSUMERS > 0 ? CONSUMERS : 1)) / 8 * 8 > 248
			? 248
			: ((BASE_REGISTERS * CTA_THREADS - PRODUCER_REGS * PRODUCERS) / (CONSUMERS > 0 ? CONSUMERS : 1)) / 8 * 8;
		// cp.async pipeline depth (64-key tiles): deep for the long flat runs, shallow (smaller shared memory,
		// more CTAs per SM) for the per-request grids of sliding windows / one request
		static constexpr int STAGES = FLAT ? ((Q_LEN == 1) ? 3 : 4) : 3;
		// producer passes: PRODUCERS/8 rows each must tile the 64-row tile exactly (else rows go missing and the consumers wait
		// forever on the stage barrier)
		static_assert(!WARP_SPEC || (PRODUCERS % 8 == 0 && PRODUCERS >= 8 && 64 % (PRODUCERS >= 8 ? PRODUCERS / 8 : 1) == 0),
			"producer threads must cover a tile in whole passes");
	};
	constexpr int TILE = 64;
	constexpr int TILE_ROW_BYTES = 128;                // bytes per tile row: 2 KV heads x 64
	constexpr int STAGE_BYTES = TILE * TILE_ROW_BYTES; // 8 KB per stage for K (same for V)
	constexpr int MAX_REQUESTS = 512;                // flat partition: the prefix-sum array's size (the host launches at most 64 requests)
	constexpr int MAX_SEGMENTS = 64;               // flat partition: segments per CTA

	struct Params
	{
		const __nv_bfloat16* qkv;
		const int* seq_lens;
		const int64_t* cache_loc;
		uint8_t* k_cache;
		uint8_t* v_cache;
		const int* page_table;
		const float* k_scale;
		const float* v_scale;
		const float* inv_freq;
		__nv_bfloat16* out;
		float* workspace;
		float* row_sums;
		int* counters;
		int batch, query_heads, kv_heads, page_size, max_pages, window, rope, n_splits, flat, copies;
		int qkv_stride, row_bytes;
		float scale_log2;  // sm_scale * qk_scale_factor * log2(e)
		int cooperative;          // per-request grids that are all resident: every CTA finalizes a slice of the rows
		int log2_page;            // log2(page size)
		int log2_row;           // log2(row bytes of a cache row: kv_heads * 64)
		int offsets_32bit;         // both caches below 4 GB (32-bit cache offsets); else the 64-bit path
		unsigned split_reciprocal; // ceil(2^32 / n_splits) (0: n_splits == 1)
	};

	// named barriers: warpgroup wg's own (id 3 + wg) and the consumer warps' (id 1, CONSUMERS threads)
	__device__ __forceinline__ void WarpgroupSync(int wg)
	{
		ptx::NamedBarrierSync<128>(3 + wg);
	}
	template<bool WARP_SPEC, int CONSUMERS>
	__device__ __forceinline__ void ConsumerSync()
	{
		if constexpr (WARP_SPEC)
		{
			ptx::NamedBarrierSync<1, CONSUMERS>();
		}
		else
		{
			__syncthreads();
		}
	}

	__device__ __forceinline__ uint8_t ToE4m3(float value)
	{
		return (uint8_t)__nv_cvt_float_to_fp8(value, __NV_SATFINITE, __NV_E4M3);
	}

	// V B-fragments for 16 keys from first_key (rows first_key + 2 quad_lane, +1, +8, +9), head kv_head, dims 8 quad ...
	__device__ __forceinline__ void LoadVFragments(const uint8_t* v_tile, int first_key, int kv_head, int quad, int quad_lane, uint32_t* b0, uint32_t* b1)
	{
		const int row_chunk = kv_head * 4 + (quad >> 1), offset = (quad & 1) * 8;
		const int key = first_key + 2 * quad_lane;
		const uint2 v0 = *reinterpret_cast<const uint2*>(v_tile + key * TILE_ROW_BYTES + ((row_chunk ^ (key & 7)) << 4) + offset);
		const uint2 v1 = *reinterpret_cast<const uint2*>(v_tile + (key + 1) * TILE_ROW_BYTES + ((row_chunk ^ ((key + 1) & 7)) << 4) + offset);
		const uint2 v2 = *reinterpret_cast<const uint2*>(v_tile + (key + 8) * TILE_ROW_BYTES + ((row_chunk ^ ((key + 8) & 7)) << 4) + offset);
		const uint2 v3 = *reinterpret_cast<const uint2*>(v_tile + (key + 9) * TILE_ROW_BYTES + ((row_chunk ^ ((key + 9) & 7)) << 4) + offset);
		uint32_t word;
		word = ptx::Permute(v0.x, v1.x, 0x5140);
		b0[0] = ptx::E4m3x2LowToF16(word);
		b0[1] = ptx::E4m3x2HighToF16(word);
		word = ptx::Permute(v0.x, v1.x, 0x7362);
		b0[2] = ptx::E4m3x2LowToF16(word);
		b0[3] = ptx::E4m3x2HighToF16(word);
		word = ptx::Permute(v0.y, v1.y, 0x5140);
		b0[4] = ptx::E4m3x2LowToF16(word);
		b0[5] = ptx::E4m3x2HighToF16(word);
		word = ptx::Permute(v0.y, v1.y, 0x7362);
		b0[6] = ptx::E4m3x2LowToF16(word);
		b0[7] = ptx::E4m3x2HighToF16(word);
		word = ptx::Permute(v2.x, v3.x, 0x5140);
		b1[0] = ptx::E4m3x2LowToF16(word);
		b1[1] = ptx::E4m3x2HighToF16(word);
		word = ptx::Permute(v2.x, v3.x, 0x7362);
		b1[2] = ptx::E4m3x2LowToF16(word);
		b1[3] = ptx::E4m3x2HighToF16(word);
		word = ptx::Permute(v2.y, v3.y, 0x5140);
		b1[4] = ptx::E4m3x2LowToF16(word);
		b1[5] = ptx::E4m3x2HighToF16(word);
		word = ptx::Permute(v2.y, v3.y, 0x7362);
		b1[6] = ptx::E4m3x2LowToF16(word);
		b1[7] = ptx::E4m3x2HighToF16(word);
	}

	// K-major operand with 64-byte rows, 64B swizzle (8-row atoms of 512 bytes)
	__device__ __forceinline__ uint64_t Swizzle64Descriptor(uint32_t addr)
	{
		return ptx::SmemDescriptor<ptx::Swizzle::B64>(addr, 16, 512);
	}
#ifdef SPLIT_KV_ATTENTION_CODE_SPACE_P
	// Code-space P of one q_len 8 tile (attention_common.cuh, TileCodes). p_frags: the PV wgmma's e4m3 A fragments.
	__device__ __forceinline__ void CodeTile(
		const uint32_t (&scores)[16], __half2 code_slope, bool& first_tile, __half2 (&biases)[2], float (&acc)[8][4], float (&sum_acc)[4], uint32_t (&p_frags)[2][4])
	{
		uint32_t codes[16];
		attention::TileCodes(scores, code_slope, biases[0], biases[1], &acc[0][0], sum_acc, codes);
		first_tile = false;
		attention::CodeFragments(codes, p_frags);
	}
#endif
	// Keep the tile state live across a wgmma wait: the accumulators and row sums, and the P fragments of the in-flight PV.
	__device__ __forceinline__ void PinAccumulators(float* acc_ptr, float (&sum_acc)[4])
	{
#pragma unroll
		for (int k = 0; k < 32; ++k)
		{
			ptx::PinF32(acc_ptr[k]);
		}
#pragma unroll
		for (int k = 0; k < 4; ++k)
		{
			ptx::PinF32(sum_acc[k]);
		}
	}
	__device__ __forceinline__ void PinFragments(uint32_t (&p_frags)[2][4])
	{
#pragma unroll
		for (int k = 0; k < 8; ++k)
		{
			ptx::PinU32(p_frags[k >> 2][k & 3]);
		}
	}

#ifdef SPLIT_KV_ATTENTION_CODE_SPACE_P
	// QK^T of a SPLIT_KV_ATTENTION_CODE_SPACE_P tile on f16 accumulators: Q tile descriptor query_desc (low word query_desc_lo), K stage low word k_desc_lo.
	__device__ __forceinline__ void IssueQkF16(uint32_t (&scores)[16], uint64_t query_desc, uint32_t query_desc_lo, uint32_t k_desc_lo)
	{
		ptx::WgmmaFence();
		const uint64_t k_desc = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | k_desc_lo;
		const uint64_t k_desc2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (k_desc_lo + 2u);
		const uint64_t query_desc2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (query_desc_lo + 2u);
		ptx::WgmmaE4m3SsF16Scaled<64>(scores, query_desc, k_desc, 0);
		ptx::WgmmaE4m3SsF16Scaled<64>(scores, query_desc2, k_desc2, 1);
		ptx::WgmmaCommit();
	}

	// Window / causal / range edges of a SPLIT_KV_ATTENTION_CODE_SPACE_P tile: f16 -inf (0xfc00) in the masked halves of the warp's scores
	// (scores[2 n_tile + half]: token first_token + half, keys tile_start + 8 n_tile + 2 quad_lane + {0, 1}).
	__device__ __forceinline__ void MaskScoresF16(uint32_t (&scores)[16], int window, int first_token, int start, int end, int tile_start, int quad_lane)
	{
		attention::MaskKeysOutside(scores, tile_start, quad_lane, first_token,
			[&](int token_pos)
			{
				return make_int2(window ? max(start, token_pos - window + 1) : start, min(end - 1, token_pos));
			});
	}
#endif
	// floor(x / d) for 0 <= x < 2^24 and 1 <= d < 2^24 through the float reciprocal (one correction step):
	// ~8 instructions instead of the ~20 of an integer division, which matters in once-per-launch (cold) code
	__device__ __forceinline__ int DivideViaFloat(int dividend, int divisor)
	{
		// approximate reciprocal (MUFU.RCP, no IEEE slow-path call: the correction below absorbs its error)
		const float reciprocal = __fdividef(1.f, __int2float_rn(divisor));
		int quotient = __float2int_rz(__int2float_rn(dividend) * reciprocal);
		const int remainder = dividend - quotient * divisor;
		quotient += (remainder >= divisor) - (remainder < 0);
		return quotient;
	}
	// 32-bit offsets for qkv, the workspace and the caches (the host checks the sizes): no 64-bit multiplies
	// in the once-per-launch address math
	typedef int Offset32;
	__device__ __forceinline__ const uint8_t* CacheRow(const uint8_t* base, const Params& params, int64_t row, int col_bytes)
	{
		if (params.offsets_32bit)
		{
			return base + (((uint32_t)row << params.log2_row) + (uint32_t)col_bytes);
		}
		return base + row * params.row_bytes + col_bytes;
	}
	// `for (e = tid; e < N; e += NTH)` with a compile-time trip count: fully unrolled, the tail predicated (the
	// once-executed prologue loops otherwise keep 3-4 branches each; a taken branch costs 60-100 cycles cold)
	template<int TRIP_COUNT, int STRIDE, class Body>
	__device__ __forceinline__ void UnrolledThreadFor(int tid, Body&& body)
	{
#pragma unroll
		for (int base = 0; base < TRIP_COUNT; base += STRIDE)
		{
			const int k = base + tid;
			if ((TRIP_COUNT % STRIDE) == 0 || k < TRIP_COUNT)
			{
				body(k);
			}
		}
	}
	// four floats -> four e4m3 bytes (x0 in the low byte), saturating
	__device__ __forceinline__ uint32_t PackF32ToE4m3x4(float x0, float x1, float x2, float x3)
	{
		return (uint32_t)ptx::PackE4m3x2(x0, x1) | ((uint32_t)ptx::PackE4m3x2(x2, x3) << 16);
	}
	// four f16 (two f16x2 words, low first) -> four e4m3 bytes (low byte first)
	__device__ __forceinline__ uint32_t PackF16ToE4m3x4(uint32_t word0, uint32_t word1)
	{
		__half2_raw raw_lo, raw_hi;
		raw_lo.x = (unsigned short)(word0 & 0xffffu);
		raw_lo.y = (unsigned short)(word0 >> 16);
		raw_hi.x = (unsigned short)(word1 & 0xffffu);
		raw_hi.y = (unsigned short)(word1 >> 16);
		const uint32_t lo = __nv_cvt_halfraw2_to_fp8x2(raw_lo, __NV_SATFINITE, __NV_E4M3);
		const uint32_t hi = __nv_cvt_halfraw2_to_fp8x2(raw_hi, __NV_SATFINITE, __NV_E4M3);
		return (lo & 0xffffu) | (hi << 16);
	}

	template<int Q_LEN, bool FLAT>
	struct Smem
	{
		uint8_t k_stages[Config<Q_LEN, FLAT>::STAGES * STAGE_BYTES];
		uint8_t v_stages[Config<Q_LEN, FLAT>::STAGES * STAGE_BYTES];
		// (no code reads the gaps. They hold the members around them at fixed shared-memory offsets: removing one moves
		// the stages' barriers and page windows, which changes the kernels' immediates and which lines they share)
		uint64_t layout_gap_a[8];
		uint64_t page_barriers[4]; // flat kernels' producers (WARP_SPEC): page-index slots landed (TMA)
		int layout_gap_b[2];
		alignas(128) int page_windows[4][80]; // WARP_SPEC: page indices of upcoming tiles (16-byte aligned window)
		uint64_t stage_full[8];             // WARP_SPEC: stage landed (32 producer lanes arrive as their copies complete)
		uint64_t stage_empty[8];            // WARP_SPEC: stage consumed (one arrival per consumer warp)
		uint64_t layout_gap_c[10];
		int page_indices[2 * Config<Q_LEN, FLAT>::STAGES * TILE];
		// raw q rows of the block (bf16, prologue only). q_len 8: then, per tile (double buffer) and KV head, V^T as 72
		// rows (64 dims + 8 ones rows) x 64 keys (permuted to the P register order), K-major with 64B swizzle: 4 x 4608 bytes
		alignas(1024) uint8_t query_vt[(Q_LEN == 1) ? Q_LEN * 16 * 64 * 2 : 18432];
		// q_len 8: the block's e4m3 queries per KV head (64 rows x 64 dims, K-major, 64B swizzle)
		alignas(1024) uint8_t query_e4m3[(Q_LEN == 8) ? 8192 : 16];
		__device__ __forceinline__ __nv_bfloat16* QueryStaging() { return reinterpret_cast<__nv_bfloat16*>(query_vt); }
		__nv_bfloat16 new_kv_staging[Q_LEN * 4 * 64]; // raw k (2 heads) then v (2 heads) rows per token
		uint8_t new_keys[Q_LEN * TILE_ROW_BYTES];           // new keys of the block, [j][2 heads x 64] e4m3
		uint8_t new_values[Q_LEN * TILE_ROW_BYTES];
		float rope_cos[Q_LEN * 32];
		float rope_sin[Q_LEN * 32];
		float inv_freq[32];   // RoPE inverse frequencies (staged with cp.async)
		float kv_scales[4];      // k_scale, v_scale
		long long cache_rows[Q_LEN]; // cache rows of the block's tokens
		int is_last_cta;
		int epoch_copy; // the cooperative barrier's flag, read early (prologue) with the constants
		int key_sums[FLAT ? MAX_REQUESTS + 1 : 1];
		int segments[FLAT ? MAX_SEGMENTS : 1][3];
		int num_segments;
		int cta_key_start, cta_key_end; // this CTA's key range (warp 0 -> everyone)
		int layout_gap_d[(FLAT ? MAX_SEGMENTS : 1) * 3 + 2 + (FLAT ? 16 : 1) * 4];
		uint64_t layout_gap_e[(FLAT ? 16 : 1) * 2];
	};

	// RoPE on PAIRS consecutive (dim, dim + 1) pairs from pair first_pair of token j, from the table in shared memory.
	template<int PAIRS, class Layout>
	__device__ __forceinline__ void RopeFromCosSin(const Layout& smem, float* dims, int j, int first_pair)
	{
#pragma unroll
		for (int k = 0; k < PAIRS; ++k)
		{
			const int i = first_pair + k;
			const float cosine = smem.rope_cos[j * 32 + i], sine = smem.rope_sin[j * 32 + i];
			const float a0 = dims[2 * k], a1 = dims[2 * k + 1];
			dims[2 * k] = a0 * cosine - a1 * sine;
			dims[2 * k + 1] = a0 * sine + a1 * cosine;
		}
	}

	// Rows 64..71 of warpgroup kv_head's two V^T buffers: e4m3 ones (0x38), so the PV wgmma also produces the row sums (written
	// after the first barrier: the q staging shares this space).
	template<int Q_LEN, bool FLAT>
	__device__ __forceinline__ void WriteOnesRows(Smem<Q_LEN, FLAT>& smem, int tid, int kv_head)
	{
		const int group_thread = tid & 127;
		*reinterpret_cast<uint2*>(smem.query_vt + ((group_thread >> 6) * 2 + kv_head) * 4608 + 4096 + (group_thread & 63) * 8) =
			make_uint2(attention::E4M3_ONES, attention::E4M3_ONES);
	}

	// counters slots (int32, zero at creation; tickets zero again after every launch, epochs persist): [0, 4096) the
	// per-(request, KV pair) tickets; per-request cooperative finalize: key counters COOP_COUNTER_EVEN / _ODD + request_pair (alternating with the epoch's
	// parity), epoch COOP_EPOCH + request_pair; flat cooperative finalize: grid counters FLAT_COUNTER + parity, epoch FLAT_EPOCH
	// (past the per-pair ranges: 24576 + 4096 per-pair epochs end at 28672).
	constexpr int COOP_COUNTER_EVEN = 8192;
	constexpr int COOP_COUNTER_ODD = 12288;
	constexpr int COOP_EPOCH = 24576;
	constexpr int FLAT_COUNTER = 30020;
	constexpr int FLAT_EPOCH = 30022;

	// Cooperative-finalize arrival (thread 0, after a CTA barrier: the acq_rel add releases the CTA's atomic adds and acquires
	// the others'): `add` to this launch's counter (`epoch`'s parity); the arrival that completes `target` zeroes the
	// other parity's counter (unused until the next launch) and publishes epoch + 1, so no departure counter is needed
	// at the end of the kernel; every other arrival spins (bounded) until the counter reaches target.
	__device__ __forceinline__ void CooperativeArrive(int* counter, int* other_counter, int* epoch_slot, int epoch, int add, int target)
	{
		const int old = ptx::AtomicAddAcqRel(counter, add);
		if (old + add == target)
		{
			*other_counter = 0;
			*epoch_slot = epoch + 1;
		}
		else
		{
			// bounded by an iteration count (2^24 polls: seconds; a %globaltimer read per poll slowed the barriers ~1%)
			unsigned spins = 0;
			for (;;)
			{
				if (ptx::LoadAcquire(counter) >= target)
				{
					break;
				}
				if (++spins > (1u << 24))
				{
					SpinFail();
				}
				__nanosleep(64);
			}
		}
	}

	// Finalize epilogue of one (row, 8-dim part): y (the summed partials) * inverse, rmsnorm over the row's 8 lanes
	// (shuffles: every lane of the warp calls it), * sigmoid(gate) (bf16x8), packed to bf16x8.
	__device__ __forceinline__ uint4 GatedOutput8(float (&sums)[8], const float inverse, const uint4& gate)
	{
		float sum_sq = 0.f;
#pragma unroll
		for (int k = 0; k < 8; ++k)
		{
			sums[k] = sums[k] * inverse;
			sum_sq += sums[k] * sums[k];
		}
		sum_sq = ptx::OctSum(sum_sq);
		const float rms = rsqrtf(sum_sq * (1.f / 64.f) + 1e-5f);
		const __nv_bfloat162* gate_pairs = reinterpret_cast<const __nv_bfloat162*>(&gate);
		uint4 out_word;
		uint32_t* out_words = reinterpret_cast<uint32_t*>(&out_word);
#pragma unroll
		for (int k = 0; k < 4; ++k)
		{
			const float2 gate_pair = __bfloat1622float2(gate_pairs[k]);
			const float sigmoid0 = attention::Sigmoid(gate_pair.x), sigmoid1 = attention::Sigmoid(gate_pair.y);
			__nv_bfloat162 packed = __floats2bfloat162_rn(sums[2 * k] * rms * sigmoid0, sums[2 * k + 1] * rms * sigmoid1);
			out_words[k] = *reinterpret_cast<uint32_t*>(&packed);
		}
		return out_word;
	}

	// Gate / output 16-byte words of (request b, token j, head 16 pair + query_head, dims 8 part ..).
	template<int Q_LEN>
	__device__ __forceinline__ const uint4* GateWord(const Params& params, int request, int j, int pair, int query_head, int part)
	{
		return reinterpret_cast<const uint4*>(
			params.qkv + (Offset32)(request * Q_LEN + j) * params.qkv_stride + (params.query_heads + 2 * params.kv_heads) * 64 + (16 * pair + query_head) * 64 + part * 8);
	}
	template<int Q_LEN>
	__device__ __forceinline__ uint4* OutWord(const Params& params, int request, int j, int pair, int query_head, int part)
	{
		return reinterpret_cast<uint4*>(params.out + (Offset32)(request * Q_LEN + j) * (params.query_heads * 64) + (16 * pair + query_head) * 64 + part * 8);
	}

	// Sum the copies workspace copies of one (row, 8-dim part) of request-pair request_pair, token j, head query_head, and zero them. Copies in
	// groups of 4 (loads of a group in flight together): one compact loop body, since this runs once per launch from a
	// cold instruction cache (8-way unrolling would about double the instructions).
	template<int Q_LEN>
	__device__ __forceinline__ void SumCopies(
		const Params& params, const int request_pair, const int j, const int query_head, const int part, const bool active, float (&sums)[8], float& row_sum)
	{
		if (params.copies == 1)
		{ // one copy (the common case): no copy loop, no per-copy branches
			if (active)
			{
				float* row_ptr = params.workspace + ((Offset32)(request_pair * Q_LEN + j) * 16 + query_head) * 64 + part * 8;
				const float4 lo = __ldcg(reinterpret_cast<const float4*>(row_ptr));
				const float4 hi = __ldcg(reinterpret_cast<const float4*>(row_ptr) + 1);
				const float copy_sum = __ldcg(params.row_sums + (request_pair * Q_LEN + j) * 16 + query_head);
				sums[0] += lo.x;
				sums[1] += lo.y;
				sums[2] += lo.z;
				sums[3] += lo.w;
				sums[4] += hi.x;
				sums[5] += hi.y;
				sums[6] += hi.z;
				sums[7] += hi.w;
				row_sum += copy_sum;
				*reinterpret_cast<float4*>(row_ptr) = make_float4(0.f, 0.f, 0.f, 0.f);
				*(reinterpret_cast<float4*>(row_ptr) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
				if (part == 0)
				{
					params.row_sums[(request_pair * Q_LEN + j) * 16 + query_head] = 0.f;
				}
			}
			return;
		}
		if (params.copies == 8)
		{ // eight copies (the one-request q_len 8 plan): every copy's loads in one round trip
			if (active)
			{ // (written out: the rolled 4-copy loop below takes two dependent L2 round trips)
				float4 lo[8], hi[8];
				float copy_sum[8];
#pragma unroll
				for (int copy = 0; copy < 8; ++copy)
				{
					const float* row_ptr = params.workspace + ((Offset32)((request_pair * 8 + copy) * Q_LEN + j) * 16 + query_head) * 64 + part * 8;
					lo[copy] = __ldcg(reinterpret_cast<const float4*>(row_ptr));
					hi[copy] = __ldcg(reinterpret_cast<const float4*>(row_ptr) + 1);
					copy_sum[copy] = __ldcg(params.row_sums + ((request_pair * 8 + copy) * Q_LEN + j) * 16 + query_head);
				}
#pragma unroll
				for (int copy = 0; copy < 8; ++copy)
				{
					sums[0] += lo[copy].x;
					sums[1] += lo[copy].y;
					sums[2] += lo[copy].z;
					sums[3] += lo[copy].w;
					sums[4] += hi[copy].x;
					sums[5] += hi[copy].y;
					sums[6] += hi[copy].z;
					sums[7] += hi[copy].w;
					row_sum += copy_sum[copy];
					float* row_ptr = params.workspace + ((Offset32)((request_pair * 8 + copy) * Q_LEN + j) * 16 + query_head) * 64 + part * 8;
					*reinterpret_cast<float4*>(row_ptr) = make_float4(0.f, 0.f, 0.f, 0.f);
					*(reinterpret_cast<float4*>(row_ptr) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
					if (part == 0)
					{
						params.row_sums[((request_pair * 8 + copy) * Q_LEN + j) * 16 + query_head] = 0.f;
					}
				}
			}
			return;
		}
#pragma unroll 1
		for (int first_copy = 0; first_copy < params.copies; first_copy += 4)
		{
			float4 lo[4], hi[4];
			float copy_sum[4];
#pragma unroll
			for (int i = 0; i < 4; ++i)
			{
				const int copy = first_copy + i;
				lo[i] = make_float4(0.f, 0.f, 0.f, 0.f);
				hi[i] = make_float4(0.f, 0.f, 0.f, 0.f);
				copy_sum[i] = 0.f;
				if (active && copy < params.copies)
				{
					const float* row_ptr = params.workspace + ((Offset32)((request_pair * params.copies + copy) * Q_LEN + j) * 16 + query_head) * 64 + part * 8;
					lo[i] = __ldcg(reinterpret_cast<const float4*>(row_ptr));
					hi[i] = __ldcg(reinterpret_cast<const float4*>(row_ptr) + 1);
					copy_sum[i] = __ldcg(params.row_sums + ((request_pair * params.copies + copy) * Q_LEN + j) * 16 + query_head);
				}
			}
#pragma unroll
			for (int i = 0; i < 4; ++i)
			{
				const int copy = first_copy + i;
				if (active && copy < params.copies)
				{
					sums[0] += lo[i].x;
					sums[1] += lo[i].y;
					sums[2] += lo[i].z;
					sums[3] += lo[i].w;
					sums[4] += hi[i].x;
					sums[5] += hi[i].y;
					sums[6] += hi[i].z;
					sums[7] += hi[i].w;
					row_sum += copy_sum[i];
					float* row_ptr = params.workspace + ((Offset32)((request_pair * params.copies + copy) * Q_LEN + j) * 16 + query_head) * 64 + part * 8;
					*reinterpret_cast<float4*>(row_ptr) = make_float4(0.f, 0.f, 0.f, 0.f);
					*(reinterpret_cast<float4*>(row_ptr) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
					if (part == 0)
					{
						params.row_sums[((request_pair * params.copies + copy) * Q_LEN + j) * 16 + query_head] = 0.f;
					}
				}
			}
		}
	}

	// Last-CTA finalize of a request with one workspace copy: sum, normalize, rmsnorm * sigmoid(gate), store,
	// reset the workspace. Runs once per launch, from a cold instruction cache.
	template<int Q_LEN, int CONSUMERS>
	__device__ __forceinline__ void FinalizeOneCopy(const Params& params, const int request, const int pair, const int request_pair, const float v_scale)
	{
		const int tid = threadIdx.x;
		// loads of a group of passes first (one L2 round trip per group), then math and stores; groups of 2 passes in a
		// rolled loop (this runs once per launch from a cold instruction cache: q_len 8 has 4 passes)
		constexpr int PASSES = Q_LEN * 16 / (CONSUMERS / 8);
		constexpr int GROUP_PASSES = PASSES >= 2 ? 2 : 1;
		const int part = tid & 7;
#pragma unroll 1
		for (int first_pass = 0; first_pass < PASSES; first_pass += GROUP_PASSES)
		{
			float4 lo[GROUP_PASSES], hi[GROUP_PASSES];
			float copy_sum[GROUP_PASSES];
			uint4 gate_raw[GROUP_PASSES];
#pragma unroll
			for (int i = 0; i < GROUP_PASSES; ++i)
			{
				const int head_row = (first_pass + i) * (CONSUMERS / 8) + (tid >> 3);
				const int j = head_row >> 4, query_head = head_row & 15;
				const float* row_ptr = params.workspace + ((Offset32)(request_pair * Q_LEN + j) * 16 + query_head) * 64 + part * 8;
				lo[i] = __ldcg(reinterpret_cast<const float4*>(row_ptr));
				hi[i] = __ldcg(reinterpret_cast<const float4*>(row_ptr) + 1);
				copy_sum[i] = __ldcg(params.row_sums + (request_pair * Q_LEN + j) * 16 + query_head);
				gate_raw[i] = *GateWord<Q_LEN>(params, request, j, pair, query_head, part);
			}
#pragma unroll
			for (int i = 0; i < GROUP_PASSES; ++i)
			{
				const int head_row = (first_pass + i) * (CONSUMERS / 8) + (tid >> 3);
				const int j = head_row >> 4, query_head = head_row & 15;
				float* row_ptr = params.workspace + ((Offset32)(request_pair * Q_LEN + j) * 16 + query_head) * 64 + part * 8;
				*reinterpret_cast<float4*>(row_ptr) = make_float4(0.f, 0.f, 0.f, 0.f);
				*(reinterpret_cast<float4*>(row_ptr) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
				if (part == 0)
				{
					params.row_sums[(request_pair * Q_LEN + j) * 16 + query_head] = 0.f;
				}
				const float inverse = copy_sum[i] > 0.f ? __fdividef(v_scale, copy_sum[i]) : 0.f;
				float sums[8] = { lo[i].x, lo[i].y, lo[i].z, lo[i].w, hi[i].x, hi[i].y, hi[i].z, hi[i].w };
				*OutWord<Q_LEN>(params, request, j, pair, query_head, part) = GatedOutput8(sums, inverse, gate_raw[i]);
			}
		}
	}

	// The block's new rows of tile i (stage) from smem.new_keys / new_values; true when the tile holds any (same for every consumer
	// thread).
	template<int Q_LEN, int CONSUMERS, class Layout>
	__device__ __forceinline__ bool PatchRows(Layout& smem, int i, int stage, int start, int seq, int end, int tid)
	{
		const int tile_start = start + i * TILE;
		const int lo = max(tile_start, seq), hi = min(tile_start + TILE, end);
		if (lo < hi)
		{
			for (int k = tid; k < (hi - lo) * 8; k += CONSUMERS)
			{
				const int pos = lo + (k >> 3), chunk = k & 7, tile_row = pos - tile_start;
				const int swizzle = ((chunk ^ (tile_row & 7)) << 4);
				*reinterpret_cast<uint4*>(smem.k_stages + stage * STAGE_BYTES + tile_row * TILE_ROW_BYTES + swizzle) =
					*reinterpret_cast<const uint4*>(smem.new_keys + (pos - seq) * TILE_ROW_BYTES + chunk * 16);
				*reinterpret_cast<uint4*>(smem.v_stages + stage * STAGE_BYTES + tile_row * TILE_ROW_BYTES + swizzle) =
					*reinterpret_cast<const uint4*>(smem.new_values + (pos - seq) * TILE_ROW_BYTES + chunk * 16);
			}
			if (Q_LEN == 8)
			{
				ptx::FenceProxyAsync();
			}
		}
		return lo < hi;
	}

	// the q_len 8 flat loop's rare new-row patch as a call, so ptxas cannot hoist its bounds math into the
	// common path of every tile
	template<int Q_LEN, int CONSUMERS, class Layout>
	__device__ __noinline__ bool PatchNewRows(Layout* smem_ptr, int i, int stage, int start, int seq, int end, int tid)
	{
		return PatchRows<Q_LEN, CONSUMERS>(*smem_ptr, i, stage, start, seq, end, tid);
	}

	__device__ __forceinline__ int BroadcastLane0(int value)
	{
		return __shfl_sync(0xffffffffu, value, 0);
	}

	template<int Q_LEN, bool FLAT, int ROLE, int MODE = 0>
	__device__ __forceinline__ bool Segment(
		const Params& params, Smem<Q_LEN, FLAT>& smem, const int request_arg, const int pair_arg, const bool first_split, const int start_arg, const int end_arg,
		const int seq_arg, const int keys_arg, const int copy_arg, const int chunk_arg, const int real_seq = 0, const bool skip_init = false
	)
	{
		// per-segment values as lane-0 broadcasts : provably warp-uniform, so ptxas keeps the address math
		// derived from them in uniform registers (they come from shared memory or per-CTA math, uniform but unproven)
		const int request = BroadcastLane0(request_arg), pair = BroadcastLane0(pair_arg), start = BroadcastLane0(start_arg), end = BroadcastLane0(end_arg), seq = BroadcastLane0(seq_arg);
		const int n_keys = BroadcastLane0(keys_arg), copy = BroadcastLane0(copy_arg), chunk = BroadcastLane0(chunk_arg);
		// MODE: the per-request (non-flat) kernel is built once per launch mode, so each build carries only its own
		// epilogue (once-per-launch code runs from a cold instruction cache): 1 plain split-KV, 3 cooperative;
		// flat kernels (MODE 0) decide cooperative at run time
		static_assert(FLAT ? MODE == 0 : (MODE & 1) != 0, "per-request modes: 1 plain, 3 cooperative (+8)");
		const bool cooperative = FLAT ? params.cooperative != 0 : (MODE & 3) == 3;
		constexpr int CONSUMERS = Config<Q_LEN, FLAT>::CONSUMERS;
		constexpr int STAGES = Config<Q_LEN, FLAT>::STAGES;
		constexpr int INDEX_SLOTS = 2 * STAGES;
		constexpr bool WARP_SPEC = Config<Q_LEN, FLAT>::WARP_SPEC;
		// (the warp index as a lane-0 broadcast, so ptxas can prove it warp-uniform and keep the addresses
		// derived from it (KV head, descriptors, buffers) in uniform registers)
		const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
		const int quad = lane >> 2, quad_lane = lane & 3;
		const int split = first_split ? 0 : 1;
		const int pairs = params.kv_heads >> 1;
		const int request_pair = request * pairs + pair;
		const int num_tiles = (end - start + TILE - 1) / TILE;

		if constexpr (WARP_SPEC)
		{
			constexpr int PRODUCERS = Config<Q_LEN, FLAT>::PRODUCERS;
			constexpr int PASS_ROWS = PRODUCERS / 8;    // rows per producer pass
			constexpr int TILE_PASSES = TILE / PASS_ROWS; // passes per tile
			if (!skip_init)
			{ // (the first segment's barriers were set up at kernel start)
				if (ROLE == 2 && tid == 0)
				{ // fresh phases for this segment (the previous one ended with every stage consumed)
					for (int stage = 0; stage < STAGES; ++stage)
					{
						ptx::MbarInit(&smem.stage_full[stage], PRODUCERS);
						ptx::MbarInit(&smem.stage_empty[stage], CONSUMERS);
					}

					ptx::FenceMbarrierInit();
				}
				__syncthreads();
			}
			if constexpr (ROLE == 1)
			{
				// producer threads: 16-byte chunk (q & 7) of rows (q >> 3) + PASS_ROWS*k; the cache rows of every tile,
				// zeros past the range; the block's own new keys are patched in by the consumers
				const int thread = tid - CONSUMERS;
				const int row_chunk = thread & 7, first_row = thread >> 3;
				const int* page_row = params.page_table + (Offset32)request * params.max_pages;
				const int cache_end = min(end, seq);
				int pages[TILE_PASSES];
				static_assert(PASS_ROWS % 8 == 0, "the swizzle chunk is the same for all of a thread's rows");
				const bool fast_path = params.offsets_32bit && params.log2_page == 0;
				const uint32_t column = (uint32_t)(pair * 128 + row_chunk * 16);
				const uint32_t first_offset = first_row * TILE_ROW_BYTES + ((row_chunk ^ (first_row & 7)) << 4);
				// page indices by bulk copy (q_len 1 flat only: faster there; the q_len 8 flat kernel loses)
				constexpr bool TMA_PAGES = (Q_LEN == 1);
				// page indices by bulk copy: one 64-entry box per tile, TILES_AHEAD tiles ahead, PAGE_SLOTS slots, producer barrier per tile
				constexpr int PAGE_SLOTS = 4, TILES_AHEAD = 3;
				if constexpr (TMA_PAGES)
				{
					if (thread == 0)
					{
						for (int slot = 0; slot < PAGE_SLOTS; ++slot)
						{
							ptx::MbarInit(&smem.page_barriers[slot], 1);
						}
						ptx::FenceMbarrierInit();
					}
					ptx::NamedBarrierSync<2, PRODUCERS>();
				}
				// the 16-byte aligned window holding the tile's page indices; reads stay inside the table's allocation
				// (CUDA allocations are 256-byte aligned and sized in larger multiples than 16 bytes)
				const long long table_size = (long long)params.batch * params.max_pages;
				const long long table_limit = (table_size + 3) & -4;
				auto fetch_pages = [&](int x)
				{
					if (thread == 0 && x < num_tiles)
					{
						const int slot = x % PAGE_SLOTS;
						const long long first_entry = (long long)request * params.max_pages + ((start + x * TILE) >> params.log2_page);
						const long long window_start = first_entry & -4;
						const long long window_end = min(table_limit, (first_entry + 64 + 3) & -4);
						const int bytes = (int)(window_end - window_start) * 4;
						ptx::MbarArriveExpectTx(&smem.page_barriers[slot], bytes);
						ptx::BulkLoad(
							ptx::SharedAddress(&smem.page_windows[slot][0]), params.page_table + window_start, bytes, ptx::SharedAddress(&smem.page_barriers[slot]));
					}
				};
				if constexpr (TMA_PAGES)
				{
					for (int x = 0; x < TILES_AHEAD; ++x)
					{
						fetch_pages(x);
					}
				}
				auto load_pages_tma = [&](int x, int* dst)
				{
					const int slot = x % PAGE_SLOTS;
					ptx::MbarWait(&smem.page_barriers[slot], (x / PAGE_SLOTS) & 1);
					const int first_page = (start + x * TILE) >> params.log2_page;
					const int page_offset = (int)(((long long)request * params.max_pages + first_page) & 3); // window offset of the first page
#pragma unroll
					for (int k = 0; k < TILE_PASSES; ++k)
					{
						const int pos = start + x * TILE + first_row + PASS_ROWS * k;
						dst[k] = (pos < cache_end) ? smem.page_windows[slot][(pos >> params.log2_page) - first_page + page_offset] : 0;
					}
				};
				auto load_pages = [&](int x, int* dst)
				{
#pragma unroll
					for (int k = 0; k < TILE_PASSES; ++k)
					{
						const int pos = start + x * TILE + first_row + PASS_ROWS * k;
						dst[k] = (x < num_tiles && pos < cache_end) ? __ldg(page_row + (pos >> params.log2_page)) : 0;
					}
				};
				if constexpr (!TMA_PAGES)
				{
					load_pages(0, pages);
				}

				for (int x = 0; x < num_tiles; ++x)
				{
					const int stage = x % STAGES;
					int next_pages[TILE_PASSES];
					if constexpr (TMA_PAGES)
					{
						fetch_pages(x + TILES_AHEAD);
						load_pages_tma(x, pages);
					}
					else
					{
						load_pages(x + 1, next_pages); // in flight while this tile's copies issue
					}
					if (x >= STAGES)
					{
						ptx::MbarWait(&smem.stage_empty[stage], ((x / STAGES) - 1) & 1);
					}
					const uint32_t k_stage = ptx::SharedAddress(smem.k_stages + stage * STAGE_BYTES), v_stage = ptx::SharedAddress(smem.v_stages + stage * STAGE_BYTES);
					// common tiles (every row cached, page size 1, caches below 4 GB): one shift-add per row, no per-row
					// branches (the producer's instructions take issue slots from the consumers on the same SMSPs)
					if (fast_path && start + x * TILE + TILE <= cache_end)
					{
#pragma unroll
						for (int k = 0; k < TILE_PASSES; ++k)
						{
							const uint32_t offset = ((uint32_t)pages[k] << params.log2_row) + column;
							ptx::CpAsync16(k_stage + first_offset + k * (PASS_ROWS * TILE_ROW_BYTES), params.k_cache + offset, 16);
							ptx::CpAsync16(v_stage + first_offset + k * (PASS_ROWS * TILE_ROW_BYTES), params.v_cache + offset, 16);
						}
					}
					else
#pragma unroll
						for (int k = 0; k < TILE_PASSES; ++k)
						{
							const int tile_row = first_row + PASS_ROWS * k;
							const int pos = start + x * TILE + tile_row;
							const uint32_t stage_offset = tile_row * TILE_ROW_BYTES + ((row_chunk ^ (tile_row & 7)) << 4);
							if (pos < cache_end)
							{
								if (params.offsets_32bit)
								{ // caches below 4 GB: 32-bit offsets (uniform branch)
									const uint32_t offset = ((((uint32_t)pages[k] << params.log2_page) + (uint32_t)(pos & (params.page_size - 1))) << params.log2_row)
										+ (uint32_t)(pair * 128 + row_chunk * 16);
									ptx::CpAsync16(k_stage + stage_offset, params.k_cache + offset, 16);
									ptx::CpAsync16(v_stage + stage_offset, params.v_cache + offset, 16);
								}
								else
								{
									const int64_t offset =
										(((int64_t)pages[k] << params.log2_page) + (pos & (params.page_size - 1))) * params.row_bytes + pair * 128 + row_chunk * 16;
									ptx::CpAsync16(k_stage + stage_offset, params.k_cache + offset, 16);
									ptx::CpAsync16(v_stage + stage_offset, params.v_cache + offset, 16);
								}
							}
							else if (pos >= end)
							{
								ptx::CpAsync16ZeroUnfenced(k_stage + stage_offset, params.k_cache);
								ptx::CpAsync16ZeroUnfenced(v_stage + stage_offset, params.v_cache);
							}
						}
					ptx::CpAsyncMbarArrive(ptx::SharedAddress(&smem.stage_full[stage]));

					if constexpr (TMA_PAGES)
					{
						ptx::NamedBarrierSync<2, PRODUCERS>(); // slot x % PAGE_SLOTS is free for tile x + PAGE_SLOTS
					}
					else
					{
#pragma unroll
						for (int k = 0; k < TILE_PASSES; ++k)
						{
							pages[k] = next_pages[k];
						}
					}
				}

				ptx::CpAsyncWait<0>();
				__syncthreads(); // matches the consumers' end-of-segment barrier
				return true;
			}
		}
		if constexpr (ROLE != 1)
		{
			const int index_row = tid >> 1, index_half = tid & 1;
			const int* page_row = params.page_table + (Offset32)request * params.max_pages;
			const int part = tid & 7;

			// copy issue helpers (per-request kernels: the consumers issue their own copies)
			// K/V: thread -> 16-byte chunk (tid & 7) of rows (tid >> 3) + 16*k: a warp copies 4 whole 128-byte rows.
			// New-token rows come from smem.new_keys / new_values; rows past the range are zeroed.
			const int thread_chunk = tid & 7, thread_row = tid >> 3;
			constexpr int PASS_ROWS = CONSUMERS / 8; // rows per pass
			auto issue_kv = [&](int x, bool with_new)
			{
				const int stage = x % STAGES;
				const int* indices = &smem.page_indices[(x % INDEX_SLOTS) * TILE];
				bool stored_new = false; // stage.shared into a K stage: the wgmma (async proxy) needs a proxy fence
				// every row of the tile cached (pos < min(end, seq)), page size 1, caches below 4 GB: one shift-add
				// per row, no per-row branches (the per-request issue runs from a cold instruction cache, mostly once)
				if (with_new && params.offsets_32bit && params.log2_page == 0 && start + x * TILE + TILE <= min(end, seq))
				{ // (in-loop issues only: the prologue's cold copy of the tile-0 issue stays the plain one, which is faster)
					const uint32_t k_stage = ptx::SharedAddress(smem.k_stages + stage * STAGE_BYTES),
								   v_stage = ptx::SharedAddress(smem.v_stages + stage * STAGE_BYTES);
					const uint32_t column = (uint32_t)(pair * 128 + thread_chunk * 16);
#pragma unroll
					for (int k = 0; k < TILE / PASS_ROWS; ++k)
					{
						const int tile_row = thread_row + PASS_ROWS * k;
						const uint32_t stage_offset = tile_row * TILE_ROW_BYTES + ((thread_chunk ^ (tile_row & 7)) << 4);
						const uint32_t offset = ((uint32_t)indices[tile_row] << params.log2_row) + column;
						ptx::CpAsync16(k_stage + stage_offset, params.k_cache + offset, 16);
						ptx::CpAsync16(v_stage + stage_offset, params.v_cache + offset, 16);
					}
					return;
				}
#pragma unroll
				for (int k = 0; k < TILE / PASS_ROWS; ++k)
				{
					const int tile_row = thread_row + PASS_ROWS * k;
					const int pos = start + x * TILE + tile_row;
					const int swizzle = ((thread_chunk ^ (tile_row & 7)) << 4);
					uint8_t* k_dst = smem.k_stages + stage * STAGE_BYTES + tile_row * TILE_ROW_BYTES + swizzle;
					uint8_t* v_dst = smem.v_stages + stage * STAGE_BYTES + tile_row * TILE_ROW_BYTES + swizzle;
					if (pos < end && pos < seq)
					{
						if (params.offsets_32bit)
						{ // caches below 4 GB: 32-bit offsets (uniform branch)
							const uint32_t offset = ((((uint32_t)indices[tile_row] << params.log2_page) + (uint32_t)(pos & (params.page_size - 1))) << params.log2_row)
								+ (uint32_t)(pair * 128 + thread_chunk * 16);
							ptx::CpAsync16(ptx::SharedAddress(k_dst), params.k_cache + offset, 16);
							ptx::CpAsync16(ptx::SharedAddress(v_dst), params.v_cache + offset, 16);
						}
						else
						{
							const int64_t row = ((int64_t)indices[tile_row] << params.log2_page) + (pos & (params.page_size - 1));
							const int64_t offset = row * params.row_bytes + pair * 128 + thread_chunk * 16;
							ptx::CpAsync16(ptx::SharedAddress(k_dst), params.k_cache + offset, 16);
							ptx::CpAsync16(ptx::SharedAddress(v_dst), params.v_cache + offset, 16);
						}
					}
					else if (pos < end)
					{
						if (with_new)
						{
							*reinterpret_cast<uint4*>(k_dst) =
								*reinterpret_cast<const uint4*>(smem.new_keys + (pos - seq) * TILE_ROW_BYTES + thread_chunk * 16);
							*reinterpret_cast<uint4*>(v_dst) =
								*reinterpret_cast<const uint4*>(smem.new_values + (pos - seq) * TILE_ROW_BYTES + thread_chunk * 16);
							stored_new = true;
						}
					}
					else
					{ // past the range: masked out of S; V must be finite (P = 0 times V)
						*reinterpret_cast<uint4*>(k_dst) = make_uint4(0, 0, 0, 0);
						*reinterpret_cast<uint4*>(v_dst) = make_uint4(0, 0, 0, 0);
					}
				}
				if (Q_LEN == 8 && stored_new)
					ptx::FenceProxyAsync();
			};
			auto issue_index = [&](int y)
			{
				if (index_half == 0 && index_row < TILE && y < num_tiles)
				{
					const int pos = start + y * TILE + index_row;
					if (pos < end && pos < seq)
					{
						ptx::CpAsync4Unfenced(ptx::SharedAddress(&smem.page_indices[(y % INDEX_SLOTS) * TILE + index_row]), page_row + (pos >> params.log2_page));
					}
				}
			};
			// WARP_SPEC: wait for stage `stage` (tile i) and write the block's own new keys / values into it
			auto acquire_stage = [&](int i, int stage)
			{
				ptx::MbarWait(&smem.stage_full[stage], (i / STAGES) & 1);
				return PatchRows<Q_LEN, CONSUMERS>(smem, i, stage, start, seq, end, tid);
			};

			// 1. page indices of the first STAGES-1 tiles; raw q / k / v rows into registers
			int late_tid = tid, late_part = part;       // (re-read after the page-index copies are issued)
			constexpr int QUERY_PASSES = Q_LEN * 16 / PASS_ROWS; // L*16 rows, PASS_ROWS rows per pass
			const bool has_new = end > seq;
			constexpr int NEW_KV_PASSES = (Q_LEN * 4 + PASS_ROWS - 1) / PASS_ROWS; // L*4 rows (k, v of 2 heads), PASS_ROWS rows per pass
			constexpr bool QUERY_DIRECT = Q_LEN == 8 && !WARP_SPEC;
			constexpr bool INDICES_FIRST = !WARP_SPEC;
			{
				if constexpr (!WARP_SPEC)
				{
#pragma unroll
					for (int y = 0; y < STAGES - 1; ++y)
					{
						issue_index(y);
					}
				}
				// the q / new k,v rows (after griddepcontrol.wait, which returns at once on a launch that is not PDL) and
				// the per-call constants (graph inputs)
				auto load_qkv = [&]()
				{
					ptx::PdlWait(); // on a PDL launch qkv (q, new k / v, gate) is the preceding kernel's output; nothing above reads or writes it
					// raw q rows: L*16 rows x 128 B = 8 chunks of 16 B per row
					// (straight-line: no loop branches on the once-path)
					UnrolledThreadFor<Q_LEN * 16 * 8, CONSUMERS>(late_tid,
						[&](int k)
						{
							const int head_row = k >> 3, row_chunk = k & 7;
							const int j = head_row >> 4, query_head = head_row & 15;
							ptx::CpAsync16(ptx::SharedAddress(&smem.QueryStaging()[head_row * 64 + row_chunk * 8]),
								params.qkv + (Offset32)(request * Q_LEN + j) * params.qkv_stride + (16 * pair + query_head) * 64 + row_chunk * 8, 16);
						});
					if (has_new)
					{
						UnrolledThreadFor<Q_LEN * 4 * 8, CONSUMERS>(late_tid,
							[&](int k)
							{
								const int kv_row = k >> 3, row_chunk = k & 7;
								const int kind = kv_row / (2 * Q_LEN), token = (kv_row % (2 * Q_LEN)) >> 1, pair_head = kv_row & 1;
								const int column = (kind == 0 ? params.query_heads : params.query_heads + params.kv_heads) * 64 + (2 * pair + pair_head) * 64 + row_chunk * 8;
								ptx::CpAsync16(
									ptx::SharedAddress(&smem.new_kv_staging[kv_row * 64 + row_chunk * 8]), params.qkv + (Offset32)(request * Q_LEN + token) * params.qkv_stride + column, 16);
							});
					}
				};
				auto load_constants = [&]()
				{
					// small per-call constants: staged with the same group instead of cold loads in the middle of the prologue
					if (late_tid < 8)
					{
						ptx::CpAsync16(ptx::SharedAddress(&smem.inv_freq[late_tid * 4]), params.inv_freq + late_tid * 4, 16);
					}
					else if (late_tid == 8)
					{
						ptx::CpAsync4Unfenced(ptx::SharedAddress(&smem.kv_scales[0]), params.k_scale);
					}
					else if (late_tid == 9)
					{
						ptx::CpAsync4Unfenced(ptx::SharedAddress(&smem.kv_scales[1]), params.v_scale);
					}
					else if (!FLAT && cooperative && late_tid == 10) // the cooperative barrier's flag / epoch, early
					{
						ptx::CpAsync4Unfenced(ptx::SharedAddress(&smem.epoch_copy), params.counters + COOP_EPOCH + request_pair);
					}
					else if (late_tid >= 16 && late_tid < 16 + Q_LEN)
					{
						const int token = late_tid - 16;
						ptx::CpAsync8Unfenced(ptx::SharedAddress(&smem.cache_rows[token]), params.cache_loc + request * Q_LEN + token);
					}
				};
				auto prefetch_gate = [&]()
				{
					if (split == 0)
					{ // warm L2 with the gate rows for whichever CTA finishes last
						UnrolledThreadFor<Q_LEN * 16, CONSUMERS>(late_tid,
							[&](int k)
							{
								const __nv_bfloat16* gate_row = params.qkv + (Offset32)(request * Q_LEN + (k >> 4)) * params.qkv_stride + (params.query_heads + 2 * params.kv_heads) * 64
									+ (16 * pair + (k & 15)) * 64;
								ptx::PrefetchL2(gate_row);
							});
					}
				};
				ptx::CpAsyncCommit();

				{
					load_qkv();
					load_constants();
					ptx::CpAsyncCommit();
					prefetch_gate();
				}

				// 2. K/V of the first STAGES-1 tiles in flight as soon as their page indices land
				// (per-request kernels): wait for the page-index group only (committed first, 256 B); the q / new
				// k,v / constants group (up to 16 KB) may still be in flight while the K/V copies go out
				ptx::CpAsyncWait<INDICES_FIRST ? 1 : 0>();
				ConsumerSync<WARP_SPEC, CONSUMERS>();
				if constexpr (!WARP_SPEC)
				{
					constexpr int PRE_ISSUED = STAGES - 1; // one cp.async group per tile, the loop issues pairs
#pragma unroll
					for (int k = 0; k < STAGES - 1; ++k)
					{ // (unrolled: no loop branches; rolled: one copy of the issue code)
						if (k < PRE_ISSUED && k < num_tiles)
						{
							issue_kv(k, false);
						}
						issue_index(k + STAGES - 1);
						if (k < PRE_ISSUED - 1 || k == STAGES - 2)
						{
							ptx::CpAsyncCommit();
						}
					}
				}
			}

			if constexpr (INDICES_FIRST)
			{ // the q group (all but the STAGES-1 K/V groups just committed), visible to every thread
				ptx::CpAsyncWait<STAGES - 1>();
				ConsumerSync<WARP_SPEC, CONSUMERS>();
			}
			// 3. while they load: RoPE table, queries, the block's new keys / values
			if (params.rope)
			{
				UnrolledThreadFor<Q_LEN * 32, CONSUMERS>(late_tid,
					[&](int k)
					{
						const int j = k >> 5, i = k & 31;
						const float2 cos_sin = attention::RopeCosSin((float)(seq + j), smem.inv_freq[i]);
						smem.rope_cos[k] = cos_sin.x;
						smem.rope_sin[k] = cos_sin.y;
					});
			}
			ConsumerSync<WARP_SPEC, CONSUMERS>();

			const float k_scale = smem.kv_scales[0], v_scale = smem.kv_scales[1];
			const float log2_scale = params.scale_log2 * k_scale;

			if constexpr (QUERY_DIRECT)
			{
				// (q_len 8, QUERY_DIRECT): four threads per query row, 16 dims each (half the passes of the 8-thread
				// layout, two shuffle levels instead of three, one 16-byte e4m3 store); same math per element
				constexpr int DIRECT_ROWS = CONSUMERS / 4; // rows per pass
				constexpr int DIRECT_PASSES = Q_LEN * 16 / DIRECT_ROWS;
				const int dim_block = late_tid & 3;
#pragma unroll
				for (int pass = 0; pass < DIRECT_PASSES; ++pass)
				{
					const int head_row = pass * DIRECT_ROWS + (late_tid >> 2);
					const int j = head_row >> 4, query_head = head_row & 15;
					const uint4 raw_lo = *reinterpret_cast<const uint4*>(&smem.QueryStaging()[head_row * 64 + dim_block * 16]);
					const uint4 raw_hi = *reinterpret_cast<const uint4*>(&smem.QueryStaging()[head_row * 64 + dim_block * 16 + 8]);
					const __nv_bfloat162* bf16_lo = reinterpret_cast<const __nv_bfloat162*>(&raw_lo);
					const __nv_bfloat162* bf16_hi = reinterpret_cast<const __nv_bfloat162*>(&raw_hi);
					float dims[16];
#pragma unroll
					for (int k = 0; k < 4; ++k)
					{
						const float2 floats_lo = __bfloat1622float2(bf16_lo[k]);
						const float2 floats_hi = __bfloat1622float2(bf16_hi[k]);
						dims[2 * k] = floats_lo.x;
						dims[2 * k + 1] = floats_lo.y;
						dims[8 + 2 * k] = floats_hi.x;
						dims[8 + 2 * k + 1] = floats_hi.y;
					}
					float sum_sq = 0.f;
#pragma unroll
					for (int k = 0; k < 16; ++k)
					{
						sum_sq += dims[k] * dims[k];
					}
					sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, 1);
					sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, 2);
					const float rms = rsqrtf(sum_sq * (1.f / 64.f) + 1e-5f);
#pragma unroll
					for (int k = 0; k < 16; ++k)
					{
						dims[k] *= rms;
					}
					if (params.rope)
					{
						RopeFromCosSin<8>(smem, dims, j, dim_block * 8);
					}
					const int kv_head = query_head >> 3, group_head = query_head & 7;
					const int tile_row = j * 8 + group_head, dim_base = dim_block * 16;
					*reinterpret_cast<uint4*>(smem.query_e4m3 + kv_head * 4096 + tile_row * 64 + (((dim_base >> 4) ^ ((tile_row >> 1) & 3)) << 4)) =
						make_uint4(PackF32ToE4m3x4(dims[0], dims[1], dims[2], dims[3]), PackF32ToE4m3x4(dims[4], dims[5], dims[6], dims[7]),
							PackF32ToE4m3x4(dims[8], dims[9], dims[10], dims[11]), PackF32ToE4m3x4(dims[12], dims[13], dims[14], dims[15]));
				}
			}
			else
#pragma unroll
				for (int pass = 0; pass < QUERY_PASSES; ++pass)
				{
					const int head_row = pass * PASS_ROWS + (late_tid >> 3);
					const int j = head_row >> 4, query_head = head_row & 15;
					const uint4 raw_query = *reinterpret_cast<const uint4*>(&smem.QueryStaging()[head_row * 64 + late_part * 8]);
					float dims[8];
					attention::Bf16x8ToF32(raw_query, dims);
					const float rms = attention::RmsScale8(dims);
#pragma unroll
					for (int k = 0; k < 8; ++k)
					{
						dims[k] *= rms;
					}
					if (params.rope)
					{
						RopeFromCosSin<4>(smem, dims, j, late_part * 4);
					}
					// f16 query pre-scaled to log2 units, staged in the (still free) last pipeline stage
					uint4 query_word;
					uint32_t* query_words = reinterpret_cast<uint32_t*>(&query_word);
					// (q_len 8 on sm_90 rounds the query to e4m3: keep it unit-RMS like SGLang does -- pre-scaling it by the
					// kv scale would push it into e4m3's subnormals -- and scale the scores instead)
					const float query_scale = (Q_LEN == 8) ? 1.f : log2_scale;
					const int kv_head = query_head >> 3, group_head = query_head & 7;
#pragma unroll
					for (int k = 0; k < 4; ++k)
					{
						query_words[k] = ptx::PackF16(dims[2 * k] * query_scale, dims[2 * k + 1] * query_scale);
					}
					if constexpr (Q_LEN == 1)
					{
						const uint32_t swap = query_words[1];
						query_words[1] = query_words[2];
						query_words[2] = swap;
					} // (quad order 0, 2, 1, 3)
					if constexpr (WARP_SPEC)
					{ // in place over the raw row (same thread, same 16 bytes)
						*reinterpret_cast<uint4*>(smem.query_vt + head_row * 128 + late_part * 16) = query_word;
					}
					else
					{
						uint8_t* query_stage = (kv_head ? smem.v_stages : smem.k_stages) + (STAGES - 1) * STAGE_BYTES;
						*reinterpret_cast<uint4*>(query_stage + (j * 8 + group_head) * 128 + late_part * 16) = query_word;
					}
				}
			if constexpr (QUERY_DIRECT)
			{
				ptx::FenceProxyAsync(); // the e4m3 q tile (stage.shared) is read by the wgmma after the loop's first barrier
			}

			if (has_new)
			{
#pragma unroll
				for (int pass = 0; pass < NEW_KV_PASSES; ++pass)
				{
					const int kv_row = pass * PASS_ROWS + (late_tid >> 3);
					const bool live = kv_row < Q_LEN * 4;
					const int kind = kv_row / (2 * Q_LEN);
					const int token = (kv_row % (2 * Q_LEN)) >> 1, pair_head = kv_row & 1;
					float dims[8];
					const uint4 raw_kv = live ? *reinterpret_cast<const uint4*>(&smem.new_kv_staging[kv_row * 64 + late_part * 8]) : make_uint4(0, 0, 0, 0);
					attention::Bf16x8ToF32(raw_kv, dims);
					float sum_sq = 0.f;
#pragma unroll
					for (int k = 0; k < 8; ++k)
					{
						sum_sq += dims[k] * dims[k];
					}
					sum_sq = ptx::OctSum(sum_sq); // every lane of the warp (rows of both kinds share warps)
					float inv_scale;
					if (kind == 0)
					{
						const float rms = rsqrtf(sum_sq * (1.f / 64.f) + 1e-5f);
#pragma unroll
						for (int k = 0; k < 8; ++k)
						{
							dims[k] *= rms;
						}
						if (params.rope && live)
						{
							RopeFromCosSin<4>(smem, dims, token, late_part * 4);
						}
						// (MUFU.RCP: no IEEE slow-path call and its branches on the once-path; exact for the power-of-two scales)
						inv_scale = __fdividef(1.f, k_scale);
					}
					else
					{
						inv_scale = __fdividef(1.f, v_scale);
					}
					if (live)
					{
						uint32_t word0 = 0, word1 = 0;
#pragma unroll
						for (int k = 0; k < 4; ++k)
						{
							word0 |= (uint32_t)ToE4m3(dims[k] * inv_scale) << (8 * k);
							word1 |= (uint32_t)ToE4m3(dims[4 + k] * inv_scale) << (8 * k);
						}
						uint8_t* dst = (kind == 0 ? smem.new_keys : smem.new_values) + token * TILE_ROW_BYTES + pair_head * 64 + late_part * 8;
						*reinterpret_cast<uint2*>(dst) = make_uint2(word0, word1);
						const int pos = seq + token;
						if (pos >= start && pos < end)
						{
							const int64_t row = smem.cache_rows[token];
							uint8_t* cache_ptr = const_cast<uint8_t*>(
								CacheRow(kind == 0 ? params.k_cache : params.v_cache, params, row, (2 * pair + pair_head) * 64 + late_part * 8));
							*reinterpret_cast<uint2*>(cache_ptr) = make_uint2(word0, word1);
						}
					}
				}
			}
			ConsumerSync<WARP_SPEC, CONSUMERS>();
			if (!WARP_SPEC && has_new)
			{
				// new-token rows of the tiles already issued (their cached rows are in flight with cp.async)
				for (int x = 0; x < (STAGES - 1) && x < num_tiles; ++x)
				{
					const int stage = x % STAGES;
#pragma unroll
					for (int k = 0; k < TILE / PASS_ROWS; ++k)
					{
						const int tile_row = thread_row + PASS_ROWS * k;
						const int pos = start + x * TILE + tile_row;
						if (pos >= seq && pos < end)
						{
							const int swizzle = ((thread_chunk ^ (tile_row & 7)) << 4);
							*reinterpret_cast<uint4*>(smem.k_stages + stage * STAGE_BYTES + tile_row * TILE_ROW_BYTES + swizzle) =
								*reinterpret_cast<const uint4*>(smem.new_keys + (pos - seq) * TILE_ROW_BYTES + thread_chunk * 16);
							*reinterpret_cast<uint4*>(smem.v_stages + stage * STAGE_BYTES + tile_row * TILE_ROW_BYTES + swizzle) =
								*reinterpret_cast<const uint4*>(smem.new_values + (pos - seq) * TILE_ROW_BYTES + thread_chunk * 16);
						}
					}
				}
				if (Q_LEN == 8)
				{
					ptx::FenceProxyAsync(); // new keys written with stage.shared, read by the QK wgmma
				}
			}

			// consumer state
			constexpr int ROWS_PER_THREAD = (Q_LEN == 1) ? 1 : 2; // rows per thread
			// (lane-0 broadcasts, so ptxas keeps them in uniform registers instead of re-deriving them every tile)
			const int kv_head = __shfl_sync(0xffffffffu, (Q_LEN == 1) ? (warp & 1) : ((warp & 7) >> 2), 0); // L==8: warpgroup = KV head
			const int subtile = __shfl_sync(
				0xffffffffu, (Q_LEN == 1) ? (warp >> 1) : (warp & 3), 0); // L==1: key half; L==8: m-tile (tokens 2*subtile, 2*subtile+1)
			const int warpgroup = kv_head;                                       // named barrier of this warpgroup
			float acc[8][4];
#pragma unroll
			for (int t = 0; t < 8; ++t)
#pragma unroll
				for (int k = 0; k < 4; ++k)
				{
					acc[t][k] = 0.f;
				}
			float row_maxes[ROWS_PER_THREAD], row_sums[ROWS_PER_THREAD];
#pragma unroll
			for (int row = 0; row < ROWS_PER_THREAD; ++row)
			{
				row_maxes[row] = -INFINITY;
				row_sums[row] = 0.f;
			}
			// tiles with no window / causal / range edge skip the per-element mask
			const int interior_lo = (Q_LEN == 1 || !params.window) ? start : max(start, seq + (Q_LEN - 1) - params.window + 1);
			const int interior_hi = __shfl_sync(0xffffffffu, min(end - 1, seq), 0);

			if constexpr (Q_LEN == 1)
			{
				// Q A-fragments (f16, pre-scaled to log2 units) for 4 k-steps of 16 dims: thread holds dims
				// 16*quad_lane + 4*k_step + {0,1} (a0) and + {2,3} (a2); the K B-fragments use the same dims.
				uint32_t q_frags[4][2];
				{
					const uint8_t* query_stage = WARP_SPEC ? smem.query_vt + kv_head * 8 * 128 : (kv_head ? smem.v_stages : smem.k_stages) + (STAGES - 1) * STAGE_BYTES;
					const uint4 chunk_lo = *reinterpret_cast<const uint4*>(query_stage + quad * 128 + 32 * quad_lane);
					const uint4 chunk_hi = *reinterpret_cast<const uint4*>(query_stage + quad * 128 + 32 * quad_lane + 16);
					// (chunk words stored (0, 2, 1, 3): chunk_lo = {ks0 a0, ks1 a0, ks0 a2, ks1 a2}, chunk_hi the same for k_step 2, 3)
					q_frags[0][0] = chunk_lo.x;
					q_frags[0][1] = chunk_lo.y;
					q_frags[1][0] = chunk_lo.z;
					q_frags[1][1] = chunk_lo.w;
					q_frags[2][0] = chunk_hi.x;
					q_frags[2][1] = chunk_hi.y;
					q_frags[3][0] = chunk_hi.z;
					q_frags[3][1] = chunk_hi.w;
				}

				for (int i = 0; i < num_tiles; ++i)
				{
					if constexpr (WARP_SPEC)
					{
						if (acquire_stage(i, i % STAGES))
						{
							ConsumerSync<WARP_SPEC, CONSUMERS>();
						}
					}
					else
					{
						ptx::CpAsyncWait<STAGES - 2>();
						__syncthreads();
						if (i + STAGES - 1 < num_tiles)
						{
							issue_kv(i + STAGES - 1, true);
						}
						issue_index(i + 2 * STAGES - 2);
						ptx::CpAsyncCommit();
					}

					const uint8_t* k_tile = smem.k_stages + (i % STAGES) * STAGE_BYTES;
					const uint8_t* v_tile = smem.v_stages + (i % STAGES) * STAGE_BYTES;
					const int tile_start = start + i * TILE;
					const bool interior = (tile_start >= interior_lo) && (tile_start + TILE - 1 <= interior_hi);
					// warp: kv head kv_head, keys [32*subtile, 32*subtile+32) of the tile
					float s[4][4];
					uint32_t key_words[4][4];
#pragma unroll
					for (int n_tile = 0; n_tile < 4; ++n_tile)
					{
						const int key = 32 * subtile + 8 * n_tile + quad;
						const uint4 key_chunk = *reinterpret_cast<const uint4*>(k_tile + key * TILE_ROW_BYTES + (((kv_head * 4 + quad_lane) ^ (key & 7)) << 4));
						key_words[n_tile][0] = key_chunk.x;
						key_words[n_tile][1] = key_chunk.y;
						key_words[n_tile][2] = key_chunk.z;
						key_words[n_tile][3] = key_chunk.w;
					}
#pragma unroll
					for (int n_tile = 0; n_tile < 4; ++n_tile)
					{ // (unpadded quads; even k-steps -> rows g of se, odd -> rows g+8 of so)
						float scores_even[4] = { 0.f, 0.f, 0.f, 0.f }, scores_odd[4] = { 0.f, 0.f, 0.f, 0.f };
#pragma unroll
						for (int j = 0; j < 2; ++j)
						{
							ptx::MmaF16(scores_even, q_frags[2 * j][0], q_frags[2 * j][1], q_frags[2 * j + 1][0], q_frags[2 * j + 1][1],
								ptx::E4m3x2LowToF16(key_words[n_tile][2 * j]), ptx::E4m3x2HighToF16(key_words[n_tile][2 * j]));
							ptx::MmaF16(scores_odd, q_frags[2 * j][0], q_frags[2 * j][1], q_frags[2 * j + 1][0], q_frags[2 * j + 1][1],
								ptx::E4m3x2LowToF16(key_words[n_tile][2 * j + 1]), ptx::E4m3x2HighToF16(key_words[n_tile][2 * j + 1]));
						}
						s[n_tile][0] = scores_even[0] + scores_odd[2];
						s[n_tile][1] = scores_even[1] + scores_odd[3];
						s[n_tile][2] = 0.f;
						s[n_tile][3] = 0.f;
					}
					if (!interior)
					{
#pragma unroll
						for (int n_tile = 0; n_tile < 4; ++n_tile)
#pragma unroll
							for (int k = 0; k < 2; ++k)
							{
								const int pos = tile_start + 32 * subtile + 8 * n_tile + 2 * quad_lane + k;
								if (pos >= end)
								{
									s[n_tile][k] = -INFINITY;
								}
							}
					}
					float tile_max = -INFINITY;
#pragma unroll
					for (int n_tile = 0; n_tile < 4; ++n_tile)
					{
						tile_max = fmaxf(tile_max, fmaxf(s[n_tile][0], s[n_tile][1]));
					}
					tile_max = ptx::QuadMax(tile_max);
					const float new_max = fmaxf(row_maxes[0], tile_max);
					if (new_max != -INFINITY)
					{
						const float alpha = ptx::Ex2(row_maxes[0] - new_max);
						row_maxes[0] = new_max;
						float tile_sum = 0.f;
#pragma unroll
						for (int n_tile = 0; n_tile < 4; ++n_tile)
#pragma unroll
							for (int k = 0; k < 2; ++k)
							{
								const float p_value = ptx::Ex2(s[n_tile][k] - new_max);
								s[n_tile][k] = p_value;
								tile_sum += p_value;
							}
						row_sums[0] = row_sums[0] * alpha + tile_sum;
#pragma unroll
						for (int t = 0; t < 8; ++t)
						{
							acc[t][0] *= alpha;
							acc[t][1] *= alpha;
						}
#pragma unroll
						for (int k_step = 0; k_step < 2; ++k_step)
						{
							uint32_t b0[8], b1[8];
							LoadVFragments(v_tile, 32 * subtile + 16 * k_step, kv_head, quad, quad_lane, b0, b1);
							const uint32_t a0 = ptx::PackF16(s[2 * k_step][0], s[2 * k_step][1]);
							const uint32_t a2 = ptx::PackF16(s[2 * k_step + 1][0], s[2 * k_step + 1][1]);
#pragma unroll
							for (int t = 0; t < 8; ++t)
							{
								ptx::MmaF16(acc[t], a0, 0u, a2, 0u, b0[t], b1[t]);
							}
						}
					}
					if constexpr (WARP_SPEC)
					{ // this warp is done with the stage
						__syncwarp();
						ptx::MbarArrive(&smem.stage_empty[i % STAGES]);
					}
				}
				ptx::PdlLaunchDependents();
			}
			else
			{
				// L == 8 on sm_90: QK^T with FP8 wgmma straight from the FP8 K tile in shared memory (warpgroup =
				// KV head, 64 rows = 8 tokens x 8 heads, K-major 128B-swizzled B operand), PV on FP8 wgmma from V^T.
				// Softmax with a lazily updated per-row offset; row sums from the ones rows.
				uint32_t q_frags[2][4]; // e4m3 A fragments, k-steps of 32 dims
				if constexpr (!QUERY_DIRECT)
				{
					const int row0 = 16 * subtile + quad, row1 = row0 + 8;
					// (the flat kernel: f16 q staged in place in smem.query_vt, row j*16 + kv_head*8 + g)
					const uint8_t* query0 = smem.query_vt + ((row0 >> 3) * 16 + kv_head * 8 + (row0 & 7)) * 128;
					const uint8_t* query1 = smem.query_vt + ((row1 >> 3) * 16 + kv_head * 8 + (row1 & 7)) * 128;
#pragma unroll
					for (int k_step = 0; k_step < 2; ++k_step)
					{
#pragma unroll
						for (int dim_half = 0; dim_half < 2; ++dim_half)
						{ // dims 32*k_step + 16*dim_half + 4*quad_lane .. +3
							const int dim_offset = (32 * k_step + 16 * dim_half + 4 * quad_lane) * 2;
							const uint2 lo = *reinterpret_cast<const uint2*>(query0 + dim_offset);
							const uint2 hi = *reinterpret_cast<const uint2*>(query1 + dim_offset);
							q_frags[k_step][2 * dim_half] = PackF16ToE4m3x4(lo.x, lo.y);
							q_frags[k_step][2 * dim_half + 1] = PackF16ToE4m3x4(hi.x, hi.y);
						}
					}
					// the A tile for the SS QK^T wgmma
#pragma unroll
					for (int k_step = 0; k_step < 2; ++k_step)
#pragma unroll
						for (int dim_half = 0; dim_half < 2; ++dim_half)
						{
							const int dim_base = 32 * k_step + 16 * dim_half + 4 * quad_lane;
							*reinterpret_cast<uint32_t*>(
								smem.query_e4m3 + kv_head * 4096 + row0 * 64 + (((dim_base >> 4) ^ ((row0 >> 1) & 3)) << 4) + (dim_base & 15)) = q_frags[k_step][2 * dim_half];
							*reinterpret_cast<uint32_t*>(smem.query_e4m3 + kv_head * 4096 + row1 * 64 + (((dim_base >> 4) ^ ((row1 >> 1) & 3)) << 4)
								+ (dim_base & 15)) = q_frags[k_step][2 * dim_half + 1];
						}
					ptx::FenceProxyAsync(); // read by the wgmma after the loop's first barrier
				}
				float offsets[2] = { 0.f, 0.f }; // per-row offsets (log2 units), rows g and g+8
#ifdef SPLIT_KV_ATTENTION_CODE_SPACE_P
				// the code-space form of offsets
				__half2 code_biases[2] = { attention::AsHalf2(attention::CODE_BIAS_NONE), attention::AsHalf2(attention::CODE_BIAS_NONE) };
#endif
				const float scale = log2_scale;      // raw score -> log2 units
				float sum_acc[4] = { 0.f, 0.f, 0.f, 0.f };
				bool first_tile = true;
				// the zero init stays before the loop: ptxas otherwise sinks these moves into the first QK^T
				float* acc_init = &acc[0][0]; // wgmma's pipeline stage (warning C7515: every wgmma of the kernel serialized)
				PinAccumulators(acc_init, sum_acc);

				// transpose roles (warpgroup = head): warp key_block takes keys 16 key_block .. 16 key_block + 15, lane = (q, w) of the ldmatrix fragments
				const int key_block = warp & 3, frag_row = lane >> 2; // (warp: uniform)
				const uint32_t select0 = (frag_row >= 4) ? 0x7531u : 0x6420u, select1 = (frag_row >= 4) ? 0x6420u : 0x7531u;
#ifdef SPLIT_KV_ATTENTION_CODE_SPACE_P
				const int frag_lane = lane & 3;
				const int half_swap = (frag_row >= 4) ? 1 : 0; // rows d + half_swap then d + 1 - half_swap (bank spread)
				// hoisted addressing of the flat kernel's per-thread V^T stores (registers are tight there): V^T row
				// n = 16*d + 2*frag_row + r has swizzle chunk key_block ^ (frag_row & 3) for every d, so the 8 stores per tile are one
				// per-thread base plus immediates
				const uint32_t vt_offset0 = 128 * frag_row + ((key_block ^ (frag_row & 3)) << 4) + 4 * frag_lane + 64 * half_swap;
				const uint32_t vt_offset1 = 128 * frag_row + ((key_block ^ (frag_row & 3)) << 4) + 4 * frag_lane + 64 * (1 - half_swap);
#endif
				// the two ldmatrix rows are key = 16*key_block + 8*(mat & 1) + (lane & 7) with chunk (4*kv_head + 2u + (mat >> 1))
				// ^ (lane & 7)
				const int frag_key = 16 * key_block + 8 * ((lane >> 3) & 1) + (lane & 7);
				const uint32_t v_load_offset = frag_key * TILE_ROW_BYTES + (((4 * kv_head + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
				// the V^T stores as two stmatrix.x4 per thread (instead of eight 4-byte stores). For ldmatrix group u,
				// matrix m = 2*g2 + ab holds, in row j, the 16 key bytes of V^T row 16(2u+g2) + 2j + (ab ^ (j >= 4)) (the same
				// rows and the same half swap for bank spread as the per-thread stores: thread (q, w) supplies row j = w)
				const int store_row = lane & 7, store_matrix = lane >> 3;
				const uint32_t store_offset = 1024 * (store_matrix >> 1) + 128 * store_row + 64 * ((store_matrix & 1) ^ (store_row >> 2)) + ((key_block ^ (store_row & 3)) << 4);
				// (stmatrix in the per-request kernels, faster there; the flat kernel keeps the per-thread stores, where
				// stmatrix is slower)
				// P fragments of the in-flight PV wgmma: kept live (fenced) until the next wgmma wait, so the compiler cannot
				// hand their registers to anything the next tile writes before that
				uint32_t p_frags[2][4] = {
					{ 0u, 0u, 0u, 0u },
					{ 0u, 0u, 0u, 0u }
				};
				// per-tile addressing as loop-carried values instead of re-derived from i every tile: stage and
				// stage_full-barrier phase counters, wgmma descriptors as base + stage offset (the 14-bit address field takes it without
				// a carry: shared memory < 256 KB), the V^T buffer and its descriptor toggled, new-row tiles found once
				int stage_index = 0;
				uint32_t phase = 0u;
				// descriptor low words broadcast from lane 0: a shuffle result is uniform and is not rematerialized, so the
				// bases stay in uniform registers (the high words are constants); +stage*512 / +2 never carry out of the low word
				const uint32_t query_desc_lo =
					__shfl_sync(0xffffffffu, (uint32_t)((ptx::SharedAddress(smem.query_e4m3) + kv_head * 4096) >> 4) | 0x10000u, 0);
				const uint32_t k_desc_base = __shfl_sync(0xffffffffu, (uint32_t)((ptx::SharedAddress(smem.k_stages) + kv_head * 64) >> 4) | 0x10000u, 0);
				const uint64_t query_desc = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | query_desc_lo;
				const uint32_t v_stage_base = ptx::SharedAddress(smem.v_stages);
				uint8_t* vt_current = smem.query_vt + kv_head * 4608;
				const uintptr_t vt_toggle = uintptr_t(smem.query_vt + kv_head * 4608) ^ uintptr_t(smem.query_vt + (2 + kv_head) * 4608);
				uint64_t vt_desc = Swizzle64Descriptor(ptx::SharedAddress(smem.query_vt + kv_head * 4608));
				const uint64_t vt_desc_toggle = vt_desc ^ Swizzle64Descriptor(ptx::SharedAddress(smem.query_vt + (2 + kv_head) * 4608));
				const int first_new = seq > start ? (seq - start) / TILE : 0; // first tile that can hold the block's new rows
				// this head's V tile (stage) -> V^T (FP8, 72 x 64, keys in P-register order: k = 4q + 2h + b for
				// key = 8h + 2q + b within each 16-key block), two ldmatrix.trans (b16 pairs) + byte permutes per thread
				auto transpose_v = [&](int stage, uint8_t* vt_buffer)
				{
					const uint32_t v_stage = v_stage_base + stage * STAGE_BYTES;
#pragma unroll
					for (int frag_group = 0; frag_group < 2; ++frag_group)
					{
						uint32_t frags[4];
						ptx::LdMatrixX4Trans(frags, v_stage + (frag_group ? (v_load_offset ^ 32u) : v_load_offset)); // (group 1 sits 32 B from group 0)
						// r[0], r[1]: dims group 2u (h = 0 / 1), r[2], r[3]: dims group 2u+1
						ptx::StMatrixX4(ptx::SharedAddress(vt_buffer) + store_offset + 2048 * frag_group, ptx::Permute(frags[0], frags[1], select0),
							ptx::Permute(frags[0], frags[1], select1), ptx::Permute(frags[2], frags[3], select0), ptx::Permute(frags[2], frags[3], select1));
					}
				};

				// (WARP_SPEC): the common tiles -- no mask, no new rows (every key before the block's first new
				// position seq) -- are i in [common_first, common_first + common_span], found once; the per-tile test is then one compare, and tile_start, the
				// exact mask test and the new-row patch run only on the rare tiles
				uint32_t common_first = 0x7fffffffu, common_span = 0u;
				if constexpr (WARP_SPEC)
				{
					const int last_cached = min(end - 1, seq - 1);
					const int first_common = (interior_lo - start + TILE - 1) / TILE;
					const int last_start = last_cached - (TILE - 1) - start;
					const int last_common = last_start >= 0 ? last_start / TILE : -1;
					common_first = __shfl_sync(0xffffffffu, last_common >= first_common ? (uint32_t)first_common : 0x7fffffffu, 0);
					common_span = __shfl_sync(0xffffffffu, last_common >= first_common ? (uint32_t)(last_common - first_common) : 0u, 0);
				}
#ifdef SPLIT_KV_ATTENTION_CODE_SPACE_P
				const __half2 code_slope = __float2half2_rn(8.f * scale); // code slope (f16)
#endif
				constexpr int TILE_UNROLL = WARP_SPEC ? 2 : 1; // (pragma arguments are not macro-expanded;
				// plain split-KV with many tiles per CTA gains from the unroll, 1-tile cooperative grids lose)
#pragma unroll(TILE_UNROLL)
				for (int i = 0; i < num_tiles; ++i)
				{
					if constexpr (WARP_SPEC)
					{
						// tile i landed (+ new rows); previous tile's PV of this warpgroup done (its V^T half is free). The two
						// warpgroups (one per KV head) only meet when both must: tile 0 (q staging) and tiles with new rows.
						bool patched;

						ptx::MbarWait(&smem.stage_full[stage_index], phase);
						patched =
							((uint32_t)i - common_first > common_span) && (i >= first_new) && PatchNewRows<Q_LEN, CONSUMERS>(&smem, i, stage_index, start, seq, end, tid);

						if (patched || i == 0)
						{
							ConsumerSync<WARP_SPEC, CONSUMERS>();
						}
						// (FP8 PV: V^T is double-buffered and each warp's wgmma wait already covers the PV that read this tile's
						// buffer, so the tile needs no warpgroup barrier before its transpose)
					}
					else
					{
						ptx::CpAsyncWait<STAGES - 2>();
						__syncthreads(); // tile i landed; previous tile's PV done (V^T free)
					}

					const int stage = stage_index;

#ifdef SPLIT_KV_ATTENTION_CODE_SPACE_P
					if constexpr (WARP_SPEC)
					// SPLIT_KV_ATTENTION_CODE_SPACE_P, WARP_SPEC: QK^T with f16 accumulators, P straight as e4m3 codes (CodeTile), no MUFU
					{
						uint32_t scores[16]; // f16 scores: scores[2 n_tile] = row g, keys 8 n_tile + 2 quad_lane + {0, 1}; scores[2 n_tile + 1] = row g + 8
						IssueQkF16(scores, query_desc, query_desc_lo, k_desc_base + (uint32_t)(stage * (STAGE_BYTES >> 4)));
						// the previous tile's PV is done (it ran across the loop edge): P registers free for the transpose
						ptx::WgmmaWait<1>();
						PinFragments(p_frags);
						{
							float* acc_ptr = &acc[0][0];
							PinAccumulators(acc_ptr, sum_acc);
						}
						uint8_t* vt_buffer = vt_current;
						if (i == 0)
						{
							WriteOnesRows(smem, tid, kv_head);
						}
						{
							const uint32_t v_stage = v_stage_base + stage * STAGE_BYTES;
#pragma unroll
							for (int frag_group = 0; frag_group < 2; ++frag_group)
							{
								uint32_t frags[4];
								ptx::LdMatrixX4Trans(frags, v_stage + (frag_group ? (v_load_offset ^ 32u) : v_load_offset));
#pragma unroll
								for (int dims_group = 0; dims_group < 2; ++dims_group)
								{
									const uint32_t frag_a = frags[2 * dims_group], frag_b = frags[2 * dims_group + 1];
									const uint32_t word0 = ptx::Permute(frag_a, frag_b, select0), word1 = ptx::Permute(frag_a, frag_b, select1);
									*reinterpret_cast<uint32_t*>(vt_buffer + vt_offset0 + 1024 * (2 * frag_group + dims_group)) = word0;
									*reinterpret_cast<uint32_t*>(vt_buffer + vt_offset1 + 1024 * (2 * frag_group + dims_group)) = word1;
								}
							}
						}
						ptx::WgmmaWait<0>();
						ptx::PinU32x16Unfenced(scores);
						PinFragments(p_frags);
						ptx::MbarArrive(&smem.stage_empty[stage]); // K (wgmma) and V (transpose) of the stage are consumed

						const bool common_tile = ((uint32_t)i - common_first <= common_span);
						const int tile_start = start + i * TILE;
						const bool interior = common_tile || ((tile_start >= interior_lo) && (tile_start + TILE - 1 <= interior_hi));
						if (!interior)
						{ // rare: window / causal / range edges -> -inf (f16 0xfc00) in the masked halves
							MaskScoresF16(scores, params.window, seq + 2 * subtile, start, end, tile_start, quad_lane);
						}
						CodeTile(scores, code_slope, first_tile, code_biases, acc, sum_acc, p_frags);
						float* acc_ptr = &acc[0][0];
						PinAccumulators(acc_ptr, sum_acc);
						PinFragments(p_frags);
						ptx::FenceProxyAsync(); // every warp's V^T for this tile written (and visible to the async proxy)
						WarpgroupSync(warpgroup);
						ptx::WgmmaFence();
						ptx::WgmmaE4m3Rs72Split(acc_ptr, sum_acc, p_frags[0], vt_desc);
						ptx::WgmmaE4m3Rs72Split(acc_ptr, sum_acc, p_frags[1], vt_desc + 2);
						ptx::WgmmaCommit();
					}
					else if constexpr (!FLAT)
					// SPLIT_KV_ATTENTION_CODE_SPACE_P, per-request kernels: the flat block's math, with the consumers' own copy
					// issue between QK and V^T
					{
						const int stage = stage_index;
						uint32_t scores[16]; // f16 scores: scores[2 n_tile] = row g, keys 8 n_tile + 2 quad_lane + {0, 1}; scores[2 n_tile + 1] = row g + 8
						IssueQkF16(scores, query_desc, query_desc_lo, k_desc_base + (uint32_t)(stage * (STAGE_BYTES >> 4)));
						if (i + STAGES - 1 < num_tiles)
						{
							issue_kv(i + STAGES - 1, true); // the copies for tile i + STAGES - 1
						}
						issue_index(i + 2 * STAGES - 2);
						ptx::CpAsyncCommit();
						uint8_t* vt_buffer = vt_current;
						if (i == 0)
						{
							WriteOnesRows(smem, tid, kv_head);
						}
						transpose_v(stage, vt_buffer);
						ptx::WgmmaWait<0>();
						ptx::PinU32x16Unfenced(scores);
						PinFragments(p_frags);
						{
							float* acc_ptr = &acc[0][0];
							PinAccumulators(acc_ptr, sum_acc);
						}

						const int tile_start = start + i * TILE;
						const bool interior = (tile_start >= interior_lo) && (tile_start + TILE - 1 <= interior_hi);
						if (!interior)
						{ // rare: window / causal / range edges -> -inf (f16 0xfc00) in the masked halves
							MaskScoresF16(scores, params.window, seq + 2 * subtile, start, end, tile_start, quad_lane);
						}
						CodeTile(scores, code_slope, first_tile, code_biases, acc, sum_acc, p_frags);
						float* acc_ptr = &acc[0][0];
						PinAccumulators(acc_ptr, sum_acc);
						PinFragments(p_frags);
						ptx::FenceProxyAsync(); // every warp's V^T for this tile written (and visible to the async proxy)
						WarpgroupSync(warpgroup);
						ptx::WgmmaFence();
						ptx::WgmmaE4m3Rs72Split(acc_ptr, sum_acc, p_frags[0], vt_desc);
						ptx::WgmmaE4m3Rs72Split(acc_ptr, sum_acc, p_frags[1], vt_desc + 2);
						ptx::WgmmaCommit();
					}
					else
#endif
					{
						float s[32];
						ptx::WgmmaFence();

						const uint32_t k_desc_lo = k_desc_base + (uint32_t)(stage * (STAGE_BYTES >> 4));
						const uint64_t k_desc = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | k_desc_lo;
						const uint64_t k_desc2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (k_desc_lo + 2u);
						const uint64_t query_desc2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (query_desc_lo + 2u);

						ptx::WgmmaE4m3SsScaled<64>(s, query_desc, k_desc, 0);
						ptx::WgmmaE4m3SsScaled<64>(s, query_desc2, k_desc2, 1);

						ptx::WgmmaCommit();
						if (i + STAGES - 1 < num_tiles)
						{
							issue_kv(i + STAGES - 1, true); // the copies for tile i + STAGES - 1
						}
						issue_index(i + 2 * STAGES - 2);
						ptx::CpAsyncCommit();
						// this head's V^T for this tile (PV reads it asynchronously: a double buffer, this tile and the next)
						uint8_t* vt_buffer = vt_current;

						if (i == 0)
						{
							WriteOnesRows(smem, tid, kv_head);
						}

						transpose_v(stage, vt_buffer);
						// (V^T fence + warpgroup barrier just before the first PV wgmma)
						// V^T ready
						ptx::WgmmaWait<0>();
#pragma unroll
						for (int k = 0; k < 32; ++k)
						{
							ptx::PinF32(s[k]);
						}

						PinFragments(p_frags);

						const int tile_start = start + i * TILE;
						const bool interior = (tile_start >= interior_lo) && (tile_start + TILE - 1 <= interior_hi);
						if (!interior)
						{
#pragma unroll
							for (int token_offset = 0; token_offset < 2; ++token_offset)
							{
								const int token_pos = seq + 2 * subtile + token_offset;
								const int visible_lo = params.window ? max(start, token_pos - params.window + 1) : start;
								const int visible_hi = min(end - 1, token_pos);
#pragma unroll
								for (int n_tile = 0; n_tile < 8; ++n_tile)
#pragma unroll
									for (int k = 0; k < 2; ++k)
									{
										const int pos = tile_start + 8 * n_tile + 2 * quad_lane + k;
										if (pos < visible_lo || pos > visible_hi)
										{
											s[4 * n_tile + 2 * token_offset + k] = -INFINITY;
										}
									}
							}
						}
						// (only the per-request kernels run this float-P path: no build has the float-P flat q_len 8 kernel)
						static_assert(!WARP_SPEC && !FLAT, "the q_len 8 float path is per-request only");
						float max_lo = -INFINITY, max_hi = -INFINITY;
#pragma unroll
						for (int n_tile = 0; n_tile < 8; ++n_tile)
						{
							max_lo = fmaxf(max_lo, fmaxf(s[4 * n_tile], s[4 * n_tile + 1]));
							max_hi = fmaxf(max_hi, fmaxf(s[4 * n_tile + 2], s[4 * n_tile + 3]));
						}
						// the threshold check needs no row reduction: any element past the offset + 8 shows in its own thread's
						// partial max; only the (rare) offset move and the first tile reduce over the row's quad
						max_lo *= scale; // scores -> log2 units (scale > 0)
						max_hi *= scale;
						float offset_lo, offset_hi;
						if (first_tile)
						{
							max_lo = ptx::QuadMax(max_lo);
							max_hi = ptx::QuadMax(max_hi);

							offset_lo = (max_lo == -INFINITY) ? 0.f : max_lo;
							offset_hi = (max_hi == -INFINITY) ? 0.f : max_hi;
							offsets[0] = offset_lo;
							offsets[1] = offset_hi;

							first_tile = false;
						}
						else
						{
							offset_lo = offsets[0];
							offset_hi = offsets[1];
							if (__any_sync(0xffffffffu, (max_lo > offsets[0] + 8.f || max_hi > offsets[1] + 8.f)))
							{
								// rare: a score grew past 2^8 relative to the offset -> move the offset up, rescale the state
								max_lo = ptx::QuadMax(max_lo);
								max_hi = ptx::QuadMax(max_hi); // (warp-uniform branch: full-mask shuffles)

								const float new_lo = fmaxf(max_lo, offsets[0]), new_hi = fmaxf(max_hi, offsets[1]);
								const float scale_lo = ptx::Ex2(offsets[0] - new_lo), scale_hi = ptx::Ex2(offsets[1] - new_hi);
								// (the previous tile's PV wgmma completed at this tile's wgmma wait)
#pragma unroll
								for (int t = 0; t < 8; ++t)
								{
									acc[t][0] *= scale_lo;
									acc[t][1] *= scale_lo;
									acc[t][2] *= scale_hi;
									acc[t][3] *= scale_hi;
								}
								sum_acc[0] *= scale_lo;
								sum_acc[1] *= scale_lo;
								sum_acc[2] *= scale_hi;
								sum_acc[3] *= scale_hi; // (FP8 PV: the row sums live here too)
								offsets[0] = new_lo;
								offsets[1] = new_hi;
								offset_lo = new_lo;
								offset_hi = new_hi;
							}
						}
						// P (e4m3, registers, k-steps of 32 permuted keys) x V^T (e4m3, K-major, 72 columns: 64 dims + 8 copies of
						// the row sum) as an asynchronous wgmma; the next tile's wgmma wait covers it before P, o or V^T are reused
#pragma unroll
						for (int k_step = 0; k_step < 2; ++k_step)
						{
							const float* k_scores = s + 16 * k_step;
							p_frags[k_step][0] = PackF32ToE4m3x4(ptx::Ex2(fmaf(k_scores[0], scale, -offset_lo)), ptx::Ex2(fmaf(k_scores[1], scale, -offset_lo)),
								ptx::Ex2(fmaf(k_scores[4], scale, -offset_lo)), ptx::Ex2(fmaf(k_scores[5], scale, -offset_lo)));
							p_frags[k_step][1] = PackF32ToE4m3x4(ptx::Ex2(fmaf(k_scores[2], scale, -offset_hi)), ptx::Ex2(fmaf(k_scores[3], scale, -offset_hi)),
								ptx::Ex2(fmaf(k_scores[6], scale, -offset_hi)), ptx::Ex2(fmaf(k_scores[7], scale, -offset_hi)));
							p_frags[k_step][2] = PackF32ToE4m3x4(ptx::Ex2(fmaf(k_scores[8], scale, -offset_lo)), ptx::Ex2(fmaf(k_scores[9], scale, -offset_lo)),
								ptx::Ex2(fmaf(k_scores[12], scale, -offset_lo)), ptx::Ex2(fmaf(k_scores[13], scale, -offset_lo)));
							p_frags[k_step][3] = PackF32ToE4m3x4(ptx::Ex2(fmaf(k_scores[10], scale, -offset_hi)), ptx::Ex2(fmaf(k_scores[11], scale, -offset_hi)),
								ptx::Ex2(fmaf(k_scores[14], scale, -offset_hi)), ptx::Ex2(fmaf(k_scores[15], scale, -offset_hi)));
							// each half of P goes to the tensor cores as soon as it is packed
							float* acc_ptr = &acc[0][0];
							if (k_step == 0)
							{ // every warp's V^T for this tile written (and visible to the async proxy)
								ptx::FenceProxyAsync();
								WarpgroupSync(warpgroup);
							}
							if (k_step == 0)
							{
								PinAccumulators(acc_ptr, sum_acc);
							}
#pragma unroll
							for (int k = 0; k < 4; ++k)
							{
								ptx::PinU32(p_frags[k_step][k]);
							}
							ptx::WgmmaFence();
							ptx::WgmmaE4m3Rs72Split(acc_ptr, sum_acc, p_frags[k_step], vt_desc + 2 * k_step);

							ptx::WgmmaCommit();
						}
					}

					{
						float* acc_ptr = &acc[0][0];

						// done before the next tile (no wgmma in flight across the loop edge)
						ptx::WgmmaWait<0>();
						PinAccumulators(acc_ptr, sum_acc);
						PinFragments(p_frags);
					}

					if (++stage_index == STAGES)
					{
						stage_index = 0;
						phase ^= 1u;
					}
					vt_current = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vt_current) ^ vt_toggle);
					vt_desc ^= vt_desc_toggle;
				}
				ptx::PdlLaunchDependents();

				ptx::WgmmaWait<0>();

				PinFragments(p_frags);

				{
					float* acc_ptr = &acc[0][0];
					PinAccumulators(acc_ptr, sum_acc);
				}

#ifdef SPLIT_KV_ATTENTION_CODE_SPACE_P
				if constexpr (WARP_SPEC || !FLAT)
				{
					offsets[0] = attention::CodeOffset(code_biases[0]);
					offsets[1] = attention::CodeOffset(code_biases[1]);
				}
#endif
				row_maxes[0] = first_tile ? -INFINITY : offsets[0];
				row_maxes[1] = first_tile ? -INFINITY : offsets[1];
				row_sums[0] = 0.25f * sum_acc[0]; // every lane of the quad holds the full row sum; the epilogue quad-sums
				row_sums[1] = 0.25f * sum_acc[2];
			}

			// merge: rescale to the fixed reference 2^0 and accumulate with FP32 atomics
			bool do_merge = true;
			// warps 2, 3 (second key half) merge their state into warps 0, 1
			if (Q_LEN == 1)
			{
				// they hand it over through shared memory (same heads)
				ptx::CpAsyncWait<0>();
				ConsumerSync<WARP_SPEC, CONSUMERS>();
				float* handoff = reinterpret_cast<float*>(smem.k_stages) + ((warp & 1) * 32 + lane) * 18;
				if (subtile == 1)
				{
					handoff[0] = row_maxes[0];
					handoff[1] = row_sums[0];
#pragma unroll
					for (int t = 0; t < 8; ++t)
					{
						handoff[2 + 2 * t] = acc[t][0];
						handoff[3 + 2 * t] = acc[t][1];
					}
				}
				ConsumerSync<WARP_SPEC, CONSUMERS>();
				if (subtile == 0)
				{
					const float other_max = handoff[0], other_sum = handoff[1];
					const float merged_max = fmaxf(row_maxes[0], other_max);
					const float own_factor = (row_maxes[0] == -INFINITY) ? 0.f : ptx::Ex2(row_maxes[0] - merged_max);
					const float other_factor = (other_max == -INFINITY) ? 0.f : ptx::Ex2(other_max - merged_max);
					row_maxes[0] = merged_max;
					row_sums[0] = row_sums[0] * own_factor + other_sum * other_factor;
#pragma unroll
					for (int t = 0; t < 8; ++t)
					{
						acc[t][0] = acc[t][0] * own_factor + handoff[2 + 2 * t] * other_factor;
						acc[t][1] = acc[t][1] * own_factor + handoff[3 + 2 * t] * other_factor;
					}
				}
				else
				{
					do_merge = false;
				}
			}
			if (do_merge)
			{ // (one branch, not one per row: the post-loop merge runs straight-line from a cold cache)
#pragma unroll
				for (int row = 0; row < ROWS_PER_THREAD; ++row)
				{
					const int token_offset = row & 1;
					const int j = (Q_LEN == 1) ? 0 : 2 * subtile + token_offset;
					const int query_head = kv_head * 8 + quad;
					const float row_sum = ptx::QuadSum(row_sums[row]);
					const float factor = (row_maxes[row] == -INFINITY) ? 0.f : ptx::Ex2(fminf(row_maxes[row], 126.f));
					float* row_ptr = params.workspace + ((Offset32)((request_pair * params.copies + copy) * Q_LEN + j) * 16 + query_head) * 64;
					if constexpr (Q_LEN == 1)
					{
#pragma unroll
						for (int dim_pair = 0; dim_pair < 2; ++dim_pair)
#pragma unroll
							for (int t4 = 0; t4 < 8; t4 += 4)
							{
								ptx::RedAdd(row_ptr + 16 * quad_lane + 8 * dim_pair + t4, acc[t4][2 * token_offset + dim_pair] * factor, acc[t4 + 1][2 * token_offset + dim_pair] * factor,
									acc[t4 + 2][2 * token_offset + dim_pair] * factor, acc[t4 + 3][2 * token_offset + dim_pair] * factor);
							}
					}
					else
					{
						// 16-byte atomics (half the L2 atomic operations of 8-byte ones): lane pairs (quad_lane, quad_lane ^ 1) swap halves so
						// each lane holds 4 consecutive dims: even quad_lane keeps t even, odd quad_lane keeps t odd (dims 8t +
						// 4(quad_lane >> 1) + 0..3)
						const bool odd = quad_lane & 1;
#pragma unroll
						for (int t = 0; t < 8; t += 2)
						{
							// mine: (t, 2 quad_lane .. + 1) and (t+1, same); partner's: same t's at 2(quad_lane^1)..
							const float a0 = acc[t][2 * token_offset] * factor, a1 = acc[t][2 * token_offset + 1] * factor;
							const float b0 = acc[t + 1][2 * token_offset] * factor, b1 = acc[t + 1][2 * token_offset + 1] * factor;
							// even lane sends its t+1 pair, odd lane sends its t pair
							const float send0 = odd ? a0 : b0, send1 = odd ? a1 : b1;
							const float recv0 = __shfl_xor_sync(0xffffffffu, send0, 1), recv1 = __shfl_xor_sync(0xffffffffu, send1, 1);
							// even lane: t (dims 2 quad_lane, + 1, then the partner's); odd lane: t+1 (the partner's, then
							// mine) -- selects,
							// one atomic, no branch
							ptx::RedAdd(row_ptr + 8 * (t + (odd ? 1 : 0)) + 4 * (quad_lane >> 1), odd ? recv0 : a0, odd ? recv1 : a1, odd ? b0 : recv0,
								odd ? b1 : recv1);
						}
					}
					if (quad_lane == 0)
					{
						ptx::RedAdd(params.row_sums + ((request_pair * params.copies + copy) * Q_LEN + j) * 16 + query_head, row_sum * factor);
					}
				}
			}
			// (last-CTA finalizes): no per-thread fences; one acq_rel atomic by thread 0 after the CTA barrier
			// releases every thread's atomic adds (cumulativity through bar.sync) and acquires the
			// others' for the last CTA's reads; the same for the cooperative grids (the barrier's arrive is an acq_rel
			// atomic after a CTA barrier)
			ConsumerSync<WARP_SPEC, CONSUMERS>();
			if ((FLAT && (Q_LEN == 8)) && cooperative)
			{
				// flat cooperative mode: every request is finalized after all CTAs have merged all their segments
			}
			else if (!FLAT && cooperative)
			{
				// all splits of this (request, kv pair) are resident: wait for every split's merge, then each
				// CTA finalizes its own slice of the rows (instead of one CTA doing all of them)
				// (the slice arithmetic first: it does not depend on the merge, so its divisions leave the barrier's chain)
				const int split_idx = (int)blockIdx.x;
				int live_splits = DivideViaFloat(n_keys + chunk - 1, chunk); // splits with keys
				int rows_per_cta = DivideViaFloat(Q_LEN * 16 + live_splits - 1, live_splits);      // rows per CTA
				// keep both divisions above the barrier wait (ptxas otherwise sinks them below the spin, where
				// they are first used, after the poll); volatile asm keeps program order
				ptx::PinI32Unfenced(live_splits, rows_per_cta);
				if (tid == 0)
				{
					const int epoch = smem.epoch_copy; // (read in the prologue)
					CooperativeArrive(params.counters + ((epoch & 1) ? COOP_COUNTER_ODD : COOP_COUNTER_EVEN) + request_pair,
						params.counters + ((epoch & 1) ? COOP_COUNTER_EVEN : COOP_COUNTER_ODD) + request_pair, params.counters + COOP_EPOCH + request_pair, epoch,
						end - start, n_keys);
				}
				ConsumerSync<WARP_SPEC, CONSUMERS>();
				const int slice_start = split_idx * rows_per_cta, slice_end = min(Q_LEN * 16, slice_start + rows_per_cta);
				const int part = tid & 7;
				for (int pass_row = slice_start; pass_row < slice_end; pass_row += CONSUMERS / 8)
				{ // warp-uniform trip count (shuffles below)
					const int head_row = pass_row + (tid >> 3);
					const bool active = head_row < slice_end;
					const int j = active ? head_row >> 4 : 0, query_head = active ? head_row & 15 : 0;
					const uint4 gate_raw = active ? *GateWord<Q_LEN>(params, request, j, pair, query_head, part) : make_uint4(0, 0, 0, 0);
					float sums[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
					float row_sum = 0.f;
					SumCopies<Q_LEN>(params, request_pair, j, query_head, part, active, sums, row_sum);
					const uint4 out_word = GatedOutput8(sums, row_sum > 0.f ? __fdividef(v_scale, row_sum) : 0.f, gate_raw);
					if (active)
					{
						*OutWord<Q_LEN>(params, request, j, pair, query_head, part) = out_word;
					}
				}
			}
			else
			{
				if (tid == 0)
				{
					const int own_keys = end - start;
					const int old = ptx::AtomicAddAcqRel(params.counters + request_pair, own_keys);

					smem.is_last_cta = (old + own_keys == n_keys);
				}
				ConsumerSync<WARP_SPEC, CONSUMERS>();
				if (smem.is_last_cta)
				{
					// last CTA: sum the copies, normalize, rmsnorm * sigmoid(gate), store; reset the workspace
					if (params.copies == 1)
					{
						FinalizeOneCopy<Q_LEN, CONSUMERS>(params, request, pair, request_pair, v_scale);
					}
					else
					{
						const int part = tid & 7;
						for (int head_row = tid >> 3; head_row < Q_LEN * 16; head_row += CONSUMERS / 8)
						{
							const int j = head_row >> 4, query_head = head_row & 15;
							float sums[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
							float row_sum = 0.f;
							// gate row in flight with the copies (one L2 round trip per row instead of two)
							const uint4 gate_raw = *GateWord<Q_LEN>(params, request, j, pair, query_head, part);
							SumCopies<Q_LEN>(params, request_pair, j, query_head, part, true, sums, row_sum);
							*OutWord<Q_LEN>(params, request, j, pair, query_head, part) =
								GatedOutput8(sums, row_sum > 0.f ? __fdividef(v_scale, row_sum) : 0.f, gate_raw);
						}
					}
					if (tid == 0)
					{
						params.counters[request_pair] = 0;
					}
				}
			}
			__syncthreads(); // shared memory is reused by the next segment
		}
		return true;
	}

	// Flat grids whose CTAs are all resident: once every CTA has merged all its segments (grid-wide count),
	// each CTA finalizes its own slice of all requests' rows (sum the copies, normalize, rmsnorm * gate, store,
	// zero the workspace). Runs on the CONSUMERS consumer threads; the last arrival zeroes the other parity's counter.
	template<int Q_LEN, int CONSUMERS>
	__device__ __forceinline__ void FlatFinalize(const Params& params, const int* epoch_copy)
	{
		const int tid = threadIdx.x;
		ptx::PdlWait(); // on a PDL launch, a CTA without segments has not waited yet (the gate rows are qkv)
		const int grid_size = gridDim.x * gridDim.y * gridDim.z;
		const int cta = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
		// (thread 0's acq_rel arrive releases the CTA's atomic adds)
		ConsumerSync<true, CONSUMERS>();
		if (tid == 0)
		{
			ptx::CpAsyncWait<0>(); // the epoch (copied at kernel start)
			const int epoch = *reinterpret_cast<const volatile int*>(epoch_copy);
			CooperativeArrive(
				params.counters + FLAT_COUNTER + (epoch & 1), params.counters + FLAT_COUNTER + ((epoch & 1) ^ 1), params.counters + FLAT_EPOCH, epoch, 1, grid_size);
		}
		ConsumerSync<true, CONSUMERS>();
		const int pairs = params.kv_heads >> 1;
		const int rows = params.batch * pairs * Q_LEN * 16;
		const int rows_per_cta = DivideViaFloat(rows + grid_size - 1, grid_size);
		const int slice_start = cta * rows_per_cta, slice_end = min(rows, slice_start + rows_per_cta);
		const float v_scale = __ldg(params.v_scale);
		const int part = tid & 7;
		for (int pass_row = slice_start; pass_row < slice_end; pass_row += CONSUMERS / 8)
		{ // warp-uniform trip count (shuffles below)
			const int global_row = pass_row + (tid >> 3);
			const bool active = global_row < slice_end;
			const int request_pair = active ? global_row / (Q_LEN * 16) : 0, head_row = active ? global_row % (Q_LEN * 16) : 0;
			const int j = head_row >> 4, query_head = head_row & 15;
			const int request = (pairs == 1) ? request_pair : DivideViaFloat(request_pair, pairs), pair = request_pair - request * pairs;
			const uint4 gate_raw = active ? *GateWord<Q_LEN>(params, request, j, pair, query_head, part) : make_uint4(0, 0, 0, 0);
			float sums[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
			float row_sum = 0.f;
			SumCopies<Q_LEN>(params, request_pair, j, query_head, part, active, sums, row_sum);
			const uint4 out_word = GatedOutput8(sums, row_sum > 0.f ? __fdividef(v_scale, row_sum) : 0.f, gate_raw);
			if (active)
			{
				*OutWord<Q_LEN>(params, request, j, pair, query_head, part) = out_word;
			}
		}
	}

	// Flat partition: the CTA's segments of real key range [key_start, key_end), one per request, into smem.segments / num_segments.
	template<class Layout>
	__device__ __forceinline__ void BuildSegmentList(Layout& smem, int batch, int key_start, int key_end)
	{
		int request = 0, count = 0;
		while (smem.key_sums[request + 1] <= key_start)
		{
			++request;
		}
		for (; request < batch && smem.key_sums[request] < key_end && count < MAX_SEGMENTS; ++request)
		{
			smem.segments[count][0] = request;
			smem.segments[count][1] = max(key_start, smem.key_sums[request]) - smem.key_sums[request];
			smem.segments[count][2] = min(key_end, smem.key_sums[request + 1]) - smem.key_sums[request];
			++count;
		}
		smem.num_segments = count;
	}

	template<int Q_LEN, bool FLAT, int MODE = 0>
	__global__ void __launch_bounds__(Config<Q_LEN, FLAT>::CTA_THREADS, Config<Q_LEN, FLAT>::MIN_CTAS_PER_SM) SplitKvAttentionKernel(const __grid_constant__ Params params)
	{
		extern __shared__ __align__(1024) uint8_t smem_raw[];
		// 1024-byte aligned base: the 128B-swizzled tiles must start on swizzle-pattern boundaries (wgmma)
		Smem<Q_LEN, FLAT>& smem = *reinterpret_cast<Smem<Q_LEN, FLAT>*>(smem_raw + attention::PadTo1024(ptx::SharedAddress(smem_raw)));
		const int pair = blockIdx.z;
		if constexpr (!FLAT)
		{
			// grid (n_splits, B): request b, split s of its window / context
			const int split = blockIdx.x, request = blockIdx.y;
			const int real_seq = __ldg(params.seq_lens + request);
			const int seq = real_seq;
			for (;;)
			{
				const int first_key = params.window ? max(0, seq + 1 - params.window) : 0;
				const int n_keys = seq + Q_LEN - first_key;
				// whole tiles per split (the per-CTA tile count is what costs); trailing splits may get no keys: they skip
				// the workspace merge (the merge counts keys, the cooperative finalize counts the splits with keys).
				// ceil(2^32 / n_splits) from the host (exact for ceil_tiles < 2^20, n_splits <= 1024): one IMAD.HI instead of the
				// ~20-instruction division on the once-path
				const int ceil_tiles = ((n_keys + 63) >> 6) + params.n_splits - 1;
				const int chunk = (params.split_reciprocal ? (int)__umulhi((unsigned)ceil_tiles, params.split_reciprocal) : ceil_tiles) << 6;
				int start = first_key + split * chunk;
				int end = min(seq + Q_LEN, start + chunk);
				if (start >= end)
				{
					return;
				}
				if (Segment<Q_LEN, FLAT, 0, MODE>(params, smem, request, pair, split == 0, start, end, seq, n_keys, split - DivideViaFloat(split, params.copies) * params.copies,
						chunk,
						seq,
						false
						))
				{
					return;
				}
			}
		}
		else
		{
			// flat kernels (the per-request loop above never falls through)
			if constexpr (Q_LEN == 8)
			{
				if (params.cooperative && threadIdx.x == 0)
				{ // the grid barrier's epoch, long before it is needed
					ptx::CpAsync4Unfenced(ptx::SharedAddress(&smem.epoch_copy), params.counters + FLAT_EPOCH);
					ptx::CpAsyncCommit();
				}
			}
			// grid (G): CTA c takes keys [c*T/G, (c+1)*T/G) of all requests' keys laid end to end (equal work)
			// warp 0 computes the key range and the segment list right after its prefix sums (one request per lane)
			constexpr bool WARP_PARTITION = Q_LEN == 1; // (compile time: no run-time branch in the main flow)
			// every request boundary costs a CTA that crosses it a whole extra segment (q staging, pipeline refill,
			// merge), so the shares are cut in a virtual key space with GAP_KEYS keys inserted before each
			// request after the first, then mapped back (a CTA crossing a boundary gets GAP_KEYS fewer real keys)
			constexpr int GAP_KEYS = (Q_LEN == 8) ? 600 : 400; // what an extra segment costs, counted in keys
			// virtual -> real key position: the last request whose virtual start is <= v
			auto to_real_key = [&](int virtual_key) -> int
			{
				int low = 0, high = params.batch - 1;
				while (low < high)
				{
					const int mid = (low + high + 1) >> 1;
					if (smem.key_sums[mid] + mid * GAP_KEYS <= virtual_key)
					{
						low = mid;
					}
					else
					{
						high = mid - 1;
					}
				}
				return min(virtual_key - low * GAP_KEYS, smem.key_sums[low + 1]);
			};
			if constexpr (Q_LEN == 1)
			{
				if (threadIdx.x == 32)
				{ // the first segment's stage barriers (segment skips its init for that segment)
					for (int stage = 0; stage < Config<Q_LEN, FLAT>::STAGES; ++stage)
					{
						ptx::MbarInit(&smem.stage_full[stage], Config<Q_LEN, FLAT>::PRODUCERS);
						ptx::MbarInit(&smem.stage_empty[stage], Config<Q_LEN, FLAT>::CONSUMERS);
					}
					ptx::FenceMbarrierInit();
				}
			}
			if (threadIdx.x < 32)
			{
				int running_keys = 0;
				int last_sum = 0, last_keys = 0, last_seq = 0;
				for (int pass_start = 0; pass_start < params.batch; pass_start += 32)
				{
					const int request = pass_start + (int)threadIdx.x;
					int num_keys = 0;
					if (request < params.batch)
					{
						const int seq = __ldg(params.seq_lens + request);
						const int first_key = params.window ? max(0, seq + 1 - params.window) : 0;
						num_keys = seq + Q_LEN - first_key;
						last_seq = seq;
					}
					int inclusive = num_keys;
#pragma unroll
					for (int shift = 1; shift < 32; shift <<= 1)
					{
						const int shifted = __shfl_up_sync(0xffffffffu, inclusive, shift);
						if ((int)threadIdx.x >= shift)
						{
							inclusive += shifted;
						}
					}
					if (request < params.batch)
					{
						smem.key_sums[request + 1] = running_keys + inclusive;
					}
					running_keys += __shfl_sync(0xffffffffu, inclusive, 31);
					last_sum = inclusive;
					last_keys = num_keys;
				}
				if (threadIdx.x == 0)
				{
					smem.key_sums[0] = 0;
				}
				if (WARP_PARTITION && params.batch > 32)
				{ // many requests: the generic partition by lane 0 (after the whole prefix sum)
					__syncwarp();
					if (threadIdx.x == 0)
					{
						const int64_t virtual_keys = (int64_t)smem.key_sums[params.batch] + (int64_t)(params.batch - 1) * GAP_KEYS;
						int key_start = (int)((int64_t)blockIdx.x * virtual_keys / gridDim.x),
							key_end = (int)((int64_t)(blockIdx.x + 1) * virtual_keys / gridDim.x);
						key_start = to_real_key(key_start);
						key_end = to_real_key(key_end);
						BuildSegmentList(smem, params.batch, key_start, key_end);
						smem.cta_key_start = key_start;
						smem.cta_key_end = key_end;
					}
				}
				else if (WARP_PARTITION)
				{ // (one iteration above: lane b holds key_sums[b + 1] = last_sum, key_sums[b] = last_sum - last_keys; lanes >= B: n = 0)
					const unsigned all_lanes = 0xffffffffu;
					const int lane = (int)threadIdx.x;
					const int exclusive = last_sum - last_keys;
					const int64_t virtual_keys = (int64_t)__shfl_sync(all_lanes, last_sum, 31) + (int64_t)(params.batch - 1) * GAP_KEYS;
					const int cta = blockIdx.x, grid_size = gridDim.x;
					int key_start = (int)((int64_t)cta * virtual_keys / grid_size), key_end = (int)((int64_t)(cta + 1) * virtual_keys / grid_size);
					// virtual -> real: the last request whose virtual start (key_sums[b] + b * GAP_KEYS) is <= v
					const int virtual_start = exclusive + lane * GAP_KEYS;
					const unsigned start_mask = __ballot_sync(all_lanes, lane < params.batch && virtual_start <= key_start);
					const unsigned end_mask = __ballot_sync(all_lanes, lane < params.batch && virtual_start <= key_end);
					const int start_request = 31 - __clz(start_mask), end_request = 31 - __clz(end_mask); // (lane 0 always qualifies: virtual start 0)
					const int start_limit = __shfl_sync(all_lanes, last_sum, start_request), end_limit = __shfl_sync(all_lanes, last_sum, end_request);
					key_start = min(key_start - start_request * GAP_KEYS, start_limit);
					key_end = min(key_end - end_request * GAP_KEYS, end_limit);
					// segment list: the requests with key_sums[b + 1] > key_start and key_sums[b] < key_end (a contiguous run of lanes)
					const bool in_range = lane < params.batch && last_sum > key_start && exclusive < key_end;
					const unsigned range_mask = __ballot_sync(all_lanes, in_range);
					const int rank = __popc(range_mask & ((1u << lane) - 1u));
					if (in_range && rank < MAX_SEGMENTS)
					{
						smem.segments[rank][0] = lane;
						smem.segments[rank][1] = max(key_start, exclusive) - exclusive;
						smem.segments[rank][2] = min(key_end, last_sum) - exclusive;
					}
					if (lane == 0)
					{
						smem.num_segments = min(__popc(range_mask), MAX_SEGMENTS);
						smem.cta_key_start = key_start;
						smem.cta_key_end = key_end;
					}
					if (range_mask != 0u && key_start < key_end)
					{ // the first segment's first STAGES tiles of page indices toward L2
						const int first_request = __ffs(range_mask) - 1;
						const int first_seq = __shfl_sync(all_lanes, last_seq, first_request), first_excl = __shfl_sync(all_lanes, exclusive, first_request),
								  first_incl = __shfl_sync(all_lanes, last_sum, first_request);
						const int first_key = params.window ? max(0, first_seq + 1 - params.window) : 0;
						const int range_start = max(key_start, first_excl) - first_excl + first_key, range_end = min(key_end, first_incl) - first_excl + first_key;
						const int cached_end = min(min(range_end, first_seq), range_start + Config<Q_LEN, FLAT>::STAGES * TILE);
						if (cached_end > range_start)
						{
							const long long first_entry = (long long)first_request * params.max_pages + (range_start >> params.log2_page);
							const long long last_entry = (long long)first_request * params.max_pages + ((cached_end - 1) >> params.log2_page);
							const long long first_line = first_entry >> 5, last_line = last_entry >> 5; // 128-byte lines of int32 page indices
							if (first_line + lane <= last_line)
							{
								ptx::PrefetchL2(params.page_table + ((first_line + lane) << 5));
							}
						}
					}
				}
			}
			__syncthreads();
			const int64_t total_keys = smem.key_sums[params.batch];
			const int64_t virtual_keys = total_keys + (int64_t)(params.batch - 1) * GAP_KEYS;
			const int cta = blockIdx.x, grid_size = gridDim.x;
			int key_start, key_end;
			if constexpr (WARP_PARTITION)
			{ // (computed by warp 0)
				key_start = smem.cta_key_start;
				key_end = smem.cta_key_end;
			}
			else
			{
				key_start = (int)((int64_t)cta * virtual_keys / grid_size);
				key_end = (int)((int64_t)(cta + 1) * virtual_keys / grid_size);
			} // (a float estimate plus correction, without the 64-bit division call, is slower)

			if (!WARP_PARTITION)
			{ // virtual -> real key positions
				key_start = to_real_key(key_start);
				key_end = to_real_key(key_end);
			}
			if (key_start >= key_end)
			{
				if constexpr (Q_LEN == 8)
				{
					if (params.cooperative)
					{ // still part of the grid-wide finalize
						if (threadIdx.x < Config<Q_LEN, FLAT>::CONSUMERS)
						{
							FlatFinalize<Q_LEN, Config<Q_LEN, FLAT>::CONSUMERS>(params, &smem.epoch_copy);
						}
					}
				}
				return;
			}

			// segment list in shared memory (keeps the per-segment loop state out of registers)
			if (threadIdx.x == 0 && !WARP_PARTITION)
			{
				BuildSegmentList(smem, params.batch, key_start, key_end);
			}
			if (!WARP_PARTITION)
			{
				__syncthreads(); // (warp 0 wrote the list before the barrier above)
			}
			const int num_segments = smem.num_segments;
			auto run_segments = [&](auto role)
			{
				constexpr int ROLE = decltype(role)::value;
#pragma unroll 1
				for (int k = 0; k < num_segments; ++k)
				{
					const int request = smem.segments[k][0];
					const int seq = __ldg(params.seq_lens + request);
					const int first_key = params.window ? max(0, seq + 1 - params.window) : 0;
					const int n_keys = seq + Q_LEN - first_key;
					const int range_start = smem.segments[k][1] + first_key, range_end = smem.segments[k][2] + first_key;

					if (range_start < range_end)
					{
						Segment<Q_LEN, FLAT, ROLE>(
							params, smem, request, pair, range_start == first_key, range_start, range_end, seq, n_keys, cta - DivideViaFloat(cta, params.copies) * params.copies, 0, 0, Q_LEN == 1 && k == 0
						);
					}
				}
				// the producer leaves with its copies landed
			};
			// separate code for the two roles, so the producer warpgroup can hand its registers to the consumers
			if (threadIdx.x >= Config<Q_LEN, FLAT>::CONSUMERS)
			{
				ptx::SetMaxNRegDec<Config<Q_LEN, FLAT>::PRODUCER_REGS>();
				run_segments(std::integral_constant<int, 1>());
			}
			else
			{
				ptx::SetMaxNRegInc<Config<Q_LEN, FLAT>::CONSUMER_REGS>();
				run_segments(std::integral_constant<int, 2>());
				if constexpr (Q_LEN == 8)
				{
					if (params.cooperative)
					{
						FlatFinalize<Q_LEN, Config<Q_LEN, FLAT>::CONSUMERS>(params, &smem.epoch_copy);
					}
				}
			}
		}
	}
} // namespace

// Only the dispatched instantiations are built: SPLIT_KV_ATTENTION_DECODE_MODES / SPLIT_KV_ATTENTION_VERIFY_MODES select them per q_len, bit m (odd m < 16) = the
// per-request SplitKvAttentionKernel<L, false, m>, bit 16 = the flat SplitKvAttentionKernel<L, true>. Modes: plain 1 / cooperative
// 3.
// A mode that is not built makes Launch return false (see the file header).
#ifndef SPLIT_KV_ATTENTION_DECODE_MODES
#define SPLIT_KV_ATTENTION_DECODE_MODES 0u
#endif
#ifndef SPLIT_KV_ATTENTION_VERIFY_MODES
#define SPLIT_KV_ATTENTION_VERIFY_MODES 0u
#endif
typedef void (*KernelFn)(const Params);
template<int Q_LEN, bool FLAT, int MODE>
KernelFn BuiltKernel()
{
	constexpr unsigned MASK = Q_LEN == 1 ? (unsigned)(SPLIT_KV_ATTENTION_DECODE_MODES) : (unsigned)(SPLIT_KV_ATTENTION_VERIFY_MODES);
	if constexpr (((MASK >> (FLAT ? 16 : MODE)) & 1u) != 0u)
	{
		return SplitKvAttentionKernel<Q_LEN, FLAT, MODE>;
	}
	else
	{
		return nullptr;
	}
}

template<int Q_LEN>
bool Launch(const Params& params, dim3 grid, cudaStream_t stream, bool pdl)
{
	static bool init = false;
	const int flat_smem = (int)sizeof(Smem<Q_LEN, true>) + 1024;
	static int request_smem = 0;
	static KernelFn kernels[16] = {};
	static KernelFn flat_kernel = nullptr;
	static int occupancy[16], flat_occupancy = 0, sm_count = 0;
	if (!init)
	{
		int device;
		cudaGetDevice(&device);
		cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device);
		request_smem = (int)sizeof(Smem<Q_LEN, false>) + 1024;
		kernels[1] = BuiltKernel<Q_LEN, false, 1>();
		kernels[3] = BuiltKernel<Q_LEN, false, 3>();
		flat_kernel = BuiltKernel<Q_LEN, true, 0>();
		for (const int mode : { 1, 3 })
		{
			if (kernels[mode])
			{
				cudaFuncSetAttribute(kernels[mode], cudaFuncAttributeMaxDynamicSharedMemorySize, request_smem);
				cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy[mode], kernels[mode], Config<Q_LEN, false>::CTA_THREADS, request_smem);
			}
		}
		if (flat_kernel)
		{
			cudaFuncSetAttribute(flat_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, flat_smem);
			cudaOccupancyMaxActiveBlocksPerMultiprocessor(&flat_occupancy, flat_kernel, Config<Q_LEN, true>::CTA_THREADS, flat_smem);
		}
		init = true;
	}
	const int smem_bytes = params.flat ? flat_smem : request_smem;
	Params launch_params = params;
	const long long num_ctas = (long long)grid.x * grid.y * grid.z;
	KernelFn kernel;
	if (params.flat)
	{
		// the cooperative finalize waits for every CTA: only when the whole grid is resident
		if (launch_params.cooperative && num_ctas > (long long)flat_occupancy * sm_count)
		{
			launch_params.cooperative = 0;
		}
		kernel = flat_kernel;
	}
	else
	{
		int mode = launch_params.cooperative ? 3 : 1;
		// the instance actually launched must hold the whole grid, else its cooperative wait would run to the trap at 2^24 polls
		if (launch_params.cooperative && (!kernels[mode] || num_ctas > (long long)occupancy[mode] * sm_count))
		{
			launch_params.cooperative = 0;
			mode &= ~2;
		}
		kernel = kernels[mode];
	}
	if (kernel == nullptr)
	{
		return false; // launch mode not built in this extension (nothing enqueued)
	}
	// pdl: programmatic stream serialization, this grid may start while the preceding kernel finishes; the kernel waits
	// with griddepcontrol.wait before reading qkv (the wait returns at once when pdl is false)
	OKC_CUDA_CHECK(okc::Launch(
		kernel, okc::LaunchSpec{ grid, dim3(params.flat ? Config<Q_LEN, true>::CTA_THREADS : Config<Q_LEN, false>::CTA_THREADS), static_cast<u64>(smem_bytes), stream, pdl }, launch_params));
	return true;
}

// attention/split_kv_attention_binding.cu
// Torch binding of the split-KV kernels: split_kv_attention_run() derives the kernel parameters from the tensors, then
// Launch<L> picks and launches the mode. It returns false when this build lacks that mode; nothing was enqueued then.
// Compiled once per build, each with its own SPLIT_KV_ATTENTION_DECODE_MODES / SPLIT_KV_ATTENTION_VERIFY_MODES.

bool split_kv_attention_run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache,
	torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out,
	torch::Tensor workspace, torch::Tensor row_sums, torch::Tensor counters, int64_t batch, int64_t q_len, int64_t query_heads, int64_t kv_heads, int64_t page_size,
	int64_t window, int64_t rope, int64_t n_splits, int64_t flat, int64_t copies, double scale_log2, bool cooperative, bool pdl)
{
	Params params;
	attention::SetCallTensors(params, qkv, seq_lens, cache_loc, k_cache, v_cache, page_table, k_scale, v_scale, out);
	params.inv_freq = inv_freq.data_ptr<float>();
	params.workspace = workspace.data_ptr<float>();
	params.row_sums = row_sums.data_ptr<float>();
	params.counters = counters.data_ptr<int>();
	params.batch = (int)batch;
	params.query_heads = (int)query_heads;
	params.kv_heads = (int)kv_heads;
	params.page_size = (int)page_size;
	params.log2_page = 0;
	while ((1 << params.log2_page) < page_size)
	{
		++params.log2_page;
	}
	params.window = (int)window;
	params.rope = (int)rope;
	params.n_splits = (int)n_splits;
	params.flat = (int)flat;
	params.copies = (int)copies;
	params.split_reciprocal = n_splits >= 2 ? (unsigned)(((1ull << 32) + (uint64_t)n_splits - 1) / (uint64_t)n_splits) : 0u;
	params.qkv_stride = (int)qkv.size(-1);
	params.row_bytes = (int)(kv_heads * 64);
	params.log2_row = 0;
	while ((1 << params.log2_row) < params.row_bytes)
	{
		++params.log2_row;
	}
	params.offsets_32bit = (k_cache.numel() < (1LL << 32) && v_cache.numel() < (1LL << 32)) ? 1 : 0; // larger caches: 64-bit offsets
	params.scale_log2 = (float)scale_log2;
	dim3 grid((unsigned)n_splits, flat ? 1u : (unsigned)batch, (unsigned)(kv_heads / 2));
	cudaStream_t stream = at::cuda::getCurrentCUDAStream();
	params.cooperative = cooperative ? 1 : 0;
	return q_len == 1 ? Launch<1>(params, grid, stream, pdl) : Launch<8>(params, grid, stream, pdl);
}

'''
)

_SPLIT_KV_ATTENTION_DECLARATIONS = r'''// attention/split_kv_attention_declarations.cpp
bool split_kv_attention_run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache,
	torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out,
	torch::Tensor workspace, torch::Tensor row_sums, torch::Tensor counters, int64_t batch, int64_t q_len, int64_t query_heads, int64_t kv_heads, int64_t page_size,
	int64_t window, int64_t rope, int64_t n_splits, int64_t flat, int64_t copies, double scale_log2, bool cooperative, bool pdl);

'''


def _split_kv_layout(data):
    """The split-KV kernels' layout: head dim 64, 8 query heads per KV head, a power-of-two KV head count, sizes they index."""
    cfg = data["config"]
    kv_heads = cfg["num_kv_heads"]
    return (
        cfg["head_dim"] == _split_kv_attention_HEAD_DIM
        and cfg["num_q_heads"] == 8 * kv_heads
        and kv_heads >= 2
        and not kv_heads & (kv_heads - 1)
        and cfg["page_size"] >= 1
        and _split_kv_attention_fits(data)
    )


def _split_kv_fallback_kernel_fn(data):
    """Every other shape the split-KV kernels cover (shapes without a specialized kernel, calls whose plan does not apply):
    the MODE 1 kernels of the split_kv_decode and split_kv_fallback builds (plain split-KV, last-CTA finalize) with about two CTAs per SM, at q_len 8 at least 8 per request, at most 4 workspace
    copies. Covers the split-KV layout at q_len 1 / 8 and a power-of-two page size; None otherwise."""
    cfg = data["config"]
    batch, q_len, kv_heads, page_size, window = (
        cfg["batch"],
        cfg["q_len"],
        cfg["num_kv_heads"],
        cfg["page_size"],
        cfg["window"],
    )
    pairs = kv_heads // 2
    if q_len not in (1, 8) or page_size & (page_size - 1) or not _split_kv_layout(data):
        return None
    tiles = _split_kv_attention_tiles(q_len, window, data["page_table"].shape[1], page_size)
    n_splits = _split_kv_attention_splits(
        tiles,
        max(8 if q_len == 8 else 1, 2 * _split_kv_attention_num_sms(data["qkv"].device) // (batch * pairs)),
    )
    return _split_kv_attention_run(
        data,
        _SPLIT_KV_DECODE if q_len == 1 else _SPLIT_KV_FALLBACK,
        n_splits,
        0,
        _split_kv_attention_copies(n_splits, 4),
        0,
    )


def _split_kv_pieces_kernel_fn(data):
    """The split-KV layout at a shape the kernels only take in pieces: a page size that is
    not a power of two as an equal page-1 table of rows; a q_len other than 1 or 8 as consecutive blocks of 8 and of 1 tokens,
    each attending the rows the previous ones wrote. None outside the layout."""
    cfg = data["config"]
    batch, q_len, page_size = cfg["batch"], cfg["q_len"], cfg["page_size"]
    table = data["page_table"]
    if not _split_kv_layout(data) or table.numel() * page_size >= _split_kv_attention_INDEX_LIMIT:
        return None
    if page_size & (page_size - 1):
        rows = table.clamp(min=0)[:, :, None] * page_size + torch.arange(
            page_size, dtype=table.dtype, device=table.device
        )  # (unused: -1)
        return kernel_fn({**data, "page_table": rows.view(batch, -1), "config": {**cfg, "page_size": 1}})
    cache_loc = data["cache_loc"].view(batch, q_len)
    blocks, start = [], 0
    while start < q_len:
        n = 8 if q_len - start >= 8 else 1
        blocks.append(
            kernel_fn(
                {
                    **data,
                    "qkv": data["qkv"][:, start : start + n].contiguous(),
                    "seq_lens": data["seq_lens"] + start,
                    "cache_loc": cache_loc[:, start : start + n].contiguous().view(-1),
                    "config": {**cfg, "q_len": n},
                }
            )
        )
        start += n
    return torch.cat(blocks, 1)


def _torch_kernel_fn(data):
    """Shapes no kernel here covers: plain torch, graph-safe (no host syncs):
    every key slot of the page table, masked by position."""
    cfg = data["config"]
    batch, q_len, query_heads, kv_heads, head_dim, page_size = (
        cfg[k] for k in ("batch", "q_len", "num_q_heads", "num_kv_heads", "head_dim", "page_size")
    )
    window, theta, dev = cfg["window"], cfg["rope_theta"], data["qkv"].device
    q, k, v, gate = (
        data["qkv"]
        .float()
        .split([query_heads * head_dim, kv_heads * head_dim, kv_heads * head_dim, query_heads * head_dim], -1)
    )
    pos = data["seq_lens"].long()[:, None] + torch.arange(q_len, device=dev)  # [B, L]

    def rms(x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)

    def norm_rope(x, heads):
        x = rms(x.reshape(batch, q_len, heads, head_dim))
        if not theta:
            return x
        angle = pos[..., None, None].float() * (
            1.0 / (theta ** (torch.arange(0, head_dim, 2, device=dev).float() / head_dim))
        )
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack(
            [even * angle.cos() - odd * angle.sin(), even * angle.sin() + odd * angle.cos()], -1
        ).flatten(-2)

    fp8 = data["k_cache"].dtype
    table = data["page_table"].long().clamp(min=0)  # unused page-table slots hold -1
    k_rows = data["k_cache"].view(torch.uint8).view(-1, kv_heads, head_dim)
    v_rows = data["v_cache"].view(torch.uint8).view(-1, kv_heads, head_dim)
    new = (table.gather(1, pos // page_size) * page_size + pos % page_size).view(-1)
    k_rows[new] = (
        (norm_rope(k, kv_heads) / data["k_scale"]).to(fp8).view(torch.uint8).view(-1, kv_heads, head_dim)
    )
    v_rows[new] = (v / data["v_scale"]).to(fp8).view(torch.uint8).view(-1, kv_heads, head_dim)
    key_pos = torch.arange(table.shape[1] * page_size, device=dev)
    slots = table[:, key_pos // page_size] * page_size + key_pos % page_size  # [B, keys]
    keys = k_rows[slots].view(fp8).float() * data["k_scale"]
    values = v_rows[slots].view(fp8).float() * data["v_scale"]
    scores = torch.einsum(
        "blhgd,bkhd->blhgk",
        norm_rope(q, query_heads).view(batch, q_len, kv_heads, query_heads // kv_heads, head_dim),
        keys,
    )
    window_start = pos - window + 1 if window else torch.zeros_like(pos)
    visible = (key_pos <= pos[..., None]) & (key_pos >= window_start[..., None])  # [B, L, keys]
    scores = (scores * (cfg["sm_scale"] * cfg["qk_scale_factor"])).masked_fill(
        ~visible[:, :, None, None, :], float("-inf")
    )
    o = torch.einsum("blhgk,bkhd->blhgd", scores.softmax(-1), values).reshape(
        batch, q_len, query_heads, head_dim
    )
    return (
        (rms(o) * torch.sigmoid(gate.reshape(batch, q_len, query_heads, head_dim)))
        .reshape(batch, q_len, query_heads * head_dim)
        .to(torch.bfloat16)
    )


# Batch 1 sliding-window cluster kernels
_CLUSTER_ATTENTION_SOURCE = (
    r'''#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
'''
    + _ATTENTION_ATTENTION_CALL_TENSORS_H
    + _CORE_TYPES_H
    + _CORE_FATAL_H
    + r'''#include <cuda_fp16.h>
#include <cuda_runtime.h>
'''
    + _CORE_CONVERT_CUH
    + r'''#include <cuda.h>
'''
    + _CORE_COPY_CUH
    + _CORE_MEMORY_CUH
    + _CORE_MMA_CUH
    + _CORE_SMEM_CUH
    + _CORE_WARP_CUH
    + _ATTENTION_ATTENTION_COMMON_CUH
    + r'''#include <cuda_runtime.h>
'''
    + _CORE_LAUNCH_H
    + _CORE_MBARRIER_CUH
    + _CORE_TRACE_HANDLE_CUH
    + r'''// cluster_decode_attention.cuh
// Decode (q_len 1), batch 1, sliding-window layer: the whole 2,048-key window in ONE 16-CTA thread-block cluster.
//
// Operating model:
//   shape:    batch 1, q_len 1, 16 q heads / 2 kv heads, head dim 64, page size 1, window 2048, FP8 E4M3 cache.
//   grid:     CLUSTER = 16 CTAs, one cluster (cluster dims 16: non-portable size), THREADS = 8 warps, dynamic shared
//             memory SharedLayout::TOTAL; one CTA per SM.
//   keys:     the window [seq - 2047, seq] as 32 tiles of 64 keys counted from the OLDEST key (tile t row r =
//             position seq - 2047 + 64 t + r; positions < 0 are masked, so short contexts need no special path). The
//             new token (position seq) is tile 31 row 63, owned by the last rank. Rank c owns tiles 2 c, 2 c + 1; a
//             warp owns one 16-row slice (tile, quarter) and gathers exactly its own rows with cp.async, so only
//             __syncwarp orders a slice's landing against its readers.
//   length:   speculative. With one request, SGLang's page table row is exactly seq_len + q_len entries wide, so
//             the kernel guesses seq = max_pages - 1 and issues the window's page-index loads in the same trip as
//             seq_lens. The guess is checked before any global write or softmax work; a miss (any other width) drains
//             the gathers and redoes them with the real length: correct, only slower.
//   math:     per slice f16 mma.sync, block diagonal over the two kv heads (rows 0-7 = q heads 0-7 see kv head 0's
//             dims, rows 8-15 kv head 1's) as two independent 4-deep MMA chains; scores in log2 units; P in f16;
//             V e4m3 -> f16 in registers after ldmatrix.trans. One slice per warp, so the slice's max is the
//             warp's max (no online rescale).
//   merge:    no global memory. Partials are kept in the absolute frame (o * 2^m, l * 2^m; QK-norm bounds the
//             logits, m <= 126 clamps the scale). The CTA sums its 8 warps' partials in shared memory (each warp
//             writes into its own, consumed, K slice), then a DSMEM reduce-scatter: head row h goes to rank h by
//             st.async completing bytes on the owner's receive mbarrier; the owner (warp 0) sums the 16 ranks'
//             rows and finalizes (normalize, rmsnorm, * sigmoid(gate)) straight to the output.
//   barriers: the receive mbarrier is initialized before barrier.cluster.arrive (relaxed) at t = 0 and every peer
//             waits barrier.cluster.wait, which has no bound, before its first st.async; the owner's receive wait is
//             bounded (2^22 polls) and a timeout poisons the row with NaN.
//   new key:  the last rank's warp 7 normalizes / ropes / quantizes the new k and v, writes the cache row and its
//             own smem tile row 63 (the gather skips that row).

namespace attention::cluster
{
	namespace decode
	{
		constexpr i32 CLUSTER = 16;      // CTAs per request = the cluster
		constexpr i32 TILES_PER_CTA = 2; // 64-key tiles per CTA (16 x 2 x 64 = 2048 keys)
		constexpr i32 WARPS = 8;
		constexpr i32 THREADS = WARPS * 32;
		constexpr i32 SLICES = TILES_PER_CTA * 4; // 16-row slices per CTA: one per warp
		constexpr i32 ROWS_PER_OWNER = 16 / CLUSTER;
		constexpr i32 NEW_KEY_WARP = (SLICES - 1) % WARPS; // owns slice (tile 1, quarter 3) = row 63 of tile 31
		static_assert(CLUSTER * TILES_PER_CTA == 32, "the window is 32 tiles");
		static_assert(SLICES == WARPS, "one slice per warp");

		// Dynamic shared memory (byte offsets).
		struct SharedLayout
		{
			static constexpr i32 KV = 0;                          // tile i: K at i * 16384, V at + 8192
			static constexpr i32 Q_TILE = TILES_PER_CTA * 16384;       // f16 q [16][64]
			static constexpr i32 ROW_SUMS = Q_TILE + 2048;             // l [WARPS][16]
			static constexpr i32 RECEIVE = ROW_SUMS + WARPS * 64; // [CLUSTER][ROWS_PER_OWNER][68] f32
			static constexpr i32 BARRIER = RECEIVE + CLUSTER * ROWS_PER_OWNER * 68 * 4;
			static constexpr i32 TOTAL = BARRIER + 64;
		};

		constexpr i32 TRACE_LANES = WARPS;

		struct Params
		{
			const __nv_bfloat16* qkv;
			const i32* seq_lens;
			const i64* cache_loc;
			u8* k_cache;
			u8* v_cache;
			const i32* page_table;
			const f32* k_scale;
			const f32* v_scale;
			const f32* inv_freq;
			__nv_bfloat16* out;
			i32 max_pages;
			f32 qk_scale; // sm_scale * qk_scale_factor
		};

		__global__ __launch_bounds__(THREADS, 1) void ClusterDecodeAttentionKernel(const Params params)
		{
			using Smem = SharedLayout;
			extern __shared__ __align__(1024) u8 smem[];
			const i32 thread = threadIdx.x;
			const i32 lane = thread & 31;
			const i32 warp = thread >> 5;
			const i32 quad = lane >> 2;     // mma fragment row
			const i32 quad_lane = lane & 3; // mma fragment column pair
			const i32 rank = static_cast<i32>(ptx::ClusterRank());
			const __nv_bfloat16* qkv_row = params.qkv;
			const u32 smem_base = ptx::SharedAddress(smem);
			const u32 receive_barrier = smem_base + Smem::BARRIER;
			const i32* page_row = params.page_table;

			// t = 0: the loads that start the dependent chain first (speculated length: max_pages - 1)
			const i32 chunk = lane & 7; // 16-B chunk of a 128-B cache row
			i32 seq = params.max_pages - 1;
			i32 indices[1][4];
			auto load_indices = [&](i32 length)
			{
				const i32 window_start = length - 2047;
				const i32 tile = rank * TILES_PER_CTA + (warp >> 2);
#pragma unroll
				for (i32 k = 0; k < 4; ++k)
				{
					const i32 pos = window_start + 64 * tile + 16 * (warp & 3) + (lane >> 3) + 4 * k;
					indices[0][k] = (pos >= 0 && pos < length) ? ptx::LoadNcUnfenced(page_row + pos) : 0;
				}
			};
			load_indices(seq);
			const i32 seq_real = __ldg(params.seq_lens);
			if (thread == 0)
			{
				// the DSMEM receive barrier: 15 peers x ROWS_PER_OWNER rows x (256 + 4) bytes
				ptx::MbarInit(receive_barrier, 1);
				ptx::MbarArriveExpectTx(receive_barrier, (CLUSTER - 1) * ROWS_PER_OWNER * 260);
				ptx::FenceMbarrierInit();
			}
			ptx::ClusterArriveRelaxed();
			const i32 q_thread = thread & 127; // thread (head, 8-dim chunk) of the q staging
			const uint4 q_raw = LoadQkv8(qkv_row + (q_thread >> 3) * 64 + (q_thread & 7) * 8);
			// the owner's gate words: warp r < ROWS_PER_OWNER finalizes head rank * ROWS_PER_OWNER + r
			const u32 gate_word =
				(warp < ROWS_PER_OWNER) ? LoadQkv2(qkv_row + QKV_GATE + (rank * ROWS_PER_OWNER + warp) * 64 + 2 * lane) : 0u;
			const f32 k_scale = __ldg(params.k_scale);
			const f32 v_scale = __ldg(params.v_scale);
			f32 inv_freq[4];
			{
				const float4 freq = __ldg(reinterpret_cast<const float4*>(params.inv_freq) + (thread & 7));
				inv_freq[0] = freq.x;
				inv_freq[1] = freq.y;
				inv_freq[2] = freq.z;
				inv_freq[3] = freq.w;
			}
			// the new token's k / v (lane: kind = lane >> 4, head, 8-dim part) and its cache row
			const bool new_key_owner = (rank == CLUSTER - 1) && (warp == NEW_KEY_WARP);
			uint4 new_raw = make_uint4(0, 0, 0, 0);
			i64 new_row = 0;
			if (new_key_owner)
			{
				new_raw = LoadQkv8(qkv_row + QKV_K + (lane >> 4) * 128 + ((lane >> 3) & 1) * 64 + (lane & 7) * 8);
				new_row = __ldg(params.cache_loc);
			}

			for (;;)
			{
				IndexBarrier(indices);
				const i32 window_start = seq - 2047;
				const i32 tile = rank * TILES_PER_CTA + (warp >> 2);
				const i32 local_tile = warp >> 2;
#pragma unroll
				for (i32 k = 0; k < 4; ++k)
				{
					const i32 row = 16 * (warp & 3) + (lane >> 3) + 4 * k;
					const i32 pos = window_start + 64 * tile + row;
					if (pos != seq)
					{
						const u32 dst = smem_base + Smem::KV + local_tile * 16384 + row * 128 + ((chunk ^ (row & 7)) << 4);
						const u64 src = static_cast<u64>(indices[0][k]) * 128 + chunk * 16;
						const i32 bytes = (pos >= 0) ? 16 : 0; // rows before the context start are zero-filled
						ptx::CpAsync16(dst, params.k_cache + src, bytes);
						ptx::CpAsync16(dst + 8192, params.v_cache + src, bytes);
					}
				}
				ptx::CpAsyncCommit();
				if (seq == seq_real)
				{
					break;
				}

				// speculated length missed: drain, redo with the real one (nothing global written yet)
				ptx::CpAsyncWait<0>();
				__syncwarp();
				seq = seq_real;
				load_indices(seq);
			}

			// q: rmsnorm + RoPE -> f16 smem [16 heads][64]
			const auto rope = [&](f32* dims)
			{
				Rope8(dims, static_cast<f32>(seq), inv_freq);
			};
			if (thread < 128)
			{
				StageQF16(smem + Smem::Q_TILE, thread, q_raw, rope);
			}
			// the new token: k = rmsnorm + RoPE, / k_scale; v / v_scale -> e4m3 -> cache row + smem tile row 63
			if (new_key_owner)
			{
				const i32 kind = lane >> 4;
				const uint2 packed = NewKvE4m3x8(new_raw, kind == 0, kind ? v_scale : k_scale, rope);
				StoreNewKv(packed, kind ? params.v_cache : params.k_cache, new_row, (lane >> 3) & 1, lane & 7,
					smem + Smem::KV + (TILES_PER_CTA - 1) * 16384 + kind * 8192, 63);
			}
			__syncthreads();

			// q fragments (A operand rows 0-7: heads 0-7, rows 8-15: heads 8-15), per 16-dim chunk c
			u32 q_lo[4][2];
			u32 q_hi[4][2];
			LoadQFragments(smem + Smem::Q_TILE, quad, quad_lane, q_lo, q_hi);
			const f32 scale_log2 = params.qk_scale * k_scale * LOG2_E;
			f32 acc[32];
#pragma unroll
			for (i32 i = 0; i < 32; ++i)
			{
				acc[i] = 0.f;
			}
			f32 max_lo = MAX_INIT;
			f32 max_hi = MAX_INIT;
			f32 row_sum_lo = 0.f;
			f32 row_sum_hi = 0.f;
			const i32 window_start = seq - 2047;

			ptx::CpAsyncWait<0>();
			__syncwarp();
			const i32 local_tile = warp >> 2;
			const i32 slice_row = 16 * (warp & 3);
			const u32 k_base = smem_base + Smem::KV + local_tile * 16384;
			const u32 v_base = k_base + 8192;
			const i32 tile_base = window_start + 64 * (rank * TILES_PER_CTA + local_tile); // position of row 0
			f32 scores[2][4];
#pragma unroll
			for (i32 n_tile = 0; n_tile < 2; ++n_tile)
			{
				scores[n_tile][0] = scores[n_tile][1] = scores[n_tile][2] = scores[n_tile][3] = 0.f;
				u32 k_frag[8];
				const i32 row = slice_row + 8 * n_tile + (lane & 7);
				const i32 matrix = lane >> 3;
				ptx::LdMatrixX4(k_frag, k_base + row * 128 + ((matrix ^ (row & 7)) << 4));
				ptx::LdMatrixX4(k_frag + 4, k_base + row * 128 + (((4 + matrix) ^ (row & 7)) << 4));
				// block diagonal: rows 0-7 (heads 0-7) only see kv head 0's dims (c < 4), rows 8-15 only kv head
				// 1's: two independent 4-deep chains, each keeping its own half of the rows (no add)
				f32 scores_hi[4] = { 0.f, 0.f, 0.f, 0.f };
#pragma unroll
				for (i32 fragment = 0; fragment < 4; ++fragment)
				{
					u32 b0;
					u32 b1;
					u32 d0;
					u32 d1;
					ptx::E4m3x4ToF16(k_frag[fragment], b0, b1);
					ptx::E4m3x4ToF16(k_frag[fragment + 4], d0, d1);
					ptx::MmaF16(scores[n_tile], q_lo[fragment][0], 0u, q_lo[fragment][1], 0u, b0, b1);
					ptx::MmaF16(scores_hi, 0u, q_hi[fragment][0], 0u, q_hi[fragment][1], d0, d1);
				}
				scores[n_tile][2] = scores_hi[2];
				scores[n_tile][3] = scores_hi[3];
			}
			if (tile_base + slice_row < 0)
			{
				// positions before the context start (short contexts only)
#pragma unroll
				for (i32 n_tile = 0; n_tile < 2; ++n_tile)
				{
#pragma unroll
					for (i32 element = 0; element < 4; ++element)
					{
						if (tile_base + slice_row + 8 * n_tile + 2 * quad_lane + (element & 1) < 0)
						{
							scores[n_tile][element] = -INFINITY;
						}
					}
				}
			}
			// one slice per warp: its max is the warp's running max (no online rescale)
			f32 slice_max_lo = fmaxf(fmaxf(scores[0][0], scores[0][1]), fmaxf(scores[1][0], scores[1][1])) * scale_log2;
			f32 slice_max_hi = fmaxf(fmaxf(scores[0][2], scores[0][3]), fmaxf(scores[1][2], scores[1][3])) * scale_log2;
			slice_max_lo = fmaxf(slice_max_lo, __shfl_xor_sync(0xffffffffu, slice_max_lo, 1));
			slice_max_lo = fmaxf(slice_max_lo, __shfl_xor_sync(0xffffffffu, slice_max_lo, 2));
			slice_max_hi = fmaxf(slice_max_hi, __shfl_xor_sync(0xffffffffu, slice_max_hi, 1));
			slice_max_hi = fmaxf(slice_max_hi, __shfl_xor_sync(0xffffffffu, slice_max_hi, 2));
			max_lo = fmaxf(max_lo, slice_max_lo);
			max_hi = fmaxf(max_hi, slice_max_hi);
			f32 p_values[2][4];
#pragma unroll
			for (i32 n_tile = 0; n_tile < 2; ++n_tile)
			{
				p_values[n_tile][0] = ptx::Ex2(fmaf(scores[n_tile][0], scale_log2, -max_lo));
				p_values[n_tile][1] = ptx::Ex2(fmaf(scores[n_tile][1], scale_log2, -max_lo));
				p_values[n_tile][2] = ptx::Ex2(fmaf(scores[n_tile][2], scale_log2, -max_hi));
				p_values[n_tile][3] = ptx::Ex2(fmaf(scores[n_tile][3], scale_log2, -max_hi));
			}
			row_sum_lo += (p_values[0][0] + p_values[0][1]) + (p_values[1][0] + p_values[1][1]);
			row_sum_hi += (p_values[0][2] + p_values[0][3]) + (p_values[1][2] + p_values[1][3]);
			const u32 p_lo0 = ptx::PackF16(p_values[0][0], p_values[0][1]);
			const u32 p_lo2 = ptx::PackF16(p_values[1][0], p_values[1][1]);
			const u32 p_hi1 = ptx::PackF16(p_values[0][2], p_values[0][3]);
			const u32 p_hi3 = ptx::PackF16(p_values[1][2], p_values[1][3]);
			PvMmaF16(acc, v_base, slice_row, lane, p_lo0, p_lo2, p_hi1, p_hi3);

			// this warp's absolute-frame partial -> its own (consumed) slice's K region (only this warp read it)
			row_sum_lo += __shfl_xor_sync(0xffffffffu, row_sum_lo, 1);
			row_sum_lo += __shfl_xor_sync(0xffffffffu, row_sum_lo, 2);
			row_sum_hi += __shfl_xor_sync(0xffffffffu, row_sum_hi, 1);
			row_sum_hi += __shfl_xor_sync(0xffffffffu, row_sum_hi, 2);
			auto partial_of = [&](i32 src_warp) -> f32*
			{
				return reinterpret_cast<f32*>(smem + Smem::KV + (src_warp >> 2) * 16384 + 16 * (src_warp & 3) * 128);
			};
			{
				const f32 abs_lo = ptx::Ex2(fminf(max_lo, 126.f));
				const f32 abs_hi = ptx::Ex2(fminf(max_hi, 126.f));
				// K rows 16 q .. 16 q + 15 (2 KB) hold heads 0-7, V rows (2 KB, + 8192) heads 8-15: [8][64] f32 each
				f32* partial_k = reinterpret_cast<f32*>(smem + Smem::KV + (warp >> 2) * 16384 + 16 * (warp & 3) * 128);
				f32* partial_v = partial_k + 2048;
				__syncwarp();
#pragma unroll
				for (i32 j = 0; j < 4; ++j)
				{
					const i32 column = ((4 * j + quad_lane) ^ quad) * 4; // 16-B chunk swizzled by the row: conflict-free
					*reinterpret_cast<float4*>(partial_k + quad * 64 + column) =
						make_float4(acc[8 * j] * abs_lo, acc[8 * j + 4] * abs_lo, acc[8 * j + 1] * abs_lo, acc[8 * j + 5] * abs_lo);
					*reinterpret_cast<float4*>(partial_v + quad * 64 + column) =
						make_float4(acc[8 * j + 2] * abs_hi, acc[8 * j + 6] * abs_hi, acc[8 * j + 3] * abs_hi, acc[8 * j + 7] * abs_hi);
				}
				if (quad_lane == 0)
				{
					f32* row_sums = reinterpret_cast<f32*>(smem + Smem::ROW_SUMS) + warp * 16;
					row_sums[quad] = row_sum_lo * abs_lo;
					row_sums[8 + quad] = row_sum_hi * abs_hi;
				}
			}
			__syncthreads();
			ptx::ClusterWait(); // every peer's receive barrier initialized

			// CTA sum of the warp partials, pushed to the owner ranks: item = (head row, 16-B chunk), 16 x 16 items;
			// chunk 0's thread also pushes the row's l
			for (i32 item = thread; item < 256; item += THREADS)
			{
				const i32 row = item >> 4;
				const i32 row_chunk = item & 15;
				float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
				for (i32 src_warp = 0; src_warp < WARPS; ++src_warp)
				{
					const f32* partial = partial_of(src_warp) + (row >> 3) * 2048 + (row & 7) * 64 + ((row_chunk ^ (row & 7)) << 2);
					const float4 values = *reinterpret_cast<const float4*>(partial);
					sum.x += values.x;
					sum.y += values.y;
					sum.z += values.z;
					sum.w += values.w;
				}
				f32 row_sum = 0.f;
				if (row_chunk == 0)
				{
					const f32* row_sums = reinterpret_cast<const f32*>(smem + Smem::ROW_SUMS);
#pragma unroll
					for (i32 src_warp = 0; src_warp < WARPS; ++src_warp)
					{
						row_sum += row_sums[src_warp * 16 + row];
					}
				}
				const i32 owner = row / ROWS_PER_OWNER;
				const i32 owner_row = row - owner * ROWS_PER_OWNER;
				const u32 offset =
					static_cast<u32>(Smem::RECEIVE) + static_cast<u32>(((rank * ROWS_PER_OWNER + owner_row) * 68 + 4 * row_chunk) * 4);
				const u32 offset_sum =
					static_cast<u32>(Smem::RECEIVE) + static_cast<u32>(((rank * ROWS_PER_OWNER + owner_row) * 68 + 64) * 4);
				if (owner == rank)
				{
					*reinterpret_cast<float4*>(smem + offset) = sum;
					if (row_chunk == 0)
					{
						*reinterpret_cast<f32*>(smem + offset_sum) = row_sum;
					}
				}
				else
				{
					const u32 remote_barrier = ptx::MapShared(receive_barrier, owner);
					ptx::StAsync(ptx::MapShared(smem_base + offset, owner),
						make_uint4(__float_as_uint(sum.x), __float_as_uint(sum.y), __float_as_uint(sum.z), __float_as_uint(sum.w)),
						remote_barrier);
					if (row_chunk == 0)
					{
						ptx::StAsync(ptx::MapShared(smem_base + offset_sum, owner), __float_as_uint(row_sum), remote_barrier);
					}
				}
			}

			// owner: wait for the peers' rows, sum, finalize head rank * ROWS_PER_OWNER + warp
			bool merge_failed = false;
			if (warp < ROWS_PER_OWNER)
			{
				if (!ptx::MbarWaitBounded<1 << 22>(receive_barrier, 0))
				{
					merge_failed = true; // this wait is bounded (the cluster barrier's is not)
				}
				__syncwarp();
			}
			__syncthreads(); // this CTA's own rows were stored by other threads
			if (warp < ROWS_PER_OWNER)
			{
				const f32* received = reinterpret_cast<const f32*>(smem + Smem::RECEIVE);
				f32 out_even = 0.f;
				f32 out_odd = 0.f;
				f32 row_sum = 0.f;
#pragma unroll
				for (i32 src_rank = 0; src_rank < CLUSTER; ++src_rank)
				{
					const float2 pair = *reinterpret_cast<const float2*>(received + (src_rank * ROWS_PER_OWNER + warp) * 68 + 2 * lane);
					out_even += pair.x;
					out_odd += pair.y;
					row_sum += received[(src_rank * ROWS_PER_OWNER + warp) * 68 + 64];
				}
				const f32 normalizer = merge_failed ? __int_as_float(0x7fffffff) : __fdividef(v_scale, row_sum);
				*reinterpret_cast<u32*>(params.out + (rank * ROWS_PER_OWNER + warp) * 64 + 2 * lane) =
					GatedRmsNorm2(out_even, out_odd, normalizer, gate_word);
			}
		}

		inline void Launch(const Params& params, cudaStream_t stream)
		{
			OKC_CUDA_CHECK(okc::Launch<ClusterDecodeAttentionKernel>(
				okc::LaunchSpec{ dim3(CLUSTER), dim3(THREADS), SharedLayout::TOTAL, stream, false, dim3(CLUSTER) }, params));
		}
	}
}

'''
    + _CORE_WGMMA_CUH
    + _CORE_WGMMA_OPS_CUH
    + r'''// cluster_verify_attention.cuh
// Verify (q_len 8), batch 1, sliding-window layer: one 16-CTA cluster per KV HEAD, 2 warpgroups per CTA, 64 keys per
// warpgroup, code-space P, the 8 new keys inside the newest warpgroup's tensor-core tile.
//
// Operating model:
//   shape:    batch 1, q_len 8, 16 q heads / 2 kv heads, head dim 64, page size 1, window 2048, FP8 E4M3 cache.
//   grid:     2 clusters x CLUSTER = 32 CTAs (cluster c = kv head c, non-portable size), THREADS = 2 warpgroups,
//             dynamic shared memory SharedLayout::ALLOC (base aligned to 1024 B at run time for the 128-B swizzle).
//             A CTA works on ONE kv head: its partial is 64 rows (row 8 j + head: 8 tokens x 8 q heads) x 64 dims.
//   keys:     the cached slots [seq - 2048, seq - 1] as 32 tiles of 64 keys, oldest first: warpgroup w of rank s takes
//             tile 2 s + w (one tile per warpgroup, one slot, every gather issued at t = 0). Slot seq - 2048 is
//             outside every token's window (masked); positions outside [0, seq) are zero-filled and masked. The 8
//             NEW keys (positions seq + i, key i visible to tokens j >= i) are staged by rank 15 like Q rows (rmsnorm,
//             RoPE, e4m3; it also writes their cache rows) and attended by tile 31's warpgroup as an extra 8-key (n8) QK
//             block plus a second PV k-step: no FP32 side path.
//   length:   speculative: seq = max_pages - 8 (with one request SGLang's page table row is exactly seq_len + 8
//             wide), indices issued with seq_lens; checked before any write, a miss (any other width) drains and redoes
//             the gathers: correct, only slower.
//   math:     per warpgroup: QK FP8 wgmma SS m64n64k32 x 2 with f16 accumulators (Q rounded to e4m3, wgmma row
//             = 8 j + head), V (e4m3) -> V^T with keys permuted to the P fragment order (ldmatrix.trans + prmt +
//             stmatrix) while QK runs, code-space P (attention_common.cuh; the offset comes from this tile's row max,
//             so no overflow pass), PV FP8 wgmma RS m64n72k32 x 2 against V^T plus the 8 ones rows.
//   merge:    absolute-frame partials of the 2 warpgroups summed in smem, then a DSMEM
//             reduce-scatter: row r goes to rank r / 4 by st.async completing on the owner's receive mbarrier; owner
//             warps 0-3 sum the 16 ranks' rows and finalize (normalize, rmsnorm, * sigmoid(gate)) to the output.
//   barriers: named barrier 1 + w per warpgroup (slot landed / V^T written), __syncthreads around the prologue and
//             the merge; receive mbarrier initialized before barrier.cluster.arrive (relaxed) at t = 0,
//             barrier.cluster.wait, which has no bound, before the first st.async; the owners' receive wait is bounded
//             and a timeout poisons their rows with NaN.

namespace attention::cluster::verify
{
	constexpr i32 CLUSTER = 16;   // CTAs per kv head
	constexpr i32 WARPGROUPS = 2; // one 64-key tile each
	constexpr i32 THREADS = WARPGROUPS * 128;
	constexpr i32 WARPS = THREADS / 32;
	constexpr i32 TILE_KEYS = 64;
	constexpr i32 ROWS_PER_OWNER = 64 / CLUSTER; // merge rows finalized per rank (one per owner warp)
	constexpr i32 NEWEST_TILE = CLUSTER * WARPGROUPS - 1;
	static_assert(CLUSTER * WARPGROUPS * TILE_KEYS == 2048, "2048 cached slots");
	constexpr i32 Q_ITEMS = 512 / THREADS; // q staging items per thread

	// Dynamic shared memory (byte offsets from the 1024-aligned base).
	struct SharedLayout
	{
		static constexpr i32 SLOT = 0;                                // [WARPGROUPS] tiles: K 64 x 128 B at + 0, V at + 8192
		static constexpr i32 Q_TILE = WARPGROUPS * 16384;                  // e4m3 Q [64 rows][128 B] (this head in half 64 h)
		static constexpr i32 V_TRANSPOSE = Q_TILE + 8192;                           // e4m3 V^T [72 rows][128 B], warpgroup w: bytes 64 w ..
		static constexpr i32 NEW_V_TRANSPOSE = V_TRANSPOSE + 9216;                      // new values' V^T [72][128 B], slots 0..31 used
		static constexpr i32 NEW_K_TILE = NEW_V_TRANSPOSE + 9216;                   // new keys e4m3 [8 rows][128 B]
		static constexpr i32 ROPE_TABLE = NEW_K_TILE + 1024;                     // RoPE (cos, sin) [8 positions][32 pairs]
		static constexpr i32 PARTIAL = ROPE_TABLE + 2048;                   // [WARPGROUPS][64][64] f32, absolute frame
		static constexpr i32 ROW_SUMS = PARTIAL + WARPGROUPS * 16384; // [WARPGROUPS][64] f32
		static constexpr i32 RECEIVE = ROW_SUMS + WARPGROUPS * 256;   // [CLUSTER][ROWS_PER_OWNER][68] f32
		static constexpr i32 BARRIER = RECEIVE + CLUSTER * ROWS_PER_OWNER * 272;
		static constexpr i32 TOTAL = BARRIER + 64;
		static constexpr i32 ALLOC = TOTAL + 1024;
	};
	static_assert(
		SharedLayout::V_TRANSPOSE % 1024 == 0 && SharedLayout::NEW_V_TRANSPOSE % 1024 == 0 && SharedLayout::NEW_K_TILE % 1024 == 0, "128-B swizzle atoms");

	constexpr i32 TRACE_LANES = WARPS;

	struct Params
	{
		const __nv_bfloat16* qkv;
		const i32* seq_lens;
		const i64* cache_loc;
		u8* k_cache;
		u8* v_cache;
		const i32* page_table;
		const f32* k_scale;
		const f32* v_scale;
		const f32* inv_freq;
		__nv_bfloat16* out;
		i32 max_pages;
		f32 qk_scale; // sm_scale * qk_scale_factor
	};

	// In-place pairwise tree sum of x[0..N): x[0] = the sum (log2 N dependent adds; constant indices, registers only).
	template<i32 COUNT>
	__device__ __forceinline__ void TreeSum(f32 (&values)[COUNT])
	{
#pragma unroll
		for (i32 i = 0; i < COUNT / 2; ++i)
		{
			values[i] += values[i + COUNT / 2];
		}
		if constexpr (COUNT > 2)
		{
			TreeSum<COUNT / 2>(reinterpret_cast<f32(&)[COUNT / 2]>(values));
		}
	}

	__global__ __launch_bounds__(THREADS, 1) void ClusterVerifyAttentionKernel(const Params params)
	{
		using Smem = SharedLayout;
		extern __shared__ u8 smem_raw[];
		u8* smem = smem_raw + PadTo1024(ptx::SharedAddress(smem_raw));
		const i32 thread = threadIdx.x;
		const i32 lane = thread & 31;
		const i32 warp = thread >> 5;
		const i32 warpgroup = warp >> 2;
		const i32 wg_warp = warp & 3;
		const i32 quad = lane >> 2;     // wgmma fragment row
		const i32 quad_lane = lane & 3; // wgmma fragment column pair
		const i32 wg_thread = thread & 127;
		const i32 kv_head = (static_cast<i32>(blockIdx.x) / CLUSTER) & 1;
		const i32 rank = static_cast<i32>(ptx::ClusterRank());
		const i32 tile = rank * WARPGROUPS + warpgroup;
		const bool newest = tile == NEWEST_TILE;
		const bool new_key_stager = rank == CLUSTER - 1 && warpgroup == WARPGROUPS - 1;
		const __nv_bfloat16* qkv_block = params.qkv;
		const u32 smem_base = ptx::SharedAddress(smem);
		const u32 receive_barrier = smem_base + Smem::BARRIER;
		const i32* page_row = params.page_table;
		// gather: 16-B chunk gather_chunk of this head's 64-B half row of key gather_row of the tile
		const i32 gather_chunk = wg_thread & 3;
		const i32 gather_row = wg_thread >> 2;
		i32 indices[1][2];
		auto load_indices = [&](i32 length)
		{
#pragma unroll
			for (i32 k = 0; k < 2; ++k)
			{
				const i32 pos = length - 2048 + TILE_KEYS * tile + gather_row + 32 * k;
				indices[0][k] = (pos >= 0 && pos < length) ? ptx::LoadNcUnfenced(page_row + pos) : 0;
			}
		};
		i32 seq = params.max_pages - 8;
		load_indices(seq);
		const i32 seq_real = __ldg(params.seq_lens);
		if (thread == 0)
		{
			ptx::MbarInit(receive_barrier, 1);
			ptx::MbarArriveExpectTx(receive_barrier, CLUSTER * ROWS_PER_OWNER * 260);
			ptx::FenceMbarrierInit();
		}
		ptx::ClusterArriveRelaxed();
		// q of this head group: item k THREADS + thread = (row r = 8 j + head, 8-dim chunk)
		const i32 q_part = thread & 7;
		uint4 q_raw[Q_ITEMS];
#pragma unroll
		for (i32 k = 0; k < Q_ITEMS; ++k)
		{
			const i32 q_row = (k * THREADS + thread) >> 3;
			q_raw[k] = LoadQkv8(qkv_block + (q_row >> 3) * QKV_ROW + (8 * kv_head + (q_row & 7)) * 64 + q_part * 8);
		}
		// rank 15 warpgroup 1: the new keys (items 0..63) and values (64..127): (token i, 8-dim chunk)
		const i32 new_kind = wg_thread >> 6;
		const i32 new_token = (wg_thread >> 3) & 7;
		uint4 new_raw = make_uint4(0, 0, 0, 0);
		i64 new_row = 0;
		if (new_key_stager)
		{
			new_raw = LoadQkv8(qkv_block + new_token * QKV_ROW + (new_kind ? QKV_V : QKV_K) + kv_head * 64 + q_part * 8);
			new_row = __ldg(params.cache_loc + new_token);
		}
		// owner rows' gate words: warp w finalizes local row w (row = 8 j + head)
		u32 gate_word = 0u;
		if (warp < ROWS_PER_OWNER)
		{
			const i32 owner_row = rank * ROWS_PER_OWNER + warp;
			gate_word =
				LoadQkv2(qkv_block + (owner_row >> 3) * QKV_ROW + QKV_GATE + (8 * kv_head + (owner_row & 7)) * 64 + 2 * lane);
		}
		const f32 k_scale = __ldg(params.k_scale);
		const f32 v_scale = __ldg(params.v_scale);
		const f32 inv_freq = __ldg(params.inv_freq + lane);

		// this warpgroup's tile into its slot (positions outside [0, seq) zero-filled: masked in S, finite in PV)
		auto issue_tile = [&](i32 length)
		{
			const u32 slot = smem_base + Smem::SLOT + warpgroup * 16384;
#pragma unroll
			for (i32 k = 0; k < 2; ++k)
			{
				const i32 row = gather_row + 32 * k;
				const i32 pos = length - 2048 + TILE_KEYS * tile + row;
				const u32 dst = slot + row * 128 + (((4 * kv_head + gather_chunk) ^ (row & 7)) << 4);
				const u64 src = static_cast<u64>(indices[0][k]) * 128 + kv_head * 64 + gather_chunk * 16;
				const i32 bytes = (pos >= 0 && pos < length) ? 16 : 0;
				ptx::CpAsync16(dst, params.k_cache + src, bytes);
				ptx::CpAsync16(dst + 8192, params.v_cache + src, bytes);
			}
			ptx::CpAsyncCommit();
		};
		for (;;)
		{
			IndexBarrier(indices);
			issue_tile(seq);
			if (seq == seq_real)
			{
				break;
			}
			// speculated length missed: drain, redo with the real one (nothing global written yet)
			ptx::CpAsyncWait<0>();
			ptx::NamedBarrierSync(1 + warpgroup, 128);
			seq = seq_real;
			load_indices(seq);
		}

		// prologue: RoPE table (positions seq .. seq + 7), Q tile, new keys (rank 15), ones rows of V^T
		{
			float2* rope_table = reinterpret_cast<float2*>(smem + Smem::ROPE_TABLE);
			rope_table[thread] = RopeCosSin(static_cast<f32>(seq + (thread >> 5)), inv_freq);
			if (thread >= 192)
			{
				// ones rows 64..71 of the V^T buffer (e4m3 1.0 = 0x38)
				const i32 ones_item = thread - 192;
				const i32 ones_row = 64 + (ones_item >> 3);
				const i32 ones_chunk = ones_item & 7;
				*reinterpret_cast<uint4*>(smem + Smem::V_TRANSPOSE + ones_row * 128 + ((ones_chunk ^ (ones_row & 7)) << 4)) =
					make_uint4(E4M3_ONES, E4M3_ONES, E4M3_ONES, E4M3_ONES);
			}
			if (warpgroup == WARPGROUPS - 1)
			{
				// the new values' V^T (every CTA: its PV k-step runs everywhere with zero codes, so V^T_new must be
				// finite): slots 0..31 (chunks 0, 1) of rows 0..63 zero, of rows 64..71 ones
				const i32 zero_row = wg_thread >> 1;
				const i32 chunk = wg_thread & 1;
				*reinterpret_cast<uint4*>(smem + Smem::NEW_V_TRANSPOSE + zero_row * 128 + ((chunk ^ (zero_row & 7)) << 4)) = make_uint4(0, 0, 0, 0);
				if (wg_thread < 16)
				{
					const i32 ones_row = 64 + (wg_thread >> 1);
					*reinterpret_cast<uint4*>(smem + Smem::NEW_V_TRANSPOSE + ones_row * 128 + ((chunk ^ (ones_row & 7)) << 4)) =
						make_uint4(E4M3_ONES, E4M3_ONES, E4M3_ONES, E4M3_ONES);
				}
			}
			__syncthreads();
			u8* q_tile = smem + Smem::Q_TILE;
#pragma unroll
			for (i32 k = 0; k < Q_ITEMS; ++k)
			{
				const i32 q_row = (k * THREADS + thread) >> 3;
				const i32 j = q_row >> 3;
				f32 dims[8];
				NormRope8(q_raw[k], dims,
					[&](f32* rope_dims)
					{
						RopeFromTable(rope_dims, rope_table + j * 32 + 4 * q_part);
					});
				const uint2 packed = PackE4m3x8(dims);
				const i32 q_chunk = 4 * kv_head + (q_part >> 1);
				*reinterpret_cast<uint2*>(q_tile + q_row * 128 + ((q_chunk ^ (q_row & 7)) << 4) + (q_part & 1) * 8) = packed;
			}
			if (new_key_stager)
			{
				// keys: rmsnorm, RoPE at position seq + i, / k_scale (the cache's e4m3 value); values / v_scale
				const uint2 packed = NewKvE4m3x8(new_raw, new_kind == 0, new_kind ? v_scale : k_scale,
					[&](f32* rope_dims)
					{
						RopeFromTable(rope_dims, rope_table + new_token * 32 + 4 * q_part);
					});
				if (new_kind == 0)
				{
					StoreNewKv(packed, params.k_cache, new_row, kv_head, q_part, smem + Smem::NEW_K_TILE, new_token);
				}
				else
				{
					*reinterpret_cast<uint2*>(params.v_cache + new_row * 128 + kv_head * 64 + q_part * 8) = packed;
					// V^T_new[d][slot]: slot 4 (i >> 1) + (i & 1) (the P fragment order of the n8 block), chunk 0
					const i32 slot = 4 * (new_token >> 1) + (new_token & 1);
#pragma unroll
					for (i32 part_dim = 0; part_dim < 8; ++part_dim)
					{
						const i32 dim = 8 * q_part + part_dim;
						const u32 word = (part_dim < 4) ? packed.x : packed.y;
						smem[Smem::NEW_V_TRANSPOSE + dim * 128 + (((dim & 7)) << 4) + slot] = static_cast<u8>(word >> (8 * (part_dim & 3)));
					}
				}
			}
			ptx::FenceProxyAsync();
			__syncthreads();
		}

		const f32 scale_log2 = params.qk_scale * k_scale * LOG2_E;
		const u32 q_address = smem_base + Smem::Q_TILE;
		const u32 v_transpose = smem_base + Smem::V_TRANSPOSE;
		const u32 slot_address = smem_base + Smem::SLOT + warpgroup * 16384;
		const i32 token_lo = 2 * wg_warp; // tokens of accumulator rows quad and quad + 8
		const i32 token_hi = 2 * wg_warp + 1;

		ptx::CpAsyncWait<0>();
		ptx::FenceProxyAsync();
		ptx::NamedBarrierSync(1 + warpgroup, 128);
		u32 scores[16];
		u32 new_scores[2] = { 0u, 0u };
#pragma unroll
		for (i32 k = 0; k < 16; ++k)
		{
			scores[k] = 0u;
		}
		ptx::WgmmaFence();
#pragma unroll
		for (i32 k_step = 0; k_step < 2; ++k_step)
		{
			ptx::WgmmaE4m3SsF16Scaled<64>(scores,
				ptx::SmemDescriptor<ptx::Swizzle::B128>(q_address + 64 * kv_head + 32 * k_step, 16, 1024),
				ptx::SmemDescriptor<ptx::Swizzle::B128>(slot_address + 64 * kv_head + 32 * k_step, 16, 1024), k_step);
		}
		// every warpgroup issues the n8 block (no wgmma in a divergent path: ptxas would serialize every wgmma of the
		// kernel, C7520); only the newest tile's warpgroup keeps its scores
#pragma unroll
		for (i32 k_step = 0; k_step < 2; ++k_step)
		{
			ptx::WgmmaE4m3SsF16Scaled<8>(new_scores,
				ptx::SmemDescriptor<ptx::Swizzle::B128>(q_address + 64 * kv_head + 32 * k_step, 16, 1024),
				ptx::SmemDescriptor<ptx::Swizzle::B128>(smem_base + Smem::NEW_K_TILE + 64 * kv_head + 32 * k_step, 16, 1024), k_step);
		}
		ptx::WgmmaCommit();
		// V (e4m3, head kv_head) -> V^T (keys permuted to the P fragment order) while the QK wgmma runs
		TransposeV16(slot_address + 8192, v_transpose, kv_head, wg_warp, 4 * warpgroup + wg_warp, lane);
		ptx::FenceProxyAsync();
		ptx::WgmmaWait<0>();
#pragma unroll
		for (i32 k = 0; k < 16; ++k)
		{
			ptx::PinU32(scores[k]);
		}
		ptx::PinU32(new_scores[0]);
		ptx::PinU32(new_scores[1]);
		// masks: cached key position tile_base + 8 n_tile + 2 quad_lane + {0, 1}; token token_lo (scores[2 n_tile]) or token_hi
		const i32 tile_base = seq - 2048 + TILE_KEYS * tile;
		if (tile_base < max(0, seq + 7 - 2047))
		{
#pragma unroll
			for (i32 half = 0; half < 2; ++half)
			{
				const i32 valid_lo = max(0, seq + (half ? token_hi : token_lo) - 2047);
#pragma unroll
				for (i32 n_tile = 0; n_tile < 8; ++n_tile)
				{
					const i32 pos = tile_base + 8 * n_tile + 2 * quad_lane;
					const u32 mask = ((pos < valid_lo) ? 0x0000ffffu : 0u) | ((pos + 1 < valid_lo) ? 0xffff0000u : 0u);
					scores[2 * n_tile + half] = MaskScoreF16(scores[2 * n_tile + half], mask);
				}
			}
		}
		// new key i = 2 quad_lane + {0, 1} visible to token j iff i <= j; every key masked outside the newest tile's
		// warpgroup (its n8 block read garbage NEW_K_TILE). Branch-free: the values feed wgmma operands, and anything
		// computed in a divergent path makes ptxas serialize every wgmma (C7520)
#pragma unroll
		for (i32 half = 0; half < 2; ++half)
		{
			const i32 j = half ? token_hi : token_lo;
			const i32 new_key = 2 * quad_lane;
			const u32 mask = newest ? (((new_key > j) ? 0x0000ffffu : 0u) | ((new_key + 1 > j) ? 0xffff0000u : 0u)) : 0xffffffffu;
			new_scores[half] = MaskScoreF16(new_scores[half], mask);
		}
		__half2 lo_pair;
		__half2 hi_pair;
		LaneMax(scores, lo_pair, hi_pair);
		const __half2 slope = __float2half2_rn(8.f * scale_log2);
		lo_pair = __hmax2(lo_pair, AsHalf2(new_scores[0]));
		hi_pair = __hmax2(hi_pair, AsHalf2(new_scores[1]));
		const u32 biases = AsU32(__hmin2(RowBiases(lo_pair, hi_pair, slope), AsHalf2(CODE_BIAS_NONE)));
		const __half2 bias_lo = AsHalf2(ptx::Permute(biases, 0x1010u));
		const __half2 bias_hi = AsHalf2(ptx::Permute(biases, 0x3232u));
		u32 p_codes[2][4];
		u32 new_codes[4] = { 0u, 0u, 0u, 0u };
		{
			const __half2 floor1024 = AsHalf2(0x64006400u);
			u32 codes[16];
#pragma unroll
			for (i32 n_tile = 0; n_tile < 8; ++n_tile)
			{
				codes[2 * n_tile] = AsU32(__hmax2(__hfma2(AsHalf2(scores[2 * n_tile]), slope, bias_lo), floor1024));
				codes[2 * n_tile + 1] = AsU32(__hmax2(__hfma2(AsHalf2(scores[2 * n_tile + 1]), slope, bias_hi), floor1024));
			}
			CodeFragments(codes, p_codes);
			{
				const u32 new_code_lo = AsU32(__hmax2(__hfma2(AsHalf2(new_scores[0]), slope, bias_lo), floor1024));
				const u32 new_code_hi = AsU32(__hmax2(__hfma2(AsHalf2(new_scores[1]), slope, bias_hi), floor1024));
				new_codes[0] = ptx::Permute(new_code_lo, 0u, 0x4420u);
				new_codes[1] = ptx::Permute(new_code_hi, 0u, 0x4420u);
			}
		}
		ptx::NamedBarrierSync(1 + warpgroup, 128); // every warp's V^T rows written (and fenced)
		f32 acc[36];
#pragma unroll
		for (i32 k = 0; k < 36; ++k)
		{
			acc[k] = 0.f;
		}
#pragma unroll
		for (i32 k = 0; k < 36; ++k)
		{
			ptx::PinF32(acc[k]);
		}
		ptx::WgmmaFence();
#pragma unroll
		for (i32 k_step = 0; k_step < 2; ++k_step)
		{
			ptx::WgmmaE4m3Rs<72>(acc, p_codes[k_step], ptx::SmemDescriptor<ptx::Swizzle::B128>(v_transpose + 64 * warpgroup + 32 * k_step, 16, 1024));
		}
		ptx::WgmmaE4m3Rs<72>(
			acc, new_codes, ptx::SmemDescriptor<ptx::Swizzle::B128>(smem_base + Smem::NEW_V_TRANSPOSE, 16, 1024)); // zero codes elsewhere
		ptx::WgmmaCommit();
		ptx::WgmmaWait<0>();
#pragma unroll
		for (i32 k = 0; k < 36; ++k)
		{
			ptx::PinF32(acc[k]);
		}

		// this warpgroup's absolute-frame partial -> its region (f32 [64 rows][64], 8-float chunks swizzled by row)
		{
			const f32 abs_lo = ptx::Ex2(CodeOffset(bias_lo));
			const f32 abs_hi = ptx::Ex2(CodeOffset(bias_hi));
			f32* partial = reinterpret_cast<f32*>(smem + Smem::PARTIAL + warpgroup * 16384);
			f32* row_sums = reinterpret_cast<f32*>(smem + Smem::ROW_SUMS) + warpgroup * 64;
			const i32 row_lo = token_lo * 8 + quad;
			const i32 row_hi = token_hi * 8 + quad;
#pragma unroll
			for (i32 n_tile = 0; n_tile < 8; ++n_tile)
			{
				*reinterpret_cast<float2*>(partial + row_lo * 64 + ((n_tile ^ (row_lo & 7)) << 3) + 2 * quad_lane) =
					make_float2(acc[4 * n_tile] * abs_lo, acc[4 * n_tile + 1] * abs_lo);
				*reinterpret_cast<float2*>(partial + row_hi * 64 + ((n_tile ^ (row_hi & 7)) << 3) + 2 * quad_lane) =
					make_float2(acc[4 * n_tile + 2] * abs_hi, acc[4 * n_tile + 3] * abs_hi);
			}
			if (quad_lane == 0)
			{
				row_sums[row_lo] = acc[32] * abs_lo;
				row_sums[row_hi] = acc[34] * abs_hi;
			}
		}
		__syncthreads();

		// CTA sum over the warpgroups, pushed to the owners: item = (row, 4-float chunk), 64 x 16
		ptx::ClusterWait(); // every peer's receive barrier initialized
#pragma unroll
		for (i32 item_base = 0; item_base < 1024; item_base += THREADS)
		{
			const i32 item = item_base + thread;
			const i32 row = item >> 4;
			const i32 row_chunk = item & 15;
			float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
			for (i32 src_wg = 0; src_wg < WARPGROUPS; ++src_wg)
			{
				const f32* partial = reinterpret_cast<const f32*>(smem + Smem::PARTIAL + src_wg * 16384);
				const float4 values =
					*reinterpret_cast<const float4*>(partial + row * 64 + (((row_chunk >> 1) ^ (row & 7)) << 3) + 4 * (row_chunk & 1));
				sum.x += values.x;
				sum.y += values.y;
				sum.z += values.z;
				sum.w += values.w;
			}
			f32 row_sum = 0.f;
			if (row_chunk == 0)
			{
#pragma unroll
				for (i32 src_wg = 0; src_wg < WARPGROUPS; ++src_wg)
				{
					row_sum += reinterpret_cast<const f32*>(smem + Smem::ROW_SUMS)[src_wg * 64 + row];
				}
			}
			const i32 owner_rank = row / ROWS_PER_OWNER;
			const i32 local_row = row - owner_rank * ROWS_PER_OWNER;
			const u32 offset =
				static_cast<u32>(Smem::RECEIVE) + static_cast<u32>(((rank * ROWS_PER_OWNER + local_row) * 68 + 4 * row_chunk) * 4);
			const u32 offset_sum =
				static_cast<u32>(Smem::RECEIVE) + static_cast<u32>(((rank * ROWS_PER_OWNER + local_row) * 68 + 64) * 4);
			// the owner's own rows too (st.async to itself): owners wait on the mbarrier alone, no CTA barrier
			const u32 remote_barrier = ptx::MapShared(receive_barrier, owner_rank);
			ptx::StAsync(ptx::MapShared(smem_base + offset, owner_rank),
				make_uint4(__float_as_uint(sum.x), __float_as_uint(sum.y), __float_as_uint(sum.z), __float_as_uint(sum.w)),
				remote_barrier);
			if (row_chunk == 0)
			{
				ptx::StAsync(ptx::MapShared(smem_base + offset_sum, owner_rank), __float_as_uint(row_sum), remote_barrier);
			}
		}

		if (warp < ROWS_PER_OWNER)
		{
			// this wait is bounded; a timeout makes the sums NaN
			const bool merged = ptx::MbarWaitBounded<1 << 22>(receive_barrier, 0);
			// owner finalize: local row = warp (row = 8 j + head of kv head kv_head), lane = dims 2 lane, 2 lane + 1
			const f32* received = reinterpret_cast<const f32*>(smem + Smem::RECEIVE);
			const i32 local_row = warp;
			f32 even_parts[CLUSTER];
			f32 odd_parts[CLUSTER];
			f32 sum_parts[CLUSTER];
#pragma unroll
			for (i32 src_rank = 0; src_rank < CLUSTER; ++src_rank)
			{
				const float2 pair = *reinterpret_cast<const float2*>(received + (src_rank * ROWS_PER_OWNER + local_row) * 68 + 2 * lane);
				even_parts[src_rank] = pair.x;
				odd_parts[src_rank] = pair.y;
				sum_parts[src_rank] = received[(src_rank * ROWS_PER_OWNER + local_row) * 68 + 64];
			}
			TreeSum(even_parts);
			TreeSum(odd_parts);
			TreeSum(sum_parts);
			const f32 row_sum = sum_parts[0];
			const f32 normalizer = merged ? __fdividef(v_scale, row_sum) : __int_as_float(0x7fffffff);
			const i32 owner_row = rank * ROWS_PER_OWNER + local_row;
			*reinterpret_cast<u32*>(params.out + static_cast<u64>(owner_row >> 3) * 1024 + (8 * kv_head + (owner_row & 7)) * 64
				+ 2 * lane) = GatedRmsNorm2(even_parts[0], odd_parts[0], normalizer, gate_word);
		}
	}

	inline void Launch(const Params& params, cudaStream_t stream)
	{
		OKC_CUDA_CHECK(okc::Launch<ClusterVerifyAttentionKernel>(
			okc::LaunchSpec{ dim3(2 * CLUSTER), dim3(THREADS), SharedLayout::ALLOC, stream, false, dim3(CLUSTER) }, params));
	}
}

// cluster_attention_binding.cu
// Torch bindings of the batch 1 sliding-window cluster kernels, decode and verify. Shape-specialized (16 / 2 heads,
// dim 64, page 1, window 2048); the Python dispatch only sends exactly that layout.

namespace
{
	template<class Params>
	Params MakeSlideParams(const torch::Tensor& qkv, const torch::Tensor& seq_lens, const torch::Tensor& cache_loc,
		const torch::Tensor& k_cache, const torch::Tensor& v_cache, const torch::Tensor& page_table, const torch::Tensor& k_scale,
		const torch::Tensor& v_scale, const torch::Tensor& inv_freq, const torch::Tensor& out, f64 qk_scale)
	{
		Params params{};
		attention::SetCallTensors(params, qkv, seq_lens, cache_loc, k_cache, v_cache, page_table, k_scale, v_scale, out);
		params.inv_freq = inv_freq.data_ptr<f32>();
		params.qk_scale = static_cast<f32>(qk_scale);
		return params;
	}
}

void cluster_decode_attention_run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache,
	torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out,
	double qk_scale)
{
	namespace kernel = attention::cluster::decode;
	kernel::Launch(MakeSlideParams<kernel::Params>(
					   qkv, seq_lens, cache_loc, k_cache, v_cache, page_table, k_scale, v_scale, inv_freq, out, qk_scale),
		at::cuda::getCurrentCUDAStream());
}

void cluster_verify_attention_run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache,
	torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out,
	double qk_scale)
{
	namespace kernel = attention::cluster::verify;
	kernel::Launch(MakeSlideParams<kernel::Params>(
					   qkv, seq_lens, cache_loc, k_cache, v_cache, page_table, k_scale, v_scale, inv_freq, out, qk_scale),
		at::cuda::getCurrentCUDAStream());
}

'''
)

_CLUSTER_ATTENTION_DECLARATIONS = r'''// cluster_attention_declarations.cpp
void cluster_decode_attention_run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache,
	torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out,
	double qk_scale);
void cluster_verify_attention_run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache,
	torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out,
	double qk_scale);

'''


def _cluster_attention_kernel_fn(data, run):
    """Batch 1 sliding: run = _CLUSTER_ATTENTION.cluster_decode_attention_run (decode, one 16-CTA cluster) or _CLUSTER_ATTENTION.cluster_verify_attention_run (verify, one 16-CTA cluster per
    kv head); 16 / 2 heads, dim 64, page 1, window 2048: the dispatch only sends that layout."""
    cfg = data["config"]
    dev = data["qkv"].device
    out = torch.empty((1, cfg["q_len"], 1024), dtype=torch.bfloat16, device=dev)
    run(
        *_call_tensors(data),
        _split_kv_attention_inv_freq(cfg["rope_theta"], dev),
        out,
        cfg["sm_scale"] * cfg["qk_scale_factor"]
    )
    return out


# Build (at import, concurrently)
_NVCC_RELAXED_CONSTEXPR = ("-O3", _extension_SM90A, "--expt-relaxed-constexpr")
_MODS = _extension_build_all(
    "muse_attention_decode",
    {
        "self_gather_verify_full": lambda name: _extension_build(
            name,
            _SELF_GATHER_VERIFY_FULL_DECLARATIONS,
            _SELF_GATHER_VERIFY_FULL_SOURCE,
            [
                "decode_attention_run",
                "sliding_verify_attention_run",
                "single_request_verify_full_run",
                "batched_verify_full_run",
                "batched_verify_sliding_run",
            ],
        ),
        # MODES masks: bit 16 flat, bit m MODE m. split-KV kernels: decode 16 and 32 full (flat L=1), decode 32 sliding (MODE 1)
        "split_kv_decode": lambda name: _extension_build(
            name,
            _SPLIT_KV_ATTENTION_DECLARATIONS,
            _SPLIT_KV_ATTENTION_SOURCE,
            ["split_kv_attention_run"],
            (*_NVCC_RELAXED_CONSTEXPR, "-DSPLIT_KV_ATTENTION_DECODE_MODES=0x10002u"),
        ),
        # the SPLIT_KV_ATTENTION_CODE_SPACE_P build (MODE 3, flat L=8): q_len 8 without a kernel of its own, the fallbacks of the one-wave verify kernels
        "split_kv_verify": lambda name: _extension_build(
            name,
            _SPLIT_KV_ATTENTION_DECLARATIONS,
            _SPLIT_KV_ATTENTION_SOURCE,
            ["split_kv_attention_run"],
            (
                *_NVCC_RELAXED_CONSTEXPR,
                "-DSPLIT_KV_ATTENTION_CODE_SPACE_P",
                "-DSPLIT_KV_ATTENTION_VERIFY_MODES=0x10008u",
            ),
        ),
        # the generic build (MODE 1 at L=8; L=1 is split_kv_decode's MODE 1): every shape without a route of its own
        "split_kv_fallback": lambda name: _extension_build(
            name,
            _SPLIT_KV_ATTENTION_DECLARATIONS,
            _SPLIT_KV_ATTENTION_SOURCE,
            ["split_kv_attention_run"],
            (*_NVCC_RELAXED_CONSTEXPR, "-DSPLIT_KV_ATTENTION_VERIFY_MODES=0x2u"),
        ),
        "cluster_attention": lambda name: _extension_build(
            name,
            _CLUSTER_ATTENTION_DECLARATIONS,
            _CLUSTER_ATTENTION_SOURCE,
            ["cluster_decode_attention_run", "cluster_verify_attention_run"],
            _NVCC_RELAXED_CONSTEXPR,
        ),
    },
)
_SELF_GATHER_VERIFY_FULL, _SPLIT_KV_DECODE, _SPLIT_KV_VERIFY, _SPLIT_KV_FALLBACK, _CLUSTER_ATTENTION = (
    _MODS["self_gather_verify_full"],
    _MODS["split_kv_decode"],
    _MODS["split_kv_verify"],
    _MODS["split_kv_fallback"],
    _MODS["cluster_attention"],
)


# Dispatch
def _split_kv_kernel_fn(data):
    return _split_kv_attention_try(data, _SPLIT_KV_DECODE)


# Decode full at other batches runs flat from these sizes up; shorter or fewer requests are faster per request.
_FLAT_DECODE_MIN_BATCH = 10
_FLAT_DECODE_MIN_KEYS = 40000


def _flat_decode_kernel_fn(data):
    """Decode full off the scored batches: split-KV flat on long contexts; None on short ones (then MODE 1 per request)."""
    return _split_kv_kernel_fn(data) if data["page_table"].shape[1] >= _FLAT_DECODE_MIN_KEYS else None


# (batch, q_len, sliding) -> the shape's kernels, in order; each returns None when the call does not fit it
# fmt: off
_ROUTES = {
    **{(b, 8, True): (_self_gather_kernel_fn,) for b in range(2, 16)},  # verify sliding, other batches: sliding_verify_attention_run
    **{(b, 8, False): (_batched_verify_full_kernel_fn,) for b in range(3, 32)},  # verify full, other batches: batched full verify
    **{(b, 1, False): (_flat_decode_kernel_fn,) for b in range(_FLAT_DECODE_MIN_BATCH, 65)},  # decode full, other batches: flat on long contexts
    (1, 1, True): (lambda data: _cluster_attention_kernel_fn(data, _CLUSTER_ATTENTION.cluster_decode_attention_run),),  # decode 1 sliding: decode cluster
    (1, 1, False): (_self_gather_kernel_fn,),  # decode 1 full: self-gather decode, plan 282
    (16, 1, True): (_self_gather_kernel_fn,),  # decode 16 sliding: self-gather decode, plan 201
    (16, 1, False): (_split_kv_kernel_fn,),  # decode 16 full: split-KV flat
    (32, 1, True): (_split_kv_kernel_fn,),  # decode 32 sliding: split-KV MODE 1
    (32, 1, False): (_split_kv_kernel_fn,),  # decode 32 full: split-KV flat
    (1, 8, True): (lambda data: _cluster_attention_kernel_fn(data, _CLUSTER_ATTENTION.cluster_verify_attention_run),),  # verify 1 sliding: verify cluster, code-space P
    (1, 8, False): (_single_request_verify_full_kernel_fn,),  # verify 1 full: single-request full verify
    (16, 8, True): (_batched_verify_sliding_kernel_fn, _self_gather_kernel_fn,),  # verify 16 sliding: batched sliding verify (else self-gather sliding_verify_attention_run)
    (16, 8, False): (_batched_verify_full_kernel_fn,),  # verify 16 full: batched full verify
    (32, 8, True): (_batched_verify_sliding_kernel_fn,),  # verify 32 sliding: batched sliding verify
    (32, 8, False): (_batched_verify_full_kernel_fn,),  # verify 32 full: batched full verify
}
# fmt: on


def _main_layout(cfg):
    """The specialized kernels' layout, the page size aside: 16 q / 2 kv heads, head dim 64, window 2048 with RoPE or full without."""
    window = cfg["window"]
    return (
        cfg["num_q_heads"] == 16
        and cfg["num_kv_heads"] == 2
        and cfg["head_dim"] == 64
        and window in (0, 2048)
        and bool(window) == bool(cfg["rope_theta"])
    )


def kernel_fn(data):
    cfg = data["config"]
    routes = ()
    if _main_layout(cfg):
        page_size = cfg["page_size"]
        if page_size == 1:
            routes = _ROUTES.get((cfg["batch"], cfg["q_len"], bool(cfg["window"])), ())
        # q_len 8 without a route of its own (another page size, a larger batch, a call its route did not take): code-space P
        if cfg["q_len"] == 8 and page_size > 0 and not page_size & (page_size - 1):
            routes += (_split_kv_verify_kernel_fn,)
    for route in (*routes, _split_kv_fallback_kernel_fn, _split_kv_pieces_kernel_fn, _torch_kernel_fn):
        out = route(data)
        if out is not None:
            return out
###