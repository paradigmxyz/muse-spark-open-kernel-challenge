"""NVFP4 routed experts on sm_90a: weight packing, route split and launch."""

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, load_jit

HIDDEN_SIZE = 4096
TILE_BYTES = 36864

X1_MIN_TOKENS = 1100
X1_KSPLIT_MIN_TOKENS = 1537
X1_STAGE_CLOCKS = {
    16: 1012,
    32: 1100,
    48: 1243,
    80: 1578,
    96: 1746,
    120: 2059,
    144: 2372,
}
X1_FTAB = 4097
X1_SLOTS = 64  # NLOCAL in the kernel file: home experts plus hot-expert copies


@cache_once
def _jit_module():
    return load_jit(
        "muse_spark_nvfp4_moe_sm90",
        cuda_files=["muse_spark/nvfp4_moe_sm90.cuh"],
        cuda_wrappers=[
            (n, f"sglang::muse_spark_nvfp4_moe_sm90::{n}")
            for n in ("moe", "x1", "split")
        ],
    )


def is_supported(layer):
    if (
        not torch.cuda.is_available()
        or torch.version.hip is not None
        or torch.cuda.get_device_capability(layer.gate_up_proj.device) != (9, 0)
        or layer.hidden_size != HIDDEN_SIZE
        or layer.intermediate_size_per_partition != HIDDEN_SIZE
        or not 1 <= layer.top_k <= 8
        or not 1 <= layer.num_local_experts <= 32
    ):
        return False
    for scale in (layer.gate_up_proj_weight_scale, layer.down_proj_weight_scale):
        b = scale.view(torch.uint8)
        if bool(((b > 0x80) | ((b & 0x7F) == 0x7F)).any()):
            return False
    return True


def _k_order(k, device):
    p = torch.arange(k, device=device)
    c, r = p // 64, p % 64
    j, kh, t, kl = r // 16, (r // 8) % 2, (r // 2) % 4, r % 2
    return c * 64 + 16 * t + 4 * j + 2 * kh + kl


# Word bit that dequant_gh's register n % 4 reads code bit 0..3 of nibble n from (nibbles 4..7: 16 higher).
_CODE_BITS = ((6, 7, 8, 15), (28, 29, 30, 5), (25, 26, 27, 2), (4, 0, 1, 3))


def _tile_codes(w, k_order):
    k = w.shape[1] * 2
    codes = torch.stack((w & 15, w >> 4), dim=-1).view(-1, k)[:, k_order]
    a = codes.view(-1, 2, 8, k // 64, 4, 2, 4, 2)
    p = a.permute(0, 3, 2, 6, 4, 7, 5, 1).reshape(-1, k // 64, 32, 4, 8).to(torch.int64)
    word = torch.zeros(p.shape[:-1], dtype=torch.int64, device=p.device)
    for n in range(8):
        for bit in range(4):
            word |= ((p[..., n] >> bit) & 1) << (
                _CODE_BITS[n % 4][bit] + 4 * (n & 4)
            ) % 32
    word = torch.where(word >= 1 << 31, word - (1 << 32), word).to(torch.int32)
    return word.view(torch.uint8).reshape(-1, 8 * k)


def _tile_scales(scale):
    blocks = scale.shape[1]
    b = scale.view(torch.uint8)
    b = torch.where(b == 0x80, torch.zeros_like(b), b)
    value = b.view(torch.float8_e4m3fn).float() * 2.0**-110
    e5m3 = (value.to(torch.bfloat16).view(torch.int16).int() >> 4).to(torch.uint8)
    e5m3 = e5m3.view(-1, 2, 8, blocks // 8, 2, 4)
    return e5m3.permute(0, 3, 2, 5, 4, 1).reshape(-1, 16 * blocks)


def _pack_rows(w, scale, k_order):
    dead = (scale.view(torch.uint8) & 0x7F) == 0
    w = torch.where(dead.repeat_interleave(8, dim=1), torch.zeros_like(w), w)
    return torch.cat((_tile_codes(w, k_order), _tile_scales(scale)), dim=1)


def _pack_projection(w, scale, rows, k_order):
    if (
        w.is_contiguous()
        and scale.is_contiguous()
        and scale.untyped_storage().data_ptr() == w.untyped_storage().data_ptr()
        and scale.data_ptr() == w.data_ptr() + w.nbytes
    ):
        region = w.flatten().as_strided((w.nbytes + scale.nbytes,), (1,))
    else:
        region = torch.cat((w.reshape(-1), scale.reshape(-1).view(torch.uint8)))
        w = region[: w.numel()].view(w.shape)
    tiles = region.view(len(w), -1, TILE_BYTES)
    scale = scale.clone()
    for e in reversed(range(len(w))):
        packed = torch.cat(
            [_pack_rows(w[e][c], scale[e][c], k_order) for c in rows.split(1024)]
        )
        tiles[e].copy_(packed.view(-1, TILE_BYTES))
    return tiles


def pack_nvfp4_experts(layer):
    w13, w2 = layer.gate_up_proj, layer.down_proj
    device = w13.device
    k_order = _k_order(HIDDEN_SIZE, device)
    down_rows = torch.arange(HIDDEN_SIZE, device=device)
    groups = down_rows.view(-1, 8)
    gate_up_rows = torch.cat((groups, groups + HIDDEN_SIZE), dim=1).flatten()

    def global_scale(scale):
        return (scale.float() * 2.0**109).contiguous()

    return {
        "w13": _pack_projection(
            w13, layer.gate_up_proj_weight_scale, gate_up_rows, k_order
        ),
        "w2": _pack_projection(w2, layer.down_proj_weight_scale, down_rows, k_order),
        "gs13": global_scale(layer.gate_up_proj_weight_scale_2[:, 0]),
        "gs2": global_scale(layer.down_proj_weight_scale_2),
    }


@triton.jit
def _x1_combine(
    y_ptr,
    pos_ptr,
    tw_ptr,
    nw_ptr,
    out_ptr,
    D: tl.constexpr,
    K: tl.constexpr,
    EPS: tl.constexpr,
):
    t = tl.program_id(0)
    j = tl.arange(0, D)
    r = j % 256
    scale = tl.load(
        nw_ptr
        + j
        - r
        + 64 * (2 * (r // 128) + (r // 2) % 2)
        + 16 * ((r // 32) % 4)
        + (r // 4) % 8
        + 8 * (r % 2)
    )
    acc = tl.zeros([D], dtype=tl.float32)
    for k in tl.static_range(K):
        p = tl.load(pos_ptr + t * K + k)
        if p >= 0:
            y = tl.load(y_ptr + p.to(tl.int64) * D + j).to(tl.float32) * scale
            acc += y * (
                tl.load(tw_ptr + t * K + k) / tl.sqrt(tl.sum(y * y, 0) / D + EPS)
            )
    acc = tl.reshape(
        tl.permute(tl.reshape(acc, [16, 2, 4, 8, 2, 2]), [0, 1, 4, 2, 5, 3]), [D]
    )
    tl.store(out_ptr + t.to(tl.int64) * D + j, acc.to(tl.bfloat16))


@cache_once
def _x1_state(device_index):
    best, first = [0.0] * X1_FTAB, [16] * X1_FTAB
    for r in range(1, X1_FTAB):
        best[r], first[r] = min(
            (best[max(0, r - w)] + c, w) for w, c in X1_STAGE_CLOCKS.items()
        )
    device = torch.device("cuda", device_index)
    return (
        torch.tensor(first, dtype=torch.int32, device=device),
        torch.zeros((64 + 58 * 1536 + 8 * 264 + 8,), dtype=torch.int32, device=device),
        torch.empty((128 * 2 * 12 * 256 * 4,), dtype=torch.float32, device=device),
    )


@cache_once
def _num_sms(device_index):
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@cache_once
def _norm_weight(weight):
    return weight.float().contiguous()


def split_routes(topk_ids, copy_slots, stat, copies, num_local, rank, iters):
    """This rank's local slot ids (home, then copies, else -1) for global slot ids."""
    ids = topk_ids.to(torch.int32).contiguous()
    out = torch.empty_like(ids)
    _jit_module().split(ids, copy_slots, out, stat, copies, num_local, rank, iters)
    return out


def muse_spark_nvfp4_moe_sm90(layer, x, topk_ids, topk_weights):
    module = _jit_module()
    weights = layer.sm90_w13, layer.sm90_w2, layer.sm90_gs13, layer.sm90_gs2
    norm_weight = _norm_weight(layer._post_expert_norm_weight)
    eps, lstart = layer._post_expert_norm_eps, layer.local_expert_offset
    home, x1 = layer.num_local_experts, X1_MIN_TOKENS <= x.shape[0] <= 4 * X1_FTAB
    if len(weights[0]) != home:
        # Hot-expert copy slots sit behind the home slots; only X1 addresses them.
        split = getattr(layer, "hot_split", None)
        if split is not None and x1:
            topk_ids, lstart = split(topk_ids), 0
        else:
            weights = tuple(t[:home] for t in weights)
    x = x.contiguous()
    ids = topk_ids.to(torch.int32).contiguous()
    tw = topk_weights.to(torch.float32).contiguous()
    num_tokens, dev = x.shape[0], x.device

    def empty(*shape, dtype=torch.bfloat16):
        return torch.empty(shape, dtype=dtype, device=dev)

    out = empty(num_tokens, HIDDEN_SIZE)
    if num_tokens == 0:
        return out
    top_k = ids.shape[1]
    routes = num_tokens * top_k
    sms = _num_sms(dev.index)
    if x1:
        idx = empty(3 * routes, dtype=torch.int32)
        buf = empty(2, routes + max(32, len(weights[0])) * 144, HIDDEN_SIZE)
        ksplit = 128 if num_tokens >= X1_KSPLIT_MIN_TOKENS else 32
        module.x1(
            x, ids, *weights, *_x1_state(dev.index), idx, buf, lstart, ksplit, sms
        )
        _x1_combine[(num_tokens,)](
            buf,
            idx[2 * routes :],
            tw,
            norm_weight,
            out,
            D=HIDDEN_SIZE,
            K=top_k,
            EPS=eps,
            num_warps=4,
        )
        return out
    ks = num_tokens <= 64
    item_tokens = 32 if ks else 96
    max_items = min(routes, len(weights[0]) - (-routes // item_tokens))
    rows = min(max_items, 30 - (-num_tokens // item_tokens))
    route_shift = (top_k - 1).bit_length()
    slots = num_tokens << route_shift
    items = empty(max_items, 4, dtype=torch.int32)
    perm = empty(2 * slots, dtype=torch.int32)
    xp = torch.empty_like(x)
    inter = empty(routes, HIDDEN_SIZE)
    y = (
        empty(slots, HIDDEN_SIZE, dtype=torch.float32)
        if ks
        else empty(slots, HIDDEN_SIZE + 64)
    )
    module.moe(
        ids,
        x,
        tw,
        norm_weight,
        out,
        items,
        perm,
        xp,
        inter,
        y,
        *weights,
        eps,
        lstart,
        route_shift,
        rows,
    )
    return out
