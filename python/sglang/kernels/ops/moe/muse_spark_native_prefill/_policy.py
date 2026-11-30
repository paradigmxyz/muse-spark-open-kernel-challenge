"""Pure CPU admission/resource algebra. These bounds are not GPU measurements."""

HIDDEN, TOPK, LOCAL, MIN_ROWS, MAX_ROWS, WAVE = 4096, 8, 32, 1, 16384, 8192


def wave_ranges(tokens):
    if not MIN_ROWS <= tokens <= MAX_ROWS:
        raise ValueError(f"Native projection range is {MIN_ROWS}..{MAX_ROWS}")
    count = (tokens + WAVE - 1) // WAVE
    small, extra = divmod(tokens, count)
    offset = 0
    result = []
    for i in range(count):
        rows = small + (i < extra)
        result.append((offset, offset + rows))
        offset += rows
    return result


def layer_supported(layer):
    q = getattr(layer, "quant_config", None)
    runner = getattr(layer, "moe_runner_config", None)
    return (
        type(layer).__name__ == "MuseSpark1xFp4Experts"
        and getattr(layer, "use_marlin", False)
        and getattr(layer, "_sm_major", 0) == 9
        and getattr(layer, "_sm_minor", -1) == 0
        and getattr(layer, "hidden_size", None) == HIDDEN
        and getattr(layer, "intermediate_size_per_partition", None) == HIDDEN
        and getattr(layer, "num_local_experts", None) == LOCAL
        and getattr(layer, "global_num_experts", None) == 256
        and getattr(layer, "top_k", None) == TOPK
        and getattr(q, "group_size", None) == 16
        and getattr(runner, "is_gated", False)
        and getattr(runner, "activation", None) == "silu"
        and getattr(runner, "num_fused_shared_experts", 0) == 0
        and not getattr(layer, "use_megamoe", False)
        and getattr(layer, "w13_bias", None) is None
        and getattr(layer, "w2_bias", None) is None
        and getattr(layer, "_native_contiguous_expert_map", False)
        and getattr(layer, "local_expert_offset", -1) in range(0,225,32)
    )


def _supported_route_layout(tensor):
    # Contiguous rows or views into the packed SP gather.
    return tensor.is_contiguous() or tensor.stride() in (
        (2 * TOPK, 1), (HIDDEN // 2 + 2 * TOPK, 1),
    )


def support_reason(layer, x, scores, ids, norm_weight):
    if not layer_supported(layer) or not getattr(layer,"_native_weight_storage_ready",False):
        return "unsupported_layer"
    if len(x.shape) != 2 or x.shape[1] != HIDDEN or not MIN_ROWS <= x.shape[0] <= MAX_ROWS:
        return "unsupported_shape"
    if (
        str(x.dtype) != "torch.bfloat16"
        or x.device.type != "cuda"
        or (not x.is_contiguous() and x.stride() != (HIDDEN + 4 * TOPK, 1))
    ):
        return "unsupported_activation"
    if (tuple(ids.shape) != (len(x), TOPK)
            or str(ids.dtype) not in ("torch.int32", "torch.int64")
            or not _supported_route_layout(ids)):
        return "unsupported_routes"
    if (tuple(scores.shape) != (len(x), TOPK) or str(scores.dtype) != "torch.float32"
            or not _supported_route_layout(scores)):
        return "unsupported_scores"
    if norm_weight is None or tuple(norm_weight.shape) != (HIDDEN,) or str(norm_weight.dtype) != "torch.bfloat16":
        return "unsupported_norm"
    for name, n in (("w13",8192),("w2",4096)):
        gs = getattr(layer,name+"_weight_scale_2",None)
        packed = getattr(layer,"native_"+name+"_packed",None)
        native_scale = getattr(layer, f"native_{name}_weight_scale_2_fp32", None)
        tensors = (packed,gs)
        if (packed is None or tuple(packed.shape)!=(LOCAL,n//128,64,4608)
            or str(packed.dtype)!="torch.uint8"):
            return "unsupported_native_storage"
        if (gs is None or tuple(gs.shape)!=(LOCAL,) or str(gs.dtype)!="torch.bfloat16"
            or not all(t.is_contiguous() for t in tensors)):
            return "unsupported_weight_layout"
        if (native_scale is None or tuple(native_scale.shape) != (LOCAL,)
                or str(native_scale.dtype) != "torch.float32"
                or not native_scale.is_contiguous() or native_scale.requires_grad):
            return "unsupported_native_scale"
        if any(t.device != x.device for t in (*tensors, native_scale)):
            return "mixed_devices"
    if any(t.device != x.device for t in (scores,ids,norm_weight)):
        return "mixed_devices"
    if x.requires_grad or scores.requires_grad:
        return "autograd_not_supported"
    return None
