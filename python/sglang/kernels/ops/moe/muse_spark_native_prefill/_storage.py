"""Experimental one-copy stored-Marlin layout; default off, GPU UNVERIFIED."""
from contextlib import nullcontext
from functools import wraps
from pathlib import Path

from ._policy import layer_supported


def eligibility_reason(runner, config):
    """Only normal local, resident, immutable default-loader inference."""
    from sglang.srt.model_loader.loader import DefaultModelLoader, ModelOptModelLoader

    if type(runner.loader) not in (DefaultModelLoader, ModelOptModelLoader):
        return "unsupported_loader"
    load = runner.load_config
    fmt = getattr(load.load_format, "value", load.load_format)
    if fmt not in ("auto", "pt", "safetensors"):
        return "unsupported_load_format"
    if not Path(runner.model_config.model_path).is_dir():
        return "local_checkpoint_required"
    if type(runner.loader) is ModelOptModelLoader:
        import torch
        model, options = runner.model_config, load.modelopt_config
        paths = ("checkpoint_restore_path","checkpoint_save_path","export_path")
        if (model.quantization != "modelopt_fp4" or model.dtype != torch.bfloat16
            or getattr(model,"modelopt_quant",None) or not model._is_already_quantized()
            or any(getattr(load,"modelopt_"+key,None) for key in paths)
            or options is not None and (options.quantize_and_serve
                or any(getattr(options,key) for key in paths))):
            return "unsupported_modelopt_workflow"
    if (load.model_loader_extra_config or load.weight_cache_mode != "off"
        or load.remote_instance_weight_loader_transfer_engine is not None
        or load.remote_instance_weight_loader_seed_instance_ip is not None):
        return "external_or_custom_weights"
    if (runner.device != "cuda" or runner.is_draft_worker
        or getattr(runner, "startup_weight_load", None) is not None
        or runner.memory_saver_adapter.enabled
        or runner.remote_instance_weight_transporter.engine is not None
        or runner.remote_instance_weight_transporter.weight_info is not None
        or getattr(runner.model_config,"model_weights",None) is not None):
        return "unsupported_weight_lifecycle"
    features, offload, moe, overlap, graph, lora, parallel = config
    if (features.enable_memory_saver or features.enable_weights_cpu_backup
        or features.enable_draft_weights_cpu_backup or offload.cpu_offload_gb
        or offload.offload_group_size != -1 or lora.enable_lora
        or moe.enable_eplb or moe.elastic_ep_backend is not None
        or moe.ep_join_mode is not None or moe.enable_elastic_expert_backup
        or overlap.enable_two_batch_overlap or overlap.enable_single_batch_overlap
        or parallel.nnodes != 1):
        return "offload_reload_remote_or_overlap_not_supported"
    if graph.enable_torch_compile:
        return "compiler_not_supported"
    for phase in ("decode", "prefill"):
        if getattr(graph.cuda_graph_config, phase).backend not in (
            "disabled", "full", "breakable"):
            return "graph_backend_not_supported"
    return None


def _validate(layer):
    import torch
    if layer.params_dtype != torch.bfloat16:
        raise ValueError("Native storage requires BF16 expert activations")
    for name, n in (("w13", 8192), ("w2", 4096)):
        code, sf = getattr(layer, name+"_weight"), getattr(layer, name+"_weight_scale")
        gs = getattr(layer, name+"_weight_scale_2")
        if (tuple(code.shape) != (32,256,n*2) or code.dtype != torch.int32
            or tuple(sf.shape) != (32,256,n) or sf.element_size() != 1
            or tuple(gs.shape) != (32,) or gs.dtype != torch.bfloat16
            or code.device.type != "cuda"
            or not all(t.device == code.device and t.is_contiguous() for t in (code,sf,gs))):
            raise ValueError("Native storage requires prepared resident group16 Marlin")
    if layer.w13_weight.device != layer.w2_weight.device:
        raise ValueError("Native storage projections must share one device")


def _convert_projection(layer, name, n):
    """No old projection escapes this helper; output is final owned storage."""
    import torch
    from ._repack import repack_projection
    code, sf = getattr(layer,name+"_weight"), getattr(layer,name+"_weight_scale")
    output = torch.empty((32,n//128,64,4608),dtype=torch.uint8,device=code.device)
    repack_projection(code,sf,output,n=n)
    # The native binding consumes FP32 scales; keep the BF16 Marlin scales.
    global_scale = getattr(layer, f"{name}_weight_scale_2").detach().to(torch.float32)

    torch.cuda.current_stream(code.device).synchronize()
    layer.register_parameter("native_"+name+"_packed",
                             torch.nn.Parameter(output,requires_grad=False))
    layer.register_buffer(
        f"native_{name}_weight_scale_2_fp32", global_scale, persistent=False
    )
    delattr(layer,name+"_weight")
    delattr(layer,name+"_weight_scale")


def prepare_model(runner):
    """Called after load_model returns, before topk/pointer/graph preparation."""
    from sglang.srt.runtime_context import get_exec, get_lora, get_parallel
    model = runner.model
    from sglang.srt.models.muse_spark import MuseSparkTextForCausalLM
    from sglang.srt.models.muse_spark_omni import MuseSparkForConditionalGeneration
    if type(model) not in (MuseSparkTextForCausalLM, MuseSparkForConditionalGeneration):
        return 0
    if getattr(model,"_native_weight_storage_active",False):
        raise RuntimeError("Native weight storage preparation is not reloadable")
    e = get_exec()
    reason = eligibility_reason(runner,(e.features,e.offload,e.moe,e.overlap,
                                        e.graph,get_lora(),get_parallel()))
    if reason is not None:
        # Keep the original Marlin parameters for unsupported inference lifecycles.
        return 0

    for layer in model.modules():
        if layer_supported(layer):
            _validate(layer)
    import torch
    count = 0
    for layer in model.modules():
        if layer_supported(layer):
            _convert_projection(layer,"w13",8192)

            torch.cuda.empty_cache()
            _convert_projection(layer,"w2",4096)
            torch.cuda.empty_cache()
            layer._native_weight_storage_ready = True
            model._native_weight_storage_device = layer.native_w13_packed.device
            count += 1
    if count:
        model._native_weight_storage_active = True
        model._derived_weight_cache_error = "Native resident weights require a restart for weight updates"
    return count


def model_session(model, stream=None, *, prepare=False):
    if not getattr(model,"_native_weight_storage_active",False):
        return nullcontext()
    import torch
    from ._runtime import graph_session
    if stream is None:
        stream = torch.cuda.current_stream(model._native_weight_storage_device)
    return graph_session(stream,prepare=prepare)


def storage_forward(fn):
    """Outer eager/runner lease also spans graph replay and final TP reduction."""
    @wraps(fn)
    def call(self,*args,**kwargs):
        model = getattr(self,"model",None)
        if not getattr(model,"_native_weight_storage_active",False):
            return fn(self,*args,**kwargs)
        import torch
        with model_session(model,torch.cuda.current_stream(self.gpu_id),prepare=True):
            return fn(self,*args,**kwargs)
    return call
