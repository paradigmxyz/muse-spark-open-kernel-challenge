"""One-shot, log-only synthetic MoE experiment. GPU work lives in a subprocess.

Importing this module does not import torch, humming, or any kernel modules.
The child deliberately has no model, runtime context, or distributed group.
"""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import logging
import os
import random
import statistics
import subprocess
import sys
import time

logger = logging.getLogger(__name__)
PROBE_TIMEOUT_S = 180
CHILD_BUDGET_S = 150
MEMORY_BUDGET_BYTES = 2 * 1024**3
E, GLOBAL_E, M, N, K = 8, 64, 512, 8192, 4096
# Per-rank expert work of one 16K-token prefill chunk at EP8, topk 8: about
# 16K local rows over 8 experts. topk=1 keeps Marlin's caches within budget.
CHUNK_ROWS, HIDDEN, INTER = 16384, 4096, 4096
_ALREADY_RAN = False
# Compact, rounded probe results for /server_info (rank 0's scheduler process).
_SUMMARY = {}

# (log name, field, summary key, kind): ms -> 3 decimals, rel -> 3 significant.
_SUMMARY_FIELDS = (
    ("chunk_marlin", "median_ms", "chunk_marlin_ms", "ms"),
    ("chunk_triton", "median_ms", "chunk_triton_ms", "ms"),
    ("chunk_dequant", "median_ms", "chunk_dequant_ms", "ms"),
    ("chunk_triton_vs_marlin", "relative_l2", "rel_l2_triton", "rel"),
    ("chunk_triton_vs_marlin", "max_slot_relative_l2", "max_slot_rel_l2_triton", "rel"),
    ("chunk_dequant_vs_marlin", "relative_l2", "rel_l2_dequant", "rel"),
    ("chunk_dequant_vs_marlin", "max_slot_relative_l2", "max_slot_rel_l2_dequant", "rel"),
    ("chunk_triton", "first_call_s", "chunk_triton_first_call_s", "ms"),
    ("marlin_gemm1", "median_ms", "marlin_gemm1_ms", "ms"),
    ("humming_gemm1", "median_ms", "humming_gemm1_ms", "ms"),
    ("humming_vs_marlin", "relative_l2", "rel_l2_humming", "rel"),
    ("dequant_sequential", "median_ms", "dequant_seq_gemm1_ms", "ms"),
    ("dequant_overlapped", "median_ms", "dequant_overlap_gemm1_ms", "ms"),
    ("total_seconds", None, "child_seconds", "ms"),
)


def _round(value, kind):
    value = float(value)
    return round(value, 3) if kind == "ms" else float(f"{value:.3g}")


def _summarize(output):
    """Parse the child's [moe-probe] lines into a few rounded scalars."""
    if isinstance(output, bytes):
        output = output.decode("utf-8", errors="replace")
    summary, fails, decode, equal = {}, [], [], True
    for line in (output or "").splitlines():
        if not line.startswith("[moe-probe] "):
            continue
        words = line[len("[moe-probe] "):].split()
        if not words:
            continue
        name = words[0].split("=", 1)[0]
        fields = dict(w.split("=", 1) for w in words if "=" in w)
        if len(words) > 1 and words[1] == "FAIL":
            fails.append(name)
            continue
        if name == "budget" and words[1:2] == ["exhausted"]:
            summary["budget_exhausted"] = True
            continue
        if name == "decode" and "T" in fields:
            try:
                decode.append(
                    f"t{fields['T']}:{fields['old_block']}->{fields['new_block']}:"
                    f"{float(fields['old_median_ms']):.3f}->"
                    f"{float(fields['new_median_ms']):.3f}"
                )
                equal = equal and fields.get("equal") == "True"
            except (KeyError, ValueError):
                pass
            continue
        for source, field, key, kind in _SUMMARY_FIELDS:
            value = fields.get(field if field else name)
            if source == name and value is not None:
                try:
                    summary[key] = _round(value, kind)
                except ValueError:
                    pass
    if decode:
        summary["decode_block_ms"] = " ".join(decode)
        summary["decode_equal"] = equal
    for line in (output or "").splitlines():
        if not line.startswith(("[moe-probe] decode_", "[moe-probe] kv_store_check ")):
            continue
        words = line[len("[moe-probe] "):].split()
        fields = dict(w.split("=", 1) for w in words if "=" in w)
        try:
            if words[0] == "decode_graph":
                for key in ("node_us", "eager_launch_us"):
                    summary["dec_graph_" + key] = round(float(fields[key]), 3)
            elif words[0] == "decode_dense":
                for key, value in fields.items():
                    if key.endswith("_us"):
                        summary[f"dec_m{fields['m']}_{key}"] = round(float(value), 2)
            elif words[0] == "decode_router_check":
                summary["dec_router_tf32_err"] = float(fields["tf32_err"])
                summary["dec_router_gemv_err"] = float(fields["gemv_err"])
                summary["dec_router_gemv_det"] = fields["gemv_deterministic"] == "True"
            elif words[0] == "kv_store_check" and "T" in fields:
                ok = all(v == "True" for k, v in fields.items() if k.endswith("_equal"))
                key = "kv_store_bytes_equal"
                summary[key] = summary.get(key, True) and ok
                checked = summary.get("kv_store_checked_t", "").split()
                summary["kv_store_checked_t"] = " ".join(checked + [f"t{fields['T']}"])
            elif words[0] == "decode_marlin":
                key = f"dec_marlin_m{fields['m']}_b{fields['block']}"
                summary[key + "_us"] = round(float(fields["chain_us"]), 2)
                summary[f"dec_marlin_m{fields['m']}_hit"] = int(fields["local_experts_hit"])
        except (KeyError, ValueError, IndexError):
            pass
    if fails:
        summary["fail_sections"] = ",".join(fails)
    return summary


def _path_status(module, attr, flag, model):
    prepared = sum(
        1 for m in model.modules() if getattr(m, attr, None) is not None
    ) if model is not None else 0
    return {
        "flag": bool(flag),
        "prepared_layers": prepared,
        "disabled": bool(module._DISABLED),
        "active": bool(flag) and prepared > 0 and not module._DISABLED,
        "calls": int(module.STATS["calls"]),
        "tokens": int(module.STATS["tokens"]),
    }


def internal_state(model):
    """Opt-in /server_info block. Humming reads its device replay counter here."""
    state = dict(_SUMMARY)
    if getattr(model, "_mdk_status", None) is not None:
        state.update(model._mdk_status)
        if getattr(model, "_mdk_calls", None) is not None:
            state["mdk_calls"] = model._mdk_calls.item()
    state.update(getattr(model, "_rsk_status", {}))
    if getattr(model, "_mpk_status", None) is not None:
        state.update(model._mpk_status)
        if getattr(model, "_mpk_calls", None) is not None:
            state["mpk_calls"] = model._mpk_calls.item()
    try:
        from sglang.srt.runtime_context import get_exec

        moe = get_exec().moe
        if getattr(moe, "enable_muse_spark_moe_humming_prefill", False) and model is not None:
            for layer in model.modules():
                if (reason := getattr(layer, "_muse_humming_error", None)) is not None:
                    state.update(humming_active=False, humming_calls=0, humming_reason=reason,
                                 humming_scratch_bytes=0, humming_selftest_maxdiff=None)
                    break
                gate = getattr(layer, "_muse_humming_gate", None)
                if gate is not None:
                    state.update(gate.report())
                    break
        for prefix, module_name, attr, flag in (
            ("dequant", "nvfp4_marlin_dequant", "_nvfp4_dequant",
             getattr(moe, "enable_muse_spark_moe_dequant_prefill", False)),
            ("triton", "nvfp4_triton_moe", "_nvfp4_triton",
             getattr(moe, "enable_muse_spark_moe_triton_prefill", False)),
        ):
            try:
                import importlib

                module = importlib.import_module("sglang.srt.layers.muse_spark." + module_name)
                for key, value in _path_status(module, attr, flag, model).items():
                    state[f"{prefix}_{key}"] = value
            except Exception as exc:
                state[f"{prefix}_error"] = type(exc).__name__
    except Exception as exc:
        state["status_error"] = type(exc).__name__
    for name in ("graph_probe", "graph_profile", "fp8_kv_store"):
        status = getattr(sys.modules.get(f"sglang.srt.layers.muse_spark.{name}"), "STATUS", None)
        if isinstance(status, dict):
            state.update(status)
    for key, module_name, attr in (
        ("router_fp32_gemv_calls", "sglang.srt.layers.muse_spark.router_fp32_gemv", "STATS"),
        ("fa3_fused_kv_store_calls", "sglang.srt.models.muse_spark", "FUSED_KV_STORE_STATS"),
    ):
        stats = getattr(sys.modules.get(module_name), attr, None)
        if isinstance(stats, dict):
            state[key] = int(stats.get("calls", 0))
    return state


def _parent_log(message, *args):
    # Logging handlers are also outside the optional probe's trust boundary.
    try:
        logger.info(message, *args)
    except Exception:
        pass


def _stdout_lines(output):
    if isinstance(output, bytes):
        output = output.decode("utf-8", errors="replace")
    for line in (output or "").splitlines():
        if line.startswith("[moe-probe]"):
            _parent_log("%s", line)


def maybe_run_moe_probe():
    """Run once per TP process, before KV sizing; never allocate parent tensors."""
    global _ALREADY_RAN
    rank = None
    try:
        started = time.monotonic()
        if _ALREADY_RAN:
            return
        from sglang.srt.runtime_context import get_exec, get_parallel

        if not get_exec().moe.muse_spark_moe_probe:
            return
        _ALREADY_RAN = True
        rank = get_parallel().tp_rank
        import torch

        result = subprocess.run(
            [sys.executable, "-m", "sglang.srt.layers.muse_spark.moe_probe",
             "--device", str(torch.cuda.current_device())],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=PROBE_TIMEOUT_S,
            env=os.environ.copy(),
        )
        _SUMMARY.update(_summarize(result.stdout))
        _SUMMARY["probe_rc"] = result.returncode
        _SUMMARY["probe_elapsed_s"] = round(time.monotonic() - started, 1)
        if rank == 0:
            _stdout_lines(result.stdout)
            tail = (result.stderr or "")[-300:] if result.returncode else ""
            _parent_log(
                "[moe-probe] subprocess rc=%s elapsed_s=%.3f stderr_tail=%r",
                result.returncode, time.monotonic() - started, tail,
            )
    except subprocess.TimeoutExpired as exc:
        try:
            _SUMMARY.update(_summarize(exc.stdout))
            _SUMMARY["probe_rc"] = "timeout"
        except Exception:
            pass
        if rank == 0:
            _stdout_lines(exc.stdout)
            _parent_log(
                "[moe-probe] subprocess timeout limit_s=%s elapsed_s=%.3f",
                PROBE_TIMEOUT_S, time.monotonic() - started,
            )
    except Exception as exc:
        _SUMMARY["probe_rc"] = "error:" + type(exc).__name__
        if rank == 0:
            _parent_log("[moe-probe] subprocess FAIL %s: %.200s", type(exc).__name__, exc)


def _log(message):
    print("[moe-probe] " + message, flush=True)


class _BudgetExhausted(Exception):
    pass


class _Budget:
    def __init__(self, seconds):
        self.started = time.monotonic()
        self.deadline = self.started + seconds

    def check(self):
        if time.monotonic() >= self.deadline:
            raise _BudgetExhausted()


def _block_size(tokens, topk, divisor):
    # Stock _marlin_moe_block_size_m, with local/global divisor explicit.
    for block in (8, 16, 32, 48, 64):
        if tokens * topk / divisor / block < 0.9:
            break
    return block


class _Probe:
    def __init__(self, device, budget):
        self.device_index = device
        self.budget = budget
        self.torch = None
        self.ready = False
        self.data = None

    def setup(self):
        self.budget.check()
        if self.ready:
            return
        import torch

        self.torch = torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        torch.cuda.set_device(self.device_index)
        self.device = torch.device("cuda", self.device_index)
        total = torch.cuda.get_device_properties(self.device).total_memory
        # Fail allocations instead of allowing temporary conversion buffers to grow.
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, MEMORY_BUDGET_BYTES / total), self.device
        )
        torch.cuda.reset_peak_memory_stats(self.device)
        torch.set_num_threads(1)
        random.seed(20261115)
        torch.manual_seed(20261115)
        torch.cuda.manual_seed(20261115)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        self.ready = True

    def info(self, section):
        t = self.torch
        _log(
            f"{section} cuda={t.version.cuda} device={t.cuda.get_device_name(self.device)!r} "
            f"capability={t.cuda.get_device_capability(self.device)}"
        )

    def import_humming(self):
        self.budget.check()
        import humming

        try:
            version = importlib.metadata.version("humming-kernels")
        except importlib.metadata.PackageNotFoundError:
            version = getattr(humming, "__version__", "unknown")
        _log(f"import_humming version={version} file={getattr(humming, '__file__', None)!r}")

    def weights(self):
        if self.data is not None:
            return self.data
        self.budget.check()
        t, device = self.torch, self.device
        from sglang.srt.layers.quantization.marlin_utils_fp4 import (
            _permute_moe_fp4_scales_for_marlin,
            _repack_moe_fp4_weight_for_marlin,
            nvfp4_marlin_process_global_scale,
            nvfp4_marlin_process_scales,
        )

        q = t.empty((E, N, K // 2), dtype=t.uint8, device=device)
        scales = t.empty((E, N, K // 16), dtype=t.float8_e4m3fn, device=device)
        for expert in range(E):
            self.budget.check()
            q[expert].random_(0, 256)
            # Positive, finite, normal E4M3 values (no subnormals or zeros).
            scales[expert].copy_(
                t.randn((N, K // 16), device=device).abs_().clamp_(0.125, 4.0)
            )
        gs = t.rand(E, device=device) * 0.009 + 0.001
        x = t.randn((E, M, K), device=device, dtype=t.bfloat16)
        perm = t.empty(0, dtype=t.int32, device=device)
        self.budget.check()
        packed = _repack_moe_fp4_weight_for_marlin(
            q, num_experts=E, size_n=N, size_k=K, perm=perm
        )
        self.budget.check()
        packed_scales = _permute_moe_fp4_scales_for_marlin(
            scales.to(t.bfloat16), num_experts=E, size_n=N, size_k=K,
            group_size=16, process_scales=nvfp4_marlin_process_scales,
        )
        processed_gs = nvfp4_marlin_process_global_scale(gs.to(t.bfloat16))
        self.data = dict(
            q=q, scales=scales, gs=gs, x=x, packed=packed, packed_scales=packed_scales,
            processed_gs=processed_gs,
        )
        _log(f"synthetic E={E} global_E={GLOBAL_E} N={N} K={K} m={M} seed=20261115")
        return self.data

    def marlin(self, x, ids, block, is_ep):
        """Prepare routing outside timing, then return Muse's GEMM1 call."""
        self.budget.check()
        t, d = self.torch, self.weights()
        from sgl_kernel.scalar_type import scalar_types
        from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
        from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
        from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace

        routing = moe_align_block_size(
            ids, block, GLOBAL_E if is_ep else E,
            return_inactive_prefix_count=not is_ep,
        )
        workspace = marlin_make_workspace(self.device, max_blocks_per_sm=4)
        topk = ids.shape[1]
        scores = t.ones(ids.shape, device=self.device, dtype=t.float32)
        out = t.empty((x.shape[0] * topk, N), device=self.device, dtype=t.bfloat16)

        def run():
            return moe_wna16_marlin_gemm(
                x, out, d["packed"], None, d["packed_scales"], d["processed_gs"],
                None, None, None, workspace, *routing, scores,
                moe_block_size=block, top_k=topk, mul_topk_weights=False, is_ep=is_ep,
                b_q_type=scalar_types.float4_e2m1f, size_m=x.shape[0], size_n=N,
                size_k=K, is_k_full=True, use_atomic_add=False, use_fp32_reduce=True,
                is_zp_float=False, expert_ids_are_sorted=True,
                has_inactive_prefix_count=not is_ep,
            )

        return run

    def median(self, run):
        t = self.torch
        for _ in range(2):
            self.budget.check()
            run()
        t.cuda.synchronize(self.device)
        start, stop = t.cuda.Event(enable_timing=True), t.cuda.Event(enable_timing=True)
        times = []
        for _ in range(5):
            self.budget.check()
            start.record()
            run()
            stop.record()
            stop.synchronize()
            times.append(start.elapsed_time(stop))
        return statistics.median(times)

    def timing(self, name, run, flops=None):
        ms = self.median(run)
        rate = f" tflops={flops / (ms * 1e9):.4f}" if flops is not None else ""
        _log(f"{name} median_ms={ms:.6f}{rate} warmups=2 runs=5")

    def compare(self, name, actual, expected):
        self.budget.check()
        t = self.torch
        # Row chunks avoid three simultaneous full FP32 output copies.
        a, b = actual.reshape(-1, N), expected.reshape(-1, N)
        maximum = equal = error2 = norm2 = 0.0
        for start in range(0, a.shape[0], 128):
            self.budget.check()
            aa, bb = a[start:start + 128], b[start:start + 128]
            if not (t.isfinite(aa).all() & t.isfinite(bb).all()).item():
                raise ValueError(f"{name}: non-finite output")
            delta = aa.float() - bb.float()
            maximum = max(maximum, delta.abs().max().item())
            equal += t.eq(aa, bb).sum().item()
            error2 += delta.double().square().sum().item()
            norm2 += bb.double().square().sum().item()
        relative = (error2 / norm2)**0.5 if norm2 else (0.0 if not error2 else float("inf"))
        _log(
            f"{name} shape={tuple(actual.shape)} max_diff={maximum:.9g} "
            f"bit_exact_fraction={equal / actual.numel():.9f} relative_l2={relative:.9g}"
        )

    def humming(self, d):
        """w13-only transcription of humming_utils and HummingRunnerCore glue."""
        self.budget.check()
        t = self.torch
        from humming.config import GemmType
        from humming.layer import HummingInputSchema, HummingMethod
        from humming.schema import BaseWeightSchema
        from sglang.srt.environ import envs

        layer = t.nn.Module()
        layer.hidden_size = K
        layer.intermediate_size_per_partition = N // 2
        layer.num_local_experts = E
        layer.num_experts = E
        layer.params_dtype = layer.param_dtype = t.bfloat16
        layer.with_bias = False
        layer.layer_name = "moe_probe"
        schema = BaseWeightSchema.from_config(
            {"quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": 16}
        )
        # Clones protect the shared synthetic checkpoint from in-place conversion.
        tensors = {
            "weight": d["q"].clone(), "weight_scale": d["scales"].clone(),
            "weight_scale_2": d["gs"].clone(),
        }
        schema, tensors = schema.convert_humming(
            tensors=tensors, shape_n_stacks=[N // 2] * 2, shape_k_stacks=[K],
            num_experts=E, param_dtype=t.bfloat16,
        )
        input_schema = HummingInputSchema()
        layer.weight_schemas = {"w13": schema}
        layer.input_schemas = {"w13": input_schema}
        for name, tensor in tensors.items():
            setattr(layer, "w13_" + name, t.nn.Parameter(tensor, requires_grad=False))
        del tensors
        self.budget.check()
        HummingMethod.prepare_layer_meta(
            layer=layer, shape_n=N, shape_k=K, pad_n_to_multiple=256,
            pad_k_to_multiple=128, input_schema=input_schema, weight_schema=schema,
            has_bias=False, num_experts=E, torch_dtype=t.bfloat16, sublayer_name="w13",
        )
        self.budget.check()
        HummingMethod.transform_humming_layer(layer, sublayer_name="w13")
        if not hasattr(layer, "locks"):
            layer.register_buffer("locks", t.zeros(1024, dtype=t.int32, device=self.device))
        self.budget.check()
        gemm_type = GemmType.GROUPED_MASKED
        use_f16_accum = envs.SGLANG_HUMMING_USE_F16_ACCUM.get()
        compute = json.dumps({"use_f16_accum": use_f16_accum, "gemm_type": gemm_type.value})
        tuning = json.dumps(HummingMethod.get_default_tuning_configs(
            layer=layer, use_f16_accum=use_f16_accum, gemm_type=gemm_type,
            sublayer_name="w13",
        ))
        counts = t.full((E,), M, dtype=t.int32, device=self.device)
        output = t.empty((E * M, N), dtype=t.bfloat16, device=self.device)

        def run():
            inputs, scale = HummingMethod.may_quant_input(
                layer=layer, inputs=d["x"].view(-1, K), input_scale=None,
                quanted_input=None, sublayer_name="w13",
            )
            HummingMethod.forward_layer(
                layer=layer, inputs=inputs, input_scale=scale, outputs=output,
                valid_shape_m=E * M, expert_layout=counts, compute_config=compute,
                tuning_config=tuning, sublayer_name="w13",
            )
            return output.view(E, M, N)

        return run

    def fp64_reference(self, d, outputs):
        self.budget.check()
        from sglang.srt.layers.muse_spark.nvfp4_marlin_dequant import E2M1_VALUES

        t = self.torch
        lut = t.tensor(E2M1_VALUES, device=self.device, dtype=t.float64)
        maxima = {name: 0.0 for name in outputs}
        # Exact dequantization in FP64; never materialize all experts as FP64.
        for expert in range(E):
            self.budget.check()
            x = d["x"][expert].double()
            gs = d["gs"][expert].to(t.bfloat16)
            for start in range(0, N, 256):
                self.budget.check()
                packed = d["q"][expert, start:start + 256]
                codes = t.stack((packed & 15, packed >> 4), dim=-1).reshape(-1, K)
                w = lut[codes.long()]
                scales = d["scales"][expert, start:start + 256].double()
                w.view(-1, K // 16, 16).mul_(scales.unsqueeze(-1))
                reference = (x @ w.T).to(t.bfloat16).mul_(gs)
                for name, output in outputs.items():
                    actual = output.view(E, M, N)[expert, :, start:start + 256]
                    if not t.isfinite(actual).all().item():
                        raise ValueError(f"fp64_reference {name}: non-finite output")
                    diff = (actual.float() - reference.float()).abs().max().item()
                    maxima[name] = max(maxima[name], diff)
        for name, maximum in maxima.items():
            _log(f"fp64_reference {name} max_diff={maximum:.9g} rounding=bf16(bf16(X@W)*gs_bf16)")

    def gemm1(self):
        self.info("gemm1")
        d, t = self.weights(), self.torch
        ids = t.arange(E, device=self.device, dtype=t.int32).repeat_interleave(M).view(-1, 1)
        marlin = self.marlin(d["x"].view(-1, K), ids, _block_size(E * M, 1, E), False)
        self.budget.check()
        marlin_output = marlin().view(E, M, N)
        _log(f"marlin_gemm1 shape={tuple(marlin_output.shape)}")
        flops = 2 * E * M * N * K
        self.timing("marlin_gemm1", marlin, flops)
        outputs = {"marlin": marlin_output}
        # Missing humming must not suppress the Marlin reference or later sections.
        try:
            humming = self.humming(d)
            self.budget.check()
            output = humming()
            self.compare("humming_vs_marlin", output, marlin_output)
            self.timing("humming_gemm1", humming, flops)
            outputs["humming"] = output
            del humming  # Release converted weights before FP64 reference work.
        except _BudgetExhausted:
            raise
        except Exception as exc:
            _fail("humming_gemm1", exc)
        self.fp64_reference(d, outputs)

    def dequant(self):
        self.info("dequant")
        self.budget.check()
        from sglang.srt.layers.muse_spark.nvfp4_marlin_dequant import (
            E2M1_VALUES, _CudaPipeline, dequant_marlin_fp4_to_bf16,
            discover_marlin_fp4_weight_layout, marlin_fp4_scale_map,
        )
        from sglang.srt.layers.quantization.marlin_utils_fp4 import (
            _repack_moe_fp4_weight_for_marlin,
        )

        d, t = self.weights(), self.torch
        perm = t.empty(0, dtype=t.int32, device=self.device)

        def repack(w):
            self.budget.check()
            return _repack_moe_fp4_weight_for_marlin(
                w, num_experts=1, size_n=N, size_k=K, perm=perm
            )

        from sglang.srt.layers.muse_spark import nvfp4_marlin_dequant

        # Reuse the triton section's discovery when it already ran.
        layout = nvfp4_marlin_dequant._LAYOUTS.get((N, K, self.device))
        if layout is None:
            layout = discover_marlin_fp4_weight_layout(repack, N, K, self.device)
        self.budget.check()  # Discovery catches exceptions, including budget expiry.
        if layout is None:
            raise RuntimeError("Marlin layout discovery failed")
        _log("dequant layout verified")
        scale_map = marlin_fp4_scale_map(N, K, self.device)
        lut = t.tensor(E2M1_VALUES, device=self.device, dtype=t.float32)
        group_size = 4
        buffers = [t.empty((group_size, N, K), dtype=t.bfloat16, device=self.device)
                   for _ in range(2)]
        groups = [t.arange(i, i + group_size, device=self.device, dtype=t.int32)
                  for i in range(0, E, group_size)]
        out = t.empty((E, M, N), device=self.device, dtype=t.bfloat16)
        gs = (d["processed_gs"].float() * (2.0**-119)).to(t.bfloat16)
        pipe = _CudaPipeline(self.device)
        for buf in buffers:
            pipe.record_buffer(buf)
        # Every tensor read on side remains alive until the final drain below.

        def dq(group):
            self.budget.check()
            return dequant_marlin_fp4_to_bf16(
                d["packed"], d["packed_scales"], groups[group], layout, scale_map,
                buffers[group % 2], lut,
            )

        def gemms(group):
            for offset in range(group_size):
                self.budget.check()
                expert = group * group_size + offset
                t.mm(d["x"][expert], buffers[group % 2][offset].T, out=out[expert])
                out[expert].mul_(gs[expert])

        def dequant_only():
            for group in range(len(groups)):
                dq(group)

        def gemms_only():
            for group in range(len(groups)):
                gemms(group)

        def sequential():
            for group in range(len(groups)):
                dq(group)
                gemms(group)
            return out

        def overlapped():
            pipe.side.wait_stream(pipe.main)

            def prefetch(group):
                slot = group % 2
                with pipe.use_side():
                    if group >= 2:
                        pipe.side.wait_event(pipe.free[slot])
                    dq(group)
                    pipe.ready[slot].record(pipe.side)

            prefetch(0)
            for group in range(len(groups)):
                slot = group % 2
                if group + 1 < len(groups):
                    prefetch(group + 1)
                pipe.main.wait_event(pipe.ready[slot])
                gemms(group)
                pipe.free[slot].record(pipe.main)
            pipe.main.wait_stream(pipe.side)
            return out

        try:
            ids = t.arange(E, device=self.device, dtype=t.int32).repeat_interleave(M).view(-1, 1)
            marlin = self.marlin(d["x"].view(-1, K), ids, _block_size(E * M, 1, E), False)
            self.budget.check()
            expected = marlin().view(E, M, N)
            self.compare("dequant_vs_marlin", sequential(), expected)
            self.compare("overlapped_vs_marlin", overlapped(), expected)
            self.timing("dequant_only", dequant_only)
            # E=8/G=4: both groups are resident in the two buffers after this.
            dequant_only()
            self.timing("cublas_gemms_only", gemms_only, 2 * E * M * N * K)
            self.timing("dequant_sequential", sequential)
            self.timing("dequant_overlapped", overlapped)
        finally:
            # Ensure side-stream readers finish even when a Python step fails.
            pipe.main.wait_stream(pipe.side)
            t.cuda.synchronize(self.device)

    def _expert_weights(self, n, k, experts=E):
        """Synthetic checkpoint NVFP4 for E experts, returned in Marlin storage."""
        t, device = self.torch, self.device
        from sglang.srt.layers.quantization.marlin_utils_fp4 import (
            _permute_moe_fp4_scales_for_marlin,
            _repack_moe_fp4_weight_for_marlin,
            nvfp4_marlin_process_global_scale,
            nvfp4_marlin_process_scales,
        )

        q = t.empty((experts, n, k // 2), dtype=t.uint8, device=device)
        scales = t.empty((experts, n, k // 16), dtype=t.float8_e4m3fn, device=device)
        for expert in range(experts):
            self.budget.check()
            q[expert].random_(0, 256)
            scales[expert].copy_(
                t.randn((n, k // 16), device=device).abs_().clamp_(0.125, 4.0)
            )
        gs = t.rand(experts, device=device) * 0.009 + 0.001
        perm = t.empty(0, dtype=t.int32, device=device)
        packed = _repack_moe_fp4_weight_for_marlin(
            q, num_experts=experts, size_n=n, size_k=k, perm=perm
        )
        del q
        packed_scales = _permute_moe_fp4_scales_for_marlin(
            scales.to(t.bfloat16), num_experts=experts, size_n=n, size_k=k,
            group_size=16, process_scales=nvfp4_marlin_process_scales,
        )
        del scales
        processed_gs = nvfp4_marlin_process_global_scale(gs.to(t.bfloat16))
        return packed, packed_scales, processed_gs

    def _slot_compare(self, name, actual, expected):
        """Per-slot relative L2 (the prepare self-test criterion), in row chunks."""
        self.budget.check()
        t = self.torch
        rows = expected.shape[0]
        a, b = actual.reshape(rows, -1), expected.reshape(rows, -1)
        worst = maximum = equal = error2 = norm2 = 0.0
        for start in range(0, rows, 1024):
            self.budget.check()
            ra, rb = a[start:start + 1024], b[start:start + 1024]
            aa, bb = ra.float(), rb.float()
            if not (t.isfinite(aa).all() & t.isfinite(bb).all()).item():
                raise ValueError(f"{name}: non-finite output")
            delta = aa - bb
            tiny = t.finfo(t.float32).tiny
            slot = delta.norm(dim=-1) / bb.norm(dim=-1).clamp_min(tiny)
            worst = max(worst, slot.max().item())
            maximum = max(maximum, delta.abs().max().item())
            equal += t.eq(ra, rb).sum().item()
            error2 += delta.double().square().sum().item()
            norm2 += bb.double().square().sum().item()
        relative = (error2 / norm2) ** 0.5 if norm2 else 0.0
        _log(
            f"{name} max_diff={maximum:.9g} bit_exact_fraction={equal / a.numel():.9f} "
            f"relative_l2={relative:.9g} max_slot_relative_l2={worst:.9g} "
            "self_test_limit=0.01"
        )

    def triton(self):
        """16K-chunk expert outputs: Marlin (Muse's sequence) vs Triton vs dequant."""
        self.info("triton")
        self.budget.check()
        t = self.torch
        from types import SimpleNamespace

        from sgl_kernel.scalar_type import scalar_types
        from sglang.kernels.ops.activation.activation import silu_and_mul
        from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
        from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
        from sglang.srt.layers.muse_spark import nvfp4_marlin_dequant, nvfp4_triton_moe
        from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace

        rows, h, i = CHUNK_ROWS, HIDDEN, INTER
        w13, s13, gs13 = self._expert_weights(2 * i, h)
        w2, s2, gs2 = self._expert_weights(h, i)
        layer = SimpleNamespace(
            w13_weight=w13, w13_weight_scale=s13, w13_weight_scale_2=gs13,
            w2_weight=w2, w2_weight_scale=s2, w2_weight_scale_2=gs2,
            num_local_experts=E, hidden_size=h, intermediate_size_per_partition=i,
            params_dtype=t.bfloat16, top_k=1, local_expert_offset=0,
        )
        x = t.randn((rows, h), device=self.device, dtype=t.bfloat16)
        ids = t.randint(E, (rows, 1), device=self.device, dtype=t.int32)
        counts = t.bincount(ids.view(-1).long(), minlength=E).tolist()
        _log(f"triton_shapes rows={rows} H={h} I={i} experts={E} topk=1 counts={counts}")
        flops = 2 * rows * 3 * h * i
        self.budget.check()

        # Muse's _marlin_expert_outputs call sequence, without expert parallelism.
        block = _block_size(rows, 1, E)
        routing = moe_align_block_size(ids, block, E, return_inactive_prefix_count=True)
        workspace = marlin_make_workspace(self.device, max_blocks_per_sm=4)
        scores = t.ones(ids.shape, device=self.device, dtype=t.float32)
        cache2 = t.empty((rows, i), device=self.device, dtype=t.bfloat16)
        cache13 = t.empty((rows * max(2 * i, h),), device=self.device, dtype=t.bfloat16)
        common = dict(
            mul_topk_weights=False, is_ep=False, b_q_type=scalar_types.float4_e2m1f,
            is_k_full=True, use_atomic_add=False, use_fp32_reduce=True,
            is_zp_float=False, expert_ids_are_sorted=True,
            has_inactive_prefix_count=True,
        )

        def marlin():
            c1 = moe_wna16_marlin_gemm(
                x, cache13[: rows * 2 * i].view(-1, 2 * i), w13, None, s13, gs13,
                None, None, None, workspace, *routing, scores, moe_block_size=block,
                top_k=1, size_m=rows, size_n=2 * i, size_k=h, **common,
            )
            silu_and_mul(
                c1.view(-1, 2 * i), cache2, expert_ids=ids.view(-1), expert_step=1
            )
            return moe_wna16_marlin_gemm(
                cache2, cache13[: rows * h].view(-1, h), w2, None, s2, gs2,
                None, None, None, workspace, *routing, scores, moe_block_size=block,
                top_k=1, size_m=rows, size_n=h, size_k=i, **common,
            ).view(rows, 1, h)

        expected = marlin().clone()
        self.timing(f"chunk_marlin block={block}", marlin, flops)
        del cache2, cache13, workspace, routing, marlin
        gc.collect()
        t.cuda.empty_cache()

        candidates = (
            ("chunk_triton", nvfp4_triton_moe._prepare_candidate),
            ("chunk_dequant", nvfp4_marlin_dequant._prepare_candidate),
        )
        for name, prepare in candidates:
            # One path's failure (compile, OOM, mismatch) must not hide the other.
            runner = actual = None
            try:
                self.budget.check()
                began = time.monotonic()
                runner = prepare(layer)
                _log(f"{name} prepare_s={time.monotonic() - began:.3f}")

                def run(runner=runner):
                    return runner.expert_outputs(layer, x, ids)

                began = time.monotonic()
                actual = run()
                t.cuda.synchronize(self.device)
                _log(f"{name} first_call_s={time.monotonic() - began:.3f}")
                self._slot_compare(f"{name}_vs_marlin", actual, expected)
                actual = None
                self.timing(name, run, flops)
            except _BudgetExhausted:
                raise
            except Exception as exc:
                _fail(name, exc)
            finally:
                runner = actual = run = None
                gc.collect()
                t.cuda.empty_cache()

    def _graph_us(self, run, reps):
        """Per-call GPU time (us) of ``run`` replayed from one CUDA graph of ``reps`` calls."""
        t = self.torch
        side = t.cuda.Stream(self.device)
        side.wait_stream(t.cuda.current_stream(self.device))
        with t.cuda.stream(side):
            for _ in range(3):
                run()
        t.cuda.current_stream(self.device).wait_stream(side)
        t.cuda.synchronize(self.device)
        self.budget.check()
        graph = t.cuda.CUDAGraph()
        with t.cuda.graph(graph):
            for _ in range(reps):
                run()
        graph.replay()
        t.cuda.synchronize(self.device)
        samples = []
        for _ in range(5):
            self.budget.check()
            start = t.cuda.Event(enable_timing=True)
            stop = t.cuda.Event(enable_timing=True)
            start.record()
            graph.replay()
            stop.record()
            stop.synchronize()
            samples.append(start.elapsed_time(stop) * 1000.0 / reps)
        del graph
        return statistics.median(samples)

    def _decode_graph(self):
        t = self.torch
        x = t.zeros(1, device=self.device)
        node = self._graph_us(lambda: x.add_(1), 200)
        t.cuda.synchronize(self.device)
        began = time.perf_counter()
        for _ in range(200):
            x.add_(1)
        launch = (time.perf_counter() - began) * 1e6 / 200
        t.cuda.synchronize(self.device)
        _log(f"decode_graph node_us={node:.3f} eager_launch_us={launch:.3f}")

    def _decode_dense(self):
        t = self.torch
        f = t.nn.functional
        dev, bf16 = self.device, t.bfloat16
        tp = 8
        w = {
            "qkv": t.randn((2304, 8192), device=dev, dtype=bf16),
            "o": t.randn((8192, 1024), device=dev, dtype=bf16),
            "pooler": t.randn((4096, 8192), device=dev, dtype=bf16),
            "unpool": t.randn((8192, 4096), device=dev, dtype=bf16),
        }
        w["pooler_slice"] = w["pooler"][: 4096 // tp].contiguous()
        w["unpool_slice"] = w["unpool"][: 8192 // tp].contiguous()
        router = t.randn((256, 8192), device=dev, dtype=t.float32)
        hi = router.to(bf16)
        lo = (router - hi.float()).to(bf16)
        hi, lo = hi.t().contiguous(), lo.t().contiguous()
        saved = (
            t.backends.cuda.matmul.allow_tf32,
            t.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        )
        try:
            # Serving defaults: Muse turns TF32 on; torch allows BF16 reduced-precision reductions.
            t.backends.cuda.matmul.allow_tf32 = True
            t.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
            for m in (8, 32):
                self.budget.check()
                x = {k: t.randn((m, k), device=dev, dtype=bf16) for k in (8192, 4096, 1024)}
                xr = x[8192].float()
                us = {}
                for name, weight in w.items():
                    us[name] = self._graph_us(
                        lambda weight=weight: f.linear(x[weight.shape[1]], weight), 20
                    )
                us["router_tf32"] = self._graph_us(lambda: f.linear(xr, router), 20)

                def split2():
                    acc = t.mm(x[8192], hi, out_dtype=t.float32)
                    acc += t.mm(x[8192], lo, out_dtype=t.float32)
                    return acc

                us["router_split2"] = self._graph_us(split2, 20)
                if m <= 8:
                    from sglang.srt.layers.muse_spark.router_fp32_gemv import (
                        router_fp32_gemv,
                    )

                    us["router_fp32_gemv"] = self._graph_us(
                        lambda: router_fp32_gemv(xr, router), 20
                    )
                    reference = xr.double() @ router.double().T
                    tf32 = f.linear(xr, router).double()
                    first = router_fp32_gemv(xr, router)
                    again = router_fp32_gemv(xr, router)
                    _log(
                        f"decode_router_check m={m} "
                        f"tf32_err={(tf32 - reference).abs().max().item():.3e} "
                        f"gemv_err={(first.double() - reference).abs().max().item():.3e} "
                        f"gemv_deterministic={bool(t.equal(first, again))}"
                    )
                fields = " ".join(f"{k}_us={v:.2f}" for k, v in us.items())
                _log(f"decode_dense m={m} {fields}")
        finally:
            (
                t.backends.cuda.matmul.allow_tf32,
                t.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            ) = saved

    def _decode_marlin(self):
        """Muse's Marlin call chain at verify sizes with the real EP8 layout."""
        t = self.torch
        from sgl_kernel.scalar_type import scalar_types
        from sglang.kernels.ops.activation.activation import silu_and_mul
        from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
        from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
        from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace

        local, global_e, topk, h, i = 32, 256, 8, HIDDEN, INTER
        w13, s13, gs13 = self._expert_weights(2 * i, h, local)
        w2, s2, gs2 = self._expert_weights(h, i, local)
        common = dict(
            mul_topk_weights=False, is_ep=True, b_q_type=scalar_types.float4_e2m1f,
            is_k_full=True, use_atomic_add=False, use_fp32_reduce=True,
            is_zp_float=False, expert_ids_are_sorted=True,
            has_inactive_prefix_count=False,
        )
        for m in (8, 32):
            self.budget.check()
            # Each token routes to 8 distinct of 256 experts; this rank owns 0..31.
            ids = t.stack([t.randperm(global_e, device=self.device)[:topk] for _ in range(m)])
            ids = t.where(ids < local, ids, -1).to(t.int32).contiguous()
            hit = int(t.unique(ids[ids >= 0]).numel())
            x = t.randn((m, h), device=self.device, dtype=t.bfloat16)
            scores = t.ones(ids.shape, device=self.device, dtype=t.float32)
            stock, aware = _block_size(m, topk, local), _block_size(m, topk, global_e)
            for block in sorted({stock, aware}):

                def chain(block=block):
                    routing = moe_align_block_size(
                        ids, block, global_e, return_inactive_prefix_count=False
                    )
                    workspace = marlin_make_workspace(self.device, max_blocks_per_sm=4)
                    cache2 = t.empty((m * topk, i), device=self.device, dtype=t.bfloat16)
                    cache13 = t.empty(
                        (m * topk * max(2 * i, h),), device=self.device, dtype=t.bfloat16
                    )
                    c1 = moe_wna16_marlin_gemm(
                        x, cache13[: m * topk * 2 * i].view(-1, 2 * i), w13, None, s13,
                        gs13, None, None, None, workspace, *routing, scores,
                        moe_block_size=block, top_k=topk, size_m=m, size_n=2 * i,
                        size_k=h, **common,
                    )
                    silu_and_mul(
                        c1.view(-1, 2 * i), cache2, expert_ids=ids.view(-1), expert_step=1
                    )
                    return moe_wna16_marlin_gemm(
                        cache2, cache13[: m * topk * h].view(-1, h), w2, None, s2, gs2,
                        None, None, None, workspace, *routing, scores,
                        moe_block_size=block, top_k=1, size_m=m * topk, size_n=h,
                        size_k=i, **common,
                    )

                us = self._graph_us(chain, 10)
                role = "+".join(
                    r for r, b in (("stock", stock), ("ep_aware", aware)) if b == block
                )
                _log(
                    f"decode_marlin m={m} block={block} role={role} local_experts_hit={hit} "
                    f"chain_us={us:.2f}"
                )

    def kv_store_check(self):
        """Byte-compare the opt-in fused FP8 KV store with stock's cast + store."""
        self.info("kv_store_check")
        self.budget.check()
        t = self.torch
        from sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store import (
            FusedQKNorm,
        )

        d, q_heads, kv_heads = 64, 16, 2  # Muse Spark per rank at TP8
        fp8 = t.float8_e4m3fn
        op = FusedQKNorm(
            head_dim=d, num_q_heads=q_heads, num_kv_heads=kv_heads, eps=1e-6
        )
        cos_sin = t.randn((4096, d), device=self.device, dtype=t.float32)
        width = (2 * q_heads + 2 * kv_heads) * d  # q, k, v and the output gate
        v_start = (q_heads + kv_heads) * d
        for tokens in (8, 64, 256):
            self.budget.check()
            qkv = (t.randn((tokens, width), device=self.device) * 4).to(t.bfloat16)
            positions = t.randint(0, 4096, (tokens,), device=self.device)
            slots = 1 + t.randperm(4 * tokens, device=self.device)[:tokens]
            slots[0] = 0  # a CUDA-graph padding row: slot 0 is never written
            live = slots != 0
            rows = 4 * tokens + 1
            # Stock: norm + RoPE, then the backend casts q and stores k/v.
            q, k = op(qkv, positions, cos_sin)
            ref_k = t.zeros((rows, kv_heads * d), device=self.device, dtype=fp8)
            ref_v = t.zeros_like(ref_k)
            ref_k[slots[live]] = k[live].to(fp8)
            ref_v[slots[live]] = qkv[live, v_start : v_start + kv_heads * d].to(fp8)
            ref_q = q.to(fp8)
            # Opt-in: the same kernel stores the cache and returns FP8 q.
            k_cache = t.zeros_like(ref_k)
            v_cache = t.zeros_like(ref_k)
            q2, k2 = op(qkv, positions, cos_sin, kv_store=(k_cache, v_cache, slots))
            same = {
                "q": q2.dtype == fp8 and t.equal(q2.view(t.uint8), ref_q.view(t.uint8)),
                "k": t.equal(k_cache.view(t.uint8), ref_k.view(t.uint8)),
                "v": t.equal(v_cache.view(t.uint8), ref_v.view(t.uint8)),
                "k_bf16": t.equal(k2, k),
            }
            fields = " ".join(f"{name}_equal={value}" for name, value in same.items())
            _log(f"kv_store_check T={tokens} {fields}")

    def decode_budget(self):
        """Verify-sized GPU times: graph-node gap, dense GEMMs, router, Marlin chain."""
        self.info("decode_budget")
        self.budget.check()
        t = self.torch
        # Runs last; release the earlier sections' synthetic data first.
        self.data = None
        gc.collect()
        t.cuda.empty_cache()
        for name, part in (
            ("graph", self._decode_graph),
            ("dense", self._decode_dense),
            ("marlin", self._decode_marlin),
        ):
            try:
                part()
            except _BudgetExhausted:
                raise
            except Exception as exc:
                _fail("decode_budget_" + name, exc)
            finally:
                gc.collect()
                t.cuda.empty_cache()

    def decode(self):
        self.info("decode")
        t = self.torch
        self.weights()
        expert_map = t.full((GLOBAL_E,), -1, device=self.device, dtype=t.int32)
        expert_map[:E] = t.arange(E, device=self.device, dtype=t.int32)
        for tokens in (8, 16, 64):
            self.budget.check()
            # A fresh permutation per token gives top-8 distinct global experts.
            global_ids = t.stack([t.randperm(GLOBAL_E, device=self.device)[:8]
                                  for _ in range(tokens)])
            ids = expert_map[global_ids].contiguous()
            valid = ids.flatten() >= 0
            if not valid.any().item():
                raise RuntimeError("synthetic decode routing has no local rows")
            x = t.randn((tokens, K), device=self.device, dtype=t.bfloat16)
            old_block, new_block = _block_size(tokens, 8, E), _block_size(tokens, 8, GLOBAL_E)
            old = self.marlin(x, ids, old_block, True)
            new = self.marlin(x, ids, new_block, True)
            old_ms, new_ms = self.median(old), self.median(new)
            self.budget.check()
            a, b = old()[valid], new()[valid]
            diff = (a.float() - b.float()).abs().max().item()
            equal = t.equal(a, b)
            _log(
                f"decode T={tokens} old_block={old_block} new_block={new_block} "
                f"old_median_ms={old_ms:.6f} new_median_ms={new_ms:.6f} "
                f"valid_rows={valid.sum().item()} max_diff={diff:.9g} equal={equal}"
            )
            assert equal, f"decode T={tokens}: local outputs differ"


def _fail(section, exc):
    message = str(exc).replace("\n", " ").replace("\r", " ")[:200]
    _log(f"{section} FAIL {type(exc).__name__}: {message}")


def main(argv=None):
    budget = _Budget(CHILD_BUDGET_S)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True)
    args = parser.parse_args(argv)
    probe = _Probe(args.device, budget)
    sections = (
        ("import_humming", probe.import_humming), ("triton", probe.triton),
        ("gemm1", probe.gemm1), ("dequant", probe.dequant), ("decode", probe.decode),
        ("kv_store_check", probe.kv_store_check),
        ("decode_budget", probe.decode_budget),
    )
    try:
        for name, section in sections:
            try:
                budget.check()
                probe.setup()
                with probe.torch.no_grad():
                    section()
            except _BudgetExhausted:
                _log("budget exhausted")
                break
            except Exception as exc:
                _fail(name, exc)
            finally:
                # Release failed conversion temporaries before the next section.
                gc.collect()
                if probe.ready:
                    try:
                        probe.torch.cuda.empty_cache()
                    except Exception as exc:
                        _fail("cleanup", exc)
    finally:
        try:
            if not probe.ready:
                raise RuntimeError("CUDA was not initialized")
            peak = probe.torch.cuda.max_memory_allocated(probe.device)
            _log(f"max_memory_allocated={peak} budget_bytes={MEMORY_BUDGET_BYTES}")
        except Exception as exc:
            _fail("max_memory_allocated", exc)
        _log(f"total_seconds={time.monotonic() - budget.started:.3f}")


if __name__ == "__main__":
    main()
