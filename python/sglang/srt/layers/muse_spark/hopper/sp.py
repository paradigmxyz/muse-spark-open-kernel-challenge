import logging
import weakref
from dataclasses import dataclass, field
from typing import Optional

import torch

from sglang.srt.layers import layernorm_sp
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.runtime_context import get_buffer, get_parallel, get_platform

logger = logging.getLogger(__name__)


@dataclass
class _HopperSP:
    active: bool = False
    symm_ok: bool = False
    symm_min_tokens: int = 0
    min_tokens: int = 0
    max_tokens: int = 0
    chunk_tokens: int = 0
    ce: object = None  # sp_tp_ce's buffers (ce_failed: unavailable)
    ce_failed: bool = False
    ulysses: object = None  # False: unavailable
    coll: object = None  # ext_coll's
    m1: object = False  # m1's reduce-scatter slots (None: unavailable)
    mc: bool = False  # verify ARs' staged multicast, agreed by every TP rank
    layers: dict = field(default_factory=weakref.WeakValueDictionary)  # Ulysses

    def runs(self, n: Optional[int]) -> bool:
        return n is None or n > self.min_tokens

    def fused(self, n: Optional[int]) -> bool:
        return self.symm_ok and n is not None and n >= self.symm_min_tokens

    def column(self, linear, x, bias, num_tokens):
        tp, ce, ec = _ops()
        if layernorm_sp.sp_fused_matmul_eligible(linear, num_tokens):
            out = ce.ag_matmul(tp, x, linear.weight)
            return None if out is None else out[:num_tokens]
        full = ec.all_gather(x, tp.device_group.group_name, tp.world_size)
        if full is not None:
            return linear.quant_method.apply(linear, full[:num_tokens], bias)
        return None

    def row(self, linear, x, bias, num_tokens):
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        tp, ce, ec = _ops()
        if layernorm_sp.sp_fused_matmul_eligible(linear, num_tokens):
            return ce.matmul_rs(tp, x, linear.weight)
        if (
            self.symm_ok
            and bias is None
            and isinstance(linear.quant_method, UnquantizedLinearMethod)
        ):
            return ec.matmul_reduce_scatter(x, linear.weight, tp)
        return None


def hopper_sp() -> _HopperSP:
    return get_buffer("muse_spark.hopper_sp", _HopperSP)


def hopper_sp_active() -> bool:
    return hopper_sp().active


def _symm_probe() -> bool:
    import torch.distributed._symmetric_memory as symm_mem

    from sglang.srt.layers.muse_spark.hopper.ext_coll import agreed

    g = get_parallel().tp_group
    w, name = g.world_size, g.device_group.group_name
    dev = torch.device("cuda", torch.cuda.current_device())
    if not agreed(
        lambda: (
            None
            if getattr(g.ca_comm, "disabled", True)
            else symm_mem.empty(64, dtype=torch.uint8, device=dev).numel()
        )
    ):
        return False

    def check():
        wt = torch.ones((128, 256), dtype=torch.bfloat16, device=dev)
        sh = torch.ones((16, 256), dtype=torch.bfloat16, device=dev)
        _, (ag,) = torch.ops.symm_mem.fused_all_gather_matmul(
            sh, [wt.t()], gather_dim=0, group_name=name
        )
        rs = torch.ops.symm_mem.fused_matmul_reduce_scatter(
            sh.repeat(w, 1), wt.t(), "sum", scatter_dim=0, group_name=name
        )
        torch.cuda.synchronize()
        return (
            True
            if (
                ag.shape == (16 * w, 128)
                and bool((ag == 256).all())
                and rs.shape == (16, 128)
                and bool((rs == 256 * w).all())
            )
            else None
        )

    return bool(agreed(check))


def init(model_config) -> None:
    if not (get_parallel().enable_layernorm_sp and get_platform().is_sm90):
        return
    from sglang.srt.layers.muse_spark.hopper import SP_MIN_TOKENS, sp_symm_min_tokens
    from sglang.srt.runtime_context import get_schedule, max_prefill_buffer_tokens

    sp = hopper_sp()
    sp.active = True
    sp.min_tokens = SP_MIN_TOKENS
    sp.symm_min_tokens = sp_symm_min_tokens(
        int(getattr(model_config.hf_config, "hidden_size", 0)),
        get_parallel().tp_group.world_size,
    )
    sp.chunk_tokens = max_prefill_buffer_tokens() or get_schedule().max_prefill_tokens
    sp.max_tokens = sp.chunk_tokens * (get_schedule().prefill_chunks_per_pass or 1)
    sp.symm_ok = layernorm_sp._HAS_TORCH_SYMM_MEM_FUSED and _symm_probe()
    if not sp.symm_ok:
        logger.warning(
            "Hopper SP: symm-mem collectives unavailable on this node; using NCCL."
        )
    if (
        ext_coll._buffer(
            get_parallel().tp_group.device_group.group_name,
            torch.device("cuda", torch.cuda.current_device()),
        )
        is None
    ):
        from sglang.srt.runtime_context import get_context

        get_context().override("layernorm_sp", prefill_chunks_per_pass=1)
        sp.max_tokens = sp.chunk_tokens
        logger.warning("Hopper SP: no multicast symm-mem: one chunk a pass.")
    get_buffer("layernorm_sp.mode", lambda: sp)


def hopper_sp_rows_gather_selected() -> bool:
    sp = hopper_sp()
    return sp.active and sp.fused(layernorm_sp.sp_num_tokens())


def _ops():
    return get_parallel().tp_group, sp_tp_ce, ext_coll


from sglang.srt.layers.muse_spark.hopper import (
    ext_coll,
    prefill_fmha,
    sp_tp_ce,
    ulysses,
)


def _attn_rs(q, k, v, o_gate, attn_out, rs_out, layer_id, rows, save_kv_cache, fb=None):
    m = hopper_sp().layers[layer_id]
    a = m.attn
    sp_tp_ce.speeds(True)  # Reset the attention timer for the next NVFP4 replica cut.
    with prefill_fmha.defer_row_blocks(rows, attn_out.shape[0] // rows) as call:
        if fb is None:
            k3 = k.view(-1, a.tp_k_head_num, a.qk_head_dim)
            v3 = v.view(-1, a.tp_v_head_num, a.v_head_dim)
            a._eager_attention.run_eager(q, k3, v3, attn_out, save_kv_cache)
        else:
            attn_out = a(q, k, v, fb, save_kv_cache=save_kv_cache)
    run = prefill_fmha.take_deferred(call, attn_out)
    x = (
        m._hopper_rs_blocks(attn_out, o_gate, run, rows)
        if run is not None
        else m._fused_o_norm_gate(attn_out, o_gate)
    )
    st = ulysses.state(m, rs_out.device)
    if st and st.min_rows <= rows <= st.rows:
        return ulysses.out(st, x, rows, layer_id, rs_out)
    tp = get_parallel().tp_group
    if (
        run is not None
        or ext_coll.matmul_reduce_scatter(x, m.o_proj.weight, tp, rs_out) is None
    ) and sp_tp_ce.matmul_rs(tp, x, m.o_proj.weight, rs_out) is None:
        if not isinstance(x, torch.Tensor):
            x = torch.cat([x.block(j) for j in range(x.shape[0] // rows)])
        rs_out.copy_(layernorm_sp.row_parallel_gbar_matmul(m.o_proj, x, None))
    return None


_attn_rs_break = eager_on_graph(True)(_attn_rs)


def _sp_gather(shard):
    tp = get_parallel().tp_group
    return layernorm_sp.sp_exit_gather(shard, shard.shape[0] * tp.world_size)


def _gather_rows(x, rows, sharded: "bool"):
    if not sharded:
        return x.index_select(0, rows)
    tp, s = get_parallel().tp_group, x.shape[0]
    if rows.shape[0] >= s:
        return _sp_gather(x).index_select(0, rows)
    local = (rows - tp.rank_in_group * s).clamp(0, s - 1)
    holder = (rows // s).clamp(max=tp.world_size - 1)
    idx = holder * rows.shape[0] + torch.arange(rows.shape[0], device=rows.device)
    return _sp_gather(x.index_select(0, local)).index_select(0, idx)
