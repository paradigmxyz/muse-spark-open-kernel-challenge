"""A Muse Spark target's FA3 on SM90: its FP8 FMHA or verify window takes FA3's paged-MHA extend kernel's place."""

from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.layers.cp.utils import is_cp_active
from sglang.srt.layers.muse_spark.hopper import prefill_fmha, verify_window
from sglang.srt.layers.muse_spark.hopper.capabilities import current_hopper_capability
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.speculative import verify_corun


class MuseSparkFlashAttentionBackend(FlashAttentionBackend):
    def __init__(self, runner):
        super().__init__(runner)
        self.tree = verify_window.Tree()  # this worker's DFLASH token trees

    @verify_corun.splits_riding_rows
    def forward_extend(self, q, k, v, layer, fb, save_kv_cache=True, **kw):
        md = self.forward_metadata
        if (
            kw
            or self.fa_skip_kv_cache
            or self.kv_cache_is_mxfp8
            or md.image_token_ranges is not None
            or is_cp_active(fb)
            or (
                self.topk > 1
                and fb.forward_mode.is_target_verify()
                and layer.sliding_window_size < 0
            )
        ):
            return super().forward_extend(q, k, v, layer, fb, save_kv_cache, **kw)
        if k is not None and save_kv_cache:
            loc = KVWriteLoc.for_layer(fb, layer, swa_loc=md.swa_out_cache_loc)
            self.token_to_kv_pool.set_kv_buffer(
                layer, loc, k, v, layer.k_scale, layer.v_scale
            )
        n, h = fb.batch_size, layer.tp_k_head_num
        q8, _, _, ks, vs = self.prepare_paged_mha_query(
            q, None, None, layer, logical_batch_size=n, kv_head_num=h, is_prefill=True
        )
        if fb.forward_mode == ForwardMode.EXTEND:
            o = prefill_fmha.try_extend(self, q8, layer, fb, ks, vs)
        else:
            o = verify_window.try_attend(q8, layer, self, fb)
        if o is None:
            return super().forward_extend(q, k, v, layer, fb, False)
        return o.view(-1, layer.tp_q_head_num * layer.v_head_dim)


def wrap(runner, backend):
    if (
        type(backend) is FlashAttentionBackend
        and backend.fa_impl_ver == 3
        and not runner.is_draft_worker
        and current_hopper_capability().supported
    ):
        return MuseSparkFlashAttentionBackend(runner)
    return backend
