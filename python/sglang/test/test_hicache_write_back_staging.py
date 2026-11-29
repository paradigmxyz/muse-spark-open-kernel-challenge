"""Unit tests for the size of the HiCache staged write-back chunk."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.kvcache import hicache as hicache_ops
from sglang.srt.mem_cache.pool_host import base, mha
from sglang.srt.platforms.interface import PlatformCapabilities
from sglang.test.test_utils import CustomTestCase

MIN_TOKENS = base._WRITE_BACK_STAGING_MIN_TOKENS
PAGE_CHUNK = base._WRITE_BACK_STAGING_PAGE_CHUNK
page_chunk = base.write_back_staging_page_chunk
_torch_empty = torch.empty
# Every case runs as on a CUDA build, whatever the test machine.
_on_cuda = mock.patch.object(base, "_is_cuda", True)


def _cpu_empty(*shape, dtype=None, device=None, **kwargs):
    return _torch_empty(*shape, dtype=dtype, **kwargs)


def _prepare(layer_num, page_size, **kwargs):
    info = SimpleNamespace(device=torch.device("cuda"), head_num=1, head_dim=8)
    info.v_head_dim, info.dtype = 8, torch.float16
    staging = mha.prepare_mha_write_back_staging(
        info, layer_num=layer_num, page_size=page_size, **kwargs
    )
    return info, staging


def _mha_on_cuda(test):
    test = mock.patch.object(torch, "empty", _cpu_empty)(test)
    return mock.patch.multiple(
        mha,
        _is_cuda=True,
        _is_hip=False,
        can_use_write_back_jit_kernel=mock.Mock(return_value=True),
    )(test)


@_on_cuda
class TestWriteBackStagingPageChunk(CustomTestCase):
    def test_other_platforms_keep_the_page_chunk(self):
        with mock.patch.object(base, "_is_cuda", False):
            for page_size in range(1, 129):
                self.assertEqual(page_chunk(page_size), PAGE_CHUNK)

    def test_small_pages_hold_the_minimum_token_count(self):
        for page_size, pages in ((1, MIN_TOKENS), (2, MIN_TOKENS // 2), (3, 342)):
            self.assertEqual(page_chunk(page_size), pages)

    def test_large_pages_keep_the_page_chunk(self):
        for page_size in (16, 32, 64, 128):
            self.assertEqual(page_chunk(page_size), PAGE_CHUNK)

    def test_chunk_never_drops_below_page_chunk_tokens(self):
        for page_size in range(1, 129):
            self.assertGreaterEqual(page_chunk(page_size), PAGE_CHUNK)
            self.assertGreaterEqual(page_chunk(page_size) * page_size, MIN_TOKENS)

    @_mha_on_cuda
    def test_prepare_sizes_staging_by_tokens(self):
        for page_size, tokens in ((1, 1024), (4, 1024), (16, 1024), (64, 4096)):
            k, v = _prepare(2, page_size)[1]
            self.assertEqual((k.shape, v.shape), ((tokens, 2, 1, 8),) * 2)
        # A pool smaller than one chunk keeps a staging buffer of its own size.
        self.assertEqual(_prepare(2, 1, page_capacity=100)[1][0].shape[0], 100)

    @_mha_on_cuda
    def test_host_pool_takes_the_prepared_capacity(self):
        caps = PlatformCapabilities(hicache_device_kernels=True)
        platform = SimpleNamespace(capabilities=caps)
        with mock.patch.object(mha, "current_platform", platform):
            for size, num, pages in (
                (1, 1 << 20, 1024),
                (1, 300, 300),
                (16, 1 << 16, 64),
            ):
                host = mha.MHATokenToKVPoolHost.__new__(mha.MHATokenToKVPoolHost)
                host.layout, host._strided_device_row_bytes = "page_first", None
                host.page_size, host.page_num, host.layer_num = size, num, 3
                host._init_write_back_staging_buffers(*_prepare(3, size))
                self.assertTrue(host.can_use_write_back_jit)
                self.assertEqual(host.staging_page_capacity, pages)
                self.assertEqual(host.staging_token_capacity, pages * size)
                self.assertEqual(host.staging_k_buffer.shape[0], pages * size)


@_on_cuda
class TestStagedWriteBackChunking(CustomTestCase):
    """The host copy must not depend on the staging chunk size."""

    def _run(self, chunk_pages, page_size, src, dst, layers=3):
        torch.manual_seed(0)
        size = int(max(src.max(), dst.max())) + 1
        device = [[torch.randn(size, 1, 8) for _ in range(layers)] for _ in "kv"]
        host = [torch.zeros(size, layers, 1, 8) for _ in "kv"]
        staging = [torch.empty(chunk_pages * page_size, layers, 1, 8) for _ in "kv"]
        calls = []

        def staged(
            dst_k, dst_v, dst_idx, stage_k, stage_v, src_pages, _k, _v, page_size
        ):
            # CPU stand-in for the kernel: gather the chunk's device pages into
            # staging, then copy staging rows to their host slots.
            calls.append(int(src_pages.numel()))
            tokens = (src_pages[:, None] + torch.arange(page_size)[None, :]).reshape(-1)
            for layer, (k, v) in enumerate(zip(*device)):
                stage_k[:, layer] = k[tokens].reshape(len(tokens), -1)
                stage_v[:, layer] = v[tokens].reshape(len(tokens), -1)
            dst_k[dst_idx], dst_v[dst_idx] = stage_k, stage_v

        module = SimpleNamespace(launch_all_lf_pf_staged=staged)
        ptrs = [torch.zeros(layers, dtype=torch.uint64) for _ in "kv"]
        with mock.patch.object(
            hicache_ops, "_jit_hicache_staged_module", return_value=module
        ):
            hicache_ops.transfer_hicache_all_layer_staged_lf_pf(
                *ptrs, src, dst, *staging, *host, page_size=page_size
            )
        return host, calls, device

    def test_same_host_bytes_for_any_chunk_size(self):
        generator = torch.Generator().manual_seed(1)
        for page_size in (1, 2, 16):
            num_pages, pool_pages = 2500 // page_size, 4096 // page_size

            def tokens():
                ids = torch.randperm(pool_pages, generator=generator)[:num_pages]
                return (ids[:, None] * page_size + torch.arange(page_size)).reshape(-1)

            src, dst, chunk_pages = tokens(), tokens(), page_chunk(page_size)
            small_host, small_calls, _ = self._run(PAGE_CHUNK, page_size, src, dst)
            host, calls, device = self._run(chunk_pages, page_size, src, dst)
            for small, large in zip(small_host, host):
                self.assertTrue(torch.equal(small, large))
            self.assertEqual(sum(small_calls), num_pages)
            self.assertEqual(sum(calls), num_pages)
            self.assertEqual(len(calls), -(-num_pages // chunk_pages))
            # Every named host slot holds the device row it was paired with.
            for host_kv, device_kv in zip(host, device):
                self.assertTrue(
                    torch.equal(host_kv[dst], torch.stack(device_kv, 1)[src])
                )

    def test_backup_of_an_8k_chunk_at_page_size_one_is_a_few_calls(self):
        tokens = torch.arange(8192)
        calls = self._run(page_chunk(1), 1, tokens, tokens)[1]
        self.assertEqual(len(calls), 8)
        self.assertEqual(set(calls), {1024})


if __name__ == "__main__":
    unittest.main()
