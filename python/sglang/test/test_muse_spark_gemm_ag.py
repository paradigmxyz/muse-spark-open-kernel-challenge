"""CPU dispatch regression: gather offsets must fit uint32 even at M=1."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

try:
    from sglang.kernels.ops.communication.muse_spark_all_gather import gemm_ag_supported
    from sglang.srt.distributed.device_communicators import custom_all_reduce_v2
except (ImportError, OSError):
    # Unit environments without a full sglang install: a missing
    # package raises ImportError, a missing compiled extension OSError.
    gemm_ag_supported = None


class _Comm:
    """Represent communicator capacity without allocating a device workspace."""

    disabled = False
    world_size = 2  # Minimum supported communicator size.

    def __init__(self, max_push_size=8 << 20, has_multicast=True, num_push_blocks=2):
        """Initialize the test double with the supplied state."""
        self.max_push_size = max_push_size
        self.has_multicast = has_multicast
        self.config = SimpleNamespace(num_push_blocks=num_push_blocks)


class _Tensor:
    """Represent tensor metadata without creating CUDA storage."""

    dtype = torch.bfloat16
    device = torch.device("cuda")

    def __init__(self, m, n):
        """Initialize the test double with the supplied state."""
        self.shape = (m, n)

    def dim(self):
        """Report the matrix rank expected by the gather support guard."""
        return 2

    def is_contiguous(self):
        """Report contiguous storage without allocating a device tensor."""
        return True


@unittest.skipUnless(
    gemm_ag_supported is not None, "needs the sglang kernels importable"
)
class GatherOffsets(unittest.TestCase):
    """Check uint32 offset limits before selecting the fused gather."""

    def test_uint32_bounds_precede_small_batch_selection(self):
        """Verify uint32 bounds precede small batch selection."""
        # Generic projection size: 64-column input, 256-row weight.
        x, weight = _Tensor(1, 64), _Tensor(256, 64)
        with (
            mock.patch.object(custom_all_reduce_v2, "CustomAllReduceV2", _Comm),
        ):
            self.assertTrue(gemm_ag_supported(_Comm(), x, weight))
            for world in (2, 4, 8):
                with self.subTest(world=world):
                    comm = _Comm()
                    comm.world_size = world
                    boundary = (1 << 32) // (2 * world)
                    for slot in (boundary - 1, boundary, boundary + 1):
                        comm.max_push_size = slot
                        self.assertEqual(
                            gemm_ag_supported(comm, x, weight), slot <= boundary
                        )
                    # At the phase limit, exercise the independent stock
                    # payload bound with aligned output widths and M=1.
                    comm.max_push_size = boundary
                    alignment = world * 8
                    for n in (
                        boundary // 2 - alignment,
                        boundary // 2,
                        boundary // 2 + alignment,
                        1 << 32,
                    ):
                        self.assertEqual(
                            gemm_ag_supported(comm, x, _Tensor(n, 64)),
                            n * 2 <= boundary,
                        )
                    # A tiny payload still rejects an overflowing workspace.
                    comm.max_push_size = boundary + 1
                    self.assertFalse(gemm_ag_supported(comm, x, weight))
            self.assertFalse(gemm_ag_supported(_Comm(has_multicast=False), x, weight))


if __name__ == "__main__":
    unittest.main(verbosity=2)
