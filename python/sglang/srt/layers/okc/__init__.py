# SPDX-License-Identifier: Apache-2.0
"""Open Kernel Challenge kernels for Muse Spark Open on Hopper (sm_90a).

Each path checks its own preconditions and falls back to stock otherwise.
``SGLANG_OKC=0`` disables every path and ``SGLANG_OKC_<NAME>=0`` one path.
"""

import os


def enabled(name: str) -> bool:
    if os.environ.get("SGLANG_OKC", "1") == "0":
        return False
    return os.environ.get(f"SGLANG_OKC_{name.upper()}", "1") != "0"
