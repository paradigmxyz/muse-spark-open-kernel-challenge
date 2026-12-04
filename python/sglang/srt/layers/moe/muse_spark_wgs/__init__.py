# Derived from https://github.com/keell0renz/muse-open-kernel-challenge, kernels/muse_moe_w4a16.py at commit
# 34352903efb5f394b6fb2fb0ba7848afc39162f0, licensed under the Apache License, Version 2.0 (the LICENSE file at the
# root of this repository). Changed for SGLang: only the WGS NVFP4 kernel is kept, with one build per scale format
# (exact LUT decode for scales PRMT cannot take) for every token count; completed GEMM outputs are rounded to BF16
# where stock Marlin rounds them; the stream-K merge has a fixed order; memory fences, an empty-route guard and
# shared-memory, occupancy and launch checks were added; the prepare-time self-check, autotuning and unused code
# paths were removed. admission.py and selftest.py (load-time checks, per-layer stock Marlin fallback) are new.
#
# Attribution notices from the upstream NOTICE file that pertain to this code:
#
# muse-open-kernel-challenge
# Copyright 2026 team keell0renz (Bohdan Agarkov)
#
# - vjeux/okc-2026 (https://github.com/vjeux/okc-2026, commit f35a41e):
#   "Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache License 2.0."
# - alygg77/okc-muse-spark-kernels (commit 6cae49a), the MoE kernel this one derives from:
#   "Submitted by alygg77 under the Apache License 2.0 with this notice retained."
"""Muse Spark NVFP4 routed experts on the WGS kernel (sm_90a WGMMA; one EP rank of 32 local experts).

MuseSparkNvFp4FusedMoEMethod's Marlin branch calls admission.prepare_layer for each experts layer. A layer
that passes its load-time checks runs runner.FastMoe instead of the Marlin experts and the separate
post-expert norm / top-k sum; every other layer keeps stock Marlin. One packed bank per layer, only permuted
(codes and block scales are never requantized); completed GEMM outputs are rounded to BF16 where stock
rounds them (gate/up, SiLU product, down).

Modules: build (kernel source and build), packing (bank layout and its inverse), runner (forward; large
calls regroup routes by expert), finalize (the per-token sum of a regrouped call), selftest (load-time
arithmetic checks), admission (preconditions, fault policy, orchestration).
The CUDA in csrc/ is the derived kernel named above, reduced to the code paths its builds use.
"""
