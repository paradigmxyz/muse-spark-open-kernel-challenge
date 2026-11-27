# SPDX-License-Identifier: Apache-2.0
"""Muse Spark serving policy constants."""

import os

# ---- MoE
# Decode and DFLASH verify expert kernels.
MUSE_SPARK_MOE_ENABLED = True
# Large prefill on the grouped kernel; smaller batches use the decode kernel.
MUSE_SPARK_CONV_PREFILL_ENABLED = True
# Grouped-prefill crossover in rows per expert (16 = 512 tokens).
MUSE_SPARK_CONV_PREFILL_ROWS_PER_EXPERT = 16
# Store a layer's block scales in 6 bits (exactly) when all of them allow it; other layers keep the E4M3 bytes.
MUSE_SPARK_MOE_SCALES_6BIT = True
# Before graph capture, time the grouped kernel's tuning builds on 16384 and 768 tokens; keep the fastest per size class
# whose output bits equal the default build's (else the default build).
MUSE_SPARK_GEMM_RACE = True

# ---- in-chunk expert balancing
# SP prefill: an idle rank copies a busy rank's hot expert block over NVLink and runs part of its rows
# (muse_spark_inchunk); only which rank sums a route changes.
MUSE_SPARK_INCHUNK = True
# Replica slots per rank and FP4 layer (27.5 MB each at 6-bit scales).
MUSE_SPARK_INCHUNK_SLOTS = 2
# Expert rows a pulled block costs its rank (about 0.08 ms); smaller transfers are skipped.
MUSE_SPARK_INCHUNK_PULL_ROWS = 1024

# ---- prefill attention
# Full-attention prefill: FA3's extend call hands eligible batches to our exact FP8 kernel.
MUSE_SPARK_PREFILL_ATTN = True

# ---- kernel chaining
# PDL overlaps read-only prologues; the wait precedes every predecessor-dependent read.
MUSE_SPARK_PDL_CHAIN = True

# ---- sliced pooler / unpooler
# Each rank computes 1/8 of the pooler / unpooler, then all-gather.
MUSE_SPARK_SLICE_ENABLED = True
# Inclusive (first T, last T, way), else the full GEMM; mc = multicast columns, ring = NCCL token rows.
MUSE_SPARK_SLICE_POOLER_T = (
    (1, 1536, "mc"),
    (2048, 2048, "ring"),
    (4096, 16384, "ring"),
)
MUSE_SPARK_SLICE_UNPOOLER_T = ((1, 128, "mc"), (384, 1536, "mc"), (2048, 16384, "ring"))
# ---- LayerNorm sequence parallelism
# --enable-layernorm-sp with the Marlin MoE runner (no A2A backend): local experts run on gathered tokens. SP runs
# above this many tokens (a prefill graph bucket, hook-checked), where stock reduces over NCCL too (not FP32 custom AR).
MUSE_SPARK_LAYERNORM_SP_MIN_TOKENS = 2048
# DFLASH context FC on each rank's SP shard, then all-gather; only widths bit-identical to stock at startup.
MUSE_SPARK_FC_DEDUP = True
# Up to this many rows (verify blocks, short extends) each rank computes 1/8 of the DFLASH context FC's outputs, then
# multicast all-gather, instead of every rank reading the whole replicated FC; 0 = off.
MUSE_SPARK_FC_SPLIT_MAX_TOKENS = 1536

# ---------------------------------------------------------------------- DFLASH verify row cut
# Greedy DFLASH verify skips the routed experts of a draft-block row whose drafted prefix survives with probability below
# this under the drafter's own selector scores; such rows are not accepted (fewer verified tokens, as stock DSpark's
# cutoff). 0 = off.
MUSE_SPARK_VERIFY_ROW_CUT = 0.01

# ---- memory log
# Allocator state before and after pre-capture reservations.
MUSE_SPARK_LOG_MEMORY = True

# ---- hierarchical cache writes
# Coalesce consecutive D2H destination pages.
MUSE_SPARK_HICACHE_PAGE_RUNS = True
# Staged D2H pages per pass and host pool (16 MiB per rank at 1024).
MUSE_SPARK_HICACHE_STAGING_PAGES = 1024

# ---- request-local lookup drafting
# Greedy DFLASH rows draft from their suffix's longest earlier match (>= MIN_MATCH) in the request; verify unchanged.
MUSE_SPARK_LOOKUP_DRAFT = os.environ.get("SGLANG_MUSE_SPARK_LOOKUP", "1") == "1"
MUSE_SPARK_LOOKUP_MIN_MATCH = int(os.environ.get("SGLANG_MUSE_SPARK_LOOKUP_MIN_MATCH", "16"))
