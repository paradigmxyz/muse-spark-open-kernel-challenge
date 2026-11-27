# okc: problem=muse_decode_layer
"""SGLang's decoder layer for Muse Spark Open, as one H200 runs it under TP8/EP8, at SGLang commit
a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f (MuseSpark1xDecoderLayer.forward), with the same modules:

  qkv_gate projection              bf16_gemm_dispatch (cuBLAS on H200)
  FusedQKNorm (Triton)             per-head RMSNorm of q and k, read from the fused projection,
                                   with the interleaved RoPE fused in on sliding layers
  cache store, q to FP8            as FlashAttentionBackend and set_kv_buffer do for an FP8 cache
                                   (cast, then the store_cache JIT kernel at the step's rows)
  flash_attn_with_kvcache (FA3)    paged, causal, window (2047, 0) on sliding layers
  FusedRMSNormGate (JIT)           per-head output norm x sigmoid(gate)
  o projection                     bf16_gemm_dispatch; then the all-reduce (identity here)
  FusedPostNormResidualPreNorm     post-attention norm + residual gate + pre-FFN norm (JIT);
                                   it also writes the FP32 router input up to 8 tokens
  router                           FP32 F.linear up to 8 tokens, above that two BF16 GEMMs
                                   on a hi/lo split of the weight (MuseSpark1xRouter); on a
                                   side stream, overlapping the pooler
  FusedMuseSparkRouting (JIT)      sigmoid, biased top-8, renormalize (on the side stream)
  pooler                           bf16_gemm_dispatch, replicated on every GPU
  pre-expert norm                  MuseSpark1xRMSNorm (F.rms_norm)
  experts                          moe_align_block_size, two moe_wna16_marlin_gemm (W4A16),
                                   silu_and_mul, Triton post-expert norm weighted sum
                                   (MuseSpark1xFp4Experts._forward_marlin); then the
                                   all-reduce (identity here)
  unpooler                         up to 8 tokens, this GPU's 1/8 slice of the weight, then
                                   the all-gather (identity here: zeros in the other columns);
                                   above that, the whole weight (bf16_gemm_dispatch)
  FusedPostNormResidualPreNorm     post-FFN norm + residual gate + the next layer's pre-attention
                                   norm (JIT)

Differs from SGLang:
  * The step's positions, cache rows, FA3 lengths and FA3 scheduler metadata come in with the
    inputs; SGLang builds them once per step for all layers.
  * All-reduces are the identity; the all-gather is a zero pad of the unpooler's output."""

from typing import TypedDict

import types

import torch
import torch.nn.functional as F
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from sgl_kernel.scalar_type import scalar_types
from torch import nn

import os

# ---- a313: vendored FlashAttention-3 (Dao-AILab/flash-attention @819ef26, hopper/; BSD-3-Clause, Copyright (c) 2022-, Tri Dao
# and the FlashAttention-3 authors; each vendored file keeps its upstream copyright header below), one instantiation
# (hdim 64, e4m3 KV, paged non-TMA, PackGQA, 64x128 tile) for the verify-sliding attention at q_len 8. Patched files:
# flash.h, flash_api.cpp, flash_fwd_kernel_sm90.h, flash_fwd_launch_template.h, mainloop_fwd_sm90_tma_gmma_ws.hpp,
# paged_kv.h, tile_scheduler.hpp, tile_size.h (the page-table loads one n-block ahead, a294). The a313 patch: a
# SingleTileScheduler path (no prepare_varlen node, no semaphore), a PDL launch behind qkn8 with the consumers waiting on
# the previous grid, and a 160-register launch allocation (__maxnreg__(160); setmaxnreg 56/256 unchanged) with the smem
# carveout at its maximum, so edge8's CTAs co-reside with FA3's instead of queueing behind it.
# The upstream license, as clause 1 of it asks for source redistributions:
# BSD 3-Clause License
#
# Copyright (c) 2022, the respective contributors, as shown by the AUTHORS file.
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of the copyright holder nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
FA3_OWN = 1  # 0: sgl_kernel's FA3 (with its prepare node) on the verify-sliding path; 1: the vendored build above
_FA3_SRC = {
    'block.h': r'''/******************************************************************************
* Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
******************************************************************************/
#pragma once
namespace flash {
template <class SeqlenInfo_t, int kBlockM, int kBlockN, bool Is_causal, bool Is_local, bool PackGQA=false, bool Split=false>
struct BlockMN {
static
CUTLASS_DEVICE
cute::tuple<int, int> get_n_block_min_max(
SeqlenInfo_t const& seqlen_info,
int const m_block, int const bidb, int const split_idx, int const num_splits,
int const window_size_left, int const window_size_right,
cutlass::FastDivmod const& attention_chunk_divmod,
cutlass::FastDivmod const& qhead_per_khead_divmod) {
int const seqlen_k = seqlen_info.seqlen_k;
int const seqlen_q = seqlen_info.seqlen_q;
int n_block_max = cute::ceil_div(seqlen_k, kBlockN);
if constexpr (Is_causal || Is_local) {
int m_idx_max = (m_block + 1) * kBlockM;
if (PackGQA) { m_idx_max = qhead_per_khead_divmod.divide(m_idx_max - 1) + 1 ; }
int const n_idx = m_idx_max + seqlen_info.seqlen_k - seqlen_info.seqlen_q;
int n_idx_right = !Is_local ? n_idx : n_idx + window_size_right;
if (Is_local && attention_chunk_divmod.divisor > 0) {
n_idx_right = std::min(n_idx_right, flash::round_up(attention_chunk_divmod, n_idx));
}
n_block_max = std::min(n_block_max, cute::ceil_div(n_idx_right, kBlockN));
}
int n_block_min = 0;
if constexpr (Is_local) {
int m_idx_min = m_block * kBlockM;
if (PackGQA) { m_idx_min = qhead_per_khead_divmod.divide(m_idx_min); }
int const n_idx = m_idx_min + seqlen_k - seqlen_q;
int n_idx_left = n_idx - window_size_left;
if (attention_chunk_divmod.divisor > 0) {
n_idx_left = std::max(n_idx_left, flash::round_down(attention_chunk_divmod, n_idx));
}
n_block_min = std::max(int(0), n_idx_left / kBlockN);
}
if constexpr (Split) {
uint32_t num_splits_dynamic_u = reinterpret_cast<uint32_t const&>(split_idx) >> 16;
int num_splits_dynamic = reinterpret_cast<int&>(num_splits_dynamic_u);
int split_idx_actual = split_idx & 0x0000FFFF;
int num_splits_actual = num_splits_dynamic > 0 ? num_splits_dynamic : num_splits;
int num_n_blocks_per_split = n_block_max <= n_block_min ? 0 : cute::ceil_div(n_block_max - n_block_min, num_splits_actual);
n_block_min = n_block_min + split_idx_actual * num_n_blocks_per_split;
n_block_max = std::min(n_block_min + num_n_blocks_per_split, n_block_max);
}
return {n_block_min, n_block_max};
}
static
CUTLASS_DEVICE
cute::tuple<int, int> get_n_block_k_new_min_max(
SeqlenInfo_t const& seqlen_info,
int const m_block, int const bidb, int const split_idx, int const num_splits,
int const window_size_left, int const window_size_right,
cutlass::FastDivmod const& attention_chunk_divmod,
cutlass::FastDivmod const& qhead_per_khead_divmod) {
auto [n_block_min, n_block_max] = get_n_block_min_max(
seqlen_info, m_block, bidb, split_idx, num_splits,
window_size_left, window_size_right, attention_chunk_divmod, qhead_per_khead_divmod);
int const idx_k_new_min = std::max(n_block_min * kBlockN - seqlen_info.seqlen_k_og, 0);
int const idx_k_new_max = std::min(n_block_max * kBlockN - seqlen_info.seqlen_k_og, seqlen_info.seqlen_k_new);
int const n_block_new_min = idx_k_new_min / kBlockN;
int const n_block_new_max = idx_k_new_max > idx_k_new_min ? cute::ceil_div(idx_k_new_max, kBlockN) : n_block_new_min;
return {n_block_new_min, n_block_new_max};
}
static
CUTLASS_DEVICE
cute::tuple<int, int> get_m_block_min_max(
SeqlenInfo_t const& seqlen_info,
int const n_block, int const bidb,
int const window_size_left, int const window_size_right, int const sink_token_length) {
int const seqlen_q = seqlen_info.seqlen_q;
int const seqlen_k = seqlen_info.seqlen_k;
int m_block_max = cute::ceil_div(seqlen_q, kBlockM);
if constexpr (Is_local) {
if (n_block >= cute::ceil_div(sink_token_length, kBlockN)) {
m_block_max = std::min(m_block_max, cute::ceil_div((n_block + 1) * kBlockN + seqlen_q - seqlen_k + window_size_left, kBlockM));
}
}
int m_block_min = 0;
if constexpr (Is_causal || Is_local) {
m_block_min = std::max(m_block_min, (n_block * kBlockN + seqlen_q - seqlen_k - window_size_right) / kBlockM);
}
return {m_block_min, m_block_max};
}
static
CUTLASS_DEVICE
int get_n_block_min_causal_local_mask(
SeqlenInfo_t const& seqlen_info,
int const m_block, int const n_block_min, int const window_size_right,
cutlass::FastDivmod const& attention_chunk_divmod,
cutlass::FastDivmod const& qhead_per_khead_divmod) {
int const m_idx_min = !PackGQA ? m_block * kBlockM : qhead_per_khead_divmod.divide(m_block * kBlockM);
int const n_idx = m_idx_min + seqlen_info.seqlen_k - seqlen_info.seqlen_q;
int n_idx_right = !Is_local ? n_idx : n_idx + window_size_right;
if (Is_local && attention_chunk_divmod.divisor > 0) {
n_idx_right = std::min(n_idx_right, flash::round_up(attention_chunk_divmod, n_idx));
}
return std::max(n_block_min, n_idx_right / kBlockN);
}
static
CUTLASS_DEVICE
int get_n_block_min_before_local_mask(
SeqlenInfo_t const& seqlen_info,
int const m_block, int const n_block_min, int const window_size_left,
cutlass::FastDivmod const& attention_chunk_divmod,
cutlass::FastDivmod const& qhead_per_khead_divmod) {
int const m_idx_max = !PackGQA ? (m_block + 1) * kBlockM : qhead_per_khead_divmod.divide((m_block + 1) * kBlockM - 1) + 1;
int const n_idx = m_idx_max + seqlen_info.seqlen_k - seqlen_info.seqlen_q;
int n_idx_left = !Is_local ? n_idx : n_idx - window_size_left;
if (Is_local && attention_chunk_divmod.divisor > 0) {
n_idx_left = std::max(n_idx_left, flash::round_down(attention_chunk_divmod, n_idx));
}
return !Is_local ? n_block_min : std::max(n_block_min, cute::ceil_div(n_idx_left, kBlockN));
}
};
}
''',
    'epilogue_fwd.hpp': r'''/******************************************************************************
* Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
******************************************************************************/
#pragma once
#include <cutlass/cutlass.h>
#include <cutlass/fast_math.h>
#include "cute/tensor.hpp"
#include "cutlass/gemm/collective/builders/sm90_common.inl"
#include "cutlass/epilogue/collective/builders/sm90_common.inl"
#include "seqlen.h"
#include "named_barrier.hpp"
#include "pack_gqa.h"
#include "utils.h"
namespace flash {
using namespace cute;
template <class TileShape_MNK_PV_, class ClusterShape_, class Element_, class ArchTag_,
int NumEpilogueThreads_, bool Varlen_, bool PackGQA_, bool Split_, bool FP8PermuteCol=false>
struct CollectiveEpilogueFwd {
using TileShape_MNK_PV = TileShape_MNK_PV_;
using ClusterShape = ClusterShape_;
using Element = Element_;
using ElementPartial = float;
using ArchTag = ArchTag_;
static constexpr int NumEpilogueThreads = NumEpilogueThreads_;
static constexpr bool Varlen = Varlen_;
static constexpr bool PackGQA = PackGQA_;
static constexpr bool Split = Split_;
static constexpr bool Use_smem = !(Split && !Varlen);
static constexpr bool Use_TMA_O = ArchTag::kMinComputeCapability >= 90 && !Varlen && !Split && !PackGQA;
static_assert(ArchTag::kMinComputeCapability >= 80);
static_assert(ArchTag::kMinComputeCapability >= 90 || CUTE_STATIC_V(size(ClusterShape{})) == 1);
static_assert(sizeof(Element) <= 2);
static constexpr int kBlockM = get<0>(TileShape_MNK_PV{});
static constexpr int kHeadDimV = get<1>(TileShape_MNK_PV{});
static constexpr bool LargeHeadDimV = kHeadDimV > 256;
using GmemTiledCopyOTMA = cute::SM90_TMA_STORE;
static constexpr int kGmemElemsPerStore = sizeof(cute::uint128_t) / sizeof(Element);
static_assert(kHeadDimV % kGmemElemsPerStore == 0, "Headdim must be a multiple of kGmemElemsPerStore");
static constexpr int kBytePerRow = kHeadDimV * sizeof(Element);
static constexpr int kBlockKGmem = (kBytePerRow % 128 == 0 ? 128 : (kBytePerRow % 64 == 0 ? 64 : 32)) / sizeof(Element);
static constexpr int kGmemThreadsPerRow = kBlockKGmem / kGmemElemsPerStore;
static_assert(cutlass::NumThreadsPerWarp % kGmemThreadsPerRow == 0);
static_assert(NumEpilogueThreads % kGmemThreadsPerRow == 0, "NumEpilogueThreads must be a multiple of kGmemThreadsPerRow");
using GmemLayoutAtom = Layout<Shape <Int<NumEpilogueThreads / kGmemThreadsPerRow>, Int<kGmemThreadsPerRow>>,
Stride<Int<kGmemThreadsPerRow>, _1>>;
static_assert(kBlockM % CUTE_STATIC_V(shape<0>(GmemLayoutAtom{})) == 0, "kBlockM must be a multiple of NumEpilogueThreads / kGmemThreadsPerRow");
using GmemTiledCopyO = decltype(
make_tiled_copy(Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element>{},
GmemLayoutAtom{},
Layout<Shape<_1, Int<kGmemElemsPerStore>>>{}));
using SmemLayoutAtomOTMA = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, Element,
decltype(cute::get<0>(TileShape_MNK_PV{})), decltype(cute::get<1>(TileShape_MNK_PV{}))>());
using SmemLayoutOTMA = decltype(tile_to_shape(SmemLayoutAtomOTMA{}, select<0, 1>(TileShape_MNK_PV{})));
static constexpr int kSwizzle = kBlockKGmem == 128 ? 4 : (kBlockKGmem == 64 ? 3 : (kBlockKGmem == 32 ? 2 : 1));
static constexpr int kSwizzleBase = sizeof(Element) == 4 ? 2 : (sizeof(Element) == 2 ? 3 : 4);
using SmemLayoutAtomO = decltype(
composition(Swizzle<kSwizzle, kSwizzleBase, kSwizzleBase>{},
Layout<Shape<_8, Int<kBlockKGmem>>,
Stride<Int<kBlockKGmem>, _1>>{}));
using SmemLayoutOSTS = decltype(tile_to_shape(SmemLayoutAtomO{}, select<0, 1>(TileShape_MNK_PV{})));
using SmemLayoutO = std::conditional_t<ArchTag::kMinComputeCapability >= 90, SmemLayoutOTMA, SmemLayoutOSTS>;
using ShapeO = cute::Shape<int32_t, int32_t, int32_t, int32_t, int32_t>;
using StrideO = cute::Stride<int64_t, _1, int64_t, int64_t, int64_t>;
using StrideLSE = cute::Stride<_1, int64_t, int64_t, int64_t>;
using ShapeOPacked = std::conditional_t<!PackGQA, ShapeO, cute::Shape<cute::Shape<int32_t, int32_t>, int32_t, int32_t, int32_t, int32_t>>;
using StrideOPacked = std::conditional_t<!PackGQA, StrideO, cute::Stride<cute::Stride<int64_t, int64_t>, _1, int64_t, int64_t, int64_t>>;
using ShapeLSEPacked = std::conditional_t<!PackGQA, cute::Shape<int32_t, int32_t, int32_t, int32_t>, cute::Shape<cute::Shape<int32_t, int32_t>, int32_t, int32_t, int32_t>>;
using StrideLSEPacked = std::conditional_t<!PackGQA, StrideLSE, cute::Stride<cute::Stride<int64_t, _1>, int64_t, int64_t, int64_t>>;
using EpilogueTile_MN = decltype(select<0, 1>(TileShape_MNK_PV{}));
using CopyOpR2S = std::conditional_t<
ArchTag::kMinComputeCapability >= 90,
decltype(cutlass::epilogue::collective::detail::sm90_get_smem_store_op_for_accumulator<StrideO, Element, EpilogueTile_MN>()),
AutoVectorizingCopyWithAssumedAlignment<128>
>;
using SmemCopyAtomO = Copy_Atom<CopyOpR2S, Element>;
struct TensorStorage : cute::aligned_struct<128> {
cute::array_aligned<Element, Use_smem ? cute::cosize_v<SmemLayoutO> : 0> smem_o;
};
using TMA_O = std::conditional_t<
Use_TMA_O,
decltype(make_tma_copy(
GmemTiledCopyOTMA{},
make_tensor(make_gmem_ptr(static_cast<Element*>(nullptr)), ShapeO{}, StrideO{}),
SmemLayoutOTMA{},
select<0, 1>(TileShape_MNK_PV{}),
_1{})),
std::nullptr_t
>;
struct Arguments {
Element* ptr_O;
ShapeO const shape_O;
StrideO const stride_O;
ElementPartial* ptr_O_partial;
StrideO const stride_O_partial;
float* ptr_LSE;
StrideLSE const stride_LSE;
float* ptr_LSE_partial;
StrideLSE const stride_LSE_partial;
int32_t const nheads_kv;
int const* cu_seqlens = nullptr;
int const* seqused = nullptr;
};
struct Params {
Element* ptr_O;
ShapeO const shape_O;
StrideO const stride_O;
ShapeOPacked const shape_O_packed;
StrideOPacked const stride_O_packed;
ElementPartial* ptr_O_partial;
StrideO const stride_O_partial;
StrideOPacked const stride_O_partial_packed;
float* ptr_LSE;
StrideLSE const stride_LSE;
ShapeLSEPacked const shape_LSE_packed;
StrideLSEPacked const stride_LSE_packed;
float* ptr_LSE_partial;
StrideLSE const stride_LSE_partial;
StrideLSEPacked const stride_LSE_partial_packed;
cutlass::FastDivmod qhead_per_khead_divmod;
TMA_O tma_store_O;
int const* cu_seqlens = nullptr;
int const* seqused = nullptr;
};
static Params
to_underlying_arguments(Arguments const& args) {
Tensor mO = make_tensor(make_gmem_ptr(args.ptr_O), args.shape_O, args.stride_O);
TMA_O tma_store_O = [&]{
if constexpr (Use_TMA_O) {
return make_tma_copy(GmemTiledCopyOTMA{}, mO, SmemLayoutO{}, select<0, 1>(TileShape_MNK_PV{}), _1{});
} else {
return nullptr;
}
}();
int const qhead_per_khead = !PackGQA ? 1 : cute::ceil_div(get<2>(args.shape_O), args.nheads_kv);
auto const shape_O_packed = cute::conditional_return<!PackGQA>(
args.shape_O,
make_shape(make_shape(qhead_per_khead, get<0>(args.shape_O)), get<1>(args.shape_O), args.nheads_kv, get<3>(args.shape_O), get<4>(args.shape_O))
);
auto const stride_O_packed = cute::conditional_return<!PackGQA>(
args.stride_O,
make_stride(make_stride(get<2>(args.stride_O), get<0>(args.stride_O)), get<1>(args.stride_O), get<2>(args.stride_O) * qhead_per_khead, get<3>(args.stride_O), get<4>(args.stride_O))
);
auto const stride_O_partial_packed = cute::conditional_return<!PackGQA>(
args.stride_O_partial,
make_stride(make_stride(get<2>(args.stride_O_partial), get<0>(args.stride_O_partial)), get<1>(args.stride_O_partial), get<2>(args.stride_O_partial) * qhead_per_khead, get<3>(args.stride_O_partial), get<4>(args.stride_O_partial))
);
auto const shape_LSE_packed = cute::conditional_return<!PackGQA>(
select<0, 2, 3, 4>(args.shape_O),
make_shape(make_shape(qhead_per_khead, get<0>(args.shape_O)), args.nheads_kv, get<3>(args.shape_O), get<4>(args.shape_O))
);
auto const stride_LSE_packed = cute::conditional_return<!PackGQA>(
args.stride_LSE,
make_stride(make_stride(get<1>(args.stride_LSE), get<0>(args.stride_LSE)), get<1>(args.stride_LSE) * qhead_per_khead, get<2>(args.stride_LSE), get<3>(args.stride_LSE))
);
auto const stride_LSE_partial_packed = cute::conditional_return<!PackGQA>(
args.stride_LSE_partial,
make_stride(make_stride(get<1>(args.stride_LSE_partial), get<0>(args.stride_LSE_partial)), get<1>(args.stride_LSE_partial) * qhead_per_khead, get<2>(args.stride_LSE_partial), get<3>(args.stride_LSE_partial))
);
return {args.ptr_O, args.shape_O, args.stride_O, shape_O_packed, stride_O_packed,
args.ptr_O_partial, args.stride_O_partial, stride_O_partial_packed,
args.ptr_LSE, args.stride_LSE, shape_LSE_packed, stride_LSE_packed,
args.ptr_LSE_partial, args.stride_LSE_partial, stride_LSE_partial_packed,
cutlass::FastDivmod(qhead_per_khead),
tma_store_O, args.cu_seqlens, args.seqused};
}
CUTLASS_DEVICE
static void prefetch_tma_descriptors(Params const& params) {
if constexpr (Use_TMA_O) {
cute::prefetch_tma_descriptor(params.tma_store_O.get_tma_descriptor());
}
}
template <typename SharedStorage, typename FrgTensorO, typename FrgTensorLSE, typename TiledMma>
CUTLASS_DEVICE void
store(Params const& params,
FrgTensorO& tOrO,
FrgTensorLSE const& lse,
SharedStorage& shared_storage,
TiledMma tiled_mma,
int thread_idx,
cute::tuple<int32_t, int32_t, int32_t, int32_t> const& block_coord
) {
auto [m_block, bidh, bidb, split_idx] = block_coord;
int num_splits = get<4>(params.shape_O_packed);
if constexpr (Split && Varlen) {
uint32_t num_splits_dynamic_u = reinterpret_cast<uint32_t const&>(split_idx) >> 16;
int num_splits_dynamic = reinterpret_cast<int&>(num_splits_dynamic_u);
num_splits = num_splits_dynamic > 0 ? num_splits_dynamic : num_splits;
split_idx &= 0x0000FFFF;
}
bool const is_split = !Split ? false : (!Varlen ? true : num_splits > 1);
Tensor sO = make_tensor(make_smem_ptr(shared_storage.tensors.epilogue.smem_o.data()), SmemLayoutO{});
static constexpr bool NeedFP8Permute = FP8PermuteCol && (sizeof(Element) == 2 || sizeof(Element) == 4);
if constexpr (NeedFP8Permute && Split) { flash::permute_output_fp8_Vcolmajor(tOrO); }
Tensor tOrO_out = make_tensor_like<Element>(tOrO);
flash::convert_type_out(tOrO, tOrO_out);
if constexpr (NeedFP8Permute && !Split) { flash::permute_output_fp8_Vcolmajor(tOrO_out); }
flash::named_barrier_sync(NumEpilogueThreads, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
if constexpr (Use_smem) {
auto smem_tiled_copy_O = make_tiled_copy_C(SmemCopyAtomO{}, tiled_mma);
auto smem_thr_copy_O = smem_tiled_copy_O.get_thread_slice(thread_idx);
Tensor taccOrO = smem_thr_copy_O.retile_S(tOrO_out);
Tensor taccOsO = smem_thr_copy_O.partition_D(sO);
cute::copy(smem_tiled_copy_O, taccOrO, taccOsO);
if constexpr (Use_TMA_O) {
cutlass::arch::fence_view_async_shared();
cutlass::arch::NamedBarrier::arrive(NumEpilogueThreads + cutlass::NumThreadsPerWarp,
cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
} else {
flash::named_barrier_sync(NumEpilogueThreads, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
}
} else {
if constexpr (ArchTag::kMinComputeCapability >= 90) {
#pragma unroll
for (uint32_t cta_id = 0; cta_id < size(ClusterShape{}); ++cta_id) {
shared_storage.pipelines.barrier_O.arrive(cta_id);
}
}
}
flash::SeqlenInfo<Varlen, kBlockM> seqlen_info{bidb, size<0>(params.shape_O), params.cu_seqlens, params.seqused};
bool is_varlen = Varlen && params.cu_seqlens;
int offset_o = seqlen_info.offset;
int seqlen_o = seqlen_info.seqlen;
int warp_group_idx = __shfl_sync(0xFFFFFFFF, thread_idx / cutlass::NumThreadsPerWarpGroup, 0);
auto thread_mma = tiled_mma.get_thread_slice(thread_idx);
Tensor taccOcO = thread_mma.partition_C(cute::make_identity_tensor(select<0, 1>(TileShape_MNK_PV{})));
static_assert(decltype(size<0, 0>(taccOcO))::value == 2);
static_assert(decltype(size<0, 1>(taccOcO))::value == 2);
Tensor taccOcO_rowcol = make_tensor(taccOcO.data(), flash::convert_layout_acc_rowcol(taccOcO.layout()));
Tensor taccOcO_row = taccOcO_rowcol(_, _0{});
CUTE_STATIC_ASSERT_V(size(lse) == size(taccOcO_row));
using PackGQA_t = flash::PackGQAManager<get<0>(TileShape_MNK_PV{}), get<1>(TileShape_MNK_PV{}), NumEpilogueThreads, Element>;
using PackGQApartial_t = flash::PackGQAManager<get<0>(TileShape_MNK_PV{}), get<1>(TileShape_MNK_PV{}), NumEpilogueThreads, ElementPartial>;
Tensor mLSE = make_tensor(make_gmem_ptr((!is_split ? params.ptr_LSE : params.ptr_LSE_partial) + offset_o * get<0>(!is_split ? params.stride_LSE : params.stride_LSE_partial)),
params.shape_LSE_packed,
!is_split ? params.stride_LSE_packed : params.stride_LSE_partial_packed)(_, bidh, !is_varlen ? bidb : 0, !is_split ? 0 : split_idx);
if (!LargeHeadDimV || warp_group_idx == 0) {
if constexpr (!PackGQA) {
#pragma unroll
for (int mi = 0; mi < size(lse); ++mi) {
int const row = m_block * kBlockM + get<0>(taccOcO_row(mi));
if (get<1>(taccOcO_row(_0{})) == 0 && row < seqlen_o) { mLSE(row) = lse(mi); }
}
} else {
PackGQA_t::store_LSE(mLSE, lse, tiled_mma, params.qhead_per_khead_divmod, thread_idx, seqlen_o, m_block);
}
}
if constexpr (Use_TMA_O) {
Tensor mO = params.tma_store_O.get_tma_tensor(params.shape_O)(_, _, bidh, bidb, split_idx);
Tensor gO = local_tile(mO, select<0, 1>(TileShape_MNK_PV{}), make_coord(m_block, _0{}));
auto block_tma_O = params.tma_store_O.get_slice(_0{});
Tensor tOgO = block_tma_O.partition_D(gO);
Tensor tOsO = block_tma_O.partition_S(sO);
int warp_idx_sync = __shfl_sync(0xffffffff, thread_idx / cutlass::NumThreadsPerWarp, 0);
if (warp_idx_sync == NumEpilogueThreads / cutlass::NumThreadsPerWarp - 1) {
cutlass::arch::NamedBarrier::sync(NumEpilogueThreads + cutlass::NumThreadsPerWarp,
cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
if (cute::elect_one_sync()) {
cute::copy(params.tma_store_O, tOsO, tOgO);
tma_store_arrive();
tma_store_wait<0>();
#pragma unroll
for (uint32_t cta_id = 0; cta_id < size(ClusterShape{}); ++cta_id) {
shared_storage.pipelines.barrier_O.arrive(cta_id);
}
}
}
} else {
if (!is_split) {
Tensor mO = make_tensor(make_gmem_ptr(params.ptr_O + offset_o * get<0>(params.stride_O)), params.shape_O_packed, params.stride_O_packed)(_, _, bidh, !is_varlen ? bidb : 0, _0{});
Tensor gO = local_tile(mO, select<0, 1>(TileShape_MNK_PV{}), make_coord(m_block, _0{}));
GmemTiledCopyO gmem_tiled_copy_O;
auto gmem_thr_copy_O = gmem_tiled_copy_O.get_thread_slice(thread_idx);
Tensor tOsO = gmem_thr_copy_O.partition_S(sO);
Tensor tOrO = make_fragment_like(tOsO);
cute::copy(gmem_tiled_copy_O, tOsO, tOrO);
if constexpr (ArchTag::kMinComputeCapability >= 90) {
cutlass::arch::fence_view_async_shared();
#pragma unroll
for (uint32_t cta_id = 0; cta_id < size(ClusterShape{}); ++cta_id) {
shared_storage.pipelines.barrier_O.arrive(cta_id);
}
}
if constexpr (!PackGQA) {
Tensor tOcO = gmem_thr_copy_O.partition_D(cute::make_identity_tensor(select<0, 1>(TileShape_MNK_PV{})));
Tensor tOpO = make_tensor<bool>(make_shape(size<2>(tOsO)));
#pragma unroll
for (int k = 0; k < size(tOpO); ++k) { tOpO(k) = get<1>(tOcO(_0{}, _0{}, k)) < get<1>(params.shape_O); }
Tensor tOgO = gmem_thr_copy_O.partition_D(gO);
flash::copy< false,  false,  false,  false>(
gmem_tiled_copy_O, tOrO, tOgO, tOcO, tOpO, seqlen_o - m_block * kBlockM
);
} else {
PackGQA_t::store_O(mO, tOrO, params.qhead_per_khead_divmod, thread_idx, seqlen_o, m_block);
}
} else {
Tensor mOpartial = make_tensor(make_gmem_ptr(params.ptr_O_partial + offset_o * get<0>(params.stride_O_partial)), params.shape_O_packed, params.stride_O_partial_packed)(_, _, bidh, !is_varlen ? bidb : 0, split_idx);
Tensor gOpartial = local_tile(mOpartial, select<0, 1>(TileShape_MNK_PV{}), make_coord(m_block, _0{}));
if constexpr (Use_smem) {
if constexpr (ArchTag::kMinComputeCapability >= 90) {
#pragma unroll
for (uint32_t cta_id = 0; cta_id < size(ClusterShape{}); ++cta_id) {
shared_storage.pipelines.barrier_O.arrive(cta_id);
}
}
}
if constexpr (!PackGQA) {
static constexpr int kGmemElemsPerStoreDirect = 2;
cute::Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, ElementPartial> gmem_copy_direct;
Tensor tOrO_rowcol = make_tensor(tOrO.data(), flash::convert_layout_acc_rowcol(tOrO.layout()));
Tensor tOrO_copy = cute::tiled_divide(tOrO_rowcol, Shape<_1, Int<kGmemElemsPerStoreDirect>>{});
Tensor tOgO = thread_mma.partition_C(gOpartial);
Tensor tOgO_rowcol = make_tensor(tOgO.data(), flash::convert_layout_acc_rowcol(tOgO.layout()));
Tensor tOgO_copy = cute::tiled_divide(tOgO_rowcol, Shape<_1, Int<kGmemElemsPerStoreDirect>>{});
Tensor taccOcO_col = taccOcO_rowcol(_0{}, _);
#pragma unroll
for (int m = 0; m < size(taccOcO_row); ++m) {
if (get<0>(taccOcO_row(m)) < seqlen_o - m_block * kBlockM) {
#pragma unroll
for (int k = 0; k < size(taccOcO_col) / kGmemElemsPerStoreDirect; ++k) {
if (get<1>(taccOcO_col(k * kGmemElemsPerStoreDirect)) < get<1>(params.shape_O)) {
cute::copy(gmem_copy_direct, tOrO_copy(_, m, k), tOgO_copy(_, m, k));
}
}
}
}
} else {
PackGQApartial_t::store_O_direct(mOpartial, tOrO, tiled_mma, params.qhead_per_khead_divmod, thread_idx, seqlen_o, m_block);
}
}
}
}
CUTLASS_DEVICE void
store_tail() {
}
CUTLASS_DEVICE void
store_zero(
Params const& params,
int thread_idx,
cute::tuple<int32_t, int32_t, int32_t, int32_t> const& block_coord
) {
static constexpr int kBlockM = get<0>(TileShape_MNK_PV{});
auto [m_block, bidh, bidb, split_idx] = block_coord;
int num_splits = get<4>(params.shape_O_packed);
if constexpr (Split && Varlen) {
uint32_t num_splits_dynamic_u = reinterpret_cast<uint32_t const&>(split_idx) >> 16;
int num_splits_dynamic = reinterpret_cast<int&>(num_splits_dynamic_u);
num_splits = num_splits_dynamic > 0 ? num_splits_dynamic : num_splits;
split_idx &= 0x0000FFFF;
}
bool const is_split = !Split ? false : (!Varlen ? true : num_splits > 1);
flash::SeqlenInfo<Varlen, kBlockM> seqlen_info{bidb, size<0>(params.shape_O), params.cu_seqlens, params.seqused};
bool const is_varlen = Varlen && params.cu_seqlens;
int offset_o = seqlen_info.offset;
int seqlen_o = seqlen_info.seqlen;
int qhead_per_khead = !PackGQA ? 1 : params.qhead_per_khead_divmod.divisor;
Tensor mLSE = make_tensor(make_gmem_ptr((!is_split ? params.ptr_LSE : params.ptr_LSE_partial) + offset_o * get<0>(!is_split ? params.stride_LSE : params.stride_LSE_partial)),
params.shape_LSE_packed,
!is_split ? params.stride_LSE_packed : params.stride_LSE_partial_packed)(_, bidh, !is_varlen ? bidb : 0, !is_split ? 0 : split_idx);
Tensor gLSE = local_tile(mLSE, Shape<Int<kBlockM>>{}, make_coord(m_block));
static_assert(kBlockM <= NumEpilogueThreads);
if (thread_idx < kBlockM) {
const int row = m_block * kBlockM + thread_idx;
if constexpr (!PackGQA) {
if (row < seqlen_o) { mLSE(row) = -INFINITY; }
} else {
if (row < seqlen_o * qhead_per_khead) {
int m_idx, h_idx;
m_idx = params.qhead_per_khead_divmod.divmod(h_idx, row);
mLSE(make_coord(make_coord(h_idx, m_idx))) = -INFINITY;
}
}
}
if (!is_split) {
Tensor mO = make_tensor(make_gmem_ptr(params.ptr_O + offset_o * get<0>(params.stride_O)), params.shape_O_packed, params.stride_O_packed)(_, _, bidh, !is_varlen ? bidb : 0, _0{});
GmemTiledCopyO gmem_tiled_copy_O;
auto gmem_thr_copy_O = gmem_tiled_copy_O.get_thread_slice(thread_idx);
Tensor tOcO = gmem_thr_copy_O.partition_D(cute::make_identity_tensor(select<0, 1>(TileShape_MNK_PV{})));
if constexpr (!PackGQA) {
Tensor tOpO = make_tensor<bool>(make_shape(size<2>(tOcO)));
#pragma unroll
for (int k = 0; k < size(tOpO); ++k) { tOpO(k) = get<1>(tOcO(_0{}, _0{}, k)) < get<1>(params.shape_O); }
Tensor gO = local_tile(mO, select<0, 1>(TileShape_MNK_PV{}), make_coord(m_block, _0{}));
Tensor tOgO = gmem_thr_copy_O.partition_D(gO);
Tensor tOrO = make_fragment_like(tOgO);
cute::clear(tOrO);
flash::copy< false,  false,  false,  false>(
gmem_tiled_copy_O, tOrO, tOgO, tOcO, tOpO, seqlen_o - m_block * kBlockM
);
} else {
using PackGQA_t = flash::PackGQAManager<get<0>(TileShape_MNK_PV{}), get<1>(TileShape_MNK_PV{}), NumEpilogueThreads, Element>;
Tensor tOrO = make_tensor<Element>(make_shape(Shape<_1, Int<kGmemElemsPerStore>>{}, size<1>(tOcO), size<2>(tOcO)));
cute::clear(tOrO);
PackGQA_t::store_O(mO, tOrO, params.qhead_per_khead_divmod, thread_idx, seqlen_o, m_block);
}
}
}
};
}
''',
    'flash.h': r'''/******************************************************************************
* Copyright (c) 2023, Tri Dao.
******************************************************************************/
#pragma once
#include <cuda.h>
#include <vector>
struct Qkv_params {
using index_t = int64_t;
void *__restrict__ q_ptr;
void *__restrict__ k_ptr;
void *__restrict__ v_ptr;
index_t q_batch_stride;
index_t k_batch_stride;
index_t v_batch_stride;
index_t q_row_stride;
index_t k_row_stride;
index_t v_row_stride;
index_t q_head_stride;
index_t k_head_stride;
index_t v_head_stride;
index_t v_dim_stride;
int h, h_k;
};
struct Flash_fwd_params : public Qkv_params {
using index_t = int64_t;
void * __restrict__ o_ptr;
void * __restrict__ oaccum_ptr;
index_t o_batch_stride;
index_t o_row_stride;
index_t o_head_stride;
void * __restrict__ softmax_lse_ptr;
void * __restrict__ softmax_lseaccum_ptr;
float * __restrict__ q_descale_ptr;
float * __restrict__ k_descale_ptr;
float * __restrict__ v_descale_ptr;
index_t q_descale_batch_stride;
index_t q_descale_head_stride;
index_t k_descale_batch_stride;
index_t k_descale_head_stride;
index_t v_descale_batch_stride;
index_t v_descale_head_stride;
int b, seqlen_q, seqlen_k, seqlen_knew, d, seqlen_q_rounded, seqlen_k_rounded, d_rounded, rotary_dim;
int total_q, total_k, total_knew;
int b_k;
int dv, dv_rounded;
float scale_softmax;
float softcap;
int * __restrict__ cu_seqlens_q;
int * __restrict__ cu_seqlens_k;
int * __restrict__ cu_seqlens_knew;
int * __restrict__ leftpad_k;
int *__restrict__ seqused_q;
int *__restrict__ seqused_k;
index_t oaccum_split_stride;
index_t oaccum_batch_stride;
index_t oaccum_row_stride;
index_t oaccum_head_stride;
index_t lseaccum_split_stride;
index_t lseaccum_batch_stride;
index_t lseaccum_head_stride;
void * __restrict__ knew_ptr;
void * __restrict__ vnew_ptr;
index_t knew_batch_stride;
index_t vnew_batch_stride;
index_t knew_row_stride;
index_t vnew_row_stride;
index_t knew_head_stride;
index_t vnew_head_stride;
void *__restrict__ qv_ptr;
index_t qv_batch_stride;
index_t qv_row_stride;
index_t qv_head_stride;
void * __restrict__ rotary_cos_ptr;
void * __restrict__ rotary_sin_ptr;
int *__restrict__ seqlens_rotary;
int * __restrict__ kv_batch_idx;
int * __restrict__ page_table;
index_t page_table_batch_stride;
int page_size;
int num_pages;
bool pagedkv_tma;
float p_dropout;
uint8_t p_dropout_in_uint8_t;
float rp_dropout;
int window_size_left, window_size_right;
int attention_chunk;
uint64_t * rng_state;
bool is_bf16;
bool is_fp32;
bool is_e4m3;
bool is_causal;
bool is_local;
bool is_rotary_interleaved;
int num_splits;
int nomath;
bool pack_gqa;
int * __restrict__ tile_count_semaphore;
int * __restrict__ num_m_blocks_ptr;
int * __restrict__ num_splits_dynamic_ptr;
int * __restrict__ varlen_batch_idx_ptr;
int * __restrict__ num_nheads_in_l2_ptr;
bool skip_scheduler_metadata_computation;
bool varlen_sort_batches;
int tile_count_semaphore_offset;
bool head_swizzle;
bool prepare_varlen_pdl;
bool single_pdl;
bool carveout;
bool reg160;
bool single_tile;
int arch;
int num_sm;
};
template <int Arch, typename T, int kHeadDim, int kHeadDimV, bool Split, bool PagedKVNonTMA, bool Has_softcap, bool PackGQA>
void run_mha_fwd_(Flash_fwd_params &params, cudaStream_t stream);
void prepare_varlen_num_blocks(Flash_fwd_params &params, cudaStream_t stream, bool packgqa, int blockM, int blockN, bool enable_pdl);
template <typename T, typename Tpartial, int kBlockK>
void run_mha_fwd_combine_(Flash_fwd_params &params, cudaStream_t stream, bool enable_pdl);
''',
    'flash_fwd_kernel_sm90.h': r'''/******************************************************************************
* Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
******************************************************************************/
#pragma once
#include "cute/tensor.hpp"
#include <cutlass/cutlass.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/array.h>
#include <cutlass/numeric_types.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/kernel_hardware_info.h>
#include "cutlass/pipeline/pipeline.hpp"
#include "cutlass/arch/grid_dependency_control.h"
#include "seqlen.h"
#include "utils.h"
#include "softmax.h"
namespace flash {
using namespace cute;
template <class CollectiveMainloop_, class CollectiveEpilogue_, class TileScheduler_>
class FlashAttnFwdSm90 {
public:
using CollectiveMainloop = CollectiveMainloop_;
using CollectiveEpilogue = CollectiveEpilogue_;
static constexpr bool Is_causal = CollectiveMainloop::Is_causal;
static constexpr bool Is_local = CollectiveMainloop::Is_local;
static_assert(CollectiveMainloop::Varlen == CollectiveEpilogue::Varlen);
static constexpr bool Has_softcap = CollectiveMainloop::Has_softcap;
static constexpr bool Varlen = CollectiveMainloop::Varlen;
static constexpr bool Split = CollectiveMainloop::Split;
static constexpr bool Is_FP8 = CollectiveMainloop::Is_FP8;
static constexpr bool Transpose_V = CollectiveMainloop::Transpose_V;
static constexpr bool AppendKV = CollectiveMainloop::AppendKV;
static constexpr bool HasQv = CollectiveMainloop::HasQv;
static constexpr bool Use_TMA_Q = CollectiveMainloop::Use_TMA_Q;
static constexpr bool Use_TMA_KV = CollectiveMainloop::Use_TMA_KV;
static constexpr bool Use_TMA_O = CollectiveEpilogue::Use_TMA_O;
static constexpr bool PackGQA = CollectiveMainloop::PackGQA;
static constexpr int NumProducerThreads = CollectiveMainloop::NumProducerThreads;
static constexpr bool SameHeadDim = CollectiveMainloop::SameHeadDim;
static constexpr bool LargeHeadDimV = CollectiveMainloop::LargeHeadDimV;
static_assert(CollectiveMainloop::LargeHeadDimV == CollectiveEpilogue::LargeHeadDimV);
using SeqlenInfo_t = typename CollectiveMainloop::SeqlenInfo_t;
using TileShape_MNK_PV = typename CollectiveMainloop::TileShape_MNK_PV;
using TiledMmaPV = typename CollectiveMainloop::TiledMmaPV;
using ArchTag = typename CollectiveMainloop::ArchTag;
using ClusterShape = typename CollectiveMainloop::ClusterShape;
using MainloopArguments = typename CollectiveMainloop::Arguments;
using MainloopParams = typename CollectiveMainloop::Params;
using BarrierQ = std::conditional_t<Use_TMA_Q, cutlass::arch::ClusterTransactionBarrier, cutlass::arch::ClusterBarrier>;
using EpilogueArguments = typename CollectiveEpilogue::Arguments;
using EpilogueParams = typename CollectiveEpilogue::Params;
static_assert(ArchTag::kMinComputeCapability >= 90);
using TileScheduler = TileScheduler_;
using TileSchedulerArguments = typename flash::TileSchedulerArguments;
using TileSchedulerParams = typename TileScheduler::Params;
static constexpr uint32_t NumLoadWarpGroups = 1;
static constexpr uint32_t NumMmaWarpGroups = CUTE_STATIC_V(size(TiledMmaPV{})) / cutlass::NumThreadsPerWarpGroup;
static constexpr uint32_t MaxThreadsPerBlock = CUTE_STATIC_V(size(TiledMmaPV{})) + (NumLoadWarpGroups * cutlass::NumThreadsPerWarpGroup);
static constexpr uint32_t MinBlocksPerMultiprocessor = 1;
static_assert(NumMmaWarpGroups == 1 || NumMmaWarpGroups == 2 || NumMmaWarpGroups == 3);
static constexpr uint32_t LoadRegisterRequirement = NumMmaWarpGroups == 1 ? 56 : (NumMmaWarpGroups == 2 ? (Use_TMA_KV ? 24 : 40) : 32);
static constexpr uint32_t MmaRegisterRequirement = NumMmaWarpGroups == 1 ? 256 : (NumMmaWarpGroups == 2 ? (Use_TMA_KV ? 240 : 232) : 160);
static constexpr int mainloop_smem_padding_ = int(sizeof(typename CollectiveEpilogue::TensorStorage)) - int(sizeof(decltype((typename CollectiveMainloop::TensorStorage{}).smem_v)));
static constexpr int mainloop_smem_padding = mainloop_smem_padding_ < 0 ? 0 : mainloop_smem_padding_;
struct SharedStorage {
struct TensorStorage : cute::aligned_struct<128, _1> {
union {
struct {
cute::array<uint32_t, mainloop_smem_padding / sizeof(uint32_t)> padding_;
typename CollectiveMainloop::TensorStorage mainloop;
};
typename CollectiveEpilogue::TensorStorage epilogue;
};
} tensors;
struct PipelineStorage : cute::aligned_struct<16, _1> {
alignas(16) BarrierQ barrier_Q;
alignas(16) BarrierQ barrier_Qv;
alignas(16) cutlass::arch::ClusterBarrier barrier_O;
alignas(16) typename CollectiveMainloop::MainloopPipelineK::SharedStorage pipeline_k;
alignas(16) typename CollectiveMainloop::MainloopPipelineV::SharedStorage pipeline_v;
alignas(16) typename CollectiveMainloop::MainloopPipelineVt::SharedStorage pipeline_vt;
alignas(16) typename CollectiveMainloop::MainloopPipelineKVNew::SharedStorage pipeline_k_new;
alignas(16) typename CollectiveMainloop::MainloopPipelineKVNew::SharedStorage pipeline_v_new;
alignas(16) typename TileScheduler::SharedStorage smem_scheduler;
} pipelines;
};
static constexpr int SharedStorageSize = sizeof(SharedStorage);
struct Arguments {
MainloopArguments mainloop{};
EpilogueArguments epilogue{};
cutlass::KernelHardwareInfo hw_info{};
TileSchedulerArguments scheduler{};
};
struct Params {
MainloopParams mainloop{};
EpilogueParams epilogue{};
cutlass::KernelHardwareInfo hw_info{};
TileSchedulerParams scheduler{};
};
static
Params
to_underlying_arguments(Arguments const& args) {
CUTLASS_TRACE_HOST("to_underlying_arguments():");
int sm_count = args.hw_info.sm_count;
if (sm_count <= 0) {
CUTLASS_TRACE_HOST("  WARNING: Arguments do not include a valid SM count.\n"
"  For optimal performance, populate the arguments KernelHardwareInfo struct with the SM count.");
sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(args.hw_info.device_id);
}
CUTLASS_TRACE_HOST("to_underlying_arguments(): Setting persistent grid SM count to " << sm_count);
cutlass::KernelHardwareInfo hw_info{args.hw_info.device_id, sm_count};
return {
CollectiveMainloop::to_underlying_arguments(args.mainloop),
CollectiveEpilogue::to_underlying_arguments(args.epilogue),
hw_info,
TileScheduler::to_underlying_arguments(args.scheduler)
};
}
static dim3
get_grid_shape(Params const& params) {
return TileScheduler::get_grid_shape(params.scheduler, params.hw_info.sm_count);
}
static dim3
get_block_shape() {
return dim3(MaxThreadsPerBlock, 1, 1);
}
CUTLASS_DEVICE
void
operator()(Params const& params, char* smem_buf) {
static constexpr int NumMmaThreads = NumMmaWarpGroups * cutlass::NumThreadsPerWarpGroup;
static constexpr int MmaThreadOffset = NumLoadWarpGroups * cutlass::NumThreadsPerWarpGroup;
static constexpr int kBlockM = get<0>(TileShape_MNK_PV{});
using MainloopPipelineK = typename CollectiveMainloop::MainloopPipelineK;
using MainloopPipelineV = typename CollectiveMainloop::MainloopPipelineV;
using MainloopPipelineVt = typename CollectiveMainloop::MainloopPipelineVt;
using MainloopPipelineKVNew = typename CollectiveMainloop::MainloopPipelineKVNew;
using PipelineState = typename CollectiveMainloop::PipelineState;
using PipelineParamsK = typename MainloopPipelineK::Params;
using PipelineParamsV = typename MainloopPipelineV::Params;
using PipelineParamsVt = typename MainloopPipelineVt::Params;
using PipelineParamsKVNew = typename MainloopPipelineKVNew::Params;
SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(smem_buf);
int const lane_predicate = cute::elect_one_sync();
int const warp_idx = cutlass::canonical_warp_idx_sync();
if (warp_idx == 0 && lane_predicate) {
CollectiveMainloop::prefetch_tma_descriptors(params.mainloop);
CollectiveEpilogue::prefetch_tma_descriptors(params.epilogue);
}
int const warp_group_thread_idx = threadIdx.x % cutlass::NumThreadsPerWarpGroup;
int warp_group_idx = cutlass::canonical_warp_group_idx();
if (warp_idx == 0 && lane_predicate) {
shared_storage.pipelines.barrier_Q.init(Use_TMA_Q ? 1 : NumProducerThreads  );
if constexpr (HasQv) {
shared_storage.pipelines.barrier_Qv.init(Use_TMA_Q ? 1 : NumProducerThreads  );
}
shared_storage.pipelines.barrier_O.init(size(ClusterShape{}) * (Use_TMA_O ? 1 : NumMmaThreads)  );
}
PipelineParamsK pipeline_params_k;
pipeline_params_k.role = warp_group_idx == 0
? MainloopPipelineK::ThreadCategory::Producer
: MainloopPipelineK::ThreadCategory::Consumer;
if constexpr (Use_TMA_KV) {
pipeline_params_k.transaction_bytes = CollectiveMainloop::TmaTransactionBytesK;
pipeline_params_k.is_leader = warp_group_thread_idx == 0;
pipeline_params_k.num_consumers = !LargeHeadDimV ? NumMmaThreads : cutlass::NumThreadsPerWarpGroup;
} else {
pipeline_params_k.consumer_arv_count = !LargeHeadDimV ? NumMmaThreads : cutlass::NumThreadsPerWarpGroup;
pipeline_params_k.producer_arv_count = NumProducerThreads;
}
static_assert(is_same_v<PipelineParamsK, PipelineParamsVt>);
PipelineParamsVt pipeline_params_vt = pipeline_params_k;
if constexpr (Use_TMA_KV && !SameHeadDim) {
pipeline_params_vt.transaction_bytes = CollectiveMainloop::TmaTransactionBytesV;
if constexpr (LargeHeadDimV) { pipeline_params_vt.num_consumers = NumMmaThreads; }
} else {
if constexpr (LargeHeadDimV) { pipeline_params_vt.consumer_arv_count = NumMmaThreads; }
}
MainloopPipelineK pipeline_k = [&] {
if constexpr (Use_TMA_KV) {
return MainloopPipelineK(shared_storage.pipelines.pipeline_k, pipeline_params_k, ClusterShape{});
} else {
return MainloopPipelineK(shared_storage.pipelines.pipeline_k, pipeline_params_k);
}
}();
MainloopPipelineV pipeline_v = [&] {
if constexpr (!Transpose_V) {
static_assert(is_same_v<PipelineParamsK, PipelineParamsV>);
if constexpr (Use_TMA_KV) {
return MainloopPipelineV(shared_storage.pipelines.pipeline_v, pipeline_params_vt, ClusterShape{});
} else {
return MainloopPipelineV(shared_storage.pipelines.pipeline_v, pipeline_params_vt);
}
} else {
PipelineParamsV pipeline_params_v;
pipeline_params_v.role = warp_group_idx == 0
? MainloopPipelineV::ThreadCategory::Producer
: MainloopPipelineV::ThreadCategory::Consumer;
pipeline_params_v.producer_arv_count = NumProducerThreads;
pipeline_params_v.consumer_arv_count = NumMmaThreads;
return MainloopPipelineV(shared_storage.pipelines.pipeline_v, pipeline_params_v);
}
}();
MainloopPipelineVt pipeline_vt = [&] {
if constexpr (Use_TMA_KV) {
pipeline_params_vt.num_consumers = NumProducerThreads;
return MainloopPipelineVt(shared_storage.pipelines.pipeline_vt, pipeline_params_vt, ClusterShape{});
} else {
pipeline_params_vt.consumer_arv_count = NumProducerThreads;
return MainloopPipelineVt(shared_storage.pipelines.pipeline_vt, pipeline_params_vt);
}
}();
PipelineParamsKVNew pipeline_params_kv_new;
pipeline_params_kv_new.role = warp_group_idx == 0
? MainloopPipelineKVNew::ThreadCategory::Producer
: MainloopPipelineKVNew::ThreadCategory::Consumer;
pipeline_params_kv_new.transaction_bytes = CollectiveMainloop::TmaTransactionBytesK;
pipeline_params_kv_new.is_leader = warp_group_thread_idx == 0;
pipeline_params_kv_new.num_consumers = NumMmaThreads;
auto pipeline_k_new = cute::conditional_return<AppendKV>(MainloopPipelineKVNew(shared_storage.pipelines.pipeline_k_new, pipeline_params_kv_new, ClusterShape{}), nullptr);
if constexpr (!SameHeadDim) {
pipeline_params_kv_new.transaction_bytes = CollectiveMainloop::TmaTransactionBytesV;
}
auto pipeline_v_new = cute::conditional_return<AppendKV>(MainloopPipelineKVNew(shared_storage.pipelines.pipeline_v_new, pipeline_params_kv_new, ClusterShape{}), nullptr);
CollectiveMainloop mainloop;
CollectiveEpilogue epilogue;
if constexpr (size(ClusterShape{}) > 1) {
cute::cluster_arrive_relaxed();
cute::cluster_wait();
} else {
__syncthreads();
}
TileScheduler scheduler(reinterpret_cast<typename TileScheduler::SharedStorage*>(&shared_storage.pipelines.smem_scheduler));
if (warp_group_idx == 0) {
cutlass::arch::warpgroup_reg_dealloc<LoadRegisterRequirement>();
PipelineState smem_pipe_write = cutlass::make_producer_start_state<MainloopPipelineK>();
PipelineState smem_pipe_write_new = cutlass::make_producer_start_state<MainloopPipelineKVNew>();
int work_idx = 0;
int warp_idx_in_warpgroup = __shfl_sync(0xffffffff, (threadIdx.x / 32) % 4, 0);
static constexpr bool SingleProducerWarp = NumProducerThreads == cutlass::NumThreadsPerWarp;
if constexpr (SingleProducerWarp) {
if (warp_idx_in_warpgroup != 0) { return; }
}
if (!SingleProducerWarp && warp_idx_in_warpgroup != 0) { scheduler.init_consumer(); }
cutlass::arch::wait_on_dependent_grids();
for (auto work_tile_info = SingleProducerWarp || warp_idx_in_warpgroup == 0 ? scheduler.template get_initial_work< true>(params.scheduler) : scheduler.template get_initial_work< false>(params.scheduler);
work_tile_info.is_valid(params.scheduler);
work_tile_info = SingleProducerWarp || warp_idx_in_warpgroup == 0 ? scheduler.template get_next_work< true>(params.scheduler, work_tile_info) : scheduler.template get_next_work< false>(params.scheduler, work_tile_info)) {
auto block_coord = work_tile_info.get_block_coord(params.scheduler);
SeqlenInfo_t seqlen_info{
get<2>(block_coord)  ,
get<0>(params.mainloop.shape_Q),
!params.mainloop.ptr_pagetable ? size<0>(params.mainloop.shape_K) : size<0>(params.mainloop.shape_K) * size<1>(params.mainloop.shape_pagetable),
get<0>(params.mainloop.shape_K_new),
params.mainloop.cu_seqlens_q, params.mainloop.cu_seqlens_k, params.mainloop.cu_seqlens_k_new,
params.mainloop.seqused_q, params.mainloop.seqused_k, params.mainloop.leftpad_k,
params.mainloop.seqlens_rotary
};
if constexpr (AppendKV) {
bool tile_new_valid = mainloop.load_kv_new(
params.mainloop, pipeline_k_new, pipeline_v_new,
smem_pipe_write_new, shared_storage, seqlen_info, block_coord, work_idx);
if (tile_new_valid) {
cutlass::arch::NamedBarrier::sync(NumMmaThreads + NumProducerThreads, static_cast<uint32_t>(FwdNamedBarriers::AppendKV)  );
}
}
auto scheduler_prefetch = [&scheduler, &params, &work_tile_info]() {
scheduler.prefetch_next_work(params.scheduler, work_tile_info);
};
mainloop.load(params.mainloop, pipeline_k, pipeline_v, pipeline_vt, smem_pipe_write,
shared_storage, scheduler_prefetch, seqlen_info, block_coord, work_idx);
}
mainloop.load_tail(pipeline_k, pipeline_v, pipeline_vt, smem_pipe_write, shared_storage, work_idx);
} else {
cutlass::arch::warpgroup_reg_alloc<MmaRegisterRequirement>();
TiledMmaPV tiled_mma_pv;
PipelineState smem_pipe_read;
PipelineState smem_pipe_read_new;
scheduler.init_consumer();
mainloop.mma_init();
if constexpr (flash::consumer_waits_pdl_v<TileScheduler>) { cutlass::arch::wait_on_dependent_grids(); }
int work_idx = 0;
CUTLASS_PRAGMA_NO_UNROLL
for (auto work_tile_info = scheduler.template get_initial_work< false>(params.scheduler);
work_tile_info.is_valid(params.scheduler);
) {
auto block_coord = work_tile_info.get_block_coord(params.scheduler);
int const bidb = get<2>(block_coord);
SeqlenInfo_t seqlen_info{
bidb,
get<0>(params.mainloop.shape_Q),
!params.mainloop.ptr_pagetable ? size<0>(params.mainloop.shape_K) : size<0>(params.mainloop.shape_K) * size<1>(params.mainloop.shape_pagetable),
get<0>(params.mainloop.shape_K_new),
params.mainloop.cu_seqlens_q, params.mainloop.cu_seqlens_k, params.mainloop.cu_seqlens_k_new,
params.mainloop.seqused_q, params.mainloop.seqused_k, params.mainloop.leftpad_k,
params.mainloop.seqlens_rotary
};
if constexpr (AppendKV) {
bool tile_new_valid = mainloop.store_kv_new(
params.mainloop, pipeline_k_new, pipeline_v_new, smem_pipe_read_new,
threadIdx.x - MmaThreadOffset, shared_storage, seqlen_info, block_coord);
if (tile_new_valid) {
asm volatile ("fence.proxy.async.global;");
cutlass::arch::NamedBarrier::arrive(NumMmaThreads + NumProducerThreads, static_cast<uint32_t>(FwdNamedBarriers::AppendKV)  );
}
}
float softmax_scale_log2 = params.mainloop.softmax_scale_log2;
if constexpr (Is_FP8 && !Has_softcap) {
int const bidh = get<1>(block_coord);
int const bidh_kv = !PackGQA ? params.mainloop.qhead_per_khead_divmod.divide(bidh) : bidh;
float const q_descale = params.mainloop.ptr_q_descale == nullptr ? 1.0f : params.mainloop.ptr_q_descale[bidb * get<0>(params.mainloop.stride_q_descale) + bidh_kv * get<1>(params.mainloop.stride_q_descale)];
float const k_descale = params.mainloop.ptr_k_descale == nullptr ? 1.0f : params.mainloop.ptr_k_descale[bidb * get<0>(params.mainloop.stride_k_descale) + bidh_kv * get<1>(params.mainloop.stride_k_descale)];
softmax_scale_log2 *= q_descale * k_descale;
}
flash::Softmax<!LargeHeadDimV ? 2 * (2 * kBlockM / NumMmaThreads) : 2,  !Is_FP8 ? 0 : 8> softmax(softmax_scale_log2);
Tensor tOrO = partition_fragment_C(tiled_mma_pv, select<0, 1>(TileShape_MNK_PV{}));
bool tile_valid;
if constexpr (!LargeHeadDimV) {
tile_valid = mainloop.mma(
params.mainloop, pipeline_k, pipeline_v, smem_pipe_read,
tOrO, softmax, threadIdx.x - MmaThreadOffset, work_idx, seqlen_info, block_coord, shared_storage);
} else {
if (warp_group_idx == 1) {
tile_valid = mainloop.mma(
params.mainloop, pipeline_k, pipeline_v, smem_pipe_read,
tOrO, softmax, threadIdx.x - MmaThreadOffset, work_idx, seqlen_info, block_coord, shared_storage);
} else {
tile_valid = mainloop.mma_pv(
params.mainloop, pipeline_v, smem_pipe_read,
tOrO, softmax, threadIdx.x - MmaThreadOffset, seqlen_info, block_coord, shared_storage);
}
}
work_tile_info = scheduler.template get_next_work< false>(params.scheduler, work_tile_info);
if constexpr (Split && Varlen) {
if (!work_tile_info.is_valid(params.scheduler)) {
cutlass::arch::launch_dependent_grids();
}
} else if (((params.mainloop.nomath >> 11) & 1) && !work_tile_info.is_valid(params.scheduler)) {
cutlass::arch::launch_dependent_grids();
}
if (tile_valid) {
epilogue.store(params.epilogue, tOrO, softmax.row_sum, shared_storage, tiled_mma_pv,
threadIdx.x - MmaThreadOffset, block_coord);
} else {
epilogue.store_zero(params.epilogue, threadIdx.x - MmaThreadOffset, block_coord);
}
}
epilogue.store_tail();
}
}
};
}
''',
    'flash_fwd_launch_template.h': r'''/******************************************************************************
* Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
******************************************************************************/
#pragma once
#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/device_kernel.h"
#include <cutlass/kernel_hardware_info.h>
#include "cutlass/cluster_launch.hpp"
#include "cutlass/kernel_launch.h"
#include "cuda_check.h"
#include "static_switch.h"
#include "flash.h"
#include "tile_size.h"
#include "tile_scheduler.hpp"
#include "flash_fwd_kernel_sm90.h"
#include "mainloop_fwd_sm90_tma_gmma_ws.hpp"
#include "epilogue_fwd.hpp"
using namespace cute;
template <typename Operator>
__global__ void __maxnreg__(160)
fa3_device_kernel_r160(CUTLASS_GRID_CONSTANT typename Operator::Params const params) {
extern __shared__ char smem[];
Operator op;
op(params, smem);
}
template <int Arch, int kHeadDim, int kHeadDimV, int ClusterM, typename Element, typename ElementOut,
bool Is_causal, bool Is_local, bool Has_softcap, bool Varlen, bool PagedKVNonTMA, bool AppendKV, bool HasQv,
bool PackGQA, bool Split, bool V_colmajor, bool SingleTile = false>
void run_flash_fwd(Flash_fwd_params &params, cudaStream_t stream) {
static_assert(!(Is_causal && Is_local), "Causal and Local cannot be enabled at the same time");
static_assert(!(AppendKV && V_colmajor), "AppendKV and V_colmajor cannot be enabled at the same time");
static_assert(!(AppendKV && !Varlen), "AppendKV requires Varlen");
static constexpr bool Is_FP8 = cute::is_same_v<Element, cutlass::float_e4m3_t> || cute::is_same_v<Element, cutlass::float_e5m2_t>;
static constexpr bool FP8_TransposeV = Is_FP8 && !V_colmajor;
using ArchTag = cutlass::arch::Sm90;
static constexpr std::tuple<int, int, bool, bool> kBlockMN_RS_IntraWGOverlap = tile_size_fwd_sm90(kHeadDim, kHeadDimV, Is_causal, Is_local, sizeof(Element)  , V_colmajor, PagedKVNonTMA, Has_softcap);
static constexpr int kBlockM = std::get<0>(kBlockMN_RS_IntraWGOverlap);
static constexpr int kBlockN = std::get<1>(kBlockMN_RS_IntraWGOverlap);
static constexpr bool MmaPV_is_RS = std::get<2>(kBlockMN_RS_IntraWGOverlap);
static constexpr bool IntraWGOverlap = std::get<3>(kBlockMN_RS_IntraWGOverlap);
static constexpr int kStages = 2;
using TileShape_MNK = cute::Shape<Int<kBlockM>, Int<kBlockN>, Int<kHeadDim>>;
using TileShape_MNK_PV = cute::Shape<Int<kBlockM>, Int<kHeadDimV>, Int<kBlockN>>;
using ClusterShape = cute::Shape<Int<ClusterM>, _1, _1>;
using CollectiveMainloop = flash::CollectiveMainloopFwdSm90<kStages, ClusterShape, TileShape_MNK, kHeadDimV, Element, float, cutlass::arch::Sm90, Is_causal, Is_local, Has_softcap, Varlen, PagedKVNonTMA, AppendKV, HasQv, MmaPV_is_RS, IntraWGOverlap, PackGQA, Split, V_colmajor>;
using CollectiveEpilogue = flash::CollectiveEpilogueFwd<TileShape_MNK_PV, ClusterShape, ElementOut, ArchTag, CollectiveMainloop::NumMmaThreads, Varlen, PackGQA, Split, FP8_TransposeV>;
static_assert(SingleTile, "FA3_ONLY_SINGLE: the persistent tile schedulers are not vendored");
using Scheduler = flash::SingleTileScheduler<Varlen, Split, PackGQA, kBlockM>;
using AttnKernel = flash::enable_sm90<flash::FlashAttnFwdSm90<CollectiveMainloop, CollectiveEpilogue, Scheduler>>;
bool const is_varlen_q = params.cu_seqlens_q;
bool const is_varlen_k = params.cu_seqlens_k;
bool const is_varlen_k_new = params.cu_seqlens_knew;
int seqlen_q = !is_varlen_q ? params.seqlen_q : params.total_q;
int batch_q = !is_varlen_q ? params.b : 1;
int batch_k = !is_varlen_k ? (params.kv_batch_idx ? params.b_k : params.b) : 1;
typename CollectiveMainloop::StrideV v_strides =
cute::conditional_return<!V_colmajor>(
make_stride(params.v_row_stride, _1{}, params.v_head_stride, !is_varlen_k ? params.v_batch_stride : 0),
make_stride(_1{}, params.v_dim_stride, params.v_head_stride, !is_varlen_k ? params.v_batch_stride : 0));
typename CollectiveMainloop::Arguments mainloop_args {
static_cast<Element const*>(params.q_ptr),
{seqlen_q, params.d, params.h, batch_q},
{params.q_row_stride, _1{}, params.q_head_stride, !is_varlen_q ? params.q_batch_stride : 0},
static_cast<Element*>(params.k_ptr),
{!params.page_table ? (!is_varlen_k ? params.seqlen_k : params.total_k) : params.page_size,
params.d, params.h_k, !params.page_table ? batch_k : params.num_pages},
{params.k_row_stride, _1{}, params.k_head_stride, !is_varlen_k ? params.k_batch_stride : 0},
static_cast<Element*>(params.v_ptr),
params.dv,
v_strides,
static_cast<Element const*>(params.knew_ptr),
{!is_varlen_k_new ? params.seqlen_knew : params.total_knew, params.d, params.h_k, !is_varlen_k_new ? params.b : 1},
{params.knew_row_stride, _1{}, params.knew_head_stride, !is_varlen_k_new ? params.knew_batch_stride : 0},
static_cast<Element const*>(params.vnew_ptr),
{params.vnew_row_stride, _1{}, params.vnew_head_stride, !is_varlen_k_new ? params.vnew_batch_stride : 0},
static_cast<Element const*>(params.qv_ptr),
{params.qv_row_stride, _1{}, params.qv_head_stride, !is_varlen_q ? params.qv_batch_stride : 0},
static_cast<Element const*>(params.rotary_cos_ptr),
{params.seqlen_k, params.rotary_dim / 2},
{params.rotary_dim / 2, _1{}},
static_cast<Element const*>(params.rotary_sin_ptr),
{params.rotary_dim / 2, _1{}},
params.is_rotary_interleaved,
params.page_table,
{params.kv_batch_idx ? params.b_k : params.b, !params.page_table ? 0 : params.seqlen_k / params.page_size},
{params.page_table_batch_stride, _1{}},
params.scale_softmax,
params.q_descale_ptr, params.k_descale_ptr, params.v_descale_ptr,
{params.q_descale_batch_stride, params.q_descale_head_stride},
{params.k_descale_batch_stride, params.k_descale_head_stride},
{params.v_descale_batch_stride, params.v_descale_head_stride},
params.window_size_left, params.window_size_right, params.attention_chunk,
params.softcap,
params.num_splits,
params.kv_batch_idx,
params.cu_seqlens_q, params.cu_seqlens_k, params.cu_seqlens_knew,
params.seqused_q, params.seqused_k,
params.leftpad_k, params.seqlens_rotary,
params.nomath
};
typename CollectiveEpilogue::Arguments epilogue_args {
static_cast<ElementOut*>(params.o_ptr),
{seqlen_q, params.dv, params.h, batch_q, params.num_splits},
{params.o_row_stride, _1{}, params.o_head_stride, !is_varlen_q ? params.o_batch_stride : 0, 0},
static_cast<float*>(params.oaccum_ptr),
{params.oaccum_row_stride, _1{}, params.oaccum_head_stride, !is_varlen_q ? params.oaccum_batch_stride : 0, params.oaccum_split_stride},
static_cast<float*>(params.softmax_lse_ptr),
{_1{}, seqlen_q, !is_varlen_q ? params.h * seqlen_q : 0, 0},
static_cast<float*>(params.softmax_lseaccum_ptr),
{_1{}, params.lseaccum_head_stride, !is_varlen_q ? params.lseaccum_batch_stride : 0, params.lseaccum_split_stride},
params.h_k,
params.cu_seqlens_q, params.seqused_q
};
int qhead_per_khead = !PackGQA ? 1 : cutlass::ceil_div(params.h, params.h_k);
int num_blocks_m = cutlass::ceil_div(params.seqlen_q * qhead_per_khead, get<0>(TileShape_MNK{}));
num_blocks_m = cutlass::round_up(num_blocks_m, size<0>(ClusterShape{}));
typename flash::TileSchedulerArguments scheduler_args {
num_blocks_m, !PackGQA ? params.h : params.h_k, params.b, params.num_splits,
params.h / params.h_k,
params.seqlen_q,
params.seqlen_k, params.d, params.dv, sizeof(Element),
params.tile_count_semaphore, params.cu_seqlens_q, params.seqused_q,
params.num_splits_dynamic_ptr,
params.num_m_blocks_ptr,
params.varlen_batch_idx_ptr,
params.num_nheads_in_l2_ptr
};
int device;
CHECK_CUDA(cudaGetDevice(&device));
typename AttnKernel::Params kernel_params = AttnKernel::to_underlying_arguments({
mainloop_args, epilogue_args, {device, params.num_sm}, scheduler_args
});
dim3 grid_dims = AttnKernel::get_grid_shape(kernel_params);
dim3 block_dims = AttnKernel::get_block_shape();
int smem_size = AttnKernel::SharedStorageSize;
if constexpr (size(ClusterShape{}) > 1) {
void const* kernel = (void const*) cutlass::device_kernel<AttnKernel>;
if (smem_size >= 48 * 1024) {
CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
}
dim3 cluster_dims(size<0>(ClusterShape{}), size<1>(ClusterShape{}), size<2>(ClusterShape{}));
cutlass::ClusterLaunchParams launch_params{grid_dims, block_dims, cluster_dims, smem_size, stream};
CHECK_CUTLASS(cutlass::launch_kernel_on_cluster(launch_params, kernel, kernel_params));
} else {
if constexpr (SingleTile) {
if (params.carveout) {
CHECK_CUDA(cudaFuncSetAttribute(cutlass::device_kernel<AttnKernel>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
CHECK_CUDA(cudaFuncSetAttribute(fa3_device_kernel_r160<AttnKernel>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
}
if (params.reg160) {
auto k160 = fa3_device_kernel_r160<AttnKernel>;
if (smem_size >= 48 * 1024) {
CHECK_CUDA(cudaFuncSetAttribute(k160, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
}
cudaLaunchConfig_t config;
cudaLaunchAttribute attrs[1];
config.gridDim = grid_dims; config.blockDim = block_dims; config.dynamicSmemBytes = smem_size; config.stream = stream;
config.attrs = attrs;
attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attrs[0].val.programmaticStreamSerializationAllowed = 1;
config.numAttrs = 1;
CHECK_CUDA(cudaLaunchKernelEx(&config, k160, kernel_params));
return;
}
}
auto kernel = cutlass::device_kernel<AttnKernel>;
if (smem_size >= 48 * 1024) {
CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
}
CHECK_CUTLASS(cutlass::kernel_launch<AttnKernel>(grid_dims, block_dims, smem_size, stream, kernel_params,
Arch >= 90 && Varlen && ((SingleTile && params.single_pdl) || (!SingleTile && !params.skip_scheduler_metadata_computation && params.prepare_varlen_pdl))  ));
}
}
template<int Arch, typename T, int kHeadDim, int kHeadDimV, bool Split, bool PagedKVNonTMA, bool Has_softcap, bool PackGQA>
void run_mha_fwd_(Flash_fwd_params &params, cudaStream_t stream) {
static_assert(sizeof(T) == 2 || sizeof(T) == 1, "Only 16bit and 8bit are supported");
static constexpr bool Is_FP8 = cute::is_same_v<T, cutlass::float_e4m3_t> || cute::is_same_v<T, cutlass::float_e5m2_t>;
using T_out = std::conditional_t<!Is_FP8, T, cutlass::bfloat16_t>;
CAUSAL_LOCAL_SWITCH(params.is_causal, params.is_local, Is_causal, Is_local, [&] {
VCOLMAJOR_SWITCH(params.v_dim_stride != 1, V_colmajor_, [&] {
static constexpr bool V_colmajor = V_colmajor_ && sizeof(T) == 1;
VARLEN_SWITCH(params.cu_seqlens_q || params.cu_seqlens_k || params.seqused_q || params.seqused_k || params.leftpad_k, Varlen, [&] {
static constexpr int kBlockM = Arch >= 90 ? std::get<0>(tile_size_fwd_sm90(kHeadDim, kHeadDimV, Is_causal, Is_local, sizeof(T)  , V_colmajor, PagedKVNonTMA, Has_softcap)) : 128;
static constexpr bool Enable_cluster = Arch == 90 && (sizeof(T) == 2 ? (kHeadDim >= 128) : (kHeadDim == 192)) && !Is_causal && !Is_local && !Split && !PagedKVNonTMA && !Varlen;
BOOL_SWITCH(params.qv_ptr, HasQV_, [&] {
static constexpr bool HasQv = HasQV_ && Arch == 90 && !Is_FP8 && kHeadDim == 64 && kHeadDimV >= 256;
APPENDKV_SWITCH(params.knew_ptr, AppendKV, [&] {
CLUSTER_SWITCH(cutlass::ceil_div(params.seqlen_q * (!PackGQA ? 1 : params.h / params.h_k), kBlockM) % 2 == 0, Use_cluster, [&] {
static constexpr int ClusterM = Enable_cluster && Use_cluster ? 2 : 1;
run_flash_fwd<Arch, kHeadDim, kHeadDimV, ClusterM, T, T_out, Is_causal, Is_local, Has_softcap, Varlen, PagedKVNonTMA, AppendKV && Varlen, HasQv, PackGQA, Split, V_colmajor, true>(params, stream);
});
});
});
});
});
});
}
''',
    'mainloop_fwd_sm90_tma_gmma_ws.hpp': r'''/******************************************************************************
* Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
******************************************************************************/
#pragma once
#include <cutlass/cutlass.h>
#include <cutlass/array.h>
#include <cutlass/numeric_types.h>
#include <cutlass/numeric_conversion.h>
#include "cutlass/pipeline/pipeline.hpp"
#include "cute/tensor.hpp"
#include "cutlass/gemm/collective/builders/sm90_common.inl"
#include "named_barrier.hpp"
#include "seqlen.h"
#include "block.h"
#include "mask.h"
#include "pack_gqa.h"
#include "paged_kv.h"
#include "rotary.h"
#include "utils.h"
#include "sm90_pipeline_no_cluster.hpp"
namespace flash {
using namespace cute;
template <int Stages, class ClusterShape_, class TileShape_MNK_, int kHeadDimV, class Element_, class ElementAccum_, class ArchTag_,
bool Is_causal_, bool Is_local_, bool Has_softcap_, bool Varlen_, bool PagedKVNonTMA_, bool AppendKV_, bool HasQv_,
bool MmaPV_is_RS, bool IntraWGOverlap, bool PackGQA_, bool Split_, bool V_colmajor_>
struct CollectiveMainloopFwdSm90 {
static constexpr int kStages = Stages;
using ClusterShape = ClusterShape_;
using TileShape_MNK = TileShape_MNK_;
using TileShape_MNK_PV = Shape<decltype(get<0>(TileShape_MNK{})), Int<kHeadDimV>, decltype(get<1>(TileShape_MNK{}))>;
using TileShape_MNK_QV = Shape<decltype(get<0>(TileShape_MNK{})), decltype(get<1>(TileShape_MNK{})), Int<kHeadDimV>>;
using Element = Element_;
using ElementAccum = ElementAccum_;
using ArchTag = ArchTag_;
static constexpr bool Is_FP8 = cute::is_same_v<Element, cutlass::float_e4m3_t> || cute::is_same_v<Element, cutlass::float_e5m2_t>;;
static constexpr bool Is_causal = Is_causal_;
static constexpr bool Is_local = Is_local_;
static constexpr bool Has_softcap = Has_softcap_;
static constexpr bool Varlen = Varlen_;
static constexpr bool PagedKVNonTMA = PagedKVNonTMA_;
static constexpr bool AppendKV = AppendKV_;
static constexpr bool HasQv = HasQv_;
static constexpr bool PackGQA = PackGQA_;
static constexpr bool Split = Split_;
static constexpr bool V_colmajor = V_colmajor_;
static constexpr bool Transpose_V = Is_FP8 && !V_colmajor;
static constexpr bool Use_TMA_Q = !PackGQA;
static constexpr bool Use_TMA_KV = !PagedKVNonTMA;
static_assert(Use_TMA_KV || CUTE_STATIC_V(size(ClusterShape{})) == 1, "If not using TMA for KV, ClusterShape must be 1");
static_assert(Use_TMA_KV || !V_colmajor, "If not using TMA for KV, V_colmajor is not supported");
static constexpr bool SameHeadDim = get<2>(TileShape_MNK{}) == kHeadDimV;
static constexpr bool LargeHeadDimV = kHeadDimV > 256;
static_assert(ArchTag::kMinComputeCapability >= 90);
static constexpr cute::GMMA::Major MmaMajorV = !Is_FP8 && !V_colmajor ? GMMA::Major::MN : GMMA::Major::K;
static constexpr cute::GMMA::Major TmaMajorV = !V_colmajor ? GMMA::Major::MN : GMMA::Major::K;
static constexpr int kBlockM = get<0>(TileShape_MNK{});
static constexpr int kBlockN = get<1>(TileShape_MNK{});
static constexpr int kHeadDim = get<2>(TileShape_MNK{});
using SeqlenInfo_t = flash::SeqlenInfoQKNewK<Varlen, AppendKV>;
using BlockMN_t = flash::BlockMN<SeqlenInfo_t, kBlockM, kBlockN, Is_causal, Is_local, PackGQA, Split>;
static_assert(!LargeHeadDimV || kHeadDimV % 256 == 0);
static_assert(!LargeHeadDimV || kBlockM <= 64, "kBlockM must be 64 or less for large Headdim_V");
static_assert(!LargeHeadDimV || !MmaPV_is_RS, "MmaPV must be SS for large Headdim_V");
static constexpr bool MmaQK_is_RS = false;
static_assert(!(!MmaPV_is_RS && Is_FP8), "MmaPV must be RS if FP8");
static_assert(!(!MmaPV_is_RS && Transpose_V), "MmaPV must be RS if Transpose_V");
static constexpr bool MmaPV_use_RS_WG1 = !MmaPV_is_RS && kHeadDim == 64 && kHeadDimV == 512;
using AtomLayoutQK = Layout<Shape<Int<kBlockM / 64>, _1, _1>>;
using TiledMmaQK = decltype(cute::make_tiled_mma(
std::conditional_t<
!MmaQK_is_RS,
decltype(cute::GMMA::ss_op_selector<Element, Element, ElementAccum, TileShape_MNK>()),
decltype(cute::GMMA::rs_op_selector<Element, Element, ElementAccum, TileShape_MNK>())
>{},
AtomLayoutQK{}));
using AtomLayoutPV = std::conditional_t<
!LargeHeadDimV,
AtomLayoutQK,
Layout<Shape<_1, Int<kHeadDimV / 256>, _1>>
>;
using TiledMmaPV = decltype(cute::make_tiled_mma(
std::conditional_t<
!MmaPV_is_RS,
decltype(cute::GMMA::ss_op_selector<Element, Element, ElementAccum,
TileShape_MNK_PV, GMMA::Major::K, MmaMajorV>()),
decltype(cute::GMMA::rs_op_selector<Element, Element, ElementAccum,
TileShape_MNK_PV, GMMA::Major::K, MmaMajorV>())
>{},
AtomLayoutPV{}));
using TiledMmaQV = decltype(cute::make_tiled_mma(
cute::GMMA::ss_op_selector<Element, Element, ElementAccum, TileShape_MNK_QV>(),
AtomLayoutQK{}));
using TiledMmaPV_RS = decltype(cute::make_tiled_mma(
cute::GMMA::rs_op_selector<Element, Element, ElementAccum, TileShape_MNK_PV, GMMA::Major::K, MmaMajorV>(),
AtomLayoutPV{}));
static constexpr int NumMmaThreadsQK = size(TiledMmaQK{});
static constexpr int NumMmaThreads = size(TiledMmaPV{});
static constexpr int NumProducerThreads = !Transpose_V && Use_TMA_KV && Use_TMA_Q ? cutlass::NumThreadsPerWarp : cutlass::NumThreadsPerWarpGroup;
static_assert(NumMmaThreadsQK % cutlass::NumThreadsPerWarpGroup == 0);
static_assert(NumMmaThreads % cutlass::NumThreadsPerWarpGroup == 0);
static constexpr int NumMmaWarpGroups = NumMmaThreads / cutlass::NumThreadsPerWarpGroup;
static_assert(NumMmaWarpGroups == 1 || NumMmaWarpGroups == 2 || NumMmaWarpGroups == 3);
using SmemLayoutAtomQ = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, Element,
decltype(cute::get<0>(TileShape_MNK{})), decltype(cute::get<2>(TileShape_MNK{}))>());
using SmemLayoutQ = decltype(tile_to_shape(SmemLayoutAtomQ{}, select<0, 2>(TileShape_MNK{})));
using SmemLayoutAtomK = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, Element,
decltype(cute::get<1>(TileShape_MNK{})), decltype(cute::get<2>(TileShape_MNK{}))>());
using SmemLayoutK = decltype(tile_to_shape(
SmemLayoutAtomK{},
make_shape(shape<1>(TileShape_MNK{}), shape<2>(TileShape_MNK{}), Int<kStages>{})));
using SmemLayoutAtomVt = decltype(cutlass::gemm::collective::detail::ss_smem_selector<TmaMajorV, Element,
Int<kHeadDimV>, decltype(cute::get<2>(TileShape_MNK_PV{}))>());
using SmemLayoutVt = decltype(tile_to_shape(
SmemLayoutAtomVt{},
make_shape(Int<kHeadDimV>{}, shape<2>(TileShape_MNK_PV{}), Int<kStages>{}),
std::conditional_t<TmaMajorV == GMMA::Major::K, cute::Step<_1, _2, _3>, cute::Step<_2, _1, _3>>{}));
using SmemLayoutAtomVtMma = decltype(cutlass::gemm::collective::detail::ss_smem_selector<MmaMajorV, Element,
Int<kHeadDimV>, decltype(cute::get<2>(TileShape_MNK_PV{}))>());
using SmemLayoutVtMma = decltype(tile_to_shape(
SmemLayoutAtomVtMma{},
make_shape(Int<kHeadDimV>{}, shape<2>(TileShape_MNK_PV{}), Int<kStages>{}),
std::conditional_t<MmaMajorV == GMMA::Major::K, cute::Step<_1, _2, _3>, cute::Step<_2, _1, _3>>{}));
using SmemLayoutAtomQv = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, Element,
decltype(cute::get<0>(TileShape_MNK_QV{})), decltype(cute::get<2>(TileShape_MNK_QV{}))>());
using SmemLayoutQv = decltype(tile_to_shape(SmemLayoutAtomQv{}, select<0, 2>(TileShape_MNK_QV{})));
using SmemLayoutAtomVMmaQV = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, Element,
decltype(cute::get<1>(TileShape_MNK_QV{})), decltype(cute::get<2>(TileShape_MNK_QV{}))>());
using SmemLayoutVMmaQV = decltype(tile_to_shape(
SmemLayoutAtomVMmaQV{},
make_shape(shape<1>(TileShape_MNK_QV{}), Int<kHeadDimV>{}, Int<kStages>{})));
static_assert(CUTE_STATIC_V(size(SmemLayoutVMmaQV{})) == size(SmemLayoutVtMma{}));
using SmemLayoutAtomVCpAsync = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, Element,
decltype(cute::get<1>(TileShape_MNK{})), Int<kHeadDimV>>());
using SmemLayoutVCpAsync = decltype(tile_to_shape(
SmemLayoutAtomVCpAsync{},
make_shape(shape<1>(TileShape_MNK{}), Int<kHeadDimV>{}, Int<kStages>{})));
using SmemLayoutAtomP = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, Element,
decltype(cute::get<0>(TileShape_MNK{})), decltype(cute::get<1>(TileShape_MNK{}))>());
using SmemLayoutP = decltype(tile_to_shape(SmemLayoutAtomP{}, select<0, 1>(TileShape_MNK{})));
using SmemLayoutScale = cute::Layout<cute::Shape<Int<kBlockM>, Int<kStages>>>;
using SmemCopyAtomP = Copy_Atom<cute::SM90_U32x4_STSM_N, Element>;
static_assert(!Transpose_V || (kHeadDimV % 32 == 0 && kBlockN % 32 == 0));
static constexpr bool kHeadDimV_multiple_64 = kHeadDimV % 64 == 0;
static_assert(!Transpose_V || (kHeadDimV_multiple_64 || kBlockN % 64 == 0));
using LDSM_thread_shape  = std::conditional_t<kHeadDimV_multiple_64, Shape<_32, _4, _1, _1>, Shape<_16, _4, _1, _2>>;
using LDSM_thread_stride = std::conditional_t<kHeadDimV_multiple_64, Stride<_4, _1, _0, _0>, Stride<_4, _1, _0, _64>>;
using LDSM_value_shape = Shape<_2, _2, _1, _4>;
using LDSM_value_stride = Stride<_1, _2, _16, _4>;
using LDSM_divide_shape = std::conditional_t<kHeadDimV_multiple_64, Shape<_64, _8>, Shape<_32, _8>>;
using S2RTiledCopyVt = decltype(make_tiled_copy(
Copy_Atom<SM75_U16x8_LDSM_T, Element>{}, Layout<LDSM_thread_shape, LDSM_thread_stride>{},
Layout<LDSM_value_shape, LDSM_value_stride>{}));
using STSM_thread_shape  = std::conditional_t<kHeadDimV_multiple_64, Shape<_8, _4, _4, _1>, Shape<_8, _4, _2, _2>>;
using STSM_thread_stride = std::conditional_t<kHeadDimV_multiple_64, Stride<_4, _1, _32, _0>, Stride<_4, _1, _32, _64>>;
using STSM_value_shape = Shape<_1, _4, _2, _2>;
using STSM_value_stride = Stride<_0, _1, _4, _8>;
using STSM_divide_shape = Shape<_8, _16>;
using R2STiledCopyV = decltype(make_tiled_copy(
Copy_Atom<SM90_U32x4_STSM_N, Element>{}, Layout<STSM_thread_shape, STSM_thread_stride>{},
Layout<STSM_value_shape, STSM_value_stride>{}));
using GmemTiledCopyQ = cute::SM90_TMA_LOAD;
using GmemTiledCopyKV = decltype(cutlass::gemm::collective::detail::sm90_cluster_shape_to_tma_atom(shape<0>(ClusterShape{})));
static constexpr int kHeadDimGCD = cute::gcd(kHeadDim, kHeadDimV);
static constexpr int kGmemElemsPerLoad = sizeof(cute::uint128_t) / sizeof(Element);
static_assert(kHeadDimGCD % kGmemElemsPerLoad == 0, "Headdim and HeaddimV must be a multiple of kGmemElemsPerLoad");
static constexpr int kBytePerHalfRow = kHeadDimGCD / 2 * sizeof(Element);
static constexpr int kBlockKGmem = (kBytePerHalfRow % 128 == 0 ? 128 : (kBytePerHalfRow % 64 == 0 ? 64 : 32)) / sizeof(Element);
static constexpr int kGmemThreadsPerRow = kBlockKGmem / kGmemElemsPerLoad;
static_assert(NumMmaThreads % kGmemThreadsPerRow == 0, "NumMmaThreads must be a multiple of kGmemThreadsPerRow");
static_assert(cutlass::NumThreadsPerWarp % kGmemThreadsPerRow == 0, "kGmemThreadsPerRow must divide NumThreadsPerWarp");
using GmemLayoutAtom = Layout<Shape <Int<NumMmaThreads / kGmemThreadsPerRow>, Int<kGmemThreadsPerRow>>,
Stride<Int<kGmemThreadsPerRow>, _1>>;
static_assert(!AppendKV || kBlockM % CUTE_STATIC_V(shape<0>(GmemLayoutAtom{})) == 0, "kBlockM must be a multiple of NumMmaThreads / kGmemThreadsPerRow");
using GmemTiledCopyAppendKV = decltype(
make_tiled_copy(Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element>{},
GmemLayoutAtom{},
Layout<Shape<_1, Int<kGmemElemsPerLoad>>>{}));
using ShapeQKV = cute::Shape<int32_t, int32_t, int32_t, int32_t>;
using StrideQK = cute::Stride<int64_t, _1, int64_t, int64_t>;
using StrideV = std::conditional_t<!V_colmajor, StrideQK, cute::Stride<_1, int64_t, int64_t, int64_t>>;
using ShapeQPacked = std::conditional_t<!PackGQA, ShapeQKV, cute::Shape<cute::Shape<int32_t, int32_t>, int32_t, int32_t, int32_t>>;
using StrideQPacked = std::conditional_t<!PackGQA, StrideQK, cute::Stride<cute::Stride<int64_t, int64_t>, _1, int64_t, int64_t>>;
using ShapePageTable = cute::Shape<int32_t, int32_t>;
using StridePageTable = cute::Stride<int64_t, _1>;
using ShapeRotary = cute::Shape<int32_t, int32_t>;
using StrideRotary = cute::Stride<int64_t, _1>;
using StrideDescale = cute::Stride<int64_t, int64_t>;
using TMA_Q = decltype(make_tma_copy_A_sm90(
GmemTiledCopyQ{},
make_tensor(make_gmem_ptr(static_cast<Element const*>(nullptr)), ShapeQKV{}, StrideQK{}),
SmemLayoutQ{},
TileShape_MNK{},
ClusterShape{}));
using TMA_K = decltype(make_tma_copy_B_sm90(
GmemTiledCopyKV{},
make_tensor(make_gmem_ptr(static_cast<Element const*>(nullptr)), ShapeQKV{}, StrideQK{}),
take<0, 2>(SmemLayoutK{}),
TileShape_MNK{},
ClusterShape{}));
using TMA_V = decltype(make_tma_copy(
GmemTiledCopyKV{},
make_tensor(make_gmem_ptr(static_cast<Element const*>(nullptr)), ShapeQKV{}, select<1, 0, 2, 3>(StrideV{})),
take<0, 2>(SmemLayoutVt{}),
select<1, 2>(TileShape_MNK_PV{}),
size<0>(ClusterShape{})));
using TMA_Qv_ = decltype(make_tma_copy_A_sm90(
GmemTiledCopyQ{},
make_tensor(make_gmem_ptr(static_cast<Element const*>(nullptr)), ShapeQKV{}, StrideQK{}),
SmemLayoutQv{},
TileShape_MNK_QV{},
ClusterShape{}));
using TMA_Qv = std::conditional_t<HasQv, TMA_Qv_, std::nullptr_t>;
static constexpr uint32_t TmaTransactionBytesQ = static_cast<uint32_t>(size(SmemLayoutQ{}) * cutlass::sizeof_bits_v<Element> / 8);
static constexpr uint32_t TmaTransactionBytesK = static_cast<uint32_t>(size(take<0, 2>(SmemLayoutK{})) * cutlass::sizeof_bits_v<Element> / 8);
static constexpr uint32_t TmaTransactionBytesV = static_cast<uint32_t>(size(take<0, 2>(SmemLayoutVt{})) * cutlass::sizeof_bits_v<Element> / 8);
static constexpr uint32_t TmaTransactionBytesQv = static_cast<uint32_t>(size(SmemLayoutQv{}) * cutlass::sizeof_bits_v<Element> / 8);
using PipelineTmaAsync = std::conditional_t<CUTE_STATIC_V(size(ClusterShape{})) == 1, typename cutlass::PipelineTmaAsyncNoCluster<kStages>, typename cutlass::PipelineTmaAsync<kStages>>;
using MainloopPipelineK = std::conditional_t<Use_TMA_KV, PipelineTmaAsync, typename cutlass::PipelineAsync<kStages>>;
using MainloopPipelineV = std::conditional_t<!Transpose_V && Use_TMA_KV, PipelineTmaAsync, typename cutlass::PipelineAsync<kStages>>;
using MainloopPipelineVt = std::conditional_t<Use_TMA_KV, PipelineTmaAsync, typename cutlass::PipelineAsync<kStages>>;
using MainloopPipelineKVNew = PipelineTmaAsync;
using PipelineState = cutlass::PipelineState<kStages>;
static constexpr size_t SmemAlignmentQ = Use_TMA_Q && !MmaQK_is_RS ? 128 : cutlass::detail::alignment_for_swizzle(SmemLayoutQ{});
static constexpr size_t SmemAlignmentK = Use_TMA_KV && !AppendKV ? 128 : cutlass::detail::alignment_for_swizzle(SmemLayoutK{});
static constexpr size_t SmemAlignmentVtNoTranspose = cutlass::detail::alignment_for_swizzle(SmemLayoutVt{});
static constexpr size_t SmemAlignmentQv = Use_TMA_Q ? 128 : cutlass::detail::alignment_for_swizzle(SmemLayoutQv{});
static_assert(SmemAlignmentQ >= 128 and SmemAlignmentK >= 128 && SmemAlignmentVtNoTranspose >= 128, "Require at least 128B alignment");
static constexpr size_t SmemAlignmentP = cutlass::detail::alignment_for_swizzle(SmemLayoutP{});
static_assert(SmemAlignmentP >= 128, "Require at least 128B alignment");
using SmemP_t = std::conditional_t<MmaPV_is_RS, cute::array<Element, 0>, cute::array_aligned<Element, cute::cosize_v<SmemLayoutP>, SmemAlignmentP>>;
using SmemScale_t = std::conditional_t<!LargeHeadDimV, cute::array<float, 0>, cute::array_aligned<float, cute::cosize_v<SmemLayoutScale>, 128>>;
using SmemQv_t = std::conditional_t<!HasQv, cute::array<Element, 0>, cute::array_aligned<Element, cute::cosize_v<SmemLayoutQv>, SmemAlignmentQv>>;
struct TensorStorageWithoutPNoTranspose : cute::aligned_struct<cute::max(SmemAlignmentQ, SmemAlignmentK, SmemAlignmentVtNoTranspose), _0> {
cute::array_aligned<Element, cute::cosize_v<SmemLayoutVt>, SmemAlignmentVtNoTranspose> smem_v;
cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>, SmemAlignmentQ> smem_q;
cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>, SmemAlignmentK> smem_k;
SmemQv_t smem_qv;
};
struct TensorStorageWithPNoTranspose : cute::aligned_struct<cute::max(SmemAlignmentQ, SmemAlignmentK, SmemAlignmentVtNoTranspose, SmemAlignmentP), _0> {
cute::array_aligned<Element, cute::cosize_v<SmemLayoutVt>, SmemAlignmentVtNoTranspose> smem_v;
cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>, SmemAlignmentQ> smem_q;
cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>, SmemAlignmentK> smem_k;
SmemQv_t smem_qv;
SmemP_t smem_p;
};
struct TensorStorageWithPScaleNoTranspose : cute::aligned_struct<cute::max(SmemAlignmentQ, SmemAlignmentK, SmemAlignmentVtNoTranspose, SmemAlignmentP), _0> {
cute::array_aligned<Element, cute::cosize_v<SmemLayoutVt>, SmemAlignmentVtNoTranspose> smem_v;
cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>, SmemAlignmentQ> smem_q;
cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>, SmemAlignmentK> smem_k;
SmemQv_t smem_qv;
SmemP_t smem_p;
SmemScale_t smem_scale;
};
using TensorStorageNoTranspose = std::conditional_t<
MmaPV_is_RS,
TensorStorageWithoutPNoTranspose,
std::conditional_t<!LargeHeadDimV, TensorStorageWithPNoTranspose, TensorStorageWithPScaleNoTranspose>
>;
static constexpr size_t SmemAlignmentVt = cutlass::detail::alignment_for_swizzle(SmemLayoutVt{});
static constexpr size_t SmemAlignmentV = cutlass::detail::alignment_for_swizzle(SmemLayoutVtMma{});
static_assert(SmemAlignmentVt >= 128 and SmemAlignmentV >= 128, "Require at least 128B alignment");
struct TensorStorageTransposeV : cute::aligned_struct<cute::max(SmemAlignmentQ, SmemAlignmentK, SmemAlignmentV), _0> {
cute::array_aligned<Element, cute::cosize_v<SmemLayoutVtMma>, SmemAlignmentV> smem_v;
cute::array_aligned<Element, cute::cosize_v<SmemLayoutVt>, SmemAlignmentVt> smem_vt;
cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>, SmemAlignmentQ> smem_q;
cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>, SmemAlignmentK> smem_k;
SmemQv_t smem_qv;
SmemScale_t smem_scale;
};
using TensorStorage = std::conditional_t<!Transpose_V, TensorStorageNoTranspose, TensorStorageTransposeV>;
static constexpr bool UseSchedulerBarrier = (IntraWGOverlap
? (NumMmaWarpGroups >= 2) && (!Is_FP8 ? kHeadDim <= 128 : kHeadDim >= 128)
: NumMmaWarpGroups == 2)
&& !LargeHeadDimV;
static constexpr bool RescaleOBeforeGemm = kHeadDim > 128 && (!Is_FP8 || V_colmajor) && IntraWGOverlap;
struct Arguments {
Element const* const ptr_Q;
ShapeQKV const shape_Q;
StrideQK const stride_Q;
Element* const ptr_K;
ShapeQKV const shape_K;
StrideQK const stride_K;
Element* const ptr_V;
int32_t const headdim_v;
StrideV const stride_V;
Element const* const ptr_K_new;
ShapeQKV const shape_K_new;
StrideQK const stride_K_new;
Element const* const ptr_V_new;
StrideV const stride_V_new;
Element const* const ptr_Qv;
StrideQK const stride_Qv;
Element const* const ptr_rotary_cos;
ShapeRotary const shape_rotary;
StrideRotary const stride_rotary_cos;
Element const* const ptr_rotary_sin;
StrideRotary const stride_rotary_sin;
bool const is_rotary_interleaved;
int const* const ptr_pagetable;
ShapePageTable const shape_pagetable;
StridePageTable const stride_pagetable;
float const softmax_scale;
float const* ptr_q_descale, *ptr_k_descale, *ptr_v_descale;
StrideDescale const stride_q_descale, stride_k_descale, stride_v_descale;
int const window_size_left = -1, window_size_right = -1, attention_chunk = 0;
float const softcap_val;
int const num_splits;
int const* const kv_batch_idx = nullptr;
int const* const cu_seqlens_q = nullptr;
int const* const cu_seqlens_k = nullptr;
int const* const cu_seqlens_k_new = nullptr;
int const* const seqused_q = nullptr;
int const* const seqused_k = nullptr;
int const* const leftpad_k = nullptr;
int const* const seqlens_rotary = nullptr;
int const nomath = 0;
};
struct Params {
Element const* const ptr_Q;
ShapeQKV const shape_Q;
StrideQK const stride_Q;
ShapeQPacked const shape_Q_packed;
StrideQPacked const stride_Q_packed;
Element* const ptr_K;
ShapeQKV const shape_K;
StrideQK const stride_K;
Element* const ptr_V;
int32_t const headdim_v;
StrideV const stride_V;
Element const* const ptr_K_new;
ShapeQKV const shape_K_new;
StrideQK const stride_K_new;
Element const* const ptr_V_new;
StrideV const stride_V_new;
Element const* const ptr_Qv;
StrideV const stride_Qv;
ShapeQPacked const shape_Qv_packed;
StrideQPacked const stride_Qv_packed;
Element const* const ptr_rotary_cos;
ShapeRotary const shape_rotary;
StrideRotary const stride_rotary_cos;
Element const* const ptr_rotary_sin;
StrideRotary const stride_rotary_sin;
bool const is_rotary_interleaved;
int const* const ptr_pagetable;
ShapePageTable const shape_pagetable;
StridePageTable const stride_pagetable;
cutlass::FastDivmod page_size_divmod;
cutlass::FastDivmod blockN_per_page_size_divmod;
cutlass::FastDivmod qhead_per_khead_divmod;
TMA_Q tma_load_Q;
TMA_K tma_load_K;
TMA_V tma_load_V;
TMA_K tma_load_K_new;
TMA_V tma_load_V_new;
TMA_Qv tma_load_Qv;
float const softmax_scale_log2;
float const* ptr_q_descale, *ptr_k_descale, *ptr_v_descale;
StrideDescale const stride_q_descale, stride_k_descale, stride_v_descale;
float const softcap_val;
int const window_size_left, window_size_right;
cutlass::FastDivmod attention_chunk_divmod;
int const num_splits;
int const* const kv_batch_idx = nullptr;
int const* const cu_seqlens_q = nullptr;
int const* const cu_seqlens_k = nullptr;
int const* const cu_seqlens_k_new = nullptr;
int const* const seqused_q = nullptr;
int const* const seqused_k = nullptr;
int const* const leftpad_k = nullptr;
int const *const seqlens_rotary = nullptr;
int const nomath = 0;
};
static Params
to_underlying_arguments(Arguments const& args) {
Tensor mQ = make_tensor(make_gmem_ptr(args.ptr_Q), args.shape_Q, args.stride_Q);
TMA_Q tma_load_Q = make_tma_copy_A_sm90(
GmemTiledCopyQ{},
mQ,
SmemLayoutQ{},
TileShape_MNK{},
ClusterShape{});
Tensor mK = make_tensor(make_gmem_ptr(args.ptr_K), args.shape_K, args.stride_K);
TMA_K tma_load_K = make_tma_copy_B_sm90(
GmemTiledCopyKV{},
mK,
take<0, 2>(SmemLayoutK{}),
TileShape_MNK{},
ClusterShape{});
Tensor mV = make_tensor(make_gmem_ptr(args.ptr_V),
make_shape(args.headdim_v, get<0>(args.shape_K), get<2>(args.shape_K), get<3>(args.shape_K)),
select<1, 0, 2, 3>(args.stride_V));
TMA_V tma_load_V = make_tma_copy(
GmemTiledCopyKV{},
mV,
take<0, 2>(SmemLayoutVt{}),
select<1, 2>(TileShape_MNK_PV{}),
size<0>(ClusterShape{}));
Tensor mKnew = make_tensor(make_gmem_ptr(args.ptr_K_new), args.shape_K_new, args.stride_K_new);
TMA_K tma_load_K_new = make_tma_copy_B_sm90(
GmemTiledCopyKV{},
cute::conditional_return<AppendKV>(mKnew, mK),
take<0, 2>(SmemLayoutK{}),
TileShape_MNK{},
ClusterShape{});
Tensor mVnew = make_tensor(make_gmem_ptr(args.ptr_V_new),
make_shape(args.headdim_v, get<0>(args.shape_K_new), get<2>(args.shape_K_new), get<3>(args.shape_K_new)),
select<1, 0, 2, 3>(args.stride_V_new));
TMA_V tma_load_V_new = make_tma_copy(
GmemTiledCopyKV{},
cute::conditional_return<AppendKV>(mVnew, mV),
take<0, 2>(SmemLayoutVt{}),
select<1, 2>(TileShape_MNK_PV{}),
size<0>(ClusterShape{}));
auto shape_Qv = make_shape(get<0>(args.shape_Q), args.headdim_v, get<2>(args.shape_Q), get<3>(args.shape_Q));
Tensor mQv = make_tensor(make_gmem_ptr(args.ptr_Qv), shape_Qv, args.stride_Qv);
TMA_Qv tma_load_Qv = [&] {
if constexpr (HasQv) {
return make_tma_copy_A_sm90(
GmemTiledCopyQ{},
mQv,
SmemLayoutQv{},
TileShape_MNK_QV{},
ClusterShape{});
} else {
return nullptr;
}
}();
int const qhead_per_khead = !PackGQA ? 1 : cute::ceil_div(get<2>(args.shape_Q), get<2>(args.shape_K));
auto const shape_Q_packed = cute::conditional_return<!PackGQA>(
args.shape_Q,
make_shape(make_shape(qhead_per_khead, get<0>(args.shape_Q)), get<1>(args.shape_Q), get<2>(args.shape_K), get<3>(args.shape_Q))
);
auto const stride_Q_packed = cute::conditional_return<!PackGQA>(
args.stride_Q,
make_stride(make_stride(get<2>(args.stride_Q), get<0>(args.stride_Q)), get<1>(args.stride_Q), get<2>(args.stride_Q) * qhead_per_khead, get<3>(args.stride_Q))
);
auto const shape_Qv_packed = cute::conditional_return<!PackGQA>(
shape_Qv,
make_shape(make_shape(qhead_per_khead, get<0>(shape_Qv)), get<1>(shape_Qv), get<2>(args.shape_K), get<3>(shape_Qv))
);
auto const stride_Qv_packed = cute::conditional_return<!PackGQA>(
args.stride_Qv,
make_stride(make_stride(get<2>(args.stride_Qv), get<0>(args.stride_Qv)), get<1>(args.stride_Qv), get<2>(args.stride_Qv) * qhead_per_khead, get<3>(args.stride_Qv))
);
if (get<1>(args.shape_rotary) > 0) {
assert(args.ptr_rotary_cos != nullptr && args.ptr_rotary_sin != nullptr);
}
assert(args.num_splits >= 1);
int page_size = !args.ptr_pagetable ? 1 : get<0>(args.shape_K);
if (!PagedKVNonTMA && args.ptr_pagetable != nullptr) {
assert(page_size % kBlockN == 0);
assert(!args.leftpad_k);
}
cutlass::FastDivmod attention_chunk_divmod(args.attention_chunk >= 1 ? args.attention_chunk : 1);
attention_chunk_divmod.divisor = args.attention_chunk;
return {args.ptr_Q, args.shape_Q, args.stride_Q, shape_Q_packed, stride_Q_packed,
args.ptr_K, args.shape_K, args.stride_K, args.ptr_V, args.headdim_v, args.stride_V,
args.ptr_K_new, args.shape_K_new, args.stride_K_new, args.ptr_V_new, args.stride_V_new,
args.ptr_Qv, args.stride_Qv, shape_Qv_packed, stride_Qv_packed,
args.ptr_rotary_cos, args.shape_rotary, args.stride_rotary_cos,
args.ptr_rotary_sin, args.stride_rotary_sin, args.is_rotary_interleaved,
args.ptr_pagetable, args.shape_pagetable, args.stride_pagetable,
cutlass::FastDivmod(page_size),
cutlass::FastDivmod(!args.ptr_pagetable ? 1 : cute::ceil_div(page_size, kBlockN)),
cutlass::FastDivmod(cute::ceil_div(get<2>(args.shape_Q), get<2>(args.shape_K))),
tma_load_Q, tma_load_K, tma_load_V, tma_load_K_new, tma_load_V_new, tma_load_Qv,
!Has_softcap ? float(args.softmax_scale * M_LOG2E) : float(args.softcap_val * M_LOG2E),
args.ptr_q_descale, args.ptr_k_descale, args.ptr_v_descale,
args.stride_q_descale, args.stride_k_descale, args.stride_v_descale,
!Has_softcap ? 0.f : args.softmax_scale / args.softcap_val,
args.window_size_left, args.window_size_right, attention_chunk_divmod,
!Split ? 1 : args.num_splits,
args.kv_batch_idx,
args.cu_seqlens_q, args.cu_seqlens_k, args.cu_seqlens_k_new,
args.seqused_q, args.seqused_k, args.leftpad_k, args.seqlens_rotary, args.nomath};
}
CUTLASS_DEVICE
static void prefetch_tma_descriptors(Params const& params) {
if constexpr (Use_TMA_Q) {
cute::prefetch_tma_descriptor(params.tma_load_Q.get_tma_descriptor());
if constexpr (HasQv) {
cute::prefetch_tma_descriptor(params.tma_load_Qv.get_tma_descriptor());
}
}
if constexpr (Use_TMA_KV) {
cute::prefetch_tma_descriptor(params.tma_load_K.get_tma_descriptor());
cute::prefetch_tma_descriptor(params.tma_load_V.get_tma_descriptor());
}
if constexpr (AppendKV) {
cute::prefetch_tma_descriptor(params.tma_load_K_new.get_tma_descriptor());
cute::prefetch_tma_descriptor(params.tma_load_V_new.get_tma_descriptor());
}
}
template <typename SchedulerPrefetch, typename SharedStorage>
CUTLASS_DEVICE void
load(Params const& params,
MainloopPipelineK pipeline_k,
MainloopPipelineV pipeline_v,
MainloopPipelineVt pipeline_vt,
PipelineState& smem_pipe_write,
SharedStorage &shared_storage,
SchedulerPrefetch const& scheduler_prefetch,
SeqlenInfo_t const& seqlen_info,
cute::tuple<int32_t, int32_t, int32_t, int32_t> block_coord,
int &work_idx
) {
int const m_block = get<0>(block_coord);
int const bidh = get<1>(block_coord);
int const bidb = get<2>(block_coord);
int const split_idx = get<3>(block_coord);
auto [n_block_min, n_block_max] = BlockMN_t::get_n_block_min_max(
seqlen_info, m_block, bidb, split_idx, params.num_splits,
params.window_size_left, params.window_size_right, params.attention_chunk_divmod,
params.qhead_per_khead_divmod);
if constexpr (Is_causal || Is_local || Varlen || Split) {
if (n_block_max <= n_block_min) {
scheduler_prefetch();
return;
}
}
Tensor sQ = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_q.data()), SmemLayoutQ{});
Tensor sK = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_k.data()), SmemLayoutK{});
Tensor sK_pi = as_position_independent_swizzle_tensor(sK);
Tensor sVt = [&] {
if constexpr (!Transpose_V) {
return make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutVt{});
} else {
return cute::as_position_independent_swizzle_tensor(make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_vt.data()), SmemLayoutVt{}));
}
}();
Tensor sV = cute::as_position_independent_swizzle_tensor(make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutVtMma{}));
Tensor sVcpasync = [&] {
if constexpr (!Transpose_V) {
return cute::as_position_independent_swizzle_tensor(make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutVCpAsync{}));
} else {
return cute::as_position_independent_swizzle_tensor(make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_vt.data()), SmemLayoutVCpAsync{}));
}
}();
Tensor sQv = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_qv.data()), SmemLayoutQv{});
int const thread_idx = threadIdx.x % NumProducerThreads;
int const bidh_kv = !PackGQA ? params.qhead_per_khead_divmod.divide(bidh) : bidh;
int const bidb_kv = params.kv_batch_idx == nullptr ? bidb : params.kv_batch_idx[bidb];
uint32_t block_rank_in_cluster = cute::block_rank_in_cluster();
constexpr uint32_t cluster_shape_x = get<0>(ClusterShape());
uint2 cluster_local_block_id = {block_rank_in_cluster % cluster_shape_x, block_rank_in_cluster / cluster_shape_x};
bool const is_varlen_q = Varlen && params.cu_seqlens_q;
bool const is_varlen_k = Varlen && params.cu_seqlens_k;
Tensor mQ = params.tma_load_Q.get_tma_tensor(params.shape_Q)(_, _, bidh, !is_varlen_q ? bidb : 0);
Tensor mK_TMA = params.tma_load_K.get_tma_tensor(params.shape_K)(_, _, bidh_kv, _);
auto shape_V = make_shape(params.headdim_v, get<0>(params.shape_K), get<2>(params.shape_K), get<3>(params.shape_K));
Tensor mVt_TMA = params.tma_load_V.get_tma_tensor(shape_V)(_, _, bidh_kv, _);
Tensor gQ = local_tile(domain_offset(make_coord(seqlen_info.offset_q, _0{}), mQ), select<0, 2>(TileShape_MNK{}), make_coord(m_block, _0{}));
Tensor gK_TMA = local_tile(domain_offset(make_coord(seqlen_info.offset_k, _0{}, _0{}), mK_TMA), select<1, 2>(TileShape_MNK{}), make_coord(_, _0{}, _));
Tensor gVt_TMA = local_tile(domain_offset(make_coord(_0{}, seqlen_info.offset_k, _0{}), mVt_TMA), select<1, 2>(TileShape_MNK_PV{}), make_coord(_0{}, _, _));
auto block_tma_Q = params.tma_load_Q.get_slice(_0{});
Tensor tQgQ = group_modes<0, 3>(block_tma_Q.partition_S(gQ));
Tensor tQsQ = group_modes<0, 3>(block_tma_Q.partition_D(sQ));
if (Use_TMA_Q && thread_idx == 0) { prefetch(params.tma_load_Q, tQgQ); }
auto block_tma_K = params.tma_load_K.get_slice(cluster_local_block_id.x);
Tensor tKgK_TMA = group_modes<0, 3>(block_tma_K.partition_S(gK_TMA));
Tensor tKsK_TMA = group_modes<0, 3>(block_tma_K.partition_D(sK));
auto block_tma_V = params.tma_load_V.get_slice(cluster_local_block_id.x);
Tensor tVgVt_TMA = group_modes<0, 3>(block_tma_V.partition_S(gVt_TMA));
Tensor tVsVt_TMA = group_modes<0, 3>(block_tma_V.partition_D(sVt));
auto [tQvgQv, tQvsQv] = [&] {
if constexpr (HasQv) {
auto shape_Qv = make_shape(get<0>(params.shape_Q), params.headdim_v, get<2>(params.shape_Q), get<3>(params.shape_Q));
Tensor mQv = params.tma_load_Qv.get_tma_tensor(shape_Qv)(_, _, bidh, !is_varlen_q ? bidb : 0);
Tensor gQv = local_tile(domain_offset(make_coord(seqlen_info.offset_q, _0{}), mQv), select<0, 2>(TileShape_MNK_QV{}), make_coord(m_block, _0{}));
auto block_tma_Qv = params.tma_load_Qv.get_slice(_0{});
Tensor tQvgQv = group_modes<0, 3>(block_tma_Qv.partition_S(gQv));
Tensor tQvsQv = group_modes<0, 3>(block_tma_Qv.partition_D(sQv));
return cute::make_tuple(tQvgQv, tQvsQv);
} else {
return cute::make_tuple(nullptr, nullptr);
}
}();
int const bidb_kv_idx = !is_varlen_k && !params.ptr_pagetable ? bidb_kv : 0;
using PagedKVManager_t = PagedKVManager<get<1>(TileShape_MNK{}), get<2>(TileShape_MNK{}), get<1>(TileShape_MNK_PV{}), NumProducerThreads, Element, Transpose_V || !IntraWGOverlap  >;
PagedKVManager_t paged_kv_manager(
params.ptr_pagetable, params.shape_pagetable, params.stride_pagetable,
params.ptr_K, params.shape_K, params.stride_K,
params.ptr_V, params.headdim_v, params.stride_V,
params.page_size_divmod, params.blockN_per_page_size_divmod,
bidb_kv, bidh_kv, thread_idx, seqlen_info.seqlen_k, seqlen_info.leftpad_k, bidb_kv_idx
);
S2RTiledCopyVt s2r_tiled_copy_vt;
R2STiledCopyV r2s_tiled_copy_v;
auto s2r_thr_copy_vt = s2r_tiled_copy_vt.get_thread_slice(thread_idx);
auto r2s_thr_copy_v = r2s_tiled_copy_v.get_thread_slice(thread_idx);
Tensor tTranssVt_ = s2r_thr_copy_vt.partition_S(flat_divide(sVt, LDSM_divide_shape{}));
Tensor tTranssV_ = r2s_thr_copy_v.partition_D(flat_divide(sV, STSM_divide_shape{}));
CUTE_STATIC_ASSERT_V(rank(tTranssVt_) == rank(tTranssV_));
CUTE_STATIC_ASSERT_V(size<0>(tTranssVt_) == size<0>(tTranssV_));
CUTE_STATIC_ASSERT_V(size<1>(tTranssVt_) == size<1>(tTranssV_));
CUTE_STATIC_ASSERT_V(size<2>(tTranssVt_) == size<2>(tTranssV_));
CUTE_STATIC_ASSERT_V(size<3>(tTranssVt_) == size<3>(tTranssV_));
CUTE_STATIC_ASSERT_V(size<4>(tTranssVt_) == size<4>(tTranssV_));
static constexpr int Transpose_ILP = (size<2>(tTranssVt_) * size<3>(tTranssVt_)) % 2 == 0 ? 2 : 1;
Tensor tTranssVt = logical_divide(group_modes<1, rank(tTranssVt_) - 1>(tTranssVt_), Shape<Underscore, Int<Transpose_ILP>>{});
Tensor tTranssV = logical_divide(group_modes<1, rank(tTranssV_) - 1>(tTranssV_), Shape<Underscore, Int<Transpose_ILP>>{});
auto transpose_V = [&](int stage) {
if constexpr (Transpose_V) {
if ((params.nomath & 15) >= 2) { return; }
#pragma unroll
for (int i = 0; i < size<1, 1>(tTranssVt); ++i) {
Tensor tTransrV = make_fragment_like(tTranssV(_, make_coord(_, _0{}), _0{}));
static_assert(size<0>(tTransrV) == 16);
Tensor tTransrV_64 = recast<uint2>(tTransrV);
cute::copy(s2r_tiled_copy_vt, tTranssVt(_, make_coord(_, i), stage), tTransrV);
#pragma unroll
for (int j = 0; j < size(tTransrV_64); ++j) {
uint32_t upper = tTransrV_64[j].x;
uint32_t lower = tTransrV_64[j].y;
tTransrV_64[j].x = __byte_perm(upper, lower, 0x6420);
tTransrV_64[j].y = __byte_perm(upper, lower, 0x7531);
}
cute::copy(r2s_tiled_copy_v, tTransrV, tTranssV(_, make_coord(_, i), stage));
}
}
};
uint16_t mcast_mask_kv = 0;
if constexpr (cute::is_same_v<GmemTiledCopyKV, SM90_TMA_LOAD_MULTICAST>) {
auto block_layout = Layout<ClusterShape>{};
for (int m = 0; m < size<0>(block_layout); ++m) {
mcast_mask_kv |= (uint16_t(1) << block_layout(m, cluster_local_block_id.y, _0{}));
}
}
auto load_K = [&] (int const n_block, auto const& smem_pipe_write, auto need_seqlenk_masking_type) {
pipeline_k.producer_acquire(smem_pipe_write);
if constexpr (!PagedKVNonTMA) {
auto [n_block_idx, bidb_kv_idx] = paged_kv_manager.get_indices_for_K_TMA();
copy(params.tma_load_K.with(*pipeline_k.producer_get_barrier(smem_pipe_write), mcast_mask_kv, TMA::CacheHintSm90::EVICT_LAST),
tKgK_TMA(_, n_block_idx, bidb_kv_idx), tKsK_TMA(_, smem_pipe_write.index()));
} else {
constexpr bool Seqlenk_mask = decltype(need_seqlenk_masking_type)::value;
if ((params.nomath & 15) != 3) { paged_kv_manager.template load_K<Seqlenk_mask>(n_block, sK_pi(_, _, smem_pipe_write.index())); }
pipeline_k.producer_commit(smem_pipe_write, cutlass::arch::cpasync_barrier_arrive);
}
};
auto load_V = [&] (int const n_block, auto const& smem_pipe_write, auto need_seqlenk_masking_type) {
auto pipeline_v_load = cute::conditional_return<!Transpose_V>(pipeline_v, pipeline_vt);
pipeline_v_load.producer_acquire(smem_pipe_write);
if constexpr (!PagedKVNonTMA) {
auto [n_block_idx, bidb_kv_idx] = paged_kv_manager.get_indices_for_V_TMA();
copy(params.tma_load_V.with(*pipeline_v_load.producer_get_barrier(smem_pipe_write), mcast_mask_kv, TMA::CacheHintSm90::EVICT_LAST),
tVgVt_TMA(_, n_block_idx, bidb_kv_idx), tVsVt_TMA(_, smem_pipe_write.index()));
} else {
constexpr bool Seqlenk_mask = decltype(need_seqlenk_masking_type)::value;
if ((params.nomath & 15) != 3) { paged_kv_manager.template load_V<Seqlenk_mask>(n_block, sVcpasync(_, _, smem_pipe_write.index())); }
pipeline_v_load.producer_commit(smem_pipe_write, cutlass::arch::cpasync_barrier_arrive);
}
};
auto copy_Vt_to_V = [&] (auto const& smem_pipe_write) {
PipelineState smem_pipe_read{smem_pipe_write.index(), smem_pipe_write.phase() ^ 1, smem_pipe_write.count()};
pipeline_vt.consumer_wait(smem_pipe_read);
pipeline_v.producer_acquire(smem_pipe_write);
transpose_V(smem_pipe_write.index());
cutlass::arch::fence_view_async_shared();
pipeline_v.producer_commit(smem_pipe_write);
cutlass::arch::NamedBarrier::sync(cutlass::NumThreadsPerWarpGroup, cutlass::arch::ReservedNamedBarriers::TransposeBarrier  );
pipeline_vt.consumer_release(smem_pipe_read);
};
int n_block = n_block_max - 1;
int warp_idx_in_warpgroup = __shfl_sync(0xffffffff, (threadIdx.x / 32) % 4, 0);
static constexpr bool SingleProducerWarp = NumProducerThreads == cutlass::NumThreadsPerWarp;
bool should_load_KV = !Use_TMA_KV || ((SingleProducerWarp || warp_idx_in_warpgroup == 0) && cute::elect_one_sync());
int const ptmode = (params.nomath >> 4) & 7;
__shared__ int sPT_a87[PagedKVManager_t::kStageBlocks * PagedKVManager_t::kPageEntryPerThread * NumProducerThreads];
bool const staged = PagedKVNonTMA && ptmode == 2 && n_block_max - n_block_min <= PagedKVManager_t::kStageBlocks;
auto next_page_table = [&](int const nb) {
if constexpr (PagedKVNonTMA) {
if (ptmode == 1) { paged_kv_manager.commit_prefetch(); if (nb - 1 >= n_block_min) { paged_kv_manager.prefetch_page_table(nb - 1); } }
else if (staged) { paged_kv_manager.load_page_table_staged(nb, n_block_min, sPT_a87); }
else if (ptmode == 3) { paged_kv_manager.load_page_table_identity(nb); }
else { paged_kv_manager.template load_page_table<false  >(nb); }
}
};
if (should_load_KV) {
if constexpr (PagedKVNonTMA) {
if (staged) {
paged_kv_manager.stage_page_table(n_block_min, n_block_max - n_block_min, sPT_a87);
paged_kv_manager.load_page_table_staged(n_block, n_block_min, sPT_a87);
} else if (ptmode == 3) {
paged_kv_manager.load_page_table_identity(n_block);
} else {
paged_kv_manager.template load_page_table<true  , true  >(n_block);
if (ptmode == 1 && n_block - 1 >= n_block_min) { paged_kv_manager.prefetch_page_table(n_block - 1); }
}
} else {
paged_kv_manager.template load_page_table_TMA<true  >(n_block);
}
if constexpr (Transpose_V) { load_V(n_block, smem_pipe_write, cute::true_type{}  ); }
load_K(n_block, smem_pipe_write, cute::true_type{}  );
}
if constexpr (Use_TMA_Q) {
if (SingleProducerWarp || warp_idx_in_warpgroup == 0) {
cutlass::arch::NamedBarrier::sync(NumMmaThreadsQK + cutlass::NumThreadsPerWarp, static_cast<uint32_t>(FwdNamedBarriers::QueryEmpty)  );
}
if ((SingleProducerWarp || warp_idx_in_warpgroup == 0) && cute::elect_one_sync()) {
shared_storage.pipelines.barrier_Q.arrive_and_expect_tx(TmaTransactionBytesQ);
copy(params.tma_load_Q.with(reinterpret_cast<typename cutlass::arch::ClusterTransactionBarrier::ValueType&>(shared_storage.pipelines.barrier_Q), 0  , !Split ? TMA::CacheHintSm90::EVICT_FIRST : TMA::CacheHintSm90::EVICT_LAST),
tQgQ, tQsQ);
if constexpr (HasQv) {
shared_storage.pipelines.barrier_Qv.arrive_and_expect_tx(TmaTransactionBytesQv);
copy(params.tma_load_Qv.with(reinterpret_cast<typename cutlass::arch::ClusterTransactionBarrier::ValueType&>(shared_storage.pipelines.barrier_Qv), 0  , !Split ? TMA::CacheHintSm90::EVICT_FIRST : TMA::CacheHintSm90::EVICT_LAST),
tQvgQv, tQvsQv);
}
}
} else {
cutlass::arch::NamedBarrier::sync(NumMmaThreadsQK + NumProducerThreads, static_cast<uint32_t>(FwdNamedBarriers::QueryEmpty)  );
Tensor mQ = make_tensor(make_gmem_ptr(params.ptr_Q + seqlen_info.offset_q * get<0>(params.stride_Q)), params.shape_Q_packed, params.stride_Q_packed)(_, _, bidh, !is_varlen_q ? bidb : 0);
Tensor sQ_pi = cute::as_position_independent_swizzle_tensor(sQ);
using PackGQAt = flash::PackGQAManager<get<0>(TileShape_MNK{}), get<2>(TileShape_MNK{}), NumProducerThreads, Element>;
PackGQAt::load_Q(mQ, sQ_pi, params.qhead_per_khead_divmod, thread_idx, seqlen_info.seqlen_q, m_block);
auto &barrier_Q = shared_storage.pipelines.barrier_Q;
cutlass::arch::cpasync_barrier_arrive(reinterpret_cast<uint64_t*>(&barrier_Q));
barrier_Q.arrive();
if constexpr (HasQv) {
Tensor mQv = make_tensor(make_gmem_ptr(params.ptr_Qv + seqlen_info.offset_q * get<0>(params.stride_Qv)), params.shape_Qv_packed, params.stride_Qv_packed)(_, _, bidh, !is_varlen_q ? bidb : 0);
Tensor sQv_pi = cute::as_position_independent_swizzle_tensor(sQv);
using PackGQAt = flash::PackGQAManager<get<0>(TileShape_MNK_QV{}), get<2>(TileShape_MNK_QV{}), NumProducerThreads, Element>;
PackGQAt::load_Q(mQv, sQv_pi, params.qhead_per_khead_divmod, thread_idx, seqlen_info.seqlen_q, m_block);
auto &barrier_Qv = shared_storage.pipelines.barrier_Qv;
cutlass::arch::cpasync_barrier_arrive(reinterpret_cast<uint64_t*>(&barrier_Qv));
barrier_Qv.arrive();
}
}
shared_storage.pipelines.barrier_O.wait((work_idx + 1) % 2);
if constexpr (!Transpose_V && !IntraWGOverlap) {
if (should_load_KV) { load_V(n_block, smem_pipe_write, cute::true_type{}  ); }
}
int n_block_prev = n_block;
--n_block;
#pragma unroll (!Transpose_V && Use_TMA_KV ? 2 : 1)
for (; n_block >= n_block_min; --n_block) {
PipelineState smem_pipe_write_v = smem_pipe_write;
++smem_pipe_write;
if (should_load_KV) {
if constexpr (PagedKVNonTMA) {
next_page_table(n_block);
} else {
paged_kv_manager.load_page_table_TMA(n_block);
}
if constexpr (Transpose_V) { load_V(n_block, smem_pipe_write, cute::false_type{}  ); }
load_K(n_block, smem_pipe_write, cute::false_type{}  );
if constexpr (!Transpose_V) {
if constexpr (IntraWGOverlap) {
load_V(n_block_prev, smem_pipe_write_v, cute::true_type{}  );
} else {
load_V(n_block, smem_pipe_write, cute::false_type{}  );
}
}
}
n_block_prev = n_block;
if constexpr (Transpose_V) { copy_Vt_to_V(smem_pipe_write_v); }
}
scheduler_prefetch();
if constexpr (!Transpose_V && IntraWGOverlap) {
if (should_load_KV) { load_V(n_block_prev, smem_pipe_write, cute::true_type{}  ); }
}
if constexpr (Transpose_V) { copy_Vt_to_V(smem_pipe_write); }
++smem_pipe_write;
++work_idx;
}
template <typename SharedStorage>
CUTLASS_DEVICE void
load_tail(MainloopPipelineK pipeline_k, MainloopPipelineV pipeline_v, MainloopPipelineVt pipeline_vt,
PipelineState& smem_pipe_write, SharedStorage &shared_storage, int const work_idx) {
shared_storage.pipelines.barrier_O.wait((work_idx + 1) % 2);
int warp_idx_in_warpgroup = __shfl_sync(0xffffffff, (threadIdx.x / 32) % 4, 0);
if (warp_idx_in_warpgroup == 0 && cute::elect_one_sync()) {
pipeline_k.producer_tail(smem_pipe_write);
pipeline_v.producer_tail(smem_pipe_write);
if constexpr (Transpose_V) { pipeline_vt.producer_tail(smem_pipe_write); }
}
}
CUTLASS_DEVICE void
warp_scheduler_barrier_sync() {
if constexpr (UseSchedulerBarrier) {
cutlass::arch::NamedBarrier::sync(2 * cutlass::NumThreadsPerWarpGroup, static_cast<uint32_t>(FwdNamedBarriers::WarpSchedulerWG1) - 1 + flash::canonical_warp_group_idx_nosync()  );
}
}
CUTLASS_DEVICE void
warp_scheduler_barrier_arrive() {
if constexpr (UseSchedulerBarrier) {
static_assert(NumMmaWarpGroups == 2 || NumMmaWarpGroups == 3);
int const cur_WG = flash::canonical_warp_group_idx_nosync() - 1;
int const next_WG = NumMmaWarpGroups == 2
? 1 - cur_WG
: (cur_WG < NumMmaWarpGroups - 1 ? cur_WG + 1 : 0);
cutlass::arch::NamedBarrier::arrive(2 * cutlass::NumThreadsPerWarpGroup, static_cast<uint32_t>(FwdNamedBarriers::WarpSchedulerWG1) + next_WG  );
}
}
CUTLASS_DEVICE void
mma_init() {
int warp_group_idx = flash::canonical_warp_group_idx_nosync();
if (!LargeHeadDimV || warp_group_idx == 1) {
cutlass::arch::NamedBarrier::arrive(NumMmaThreadsQK + (Use_TMA_Q ? cutlass::NumThreadsPerWarp : NumProducerThreads), static_cast<uint32_t>(FwdNamedBarriers::QueryEmpty)  );
}
if (LargeHeadDimV && warp_group_idx > 1) {
cutlass::arch::NamedBarrier::arrive(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PEmpty)  );
}
if constexpr (UseSchedulerBarrier) {
static_assert(NumMmaWarpGroups == 2 || NumMmaWarpGroups == 3);
if (warp_group_idx == 1) {
cutlass::arch::NamedBarrier::arrive(2 * cutlass::NumThreadsPerWarpGroup, static_cast<uint32_t>(FwdNamedBarriers::WarpSchedulerWG1)  );
}
}
}
template <typename SharedStorage, typename FrgTensorO, typename Softmax>
CUTLASS_DEVICE bool
mma(Params const& params,
MainloopPipelineK pipeline_k,
MainloopPipelineV pipeline_v,
PipelineState& smem_pipe_read,
FrgTensorO& tOrO,
Softmax& softmax,
int const thread_idx,
int &work_idx,
SeqlenInfo_t const& seqlen_info,
cute::tuple<int32_t, int32_t, int32_t, int32_t> block_coord,
SharedStorage& shared_storage
) {
static_assert(is_rmem<FrgTensorO>::value, "O tensor must be rmem resident.");
static constexpr int kBlockM = get<0>(TileShape_MNK{});
static constexpr int kBlockN = get<1>(TileShape_MNK{});
int const m_block = get<0>(block_coord);
int const bidh = get<1>(block_coord);
int const bidb = get<2>(block_coord);
int const split_idx = get<3>(block_coord);
int const bidh_kv = !PackGQA ? params.qhead_per_khead_divmod.divide(bidh) : bidh;
auto [n_block_min, n_block_max] = BlockMN_t::get_n_block_min_max(
seqlen_info, m_block, bidb, split_idx, params.num_splits,
params.window_size_left, params.window_size_right, params.attention_chunk_divmod,
params.qhead_per_khead_divmod);
if constexpr (Is_causal || Is_local || Varlen || Split) {
if (n_block_max <= n_block_min) { return false; }
}
Tensor sQ = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_q.data()), SmemLayoutQ{});
Tensor sK = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_k.data()), SmemLayoutK{});
Tensor sV = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutVtMma{});
Tensor sP = [&] {
if constexpr (MmaPV_is_RS) {
return make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_q.data()), SmemLayoutP{});
} else {
return make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_p.data()), SmemLayoutP{});
}
}();
Tensor sScale = [&] {
if constexpr (LargeHeadDimV) {
return make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_scale.data()), SmemLayoutScale{});
} else {
return make_tensor(make_smem_ptr(static_cast<float*>(nullptr)), SmemLayoutScale{});
}
}();
Tensor sQv = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_qv.data()), SmemLayoutQv{});
Tensor sVMmaQV = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutVMmaQV{});
if constexpr (!MmaQK_is_RS) {
static_assert(stride<0>(typename TiledMmaQK::ALayout{}) == 0 and
stride<0>(typename TiledMmaQK::BLayout{}) == 0 and
size<0>(typename TiledMmaQK::ALayout{}) == cutlass::NumThreadsPerWarpGroup and
size<0>(typename TiledMmaQK::BLayout{}) == cutlass::NumThreadsPerWarpGroup,
"Stride of the first mode must be 0 and the size of the mode must be NumThreadsPerWarpGroup");
}
static constexpr int MmaWarpGroups = size(TiledMmaPV{}) / cutlass::NumThreadsPerWarpGroup;
Layout warp_group_thread_layout = make_layout(make_shape(Int<MmaWarpGroups>{}),
make_stride(Int<cutlass::NumThreadsPerWarpGroup>{}));
int warp_group_idx = __shfl_sync(0xFFFFFFFF, thread_idx / cutlass::NumThreadsPerWarpGroup, 0);
TiledMmaQK tiled_mma_qk;
TiledMmaPV tiled_mma_pv;
TiledMmaQV tiled_mma_qv;
auto wg_mma_qk = tiled_mma_qk.get_slice(warp_group_thread_layout(warp_group_idx));
auto wg_mma_pv = tiled_mma_pv.get_slice(warp_group_thread_layout(warp_group_idx));
auto wg_mma_qv = tiled_mma_qv.get_slice(warp_group_thread_layout(warp_group_idx));
auto smem_tiled_copy_P = make_tiled_copy_C(SmemCopyAtomP{}, tiled_mma_qk);
auto smem_thr_copy_P = smem_tiled_copy_P.get_thread_slice(thread_idx);
Tensor tSrQ = wg_mma_qk.partition_fragment_A(sQ);
Tensor tSrK = wg_mma_qk.partition_fragment_B(sK);
Tensor tOrV = wg_mma_pv.partition_fragment_B(sV);
Tensor tOsP = wg_mma_pv.partition_fragment_A(sP);
Tensor tSrQv = wg_mma_qv.partition_fragment_A(sQv);
Tensor tSrV = wg_mma_qv.partition_fragment_B(sVMmaQV);
Tensor tPsP = smem_thr_copy_P.partition_D(cute::as_position_independent_swizzle_tensor(sP));
auto thread_mma_pv = tiled_mma_pv.get_thread_slice(thread_idx);
Tensor taccOcO = thread_mma_pv.partition_C(cute::make_identity_tensor(select<0, 1>(TileShape_MNK_PV{})));
Tensor taccOcO_rowcol = make_tensor(taccOcO.data(), flash::convert_layout_acc_rowcol(taccOcO.layout()));
Tensor taccOcO_row = taccOcO_rowcol(_, _0{});
auto store_scales = [&](auto& scales, int stage) {
static_assert(CUTE_STATIC_V(size(scales)) == CUTE_STATIC_V(size(taccOcO_row)));
#pragma unroll
for (int mi = 0; mi < size(taccOcO_row); ++mi) {
if (get<1>(taccOcO_row(_0{})) == 0) {
sScale(get<0>(taccOcO_row(mi)), stage) = scales(mi);
}
}
};
auto consumer_wait = [](auto& pipeline, auto& smem_pipe_read) {
auto barrier_token = pipeline.consumer_try_wait(smem_pipe_read);
pipeline.consumer_wait(smem_pipe_read, barrier_token);
};
int const seqlen_q = seqlen_info.seqlen_q;
int const seqlen_k = seqlen_info.seqlen_k;
int n_block = n_block_max - 1;
flash::Mask<kBlockM, kBlockN, PackGQA, TiledMmaQK> mask(
thread_idx, seqlen_q, seqlen_k, params.window_size_left, params.window_size_right, 0  ,
params.attention_chunk_divmod, params.qhead_per_khead_divmod
);
float softcap_val = params.softcap_val;
if constexpr (Has_softcap && Is_FP8) {
float const q_descale = params.ptr_q_descale == nullptr ? 1.0f : params.ptr_q_descale[bidb * get<0>(params.stride_q_descale) + bidh_kv * get<1>(params.stride_q_descale)];
float const k_descale = params.ptr_k_descale == nullptr ? 1.0f : params.ptr_k_descale[bidb * get<0>(params.stride_k_descale) + bidh_kv * get<1>(params.stride_k_descale)];
softcap_val *= q_descale * k_descale;
}
auto scoremod_premask_fn = [&](auto& tSrS) {
if constexpr (Has_softcap) { flash::apply_softcap(tSrS, softcap_val); }
};
auto write_P_to_smem = [&](auto& tOrP) {
if constexpr (LargeHeadDimV) {
cutlass::arch::NamedBarrier::sync(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PEmpty)  );
}
cute::copy(smem_tiled_copy_P, smem_thr_copy_P.retile_S(tOrP), tPsP);
};
auto arrive_on_P_write_barrier = [&] {
cutlass::arch::fence_view_async_shared();
__syncwarp();
if constexpr (LargeHeadDimV) {
cutlass::arch::NamedBarrier::arrive(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PFull)  );
}
};
auto &barrier_Q = shared_storage.pipelines.barrier_Q;
if constexpr (!AppendKV) {
barrier_Q.wait(work_idx % 2);
} else {
if (get<1>(params.shape_rotary) > 0) {
using Rotary_t = Rotary<kBlockM, kHeadDim, NumMmaThreadsQK, Element, !(Is_causal || Is_local)  >;
Rotary_t rotary(params.ptr_rotary_cos, params.shape_rotary, params.stride_rotary_cos,
params.ptr_rotary_sin, params.stride_rotary_sin,
params.is_rotary_interleaved, thread_idx, seqlen_q,
seqlen_info.seqlen_rotary);
Tensor sQ_pi = cute::as_position_independent_swizzle_tensor(sQ);
int const qhead_per_khead = !PackGQA ? 1 : params.qhead_per_khead_divmod.divisor;
if (params.is_rotary_interleaved) {
auto [tRrCos, tRrSin] = cute::conditional_return<!PackGQA>(
rotary.template load_cos_sin<true  >(m_block),
rotary.template load_cos_sin_packgqa<true  >(m_block, params.qhead_per_khead_divmod)
);
barrier_Q.wait(work_idx % 2);
rotary.apply_Q_interleaved(sQ_pi, tRrCos, tRrSin, m_block, qhead_per_khead);
} else {
auto [tRrCosCont, tRrSinCont] = cute::conditional_return<!PackGQA>(
rotary.template load_cos_sin<false  >(m_block),
rotary.template load_cos_sin_packgqa<false  >(m_block, params.qhead_per_khead_divmod)
);
barrier_Q.wait(work_idx % 2);
rotary.apply_Q_contiguous(sQ_pi, tRrCosCont, tRrSinCont, m_block, qhead_per_khead);
}
cutlass::arch::fence_view_async_shared();
cutlass::arch::NamedBarrier::sync(NumMmaThreadsQK, static_cast<uint32_t>(FwdNamedBarriers::QueryRotated)  );
} else {
barrier_Q.wait(work_idx % 2);
}
}
if constexpr (MmaQK_is_RS) {
using SmemCopyAtomQ = Copy_Atom<cute::SM75_U32x4_LDSM_N, Element>;
auto smem_tiled_copy_Q = make_tiled_copy_A(SmemCopyAtomQ{}, tiled_mma_qk);
auto smem_thr_copy_Q = smem_tiled_copy_Q.get_thread_slice(thread_idx);
Tensor tSrQ_copy_view = smem_thr_copy_Q.retile_D(tSrQ);
Tensor tSsQ_copy_view = smem_thr_copy_Q.partition_S(cute::as_position_independent_swizzle_tensor(sQ));
cute::copy(smem_tiled_copy_Q, tSsQ_copy_view, tSrQ_copy_view);
}
if (params.nomath & 15) {
#pragma unroll 1
for (; n_block >= n_block_min; --n_block) {
consumer_wait(pipeline_k, smem_pipe_read);
pipeline_k.consumer_release(smem_pipe_read);
consumer_wait(pipeline_v, smem_pipe_read);
pipeline_v.consumer_release(smem_pipe_read);
++smem_pipe_read;
}
cutlass::arch::NamedBarrier::arrive(NumMmaThreadsQK + (Use_TMA_Q ? cutlass::NumThreadsPerWarp : NumProducerThreads), static_cast<uint32_t>(FwdNamedBarriers::QueryEmpty)  );
clear(tOrO);
return true;
}
if constexpr (IntraWGOverlap) {
Tensor tSrS = partition_fragment_C(tiled_mma_qk, select<0, 1>(TileShape_MNK{}));
consumer_wait(pipeline_k, smem_pipe_read);
flash::gemm< true,  -1>(tiled_mma_qk, tSrQ, tSrK(_, _, _, smem_pipe_read.index()), tSrS);
warpgroup_wait<0>();
pipeline_k.consumer_release(smem_pipe_read);
if constexpr (HasQv) {
shared_storage.pipelines.barrier_Qv.wait(work_idx % 2);
consumer_wait(pipeline_v, smem_pipe_read);
flash::gemm< false,  0>(tiled_mma_qv, tSrQv, tSrV(_, _, _, smem_pipe_read.index()), tSrS);
}
scoremod_premask_fn(tSrS);
mask.template apply<true  , Is_causal, Is_local>(tSrS, m_block, n_block);
Tensor scores_scale = softmax.template max_get_scale< true,  true>(tSrS);
softmax.template online_softmax< true,  true>(tSrS);
if constexpr (Is_FP8 && !V_colmajor) { flash::permute_Cregs_fp8(tSrS); }
Tensor tOrP_acc = make_tensor(tSrS.data(), flash::convert_layout_acc_Aregs<TiledMmaPV>(tSrS.layout()));
Tensor tOrP = make_tensor_like<Element>(tOrP_acc);
convert_type_out(tOrP_acc, tOrP);
if constexpr (Is_FP8 && V_colmajor) { flash::permute_Aregs_fp8(tOrP); }
if constexpr (!MmaPV_is_RS) { write_P_to_smem(tOrP); }
if constexpr (!MmaPV_is_RS) { arrive_on_P_write_barrier(); }
--n_block;
clear(tOrO);
auto fwd_step = [&](int const n_block, auto mask_fn, auto check_inf_type) {
static constexpr bool Check_inf = decltype(check_inf_type)::value;
PipelineState smem_pipe_read_v(smem_pipe_read.index(), smem_pipe_read.phase(), smem_pipe_read.count());
++smem_pipe_read;
Tensor tSrS = partition_fragment_C(tiled_mma_qk, select<0, 1>(TileShape_MNK{}));
if (!UseSchedulerBarrier || warp_group_idx == 0) { consumer_wait(pipeline_k, smem_pipe_read); }
warp_scheduler_barrier_sync();
flash::gemm< true,  -1>(tiled_mma_qk, tSrQ, tSrK(_, _, _, smem_pipe_read.index()), tSrS);
if constexpr (RescaleOBeforeGemm) { softmax.rescale_o(tOrO, scores_scale); }
if constexpr(!HasQv) {
if (!UseSchedulerBarrier || warp_group_idx == 0) { consumer_wait(pipeline_v, smem_pipe_read_v); }
}
flash::gemm< false,  -1>(tiled_mma_pv, cute::conditional_return<MmaPV_is_RS>(tOrP, tOsP), tOrV(_, _, _, smem_pipe_read_v.index()), tOrO);
warp_scheduler_barrier_arrive();
warpgroup_wait<1>();
pipeline_k.consumer_release(smem_pipe_read);
if constexpr (HasQv) {
warpgroup_wait<0>();
pipeline_v.consumer_release(smem_pipe_read_v);
consumer_wait(pipeline_v, smem_pipe_read);
flash::gemm< false,  0>(tiled_mma_qv, tSrQv, tSrV(_, _, _, smem_pipe_read.index()), tSrS);
}
scoremod_premask_fn(tSrS);
mask_fn(tSrS, n_block);
cute::copy(softmax.template max_get_scale< false, Check_inf>(tSrS), scores_scale);
if constexpr (LargeHeadDimV) { store_scales(scores_scale, smem_pipe_read_v.index()); }
softmax.template online_softmax< false, Check_inf>(tSrS);
if constexpr (!HasQv) {
warpgroup_wait<0>();
pipeline_v.consumer_release(smem_pipe_read_v);
}
if constexpr (Is_FP8 && !V_colmajor) { flash::permute_Cregs_fp8(tSrS); }
convert_type_out(make_tensor(tSrS.data(), tOrP.layout()), tOrP);
if constexpr (Is_FP8 && V_colmajor) { flash::permute_Aregs_fp8(tOrP); }
if constexpr (!MmaPV_is_RS) { write_P_to_smem(tOrP); }
if constexpr (!RescaleOBeforeGemm) { softmax.rescale_o(tOrO, scores_scale); }
if constexpr (!MmaPV_is_RS) { arrive_on_P_write_barrier(); }
};
if constexpr (Is_causal || Is_local) {
auto mask_fn = [&](auto& tSrS, int n_block) { mask.template apply<false  , Is_causal, Is_local>(tSrS, m_block, n_block); };
int const n_block_min_causal_local_mask = BlockMN_t::get_n_block_min_causal_local_mask(
seqlen_info, m_block, n_block_min, params.window_size_right,
params.attention_chunk_divmod, params.qhead_per_khead_divmod);
#pragma unroll 1
for (; n_block >= n_block_min_causal_local_mask; --n_block) {
fwd_step(n_block, mask_fn, cute::true_type{}  );
}
}
int const n_block_min_before_local_mask = BlockMN_t::get_n_block_min_before_local_mask(
seqlen_info, m_block, n_block_min, params.window_size_left,
params.attention_chunk_divmod, params.qhead_per_khead_divmod);
auto no_mask_fn = [](auto& tSrS, int n_block) { };
#pragma unroll 1
for (; n_block >= n_block_min_before_local_mask; --n_block) {
fwd_step(n_block, no_mask_fn, cute::false_type{}  );
}
if constexpr (Is_local) {
auto local_mask_fn = [&](auto& tSrS, int n_block) { mask.template apply<false  , false  , Is_local>(tSrS, m_block, n_block); };
#pragma unroll 1
for (; n_block >= n_block_min; --n_block) {
fwd_step(n_block, local_mask_fn, cute::bool_constant<Is_local>{}  );
}
}
cutlass::arch::NamedBarrier::arrive(NumMmaThreadsQK + (Use_TMA_Q ? cutlass::NumThreadsPerWarp : NumProducerThreads), static_cast<uint32_t>(FwdNamedBarriers::QueryEmpty)  );
if constexpr (RescaleOBeforeGemm) { softmax.rescale_o(tOrO, scores_scale); }
if constexpr (!HasQv) { consumer_wait(pipeline_v, smem_pipe_read); }
flash::gemm< false,  -1>(tiled_mma_pv, cute::conditional_return<MmaPV_is_RS>(tOrP, tOsP), tOrV(_, _, _, smem_pipe_read.index()), tOrO);
float const v_descale = !Is_FP8 || params.ptr_v_descale == nullptr ? 1.0f : params.ptr_v_descale[bidb * get<0>(params.stride_v_descale) + bidh_kv * get<1>(params.stride_v_descale)];
cute::copy(softmax.finalize(v_descale), scores_scale);
if constexpr (LargeHeadDimV) {
cutlass::arch::NamedBarrier::sync(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PEmpty)  );
store_scales(scores_scale, smem_pipe_read.index());
cutlass::arch::NamedBarrier::arrive(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PFull)  );
}
warpgroup_wait<0>();
pipeline_v.consumer_release(smem_pipe_read);
softmax.rescale_o(tOrO, scores_scale);
if constexpr (Is_FP8 && !V_colmajor) { flash::permute_output_fp8(tOrO); }
++smem_pipe_read;
} else {
warp_scheduler_barrier_sync();
auto fwd_step = [&](int const n_block, auto mask_fn, auto is_first_iter_type, auto check_inf_type) {
static constexpr bool Is_first_iter = decltype(is_first_iter_type)::value;
static constexpr bool Check_inf = decltype(check_inf_type)::value;
auto smem_pipe_read_prev = smem_pipe_read;
if constexpr (!Is_first_iter) { ++smem_pipe_read; }
Tensor tSrS = partition_fragment_C(tiled_mma_qk, select<0, 1>(TileShape_MNK{}));
consumer_wait(pipeline_k, smem_pipe_read);
flash::gemm< true,  -1>(tiled_mma_qk, tSrQ, tSrK(_, _, _, smem_pipe_read.index()), tSrS);
if constexpr (!HasQv) {
warp_scheduler_barrier_arrive();
warpgroup_wait<0>();
pipeline_k.consumer_release(smem_pipe_read);
} else {
if constexpr (Is_first_iter) {
shared_storage.pipelines.barrier_Qv.wait(work_idx % 2);
}
consumer_wait(pipeline_v, smem_pipe_read);
flash::gemm< false,  -1>(tiled_mma_qv, tSrQv, tSrV(_, _, _, smem_pipe_read.index()), tSrS);
warp_scheduler_barrier_arrive();
warpgroup_wait<1>();
pipeline_k.consumer_release(smem_pipe_read);
warpgroup_wait<0>();
}
scoremod_premask_fn(tSrS);
mask_fn(tSrS, n_block);
Tensor scores_scale = softmax.template max_get_scale< Is_first_iter, Check_inf>(tSrS);
if constexpr (LargeHeadDimV && !Is_first_iter) { store_scales(scores_scale, smem_pipe_read_prev.index()); }
softmax.template online_softmax< Is_first_iter, Check_inf>(tSrS);
if constexpr (Is_FP8 && !V_colmajor) { flash::permute_Cregs_fp8(tSrS); }
Tensor tOrP_acc = make_tensor(tSrS.data(), flash::convert_layout_acc_Aregs<TiledMmaPV>(tSrS.layout()));
Tensor tOrP = make_tensor_like<Element>(tOrP_acc);
convert_type_out(tOrP_acc, tOrP);
if constexpr (Is_FP8 && V_colmajor) { flash::permute_Aregs_fp8(tOrP); }
if constexpr (!MmaPV_is_RS) { write_P_to_smem(tOrP); }
if constexpr (!Is_first_iter) { softmax.rescale_o(tOrO, scores_scale); }
if constexpr (!MmaPV_is_RS && !MmaPV_use_RS_WG1) { arrive_on_P_write_barrier(); }
if constexpr (!HasQv) { consumer_wait(pipeline_v, smem_pipe_read); }
warp_scheduler_barrier_sync();
if constexpr (!MmaPV_use_RS_WG1) {
flash::gemm< Is_first_iter,  -1>(tiled_mma_pv, cute::conditional_return<MmaPV_is_RS>(tOrP, tOsP), tOrV(_, _, _, smem_pipe_read.index()), tOrO);
} else {
TiledMmaPV_RS tiled_mma_pv_rs;
flash::gemm< Is_first_iter,  -1>(tiled_mma_pv_rs, tOrP, tOrV(_, _, _, smem_pipe_read.index()), tOrO);
}
if constexpr (!MmaPV_is_RS && MmaPV_use_RS_WG1) { arrive_on_P_write_barrier(); }
warpgroup_wait<0>();
pipeline_v.consumer_release(smem_pipe_read);
};
auto first_iter_mask_fn = [&](auto& tSrS, int n_block) { mask.template apply<true  , Is_causal, Is_local>(tSrS, m_block, n_block); };
fwd_step(n_block, first_iter_mask_fn, cute::true_type{}  , cute::true_type{}  );
--n_block;
if constexpr (Is_causal || Is_local) {
auto mask_fn = [&](auto& tSrS, int n_block) { mask.template apply<false  , Is_causal, Is_local>(tSrS, m_block, n_block); };
int const n_block_min_causal_local_mask = BlockMN_t::get_n_block_min_causal_local_mask(
seqlen_info, m_block, n_block_min, params.window_size_right,
params.attention_chunk_divmod, params.qhead_per_khead_divmod);
#pragma unroll 1
for (; n_block >= n_block_min_causal_local_mask; --n_block) {
fwd_step(n_block, mask_fn, cute::false_type{}  , cute::true_type{}  );
}
}
int const n_block_min_before_local_mask = BlockMN_t::get_n_block_min_before_local_mask(
seqlen_info, m_block, n_block_min, params.window_size_left,
params.attention_chunk_divmod, params.qhead_per_khead_divmod);
auto no_mask_fn = [](auto& tSrS, int n_block) { };
#pragma unroll 1
for (; n_block >= n_block_min_before_local_mask; --n_block) {
fwd_step(n_block, no_mask_fn, cute::false_type{}  , cute::false_type{}  );
}
if constexpr (Is_local) {
auto local_mask_fn = [&](auto& tSrS, int n_block) { mask.template apply<false  , false  , Is_local>(tSrS, m_block, n_block); };
#pragma unroll 1
for (; n_block >= n_block_min; --n_block) {
fwd_step(n_block, local_mask_fn, cute::false_type{}  , cute::bool_constant<Is_local>{}  );
}
}
warp_scheduler_barrier_arrive();
cutlass::arch::NamedBarrier::arrive(NumMmaThreadsQK + (Use_TMA_Q ? cutlass::NumThreadsPerWarp : NumProducerThreads), static_cast<uint32_t>(FwdNamedBarriers::QueryEmpty)  );
float const v_descale = !Is_FP8 || params.ptr_v_descale == nullptr ? 1.0f : params.ptr_v_descale[bidb * get<0>(params.stride_v_descale) + bidh_kv * get<1>(params.stride_v_descale)];
Tensor scores_scale = softmax.finalize(v_descale);
if constexpr (LargeHeadDimV) {
cutlass::arch::NamedBarrier::sync(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PEmpty)  );
store_scales(scores_scale, smem_pipe_read.index());
cutlass::arch::NamedBarrier::arrive(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PFull)  );
}
softmax.rescale_o(tOrO, scores_scale);
if constexpr (Is_FP8 && !V_colmajor) { flash::permute_output_fp8(tOrO); }
++smem_pipe_read;
}
++work_idx;
return true;
}
template <typename SharedStorage, typename FrgTensorO, typename Softmax>
CUTLASS_DEVICE bool
mma_pv(Params const& params,
MainloopPipelineV pipeline_v,
PipelineState& smem_pipe_read,
FrgTensorO& tOrO,
Softmax& softmax,
int const thread_idx,
SeqlenInfo_t const& seqlen_info,
cute::tuple<int32_t, int32_t, int32_t, int32_t> block_coord,
SharedStorage& shared_storage
) {
static_assert(is_rmem<FrgTensorO>::value, "O tensor must be rmem resident.");
int const m_block = get<0>(block_coord);
int const bidb = get<2>(block_coord);
int const split_idx = get<3>(block_coord);
auto [n_block_min, n_block_max] = BlockMN_t::get_n_block_min_max(
seqlen_info, m_block, bidb, split_idx, params.num_splits,
params.window_size_left, params.window_size_right, params.attention_chunk_divmod,
params.qhead_per_khead_divmod);
if constexpr (Is_causal || Is_local || Varlen || Split) {
if (n_block_max <= n_block_min) { return false; }
}
Tensor sV = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutVtMma{});
Tensor sP = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_p.data()), SmemLayoutP{});
Tensor sScale = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_scale.data()), SmemLayoutScale{});
static constexpr int MmaWarpGroups = size(TiledMmaPV{}) / cutlass::NumThreadsPerWarpGroup;
Layout warp_group_thread_layout = make_layout(make_shape(Int<MmaWarpGroups>{}),
make_stride(Int<cutlass::NumThreadsPerWarpGroup>{}));
int warp_group_idx = __shfl_sync(0xFFFFFFFF, thread_idx / cutlass::NumThreadsPerWarpGroup, 0);
TiledMmaPV tiled_mma_pv;
auto wg_mma_pv = tiled_mma_pv.get_slice(warp_group_thread_layout(warp_group_idx));
Tensor tOrV = wg_mma_pv.partition_fragment_B(sV);
Tensor tOsP = wg_mma_pv.partition_fragment_A(sP);
auto thread_mma_pv = tiled_mma_pv.get_thread_slice(thread_idx % cutlass::NumThreadsPerWarpGroup);
Tensor taccOcO = thread_mma_pv.partition_C(cute::make_identity_tensor(select<0, 1>(TileShape_MNK_PV{})));
Tensor taccOcO_rowcol = make_tensor(taccOcO.data(), flash::convert_layout_acc_rowcol(taccOcO.layout()));
Tensor taccOcO_row = taccOcO_rowcol(_, _0{});
auto load_scales = [&](auto& scales, int stage) {
static_assert(CUTE_STATIC_V(size(scales)) == CUTE_STATIC_V(size(taccOcO_row)));
#pragma unroll
for (int mi = 0; mi < size(taccOcO_row); ++mi) {
scales(mi) = sScale(get<0>(taccOcO_row(mi)), stage);
}
};
typename Softmax::TensorT scores_scale;
int n_block = n_block_max - 1;
if constexpr (!HasQv) { pipeline_v.consumer_wait(smem_pipe_read); }
cutlass::arch::NamedBarrier::sync(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PFull)  );
flash::gemm< true,  0>(tiled_mma_pv, tOsP, tOrV(_, _, _, smem_pipe_read.index()), tOrO);
cutlass::arch::NamedBarrier::arrive(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PEmpty)  );
pipeline_v.consumer_release(smem_pipe_read);
--n_block;
#pragma unroll 1
for (; n_block >= n_block_min; --n_block) {
cutlass::arch::NamedBarrier::sync(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PFull)  );
load_scales(scores_scale, smem_pipe_read.index());
softmax.rescale_o(tOrO, scores_scale);
++smem_pipe_read;
if constexpr (!HasQv) {
auto barrier_token = pipeline_v.consumer_try_wait(smem_pipe_read);
pipeline_v.consumer_wait(smem_pipe_read, barrier_token);
}
flash::gemm< false,  0>(tiled_mma_pv, tOsP, tOrV(_, _, _, smem_pipe_read.index()), tOrO);
cutlass::arch::NamedBarrier::arrive(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PEmpty)  );
pipeline_v.consumer_release(smem_pipe_read);
};
cutlass::arch::NamedBarrier::sync(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PFull)  );
load_scales(scores_scale, smem_pipe_read.index());
cutlass::arch::NamedBarrier::arrive(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PEmpty)  );
softmax.rescale_o(tOrO, scores_scale);
if constexpr (Is_FP8 && !V_colmajor) { flash::permute_output_fp8(tOrO); }
++smem_pipe_read;
return true;
}
template <typename SharedStorage>
CUTLASS_DEVICE bool
load_kv_new(Params const& params,
MainloopPipelineKVNew pipeline_k_new,
MainloopPipelineKVNew pipeline_v_new,
PipelineState& smem_pipe_write,
SharedStorage &shared_storage,
SeqlenInfo_t const& seqlen_info,
cute::tuple<int32_t, int32_t, int32_t, int32_t> block_coord,
int const work_idx
) {
auto [m_block, bidh, bidb, split_idx] = block_coord;
auto [n_block_new_min, n_block_new_max] = BlockMN_t::get_n_block_k_new_min_max(
seqlen_info, m_block, bidb, split_idx, params.num_splits,
params.window_size_left, params.window_size_right, params.attention_chunk_divmod,
params.qhead_per_khead_divmod);
if (n_block_new_max <= n_block_new_min) { return false; }
Tensor sK = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_k.data()), SmemLayoutK{});
Tensor sVt = [&] {
if constexpr (!Transpose_V) {
return make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutVt{});
} else {
return make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_vt.data()), SmemLayoutVt{});
}
}();
int const bidh_kv = !PackGQA ? params.qhead_per_khead_divmod.divide(bidh) : bidh;
uint32_t block_rank_in_cluster = cute::block_rank_in_cluster();
constexpr uint32_t cluster_shape_x = get<0>(ClusterShape());
uint2 cluster_local_block_id = {block_rank_in_cluster % cluster_shape_x, block_rank_in_cluster / cluster_shape_x};
bool const is_varlen_k_new = Varlen && params.cu_seqlens_k_new;
Tensor mKnew_TMA = params.tma_load_K_new.get_tma_tensor(params.shape_K_new)(_, _, bidh_kv, !is_varlen_k_new ? bidb : 0);
auto shape_Vnew = make_shape(params.headdim_v, get<0>(params.shape_K_new), get<2>(params.shape_K_new), get<3>(params.shape_K_new));
Tensor mVnewt_TMA = params.tma_load_V_new.get_tma_tensor(shape_Vnew)(_, _, bidh_kv, !is_varlen_k_new ? bidb : 0);
Tensor gKnew_TMA = local_tile(domain_offset(make_coord(seqlen_info.offset_k_new, _0{}), mKnew_TMA), select<1, 2>(TileShape_MNK{}), make_coord(_, _0{}));
Tensor gVnewt_TMA = local_tile(domain_offset(make_coord(_0{}, seqlen_info.offset_k_new), mVnewt_TMA), select<1, 2>(TileShape_MNK_PV{}), make_coord(_0{}, _));
auto block_tma_K_new = params.tma_load_K_new.get_slice(cluster_local_block_id.x);
Tensor tKgKnew_TMA = group_modes<0, 3>(block_tma_K_new.partition_S(gKnew_TMA));
Tensor tKsK_TMA = group_modes<0, 3>(block_tma_K_new.partition_D(sK));
auto block_tma_V_new = params.tma_load_V_new.get_slice(cluster_local_block_id.x);
Tensor tVgVnewt_TMA = group_modes<0, 3>(block_tma_V_new.partition_S(gVnewt_TMA));
Tensor tVsVt_TMA = group_modes<0, 3>(block_tma_V_new.partition_D(sVt));
uint16_t mcast_mask_kv = 0;
if constexpr (cute::is_same_v<GmemTiledCopyKV, SM90_TMA_LOAD_MULTICAST>) {
auto block_layout = Layout<ClusterShape>{};
for (int m = 0; m < size<0>(block_layout); ++m) {
mcast_mask_kv |= (uint16_t(1) << block_layout(m, cluster_local_block_id.y, _0{}));
}
}
auto load_K_new = [&] (int const n_block, auto const& smem_pipe_write) {
pipeline_k_new.producer_acquire(smem_pipe_write);
copy(params.tma_load_K_new.with(*pipeline_k_new.producer_get_barrier(smem_pipe_write), mcast_mask_kv, TMA::CacheHintSm90::EVICT_FIRST),
tKgKnew_TMA(_, n_block), tKsK_TMA(_, smem_pipe_write.index()));
};
auto load_V_new = [&] (int const n_block, auto const& smem_pipe_write) {
pipeline_v_new.producer_acquire(smem_pipe_write);
copy(params.tma_load_V_new.with(*pipeline_v_new.producer_get_barrier(smem_pipe_write), mcast_mask_kv, TMA::CacheHintSm90::EVICT_FIRST),
tVgVnewt_TMA(_, n_block), tVsVt_TMA(_, smem_pipe_write.index()));
};
int warp_idx_in_warpgroup = __shfl_sync(0xffffffff, (threadIdx.x / 32) % 4, 0);
static constexpr bool SingleProducerWarp = NumProducerThreads == cutlass::NumThreadsPerWarp;
bool should_load_KV = (SingleProducerWarp || warp_idx_in_warpgroup == 0) && cute::elect_one_sync();
int n_block = n_block_new_max - 1;
shared_storage.pipelines.barrier_O.wait((work_idx + 1) % 2);
if (should_load_KV) { load_K_new(n_block, smem_pipe_write); }
if (should_load_KV) { load_V_new(n_block, smem_pipe_write); }
++smem_pipe_write;
--n_block;
#pragma unroll 1
for (; n_block >= n_block_new_min; --n_block) {
if (should_load_KV) {
load_K_new(n_block, smem_pipe_write);
load_V_new(n_block, smem_pipe_write);
}
++smem_pipe_write;
}
return true;
}
template <typename SharedStorage>
CUTLASS_DEVICE bool
store_kv_new(Params const& params,
MainloopPipelineKVNew pipeline_k_new,
MainloopPipelineKVNew pipeline_v_new,
PipelineState& smem_pipe_read,
int const thread_idx,
SharedStorage &shared_storage,
SeqlenInfo_t const& seqlen_info,
cute::tuple<int32_t, int32_t, int32_t, int32_t> block_coord
) {
auto [m_block, bidh, bidb, split_idx] = block_coord;
auto [n_block_new_min, n_block_new_max] = BlockMN_t::get_n_block_k_new_min_max(
seqlen_info, m_block, bidb, split_idx, params.num_splits,
params.window_size_left, params.window_size_right, params.attention_chunk_divmod,
params.qhead_per_khead_divmod);
if (n_block_new_max <= n_block_new_min) { return false; }
Tensor sK = cute::as_position_independent_swizzle_tensor(make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_k.data()), SmemLayoutK{}));
Tensor sV = [&] {
if constexpr (!Transpose_V) {
return cute::as_position_independent_swizzle_tensor(make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutVCpAsync{}));
} else {
return cute::as_position_independent_swizzle_tensor(make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_vt.data()), SmemLayoutVCpAsync{}));
}
}();
int const bidh_kv = !PackGQA ? params.qhead_per_khead_divmod.divide(bidh) : bidh;
int const bidb_kv = params.kv_batch_idx == nullptr ? bidb : params.kv_batch_idx[bidb];
bool const is_varlen_k = Varlen && params.cu_seqlens_k;
Tensor mK = make_tensor(make_gmem_ptr(params.ptr_K), params.shape_K, params.stride_K)(_, _, bidh_kv, !is_varlen_k ? bidb_kv : 0);
auto shape_V = make_shape(params.headdim_v, get<0>(params.shape_K), get<2>(params.shape_K), get<3>(params.shape_K));
Tensor mV = make_tensor(make_gmem_ptr(params.ptr_V), shape_V, params.stride_V)(_, _, bidh_kv, !is_varlen_k ? bidb_kv : 0);
int const offset_k = seqlen_info.offset_k + seqlen_info.seqlen_k_og;
Tensor gK = local_tile(domain_offset(make_coord(offset_k, _0{}), mK), select<1, 2>(TileShape_MNK{}), make_coord(_, _0{}));
Tensor gV = local_tile(domain_offset(make_coord(offset_k, _0{}), mV), select<2, 1>(TileShape_MNK_PV{}), make_coord(_, _0{}));
static constexpr int kBlockN = get<1>(TileShape_MNK{});
static constexpr int kHeadDim = get<2>(TileShape_MNK{});
int const seqlen_k_new = seqlen_info.seqlen_k_new;
using Rotary_t = Rotary<kBlockN, kHeadDim, NumMmaThreads, Element>;
Rotary_t rotary(params.ptr_rotary_cos, params.shape_rotary, params.stride_rotary_cos,
params.ptr_rotary_sin, params.stride_rotary_sin,
params.is_rotary_interleaved, thread_idx, seqlen_k_new,
seqlen_info.seqlen_rotary);
int const bidb_kv_idx = !is_varlen_k && !params.ptr_pagetable ? bidb_kv : 0;
using PagedKVManager_t = PagedKVManager<get<1>(TileShape_MNK{}), get<2>(TileShape_MNK{}), get<1>(TileShape_MNK_PV{}), NumMmaThreads, Element, true  , 2  >;
PagedKVManager_t paged_kv_manager(
params.ptr_pagetable, params.shape_pagetable, params.stride_pagetable,
params.ptr_K, params.shape_K, params.stride_K,
params.ptr_V, params.headdim_v, params.stride_V,
params.page_size_divmod, params.blockN_per_page_size_divmod,
bidb_kv, bidh_kv, thread_idx, seqlen_k_new, offset_k, bidb_kv_idx
);
if constexpr (UseSchedulerBarrier) {
if (flash::canonical_warp_group_idx_nosync() == 1) {
cutlass::arch::NamedBarrier::sync(2 * cutlass::NumThreadsPerWarpGroup, static_cast<uint32_t>(FwdNamedBarriers::WarpSchedulerWG1)  );
}
}
static_assert(std::is_same_v<GmemLayoutAtom, typename Rotary_t::LayoutAtom>);
static_assert(!PagedKVNonTMA || std::is_same_v<GmemLayoutAtom, typename PagedKVManager_t::GmemLayoutAtomKVCpAsync>);
GmemTiledCopyAppendKV gmem_tiled_copy_kv;
auto gmem_thr_copy_kv = gmem_tiled_copy_kv.get_thread_slice(thread_idx);
Tensor tKsK = gmem_thr_copy_kv.partition_S(sK);
Tensor tKgK = gmem_thr_copy_kv.partition_D(gK);
Tensor tVsV = gmem_thr_copy_kv.partition_S(sV);
Tensor tVgV = gmem_thr_copy_kv.partition_D(gV);
Tensor cK = cute::make_identity_tensor(select<1, 2>(TileShape_MNK{}));
Tensor tKcK = gmem_thr_copy_kv.partition_D(cK);
Tensor tKpK = make_tensor<bool>(make_shape(size<2>(tKsK)));
#pragma unroll
for (int k = 0; k < size(tKpK); ++k) { tKpK(k) = get<1>(tKcK(_0{}, _0{}, k)) < get<1>(params.shape_K); }
Tensor cV = cute::make_identity_tensor(select<2, 1>(TileShape_MNK_PV{}));
Tensor tVcV = cute::conditional_return<SameHeadDim>(tKcK, gmem_thr_copy_kv.partition_D(cV));
Tensor tVpV_ = make_tensor<bool>(make_shape(size<2>(tVsV)));
#pragma unroll
for (int k = 0; k < size(tVpV_); ++k) { tVpV_(k) = get<1>(tVcV(_0{}, _0{}, k)) < params.headdim_v; }
Tensor tVpV = cute::conditional_return<SameHeadDim>(tKpK, tVpV_);
auto store_K = [&] (int const n_block, auto const& smem_pipe_read) {
int const n_limit = std::min(seqlen_k_new - n_block * kBlockN, kBlockN);
if (get<1>(params.shape_rotary) <= 0) {
pipeline_k_new.consumer_wait(smem_pipe_read);
Tensor tKsK_cur = tKsK(_, _, _, smem_pipe_read.index());
if constexpr (!PagedKVNonTMA) {
Tensor tKgK_cur = tKgK(_, _, _, n_block);
flash::copy< false,  false,  false,  false>(
gmem_tiled_copy_kv, tKsK_cur, tKgK_cur, tKcK, tKpK, std::min(seqlen_k_new - n_block * kBlockN, kBlockN)
);
} else {
paged_kv_manager.store_K(n_block, tKsK_cur);
}
} else {
Tensor gK_cur = gK(_, _, n_block);
auto tPrKPtr = cute::conditional_return<PagedKVNonTMA>(paged_kv_manager.compute_K_ptr(), nullptr);
if (params.is_rotary_interleaved) {
auto [tRrCos, tRrSin] = rotary.template load_cos_sin<true  >(n_block);
pipeline_k_new.consumer_wait(smem_pipe_read);
rotary.template apply_K_interleaved<PagedKVNonTMA>(sK(_, _, smem_pipe_read.index()), gK_cur, tKpK, tRrCos, tRrSin, tPrKPtr, n_block);
} else {
auto [tRrCosCont, tRrSinCont] = rotary.template load_cos_sin<false  >(n_block);
pipeline_k_new.consumer_wait(smem_pipe_read);
rotary.template apply_K_contiguous<PagedKVNonTMA>(sK(_, _, smem_pipe_read.index()), gK_cur, tKpK, tRrCosCont, tRrSinCont, tPrKPtr, n_block, get<1>(params.shape_K));
}
}
cutlass::arch::fence_view_async_shared();
cutlass::arch::NamedBarrier::sync(cutlass::NumThreadsPerWarpGroup, static_cast<uint32_t>(FwdNamedBarriers::WarpSchedulerWG1) - 1 + flash::canonical_warp_group_idx_nosync()  );
pipeline_k_new.consumer_release(smem_pipe_read);
};
auto store_V = [&] (int const n_block, auto const& smem_pipe_read) {
pipeline_v_new.consumer_wait(smem_pipe_read);
int const n_limit = std::min(seqlen_k_new - n_block * kBlockN, kBlockN);
Tensor tVsV_cur = tVsV(_, _, _, smem_pipe_read.index());
if constexpr (!PagedKVNonTMA) {
Tensor tVgV_cur = tVgV(_, _, _, n_block);
flash::copy< false,  false,  false,  false>(
gmem_tiled_copy_kv, tVsV_cur, tVgV_cur, tVcV, tVpV, n_limit);
} else {
paged_kv_manager.store_V(n_block, tVsV_cur);
}
cutlass::arch::fence_view_async_shared();
cutlass::arch::NamedBarrier::sync(cutlass::NumThreadsPerWarpGroup, static_cast<uint32_t>(FwdNamedBarriers::WarpSchedulerWG1) - 1 + flash::canonical_warp_group_idx_nosync()  );
pipeline_v_new.consumer_release(smem_pipe_read);
};
#pragma unroll 1
for (int n_block = n_block_new_max - 1; n_block >= n_block_new_min; --n_block) {
if constexpr (PagedKVNonTMA) { paged_kv_manager.template load_page_table<true  >(n_block); }
store_K(n_block, smem_pipe_read);
store_V(n_block, smem_pipe_read);
++smem_pipe_read;
}
if constexpr (UseSchedulerBarrier) {
if (flash::canonical_warp_group_idx_nosync() == 1) {
cutlass::arch::NamedBarrier::arrive(2 * cutlass::NumThreadsPerWarpGroup, static_cast<uint32_t>(FwdNamedBarriers::WarpSchedulerWG1)  );
}
}
return true;
}
};
}
''',
    'mask.h': r'''/******************************************************************************
* Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
******************************************************************************/
#pragma once
#include <cute/tensor.hpp>
#include "cutlass/fast_math.h"
#include "utils.h"
namespace flash {
using namespace cute;
template <int kBlockM, int kBlockN, bool PackGQA, typename TiledMma, bool SwapAB=false>
struct Mask {
static_assert(!(PackGQA && SwapAB), "Cannot be both PackGQA and SwapAB");
int const thread_idx;
int const seqlen_q, seqlen_k;
int const window_size_left, window_size_right, sink_token_length;
cutlass::FastDivmod const attention_chunk_divmod;
cutlass::FastDivmod const qhead_per_khead_divmod;
CUTLASS_DEVICE
Mask(const int thread_idx, const int seqlen_q, const int seqlen_k,
const int window_size_left, const int window_size_right, const int sink_token_length,
cutlass::FastDivmod const &attention_chunk_divmod,
cutlass::FastDivmod const &qhead_per_khead_divmod)
: thread_idx(thread_idx)
, seqlen_q(seqlen_q)
, seqlen_k(seqlen_k)
, window_size_left(window_size_left)
, window_size_right(window_size_right)
, sink_token_length(sink_token_length)
, attention_chunk_divmod(attention_chunk_divmod)
, qhead_per_khead_divmod(qhead_per_khead_divmod)
{
};
template <bool Seqlenk_mask=false, bool Causal_mask=false, bool Local_mask=false,
typename Engine, typename Layout>
CUTLASS_DEVICE
void apply(Tensor<Engine, Layout> &tSrS, const int m_block, const int n_block) const {
static_assert(!(Causal_mask && Local_mask), "Cannot be both causal and local");
static_assert(Layout::rank == 3, "Only support 3D Tensor");
if (!Seqlenk_mask && !Causal_mask && !Local_mask) { return; }
auto thread_mma = TiledMma{}.get_thread_slice(thread_idx);
auto thread0_mma = TiledMma{}.get_thread_slice(_0{});
static constexpr int Row = !SwapAB ? 0 : 1, Col = !SwapAB ? 1 : 0;
Tensor cS = cute::make_identity_tensor(Shape<Int<!SwapAB ? kBlockM : kBlockN>, Int<!SwapAB ? kBlockN : kBlockM>>{});
Tensor tScS = thread_mma.partition_C(cS);
Tensor tSrS_rowcol = make_tensor(tSrS.data(), flash::convert_layout_acc_rowcol< SwapAB>(tSrS.layout()));
Tensor tScS_rowcol = make_tensor(tScS.data(), flash::convert_layout_acc_rowcol< SwapAB>(tScS.layout()));
Tensor t0ScS = thread0_mma.partition_C(cS);
Tensor t0ScS_rowcol = make_tensor(t0ScS.data(), flash::convert_layout_acc_rowcol< SwapAB>(t0ScS.layout()));
int const thread_col_offset = get<Col>(tScS_rowcol(_0{}, _0{}));
int const seqlenk_col_limit = seqlen_k - n_block * kBlockN - thread_col_offset;
if constexpr (!Causal_mask && !Local_mask) {
if constexpr (Seqlenk_mask) {
#pragma unroll
for (int n = 0; n < size<1>(tSrS_rowcol); ++n) {
if (int(get<Col>(t0ScS_rowcol(_0{}, n))) >= seqlenk_col_limit) {
#pragma unroll
for (int m = 0; m < size<0>(tSrS_rowcol); ++m) { tSrS_rowcol(m, n) = -INFINITY; }
}
}
}
} else {
if constexpr (!SwapAB) {
static constexpr int kMmaThreadsPerRow = size<0, 0>(typename TiledMma::AtomLayoutC_TV{});
static_assert(cutlass::NumThreadsPerWarp % kMmaThreadsPerRow == 0);
static_assert(!PackGQA || CUTE_STATIC_V(size<0>(tSrS_rowcol)) <= kMmaThreadsPerRow);
int mma_m_idx;
if constexpr (PackGQA) {
mma_m_idx = qhead_per_khead_divmod.divide(m_block * kBlockM + get<Row>(tScS_rowcol(thread_idx % kMmaThreadsPerRow, _0{})));
}
int const causal_row_offset = 1 + seqlen_k - n_block * kBlockN - seqlen_q - thread_col_offset;
if constexpr (Causal_mask) {
#pragma unroll
for (int m = 0; m < size<0>(tSrS_rowcol); ++m) {
int const row_idx = !PackGQA
? get<Row>(tScS_rowcol(m, _0{})) + m_block * kBlockM
:  __shfl_sync(0xffffffff, mma_m_idx, m % kMmaThreadsPerRow, kMmaThreadsPerRow);
int const col_limit_right = !Seqlenk_mask
? row_idx + causal_row_offset
: __viaddmin_s32(row_idx, causal_row_offset, seqlenk_col_limit);
#pragma unroll
for (int n = 0; n < size<1>(tSrS_rowcol); ++n) {
if (int(get<Col>(t0ScS_rowcol(_0{}, n))) >= col_limit_right) { tSrS_rowcol(m, n) = -INFINITY; }
}
}
} else {
int const local_row_offset_right = causal_row_offset + window_size_right;
int const local_row_offset_left = causal_row_offset - 1 - window_size_left;
int const col_limit_sink = sink_token_length - n_block * kBlockN;
#pragma unroll
for (int m = 0; m < size<0>(tSrS_rowcol); ++m) {
int const row_idx = !PackGQA
? get<Row>(tScS_rowcol(m, _0{})) + m_block * kBlockM
:  __shfl_sync(0xffffffff, mma_m_idx, m % kMmaThreadsPerRow, kMmaThreadsPerRow);
int col_limit_right = !Seqlenk_mask
? row_idx + local_row_offset_right
: __viaddmin_s32(row_idx, local_row_offset_right, seqlenk_col_limit);
int col_limit_left = row_idx + local_row_offset_left;
if (attention_chunk_divmod.divisor > 0) {
int col_limit_left_chunk = flash::round_down(attention_chunk_divmod, row_idx + seqlen_k - seqlen_q) - n_block * kBlockN - thread_col_offset;
col_limit_left = std::max(col_limit_left, col_limit_left_chunk);
col_limit_right = std::min(col_limit_right, col_limit_left_chunk + attention_chunk_divmod.divisor);
}
#pragma unroll
for (int n = 0; n < size<1>(tSrS_rowcol); ++n) {
int const col_idx = int(get<Col>(t0ScS_rowcol(m, n)));
if (col_idx >= col_limit_right || (col_idx < col_limit_left && col_idx >= col_limit_sink)) { tSrS_rowcol(m, n) = -INFINITY; }
}
}
}
} else {
int const thread_row_offset = get<Row>(tScS_rowcol(_0{}, _0{}));
int const causal_row_offset = seqlenk_col_limit - seqlen_q + m_block * kBlockM + thread_row_offset;
if constexpr (Causal_mask) {
#pragma unroll
for (int n = 0; n < size<1>(tSrS_rowcol); ++n) {
int const col0 = int(get<Col>(t0ScS_rowcol(_0{}, n)));
int const row_limit_top = col0 >= seqlenk_col_limit ? kBlockM : col0 - causal_row_offset;
#pragma unroll
for (int m = 0; m < size<0>(tSrS_rowcol); ++m) {
if (int(get<Row>(t0ScS_rowcol(m, _0{}))) < row_limit_top) { tSrS_rowcol(m, n) = -INFINITY; }
}
}
} else {
int const col_limit_sink = sink_token_length - n_block * kBlockN - thread_col_offset;
#pragma unroll
for (int n = 0; n < size<1>(tSrS_rowcol); ++n) {
int const col0 = int(get<Col>(t0ScS_rowcol(_0{}, n)));
int const row_limit_top = col0 >= seqlenk_col_limit ? kBlockM : col0 - causal_row_offset - window_size_right;
int const row_limit_bot = col0 < col_limit_sink ? kBlockM : col0 - causal_row_offset + window_size_left;
#pragma unroll
for (int m = 0; m < size<0>(tSrS_rowcol); ++m) {
int const row_idx = int(get<Row>(t0ScS_rowcol(m, _0{})));
if (row_idx < row_limit_top || row_idx > row_limit_bot) { tSrS_rowcol(m, n) = -INFINITY; }
}
}
}
}
}
};
};
}
''',
    'named_barrier.hpp': r'''/******************************************************************************
* Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
******************************************************************************/
#pragma once
#include "cutlass/arch/barrier.h"
namespace flash {
CUTLASS_DEVICE
static void named_barrier_sync(uint32_t num_threads, uint32_t barrier_id_) {
static constexpr uint32_t ReservedNamedBarrierCount = static_cast<uint32_t>(cutlass::arch::ReservedNamedBarriers::FirstUserBarrier);
uint32_t barrier_id = barrier_id_ + ReservedNamedBarrierCount;
asm volatile("bar.sync %0, %1;" : : "r"(barrier_id), "r"(num_threads));
cutlass::arch::synclog_emit_named_barrier_arrive_and_wait(__LINE__, num_threads, barrier_id);
}
CUTLASS_DEVICE
static void named_barrier_sync(uint32_t num_threads, cutlass::arch::ReservedNamedBarriers reserved_named_barriers) {
uint32_t barrier_id = static_cast<uint32_t>(reserved_named_barriers);
asm volatile("bar.sync %0, %1;" : : "r"(barrier_id), "r"(num_threads));
cutlass::arch::synclog_emit_named_barrier_arrive_and_wait(__LINE__, num_threads, barrier_id);
}
CUTLASS_DEVICE
static void named_barrier_arrive(uint32_t num_threads, uint32_t barrier_id_) {
static constexpr uint32_t ReservedNamedBarrierCount = static_cast<uint32_t>(cutlass::arch::ReservedNamedBarriers::FirstUserBarrier);
uint32_t barrier_id = barrier_id_ + ReservedNamedBarrierCount;
cutlass::arch::synclog_emit_named_barrier_arrive(__LINE__, num_threads, barrier_id);
asm volatile("bar.arrive %0, %1;" : : "r"(barrier_id), "r"(num_threads));
}
CUTLASS_DEVICE
static void named_barrier_arrive(uint32_t num_threads, cutlass::arch::ReservedNamedBarriers reserved_named_barriers) {
uint32_t barrier_id = static_cast<uint32_t>(reserved_named_barriers);
cutlass::arch::synclog_emit_named_barrier_arrive(__LINE__, num_threads, barrier_id);
asm volatile("bar.arrive %0, %1;" : : "r"(barrier_id), "r"(num_threads));
}
enum class FwdNamedBarriers {
QueryEmpty = 0,
WarpSchedulerWG1 = 1,
WarpSchedulerWG2 = 2,
WarpSchedulerWG3 = 3,
AppendKV = 4,
QueryRotated = 5,
PFull = 6,
PEmpty = 7,
};
enum class BwdNamedBarriers {
KVEmpty = 0,
PdS = 1,
dQEmptyWG1 = 2,
dQEmptyWG2 = 3,
dQEmptyWG3 = 4,
dQFullWG1 = 5,
dQFullWG2 = 6,
dQFullWG3 = 7,
};
}
''',
    'pack_gqa.h': r'''/******************************************************************************
* Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
******************************************************************************/
#pragma once
#include <cute/tensor.hpp>
#include "cutlass/fast_math.h"
#include "utils.h"
namespace flash {
using namespace cute;
template <int kBlockM, int kHeadDim, int NumThreads, typename Element>
struct PackGQAManager {
static constexpr int kGmemElemsPerLoad = sizeof(cute::uint128_t) / sizeof(Element);
static constexpr int kGmemElemsPerStore = kGmemElemsPerLoad;
static_assert(kHeadDim % kGmemElemsPerLoad == 0, "Headdim must be a multiple of kGmemElemsPerLoad");
static constexpr int kBytePerRow = kHeadDim * sizeof(Element);
static constexpr int kBlockKGmem = (kBytePerRow % 128 == 0 ? 128 : (kBytePerRow % 64 == 0 ? 64 : 32)) / sizeof(Element);
static constexpr int kGmemThreadsPerRow = kBlockKGmem / kGmemElemsPerLoad;
static_assert(NumThreads % kGmemThreadsPerRow == 0, "NumThreads must be a multiple of kGmemThreadsPerRow");
static_assert(cutlass::NumThreadsPerWarp % kGmemThreadsPerRow == 0, "kGmemThreadsPerRow must divide NumThreadsPerWarp");
using GmemCopyAtomCpAsync = cute::Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<uint128_t>, Element>;
using GmemLayoutAtom = Layout<Shape <Int<NumThreads / kGmemThreadsPerRow>, Int<kGmemThreadsPerRow>>,
Stride<Int<kGmemThreadsPerRow>, _1>>;
using GmemTiledCopyQCpAsync = decltype(
make_tiled_copy(GmemCopyAtomCpAsync{},
GmemLayoutAtom{},
Layout<Shape<_1, Int<kGmemElemsPerLoad>>>{}));
using GmemTiledCopyO = decltype(
make_tiled_copy(Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element>{},
GmemLayoutAtom{},
Layout<Shape<_1, Int<kGmemElemsPerStore>>>{}));
template <int NumThreadsPerRow=kGmemThreadsPerRow, typename Engine, typename Layout, typename TensorC>
CUTLASS_DEVICE
static auto
compute_ptr(Tensor<Engine, Layout> &tensor, TensorC const &tRows,
cutlass::FastDivmod const &qhead_per_khead_divmod, int const thread_idx, int const m_block) {
static constexpr int NumPtrPerThread = cute::ceil_div(CUTE_STATIC_V(cute::size(tRows)), NumThreadsPerRow);
using TensorType = typename Engine::value_type;
Tensor tPrPtr = make_tensor<TensorType const*>(Shape<Int<NumPtrPerThread>>{});
#pragma unroll
for (int i = 0; i < NumPtrPerThread; ++i) {
int const row = i * NumThreads + get<0>(tRows(thread_idx % NumThreadsPerRow));
int const idx = m_block * kBlockM + row;
int m_idx, h_idx;
m_idx = qhead_per_khead_divmod.divmod(h_idx, idx);
tPrPtr[i] = &tensor(make_coord(make_coord(h_idx, m_idx)));
}
return tPrPtr;
}
template <typename TensormQ, typename TensorsQ>
CUTLASS_DEVICE
static void
load_Q(TensormQ const &mQ,
TensorsQ &sQ,
cutlass::FastDivmod const &qhead_per_khead_divmod,
int const thread_idx, int const seqlen_q, int const m_block
)
{
GmemTiledCopyQCpAsync gmem_tiled_copy_Q_cp_async;
auto gmem_thr_copy_Q_cp_async = gmem_tiled_copy_Q_cp_async.get_thread_slice(thread_idx);
Tensor cQ = make_identity_tensor(make_shape(size<0>(sQ), size<1>(sQ)));
Tensor tQcQ = gmem_thr_copy_Q_cp_async.partition_S(cQ);
Tensor tQsQ = gmem_thr_copy_Q_cp_async.partition_D(sQ);
Tensor tQpQ = make_tensor<bool>(make_shape(size<2>(tQsQ)));
#pragma unroll
for (int k = 0; k < size(tQpQ); ++k) { tQpQ(k) = get<1>(tQcQ(_0{}, _0{}, k)) < size<1>(mQ); }
Tensor mQ_0 = mQ(_, _0{});
Tensor tQcQ_row = tQcQ(_0{}, _, _0{});
Tensor tPrQPtr = compute_ptr(mQ_0, tQcQ_row, qhead_per_khead_divmod, thread_idx, m_block);
int const qhead_per_khead = qhead_per_khead_divmod.divisor;
#pragma unroll
for (int m = 0; m < size<1>(tQsQ); ++m) {
int idx = m_block * kBlockM + get<0>(tQcQ(_0{}, m, _0{}));
Element const* q_ptr = reinterpret_cast<Element const*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrQPtr(m / kGmemThreadsPerRow)), m % kGmemThreadsPerRow, kGmemThreadsPerRow));
if (idx < seqlen_q * qhead_per_khead) {
Tensor mQ_cur = make_tensor(make_gmem_ptr(q_ptr), Shape<Int<kHeadDim>>{});
Tensor mQ_cur_copy = cute::tiled_divide(mQ_cur, Shape<Int<kGmemElemsPerLoad>>{});
#pragma unroll
for (int k = 0; k < size<2>(tQsQ); ++k) {
int ki = get<1>(tQcQ(_0{}, _0{}, k)) / kGmemElemsPerLoad;
cute::copy(gmem_tiled_copy_Q_cp_async.with(tQpQ(k)), mQ_cur_copy(_, ki), tQsQ(_, m, k));
}
}
}
};
template <typename TensormLSE, typename TensorsLSE, typename TiledMma>
CUTLASS_DEVICE
static void
store_LSE(TensormLSE &mLSE,
TensorsLSE const &tLSErLSE,
TiledMma tiled_mma,
cutlass::FastDivmod const &qhead_per_khead_divmod,
int const thread_idx, int const seqlen_o, int const m_block
)
{
Tensor caccO = cute::make_identity_tensor(Shape<Int<kBlockM>, Int<kHeadDim>>{});
auto thread_mma = tiled_mma.get_thread_slice(thread_idx);
Tensor taccOcO = thread_mma.partition_C(caccO);
Tensor taccOcO_row = make_tensor(taccOcO.data(), flash::convert_layout_acc_rowcol(taccOcO.layout()))(_, _0{});
CUTE_STATIC_ASSERT_V(size(tLSErLSE) == size(taccOcO_row));
static constexpr int kMmaThreadsPerRow = size<0, 0>(typename TiledMma::AtomLayoutC_TV{});
static_assert(cutlass::NumThreadsPerWarp % kMmaThreadsPerRow == 0);
static_assert(CUTE_STATIC_V(size(tLSErLSE)) <= kMmaThreadsPerRow);
static_assert(CUTE_STATIC_V(size(taccOcO_row)) <= kMmaThreadsPerRow);
Tensor tPrLSEPtr = compute_ptr<kMmaThreadsPerRow>(mLSE, taccOcO_row, qhead_per_khead_divmod, thread_idx, m_block);
static_assert(CUTE_STATIC_V(size(tPrLSEPtr)) == 1);
int const qhead_per_khead = qhead_per_khead_divmod.divisor;
#pragma unroll
for (int mi = 0; mi < size(tLSErLSE); ++mi) {
int const row = m_block * kBlockM + get<0>(taccOcO_row(mi));
float* ptr_LSE_cur = reinterpret_cast<float*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrLSEPtr[0]), mi % kMmaThreadsPerRow, kMmaThreadsPerRow));
if (get<1>(taccOcO_row(_0{})) == 0 && row < seqlen_o * qhead_per_khead) {
*ptr_LSE_cur = tLSErLSE(mi);
}
}
};
template <typename TensormO, typename TensorrO>
CUTLASS_DEVICE
static void
store_O(TensormO &mO,
TensorrO const &tOrO,
cutlass::FastDivmod const &qhead_per_khead_divmod,
int const thread_idx, int const seqlen_o, int const m_block
)
{
GmemTiledCopyO gmem_tiled_copy_O;
auto gmem_thr_copy_O = gmem_tiled_copy_O.get_thread_slice(thread_idx);
Tensor cO = make_identity_tensor(Shape<Int<kBlockM>, Int<kHeadDim>>{});
Tensor tOcO = gmem_thr_copy_O.partition_D(cO);
Tensor tOpO = make_tensor<bool>(make_shape(size<2>(tOcO)));
#pragma unroll
for (int k = 0; k < size(tOpO); ++k) { tOpO(k) = get<1>(tOcO(_0{}, _0{}, k)) < size<1>(mO); }
Tensor mO_0 = mO(_, _0{});
Tensor tOcO_row = tOcO(_0{}, _, _0{});
Tensor tPrOPtr = compute_ptr(mO_0, tOcO_row, qhead_per_khead_divmod, thread_idx, m_block);
int const qhead_per_khead = qhead_per_khead_divmod.divisor;
#pragma unroll
for (int m = 0; m < size<1>(tOrO); ++m) {
int idx = m_block * kBlockM + get<0>(tOcO(_0{}, m, _0{}));
Element* o_ptr = reinterpret_cast<Element*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrOPtr(m / kGmemThreadsPerRow)), m % kGmemThreadsPerRow, kGmemThreadsPerRow));
if (idx < seqlen_o * qhead_per_khead) {
Tensor mO_cur = make_tensor(make_gmem_ptr(o_ptr), Shape<Int<kHeadDim>>{});
Tensor mO_cur_copy = cute::tiled_divide(mO_cur, Shape<Int<kGmemElemsPerStore>>{});
#pragma unroll
for (int k = 0; k < size<2>(tOrO); ++k) {
int ki = get<1>(tOcO(_0{}, _0{}, k)) / kGmemElemsPerStore;
if (tOpO(k)) {
cute::copy(gmem_tiled_copy_O, tOrO(_, m, k), mO_cur_copy(_, ki));
}
}
}
}
};
template <typename TensormO, typename TensorrO, typename TiledMma>
CUTLASS_DEVICE
static void
store_O_direct(TensormO &mO,
TensorrO const &tOrO,
TiledMma tiled_mma,
cutlass::FastDivmod const &qhead_per_khead_divmod,
int const thread_idx, int const seqlen_o, int const m_block
)
{
static constexpr int kGmemElemsPerStoreDirect = 2;
cute::Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element> gmem_copy_direct;
Tensor tOrO_rowcol = make_tensor(tOrO.data(), flash::convert_layout_acc_rowcol(tOrO.layout()));
Tensor tOrO_copy = cute::tiled_divide(tOrO_rowcol, Shape<_1, Int<kGmemElemsPerStoreDirect>>{});
Tensor caccO = cute::make_identity_tensor(Shape<Int<kBlockM>, Int<kHeadDim>>{});
auto thread_mma = tiled_mma.get_thread_slice(thread_idx);
Tensor taccOcO = thread_mma.partition_C(caccO);
Tensor taccOcO_rowcol = make_tensor(taccOcO.data(), flash::convert_layout_acc_rowcol(taccOcO.layout()));
Tensor taccOcO_row = taccOcO_rowcol(_, _0{});
Tensor taccOcO_col = taccOcO_rowcol(_0{}, _);
static constexpr int kMmaThreadsPerRow = size<0, 0>(typename TiledMma::AtomLayoutC_TV{});
static_assert(cutlass::NumThreadsPerWarp % kMmaThreadsPerRow == 0);
static_assert(CUTE_STATIC_V(size(taccOcO_row)) <= kMmaThreadsPerRow);
Tensor mO_0 = mO(_, _0{});
Tensor tPrOPtr = compute_ptr<kMmaThreadsPerRow>(mO_0, taccOcO_row, qhead_per_khead_divmod, thread_idx, m_block);
static_assert(CUTE_STATIC_V(size(tPrOPtr)) == 1);
int const qhead_per_khead = qhead_per_khead_divmod.divisor;
#pragma unroll
for (int m = 0; m < size<1>(tOrO_copy); ++m) {
int row = m_block * kBlockM + get<0>(taccOcO_row(m));
Element* o_ptr = reinterpret_cast<Element*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrOPtr[0]), m % kMmaThreadsPerRow, kMmaThreadsPerRow));
if (row < seqlen_o * qhead_per_khead) {
Tensor mO_cur = make_tensor(make_gmem_ptr(o_ptr), Shape<Int<kHeadDim>>{});
Tensor mO_cur_copy = cute::tiled_divide(mO_cur, Shape<Int<kGmemElemsPerStoreDirect>>{});
#pragma unroll
for (int k = 0; k < size<2>(tOrO_copy); ++k) {
int col = get<1>(taccOcO_col(k * kGmemElemsPerStoreDirect));
if (col < size<1>(mO)) {
cute::copy(gmem_copy_direct, tOrO_copy(_, m, k), mO_cur_copy(_, col / kGmemElemsPerStoreDirect));
}
}
}
}
};
};
}
''',
    'paged_kv.h': r'''/******************************************************************************
* Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
******************************************************************************/
#pragma once
#include <cute/tensor.hpp>
#include "cutlass/fast_math.h"
#include "utils.h"
namespace flash {
using namespace cute;
template <int kBlockN, int kHeadDim, int kHeadDimV, int NumThreads, typename Element, bool KV_Same_Iter=false, int LoadsPerRow_LB=1>
struct PagedKVManager {
static constexpr bool SameHeadDim = (kHeadDim == kHeadDimV);
static constexpr int kHeadDimGCD = cute::gcd(kHeadDim, kHeadDimV);
static constexpr int kGmemElemsPerLoad = sizeof(cute::uint128_t) / sizeof(Element);
static_assert(kHeadDimGCD % kGmemElemsPerLoad == 0, "Headdim and HeaddimV must be a multiple of kGmemElemsPerLoad");
static_assert(kHeadDimGCD % LoadsPerRow_LB == 0, "Headdim and HeaddimV must be a multiple of LoadsPerRow_LB");
static constexpr int kBytePerRow = kHeadDimGCD / LoadsPerRow_LB * sizeof(Element);
static constexpr int kBlockKGmem = (kBytePerRow % 128 == 0 ? 128 : (kBytePerRow % 64 == 0 ? 64 : 32)) / sizeof(Element);
static constexpr int kGmemThreadsPerRow = kBlockKGmem / kGmemElemsPerLoad;
static_assert(NumThreads % kGmemThreadsPerRow == 0, "NumThreads must be a multiple of kGmemThreadsPerRow");
static_assert(cutlass::NumThreadsPerWarp % kGmemThreadsPerRow == 0, "kGmemThreadsPerRow must divide NumThreadsPerWarp");
using GmemCopyAtomCpAsync = cute::Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<uint128_t>, Element>;
using GmemLayoutAtomKVCpAsync = Layout<Shape <Int<NumThreads / kGmemThreadsPerRow>, Int<kGmemThreadsPerRow>>,
Stride<Int<kGmemThreadsPerRow>, _1>>;
using GmemTiledCopyKVCpAsync = decltype(
make_tiled_copy(GmemCopyAtomCpAsync{},
GmemLayoutAtomKVCpAsync{},
Layout<Shape<_1, Int<kGmemElemsPerLoad>>>{}));
using GmemTiledCopyKVStore = decltype(
make_tiled_copy(Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element>{},
GmemLayoutAtomKVCpAsync{},
Layout<Shape<_1, Int<kGmemElemsPerLoad>>>{}));
using ShapeKV = cute::Shape<int32_t, int32_t, int32_t, int32_t>;
using StrideKV = cute::Stride<int64_t, _1, int64_t, int64_t>;
using ShapePageTable = cute::Shape<int32_t, int32_t>;
using StridePageTable = cute::Stride<int64_t, _1>;
using TensorPageTable = decltype(make_tensor(make_gmem_ptr(static_cast<int const*>(nullptr)), ShapePageTable{}, StridePageTable{})(int(0), _));
using TensorKV = decltype(make_tensor(make_gmem_ptr(static_cast<Element*>(nullptr)), ShapeKV{}, StrideKV{})(_, _, int(0), _));
using GmemThrCopyKVCpAsync = decltype(GmemTiledCopyKVCpAsync{}.get_thread_slice(int(0)));
using TensortKcK = decltype(GmemTiledCopyKVCpAsync{}.get_thread_slice(int(0)).partition_D(cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDim>>{})));
using TensortKpK = decltype(make_tensor<bool>(make_shape(size<1>(TensortKcK{}), size<2>(TensortKcK{})), Stride<_0, _1>{}));
using TensortVcV = decltype(GmemTiledCopyKVCpAsync{}.get_thread_slice(int(0)).partition_D(cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDimV>>{})));
using TensortVpV = decltype(make_tensor<bool>(make_shape(size<1>(TensortVcV{}), size<2>(TensortVcV{})), Stride<_0, _1>{}));
static_assert(CUTE_STATIC_V(size<1>(TensortKcK{})) == CUTE_STATIC_V(size<1>(TensortVcV{})));
static constexpr int kPageEntryPerThread = cute::ceil_div(size<1>(TensortKcK{}), kGmemThreadsPerRow);
using TensorPageOffset = decltype(make_tensor<cute::tuple<int, int>>(Shape<Int<kPageEntryPerThread>>{}));
using TensorKVPtr = decltype(make_tensor<Element*>(Shape<Int<kPageEntryPerThread>>{}));
GmemTiledCopyKVCpAsync gmem_tiled_copy_kv;
cutlass::FastDivmod const &page_size_divmod;
cutlass::FastDivmod const &blockN_per_page_size_divmod;
int const thread_idx;
int const seqlen_k;
int const leftpad_k;
int const* const ptr_page_table;
GmemThrCopyKVCpAsync const gmem_thr_copy_kv;
TensorPageTable mPageTable;
TensorKV mK_paged, mV_paged;
TensortKpK tKpK;
TensortVpV tVpV;
TensorPageOffset tPrPageOffset;
TensorKVPtr tPrVPtr;
TensorPageOffset tPrPageNext;
int const bidb_a87;
int bidb_kv_idx, bidb_kv_idx_prev, n_block_idx, n_block_idx_prev;
CUTLASS_DEVICE
PagedKVManager(int const* const ptr_page_table_,
ShapePageTable const &shape_pagetable, StridePageTable const &stride_pagetable,
Element* const ptr_K, ShapeKV const &shape_K, StrideKV const &stride_K,
Element* const ptr_V, int const headdim_v, StrideKV const &stride_V,
cutlass::FastDivmod const &page_size_divmod,
cutlass::FastDivmod const &blockN_per_page_size_divmod,
int const bidb, int const bidh, int const thread_idx, int const seqlen_k, int const leftpad_k,
int bidb_kv_idx
)
: page_size_divmod(page_size_divmod)
, blockN_per_page_size_divmod(blockN_per_page_size_divmod)
, thread_idx(thread_idx)
, seqlen_k(seqlen_k)
, leftpad_k(leftpad_k)
, ptr_page_table(ptr_page_table_)
, gmem_thr_copy_kv(gmem_tiled_copy_kv.get_thread_slice(thread_idx))
, bidb_a87(bidb)
, bidb_kv_idx(bidb_kv_idx)
, bidb_kv_idx_prev(bidb_kv_idx)
{
mPageTable = make_tensor(make_gmem_ptr(ptr_page_table), shape_pagetable, stride_pagetable)(bidb, _);
mK_paged = make_tensor(make_gmem_ptr(ptr_K), shape_K, stride_K)(_, _, bidh, _);
auto shape_V = make_shape(get<0>(shape_K), headdim_v, get<2>(shape_K), get<3>(shape_K));
mV_paged = make_tensor(make_gmem_ptr(ptr_V), shape_V, stride_V)(_, _, bidh, _);
tKpK = make_tensor<bool>(make_shape(size<1>(TensortKcK{}), size<2>(TensortKcK{})), Stride<_0, _1>{});
Tensor cK = cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDim>>{});
Tensor tKcK = gmem_thr_copy_kv.partition_S(cK);
#pragma unroll
for (int k = 0; k < size<1>(tKpK); ++k) { tKpK(_0{}, k) = get<1>(tKcK(_0{}, _0{}, k)) < get<1>(shape_K); }
Tensor tVpV_ = make_tensor<bool>(make_shape(size<1>(TensortVcV{}), size<2>(TensortVcV{})), Stride<_0, _1>{});
Tensor cV = cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDimV>>{});
Tensor tVcV = gmem_thr_copy_kv.partition_S(cV);
#pragma unroll
for (int k = 0; k < size<1>(tVpV_); ++k) { tVpV_(_0{}, k) = get<1>(tVcV(_0{}, _0{}, k)) < get<1>(shape_V); }
tVpV = cute::conditional_return<SameHeadDim>(tKpK, tVpV_);
};
template <bool Seqlenk_mask=false, bool First_iter=false>
CUTLASS_DEVICE
void load_page_table(const int n_block) {
#pragma unroll
for (int i = 0; i < kPageEntryPerThread; ++i) {
int const row = i * NumThreads + (thread_idx % kGmemThreadsPerRow) * (NumThreads / kGmemThreadsPerRow) + (thread_idx / kGmemThreadsPerRow);
int const row_idx = n_block * kBlockN + row;
int page_idx, page_offset;
page_idx = page_size_divmod.divmod(page_offset, row_idx + leftpad_k);
int const page = ((i + 1) * NumThreads <= kBlockN || row < kBlockN) && (!Seqlenk_mask || row_idx < seqlen_k) ? mPageTable[page_idx] : 0;
tPrPageOffset[i] = {page, page_offset};
}
if constexpr (First_iter && !KV_Same_Iter) { compute_V_ptr(); }
};
CUTLASS_DEVICE
int pt_row(int i) const {
return i * NumThreads + (thread_idx % kGmemThreadsPerRow) * (NumThreads / kGmemThreadsPerRow) + (thread_idx / kGmemThreadsPerRow);
}
CUTLASS_DEVICE
void prefetch_page_table(const int n_block) {
#pragma unroll
for (int i = 0; i < kPageEntryPerThread; ++i) {
int const row = pt_row(i);
int const row_idx = n_block * kBlockN + row;
int page_offset;
int const page_idx = page_size_divmod.divmod(page_offset, row_idx + leftpad_k);
int const page = ((i + 1) * NumThreads <= kBlockN || row < kBlockN) && row_idx < seqlen_k ? mPageTable[page_idx] : 0;
tPrPageNext[i] = {page, page_offset};
}
}
CUTLASS_DEVICE
void commit_prefetch() {
#pragma unroll
for (int i = 0; i < kPageEntryPerThread; ++i) { tPrPageOffset[i] = tPrPageNext[i]; }
}
static constexpr int kStageBlocks = 16;
static constexpr int kStageBatch = 8;
CUTLASS_DEVICE
void stage_page_table(const int n_lo, const int count, int* sPT) {
#pragma unroll 1
for (int j0 = 0; j0 < count; j0 += kStageBatch) {
int v[kStageBatch][kPageEntryPerThread];
#pragma unroll
for (int j = 0; j < kStageBatch; ++j) {
#pragma unroll
for (int i = 0; i < kPageEntryPerThread; ++i) {
int const row = pt_row(i);
int const row_idx = (n_lo + j0 + j) * kBlockN + row;
int page_offset;
int const page_idx = page_size_divmod.divmod(page_offset, row_idx + leftpad_k);
v[j][i] = j0 + j < count && ((i + 1) * NumThreads <= kBlockN || row < kBlockN) && row_idx < seqlen_k ? mPageTable[page_idx] : 0;
}
}
#pragma unroll
for (int j = 0; j < kStageBatch; ++j) {
#pragma unroll
for (int i = 0; i < kPageEntryPerThread; ++i) {
if (j0 + j < count) { sPT[((j0 + j) * kPageEntryPerThread + i) * NumThreads + thread_idx] = v[j][i]; }
}
}
}
}
CUTLASS_DEVICE
void load_page_table_staged(const int n_block, const int n_lo, int const* sPT) {
#pragma unroll
for (int i = 0; i < kPageEntryPerThread; ++i) {
int const row_idx = n_block * kBlockN + pt_row(i);
int page_offset;
page_size_divmod.divmod(page_offset, row_idx + leftpad_k);
tPrPageOffset[i] = {sPT[((n_block - n_lo) * kPageEntryPerThread + i) * NumThreads + thread_idx], page_offset};
}
}
CUTLASS_DEVICE
void load_page_table_identity(const int n_block) {
#pragma unroll
for (int i = 0; i < kPageEntryPerThread; ++i) {
int const row_idx = n_block * kBlockN + pt_row(i);
int page_offset;
int const page_idx = page_size_divmod.divmod(page_offset, row_idx + leftpad_k);
tPrPageOffset[i] = {bidb_a87 * 2048 + page_idx, page_offset};
}
}
template <bool First_iter=false>
CUTLASS_DEVICE
void load_page_table_TMA(const int n_block) {
if (ptr_page_table) {
bidb_kv_idx = mPageTable[blockN_per_page_size_divmod.divmod(n_block_idx, n_block)];
} else {
n_block_idx = n_block;
}
if constexpr (First_iter && !KV_Same_Iter) {
bidb_kv_idx_prev = bidb_kv_idx;
n_block_idx_prev = n_block_idx;
}
};
CUTLASS_DEVICE
cute::tuple<int, int> get_indices_for_K_TMA() {
return {n_block_idx, bidb_kv_idx};
};
CUTLASS_DEVICE
cute::tuple<int, int> get_indices_for_V_TMA() {
if constexpr (KV_Same_Iter) {
return {n_block_idx, bidb_kv_idx};
} else {
cute::tuple<int, int> const indices = {n_block_idx_prev, bidb_kv_idx_prev};
bidb_kv_idx_prev = bidb_kv_idx;
n_block_idx_prev = n_block_idx;
return indices;
}
};
CUTLASS_DEVICE
TensorKVPtr compute_K_ptr() {
Tensor tPrKPtr = make_tensor<Element*>(Shape<Int<kPageEntryPerThread>>{});
#pragma unroll
for (int i = 0; i < kPageEntryPerThread; ++i) {
auto [page, page_offset] = tPrPageOffset[i];
tPrKPtr[i] = &mK_paged(page_offset, _0{}, page);
}
return tPrKPtr;
};
CUTLASS_DEVICE
void compute_V_ptr() {
#pragma unroll
for (int i = 0; i < kPageEntryPerThread; ++i) {
auto [page, page_offset] = tPrPageOffset[i];
tPrVPtr[i] = &mV_paged(page_offset, _0{}, page);
}
};
template <bool Seqlenk_mask=false, typename TensorK>
CUTLASS_DEVICE
void load_K(const int n_block, TensorK &&sK) {
static constexpr bool EvenN = kBlockN % CUTE_STATIC_V(shape<0>(GmemLayoutAtomKVCpAsync{})) == 0;
Tensor tPrKPtr = compute_K_ptr();
auto gmem_thr0_copy_kv = gmem_tiled_copy_kv.get_thread_slice(_0{});
Tensor tKsK = gmem_thr_copy_kv.partition_D(sK);
Tensor cK = cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDim>>{});
Tensor tKcK = gmem_thr_copy_kv.partition_S(cK);
Tensor t0KcK = gmem_thr0_copy_kv.partition_S(cK);
int const seqlenk_row_limit = -int(get<0>(tKcK(_0{}, _0{}, _0{}))) + (EvenN
? seqlen_k - n_block * kBlockN
: (!Seqlenk_mask ? kBlockN : std::min(seqlen_k - n_block * kBlockN, kBlockN)));
#pragma unroll
for (int m = 0; m < size<1>(tKsK); ++m) {
bool const should_load = EvenN
? (!Seqlenk_mask || get<0>(t0KcK(_0{}, m, _0{})) < seqlenk_row_limit)
: get<0>(t0KcK(_0{}, m, _0{})) < seqlenk_row_limit;
Element const* k_ptr = reinterpret_cast<Element const*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrKPtr(m / kGmemThreadsPerRow)), (m % kGmemThreadsPerRow), kGmemThreadsPerRow));
Tensor mK_paged_cur = make_tensor(make_gmem_ptr(k_ptr), Shape<Int<kHeadDim>>{});
Tensor mK_paged_cur_copy = cute::tiled_divide(mK_paged_cur, Shape<Int<kGmemElemsPerLoad>>{});
if (should_load) {
#pragma unroll
for (int k = 0; k < size<2>(tKsK); ++k) {
int const ki = get<1>(tKcK(_0{}, _0{}, k)) / kGmemElemsPerLoad;
cute::copy(gmem_tiled_copy_kv.with(tKpK(_0{}, k)), mK_paged_cur_copy(_, ki), tKsK(_, m, k));
}
}
}
};
template <bool Seqlenk_mask=false, typename TensorV>
CUTLASS_DEVICE
void load_V(const int n_block, TensorV &&sV) {
static constexpr bool EvenN = kBlockN % CUTE_STATIC_V(shape<0>(GmemLayoutAtomKVCpAsync{})) == 0;
if constexpr (KV_Same_Iter) { compute_V_ptr(); }
auto gmem_thr0_copy_kv = gmem_tiled_copy_kv.get_thread_slice(_0{});
Tensor tVsV = gmem_thr_copy_kv.partition_D(sV);
Tensor cV = cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDimV>>{});
Tensor tVcV = gmem_thr_copy_kv.partition_S(cV);
Tensor t0VcV = gmem_thr0_copy_kv.partition_S(cV);
int const seqlenk_row_limit = seqlen_k - n_block * kBlockN - get<0>(tVcV(_0{}, _0{}, _0{}));
#pragma unroll
for (int m = 0; m < size<1>(tVsV); ++m) {
if (EvenN || m < size<1>(tVsV) - 1 || get<0>(tVcV(_0{}, m, _0{})) < kBlockN) {
bool const should_load = !Seqlenk_mask || get<0>(t0VcV(_0{}, m, _0{})) < seqlenk_row_limit;
Element const* v_ptr = reinterpret_cast<Element const*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrVPtr(m / kGmemThreadsPerRow)), m % kGmemThreadsPerRow, kGmemThreadsPerRow));
Tensor mV_paged_cur = make_tensor(make_gmem_ptr(v_ptr), Shape<Int<kHeadDimV>>{});
Tensor mV_paged_cur_copy = cute::tiled_divide(mV_paged_cur, Shape<Int<kGmemElemsPerLoad>>{});
#pragma unroll
for (int k = 0; k < size<2>(tVsV); ++k) {
int const ki = get<1>(tVcV(_0{}, _0{}, k)) / kGmemElemsPerLoad;
cute::copy(gmem_tiled_copy_kv.with(tVpV(_0{}, k) && should_load), mV_paged_cur_copy(_, ki), tVsV(_, m, k));
}
}
}
if constexpr (!KV_Same_Iter) { compute_V_ptr(); }
};
template <typename TensorK>
CUTLASS_DEVICE
void store_K(const int n_block, TensorK &&tKrK) {
Tensor tPrKPtr = compute_K_ptr();
auto gmem_thr0_copy_kv = gmem_tiled_copy_kv.get_thread_slice(_0{});
Tensor cK = cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDim>>{});
Tensor tKcK = gmem_thr_copy_kv.partition_S(cK);
Tensor t0KcK = gmem_thr0_copy_kv.partition_S(cK);
GmemTiledCopyKVStore gmem_tiled_copy_kv_store;
int const seqlenk_row_limit = std::min(seqlen_k - n_block * kBlockN, kBlockN) - get<0>(tKcK(_0{}, _0{}, _0{}));
#pragma unroll
for (int m = 0; m < size<1>(tKrK); ++m) {
bool const should_load = get<0>(t0KcK(_0{}, m, _0{})) < seqlenk_row_limit;
Element* k_ptr = reinterpret_cast<Element*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrKPtr(m / kGmemThreadsPerRow)), (m % kGmemThreadsPerRow), kGmemThreadsPerRow));
Tensor mK_paged_cur = make_tensor(make_gmem_ptr(k_ptr), Shape<Int<kHeadDim>>{});
Tensor mK_paged_cur_copy = cute::tiled_divide(mK_paged_cur, Shape<Int<kGmemElemsPerLoad>>{});
if (should_load) {
#pragma unroll
for (int k = 0; k < size<2>(tKrK); ++k) {
int const ki = get<1>(tKcK(_0{}, _0{}, k)) / kGmemElemsPerLoad;
if (tKpK(_0{}, k)) {
cute::copy(gmem_tiled_copy_kv_store, tKrK(_, m, k), mK_paged_cur_copy(_, ki));
}
}
}
}
};
template <typename TensorV>
CUTLASS_DEVICE
void store_V(const int n_block, TensorV &&tVrV) {
if constexpr (KV_Same_Iter) { compute_V_ptr(); }
auto gmem_thr0_copy_kv = gmem_tiled_copy_kv.get_thread_slice(_0{});
Tensor cV = cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDimV>>{});
Tensor tVcV = gmem_thr_copy_kv.partition_S(cV);
Tensor t0VcV = gmem_thr0_copy_kv.partition_S(cV);
GmemTiledCopyKVStore gmem_tiled_copy_kv_store;
int const seqlenk_row_limit = std::min(seqlen_k - n_block * kBlockN, kBlockN) - get<0>(tVcV(_0{}, _0{}, _0{}));
#pragma unroll
for (int m = 0; m < size<1>(tVrV); ++m) {
bool const should_load = get<0>(t0VcV(_0{}, m, _0{})) < seqlenk_row_limit;
Element* v_ptr = reinterpret_cast<Element*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrVPtr(m / kGmemThreadsPerRow)), m % kGmemThreadsPerRow, kGmemThreadsPerRow));
Tensor mV_paged_cur = make_tensor(make_gmem_ptr(v_ptr), Shape<Int<kHeadDimV>>{});
Tensor mV_paged_cur_copy = cute::tiled_divide(mV_paged_cur, Shape<Int<kGmemElemsPerLoad>>{});
if (should_load) {
#pragma unroll
for (int k = 0; k < size<2>(tVrV); ++k) {
int const ki = get<1>(tVcV(_0{}, _0{}, k)) / kGmemElemsPerLoad;
if (tVpV(_0{}, k)) {
cute::copy(gmem_tiled_copy_kv_store, tVrV(_, m, k), mV_paged_cur_copy(_, ki));
}
}
}
}
if constexpr (!KV_Same_Iter) { compute_V_ptr(); }
};
};
}
''',
    'rotary.h': r'''/******************************************************************************
* Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
******************************************************************************/
#pragma once
namespace flash {
template <int kBlockMN, int kHeadDim, int NumThreads, typename Element, bool FixedPosition=false>
struct Rotary;
}
''',
    'seqlen.h': r'''/******************************************************************************
* Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
******************************************************************************/
#pragma once
namespace flash {
template <bool Varlen, int kBlock>
struct SeqlenInfo {
int const offset, offset_padded;
int const seqlen;
CUTLASS_DEVICE
SeqlenInfo(int const bidb, int const seqlen_static, int const* const cu_seqlens, int const* const seqused)
: offset(!Varlen || cu_seqlens == nullptr ? 0 : cu_seqlens[bidb])
, offset_padded(!Varlen || cu_seqlens == nullptr ? 0 : (cu_seqlens[bidb] + bidb * kBlock) / kBlock * kBlock)
, seqlen(!Varlen
? seqlen_static
: (seqused ? seqused[bidb] : (cu_seqlens ? cu_seqlens[bidb + 1] - cu_seqlens[bidb] : seqlen_static)))
{
}
};
template <bool Varlen, int kBlockM>
struct SeqlenInfoQK {
int const offset_q, offset_k, offset_q_padded;
int const seqlen_q, seqlen_k;
CUTLASS_DEVICE
SeqlenInfoQK(int const bidb, int const seqlen_q_static, int const seqlen_k_static,
int const* const cu_seqlens_q, int const* const cu_seqlens_k,
int const* const seqused_q, int const* const seqused_k
)
: offset_q(!Varlen || cu_seqlens_q == nullptr ? 0 : cu_seqlens_q[bidb])
, offset_k(!Varlen || cu_seqlens_k == nullptr ? 0 : cu_seqlens_k[bidb])
, offset_q_padded(!Varlen || cu_seqlens_q == nullptr ? 0 : (cu_seqlens_q[bidb] + bidb * kBlockM) / kBlockM * kBlockM)
, seqlen_q(!Varlen
? seqlen_q_static
: (seqused_q ? seqused_q[bidb] : (cu_seqlens_q ? cu_seqlens_q[bidb + 1] - cu_seqlens_q[bidb] : seqlen_q_static)))
, seqlen_k(!Varlen
? seqlen_k_static
: (seqused_k ? seqused_k[bidb] : (cu_seqlens_k ? cu_seqlens_k[bidb + 1] - cu_seqlens_k[bidb] : seqlen_k_static)))
{
}
};
template <bool Varlen, bool AppendKV>
struct SeqlenInfoQKNewK {
static_assert(!(AppendKV && !Varlen), "AppendKV is only supported with Varlen");
int const leftpad_k;
int const offset_q, offset_k, offset_k_new;
int const seqlen_q, seqlen_k_og, seqlen_k_new, seqlen_k, seqlen_rotary;
CUTLASS_DEVICE
SeqlenInfoQKNewK(int const bidb, int const seqlen_q_static, int const seqlen_k_static, int const shape_K_new_0,
int const* const cu_seqlens_q, int const* const cu_seqlens_k, int const* const cu_seqlens_k_new,
int const* const seqused_q, int const* const seqused_k, int const* const ptr_leftpad_k,
int const* const seqlens_rotary
)
: leftpad_k(ptr_leftpad_k ? ptr_leftpad_k[bidb] : 0)
, offset_q(!Varlen || cu_seqlens_q == nullptr ? 0 : cu_seqlens_q[bidb])
, offset_k(!Varlen ? 0 : (cu_seqlens_k ? cu_seqlens_k[bidb] : 0) + leftpad_k)
, offset_k_new(!AppendKV || cu_seqlens_k_new == nullptr ? 0 : cu_seqlens_k_new[bidb])
, seqlen_q(!Varlen
? seqlen_q_static
: (seqused_q ? seqused_q[bidb] : (cu_seqlens_q ? cu_seqlens_q[bidb + 1] - cu_seqlens_q[bidb] : seqlen_q_static)))
, seqlen_k_og(!Varlen
? seqlen_k_static
: (seqused_k ? seqused_k[bidb] : (cu_seqlens_k ? cu_seqlens_k[bidb + 1] - cu_seqlens_k[bidb] : seqlen_k_static)) - leftpad_k)
, seqlen_k_new(!AppendKV
? 0
: (cu_seqlens_k_new ? cu_seqlens_k_new[bidb + 1] - cu_seqlens_k_new[bidb] : shape_K_new_0))
, seqlen_k(!AppendKV ? seqlen_k_og : seqlen_k_og + seqlen_k_new)
, seqlen_rotary(!AppendKV || !seqlens_rotary ? seqlen_k_og + leftpad_k : seqlens_rotary[bidb])
{
}
};
}
''',
    'sm90_pipeline_no_cluster.hpp': r'''/******************************************************************************
* Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
******************************************************************************/
#pragma once
#include<cutlass/pipeline/sm90_pipeline.hpp>
namespace cutlass {
using namespace cute;
template <int Stages_, class Base=cutlass::PipelineTmaAsync<Stages_>>
class PipelineTmaAsyncNoCluster: public Base {
public:
using FullBarrier = typename Base::FullBarrier;
using EmptyBarrier = typename Base::EmptyBarrier;
static constexpr uint32_t Stages = Stages_;
using PipelineState = typename Base::PipelineState;
using SharedStorage = typename Base::SharedStorage;
using ThreadCategory = typename Base::ThreadCategory;
using Params = typename Base::Params;
static
CUTLASS_DEVICE
void
init_barriers(SharedStorage& storage, Params params) {
int warp_idx = canonical_warp_idx_sync();
bool is_initializing_warp = (warp_idx == 0);
if (is_initializing_warp) {
constexpr int producer_arv_cnt = 1;
uint32_t const num_consumer_warpgroups_per_cluster = (params.num_consumers + NumThreadsPerWarpGroup - 1) / NumThreadsPerWarpGroup;
uint32_t const multicast_consumer_arrival_count = num_consumer_warpgroups_per_cluster;
cutlass::arch::detail::initialize_barrier_array_pair_aligned<decltype(storage.full_barrier_), decltype(storage.empty_barrier_), Stages>(
storage.full_barrier_, storage.empty_barrier_, producer_arv_cnt, multicast_consumer_arrival_count);
}
cutlass::arch::fence_barrier_init();
}
template<class ClusterShape, class InitBarriers, class InitMasks>
CUTLASS_DEVICE
PipelineTmaAsyncNoCluster(SharedStorage& storage, Params params, ClusterShape cluster_shape, InitBarriers = {}, InitMasks = {})
: Base(storage, params, make_shape(_1{}, _1{}, _1{})  , cute::false_type{}  , cute::false_type{}  )
, empty_barrier_ptr_(&storage.empty_barrier_[0]) {
int warp_idx = canonical_warp_idx_sync();
int lane_predicate = cute::elect_one_sync();
static_assert(cute::is_same_v<InitBarriers, cute::true_type> || cute::is_same_v<InitBarriers, cute::false_type>);
static_assert(cute::is_same_v<InitMasks, cute::true_type> || cute::is_same_v<InitMasks, cute::false_type>);
if constexpr (cute::is_same_v<InitBarriers, cute::true_type>) {
init_barriers(storage, params);
}
}
template<class ClusterShape>
CUTLASS_DEVICE
PipelineTmaAsyncNoCluster(SharedStorage& storage, Params params, ClusterShape cluster_shape)
: PipelineTmaAsyncNoCluster(storage, params, cluster_shape, cute::true_type{}, cute::true_type{}) { }
template<class ClusterShape, class InitBarriers>
CUTLASS_DEVICE
PipelineTmaAsyncNoCluster(SharedStorage& storage, Params params, ClusterShape cluster_shape, InitBarriers = {})
: PipelineTmaAsyncNoCluster(storage, params, cluster_shape, InitBarriers{}, cute::true_type{}) { }
CUTLASS_DEVICE
void consumer_release(PipelineState state) {
consumer_release(state.index());
}
private:
EmptyBarrier* const empty_barrier_ptr_ = nullptr;
CUTLASS_DEVICE
void consumer_release(uint32_t stage, uint32_t skip = false) {
empty_barrier_ptr_[stage].arrive(0  , uint32_t(threadIdx.x % cutlass::NumThreadsPerWarpGroup == 0) & (!skip)  );
}
};
}
''',
    'softmax.h': r'''/******************************************************************************
* Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
******************************************************************************/
#pragma once
#include <cmath>
#include <cute/tensor.hpp>
#include <cutlass/numeric_types.h>
#include "utils.h"
namespace flash {
using namespace cute;
template<bool zero_init=true, typename Engine0, typename Layout0, typename Engine1, typename Layout1, typename Operator>
__device__ __forceinline__ void thread_reduce_(Tensor<Engine0, Layout0> const &tensor, Tensor<Engine1, Layout1> &summary, Operator &op) {
static_assert(Layout0::rank == 2, "Only support 2D Tensor");
static_assert(Layout1::rank == 1, "Only support 1D Tensor");
CUTE_STATIC_ASSERT_V(size<0>(summary) == size<0>(tensor));
#pragma unroll
for (int ni = 0; ni < size<1>(tensor); ni++) {
#pragma unroll
for (int mi = 0; mi < size<0>(tensor); mi++) {
summary(mi) = zero_init && ni == 0 ? tensor(mi, ni) : op(summary(mi), tensor(mi, ni));
}
}
}
template<typename Engine0, typename Layout0, typename Engine1, typename Layout1, typename Operator>
__device__ __forceinline__ void quad_allreduce_(Tensor<Engine0, Layout0> &dst, Tensor<Engine1, Layout1> &src, Operator &op) {
CUTE_STATIC_ASSERT_V(size(dst) == size(src));
#pragma unroll
for (int i = 0; i < size(dst); i++) {
dst(i) = Allreduce<4>::run(src(i), op);
}
}
template<bool zero_init=true, typename Engine0, typename Layout0, typename Engine1, typename Layout1, typename Operator>
__device__ __forceinline__ void reduce_(Tensor<Engine0, Layout0> const& tensor, Tensor<Engine1, Layout1> &summary, Operator &op) {
thread_reduce_<zero_init>(tensor, summary, op);
quad_allreduce_(summary, summary, op);
}
template<bool zero_init=true, typename Engine0, typename Layout0, typename Engine1, typename Layout1>
__device__ __forceinline__ void reduce_max(Tensor<Engine0, Layout0> const& tensor, Tensor<Engine1, Layout1> &max){
MaxOp<float> max_op;
reduce_<zero_init>(tensor, max, max_op);
}
template<bool zero_init=true, bool warp_reduce=true, typename Engine0, typename Layout0, typename Engine1, typename Layout1>
__device__ __forceinline__ void reduce_sum(Tensor<Engine0, Layout0> const& tensor, Tensor<Engine1, Layout1> &sum){
SumOp<float> sum_op;
thread_reduce_<zero_init>(tensor, sum, sum_op);
if constexpr (warp_reduce) { quad_allreduce_(sum, sum, sum_op); }
}
template <bool Scale_max=true, bool Check_inf=true, int Max_offset=0,
typename Engine0, typename Layout0, typename Engine1, typename Layout1>
__forceinline__ __device__ void scale_apply_exp2(Tensor<Engine0, Layout0> &tensor, Tensor<Engine1, Layout1> const &max, const float scale) {
static constexpr float max_offset = float(Max_offset);
static_assert(Layout0::rank == 2, "Only support 2D Tensor");
static_assert(Layout1::rank == 1, "Only support 1D Tensor");
CUTE_STATIC_ASSERT_V(size<0>(max) == size<0>(tensor));
#pragma unroll
for (int mi = 0; mi < size<0>(tensor); ++mi) {
const float max_scaled = Check_inf
? (max(mi) == -INFINITY ? 0.f : (!Scale_max ? max(mi) : max(mi) * scale) - max_offset)
: (!Scale_max ? max(mi) : max(mi) * scale) - max_offset;
#pragma unroll
for (int ni = 0; ni < size<1>(tensor); ++ni)  {
tensor(mi, ni) = exp2f(tensor(mi, ni) * scale - max_scaled);
}
}
}
template <int kNRows, int Max_offset=0>
struct Softmax {
using TensorT = decltype(make_tensor<float>(Shape<Int<kNRows>>{}));
TensorT row_max, row_sum;
float const softmax_scale_log2;
CUTLASS_DEVICE Softmax(float const softmax_scale_log2_) : softmax_scale_log2(softmax_scale_log2_) {};
template<bool Is_first, bool Check_inf=false, typename Tensor0>
__forceinline__ __device__ TensorT max_get_scale(Tensor0 &acc_s) {
Tensor scores = make_tensor(acc_s.data(), flash::convert_layout_acc_rowcol(acc_s.layout()));
static_assert(CUTE_STATIC_V(size<0>(scores)) == kNRows);
TensorT scores_scale;
if constexpr (Is_first) {
flash::template reduce_max< true>(scores, row_max);
cute::fill(scores_scale, 1.f);
} else {
Tensor scores_max_prev = make_fragment_like(row_max);
cute::copy(row_max, scores_max_prev);
flash::template reduce_max< false>(scores, row_max);
#pragma unroll
for (int mi = 0; mi < size(row_max); ++mi) {
float scores_max_cur = !Check_inf
? row_max(mi)
: (row_max(mi) == -INFINITY ? 0.0f : row_max(mi));
scores_scale(mi) = exp2f((scores_max_prev(mi) - scores_max_cur) * softmax_scale_log2);
row_sum(mi) *= scores_scale(mi);
}
}
return scores_scale;
};
template<bool Is_first, bool Check_inf=false, typename Tensor0>
__forceinline__ __device__ void online_softmax(Tensor0 &acc_s) {
Tensor scores = make_tensor(acc_s.data(), flash::convert_layout_acc_rowcol(acc_s.layout()));
static_assert(CUTE_STATIC_V(size<0>(scores)) == kNRows);
flash::template scale_apply_exp2< true, Check_inf, Max_offset>(scores, row_max, softmax_scale_log2);
flash::reduce_sum< Is_first,  false>(scores, row_sum);
};
__forceinline__ __device__ TensorT finalize(float const final_scale=1.f) {
SumOp<float> sum_op;
quad_allreduce_(row_sum, row_sum, sum_op);
TensorT scores_scale;
#pragma unroll
for (int mi = 0; mi < size(row_sum); ++mi) {
float sum = row_sum(mi);
float inv_sum = (sum == 0.f || sum != sum) ? 0.f : 1.f / sum;
scores_scale(mi) = inv_sum * final_scale;
if constexpr (Max_offset != 0) {
static constexpr float sum_scale = 1.f / float(1 << Max_offset);
sum *= sum_scale;
}
row_sum(mi) = (sum == 0.f || sum != sum) ? -INFINITY : row_max(mi) * (softmax_scale_log2 * float(M_LN2)) + __logf(sum);
}
return scores_scale;
};
template<typename Tensor1>
__forceinline__ __device__ void rescale_o(Tensor1 &acc_o, TensorT const &scores_scale) {
Tensor acc_o_rowcol = make_tensor(acc_o.data(), flash::convert_layout_acc_rowcol(acc_o.layout()));
static_assert(CUTE_STATIC_V(size<0>(acc_o_rowcol)) == kNRows);
#pragma unroll
for (int mi = 0; mi < size<0>(acc_o_rowcol); ++mi) {
#pragma unroll
for (int ni = 0; ni < size<1>(acc_o_rowcol); ++ni) { acc_o_rowcol(mi, ni) *= scores_scale(mi); }
}
};
};
}
''',
    'static_switch.h': r'''// Inspired by
// https://github.com/NVIDIA/DALI/blob/main/include/dali/core/static_switch.h
// and https://github.com/pytorch/pytorch/blob/master/aten/src/ATen/Dispatch.h

#pragma once

/// @param COND       - a boolean expression to switch by
/// @param CONST_NAME - a name given for the constexpr bool variable.
/// @param ...       - code to execute for true and false
///
/// Usage:
/// ```
/// BOOL_SWITCH(flag, BoolConst, [&] {
///     some_function<BoolConst>(...);
/// });
/// ```
//

#define BOOL_SWITCH(COND, CONST_NAME, ...)                                                       \
  [&] {                                                                                          \
    if (COND) {                                                                                  \
      constexpr static bool CONST_NAME = true;                                                   \
      return __VA_ARGS__();                                                                      \
    } else {                                                                                     \
      constexpr static bool CONST_NAME = false;                                                  \
      return __VA_ARGS__();                                                                      \
    }                                                                                            \
  }()

  #define CAUSAL_LOCAL_SWITCH(CAUSAL_COND, LOCAL_COND, CAUSAL_CONST_NAME, LOCAL_CONST_NAME, ...) \
    [&] {                                                                                        \
      constexpr static bool LOCAL_CONST_NAME = false;                                            \
      if (CAUSAL_COND) {                                                                         \
        constexpr static bool CAUSAL_CONST_NAME = true;                                          \
        return __VA_ARGS__();                                                                    \
      } else {                                                                                   \
        constexpr static bool CAUSAL_CONST_NAME = false;                                         \
        return __VA_ARGS__();                                                                    \
      }                                                                                          \
    }()

  #define SOFTCAP_SWITCH(COND, CONST_NAME, ...)                                                  \
  [&] {                                                                                          \
    constexpr static bool CONST_NAME = false;                                                    \
    return __VA_ARGS__();                                                                        \
  }()

  #define PAGEDKV_SWITCH BOOL_SWITCH

  #define SPLIT_SWITCH(COND, CONST_NAME, ...)                                                    \
  [&] {                                                                                          \
    constexpr static bool CONST_NAME = false;                                                    \
    return __VA_ARGS__();                                                                        \
  }()

  #define APPENDKV_SWITCH(COND, CONST_NAME, ...)                                                 \
  [&] {                                                                                          \
    constexpr static bool CONST_NAME = false;                                                    \
    return __VA_ARGS__();                                                                        \
  }()

  #define PACKGQA_SWITCH BOOL_SWITCH

  #define VARLEN_SWITCH BOOL_SWITCH

  #define CLUSTER_SWITCH(COND, CONST_NAME, ...)                                                  \
  [&] {                                                                                          \
    constexpr static bool CONST_NAME = false;                                                    \
    return __VA_ARGS__();                                                                        \
  }()

  #define ARCH_SWITCH(ARCH, ARCH_NAME, ...)                                                      \
  [&] {                                                                                          \
    constexpr static int ARCH_NAME = 90;                                                         \
    return __VA_ARGS__();                                                                        \
  }()

  #define VCOLMAJOR_SWITCH(COND, CONST_NAME, ...)                                                \
  [&] {                                                                                          \
    constexpr static bool CONST_NAME = false;                                                    \
    return __VA_ARGS__();                                                                        \
  }()

#define HEADDIM_SWITCH(HEADDIM, ...)                                                             \
  [&] {                                                                                          \
    if (HEADDIM == 64) {                                                                         \
      constexpr static int kHeadSize = 64;                                                       \
      return __VA_ARGS__();                                                                      \
    } else if (HEADDIM == 96) {                                                                  \
      constexpr static int kHeadSize = 96;                                                       \
      return __VA_ARGS__();                                                                      \
    } else if (HEADDIM == 128) {                                                                 \
      constexpr static int kHeadSize = 128;                                                      \
      return __VA_ARGS__();                                                                      \
    } else if (HEADDIM == 96) {                                                                  \
      constexpr static int kHeadSize = 96;                                                       \
      return __VA_ARGS__();                                                                      \
    } else if (HEADDIM == 256) {                                                                 \
      constexpr static int kHeadSize = 256;                                                      \
      return __VA_ARGS__();                                                                      \
    }                                                                                            \
  }()

#define NUM_WARP_SWITCH(VALUE, CONST_NAME, ...)                                                  \
  [&] {                                                                                          \
    if (VALUE <= 1) {                                                                            \
      constexpr static int CONST_NAME = 1;                                                       \
      return __VA_ARGS__();                                                                      \
    } else if (VALUE <= 2) {                                                                     \
      constexpr static int CONST_NAME = 2;                                                       \
      return __VA_ARGS__();                                                                      \
    } else if (VALUE <= 4) {                                                                     \
      constexpr static int CONST_NAME = 4;                                                       \
      return __VA_ARGS__();                                                                      \
    } else if (VALUE <= 8) {                                                                     \
      constexpr static int CONST_NAME = 8;                                                       \
      return __VA_ARGS__();                                                                      \
    } else if (VALUE <= 16) {                                                                    \
      constexpr static int CONST_NAME = 16;                                                      \
      return __VA_ARGS__();                                                                      \
    } else {                                                                                     \
      constexpr static int CONST_NAME = 32;                                                      \
      return __VA_ARGS__();                                                                      \
    }                                                                                            \
  }()
''',
    'tile_scheduler.hpp': r'''/******************************************************************************
* Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
******************************************************************************/
#pragma once
#include <type_traits>
#include "cutlass/fast_math.h"
#include "cutlass/arch/barrier.h"
#include "named_barrier.hpp"
#include "utils.h"
namespace flash {
template <class S, class = void> struct consumer_waits_pdl : std::false_type {};
template <class S> struct consumer_waits_pdl<S, std::void_t<decltype(S::kConsumerWaitsPDL)>> : std::true_type {};
template <class S> inline constexpr bool consumer_waits_pdl_v = consumer_waits_pdl<S>::value;
struct TileSchedulerArguments {
int const num_blocks, num_head, num_batch, num_splits;
int const qhead_per_khead;
int const seqlen;
int const seqlen_k, headdim, headdim_v, element_size;
int* const tile_count_semaphore = nullptr;
int const* const cu_seqlens = nullptr;
int const* const seqused = nullptr;
int const* const num_splits_dynamic_ptr = nullptr;
int const* const num_m_blocks_ptr = nullptr;
int const* const varlen_batch_idx_ptr = nullptr;
int const* const num_nheads_in_l2_ptr = nullptr;
};
template<bool Varlen=false, bool Split=false, bool PackGQA=false, int kBlock=128>
class SingleTileScheduler {
public:
using SharedStorage = int;
static constexpr bool kConsumerWaitsPDL = true;
struct Params {
int const num_blocks, num_head, num_batch, num_splits;
int const qhead_per_khead;
int const seqlen;
cutlass::FastDivmod nsplits_divmod;
int const* const cu_seqlens;
int const* const seqused;
int const* const num_splits_dynamic_ptr = nullptr;
};
static Params
to_underlying_arguments(TileSchedulerArguments const& args) {
assert(!Split || !Varlen || args.num_splits_dynamic_ptr != nullptr);
assert(!Split || !Varlen || args.num_splits < (1 << 16));
return {args.num_blocks, args.num_head, args.num_batch, !Split ? 1 : args.num_splits,
args.qhead_per_khead, args.seqlen,
cutlass::FastDivmod(!Split ? 1 : args.num_splits),
!Varlen ? nullptr : args.cu_seqlens, !Varlen ? nullptr : args.seqused,
args.num_splits_dynamic_ptr};
}
static dim3
get_grid_shape(Params const& params, int num_sm) {
return {uint32_t(params.num_blocks), uint32_t((!Split ? 1 : params.num_splits) * params.num_head), uint32_t(params.num_batch)};
}
struct WorkTileInfo {
int block_idx = 0;
int bidh = 0;
int bidb = 0;
int split_idx = 0;
CUTLASS_DEVICE
bool
is_valid(Params const& params) const {
return bidb >= 0;
}
CUTLASS_DEVICE
cute::tuple<int32_t, int32_t, int32_t, int32_t>
get_block_coord(Params const& params) const {
return {block_idx, bidh, bidb, !Split ? 0 : split_idx};
}
};
CUTLASS_DEVICE
SingleTileScheduler(SharedStorage* const smem_scheduler) { }
template<bool IsProducerWarp=false>
CUTLASS_DEVICE
WorkTileInfo
get_initial_work(Params const& params) const {
WorkTileInfo work_info {int(blockIdx.x), int(blockIdx.y), int(blockIdx.z), 0};
if constexpr (Split) {
int split_idx;
work_info.bidh = params.nsplits_divmod.divmod(split_idx, work_info.bidh);
work_info.split_idx = split_idx;
}
bool is_valid_tile = true;
if constexpr (Varlen) {
int seqlen = params.seqused
? params.seqused[work_info.bidb]
: (params.cu_seqlens ? params.cu_seqlens[work_info.bidb + 1] - params.cu_seqlens[work_info.bidb] : params.seqlen);
if constexpr (PackGQA) { seqlen *= params.qhead_per_khead; }
is_valid_tile = work_info.block_idx * kBlock < seqlen;
}
if constexpr (Varlen && Split) {
int num_splits_dynamic = params.num_splits_dynamic_ptr ? params.num_splits_dynamic_ptr[work_info.bidb] : params.num_splits;
is_valid_tile &= work_info.split_idx < num_splits_dynamic;
work_info.split_idx |= (num_splits_dynamic << 16);
}
work_info.bidb = is_valid_tile ? work_info.bidb : -1;
return work_info;
}
CUTLASS_DEVICE
void
init_consumer() const {}
CUTLASS_DEVICE
void
prefetch_next_work(Params const& params, WorkTileInfo& current_work) const {}
template<bool IsProducerWarp=false>
CUTLASS_DEVICE
WorkTileInfo
get_next_work(Params const& params, WorkTileInfo const& current_work) const {
return {0, 0, -1, 0};
}
};
}
''',
    'tile_size.h': r'''/******************************************************************************
* Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
******************************************************************************/
#pragma once
#include <tuple>
constexpr std::tuple<int, int, bool, bool> tile_size_fwd_sm90(
int headdim, int headdim_v, bool is_causal, bool is_local, int element_size=2,
bool v_colmajor=false, bool paged_kv_non_TMA=false, bool softcap=false) {
if (element_size == 2) {
if (headdim <= 64) {
// return {same_hdim ? 192 : 64, same_hdim ? 128 : 64, same_hdim, same_hdim};
// With this workaround in Cutlass 3.8, tile size 192 x 128 got slower for non-causal, idk why
// https://github.com/NVIDIA/cutlass/blob/833f6990e031b48b4cd2fcf55e0849c51ef6bac2/include/cute/container/tuple.hpp#L131
if (headdim_v == 512) {
return {64, 64, false, false};
} else if (headdim_v == 256) {
return {128, 96, true, false};
} else {
bool const use_blockN_128 = is_causal || is_local || paged_kv_non_TMA;
return {192, use_blockN_128 ? 128 : 192, use_blockN_128, true};
}
} else if (headdim <= 96) {
return {192, is_local || paged_kv_non_TMA ? 128 : 144, false, true};
} else if (headdim <= 128) {
bool const use_blockN_128 = is_causal || is_local || paged_kv_non_TMA;
return {128, use_blockN_128 ? 128 : 176, true, true};
} else if (headdim <= 192) {
return {128, paged_kv_non_TMA || is_local ? 96 : (headdim_v <= 128 ? 128 : 112), true, true};
} else {
return {128, is_local ? 64 : 80, true, true};
}
} else {
if (headdim <= 64) {
return paged_kv_non_TMA ? std::make_tuple(64, 128, true, true) : std::make_tuple(192, 160, true, true);
} else if (headdim <= 96) {
return {192, 128, true, true};
} else if (headdim <= 128) {
return {128, paged_kv_non_TMA ? 160 : (v_colmajor || (softcap && is_local) ? 192 : 224), true, true};
} else if (headdim <= 192) {
return {128, (paged_kv_non_TMA || softcap) && is_local ? 128 : 160, true, true};
} else {
return {128, is_local ? 64 : 128, true, !paged_kv_non_TMA};
}
}
}
constexpr std::tuple<int, int, int, int, bool> tile_size_fwd_sm8x(
bool sm86_or_89, int headdim, int headdim_v, bool is_causal, bool is_local, int element_size=2,
bool paged_kv=false, bool varlen_and_split=false,
bool softcap=false, bool append_kv=false) {
if (element_size == 2) {
if (headdim <= 64) {
return {128, varlen_and_split ? 80 : (is_local ? 96 : 112), 4, 1, false};
} else if (headdim <= 96) {
return {128, varlen_and_split || is_local ? 48 : 64, 4, 1, false};
} else if (headdim <= 128) {
bool const use_8_warps = sm86_or_89 | varlen_and_split;
return {128, use_8_warps ? (varlen_and_split ? (is_local ? 96 : 112) : (is_local ? 96 : 128)) : (is_local ? 48 : 64), use_8_warps ? 8 : 4, 1, use_8_warps};
} else if (headdim <= 192) {
bool const kBlockN_64 = append_kv || is_local || varlen_and_split || paged_kv;
return {128, kBlockN_64 ? 64 : 96, 8, sm86_or_89 ? 1 : 2, !kBlockN_64};
} else {
return {128, sm86_or_89 ? (append_kv ? 32 : (varlen_and_split || is_local ? 48 : 64)) : (append_kv ? 48 : (varlen_and_split || is_local ? 64 : 96)), 8, 1, sm86_or_89 && !append_kv};
}
} else {
return {128, 64, 8, 2, false};
}
}
''',
    'utils.h': r'''/******************************************************************************
* Copyright (c) 2024, Tri Dao.
******************************************************************************/
#pragma once
#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <cuda_fp16.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#include <cuda_bf16.h>
#endif
#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/array.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/numeric_types.h>
#include "cuda_check.h"
namespace flash {
using namespace cute;
// A wrapper for the kernel that is used to guard against compilation on
// architectures that will never use the kernel. The purpose of this is to
// reduce the size of the compiled binary.
// Adapted from https://github.com/vllm-project/vllm/blob/4d29e91be84d27ca313d657eee92c067439a4c23/csrc/quantization/cutlass_w8a8/scaled_mm_c2x.cuh#L55
template <typename Kernel>
struct enable_sm90 : Kernel {
template <typename... Args>
CUTLASS_DEVICE void operator()(Args&&... args) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
Kernel::operator()(std::forward<Args>(args)...);
#endif
}
};
template <typename Kernel>
struct enable_sm80_to_sm89 : Kernel {
template <typename... Args>
CUTLASS_DEVICE void operator()(Args&&... args) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ <= 890)
Kernel::operator()(std::forward<Args>(args)...);
#endif
}
};
template<typename T>
struct MaxOp {
__device__ __forceinline__ T operator()(T const & x, T const & y) { return x > y ? x : y; }
};
template <>
struct MaxOp<float> {
__device__ __forceinline__ float operator()(float const &x, float const &y) { return max(x, y); }
};
template<typename T>
struct SumOp {
__device__ __forceinline__ T operator()(T const & x, T const & y) { return x + y; }
};
template<int THREADS>
struct Allreduce {
static_assert(THREADS == 32 || THREADS == 16 || THREADS == 8 || THREADS == 4);
template<typename T, typename Operator>
static __device__ __forceinline__ T run(T x, Operator &op) {
constexpr int OFFSET = THREADS / 2;
x = op(x, __shfl_xor_sync(uint32_t(-1), x, OFFSET));
return Allreduce<OFFSET>::run(x, op);
}
};
template<>
struct Allreduce<2> {
template<typename T, typename Operator>
static __device__ __forceinline__ T run(T x, Operator &op) {
x = op(x, __shfl_xor_sync(uint32_t(-1), x, 1));
return x;
}
};
CUTLASS_HOST_DEVICE
int div_floor(cutlass::FastDivmod const& divmod, int dividend) {
// Take care of the negative case: https://stackoverflow.com/questions/39304681/division-with-negative-dividend-but-rounded-towards-negative-infinity
// Maybe the compiler will turn the -1 - * into bit negation operation, I haven't checked.
return dividend >= 0 ? divmod.divide(dividend) : -1 - divmod.divide(-1 - dividend);
}
CUTLASS_HOST_DEVICE
int round_down(cutlass::FastDivmod const& divmod, int dividend) {
return div_floor(divmod, dividend) * divmod.divisor;
}
CUTLASS_HOST_DEVICE
int round_up(cutlass::FastDivmod const& divmod, int dividend) {
return div_floor(divmod, dividend - 1) * divmod.divisor + divmod.divisor;
}
template<bool Transposed=false, typename Layout0>
CUTLASS_DEVICE auto convert_layout_acc_rowcol(Layout0 acc_layout) {
if constexpr (decltype(rank<0>(acc_layout))::value == 3) {
static_assert(decltype(size<0, 0>(acc_layout))::value == 2);
static_assert(decltype(size<0, 1>(acc_layout))::value == 2);
static_assert(decltype(rank(acc_layout))::value == 3);
auto l = acc_layout;
if constexpr (!Transposed) {
return make_layout(make_layout(get<0, 1>(l), get<1>(l)), make_layout(get<0, 0>(l), get<0, 2>(l), get<2>(l)));
} else {
return make_layout(make_layout(get<0, 0>(l), get<0, 2>(l), get<2>(l)), make_layout(get<0, 1>(l), get<1>(l)));
}
} else {
static_assert(decltype(size<0>(acc_layout))::value == 4);
static_assert(decltype(rank(acc_layout))::value == 3);
auto l = logical_divide(acc_layout, Shape<_2>{});
if constexpr (!Transposed) {
return make_layout(make_layout(get<0, 1>(l), get<1>(l)), make_layout(get<0, 0>(l), get<2>(l)));
} else {
return make_layout(make_layout(get<0, 0>(l), get<2>(l)), make_layout(get<0, 1>(l), get<1>(l)));
}
}
};
template<typename MMA_Traits, typename Layout0>
CUTLASS_DEVICE auto convert_layout_acc_Aregs(Layout0 acc_layout) {
using X = Underscore;
if constexpr (decltype(rank<0>(acc_layout))::value == 3) {
static_assert(decltype(size<0, 0>(acc_layout))::value == 2);
static_assert(decltype(size<0, 1>(acc_layout))::value == 2);
static_assert(decltype(rank(acc_layout))::value == 3);
static_assert(decltype(rank(get<0>(acc_layout)))::value == 3);
if constexpr (sizeof(typename MMA_Traits::ValTypeA) == 2) {
auto l = logical_divide(get<0, 2>(acc_layout), Tile<_2>{});
return make_layout(make_layout(get<0, 0>(acc_layout), get<0, 1>(acc_layout), get<0, 0>(l)), get<1>(acc_layout), coalesce(make_layout(get<0, 1>(l), get<2>(acc_layout))));
} else {
static_assert(sizeof(typename MMA_Traits::ValTypeA) == 1);
static_assert(decltype(stride<0, 0>(acc_layout))::value == 1);
static_assert(decltype(stride<0, 1>(acc_layout))::value == 2);
auto l = logical_divide(get<0, 2>(acc_layout), Tile<Layout<Shape<_2, _2>>>{});
return make_layout(make_layout(Layout<_4>{}, get<0, 0, 0>(l), get<0, 0, 1>(l)),
get<1>(acc_layout),
coalesce(make_layout(get<0, 1>(l), get<2>(acc_layout))));
}
} else {
static_assert(decltype(size<0>(acc_layout))::value == 4);
static_assert(decltype(rank(acc_layout))::value == 3);
constexpr int mma_shape_K = get<2>(typename MMA_Traits::Shape_MNK{});
static_assert(mma_shape_K == 8 || mma_shape_K == 16);
if constexpr (mma_shape_K == 8) {
return acc_layout;
} else {
auto l = logical_divide(acc_layout, Shape<X, X, _2>{});
return make_layout(make_layout(get<0>(l), get<2, 0>(l)), get<1>(l), get<2, 1>(l));
}
}
};
template <typename To_type, typename Engine, typename Layout>
CUTLASS_DEVICE auto convert_type_unsafe(Tensor<Engine, Layout> const &tensor) {
using From_type = typename Engine::value_type;
static constexpr int numel = decltype(size(tensor))::value;
cutlass::NumericArrayConverter<To_type, From_type, numel> convert_op;
auto frag = convert_op(*reinterpret_cast<const cutlass::Array<From_type, numel> *>(tensor.data()));
return make_tensor(make_rmem_ptr<To_type>(&frag), tensor.layout());
}
template <typename Engine, typename Layout, typename EngineOut>
CUTLASS_DEVICE void convert_type_out(Tensor<Engine, Layout> const &tensor, Tensor<EngineOut, Layout> &out) {
using From_type = typename Engine::value_type;
using To_type = typename EngineOut::value_type;
static constexpr int FragmentSize = std::max(sizeof(From_type) / sizeof(To_type), sizeof(To_type) / sizeof(From_type));
static_assert(CUTE_STATIC_V(size(tensor)) % FragmentSize == 0, "Fragment size does not vectorize properly");
Tensor frag = recast<cutlass::Array<From_type, FragmentSize> const>(tensor);
Tensor out_frg = recast<cutlass::Array<To_type, FragmentSize>>(out);
static_assert(size(frag) == size(out_frg));
cutlass::NumericArrayConverter<To_type, From_type, FragmentSize> convert_op;
#pragma unroll
for (int i = 0; i < size(frag); ++i) { out_frg[i] = convert_op(frag[i]); }
}
// Blocks until all but N previous cp.async.commit_group operations have committed.
// This differs from cute::cp_async_wait in that when N = 0 we don't call cp.async.wait_all
// (which is equivalent to commit_group then wait_group 0).
// Instead we just call cp.async.wait_group 0, which is slightly faster.
// https://github.com/NVIDIA/cutlass/blob/master/include/cute/arch/copy_sm80.hpp#L113
template <int N>
CUTE_HOST_DEVICE
void cp_async_wait() {
#if defined(CUTE_ARCH_CP_ASYNC_SM80_ENABLED)
asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}
template <bool A, class Mma, class Tensor0>
CUTLASS_DEVICE
auto mma_partition_fragment_AB(Mma const& mma, Tensor0 const& tensor0) {
if constexpr (A) {
return mma.partition_fragment_A(tensor0);
} else {
return mma.partition_fragment_B(tensor0);
}
}
template <bool zero_init=false, int wg_wait=0, bool SwapAB=false, int M_slice=-1,
typename Tensor0, typename Tensor1, typename Tensor2, typename TiledMma>
CUTLASS_DEVICE void gemm(TiledMma& tiled_mma, Tensor0 const& tCrA, Tensor1 const& tCrB, Tensor2& tCrC) {
if constexpr (M_slice >= 0) {
static constexpr int MMA_M = decltype(size<1>(tCrC))::value;
static_assert(M_slice < MMA_M);
Tensor tCrC_slice = cute::logical_divide(tCrC, Shape<cute::Underscore, Int<MMA_M>>{})(_, make_coord(Int<M_slice>{}, _), _);
if constexpr (!SwapAB) {
Tensor tCrA_slice = cute::logical_divide(tCrA, Shape<cute::Underscore, Int<MMA_M>>{})(_, make_coord(Int<M_slice>{}, _), _);
gemm<zero_init, wg_wait, SwapAB,  -1>(tiled_mma, tCrA_slice, tCrB, tCrC_slice);
} else {
Tensor tCrB_slice = cute::logical_divide(tCrB, Shape<cute::Underscore, Int<MMA_M>>{})(_, make_coord(Int<M_slice>{}, _), _);
gemm<zero_init, wg_wait, SwapAB,  -1>(tiled_mma, tCrA, tCrB_slice, tCrC_slice);
}
} else {
constexpr bool Is_RS = !cute::is_base_of<cute::GMMA::DescriptorIterator, typename TiledMma::FrgTypeA>::value;
if constexpr (Is_RS) {
if constexpr (!SwapAB) {
warpgroup_fence_operand(const_cast<Tensor0 &>(tCrA));
} else {
warpgroup_fence_operand(const_cast<Tensor1 &>(tCrB));
}
}
warpgroup_fence_operand(tCrC);
warpgroup_arrive();
if constexpr (zero_init) {
tiled_mma.accumulate_ = GMMA::ScaleOut::Zero;
}
static constexpr int kNumKIters = CUTE_STATIC_V(size<2>(tCrA));
static constexpr int kMaxKIters = 16;
CUTLASS_PRAGMA_UNROLL
for (int k_block = 0; k_block < std::min(kNumKIters, kMaxKIters); ++k_block) {
if constexpr (!SwapAB) {
cute::gemm(tiled_mma, tCrA(_,_,k_block), tCrB(_,_,k_block), tCrC);
} else {
cute::gemm(tiled_mma, tCrB(_,_,k_block), tCrA(_,_,k_block), tCrC);
}
tiled_mma.accumulate_ = GMMA::ScaleOut::One;
}
if constexpr (kNumKIters > kMaxKIters) {
int const k_offset = cutlass::canonical_warp_group_idx() < 128 ? 0 : 1;
CUTLASS_PRAGMA_UNROLL
for (int k_block = kMaxKIters; k_block < kNumKIters; ++k_block) {
if constexpr (!SwapAB) {
cute::gemm(tiled_mma, tCrA(_,_,k_block + k_offset), tCrB(_,_,k_block + k_offset), tCrC);
} else {
cute::gemm(tiled_mma, tCrB(_,_,k_block + k_offset), tCrA(_,_,k_block + k_offset), tCrC);
}
tiled_mma.accumulate_ = GMMA::ScaleOut::One;
}
}
warpgroup_commit_batch();
if constexpr (wg_wait >= 0) { warpgroup_wait<wg_wait>(); }
warpgroup_fence_operand(tCrC);
if constexpr (Is_RS) {
if constexpr (!SwapAB) {
warpgroup_fence_operand(const_cast<Tensor0 &>(tCrA));
} else {
warpgroup_fence_operand(const_cast<Tensor1 &>(tCrB));
}
}
}
}
template<bool A_in_regs=false, bool B_in_regs=false, bool SwapAB=false,
typename Tensor0, typename Tensor1,
typename Tensor2, typename Tensor3, typename Tensor4,
typename TiledMma, typename TiledCopyA, typename TiledCopyB,
typename ThrCopyA, typename ThrCopyB, typename Hook>
CUTLASS_DEVICE void gemm_sm80(Tensor0 &acc, Tensor1 &tCrA, Tensor2 &tCrB, Tensor3 const& tCsA,
Tensor4 const& tCsB, TiledMma tiled_mma,
TiledCopyA smem_tiled_copy_A, TiledCopyB smem_tiled_copy_B,
ThrCopyA smem_thr_copy_A, ThrCopyB smem_thr_copy_B, Hook fn) {
if constexpr (SwapAB) {
gemm_sm80<B_in_regs, A_in_regs>(acc, tCrB, tCrA, tCsB, tCsA, tiled_mma, smem_tiled_copy_B, smem_tiled_copy_A, smem_thr_copy_B, smem_thr_copy_A, fn);
} else {
CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(acc));
CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(acc));
CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));
Tensor tCrA_copy_view = smem_thr_copy_A.retile_D(tCrA);
CUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(tCrA_copy_view));
Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);
CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));
if (!A_in_regs) { cute::copy(smem_tiled_copy_A, tCsA(_, _, _0{}), tCrA_copy_view(_, _, _0{})); }
if (!B_in_regs) { cute::copy(smem_tiled_copy_B, tCsB(_, _, _0{}), tCrB_copy_view(_, _, _0{})); }
#pragma unroll
for (int i = 0; i < size<2>(tCrA); ++i) {
if (i < size<2>(tCrA) - 1) {
if (!A_in_regs) { cute::copy(smem_tiled_copy_A, tCsA(_, _, i + 1), tCrA_copy_view(_, _, i + 1)); }
if (!B_in_regs) { cute::copy(smem_tiled_copy_B, tCsB(_, _, i + 1), tCrB_copy_view(_, _, i + 1)); }
}
if constexpr (!std::is_same_v<Hook, std::nullptr_t>) {
if (i == 0) { fn(); }
}
cute::gemm(tiled_mma, tCrA(_, _, i), tCrB(_, _, i), acc);
}
}
}
template<typename Tensor0, typename Tensor1, typename Tensor2, typename Tensor3,
typename TiledMma, typename TiledCopy, typename ThrCopy>
CUTLASS_DEVICE void gemm_rs_sm80(Tensor0 &acc, Tensor1 &tCrA, Tensor2 &tCrB, Tensor3 const& tCsB,
TiledMma tiled_mma, TiledCopy smem_tiled_copy_B,
ThrCopy smem_thr_copy_B) {
CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(acc));
CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(acc));
CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));
Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);
CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));
cute::copy(smem_tiled_copy_B, tCsB(_, _, _0{}), tCrB_copy_view(_, _, _0{}));
#pragma unroll
for (int i = 0; i < size<2>(tCrA); ++i) {
if (i < size<2>(tCrA) - 1) {
cute::copy(smem_tiled_copy_B, tCsB(_, _, i + 1), tCrB_copy_view(_, _, i + 1));
}
cute::gemm(tiled_mma, tCrA(_, _, i), tCrB(_, _, i), acc);
}
}
template <bool Is_even_MN=true, bool Is_even_K=true, bool Clear_OOB_MN=false, bool Clear_OOB_K=true,
class CopyAtom, class TV, class Tiler, typename Engine0, typename Layout0, typename Engine1, typename Layout1,
typename Engine2, typename Layout2, typename Engine3, typename Layout3>
CUTLASS_DEVICE void copy(TiledCopy<CopyAtom, TV, Tiler> const &tiled_copy, Tensor<Engine0, Layout0> const &S,
Tensor<Engine1, Layout1> &D, Tensor<Engine2, Layout2> const &identity_MN,
Tensor<Engine3, Layout3> const &predicate_K, const int max_MN=0) {
auto copy_atom = static_cast<CopyAtom const&>(tiled_copy);
CUTE_STATIC_ASSERT_V(rank(S) == Int<3>{});
CUTE_STATIC_ASSERT_V(rank(D) == Int<3>{});
CUTE_STATIC_ASSERT_V(size<0>(S) == size<0>(D));
CUTE_STATIC_ASSERT_V(size<1>(S) == size<1>(D));
CUTE_STATIC_ASSERT_V(size<2>(S) == size<2>(D));
static_assert(!(Clear_OOB_MN && !Clear_OOB_K));
auto has_with_bool = cute::is_valid([](auto t)->void_t<decltype(declval<typename decltype(t)::Traits>().with(true))>{}, copy_atom);
#pragma unroll
for (int m = 0; m < size<1>(S); ++m) {
bool predicate_mn = Is_even_MN || get<0>(identity_MN(_0{}, m, _0{})) < max_MN;
if constexpr (Is_even_MN || !Clear_OOB_MN) {
if (Is_even_MN || predicate_mn) {
#pragma unroll
for (int k = 0; k < size<2>(S); ++k) {
if constexpr (Is_even_K || !Clear_OOB_K) {
if (Is_even_K || predicate_K(k)) { cute::copy(copy_atom, S(_, m, k), D(_, m, k)); }
} else {
if constexpr (has_with_bool) {
cute::copy(copy_atom.with(predicate_K(k)), S(_, m, k), D(_, m, k));
} else {
if (predicate_K(k)) {
cute::copy(copy_atom, S(_, m, k), D(_, m, k));
} else {
cute::clear(D(_, m, k));
}
}
}
}
}
} else {
if constexpr (!has_with_bool) {
if (predicate_mn) {
#pragma unroll
for (int k = 0; k < size<2>(S); ++k) {
if (Is_even_K || predicate_K(k)) {
cute::copy(copy_atom, S(_, m, k), D(_, m, k));
} else if (Clear_OOB_K) {
cute::clear(D(_, m, k));
}
}
} else {
cute::clear(D(_, m, _));
}
} else {
#pragma unroll
for (int k = 0; k < size<2>(S); ++k) {
cute::copy(copy_atom.with(predicate_mn && (Is_even_K || predicate_K(k))), S(_, m, k), D(_, m, k));
}
}
}
}
}
template <typename Fragment>
CUTLASS_DEVICE void permute_Aregs_fp8(Fragment &frag) {
static_assert(decltype(size<0, 0>(frag))::value == 4);
static_assert(decltype(size<0, 1>(frag))::value == 2);
static_assert(decltype(stride<0, 0>(frag))::value == 1);
static_assert(decltype(stride<0, 1>(frag))::value == 4);
static_assert(sizeof(typename Fragment::value_type) == 1);
int quad_idx = threadIdx.x % 4;
bool lane_03 = quad_idx == 0 || quad_idx == 3;
int selector_upper = lane_03 ? 0x5410 : 0x1054;
int selector_lower = lane_03 ? 0x7632 : 0x3276;
static constexpr int upper_map[4] = {0, 3, 1, 2};
Tensor frag_64b = recast<uint2>(frag);
#pragma unroll
for (int i = 0; i < size(frag_64b); ++i) {
uint32_t upper = frag_64b[i].x;
uint32_t lower = frag_64b[i].y;
uint32_t upper0 = lane_03 ? upper : lower;
uint32_t lower0 = lane_03 ? lower : upper;
upper0 = __shfl_sync(uint32_t(-1), upper0, upper_map[quad_idx], 4);
lower0 = __shfl_sync(uint32_t(-1), lower0, upper_map[quad_idx] ^ 1, 4);
frag_64b[i].x = __byte_perm(upper0, lower0, selector_upper);
frag_64b[i].y = __byte_perm(upper0, lower0, selector_lower);
}
}
template <typename Fragment>
CUTLASS_DEVICE void permute_Cregs_fp8(Fragment &frag) {
static_assert(decltype(size<0, 0>(frag))::value == 2);
static_assert(decltype(size<0, 1>(frag))::value == 2);
static_assert(decltype(size<0, 2>(frag))::value % 2 == 0);
static_assert(decltype(stride<0, 0>(frag))::value == 1);
static_assert(sizeof(typename Fragment::value_type) == 4);
Tensor frag_64b = group_modes<1, 3>(recast<uint2>(frag));
#pragma unroll
for (int mi = 0; mi < size<1>(frag_64b); ++mi) {
#pragma unroll
for (int i = 0; i < size<0, 2>(frag_64b) / 2; ++i) {
cutlass::swap(frag_64b(make_coord(_0{}, _1{}, 2 * i), mi), frag_64b(make_coord(_0{}, _0{}, 2 * i + 1), mi));
}
}
}
template <typename Fragment>
CUTLASS_DEVICE void permute_output_fp8(Fragment &out) {
static_assert(decltype(size<0, 0>(out))::value == 2);
static_assert(decltype(size<0, 1>(out))::value == 2);
static_assert(decltype(size<0, 2>(out))::value % 2 == 0);
static_assert(decltype(stride<0, 0>(out))::value == 1);
static_assert(sizeof(typename Fragment::value_type) == 4);
Tensor frag = group_modes<1, 3>(out);
#pragma unroll
for (int mi = 0; mi < size<1>(frag); ++mi) {
#pragma unroll
for (int j = 0; j < size<0, 1>(frag); ++j) {
#pragma unroll
for (int i = 0; i < size<0, 2>(frag) / 2; ++i) {
cutlass::swap(frag(make_coord(_1{}, j, 2 * i), mi), frag(make_coord(_0{}, j, 2 * i + 1), mi));
}
}
}
}
template <typename Fragment>
CUTLASS_DEVICE void permute_output_fp8_Vcolmajor(Fragment &frag) {
static_assert(decltype(size<0, 0>(frag))::value == 2);
static_assert(decltype(size<0, 1>(frag))::value == 2);
static_assert(decltype(stride<0, 0>(frag))::value == 1);
static_assert(sizeof(typename Fragment::value_type) == 2 || sizeof(typename Fragment::value_type) == 4);
int quad_idx = threadIdx.x % 4;
bool lane_03 = quad_idx == 0 || quad_idx == 3;
static constexpr int upper_map[4] = {0, 2, 3, 1};
using type2 = std::conditional_t<sizeof(typename Fragment::value_type) == 2, uint32_t, uint64_t>;
Tensor frag_2 = group_modes<1, 3>(recast<type2>(frag));
#pragma unroll
for (int mi = 0; mi < size<1>(frag_2); ++mi) {
#pragma unroll
for (int j = 0; j < size<0, 1>(frag_2); ++j) {
#pragma unroll
for (int i = 0; i < size<0, 2>(frag_2) / 2; ++i) {
type2 upper = frag_2(make_coord(_0{}, j, 2 * i), mi);
type2 lower = frag_2(make_coord(_0{}, j, 2 * i + 1), mi);
type2 upper0 = lane_03 ? upper : lower;
type2 lower0 = lane_03 ? lower : upper;
upper0 = __shfl_sync(uint32_t(-1), upper0, upper_map[quad_idx], 4);
lower0 = __shfl_sync(uint32_t(-1), lower0, upper_map[quad_idx] ^ 2, 4);
frag_2(make_coord(_0{}, j, 2 * i), mi) = lane_03 ? upper0 : lower0;
frag_2(make_coord(_0{}, j, 2 * i + 1), mi) = lane_03 ? lower0 : upper0;
}
}
}
}
template <typename Engine, typename Layout>
CUTLASS_DEVICE void apply_softcap(Tensor<Engine, Layout> &tensor, float const softcap){
#pragma unroll
for (int i = 0; i < size(tensor); ++i) {
tensor(i) = cutlass::fast_tanh(tensor(i) * softcap);
}
}
template <typename Engine, typename Layout>
CUTLASS_DEVICE auto calculate_dtanh(Tensor<Engine, Layout> &tensor){
Tensor out = make_fragment_like<float>(tensor);
#pragma unroll
for (int i = 0; i < size(tensor); ++i) {
out(i) = 1.f - (tensor(i) * tensor(i));
}
return out;
}
template<class T>
CUTE_DEVICE T warp_prefix_sum(T val) {
int lane = threadIdx.x % cutlass::NumThreadsPerWarp;
CUTLASS_PRAGMA_UNROLL
for (int i = 1; i < cutlass::NumThreadsPerWarp; i <<= 1) {
T partial_sum = __shfl_up_sync(0xffffffff, val, i);
if (lane >= i) { val += partial_sum; }
}
return val;
}
template<typename T>
CUTE_DEVICE T warp_shfl_get(T val, int src_lane) {
return __shfl_sync(0xffffffff, val, src_lane);
}
template<typename T>
CUTE_DEVICE T warp_shfl_get_last(T val) {
return __shfl_sync(0xffffffff, val, cutlass::NumThreadsPerWarp - 1);
}
CUTE_DEVICE int warp_last_true_laneid(bool cond) {
return __popc(__ballot_sync(0xffffffff, cond));
}
template<class T>
CUTE_DEVICE T warp_uniform(T a) {
return __shfl_sync(0xffffffff, a, 0);
}
CUTLASS_DEVICE
int canonical_warp_group_idx_nosync() {
return threadIdx.x / cutlass::NumThreadsPerWarpGroup;
}
}
''',
    'heuristics.h': r'''/******************************************************************************
* Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
******************************************************************************/
#pragma once
#include <vector>
inline bool should_pack_gqa(bool varlen_q, int seqlen_q, int qhead_per_khead, int blockM) {
if (varlen_q) return true;
auto round_up = [](int a, int b) { return (a + b - 1) / b * b; };
float nopack_gqa_efficiency = float(seqlen_q) / float(round_up(seqlen_q, blockM));
float pack_gqa_efficiency = float(seqlen_q * qhead_per_khead) / float(round_up(seqlen_q * qhead_per_khead, blockM));
return nopack_gqa_efficiency < 0.9 * pack_gqa_efficiency;
};
inline int num_splits_heuristic(int total_mblocks, int num_SMs, int num_n_blocks, int num_m_blocks, int size_one_kv_head, bool is_causal_or_local, int max_splits) {
if (total_mblocks >= 0.8f * num_SMs) {
int const size_l2 = 50 * 1024 * 1024;
if (size_one_kv_head > size_l2 && num_m_blocks >= num_SMs * 2 && !is_causal_or_local) {
return std::min((size_one_kv_head + size_l2 - 1) / size_l2, max_splits);
} else {
return 1;
}
}
if (num_n_blocks <= 4) { return 1; }
max_splits = std::min({max_splits, num_SMs, num_n_blocks});
float max_efficiency = 0.f;
std::vector<float> efficiency;
efficiency.reserve(max_splits);
for (int num_splits = 1; num_splits <= max_splits; num_splits++) {
float n_waves = float(total_mblocks * num_splits) / num_SMs;
float eff = n_waves / ceil(n_waves);
if (eff > max_efficiency) { max_efficiency = eff; }
efficiency.push_back(eff);
}
for (int num_splits = 1; num_splits <= max_splits; num_splits++) {
if (efficiency[num_splits - 1] >= 0.85 * max_efficiency) {
return num_splits;
}
}
return 1;
}
''',
    'cuda_check.h': r'''/******************************************************************************
* Copyright (c) 2024, Tri Dao.
******************************************************************************/
#pragma once
#include <assert.h>
#include <stdlib.h>
#include <cutlass/cutlass.h>
#define CHECK_CUDA(call)                        \
do {                                                                                                  \
cudaError_t status_ = call;                                                                       \
if (status_ != cudaSuccess) {                                                                     \
fprintf(stderr, "CUDA error (%s:%d): %s\n", __FILE__, __LINE__, cudaGetErrorString(status_)); \
exit(1);                                                                                      \
}                                                                                                 \
} while(0)
#define CHECK_CUDA_KERNEL_LAUNCH() CHECK_CUDA(cudaGetLastError())
#define CHECK_CUTLASS(call)                                                                               \
do {                                                                                                  \
cutlass::Status status_ = (call);                                                                 \
if (status_ != cutlass::Status::kSuccess) {                                                        \
fprintf(stderr, "CUTLASS error (%s:%d): %s\n", __FILE__, __LINE__, cutlass::cutlassGetStatusString(status_)); \
exit(1);                                                                                      \
}                                                                                                 \
} while(0)
''',
    'flash_api.cpp': r'''/******************************************************************************
* Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
******************************************************************************/
#include <Python.h>
#include <torch/nn/functional/padding.h>
#include <ATen/cuda/CUDAContextLight.h>
#include <c10/cuda/CUDAGuard.h>
#include <cutlass/numeric_types.h>
#include "flash.h"
#include "static_switch.h"
#include "tile_size.h"
#include "heuristics.h"
#include "cuda_check.h"
extern "C" {
/* Creates a dummy empty _C module that can be imported from Python.
The import from Python will load the .so consisting of this file
in this extension, so that the TORCH_LIBRARY static initializers
below are run. */
PyObject* PyInit__C(void)
{
static struct PyModuleDef module_def = {
PyModuleDef_HEAD_INIT,
"_C",
NULL,
-1,
NULL,
};
return PyModule_Create(&module_def);
}
}
#define CHECK_DEVICE(x) TORCH_CHECK(x.is_cuda(), #x " must be on CUDA")
#define CHECK_SHAPE(x, ...) TORCH_CHECK(x.sizes() == torch::IntArrayRef({__VA_ARGS__}), #x " must have shape (" #__VA_ARGS__ ")")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define PREPARE_VARLEN_MAX_BATCHES_1CTA 992
namespace {
inline at::cuda::CUDAGuard make_cuda_guard_from_tensor(const at::Tensor& t) {
return at::cuda::CUDAGuard(static_cast<c10::DeviceIndex>(t.get_device()));
}
}
void set_params_fprop(Flash_fwd_params &params,
const size_t b,
const size_t seqlen_q,
const size_t seqlen_k,
const size_t seqlen_q_rounded,
const size_t seqlen_k_rounded,
const size_t h,
const size_t h_k,
const size_t d,
const size_t d_rounded,
const at::Tensor q,
const at::Tensor k,
const at::Tensor v,
at::Tensor out,
void *cu_seqlens_q_d,
void *cu_seqlens_k_d,
void *seqused_q,
void *seqused_k,
void *softmax_lse_d,
float p_dropout,
float softmax_scale,
int window_size_left,
int window_size_right,
int attention_chunk,
const float softcap=0.f,
const int sm_margin=0) {
params = {};
params.is_bf16 = q.dtype() == torch::kBFloat16;
params.is_e4m3 = q.dtype() == torch::kFloat8_e4m3fn;
params.q_ptr = q.data_ptr();
params.k_ptr = k.data_ptr();
params.v_ptr = v.data_ptr();
params.q_row_stride = q.stride(-3);
params.k_row_stride = k.stride(-3);
params.v_row_stride = v.stride(-3);
params.q_head_stride = q.stride(-2);
params.k_head_stride = k.stride(-2);
params.v_head_stride = v.stride(-2);
params.v_dim_stride = v.stride(-1);
params.o_ptr = out.data_ptr();
params.o_row_stride = out.stride(-3);
params.o_head_stride = out.stride(-2);
if (cu_seqlens_q_d == nullptr) {
params.q_batch_stride = q.stride(0);
params.o_batch_stride = out.stride(0);
}
if (cu_seqlens_k_d == nullptr) {
params.k_batch_stride = k.stride(0);
params.v_batch_stride = v.stride(0);
}
params.cu_seqlens_q = static_cast<int *>(cu_seqlens_q_d);
params.cu_seqlens_k = static_cast<int *>(cu_seqlens_k_d);
params.seqused_q = static_cast<int *>(seqused_q);
params.seqused_k = static_cast<int *>(seqused_k);
params.softmax_lse_ptr = softmax_lse_d;
params.b = b;
params.h = h;
params.h_k = h_k;
params.seqlen_q = seqlen_q;
params.seqlen_k = seqlen_k;
params.seqlen_q_rounded = seqlen_q_rounded;
params.seqlen_k_rounded = seqlen_k_rounded;
params.d = d;
params.d_rounded = d_rounded;
params.scale_softmax = softmax_scale;
params.softcap = softcap;
params.p_dropout = 1.f - p_dropout;
params.p_dropout_in_uint8_t = uint8_t(std::floor(params.p_dropout * 255.0));
params.rp_dropout = 1.f / params.p_dropout;
TORCH_CHECK(p_dropout < 1.f);
params.is_causal = window_size_left < 0 && window_size_right == 0 && attention_chunk == 0;
params.is_local = (window_size_left >= 0 || window_size_right >= 0 || attention_chunk >= 1) && !params.is_causal;
if (window_size_left < 0) { window_size_left = seqlen_k - 1; }
if (window_size_right < 0) { window_size_right = seqlen_q - 1; }
if (attention_chunk > 0) {
window_size_left = std::min(window_size_left, attention_chunk - 1);
window_size_right = std::min(window_size_right, attention_chunk - 1);
}
params.window_size_left = window_size_left;
params.window_size_right = window_size_right;
params.attention_chunk = attention_chunk;
params.arch = at::cuda::getCurrentDeviceProperties()->major * 10 + at::cuda::getCurrentDeviceProperties()->minor;
params.num_sm = at::cuda::getCurrentDeviceProperties()->multiProcessorCount - sm_margin;
TORCH_CHECK(!params.is_local, "This flash attention build does not support local attention.");
}
void run_mha_fwd(Flash_fwd_params &params, cudaStream_t stream) {
TORCH_CHECK(params.num_splits == 1 && params.arch == 90 && params.is_e4m3 && params.d == 64 && params.dv == 64
&& params.page_table && !params.pagedkv_tma && params.softcap == 0.f, "nomath build: one instantiation only");
run_mha_fwd_<90, cutlass::float_e4m3_t, 64, 64, false, true, false, true>(params, stream);
}
void run_mha_fwd_combine(Flash_fwd_params &params, cudaStream_t stream, bool enable_pdl=false) {
TORCH_CHECK(false, "This flash attention build does not support combine kernels.");
}
inline bool get_pagedkv_tma(Flash_fwd_params const& params) {
if (params.arch < 90 || !params.page_table || params.leftpad_k || params.knew_ptr) { return false; }
auto kBlockMN_kernel_args_sm90 = tile_size_fwd_sm90(params.d_rounded, params.dv_rounded, params.is_causal, params.is_local, params.is_e4m3 ? 1 : 2  , false  , false  , params.softcap > 0.f);
int const kBlockM = std::get<0>(kBlockMN_kernel_args_sm90);
int const kBlockN = std::get<1>(kBlockMN_kernel_args_sm90);
return params.page_size % kBlockN == 0 && params.seqlen_q * (params.h / params.h_k) > kBlockM;
}
inline bool get_pack_gqa(Flash_fwd_params const& params) {
if (params.arch < 90 || (params.page_table && !params.pagedkv_tma) || params.num_splits > 1) { return true; }
if (params.h == params.h_k) { return false; }
auto kBlockMN_kernel_args_sm90 = tile_size_fwd_sm90(params.d_rounded, params.dv_rounded, params.is_causal, params.is_local, params.is_e4m3 ? 1 : 2  , false  , params.page_table && !params.pagedkv_tma, params.softcap > 0.f);
int const kBlockM = std::get<0>(kBlockMN_kernel_args_sm90);
return should_pack_gqa(params.cu_seqlens_q || params.seqused_q, params.seqlen_q, params.h / params.h_k, kBlockM);
}
inline int get_num_splits(Flash_fwd_params const& params) {
return 1;
}
inline int get_max_headdim() {
return 64;
return 0;
}
inline int round_up_headdim(int head_size) {
if (head_size <= 64) { return 64; }
return 256;
}
inline int round_up_headdimv(int head_size) {
if (head_size <= 64) { return 64; }
if (head_size <= 96) { return 96; }
if (head_size <= 128) { return 128; }
if (head_size <= 192) { return 192; }
if (head_size <= 256) { return 256; }
return 512;
}
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
mha_fwd(at::Tensor q,
at::Tensor k,
at::Tensor v,
std::optional<at::Tensor> k_new_,
std::optional<at::Tensor> v_new_,
std::optional<at::Tensor> q_v_,
std::optional<at::Tensor> out_,
std::optional<at::Tensor> cu_seqlens_q_,
std::optional<at::Tensor> cu_seqlens_k_,
std::optional<at::Tensor> cu_seqlens_k_new_,
std::optional<at::Tensor> seqused_q_,
std::optional<at::Tensor> seqused_k_,
std::optional<int64_t> max_seqlen_q_,
std::optional<int64_t> max_seqlen_k_,
std::optional<at::Tensor> page_table_,
std::optional<at::Tensor> kv_batch_idx_,
std::optional<at::Tensor> leftpad_k_,
std::optional<at::Tensor> rotary_cos_,
std::optional<at::Tensor> rotary_sin_,
std::optional<at::Tensor> seqlens_rotary_,
std::optional<at::Tensor> q_descale_,
std::optional<at::Tensor> k_descale_,
std::optional<at::Tensor> v_descale_,
std::optional<double> softmax_scale_,
bool is_causal,
int64_t window_size_left,
int64_t window_size_right,
int64_t attention_chunk,
double softcap,
bool is_rotary_interleaved,
std::optional<at::Tensor> scheduler_metadata_,
int64_t num_splits,
std::optional<bool> pack_gqa_,
int64_t sm_margin
) {
int nomath_ = num_splits <= -10 ? int(-num_splits - 10) : 0;
bool const single_tile_ = ((nomath_ >> 12) & 7) != 0;
int const sched_ = (nomath_ >> 12) & 7;
bool const single_pdl_ = sched_ == 1 || sched_ >= 3;
bool const reg160_ = sched_ == 3 || sched_ == 5;
bool const carveout_ = sched_ >= 4;
nomath_ &= 0xfff;
if (num_splits <= -10) { num_splits = 1; }
auto dprops = at::cuda::getCurrentDeviceProperties();
bool is_sm8x = dprops->major >= 8;
TORCH_CHECK(is_sm8x, "FlashAttention only supports Ampere GPUs or newer.");
auto q_type = q.scalar_type();
TORCH_CHECK(q_type == at::ScalarType::Half || q_type == at::ScalarType::BFloat16 || q_type == at::ScalarType::Float8_e4m3fn,
"FlashAttention only supports fp16, bf16, and fp8_e4m3 data type");
if (dprops->major < 9) {
TORCH_CHECK(q_type == at::ScalarType::Half || q_type == at::ScalarType::BFloat16,
"FlashAttention on Ampere/Ada cards only supports fp16 and bf16 data type");
}
TORCH_CHECK(k.scalar_type() == q_type, "query and key must have the same dtype");
TORCH_CHECK(v.scalar_type() == q_type, "query and value must have the same dtype");
CHECK_DEVICE(q); CHECK_DEVICE(k); CHECK_DEVICE(v);
TORCH_CHECK(q.stride(-1) == 1, "Input tensor must have contiguous last dimension");
TORCH_CHECK(k.stride(-1) == 1, "Input tensor must have contiguous last dimension");
TORCH_CHECK(v.stride(-1) == 1, "Input tensor must have contiguous last dimension");
at::Tensor page_table;
const bool paged_KV = page_table_.has_value();
if (paged_KV) {
page_table = page_table_.value();
CHECK_DEVICE(page_table);
TORCH_CHECK(page_table.dtype() == torch::kInt32, "page_table must have dtype torch.int32");
TORCH_CHECK(page_table.stride(-1) == 1, "page_table must have contiguous last dimension");
}
at::Tensor cu_seqlens_q;
bool const is_varlen_q = cu_seqlens_q_.has_value();
if (is_varlen_q) {
cu_seqlens_q = cu_seqlens_q_.value();
CHECK_DEVICE(cu_seqlens_q); CHECK_CONTIGUOUS(cu_seqlens_q);
TORCH_CHECK(cu_seqlens_q.dtype() == torch::kInt32, "cu_seqlens_q must have dtype torch.int32");
TORCH_CHECK(max_seqlen_q_.has_value(), "max_seqlen_q must be provided if cu_seqlens_q is provided");
}
at::Tensor cu_seqlens_k;
bool const is_varlen_k = cu_seqlens_k_.has_value();
if (is_varlen_k) {
cu_seqlens_k = cu_seqlens_k_.value();
CHECK_DEVICE(cu_seqlens_k); CHECK_CONTIGUOUS(cu_seqlens_k);
TORCH_CHECK(cu_seqlens_k.dtype() == torch::kInt32, "cu_seqlens_k must have dtype torch.int32");
TORCH_CHECK(max_seqlen_k_.has_value(), "max_seqlen_k must be provided if cu_seqlens_k is provided");
TORCH_CHECK(!paged_KV, "If cu_seqlens_k is passed in, then page table is not supported");
TORCH_CHECK(!kv_batch_idx_.has_value(), "If cu_seqlens_k is passed in, then page table is not supported");
}
auto const sizes = q.sizes();
const int batch_size = !is_varlen_q ? sizes[0] : cu_seqlens_q.size(0) - 1;
int seqlen_q = !is_varlen_q ? sizes[1] : max_seqlen_q_.value();
int total_q = !is_varlen_q ? batch_size * sizes[1] : sizes[0];
int num_heads = q.size(-2);
int const head_size = q.size(-1);
int const head_size_v = v.size(-1);
int const max_num_pages_per_seq = !paged_KV ? 0 : page_table.size(1);
int const num_pages = !paged_KV ? 0 : k.size(0);
int const page_size = !paged_KV ? 1 : k.size(1);
int const seqlen_k = !is_varlen_k ? (!paged_KV ? k.size(1) : max_num_pages_per_seq * page_size) : max_seqlen_k_.value();
int const total_k = !is_varlen_k ? batch_size * k.size(1) : k.size(0);
int const num_heads_k = k.size(-2);
int const batch_size_k = !paged_KV ? (!is_varlen_k ? k.size(0) : cu_seqlens_k.size(0) - 1) : page_table.size(0);
double softmax_scale = 1.0 / sqrt(double(head_size));
if (softmax_scale_.has_value()) {
softmax_scale = softmax_scale_.value();
}
if (!kv_batch_idx_.has_value()) {
TORCH_CHECK(batch_size == batch_size_k, "batch_size must be equal to batch_size_k");
}
int const max_headdim = get_max_headdim();
TORCH_CHECK(head_size <= max_headdim, "FlashAttention forward only supports head dimension at most " + std::to_string(max_headdim));
TORCH_CHECK(num_heads % num_heads_k == 0, "Number of heads in key/value must divide number of heads in query");
if (head_size_v != head_size) {
TORCH_CHECK((head_size > 128 && head_size <= 192 && head_size_v > 96 && head_size_v <= 128) ||
(head_size <= 64 && head_size_v <= 512),
"If V headdim is different from Q/K dim, we only support Q/K headdim in (128, 192] and V headdim in (96, 128], "
"or (Q/K <= 64 and V <= 512).");
TORCH_CHECK(dprops->major == 9, "Only Hopper supports different V headdim");
if (head_size_v > 256) {
TORCH_CHECK(q_type == at::ScalarType::Half || q_type == at::ScalarType::BFloat16,
"HeaddimV > 256 requires fp16 and bf16 data type");
}
}
if (window_size_left >= seqlen_k - 1) { window_size_left = -1; }
if (window_size_right >= seqlen_q - 1) { window_size_right = -1; }
if (seqlen_q == 1 && window_size_left == -1 && window_size_right == -1 && attention_chunk == 0) {
if ((head_size <= 64 || head_size > 128) || !paged_KV) {
is_causal = false;
}
}
if (is_causal) { window_size_right = 0; }
if (!is_varlen_q) {
CHECK_SHAPE(q, batch_size, seqlen_q, num_heads, head_size);
} else {
CHECK_SHAPE(q, total_q, num_heads, head_size);
CHECK_SHAPE(cu_seqlens_q, batch_size + 1);
}
if (!paged_KV) {
if (!is_varlen_k) {
CHECK_SHAPE(k, batch_size_k, seqlen_k, num_heads_k, head_size);
CHECK_SHAPE(v, batch_size_k, seqlen_k, num_heads_k, head_size_v);
} else {
CHECK_SHAPE(k, total_k, num_heads_k, head_size);
CHECK_SHAPE(v, total_k, num_heads_k, head_size_v);
CHECK_SHAPE(cu_seqlens_k, batch_size + 1);
}
} else {
CHECK_SHAPE(k, num_pages, page_size, num_heads_k, head_size);
CHECK_SHAPE(v, num_pages, page_size, num_heads_k, head_size_v);
CHECK_SHAPE(page_table, batch_size_k, max_num_pages_per_seq);
}
if (seqused_q_.has_value()){
auto seqused_q = seqused_q_.value();
TORCH_CHECK(seqused_q.dtype() == torch::kInt32, "seqused_q must have dtype int32");
CHECK_DEVICE(seqused_q); CHECK_CONTIGUOUS(seqused_q);
CHECK_SHAPE(seqused_q, batch_size);
}
if (seqused_k_.has_value()) {
auto seqused_k = seqused_k_.value();
TORCH_CHECK(seqused_k.dtype() == torch::kInt32, "seqused_k must have dtype int32");
CHECK_DEVICE(seqused_k); CHECK_CONTIGUOUS(seqused_k);
CHECK_SHAPE(seqused_k, batch_size);
}
if (leftpad_k_.has_value()) {
auto leftpad_k = leftpad_k_.value();
TORCH_CHECK(leftpad_k.dtype() == torch::kInt32, "leftpad_k must have dtype int32");
CHECK_DEVICE(leftpad_k); CHECK_CONTIGUOUS(leftpad_k);
CHECK_SHAPE(leftpad_k, batch_size);
}
bool const is_varlen = is_varlen_q || is_varlen_k || seqused_q_.has_value() || seqused_k_.has_value() || leftpad_k_.has_value();
int const alignment = q_type == torch::kFloat8_e4m3fn ? 16 : 8;
TORCH_CHECK(head_size % alignment == 0, "head_size should be a multiple of " + std::to_string(alignment));
TORCH_CHECK(head_size_v % alignment == 0, "head_size_v should be a multiple of " + std::to_string(alignment));
auto opts = q.options();
auto out_type = q_type == at::ScalarType::Float8_e4m3fn ? at::ScalarType::BFloat16 : q_type;
at::Tensor out;
if (out_.has_value()) {
out = out_.value();
TORCH_CHECK(out.scalar_type() == out_type, "For FP16/BF16 input, output must have the same dtype as inputs. For FP8 input, output must have dtype BF16");
CHECK_DEVICE(out);
TORCH_CHECK(out.stride(-1) == 1, "Output tensor must have contiguous last dimension");
if (!is_varlen_q) {
CHECK_SHAPE(out, batch_size, seqlen_q, num_heads, head_size_v);
} else {
CHECK_SHAPE(out, total_q, num_heads, head_size_v);
}
} else {
out = !is_varlen_q
? torch::empty({batch_size, seqlen_q, num_heads, head_size_v}, opts.dtype(out_type))
: torch::empty({total_q, num_heads, head_size_v}, opts.dtype(out_type));
}
auto round_multiple = [](int x, int m) { return (x + m - 1) / m * m; };
int const head_size_rounded = round_up_headdim(head_size);
int const head_size_v_rounded = head_size_v == head_size ? head_size_rounded : round_up_headdimv(head_size_v);
int const seqlen_q_rounded = round_multiple(seqlen_q, 128);
int const seqlen_k_rounded = round_multiple(seqlen_k, 128);
auto device_guard = make_cuda_guard_from_tensor(q);
at::Tensor softmax_lse;
if (!is_varlen_q) {
softmax_lse = torch::empty({batch_size, num_heads, seqlen_q}, opts.dtype(at::kFloat));
} else {
softmax_lse = torch::empty({num_heads, total_q}, opts.dtype(at::kFloat));
}
Flash_fwd_params params;
set_params_fprop(params,
batch_size,
seqlen_q, seqlen_k,
seqlen_q_rounded, seqlen_k_rounded,
num_heads, num_heads_k,
head_size, head_size_rounded,
q, k, v, out,
!is_varlen_q ? nullptr : cu_seqlens_q.data_ptr(),
!is_varlen_k ? nullptr : cu_seqlens_k.data_ptr(),
seqused_q_.has_value() ? seqused_q_.value().data_ptr() : nullptr,
seqused_k_.has_value() ? seqused_k_.value().data_ptr() : nullptr,
softmax_lse.data_ptr(),
0.f,
softmax_scale,
window_size_left,
window_size_right,
attention_chunk,
softcap,
sm_margin);
params.total_q = total_q;
params.total_k = total_k;
params.b_k = batch_size_k;
params.dv = head_size_v;
params.dv_rounded = head_size_v_rounded;
if (leftpad_k_.has_value()) {
params.leftpad_k = static_cast<int *>(leftpad_k_.value().data_ptr());
}
if (paged_KV) {
params.page_table = page_table.data_ptr<int>();
params.page_table_batch_stride = page_table.stride(0);
}
params.page_size = page_size;
params.num_pages = num_pages;
if (k_new_.has_value()) {
at::Tensor k_new, v_new;
TORCH_CHECK(v_new_.has_value(), "If k_new is supplied, v_new must also be passed in");
TORCH_CHECK(seqused_k_.has_value(), "If k_new is supplied, seqlens_k must also be passed in");
TORCH_CHECK(seqlen_q <= seqlen_k, "If k_new is supplied, it must have seqlen <= the seqlen of the KV cache");
at::Tensor cu_seqlens_k_new;
bool const is_varlen_k_new = cu_seqlens_k_new_.has_value();
if (is_varlen_k_new) {
cu_seqlens_k_new = cu_seqlens_k_new_.value();
CHECK_DEVICE(cu_seqlens_k_new); CHECK_CONTIGUOUS(cu_seqlens_k_new);
TORCH_CHECK(cu_seqlens_k_new.dtype() == torch::kInt32, "cu_seqlens_k_new must have dtype torch.int32");
}
k_new = k_new_.value();
v_new = v_new_.value();
TORCH_CHECK(k_new.dtype() == q_type, "k_new must have the same dtype as query");
TORCH_CHECK(v_new.dtype() == q_type, "v_new must have the same dtype as query");
CHECK_DEVICE(k_new); CHECK_DEVICE(v_new);
TORCH_CHECK(k_new.stride(-1) == 1, "k_new tensor must have contiguous last dimension");
TORCH_CHECK(v_new.stride(-1) == 1, "v_new tensor must have contiguous last dimension");
int seqlen_k_new = !is_varlen_k_new ? k_new.size(1) : 0;
int total_k_new = !is_varlen_k_new ? batch_size * k_new.size(1): k_new.size(0);
if (!is_varlen_k_new) {
CHECK_SHAPE(k_new, batch_size, seqlen_k_new, num_heads_k, head_size);
CHECK_SHAPE(v_new, batch_size, seqlen_k_new, num_heads_k, head_size_v);
} else {
CHECK_SHAPE(k_new, total_k_new, num_heads_k, head_size);
CHECK_SHAPE(v_new, total_k_new, num_heads_k, head_size_v);
CHECK_SHAPE(cu_seqlens_k_new, batch_size + 1);
}
params.seqlen_knew = seqlen_k_new;
params.total_knew = total_k_new;
params.knew_ptr = k_new.data_ptr();
params.vnew_ptr = v_new.data_ptr();
params.knew_row_stride = k_new.stride(-3);
params.vnew_row_stride = v_new.stride(-3);
params.knew_head_stride = k_new.stride(-2);
params.vnew_head_stride = v_new.stride(-2);
if (!is_varlen_k_new) {
params.knew_batch_stride = k_new.stride(0);
params.vnew_batch_stride = v_new.stride(0);
}
if (is_varlen_k_new) {
params.cu_seqlens_knew = static_cast<int*>(cu_seqlens_k_new.data_ptr());
}
}
params.single_tile = single_tile_;
params.single_pdl = single_pdl_;
params.reg160 = reg160_;
params.carveout = carveout_;
bool const use_prepare_varlen = is_varlen && !single_tile_;
params.prepare_varlen_pdl = use_prepare_varlen && params.b <= PREPARE_VARLEN_MAX_BATCHES_1CTA;
params.num_splits_dynamic_ptr = !use_prepare_varlen ? nullptr : reinterpret_cast<int*>(1);
params.pagedkv_tma = get_pagedkv_tma(params);
params.num_splits = num_splits <= 0 ? get_num_splits(params) : num_splits;
params.nomath = nomath_;
params.skip_scheduler_metadata_computation = single_tile_;
params.pack_gqa = pack_gqa_.has_value() ? pack_gqa_.value() : get_pack_gqa(params);
at::Tensor tile_count_semaphore;
bool const scheduler_needs_semaphore = single_tile_ ? false : params.arch >= 90
? (((params.is_causal || params.is_local) && (params.num_splits == 1)) || is_varlen)
: ((params.is_causal && !is_varlen) || (is_varlen && params.num_splits > 1));
params.varlen_sort_batches = !params.is_local;
params.head_swizzle = params.is_causal || params.is_local;
if (scheduler_needs_semaphore || use_prepare_varlen) {
int b_rounded = round_multiple(params.b, 4);
int num_prepare_batch_vectors = use_prepare_varlen ? 2 : 0;
if(params.varlen_sort_batches) { num_prepare_batch_vectors += 1; }
if(params.head_swizzle) { num_prepare_batch_vectors += 1; }
int head_swizzle_offset = b_rounded * (params.varlen_sort_batches ? 3 : 2);
int tile_count_semaphore_offset = b_rounded * num_prepare_batch_vectors;
int metadata_size = int(scheduler_needs_semaphore) + tile_count_semaphore_offset;
params.skip_scheduler_metadata_computation = scheduler_metadata_.has_value();
if (scheduler_metadata_.has_value()) {
at::Tensor scheduler_metadata = scheduler_metadata_.value();
CHECK_DEVICE(scheduler_metadata);
CHECK_SHAPE(scheduler_metadata, metadata_size);
CHECK_CONTIGUOUS(scheduler_metadata);
TORCH_CHECK(scheduler_metadata.dtype() == torch::kInt32, "scheduler_metadata must have dtype int32");
tile_count_semaphore = scheduler_metadata;
} else {
tile_count_semaphore = torch::empty({metadata_size}, opts.dtype(torch::kInt32));
}
if (scheduler_needs_semaphore && !use_prepare_varlen) {
tile_count_semaphore.zero_();
}
params.num_splits_dynamic_ptr = use_prepare_varlen ? tile_count_semaphore.data_ptr<int>() : nullptr;
params.num_m_blocks_ptr =  use_prepare_varlen ? tile_count_semaphore.data_ptr<int>() + b_rounded : nullptr;
params.varlen_batch_idx_ptr =  use_prepare_varlen && params.varlen_sort_batches ? tile_count_semaphore.data_ptr<int>() + b_rounded * 2 : nullptr;
params.num_nheads_in_l2_ptr = use_prepare_varlen && params.head_swizzle ? tile_count_semaphore.data_ptr<int>() + head_swizzle_offset : nullptr;
params.tile_count_semaphore = scheduler_needs_semaphore ? tile_count_semaphore.data_ptr<int>() + tile_count_semaphore_offset : nullptr;
params.tile_count_semaphore_offset = tile_count_semaphore_offset;
}
if (q_v_.has_value()) {
TORCH_CHECK(head_size <= 64, "q_v is only supported for head_size <= 64");
TORCH_CHECK(head_size_v >= 256, "q_v is only supported for hdim_v >= 256.");
TORCH_CHECK(q_type == at::ScalarType::Half || q_type == at::ScalarType::BFloat16,
"q_v is only supported for fp16 and bf16 data type");
TORCH_CHECK(params.arch == 90, "q_v is only supported for Hopper GPUs");
at::Tensor q_v = q_v_.value();
TORCH_CHECK(q_v.dtype() == q_type, "q_v must have the same dtype as query");
CHECK_DEVICE(q_v);
TORCH_CHECK(q_v.stride(-1) == 1, "q_v tensor must have contiguous last dimension");
if (!is_varlen_q) {
CHECK_SHAPE(q_v, batch_size, seqlen_q, num_heads, head_size_v);
} else {
CHECK_SHAPE(q_v, total_q, num_heads, head_size_v);
}
params.qv_ptr = q_v.data_ptr();
params.qv_row_stride = q_v.stride(-3);
params.qv_head_stride = q_v.stride(-2);
if (!is_varlen_q) {
params.qv_batch_stride = q_v.stride(0);
}
}
if (rotary_cos_.has_value()) {
TORCH_CHECK(k_new_.has_value(), "If rotary cos/sin are provided, new key / value to be appended to KV cache must also be provided");
auto rotary_cos = rotary_cos_.value();
CHECK_DEVICE(rotary_cos); CHECK_CONTIGUOUS(rotary_cos);
params.rotary_dim = rotary_cos.size(1) * 2;
TORCH_CHECK(params.rotary_dim <= head_size, "rotary_dim must be <= headdim");
TORCH_CHECK(params.rotary_dim % 16 == 0, "Only rotary dimensions divisible by 16 are currently supported");
const int seqlen_ro = rotary_cos.size(0);
if (paged_KV) {
TORCH_CHECK(seqlen_ro >= seqlen_k, "cos/sin seqlen must be at least the seqlen of KV cache");
}
CHECK_SHAPE(rotary_cos, seqlen_ro, params.rotary_dim / 2);
TORCH_CHECK(rotary_cos.scalar_type() == q_type, "rotary_cos must have the same dtype as query");
TORCH_CHECK(rotary_sin_.has_value(), "If rotary cos is provided, rotary sin must also be provided");
auto rotary_sin = rotary_sin_.value();
CHECK_DEVICE(rotary_sin); CHECK_CONTIGUOUS(rotary_sin);
CHECK_SHAPE(rotary_sin, seqlen_ro, params.rotary_dim / 2);
TORCH_CHECK(rotary_sin.scalar_type() == q_type, "rotary_cos must have the same dtype as query");
params.rotary_cos_ptr = rotary_cos.data_ptr();
params.rotary_sin_ptr = rotary_sin.data_ptr();
params.is_rotary_interleaved = is_rotary_interleaved;
if (seqlens_rotary_.has_value()) {
at::Tensor seqlens_rotary = seqlens_rotary_.value();
CHECK_DEVICE(seqlens_rotary); CHECK_CONTIGUOUS(seqlens_rotary);
TORCH_CHECK(seqlens_rotary.dtype() == torch::kInt32, "seqlens_rotary must have dtype torch.int32");
CHECK_SHAPE(seqlens_rotary, batch_size);
params.seqlens_rotary = seqlens_rotary.data_ptr<int>();
}
} else {
params.rotary_dim = 0;
}
if (kv_batch_idx_.has_value()) {
auto kv_batch_idx = kv_batch_idx_.value();
CHECK_DEVICE(kv_batch_idx); CHECK_CONTIGUOUS(kv_batch_idx);
TORCH_CHECK(kv_batch_idx.scalar_type() == torch::kInt32, "kv_batch_idx must have dtype int32");
params.kv_batch_idx = reinterpret_cast<int *>(kv_batch_idx.data_ptr());
}
at::Tensor out_accum, softmax_lse_accum;
auto outaccum_type = at::ScalarType::Float;
if (params.num_splits > 1) {
TORCH_CHECK(params.num_splits <= 256, "num_splits > 256 not supported");
if (!is_varlen_q) {
out_accum = torch::empty({params.num_splits, batch_size, num_heads, seqlen_q, head_size_v}, opts.dtype(outaccum_type));
softmax_lse_accum = torch::empty({params.num_splits, batch_size, num_heads, seqlen_q}, opts.dtype(at::kFloat));
params.oaccum_batch_stride = out_accum.stride(1);
params.lseaccum_batch_stride = softmax_lse_accum.stride(1);
} else {
out_accum = torch::empty({params.num_splits, num_heads, total_q, head_size_v}, opts.dtype(outaccum_type));
softmax_lse_accum = torch::empty({params.num_splits, num_heads, total_q}, opts.dtype(at::kFloat));
}
params.is_fp32 = false;
params.oaccum_ptr = out_accum.data_ptr();
params.softmax_lseaccum_ptr = softmax_lse_accum.data_ptr();
params.oaccum_split_stride = out_accum.stride(0);
params.oaccum_row_stride = out_accum.stride(-2);
params.oaccum_head_stride = out_accum.stride(-3);
params.lseaccum_split_stride = softmax_lse_accum.stride(0);
params.lseaccum_head_stride = softmax_lse_accum.stride(-2);
}
if (q_type == at::ScalarType::Float8_e4m3fn) {
if (q_descale_.has_value()) {
auto q_descale = q_descale_.value();
CHECK_DEVICE(q_descale);
CHECK_SHAPE(q_descale, batch_size, num_heads_k);
params.q_descale_ptr = q_descale.data_ptr<float>();
params.q_descale_batch_stride = q_descale.stride(0);
params.q_descale_head_stride = q_descale.stride(1);
} else {
params.q_descale_ptr = nullptr;
}
if (k_descale_.has_value()) {
auto k_descale = k_descale_.value();
CHECK_DEVICE(k_descale);
CHECK_SHAPE(k_descale, batch_size, num_heads_k);
params.k_descale_ptr = k_descale.data_ptr<float>();
params.k_descale_batch_stride = k_descale.stride(0);
params.k_descale_head_stride = k_descale.stride(1);
} else {
params.k_descale_ptr = nullptr;
}
if (v_descale_.has_value()) {
auto v_descale = v_descale_.value();
CHECK_DEVICE(v_descale);
CHECK_SHAPE(v_descale, batch_size, num_heads_k);
params.v_descale_ptr = v_descale.data_ptr<float>();
params.v_descale_batch_stride = v_descale.stride(0);
params.v_descale_head_stride = v_descale.stride(1);
} else {
params.v_descale_ptr = nullptr;
}
}
TORCH_CHECK(!params.is_local, "This flash attention build does not support local attention.");
TORCH_CHECK(params.softcap == 0.0, "This flash attention build does not support tanh softcapping.");
TORCH_CHECK(params.num_splits == 1, "This flash attention build does not support splits.");
TORCH_CHECK(!k_new_.has_value(), "This flash attention build does not support appending KV.");
if (total_q > 0 && (total_k + params.total_knew) > 0 && num_heads_k > 0) {
auto stream = at::cuda::getCurrentCUDAStream().stream();
run_mha_fwd(params, stream);
if (params.num_splits > 1) {
if (out_type == at::ScalarType::BFloat16) {
params.is_bf16 = true;
}
run_mha_fwd_combine(params, stream, true  );
} else if (scheduler_needs_semaphore && params.skip_scheduler_metadata_computation) {
tile_count_semaphore.index({torch::indexing::Slice(params.tile_count_semaphore_offset, params.tile_count_semaphore_offset + 1)}).zero_();
}
} else if (total_q > 0 && num_heads_k > 0) {
out.zero_();
softmax_lse.fill_(std::numeric_limits<float>::infinity());
}
return {out, softmax_lse, out_accum, softmax_lse_accum};
}
TORCH_LIBRARY(fa3lt, m) {
m.def("fwd("
"Tensor q,"
"Tensor k,"
"Tensor v,"
"Tensor(k_new!)? k_new = None,"
"Tensor(v_new!)? v_new = None,"
"Tensor? q_v = None,"
"Tensor(out!)? out = None,"
"Tensor? cu_seqlens_q = None,"
"Tensor? cu_seqlens_k = None,"
"Tensor? cu_seqlens_k_new = None,"
"Tensor? seqused_q = None,"
"Tensor? seqused_k = None,"
"int? max_seqlen_q = None,"
"int? max_seqlen_k = None,"
"Tensor? page_table = None,"
"Tensor? kv_batch_idx = None,"
"Tensor? leftpad_k = None,"
"Tensor? rotary_cos = None,"
"Tensor? rotary_sin = None,"
"Tensor? seqlens_rotary = None,"
"Tensor? q_descale = None,"
"Tensor? k_descale = None,"
"Tensor? v_descale = None,"
"float? softmax_scale = None,"
"bool is_causal = False,"
"int window_size_left = -1,"
"int window_size_right = -1,"
"int attention_chunk = 0,"
"float softcap = 0.0,"
"bool is_rotary_interleaved = False,"
"Tensor? scheduler_metadata = None,"
"int num_splits = 0,"
"bool? pack_gqa = None,"
"int sm_margin = 0) -> (Tensor(out!), Tensor, Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(fa3lt, CUDA, m) {
m.impl("fwd", &mha_fwd);
}
''',
    'instantiations/flash_fwd_hdim64_e4m3_paged_sm90.cu': r'''// Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
// Splitting the different template instantiations to different files to speed up compilation.
// This file is auto-generated. See "generate_kernels.py"
#include "flash_fwd_launch_template.h"
template void run_mha_fwd_<90, cutlass::float_e4m3_t, 64, 64, false, true, false, true>(Flash_fwd_params &params, cudaStream_t stream);
''',
}


def _fa3_unit(name, seen):
    """One translation unit of the vendored FA3: `name` with its quoted #includes of the sources above spliced in once."""
    import re
    out = []
    for line in _FA3_SRC[name].splitlines():
        m = re.match(r'\s*#\s*include\s+"([^"]+)"', line)
        if m is None or m.group(1) not in _FA3_SRC:
            out.append(line)
        elif m.group(1) not in seen:
            seen.add(m.group(1))
            out.append(_fa3_unit(m.group(1), seen))
    return "\n".join(out)


LT_SRC = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <map>
#include <tuple>
struct LtPlan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a, b, c; cublasLtMatmulAlgo_t algo; bool ok; };
static cublasLtHandle_t g_lt = nullptr;
static std::map<std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t>, LtPlan> g_plans;
static std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t> plan_key(int64_t T, int64_t N, int64_t K, int64_t wt,
int64_t algo_id, int64_t tile, int64_t cluster, int64_t custom) {
return std::make_tuple(T, N, K, wt, algo_id * 1000000 + tile * 1000 + cluster * 10 + custom);
}
bool lt_plan(int64_t T, int64_t N, int64_t K, int64_t wt, int64_t algo_id, int64_t tile, int64_t cluster,
int64_t custom, int64_t stages) {
auto key = plan_key(T, N, K, wt, algo_id, tile, cluster, custom);
auto it = g_plans.find(key);
if (it != g_plans.end()) return it->second.ok;
if (!g_lt && cublasLtCreate(&g_lt) != CUBLAS_STATUS_SUCCESS) return false;
LtPlan p{}; p.ok = false;
cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
cublasOperation_t ta = wt ? CUBLAS_OP_N : CUBLAS_OP_T, tb = CUBLAS_OP_N;
cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
if (wt) cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, N, K, N); else cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, K, N, K);
cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, K, T, K);
cublasLtMatrixLayoutCreate(&p.c, CUDA_R_16BF, N, T, N);
if (cublasLtMatmulAlgoInit(g_lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
(int)algo_id, &p.algo) == CUBLAS_STATUS_SUCCESS) {
uint32_t t32 = (uint32_t)tile, cu = (uint32_t)custom, st = (uint32_t)stages, one = 1, none = 0;
uint16_t cl = (uint16_t)cluster;
cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &t32, sizeof(t32));
cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &st, sizeof(st));
cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cl, sizeof(cl));
cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &cu, sizeof(cu));
cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &one, sizeof(one));
cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &none, sizeof(none));
cublasLtMatmulHeuristicResult_t r;
if (cublasLtMatmulAlgoCheck(g_lt, p.op, p.a, p.b, p.c, p.c, &p.algo, &r) == CUBLAS_STATUS_SUCCESS &&
r.workspaceSize == 0) p.ok = true;
}
g_plans.emplace(key, p);
return p.ok;
}
torch::Tensor lt_mm(torch::Tensor x, torch::Tensor w, int64_t wt, int64_t algo_id, int64_t tile, int64_t cluster,
int64_t custom, int64_t stages) {
int64_t T = x.size(0), K = x.size(1), N = wt ? w.size(1) : w.size(0);
LtPlan& p = g_plans.at(plan_key(T, N, K, wt, algo_id, tile, cluster, custom));
auto out = torch::empty({T, N}, x.options());
float alpha = 1.f, beta = 0.f;
TORCH_CHECK(cublasLtMatmul(g_lt, p.op, &alpha, w.data_ptr(), p.a, x.data_ptr(), p.b, &beta, out.data_ptr(), p.c,
out.data_ptr(), p.c, &p.algo, nullptr, 0, at::cuda::getCurrentCUDAStream())
== CUBLAS_STATUS_SUCCESS, "lt_mm failed");
return out;
}
"""


def _fa3_build():
    """Build the vendored FA3 instance (hdim 64, e4m3 KV, paged non-TMA, PackGQA): the host API as the C++ source and
    the one kernel instantiation as the CUDA source of a load_inline extension."""
    import flashinfer
    from torch.utils.cpp_extension import load_inline
    cutlass = os.path.join(os.path.dirname(flashinfer.__file__), "data", "cutlass", "include")
    feat = [f"-DFLASHATTENTION_DISABLE_{x}" for x in ("BACKWARD", "SPLIT", "SOFTCAP", "FP16", "HDIM96", "HDIM128", "HDIM192",
            "HDIM256", "SM8x", "HDIMDIFF64", "HDIMDIFF192", "CLUSTER", "APPENDKV", "LOCAL")] + ["-DFA3_ONLY_SINGLE"]
    return load_inline(
        name="okc_a320_fa3_lt", cpp_sources=[_fa3_unit("flash_api.cpp", {"flash_api.cpp"}), LT_SRC],
        cuda_sources=[_fa3_unit("instantiations/flash_fwd_hdim64_e4m3_paged_sm90.cu", {"instantiations/flash_fwd_hdim64_e4m3_paged_sm90.cu"})],
        extra_cflags=["-O3", "-std=c++20", "-fno-gnu-unique"] + feat, functions=["lt_plan", "lt_mm"],
        extra_ldflags=["-lcublasLt"],
        extra_cuda_cflags=["-O3", "-std=c++20", "--use_fast_math", "-DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED",
                           "-DCUTLASS_ENABLE_GDC_FOR_SM90", "-DCUTLASS_DEBUG_TRACE_LEVEL=0", "-DNDEBUG",
                           "-gencode", "arch=compute_90a,code=sm_90a"] + feat,
        extra_include_paths=[cutlass], is_python_module=True, verbose=True)


import os  # noqa: E402
_fa3_mod = _fa3_build()

from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.kvcache.kvcache import store_cache
from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
from sglang.kernels.ops.muse_spark_v12.fused_muse_spark_routing import FusedMuseSparkRouting
from sglang.kernels.ops.muse_spark_v12.fused_norm_gate import FusedRMSNormGate
from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm
from sglang.kernels.ops.muse_spark_v12.norm_residual import fused_norm_residual as _jit_norm_residual
from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (
    fused_post_expert_norm_weighted_sum,
)
from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
from sglang.srt.layers.muse_spark_layers import (
    MuseSpark1xNormPreservingResidualConnection,
    MuseSpark1xRMSNorm,
    MuseSpark1xRMSNormWithInputScale,
)
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl
from sglang.kernels.ops.gemm.tiny_gemm import can_use_tiny_gemm, tiny_gemm_bf16
from sglang.kernels.ops.muse_spark_v12.router_gemm import router_gemm
from flashinfer.gemm import tinygemm_bf16
from sglang.kernels.ops.muse_spark_v12.norm_gate import rms_norm_gate
from sglang.kernels.ops.muse_spark_v12.norm_residual import fused_norm_residual as _fused_norm_residual


class Weights(TypedDict):
    qkv_gate: torch.Tensor
    o: torch.Tensor
    attn_residual_gate: torch.Tensor
    pre_ffn_norm: torch.Tensor
    router: torch.Tensor
    router_bias: torch.Tensor
    pooler: torch.Tensor
    pre_expert_norm: torch.Tensor
    w13: torch.Tensor
    w13_sf: torch.Tensor
    w13_gs: torch.Tensor
    w2: torch.Tensor
    w2_sf: torch.Tensor
    w2_gs: torch.Tensor
    post_expert_norm: torch.Tensor
    unpooler: torch.Tensor
    post_ffn_norm: torch.Tensor
    ffn_residual_gate: torch.Tensor
    next_pre_attn_norm: torch.Tensor


class Config(TypedDict):
    batch: int
    q_len: int
    tokens: int
    hidden: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    window: int
    rope_theta: float
    qk_scale_factor: float
    sm_scale: float
    kv_scale: float
    n_experts: int
    top_k: int
    local_experts: int


class Inputs(TypedDict):
    stream: torch.Tensor
    attn_input: torch.Tensor
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    positions: torch.Tensor
    cache_loc: torch.Tensor
    cache_seqlens: torch.Tensor
    cu_seqlens_q: torch.Tensor
    scheduler_metadata: torch.Tensor | None
    k_scale: torch.Tensor
    v_scale: torch.Tensor
    page_table: torch.Tensor
    seq_lens: torch.Tensor
    local_start: torch.Tensor
    config: Config


HIDDEN = 8192
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
FP8 = torch.float8_e4m3fn
N_EXPERTS = 256
TOP_K = 8
LOCAL_EXPERTS = 32
D_EXPERT = 4096
ROUTER_FP32_MAX_TOKENS = 8
SLICED_UNPOOL_MAX_TOKENS = 8
UNPOOL_SLICE = HIDDEN // 8
BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)
ROPE_POSITIONS = 1 << 21
ROPE_THETA = 500_000.0


import triton
import triton.language as tl
import triton.language.extra.cuda  # noqa: F401  (a211: tl.extra.cuda.gdc_launch_dependents)
from torch.utils.cpp_extension import load_inline
import re as _okc_re
_okc_torch_load_inline = load_inline
_OKC_SHIM_COMMON = r"""
#include <cstdint>
#include <cstddef>
#include <vector>
#include <string>
#include <sstream>
#include <stdexcept>
#include <initializer_list>
#include <cuda.h>
#include <cuda_runtime.h>
namespace okc_shim {
enum class ST : int8_t { Byte = 0, Char = 1, Short = 2, Int = 3, Long = 4, Half = 5, Float = 6, Double = 7,
  Bool = 11, BFloat16 = 15, Float8_e4m3fn = 24 };
struct Opt { ST dt; int dev; Opt dtype(ST d) const { return Opt{d, dev}; } };
struct Tensor {
  void* p; int64_t sz[16]; int64_t st[16]; int nd; ST dt; int dev; int slot;
  template <class T> T* data_ptr() const { return reinterpret_cast<T*>(p); }
  void* data_ptr() const { return p; }
  int64_t dim() const { return nd; }
  int64_t size(int64_t i) const { return sz[i < 0 ? i + nd : i]; }
  int64_t stride(int64_t i) const { return st[i < 0 ? i + nd : i]; }
  int64_t numel() const { int64_t n = 1; for (int i = 0; i < nd; ++i) n *= sz[i]; return n; }
  bool is_contiguous() const {
    int64_t e = 1;
    for (int i = nd - 1; i >= 0; --i) { if (sz[i] != 1 && st[i] != e) return false; e *= sz[i]; }
    return true;
  }
  ST scalar_type() const { return dt; }
  ST dtype() const { return dt; }
  Opt options() const { return Opt{dt, dev}; }
};
__attribute__((visibility("hidden"))) Tensor empty(const int64_t* sizes, int n, Opt o);
__attribute__((visibility("hidden"))) cudaStream_t stream();
inline void cat(std::ostringstream&) {}
template <class A, class... R> void cat(std::ostringstream& s, const A& a, const R&... r) { s << a; cat(s, r...); }
template <class... A> [[noreturn]] void fail(const char* what, const A&... a) {
  std::ostringstream s; s << what << ": "; cat(s, a...); throw std::runtime_error(s.str());
}
}
"""

_OKC_SHIM_CU = _OKC_SHIM_COMMON + r"""
// okc_shim .cu, host-compiled with -fno-gnu-unique (this line also keeps ccache from reusing an object built without it)
namespace torch {
using okc_shim::Tensor;
constexpr okc_shim::ST kUInt8 = okc_shim::ST::Byte, kInt8 = okc_shim::ST::Char, kInt16 = okc_shim::ST::Short,
  kInt32 = okc_shim::ST::Int, kInt = okc_shim::ST::Int, kInt64 = okc_shim::ST::Long, kLong = okc_shim::ST::Long,
  kFloat16 = okc_shim::ST::Half, kHalf = okc_shim::ST::Half, kFloat32 = okc_shim::ST::Float,
  kFloat = okc_shim::ST::Float, kFloat64 = okc_shim::ST::Double, kBool = okc_shim::ST::Bool,
  kBFloat16 = okc_shim::ST::BFloat16, kFloat8_e4m3fn = okc_shim::ST::Float8_e4m3fn;
inline Tensor empty(std::initializer_list<int64_t> s, okc_shim::Opt o) { return okc_shim::empty(s.begin(), (int)s.size(), o); }
}
namespace at {
struct BFloat16 { uint16_t x; };
struct Half { uint16_t x; };
namespace cuda {
struct CUDAStream { cudaStream_t s; operator cudaStream_t() const { return s; } cudaStream_t stream() const { return s; } };
inline CUDAStream getCurrentCUDAStream() { return CUDAStream{okc_shim::stream()}; }
}
}
#define TORCH_CHECK(cond, ...) do { if (!(cond)) okc_shim::fail("check failed: " #cond, ##__VA_ARGS__); } while (0)
#define C10_CUDA_CHECK(expr) do { cudaError_t okc_e_ = (expr); \
  if (okc_e_ != cudaSuccess) okc_shim::fail("CUDA error", cudaGetErrorString(okc_e_)); } while (0)
#define C10_CUDA_KERNEL_LAUNCH_CHECK() C10_CUDA_CHECK(cudaGetLastError())
"""

_OKC_SHIM_CPP = r"""
#include <torch/csrc/utils/pybind.h>
#include <torch/csrc/Exceptions.h>
#include <ATen/core/Tensor.h>
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAStream.h>
""" + _OKC_SHIM_COMMON + r"""
namespace okc_shim {
static thread_local std::vector<at::Tensor> slots;
cudaStream_t stream() { return c10::cuda::getCurrentCUDAStream().stream(); }
static Tensor view(const at::Tensor& t) {
  Tensor v{};
  v.p = t.defined() ? t.data_ptr() : nullptr;
  v.nd = t.defined() ? (int)t.dim() : 0;
  TORCH_CHECK(v.nd <= 16, "okc_shim: rank > 16");
  for (int i = 0; i < v.nd; ++i) { v.sz[i] = t.size(i); v.st[i] = t.stride(i); }
  v.dt = t.defined() ? (ST)(int8_t)t.scalar_type() : ST::Float;
  v.dev = t.defined() && t.is_cuda() ? t.get_device() : -1;
  v.slot = (int)slots.size();
  slots.push_back(t);
  return v;
}
Tensor empty(const int64_t* sizes, int n, Opt o) {
  auto opts = at::TensorOptions().dtype((at::ScalarType)(int8_t)o.dt).device(o.dev < 0 ? at::Device(at::kCPU) : at::Device(at::kCUDA, o.dev));
  return view(at::empty(at::IntArrayRef(sizes, (size_t)n), opts));
}
static at::Tensor back(const Tensor& v) { return slots.at(v.slot); }
static std::vector<at::Tensor> back(const std::vector<Tensor>& v) {
  std::vector<at::Tensor> r; for (auto& x : v) r.push_back(back(x)); return r;
}
struct Frame { size_t base; Frame() : base(slots.size()) {} ~Frame() { slots.resize(base); } };
}
"""

_OKC_DECL = _okc_re.compile(r"((?:std::vector\s*<\s*torch::Tensor\s*>)|torch::Tensor|void|int64_t|int|double|bool)\s+(\w+)\s*\(([^)]*)\)\s*;", _okc_re.S)
_OKC_TORCH_INC = _okc_re.compile(r"^[ \t]*#[ \t]*include[ \t]*<(?:torch|ATen|c10)/[^>]*>[ \t]*$", _okc_re.M)
_OKC_ARG_TYPES = {"torch::Tensor", "int64_t", "double", "bool", "int"}

# cpp-only extensions: torch/extension.h (the whole C++ frontend, ~13 s of g++) -> the pybind binding and the
# ATen pieces their host code uses; the source is otherwise unchanged
_OKC_LEANH = r"""
#include <torch/csrc/utils/pybind.h>
#include <torch/csrc/Exceptions.h>
#include <ATen/core/Tensor.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/zeros.h>
#include <c10/cuda/CUDAStream.h>
namespace torch {
using namespace at;
constexpr auto kUInt8 = at::kByte, kInt8 = at::kChar, kInt16 = at::kShort, kInt32 = at::kInt, kInt64 = at::kLong,
  kFloat16 = at::kHalf, kFloat32 = at::kFloat, kFloat64 = at::kDouble;
}
"""
_OKC_EXTINC = _okc_re.compile(r"^[ \t]*#[ \t]*include[ \t]*<torch/extension\.h>[ \t]*$", _okc_re.M)


def _okc_join(s):
    return "\n".join(s) if isinstance(s, (list, tuple)) else (s or "")


def _okc_shim_sources(cpp_sources, cuda_sources, functions):
    """(cpp, cuda) rewritten for the torch-free nvcc pass, or None when a declaration falls outside what it handles."""
    cpp, cu = _okc_join(cpp_sources), _okc_join(cuda_sources)
    body = _OKC_TORCH_INC.sub("", cpp)
    decls = {m.group(2): m for m in _OKC_DECL.finditer(body)}
    if not cu or not functions or "{" in body or set(functions) - set(decls):
        return None
    if _okc_re.sub(_OKC_DECL, "", body).strip():
        return None
    wrappers = []
    for f in functions:
        ret, _, params = decls[f].groups()
        ps = [" ".join(p.split()) for p in params.split(",") if p.strip()]
        args = []
        for p in ps:
            t, n = p.rsplit(" ", 1)
            if t not in _OKC_ARG_TYPES:
                return None
            args.append((t, n))
        rr = _okc_re.sub(r"\s+", "", ret)
        if rr in ("void", "int", "int64_t", "double", "bool") and all(t != "torch::Tensor" for t, _ in args):
            wrappers.append(decls[f].group(0))
            continue
        sret = {"torch::Tensor": "okc_shim::Tensor", "std::vector<torch::Tensor>": "std::vector<okc_shim::Tensor>"}.get(rr, ret)
        sig_s = ", ".join(("okc_shim::Tensor " if t == "torch::Tensor" else t + " ") + n for t, n in args)
        sig_a = ", ".join(("at::Tensor " if t == "torch::Tensor" else t + " ") + n for t, n in args)
        call = f"{f}(" + ", ".join(f"okc_shim::view({n})" if t == "torch::Tensor" else n for t, n in args) + ")"
        inner = f"{sret} {f}({sig_s});"
        aret = {"torch::Tensor": "at::Tensor", "std::vector<torch::Tensor>": "std::vector<at::Tensor>"}.get(rr, ret)
        if rr in ("torch::Tensor", "std::vector<torch::Tensor>"):
            b = f"{inner} okc_shim::Frame fr; return okc_shim::back({call});"
        elif rr == "void":
            b = f"{inner} okc_shim::Frame fr; {call};"
        else:
            b = f"{inner} okc_shim::Frame fr; return {call};"
        wrappers.append(f"{aret} {f}({sig_a}) {{ {b} }}")
    cu = _OKC_SHIM_CU + _OKC_TORCH_INC.sub("", cu)
    cpp = _OKC_SHIM_CPP + "\n".join(wrappers) + "\n"
    return cpp, cu


def _okc_fast_load_inline(name, cpp_sources, cuda_sources=None, functions=None, **kw):
    if not cuda_sources and len(_OKC_EXTINC.findall(_okc_join(cpp_sources))) == 1:
        kw["extra_cflags"] = list(kw.get("extra_cflags") or []) + ["-fno-gnu-unique"]
        return _okc_torch_load_inline(name + "_lh", _OKC_EXTINC.sub(_OKC_LEANH, _okc_join(cpp_sources)), functions=functions,
                                  no_implicit_headers=True, **kw)
    s = _okc_shim_sources(cpp_sources, cuda_sources, functions) if cuda_sources else None
    if s is None:
        return _okc_torch_load_inline(name, cpp_sources, cuda_sources=cuda_sources, functions=functions, **kw)
    kw["extra_cuda_cflags"] = list(kw.get("extra_cuda_cflags") or []) + ["-Xcompiler", "-fno-gnu-unique"]
    return _okc_torch_load_inline(name + "_shim3", s[0], cuda_sources=s[1], functions=functions, no_implicit_headers=True, **kw)


load_inline = _okc_fast_load_inline

LOG2E = 1.4426950408889634

_PDL_FNS = r"""#include <c10/cuda/CUDAException.h>
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
template <typename... KArgs, typename... Args>
static inline void launch_pdl(void (*k)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, Args... args) {
cudaLaunchConfig_t cfg = {};
cfg.gridDim = grid;
cfg.blockDim = block;
cfg.dynamicSmemBytes = smem;
cfg.stream = st;
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, static_cast<KArgs>(args)...));
}
"""


@triton.jit
def _slice_sum(P, SL, NSL: tl.constexpr, mask, RAW: tl.constexpr = False):
    """Sum of NSL FP32 slices at P, P + SL, ..., rounded to BF16 (as the GEMM's BF16 output), as FP32. RAW: the FP32
    sum, unrounded."""
    acc = tl.load(P, mask=mask, other=0.0)
    for i in tl.static_range(1, NSL):
        acc += tl.load(P + i * SL, mask=mask, other=0.0)
    if RAW:
        return acc
    return acc.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _prep_kernel(QKV, POS, LOC, COSSIN, KC, VC, QOUT, KSCALE, VSCALE,
                 ROPE: tl.constexpr, SCALED: tl.constexpr, GOUT=None, SL=0, NSL: tl.constexpr = 0, TRIG: tl.constexpr = False):
    """One token: per-head RMSNorm of q and k, interleaved RoPE, E4M3 q out, E4M3 k/v into the cache. NSL > 0:
    QKV holds NSL FP32 K-slices of qkv_gate's output, SL apart; their FP32 sum is the input, and the (BF16) gate
    columns go to GOUT (BF16 [T, 2304])."""
    if TRIG:
        tl.extra.cuda.gdc_launch_dependents()
    t = tl.program_id(0)
    h = tl.arange(0, 16)[:, None]
    d = tl.arange(0, 64)[None, :]
    base = QKV + t * 2304
    hk = tl.arange(0, 2)[:, None]
    if NSL > 0:
        q = _slice_sum(base + h * 64 + d, SL, NSL, (h < 16) & (d < 64), RAW=True)
        k = _slice_sum(base + 1024 + hk * 64 + d, SL, NSL, (hk < 2) & (d < 64), RAW=True)
        v = _slice_sum(base + 1152 + hk * 64 + d, SL, NSL, (hk < 2) & (d < 64), RAW=True)
        g = _slice_sum(base + 1280 + h * 64 + d, SL, NSL, (h < 16) & (d < 64))
        tl.store(GOUT + t * 2304 + 1280 + h * 64 + d, g.to(tl.bfloat16))
    else:
        q = tl.load(base + h * 64 + d).to(tl.float32)
        k = tl.load(base + 1024 + hk * 64 + d).to(tl.float32)
        v = tl.load(base + 1152 + hk * 64 + d).to(tl.float32)
    qr = tl.rsqrt(tl.sum(q * q, 1)[:, None] / 64 + 1e-5)
    kr = tl.rsqrt(tl.sum(k * k, 1)[:, None] / 64 + 1e-5)
    q = q * qr
    k = k * kr
    if ROPE:
        pos = tl.load(POS + t)
        cs = COSSIN + pos * 64 + d // 2
        cos = tl.load(cs)
        sin = tl.load(cs + 32)
        sin = tl.where(d % 2 == 0, -sin, sin)
        qp = tl.load(base + h * 64 + (d ^ 1)).to(tl.float32) * qr
        kp = tl.load(base + 1024 + hk * 64 + (d ^ 1)).to(tl.float32) * kr
        q = q * cos + qp * sin
        k = k * cos + kp * sin
    if SCALED:
        k = k / tl.load(KSCALE)
        v = v / tl.load(VSCALE)
    tl.store(QOUT + t * 1024 + h * 64 + d, q.to(tl.float8e4nv))
    row = tl.load(LOC + t)
    tl.store(KC + row * 128 + hk * 64 + d, k.to(tl.float8e4nv))
    tl.store(VC + row * 128 + hk * 64 + d, v.to(tl.float8e4nv))


@triton.jit
def _merge_gate_kernel(OP, LSEP, QKV, OUT, L: tl.constexpr, S: tl.constexpr, SP: tl.constexpr):
    """One (token, head): merge its splits, RMSNorm over the head, times sigmoid(gate); BF16 out."""
    t = tl.program_id(0)
    h = tl.program_id(1)
    b = t // L
    i = t % L
    M: tl.constexpr = L * 16
    sp = tl.arange(0, SP)
    d = tl.arange(0, 64)
    row = (b * S + sp) * M + i * 16 + h
    lse = tl.load(LSEP + row, mask=sp < S, other=float("-inf"))
    mx = tl.max(lse, 0)
    mx = tl.where(mx == float("-inf"), 0.0, mx)
    w = tl.exp2(lse - mx)
    w = w / tl.sum(w, 0)
    o = tl.load(OP + row[:, None] * 64 + d[None, :], mask=(sp < S)[:, None] & (w > 0)[:, None], other=0.0)
    acc = tl.sum(o * w[:, None], 0)
    acc = acc.to(tl.bfloat16).to(tl.float32)
    acc = acc * tl.rsqrt(tl.sum(acc * acc, 0) / 64 + 1e-5)
    g = tl.load(QKV + t * 2304 + 1280 + h * 64 + d).to(tl.float32)
    acc = acc * tl.sigmoid(g)
    tl.store(OUT + t * 1024 + h * 64 + d, acc.to(tl.bfloat16))


CUDA_SRC = r"""#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
namespace okc {
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
unsigned s = (unsigned)__cvta_generic_to_shared(smem);
int n = valid ? 16 : 0;
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(gmem), "r"(n));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
__device__ __forceinline__ void mma_e4m3(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_f16(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
uint32_t r; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r;
}
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t x16) {
__half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(x16 & 0xffff), __NV_E4M3);
return (uint32_t)h.x | ((uint32_t)h.y << 16);
}
__device__ __forceinline__ uint32_t pack_f16(float lo, float hi) {
__half2 h = __floats2half2_rn(lo, hi);
return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint4 lds128(const uint8_t* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ int k_swz(int row, int c) { return row * 128 + ((c ^ ((row & 1) << 2)) << 4); }
__device__ __forceinline__ int v_swz(int row, int c) { return row * 128 + ((c ^ (((row >> 1) & 3) << 1)) << 4); }
template <int L, int NW, int TN, int KT, int STAGES, int PAGE>
__global__ void __launch_bounds__(NW * 32) attn_split(
const uint8_t* __restrict__ Q, const uint8_t* __restrict__ KC, const uint8_t* __restrict__ VC,
const int* __restrict__ PT, int stride_pt, const int* __restrict__ SEQ, int window, int S,
float* __restrict__ OP, float* __restrict__ LSEP, const float* __restrict__ kscale_p,
const float* __restrict__ vscale_p, float qk_scale_log2, int scaled) {
constexpr int M = L * 16;
constexpr int NT = NW * 32;
constexpr int CH = TN * 8 / NT;
constexpr int ROWS_STEP = NT / 8;
static_assert(CH * NT == TN * 8, "tile");
extern __shared__ __align__(128) uint8_t smem[];
uint8_t* Ks = smem;
uint8_t* Vs = smem + STAGES * TN * 128;
const int s_id = blockIdx.x, b = blockIdx.y;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
const int seqlen = SEQ[b];
int lo = 0;
if (window > 0) lo = max(seqlen - L - window + 1, 0);
const int n_keys = seqlen - lo;
int chunk = (n_keys + S - 1) / S;
chunk = (chunk + TN - 1) / TN * TN;
const int start = lo + s_id * chunk;
const int end = min(start + chunk, seqlen);
const int ntiles = end > start ? (end - start + TN - 1) / TN : 0;
const int* pt = PT + (long)b * stride_pt;
const int crow = tid >> 3, cc = tid & 7;
int prow[CH];
auto load_rows = [&](int tile) {
#pragma unroll
for (int k = 0; k < CH; k++) {
int tok = start + tile * TN + crow + k * ROWS_STEP;
int r = -1;
if (tile < ntiles && tok < end) {
if (PAGE == 1) r = __ldg(pt + tok);
else r = __ldg(pt + tok / PAGE) * PAGE + tok % PAGE;
}
prow[k] = r;
}
};
auto issue = [&](int tile) {
int st = tile % STAGES;
uint8_t* ks = Ks + st * TN * 128;
uint8_t* vs = Vs + st * TN * 128;
#pragma unroll
for (int k = 0; k < CH; k++) {
int row = crow + k * ROWS_STEP;
bool ok = prow[k] >= 0;
long gr = ok ? (long)prow[k] * 128 + cc * 16 : 0;
cp_async16(ks + k_swz(row, cc), KC + gr, ok);
cp_async16(vs + v_swz(row, cc), VC + gr, ok);
}
};
const int mi = warp % L;
const int qtok = b * L + mi;
const int qpos = seqlen - L + mi;
uint4 qlo = *reinterpret_cast<const uint4*>(Q + (long)qtok * 1024 + g * 64 + tig * 16);
uint4 qhi = *reinterpret_cast<const uint4*>(Q + (long)qtok * 1024 + (g + 8) * 64 + tig * 16);
float scale = qk_scale_log2;
if (scaled) scale *= *kscale_p;
float o[16][4];
#pragma unroll
for (int j = 0; j < 16; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
load_rows(0);
#pragma unroll
for (int t = 0; t < STAGES - 1; t++) {
issue(t);
cp_commit();
load_rows(t + 1);
}
for (int it = 0; it < ntiles; it++) {
cp_wait<STAGES - 2>();
__syncthreads();
issue(it + STAGES - 1);
cp_commit();
load_rows(it + STAGES);
const int st = it % STAGES;
const uint8_t* ks = Ks + st * TN * 128;
const uint8_t* vs = Vs + st * TN * 128;
const int tbase = start + it * TN;
for (int sub = warp / L; sub < TN / KT; sub += NW / L) {
const int r0 = sub * KT;
float sc[KT / 8][4];
#pragma unroll
for (int nt = 0; nt < KT / 8; nt++) {
int row = r0 + nt * 8 + g;
uint4 ka = lds128(ks + k_swz(row, tig));
uint4 kb = lds128(ks + k_swz(row, tig + 4));
sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
mma_e4m3(sc[nt], qlo.x, 0u, qlo.y, 0u, ka.x, ka.y);
mma_e4m3(sc[nt], qlo.z, 0u, qlo.w, 0u, ka.z, ka.w);
mma_e4m3(sc[nt], 0u, qhi.x, 0u, qhi.y, kb.x, kb.y);
mma_e4m3(sc[nt], 0u, qhi.z, 0u, qhi.w, kb.z, kb.w);
}
float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
for (int nt = 0; nt < KT / 8; nt++) {
#pragma unroll
for (int e = 0; e < 2; e++) {
int tok = tbase + r0 + nt * 8 + 2 * tig + e;
bool vis = tok < end;
if (L > 1) {
vis = vis && tok <= qpos;
if (window > 0) vis = vis && tok > qpos - window;
}
sc[nt][e] = vis ? sc[nt][e] * scale : -INFINITY;
sc[nt][2 + e] = vis ? sc[nt][2 + e] * scale : -INFINITY;
mx0 = fmaxf(mx0, sc[nt][e]);
mx1 = fmaxf(mx1, sc[nt][2 + e]);
}
}
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
float mu0 = mn0 == -INFINITY ? 0.f : mn0, mu1 = mn1 == -INFINITY ? 0.f : mn1;
float al0 = exp2f(m0 - mu0), al1 = exp2f(m1 - mu1);
m0 = mn0; m1 = mn1;
uint32_t pa[KT / 8][2];
float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
for (int nt = 0; nt < KT / 8; nt++) {
float p0 = exp2f(sc[nt][0] - mu0), p1 = exp2f(sc[nt][1] - mu0);
float p2 = exp2f(sc[nt][2] - mu1), p3 = exp2f(sc[nt][3] - mu1);
ps0 += p0 + p1; ps1 += p2 + p3;
pa[nt][0] = pack_f16(p0, p1);
pa[nt][1] = pack_f16(p2, p3);
}
l0 = l0 * al0 + ps0;
l1 = l1 * al1 + ps1;
#pragma unroll
for (int j = 0; j < 16; j++) { o[j][0] *= al0; o[j][1] *= al0; o[j][2] *= al1; o[j][3] *= al1; }
#pragma unroll
for (int kk = 0; kk < KT / 16; kk++) {
int rr = r0 + kk * 16 + 2 * tig;
uint4 va = lds128(vs + v_swz(rr, g));
uint4 vb = lds128(vs + v_swz(rr + 1, g));
uint4 vc = lds128(vs + v_swz(rr + 8, g));
uint4 vd = lds128(vs + v_swz(rr + 9, g));
const uint32_t* A = &va.x; const uint32_t* B = &vb.x; const uint32_t* C = &vc.x; const uint32_t* D = &vd.x;
#pragma unroll
for (int w = 0; w < 4; w++) {
uint32_t lo1 = prmt(A[w], B[w], 0x5140), hi1 = prmt(A[w], B[w], 0x7362);
uint32_t lo2 = prmt(C[w], D[w], 0x5140), hi2 = prmt(C[w], D[w], 0x7362);
uint32_t b0[4] = {e4m3x2_to_f16x2(lo1), e4m3x2_to_f16x2(lo1 >> 16), e4m3x2_to_f16x2(hi1), e4m3x2_to_f16x2(hi1 >> 16)};
uint32_t b1[4] = {e4m3x2_to_f16x2(lo2), e4m3x2_to_f16x2(lo2 >> 16), e4m3x2_to_f16x2(hi2), e4m3x2_to_f16x2(hi2 >> 16)};
#pragma unroll
for (int q = 0; q < 4; q++)
mma_f16(o[4 * w + q], pa[2 * kk][0], pa[2 * kk][1], pa[2 * kk + 1][0], pa[2 * kk + 1][1], b0[q], b1[q]);
}
}
}
}
cp_wait<0>();
__syncthreads();
constexpr int WPM = NW / L;
float* wo = reinterpret_cast<float*>(smem);
float* wm = wo + NW * 16 * 64;
float* wl = wm + NW * 16;
l0 += __shfl_xor_sync(0xffffffff, l0, 1);
l0 += __shfl_xor_sync(0xffffffff, l0, 2);
l1 += __shfl_xor_sync(0xffffffff, l1, 1);
l1 += __shfl_xor_sync(0xffffffff, l1, 2);
if (tig == 0) {
wm[warp * 16 + g] = m0; wm[warp * 16 + g + 8] = m1;
wl[warp * 16 + g] = l0; wl[warp * 16 + g + 8] = l1;
}
{
const int row = tig < 2 ? g : g + 8;
const int ei = tig < 2 ? 0 : 2;
#pragma unroll
for (int j = 0; j < 16; j++) {
#pragma unroll
for (int e = 0; e < 2; e++) {
int c = 2 * tig + e;
int dim = 16 * c + j - (tig < 2 ? 0 : 64);
wo[(warp * 16 + row) * 64 + dim] = o[j][ei + e];
}
}
}
__syncthreads();
float vscale = scaled ? *vscale_p : 1.f;
for (int idx = tid; idx < M * 64; idx += NT) {
int R = idx >> 6, d = idx & 63;
int i = R >> 4, h = R & 15;
float mm = -INFINITY;
#pragma unroll
for (int k = 0; k < WPM; k++) mm = fmaxf(mm, wm[((i + k * L) * 16) + h]);
float mu = mm == -INFINITY ? 0.f : mm;
float ls = 0.f, acc = 0.f;
#pragma unroll
for (int k = 0; k < WPM; k++) {
int w = i + k * L;
float f = exp2f(wm[w * 16 + h] - mu);
ls += wl[w * 16 + h] * f;
acc += wo[(w * 16 + h) * 64 + d] * f;
}
long base = ((long)b * S + s_id) * M + R;
OP[base * 64 + d] = ls > 0.f ? acc / ls * vscale : 0.f;
if (d == 0) LSEP[base] = ls > 0.f ? mu + log2f(ls) : -INFINITY;
}
}
}
template <int L, int NW, int TN, int KT, int STAGES>
static void launch_t(torch::Tensor& q, torch::Tensor& kc, torch::Tensor& vc, torch::Tensor& pt, torch::Tensor& seq,
int window, int S, int page, torch::Tensor& op, torch::Tensor& lsep, torch::Tensor& ks,
torch::Tensor& vs, double qk_scale_log2, int scaled) {
int batch = seq.size(0);
dim3 grid(S, batch);
size_t smem = (size_t)2 * STAGES * TN * 128;
size_t comb = (size_t)NW * 16 * 64 * 4 + NW * 16 * 8;
if (comb > smem) smem = comb;
auto st = at::cuda::getCurrentCUDAStream();
#define OKC_ARGS q.data_ptr<uint8_t>(), kc.data_ptr<uint8_t>(), vc.data_ptr<uint8_t>(), pt.data_ptr<int>(), (int)pt.stride(0), \
seq.data_ptr<int>(), window, S, op.data_ptr<float>(), lsep.data_ptr<float>(), ks.data_ptr<float>(), vs.data_ptr<float>(), \
(float)qk_scale_log2, scaled
if (page == 1) {
auto k = okc::attn_split<L, NW, TN, KT, STAGES, 1>;
cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
k<<<grid, NW * 32, smem, st>>>(OKC_ARGS);
} else {
TORCH_CHECK(page == 64, "page");
auto k = okc::attn_split<L, NW, TN, KT, STAGES, 64>;
cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
k<<<grid, NW * 32, smem, st>>>(OKC_ARGS);
}
}
void attn_split(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
int64_t L, int64_t window, int64_t S, int64_t page, torch::Tensor op, torch::Tensor lsep,
torch::Tensor ks, torch::Tensor vs, double qk_scale_log2, int64_t scaled, int64_t cfg) {
if (L == 1) {
if (cfg == 0) launch_t<1, 4, 128, 32, 4>(q, kc, vc, pt, seq, window, S, page, op, lsep, ks, vs, qk_scale_log2, scaled);
else if (cfg == 1) launch_t<1, 4, 128, 32, 3>(q, kc, vc, pt, seq, window, S, page, op, lsep, ks, vs, qk_scale_log2, scaled);
else if (cfg == 2) launch_t<1, 8, 128, 16, 4>(q, kc, vc, pt, seq, window, S, page, op, lsep, ks, vs, qk_scale_log2, scaled);
else if (cfg == 3) launch_t<1, 8, 256, 32, 3>(q, kc, vc, pt, seq, window, S, page, op, lsep, ks, vs, qk_scale_log2, scaled);
else launch_t<1, 4, 64, 16, 6>(q, kc, vc, pt, seq, window, S, page, op, lsep, ks, vs, qk_scale_log2, scaled);
} else {
TORCH_CHECK(L == 8, "q_len");
if (cfg == 0) launch_t<8, 8, 64, 32, 4>(q, kc, vc, pt, seq, window, S, page, op, lsep, ks, vs, qk_scale_log2, scaled);
else if (cfg == 1) launch_t<8, 8, 128, 32, 3>(q, kc, vc, pt, seq, window, S, page, op, lsep, ks, vs, qk_scale_log2, scaled);
else launch_t<8, 8, 32, 32, 6>(q, kc, vc, pt, seq, window, S, page, op, lsep, ks, vs, qk_scale_log2, scaled);
}
}
"""
CPP_SRC = """
void attn_split(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
                int64_t L, int64_t window, int64_t S, int64_t page, torch::Tensor op, torch::Tensor lsep,
                torch::Tensor ks, torch::Tensor vs, double qk_scale_log2, int64_t scaled, int64_t cfg);
"""
_attn_mod = None


def _attn_ext():
    global _attn_mod
    if _attn_mod is None:
        _attn_mod = load_inline("okc_attn_split_v1", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                                functions=["attn_split"],
                                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"])
    return _attn_mod


_attn_ext()


def _num_splits(batch, window):
    if window:
        return max(1, min(16, 128 // batch))
    return max(1, min(128, 256 // batch))


def _attention_decode(qkv, data, cfg, cos_sin):
    """qkv [T, 2304] -> rmsnorm(attention) * sigmoid(gate), [T, 1024] BF16; writes the new cache rows."""
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    window, scaled = cfg["window"], cfg["kv_scale"] != 1.0
    kc = data["k_cache"].view(-1, 128)
    vc = data["v_cache"].view(-1, 128)
    dev = qkv.device
    qf = torch.empty((tokens, 1024), dtype=FP8, device=dev)
    _prep_kernel[(tokens,)](qkv, data["positions"], data["cache_loc"], cos_sin, kc, vc, qf,
                            data["k_scale"], data["v_scale"], ROPE=bool(cfg["rope_theta"]), SCALED=scaled,
                            num_warps=4)
    splits = _num_splits(batch, window)
    rows = length * 16
    op = torch.empty((batch, splits, rows, 64), dtype=torch.float32, device=dev)
    lsep = torch.empty((batch, splits, rows), dtype=torch.float32, device=dev)
    qk_scale = cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E
    _attn_ext().attn_split(qf.view(torch.uint8), kc.view(torch.uint8), vc.view(torch.uint8), data["page_table"],
                           data["cache_seqlens"], length, window, splits, cfg["page_size"], op, lsep,
                           data["k_scale"], data["v_scale"], qk_scale, int(scaled), 1)
    out = torch.empty((tokens, 1024), dtype=torch.bfloat16, device=dev)
    _merge_gate_kernel[(tokens, 16)](op, lsep, qkv, out, L=length, S=splits, SP=triton.next_power_of_2(splits),
                                     num_warps=4)
    return out



_FLAT_SRC = r"""#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cooperative_groups.h>
#include <stdint.h>
PDL_FNS
namespace cg = cooperative_groups;
namespace okcf {
__device__ __forceinline__ void cp_async16(uint32_t s, const void* g, bool ok) {
int n = ok ? 16 : 0;
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(g), "r"(n));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
__device__ __forceinline__ uint4 lds128(uint32_t a) {
uint4 r;
asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
return r;
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t a, uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3) : "r"(a));
}
__device__ __forceinline__ void cvt4(uint32_t x, uint32_t& lo, uint32_t& hi) {
asm("{ .reg .b16 a, b;\n mov.b32 {a, b}, %2;\n cvt.rn.f16x2.e4m3x2 %0, a;\n cvt.rn.f16x2.e4m3x2 %1, b;\n }\n"
: "=r"(lo), "=r"(hi) : "r"(x));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t sel) {
uint32_t r; asm("prmt.b32 %0, %1, 0, %2;\n" : "=r"(r) : "r"(a), "r"(sel)); return r;
}
__device__ __forceinline__ uint32_t pack_f16(float lo, float hi) {
__half2 h = __floats2half2_rn(lo, hi);
return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void mma16816(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
struct Lens { int l0, l1, s0, s1, total; };
__device__ __forceinline__ Lens scan_lens(const int* __restrict__ SEQ, int B, int lane, int window) {
Lens r;
r.l0 = lane < B ? SEQ[lane] : 0;
r.l1 = lane + 32 < B ? SEQ[lane + 32] : 0;
if (window > 0) { r.l0 = min(r.l0, window); r.l1 = min(r.l1, window); }
r.s0 = r.l0; r.s1 = r.l1;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
int t0 = __shfl_up_sync(0xffffffffu, r.s0, o), t1 = __shfl_up_sync(0xffffffffu, r.s1, o);
if (lane >= o) { r.s0 += t0; r.s1 += t1; }
}
r.s1 += __shfl_sync(0xffffffffu, r.s0, 31);
r.total = __shfl_sync(0xffffffffu, r.s1, 31);
return r;
}
__device__ __forceinline__ int find_req(const Lens& L, int pos, int& excl, int& incl) {
int b = __popc(__ballot_sync(0xffffffffu, L.s0 <= pos)) + __popc(__ballot_sync(0xffffffffu, L.s1 <= pos));
int i0 = __shfl_sync(0xffffffffu, L.s0, b & 31), i1 = __shfl_sync(0xffffffffu, L.s1, b & 31);
int n0 = __shfl_sync(0xffffffffu, L.l0, b & 31), n1 = __shfl_sync(0xffffffffu, L.l1, b & 31);
incl = b < 32 ? i0 : i1;
excl = incl - (b < 32 ? n0 : n1);
return b;
}
__device__ __forceinline__ uint32_t swz(int row, int c) { return row * 128 + ((c ^ (row & 7)) << 4); }
struct WarpState {
float o[2][4][4];
float m0, m1, l0, l1;
};
__device__ __forceinline__ void subtile(WarpState& w, uint32_t ks, uint32_t vs, int valid, const uint32_t* qa,
const uint32_t* qb, bool kv0, float scale, int lane) {
const int g = lane >> 2, tig = lane & 3;
float sc[2][4];
#pragma unroll
for (int nt = 0; nt < 2; nt++) {
const int row = nt * 8 + g;
uint4 k0 = lds128(ks + swz(row, 2 * tig));
uint4 k1 = lds128(ks + swz(row, 2 * tig + 1));
uint32_t kw[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
#pragma unroll
for (int j = 0; j < 8; j++) {
uint32_t b0, b1;
cvt4(kw[j], b0, b1);
mma16816(sc[nt], kv0 ? qa[j] : 0u, kv0 ? 0u : qa[j], kv0 ? qb[j] : 0u, kv0 ? 0u : qb[j], b0, b1);
}
}
float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
for (int nt = 0; nt < 2; nt++)
#pragma unroll
for (int e = 0; e < 2; e++) {
const bool v = nt * 8 + 2 * tig + e < valid;
sc[nt][e] = v ? sc[nt][e] * scale : -INFINITY;
sc[nt][2 + e] = v ? sc[nt][2 + e] * scale : -INFINITY;
mx0 = fmaxf(mx0, sc[nt][e]);
mx1 = fmaxf(mx1, sc[nt][2 + e]);
}
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
const float mn0 = fmaxf(w.m0, mx0), mn1 = fmaxf(w.m1, mx1);
if (__any_sync(0xffffffffu, mn0 > w.m0 || mn1 > w.m1)) {
const float al0 = w.m0 == -INFINITY ? 0.f : exp2f(w.m0 - mn0);
const float al1 = w.m1 == -INFINITY ? 0.f : exp2f(w.m1 - mn1);
w.l0 *= al0; w.l1 *= al1;
const float a00 = __shfl_sync(0xffffffffu, al0, 8 * tig), a01 = __shfl_sync(0xffffffffu, al0, 8 * tig + 4);
const float a10 = __shfl_sync(0xffffffffu, al1, 8 * tig), a11 = __shfl_sync(0xffffffffu, al1, 8 * tig + 4);
#pragma unroll
for (int c = 0; c < 4; c++) {
w.o[0][c][0] *= a00; w.o[0][c][2] *= a00; w.o[0][c][1] *= a01; w.o[0][c][3] *= a01;
w.o[1][c][0] *= a10; w.o[1][c][2] *= a10; w.o[1][c][1] *= a11; w.o[1][c][3] *= a11;
}
w.m0 = mn0; w.m1 = mn1;
}
float p[2][4];
#pragma unroll
for (int nt = 0; nt < 2; nt++) {
p[nt][0] = exp2f(sc[nt][0] - w.m0); p[nt][1] = exp2f(sc[nt][1] - w.m0);
p[nt][2] = exp2f(sc[nt][2] - w.m1); p[nt][3] = exp2f(sc[nt][3] - w.m1);
w.l0 += p[nt][0] + p[nt][1];
w.l1 += p[nt][2] + p[nt][3];
}
const uint32_t pb[2][2] = {{pack_f16(p[0][0], p[0][1]), pack_f16(p[1][0], p[1][1])},
{pack_f16(p[0][2], p[0][3]), pack_f16(p[1][2], p[1][3])}};
#pragma unroll
for (int h = 0; h < 2; h++)
#pragma unroll
for (int cp = 0; cp < 2; cp++) {
const int c = 4 * h + 2 * cp;
const int tl = lane >> 3, r = lane & 7;
const int trow = (tl & 1) * 8 + r, tch = c + (tl >> 1);
uint32_t d0, d1, d2, d3;
ldsm_x4_t(vs + swz(trow, tch), d0, d1, d2, d3);
uint32_t a0, a1, a2, a3;
cvt4(prmt(d0, 0x3120), a0, a1);
cvt4(prmt(d1, 0x3120), a2, a3);
mma16816(w.o[h][2 * cp], a0, a1, a2, a3, pb[h][0], pb[h][1]);
cvt4(prmt(d2, 0x3120), a0, a1);
cvt4(prmt(d3, 0x3120), a2, a3);
mma16816(w.o[h][2 * cp + 1], a0, a1, a2, a3, pb[h][0], pb[h][1]);
}
}
template <int NW, int KT, int STAGES, int MINB, int NPRE>
__global__ void __launch_bounds__(NW * 32, MINB) attn_flat(
const uint8_t* __restrict__ KC, const uint8_t* __restrict__ VC,
const int* __restrict__ PT, int stride_pt, const int* __restrict__ SEQ, int B, int window,
float* __restrict__ OP, float* __restrict__ LSEP, const float* __restrict__ kscale_p,
const float* __restrict__ vscale_p, float qk_scale_log2, int scaled, const __nv_bfloat16* __restrict__ QKV, int qkv_stride,
const int64_t* __restrict__ LOC) {
constexpr int STAGE_BYTES = KT * 256;
constexpr int RPI = 4;
constexpr int CPT = KT / RPI;
extern __shared__ __align__(128) uint8_t smem[];
const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
const uint32_t wsm = (uint32_t)__cvta_generic_to_shared(smem) + warp * STAGES * STAGE_BYTES;
const Lens L = scan_lens(SEQ, B, lane, window);
if (NPRE == 0) {
pdl_wait();
pdl_trigger();
}
const int gw = blockIdx.x * NW + warp, nwt = gridDim.x * NW;
const int per = (L.total + nwt - 1) / nwt;
const int ws = gw * per, we = min(ws + per, L.total);
int p0 = -1, p1 = -1;
bool pre_issued = false;
if (NPRE > 0 && ws < we) {
int excl, incl;
const int b = find_req(L, ws, excl, incl);
const int seg_end = min(we, incl);
const int lo = ws - excl, hi = seg_end - excl;
const int seqb = SEQ[b];
const int* pt = PT + (long)b * stride_pt + (window > 0 ? seqb - min(seqb, window) : 0);
p0 = lo + lane < hi ? __ldg(pt + lo + lane) : -1;
p1 = lo + 32 + lane < hi ? __ldg(pt + lo + 32 + lane) : -1;
const int ntiles = (hi - lo + KT - 1) / KT;
if (!(seg_end == incl && ntiles <= NPRE)) {
pre_issued = true;
const int crow = lane >> 3, cch = lane & 7;
#pragma unroll
for (int s = 0; s < NPRE; s++) {
if (s < ntiles) {
const int k0 = s * KT;
const int pg = (k0 >> 5) == 0 ? p0 : p1;
const uint32_t st = wsm + s * STAGE_BYTES;
#pragma unroll
for (int j = 0; j < CPT; j++) {
const int row = crow + RPI * j;
const int prow = __shfl_sync(0xffffffffu, pg, (k0 & 31) + row);
const bool ok = prow >= 0;
const long go = ok ? (long)prow * 128 + cch * 16 : 0;
const uint32_t so = swz(row, cch);
cp_async16(st + so, KC + go, ok);
cp_async16(st + KT * 128 + so, VC + go, ok);
}
}
cp_commit();
}
}
}
if (NPRE > 0) {
pdl_wait();
pdl_trigger();
}
float scale = qk_scale_log2;
if (scaled) scale *= *kscale_p;
const float vsc = scaled ? *vscale_p : 1.f;
const int crow = lane >> 3, cch = lane & 7;
const int cta_lo = blockIdx.x * NW * per, cta_hi = min(cta_lo + NW * per, L.total);
bool combine = false;
int cb_req = 0;
if (cta_lo < cta_hi) {
int e0, i0, e1, i1;
cb_req = find_req(L, cta_lo, e0, i0);
combine = find_req(L, cta_hi - 1, e1, i1) == cb_req;
}
if (cta_lo < cta_hi) {
int e0, i0, e1, i1;
const int r0 = find_req(L, cta_lo, e0, i0), r1 = find_req(L, cta_hi - 1, e1, i1);
bool wrote = false;
for (int rb = r0; rb <= r1; rb++) {
const int inc = rb < 32 ? __shfl_sync(0xffffffffu, L.s0, rb & 31) : __shfl_sync(0xffffffffu, L.s1, rb & 31);
if (inc - 1 < cta_lo || inc - 1 >= cta_hi) continue;
wrote = true;
const long row = LOC[rb];
const __nv_bfloat16* src = QKV + (long)rb * qkv_stride + 1024;
for (int t = warp; t < 4; t += NW) {
const int hk = t & 1;
const float2 x = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + (t >> 1) * 128 + hk * 64 + 2 * lane));
float a = x.x, c = x.y;
if (t < 2) {
float s2 = a * a + c * c;
#pragma unroll
for (int o = 16; o; o >>= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, o);
const float r = rsqrtf(s2 / 64.f + 1e-5f);
a *= r; c *= r;
if (scaled) { const float ks = *kscale_p; a = a / ks; c = c / ks; }
} else if (scaled) { const float vs_ = *vscale_p; a = a / vs_; c = c / vs_; }
uint8_t* dst = const_cast<uint8_t*>(t < 2 ? KC : VC) + row * 128 + hk * 64 + 2 * lane;
*reinterpret_cast<__nv_fp8x2_storage_t*>(dst) = __nv_cvt_float2_to_fp8x2(make_float2(a, c), __NV_SATFINITE, __NV_E4M3);
}
}
if (wrote) __syncthreads();
}
float* cws = reinterpret_cast<float*>(smem + warp * STAGES * STAGE_BYTES);
if (combine && ws >= we) {
if (lane < 16) { cws[1024 + lane] = -INFINITY; cws[1040 + lane] = 0.f; }
}
for (int pos = ws; pos < we;) {
const bool first_seg = pos == ws;
int excl, incl;
const int b = find_req(L, pos, excl, incl);
const int seg_end = min(we, incl);
const int lo = pos - excl, hi = seg_end - excl;
const int slot = gw + b;
pos = seg_end;
uint32_t qa[8], qb[8];
{
const int qh = tig < 2 ? g : 8 + g;
const uint4* qp = reinterpret_cast<const uint4*>(QKV + (long)b * qkv_stride + qh * 64 + (tig & 1) * 32);
uint4 xx[4] = {qp[0], qp[1], qp[2], qp[3]};
const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(xx);
float f[32], s2 = 0.f;
#pragma unroll
for (int j = 0; j < 16; j++) {
const float2 t2 = __bfloat1622float2(hv[j]);
f[2 * j] = t2.x; f[2 * j + 1] = t2.y;
s2 += t2.x * t2.x + t2.y * t2.y;
}
s2 += __shfl_xor_sync(0xffffffffu, s2, 1);
const float qr = rsqrtf(s2 / 64.f + 1e-5f);
uint32_t wq[8];
#pragma unroll
for (int j = 0; j < 8; j++) {
const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(f[4 * j] * qr, f[4 * j + 1] * qr), __NV_SATFINITE, __NV_E4M3);
const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(f[4 * j + 2] * qr, f[4 * j + 3] * qr), __NV_SATFINITE, __NV_E4M3);
wq[j] = lo | (hi << 16);
}
#pragma unroll
for (int j = 0; j < 8; j++) cvt4(wq[j], qa[j], qb[j]);
}
const bool kv0 = tig < 2;
WarpState w;
#pragma unroll
for (int h = 0; h < 2; h++)
#pragma unroll
for (int c = 0; c < 4; c++) w.o[h][c][0] = w.o[h][c][1] = w.o[h][c][2] = w.o[h][c][3] = 0.f;
w.m0 = w.m1 = -INFINITY;
w.l0 = w.l1 = 0.f;
const int ntiles = (hi - lo + KT - 1) / KT;
const int seqb = SEQ[b];
const int* pt = PT + (long)b * stride_pt + (window > 0 ? seqb - min(seqb, window) : 0);
auto ptgroup = [&](int k) -> int {
const int tok = lo + 32 * k + lane;
return tok < hi ? __ldg(pt + tok) : -1;
};
int G = 0;
int pcur, pnext;
if (NPRE > 0 && first_seg) { pcur = p0; pnext = p1; }
else { pcur = ptgroup(0); pnext = ptgroup(1); }
auto issue = [&](int tile) {
if (tile < ntiles) {
const int k0 = tile * KT;
const int gt = k0 >> 5;
if (gt > G) {
G = gt;
pcur = pnext;
pnext = ptgroup(G + 1);
}
const uint32_t st = wsm + (tile % STAGES) * STAGE_BYTES;
#pragma unroll
for (int j = 0; j < CPT; j++) {
const int row = crow + RPI * j;
const int prow = __shfl_sync(0xffffffffu, pcur, (k0 & 31) + row);
const bool ok = prow >= 0;
const long go = ok ? (long)prow * 128 + cch * 16 : 0;
const uint32_t so = swz(row, cch);
cp_async16(st + so, KC + go, ok);
cp_async16(st + KT * 128 + so, VC + go, ok);
}
}
};
if (NPRE > 0 && pre_issued && first_seg) {
#pragma unroll
for (int s = 0; s < NPRE; s++)
if (s < ntiles && ((s * KT) >> 5) > G) { G = (s * KT) >> 5; pcur = pnext; pnext = ptgroup(G + 1); }
#pragma unroll
for (int s = NPRE; s < STAGES - 1; s++) {
issue(s);
cp_commit();
}
} else {
#pragma unroll
for (int s = 0; s < STAGES - 1; s++) {
issue(s);
cp_commit();
}
}
for (int it = 0; it < ntiles; it++) {
cp_wait<STAGES - 2>();
__syncwarp();
issue(it + STAGES - 1);
cp_commit();
const uint32_t ks = wsm + (it % STAGES) * STAGE_BYTES, vs = ks + KT * 128;
const int valid = hi - lo - it * KT;
#pragma unroll
for (int u = 0; u < KT / 16; u++)
if (u == 0 || valid > 16 * u) subtile(w, ks + u * 16 * 128, vs + u * 16 * 128, valid - 16 * u, qa, qb, kv0, scale, lane);
}
cp_wait<0>();
__syncwarp();
float l0 = w.l0, l1 = w.l1;
l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
const float i00 = vsc / __shfl_sync(0xffffffffu, l0, 8 * tig), i01 = vsc / __shfl_sync(0xffffffffu, l0, 8 * tig + 4);
const float i10 = vsc / __shfl_sync(0xffffffffu, l1, 8 * tig), i11 = vsc / __shfl_sync(0xffffffffu, l1, 8 * tig + 4);
if (combine) {
#pragma unroll
for (int h = 0; h < 2; h++) {
const float ia = h ? i10 : i00, ib = h ? i11 : i01;
const int ha = 8 * h + 2 * tig;
#pragma unroll
for (int c = 0; c < 4; c++) {
const int d = 16 * c + 2 * g;
*reinterpret_cast<float2*>(cws + ha * 64 + d) = make_float2(w.o[h][c][0] * ia, w.o[h][c][2] * ia);
*reinterpret_cast<float2*>(cws + (ha + 1) * 64 + d) = make_float2(w.o[h][c][1] * ib, w.o[h][c][3] * ib);
}
}
if (tig == 0) {
cws[1024 + g] = w.m0; cws[1024 + 8 + g] = w.m1;
cws[1040 + g] = l0; cws[1040 + 8 + g] = l1;
}
if (warp > 0 && lane < 16) LSEP[slot * 16 + lane] = -INFINITY;
continue;
}
float* op = OP + (long)slot * 1024;
#pragma unroll
for (int h = 0; h < 2; h++) {
const float ia = h ? i10 : i00, ib = h ? i11 : i01;
const int ha = 8 * h + 2 * tig;
#pragma unroll
for (int c = 0; c < 4; c++) {
const int d = 16 * c + 2 * g;
*reinterpret_cast<float2*>(op + ha * 64 + d) = make_float2(w.o[h][c][0] * ia, w.o[h][c][2] * ia);
*reinterpret_cast<float2*>(op + (ha + 1) * 64 + d) = make_float2(w.o[h][c][1] * ib, w.o[h][c][3] * ib);
}
}
if (tig == 0) {
LSEP[slot * 16 + g] = w.m0 + __log2f(l0);
LSEP[slot * 16 + 8 + g] = w.m1 + __log2f(l1);
}
}
if (!combine) return;
__syncthreads();
constexpr int EPT = 1024 / (NW * 32);
const int slot0 = blockIdx.x * NW + cb_req;
const int hh = threadIdx.x / (64 / EPT), e0 = hh * 64 + (threadIdx.x % (64 / EPT)) * EPT;
float mk[NW], lk[NW], cv[NW][EPT];
#pragma unroll
for (int k = 0; k < NW; k++) {
const float* c = reinterpret_cast<const float*>(smem + k * STAGES * STAGE_BYTES);
mk[k] = c[1024 + hh];
lk[k] = c[1040 + hh];
#pragma unroll
for (int j = 0; j < EPT; j += 4) {
if constexpr (EPT >= 4) {
const float4 t = *reinterpret_cast<const float4*>(c + e0 + j);
cv[k][j] = t.x; cv[k][j + 1] = t.y; cv[k][j + 2] = t.z; cv[k][j + 3] = t.w;
} else {
const float2 t = *reinterpret_cast<const float2*>(c + e0 + j);
cv[k][j] = t.x; cv[k][j + 1] = t.y;
}
}
}
float M = -INFINITY;
#pragma unroll
for (int k = 0; k < NW; k++) M = fmaxf(M, mk[k]);
float W = 0.f, O[EPT];
#pragma unroll
for (int j = 0; j < EPT; j++) O[j] = 0.f;
#pragma unroll
for (int k = 0; k < NW; k++) {
if (lk[k] > 0.f) {
const float wt = lk[k] * exp2f(mk[k] - M);
W += wt;
#pragma unroll
for (int j = 0; j < EPT; j++) O[j] += wt * cv[k][j];
}
}
#pragma unroll
for (int j = 0; j < EPT; j += 4) {
if constexpr (EPT >= 4)
*reinterpret_cast<float4*>(OP + (long)slot0 * 1024 + e0 + j) = make_float4(O[j] / W, O[j + 1] / W, O[j + 2] / W, O[j + 3] / W);
else
*reinterpret_cast<float2*>(OP + (long)slot0 * 1024 + e0 + j) = make_float2(O[j] / W, O[j + 1] / W);
}
if ((e0 & 63) == 0) LSEP[slot0 * 16 + hh] = M + __log2f(W);
}
template <int MW, int R>
__global__ void __launch_bounds__(MW * 32) attn_merge(const float* __restrict__ OP, const float* __restrict__ LSEP,
const int* __restrict__ SEQ, int B, int window, int nwt,
int nw, const __nv_bfloat16* __restrict__ QKV, int qkv_stride,
__nv_bfloat16* __restrict__ OUT) {
__shared__ float sm[MW][66];
const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
const int b = blockIdx.x >> 4, h = blockIdx.x & 15;
const Lens L = scan_lens(SEQ, B, lane, window);
const int per = (L.total + nwt - 1) / nwt;
const int incl = b < 32 ? __shfl_sync(0xffffffffu, L.s0, b & 31) : __shfl_sync(0xffffffffu, L.s1, b & 31);
const int len = b < 32 ? __shfl_sync(0xffffffffu, L.l0, b & 31) : __shfl_sync(0xffffffffu, L.l1, b & 31);
const int excl = incl - len;
const int wf = excl / per, wl = (incl - 1) / per;
const int cf = wf / nw, cl = wl / nw;
const int n0 = min(wl, cf * nw + nw - 1) - wf + 1;
const int n1 = cl > cf ? cl - cf - 1 : 0;
const int n = n0 + n1 + (cl > cf ? wl - cl * nw + 1 : 0);
auto slot_of = [&](int i) -> int {
if (i < n0) return wf + i + b;
if (i < n0 + n1) return (cf + 1 + i - n0) * nw + b;
return cl * nw + (i - n0 - n1) + b;
};
int sl[R];
#pragma unroll
for (int u = 0; u < R; u++) sl[u] = slot_of(min(u * MW + wid, n - 1));
const __nv_bfloat162 gt = *reinterpret_cast<const __nv_bfloat162*>(QKV + (long)b * qkv_stride + 1280 + h * 64 + 2 * lane);
pdl_trigger();
pdl_wait();
float lw[R];
float2 v[R];
#pragma unroll
for (int u = 0; u < R; u++) {
lw[u] = u * MW + wid < n ? LSEP[sl[u] * 16 + h] : -INFINITY;
v[u] = *reinterpret_cast<const float2*>(OP + ((long)sl[u] * 16 + h) * 64 + 2 * lane);
}
float mx = -INFINITY;
#pragma unroll
for (int u = 0; u < R; u++) mx = fmaxf(mx, lw[u]);
float wsum = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
for (int u = 0; u < R; u++) {
if (lw[u] > -INFINITY) {
const float w = exp2f(lw[u] - mx);
wsum += w; a0 += w * v[u].x; a1 += w * v[u].y;
}
}
for (int i = R * MW + wid; i < n; i += MW) {
const int ss = slot_of(i);
const float l = LSEP[ss * 16 + h];
if (l == -INFINITY) continue;
const float2 o = *reinterpret_cast<const float2*>(OP + ((long)ss * 16 + h) * 64 + 2 * lane);
if (l > mx) {
const float al = mx == -INFINITY ? 0.f : exp2f(mx - l);
wsum *= al; a0 *= al; a1 *= al;
mx = l;
}
const float w = exp2f(l - mx);
wsum += w; a0 += w * o.x; a1 += w * o.y;
}
if (MW > 1) {
sm[wid][2 * lane] = a0; sm[wid][2 * lane + 1] = a1;
if (lane == 0) { sm[wid][64] = mx; sm[wid][65] = wsum; }
__syncthreads();
if (wid) return;
float M = -INFINITY;
#pragma unroll
for (int k = 0; k < MW; k++) M = fmaxf(M, sm[k][64]);
a0 = a1 = wsum = 0.f;
#pragma unroll
for (int k = 0; k < MW; k++) {
const float f = sm[k][64] == -INFINITY ? 0.f : exp2f(sm[k][64] - M);
a0 += f * sm[k][2 * lane]; a1 += f * sm[k][2 * lane + 1]; wsum += f * sm[k][65];
}
}
a0 = __bfloat162float(__float2bfloat16(a0 / wsum));
a1 = __bfloat162float(__float2bfloat16(a1 / wsum));
float ss = a0 * a0 + a1 * a1;
#pragma unroll
for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
const float r = rsqrtf(ss / 64.f + 1e-5f);
const float g0 = __bfloat162float(gt.x), g1 = __bfloat162float(gt.y);
const float y0 = a0 * r / (1.f + __expf(-g0)), y1 = a1 * r / (1.f + __expf(-g1));
*reinterpret_cast<__nv_bfloat162*>(OUT + (long)b * 1024 + h * 64 + 2 * lane) = __floats2bfloat162_rn(y0, y1);
}
template <int C, int MW, int R>
__global__ void __launch_bounds__(MW * 32) attn_merge_cl(const float* __restrict__ OP, const float* __restrict__ LSEP,
const int* __restrict__ SEQ, int B, int window, int nwt,
int nw, const __nv_bfloat16* __restrict__ QKV, int qkv_stride,
__nv_bfloat16* __restrict__ OUT) {
cg::cluster_group clu = cg::this_cluster();
__shared__ float sm[MW][66];
__shared__ float fin[66];
const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
const int rk = (int)clu.block_rank();
const int bh = blockIdx.x / C, b = bh >> 4, h = bh & 15;
const Lens L = scan_lens(SEQ, B, lane, window);
const int per = (L.total + nwt - 1) / nwt;
const int incl = b < 32 ? __shfl_sync(0xffffffffu, L.s0, b & 31) : __shfl_sync(0xffffffffu, L.s1, b & 31);
const int len = b < 32 ? __shfl_sync(0xffffffffu, L.l0, b & 31) : __shfl_sync(0xffffffffu, L.l1, b & 31);
const int excl = incl - len;
const int wf = excl / per, wl = (incl - 1) / per;
const int cf = wf / nw, cl = wl / nw;
const int n0 = min(wl, cf * nw + nw - 1) - wf + 1;
const int n1 = cl > cf ? cl - cf - 1 : 0;
const int n = n0 + n1 + (cl > cf ? wl - cl * nw + 1 : 0);
auto slot_of = [&](int i) -> int {
if (i < n0) return wf + i + b;
if (i < n0 + n1) return (cf + 1 + i - n0) * nw + b;
return cl * nw + (i - n0 - n1) + b;
};
int sl[R];
#pragma unroll
for (int u = 0; u < R; u++) sl[u] = slot_of(min((u * MW + wid) * C + rk, n - 1));
const __nv_bfloat162 gt = *reinterpret_cast<const __nv_bfloat162*>(QKV + (long)b * qkv_stride + 1280 + h * 64 + 2 * lane);
pdl_trigger();
pdl_wait();
float lw[R];
float2 v[R];
#pragma unroll
for (int u = 0; u < R; u++) {
lw[u] = (u * MW + wid) * C + rk < n ? LSEP[sl[u] * 16 + h] : -INFINITY;
v[u] = *reinterpret_cast<const float2*>(OP + ((long)sl[u] * 16 + h) * 64 + 2 * lane);
}
float mx = -INFINITY;
#pragma unroll
for (int u = 0; u < R; u++) mx = fmaxf(mx, lw[u]);
float wsum = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
for (int u = 0; u < R; u++) {
if (lw[u] > -INFINITY) {
const float w = exp2f(lw[u] - mx);
wsum += w; a0 += w * v[u].x; a1 += w * v[u].y;
}
}
for (int i = (R * MW + wid) * C + rk; i < n; i += MW * C) {
const int ss = slot_of(i);
const float l = LSEP[ss * 16 + h];
if (l == -INFINITY) continue;
const float2 o = *reinterpret_cast<const float2*>(OP + ((long)ss * 16 + h) * 64 + 2 * lane);
if (l > mx) {
const float al = mx == -INFINITY ? 0.f : exp2f(mx - l);
wsum *= al; a0 *= al; a1 *= al;
mx = l;
}
const float w = exp2f(l - mx);
wsum += w; a0 += w * o.x; a1 += w * o.y;
}
sm[wid][2 * lane] = a0; sm[wid][2 * lane + 1] = a1;
if (lane == 0) { sm[wid][64] = mx; sm[wid][65] = wsum; }
__syncthreads();
if (wid == 0) {
float M = -INFINITY;
#pragma unroll
for (int k = 0; k < MW; k++) M = fmaxf(M, sm[k][64]);
a0 = a1 = wsum = 0.f;
#pragma unroll
for (int k = 0; k < MW; k++) {
const float f = sm[k][64] == -INFINITY ? 0.f : exp2f(sm[k][64] - M);
a0 += f * sm[k][2 * lane]; a1 += f * sm[k][2 * lane + 1]; wsum += f * sm[k][65];
}
fin[2 * lane] = a0; fin[2 * lane + 1] = a1;
if (lane == 0) { fin[64] = M; fin[65] = wsum; }
}
asm volatile("fence.release.sync_restrict::shared::cta.cluster;\nbarrier.cluster.arrive.relaxed.aligned;\n"
"barrier.cluster.wait.acquire.aligned;" ::: "memory");
if (rk == 0 && wid == 0) {
float Ms[C];
const float* fr[C];
float M = -INFINITY;
#pragma unroll
for (int k = 0; k < C; k++) { fr[k] = clu.map_shared_rank(fin, k); Ms[k] = fr[k][64]; M = fmaxf(M, Ms[k]); }
a0 = a1 = wsum = 0.f;
#pragma unroll
for (int k = 0; k < C; k++) {
const float f = Ms[k] == -INFINITY ? 0.f : exp2f(Ms[k] - M);
const float2 t = *reinterpret_cast<const float2*>(fr[k] + 2 * lane);
a0 += f * t.x; a1 += f * t.y; wsum += f * fr[k][65];
}
a0 = __bfloat162float(__float2bfloat16(a0 / wsum));
a1 = __bfloat162float(__float2bfloat16(a1 / wsum));
float ss = a0 * a0 + a1 * a1;
#pragma unroll
for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
const float r = rsqrtf(ss / 64.f + 1e-5f);
const float g0 = __bfloat162float(gt.x), g1 = __bfloat162float(gt.y);
const float y0 = a0 * r / (1.f + __expf(-g0)), y1 = a1 * r / (1.f + __expf(-g1));
*reinterpret_cast<__nv_bfloat162*>(OUT + (long)b * 1024 + h * 64 + 2 * lane) = __floats2bfloat162_rn(y0, y1);
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;" ::: "memory");
}
}
template <int NW, int KT, int STAGES, int MINB, int NPRE = 0>
static void launch_t(torch::Tensor& kc, torch::Tensor& vc, torch::Tensor& pt, torch::Tensor& seq, int window, int grid,
torch::Tensor& op, torch::Tensor& lsep, torch::Tensor& ks, torch::Tensor& vs, double qk_scale_log2,
int scaled, torch::Tensor& qkv, torch::Tensor& loc) {
auto k = okcf::attn_flat<NW, KT, STAGES, MINB, NPRE>;
const int smem = MINB == 4 ? 80 * 1024 : NW * STAGES * KT * 256;
cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
launch_pdl(k, dim3(grid), dim3(NW * 32), smem, at::cuda::getCurrentCUDAStream(),
kc.data_ptr<uint8_t>(), vc.data_ptr<uint8_t>(), pt.data_ptr<int>(), (int)pt.stride(0),
seq.data_ptr<int>(), (int)seq.size(0), window, op.data_ptr<float>(), lsep.data_ptr<float>(), ks.data_ptr<float>(),
vs.data_ptr<float>(), (float)qk_scale_log2, scaled,
reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr<at::BFloat16>()), (int)qkv.stride(0), loc.data_ptr<int64_t>());
}
void attn_flat(torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, int64_t window, int64_t grid,
torch::Tensor op, torch::Tensor lsep, torch::Tensor ks, torch::Tensor vs, double qk_scale_log2,
int64_t scaled, int64_t cfg, torch::Tensor qkv, torch::Tensor loc) {
TORCH_CHECK(seq.size(0) <= 64, "batch");
TORCH_CHECK(qkv.stride(1) == 1 && loc.scalar_type() == torch::kLong, "qkv / cache_loc");
#define OKCF_L(NW, KT, ST, MB) launch_t<NW, KT, ST, MB>(kc, vc, pt, seq, (int)window, grid, op, lsep, ks, vs, qk_scale_log2, (int)scaled, qkv, loc)
switch (cfg) {
case 0: launch_t<4, 16, 3, 4, 2>(kc, vc, pt, seq, (int)window, grid, op, lsep, ks, vs, qk_scale_log2, (int)scaled, qkv, loc);
break;
case 1: OKCF_L(8, 16, 3, 2); break;
case 2: OKCF_L(4, 32, 3, 2); break;
case 3: OKCF_L(4, 16, 4, 3); break;
case 4: launch_t<4, 32, 2, 3, 1>(kc, vc, pt, seq, (int)window, grid, op, lsep, ks, vs, qk_scale_log2, (int)scaled, qkv, loc);
break;
case 5: OKCF_L(2, 32, 4, 3); break;
case 6: launch_t<8, 16, 2, 2, 1>(kc, vc, pt, seq, (int)window, grid, op, lsep, ks, vs, qk_scale_log2, (int)scaled, qkv, loc);
break;
default: OKCF_L(16, 16, 3, 1); break;
}
}
template <int C, int MW, int R>
static void launch_cl(torch::Tensor& op, torch::Tensor& lsep, torch::Tensor& seq, int window, int nwt, int nw,
torch::Tensor& qkv, torch::Tensor& out) {
const int B = seq.size(0);
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(B * 16 * C);
cfg.blockDim = dim3(MW * 32);
cfg.dynamicSmemBytes = 0;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[2];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
attr[1].id = cudaLaunchAttributeClusterDimension;
attr[1].val.clusterDim.x = C; attr[1].val.clusterDim.y = 1; attr[1].val.clusterDim.z = 1;
cfg.attrs = attr;
cfg.numAttrs = 2;
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, okcf::attn_merge_cl<C, MW, R>, (const float*)op.data_ptr<float>(),
(const float*)lsep.data_ptr<float>(), (const int*)seq.data_ptr<int>(), B, window, nwt, nw,
reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr<at::BFloat16>()), (int)qkv.stride(0),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>())));
}
void attn_merge(torch::Tensor op, torch::Tensor lsep, torch::Tensor seq, int64_t window, int64_t nwt, int64_t nw,
torch::Tensor qkv, torch::Tensor out, int64_t mv) {
const int B = seq.size(0);
auto st = at::cuda::getCurrentCUDAStream();
if (mv == 0) {
launch_cl<4, 16, 5>(op, lsep, seq, (int)window, (int)nwt, (int)nw, qkv, out);
} else {
launch_pdl(okcf::attn_merge<4, 8>, dim3(B * 16), dim3(4 * 32), 0, st, op.data_ptr<float>(), lsep.data_ptr<float>(),
seq.data_ptr<int>(), B, (int)window, (int)nwt, (int)nw, reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr<at::BFloat16>()),
(int)qkv.stride(0), reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()));
}
}
"""
_FLAT_CPP = """
void attn_flat(torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, int64_t window, int64_t grid,
               torch::Tensor op, torch::Tensor lsep, torch::Tensor ks, torch::Tensor vs, double qk_scale_log2,
               int64_t scaled, int64_t cfg, torch::Tensor qkv, torch::Tensor loc);
void attn_merge(torch::Tensor op, torch::Tensor lsep, torch::Tensor seq, int64_t window, int64_t nwt, int64_t nw,
                torch::Tensor qkv, torch::Tensor out, int64_t mv);
"""
_flat_mod = None


def _flat_ext():
    global _flat_mod
    if _flat_mod is None:
        _flat_mod = load_inline("okc_attn_flat_v8fold_pw_c7_p18bkmlp2_a188cb", cpp_sources=_FLAT_CPP,
                                cuda_sources=_FLAT_SRC.replace("PDL_FNS", _PDL_FNS),
                                functions=["attn_flat", "attn_merge"],
                                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"])
    return _flat_mod


_flat_ext()
FLAT_MIN_BATCH = 1
FLAT_SMALL = (0, 4, 2, 0)
FLAT_LARGE = (6, 8, 2, 1)
FLAT_MID = (4, 4, 3, 0)
FLAT_MID_MAX = 4


def _attention_full_decode(qkv, data, cfg, cos_sin):
    """Full layer, q_len 1: qkv [B, 2304] -> rmsnorm(attention) * sigmoid(gate), [B, 1024] BF16. attn_flat does the
    prep in its prologue (q QK-norm to E4M3 per warp; the CTA holding a request's new key writes its cache rows)."""
    batch, tokens = cfg["batch"], cfg["tokens"]
    scaled = cfg["kv_scale"] != 1.0
    kc = data["k_cache"].view(-1, 128)
    vc = data["v_cache"].view(-1, 128)
    dev = qkv.device
    cfgi, nw, cps, mv = FLAT_SMALL if batch == 1 else FLAT_MID if batch <= FLAT_MID_MAX else FLAT_LARGE
    grid = torch.cuda.get_device_properties(dev).multi_processor_count * cps
    nwt = grid * nw
    op = torch.empty((nwt + batch, 16, 64), dtype=torch.float32, device=dev)
    lsep = torch.empty((nwt + batch, 16), dtype=torch.float32, device=dev)
    qk_scale = cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E
    _flat_ext().attn_flat(kc.view(torch.uint8), vc.view(torch.uint8), data["page_table"], data["cache_seqlens"], 0,
                          grid, op, lsep, data["k_scale"], data["v_scale"], qk_scale, int(scaled), cfgi, qkv,
                          data["cache_loc"])
    out = torch.empty((tokens, 1024), dtype=torch.bfloat16, device=dev)
    _flat_ext().attn_merge(op, lsep, data["cache_seqlens"], 0, nwt, nw, qkv, out, mv)
    return out

def _vfull_wgmma_src():
    d32 = ", ".join(f"%{i}" for i in range(32))
    outs32 = ", ".join(f'"+f"(d[{i}])' for i in range(32))
    d36 = ", ".join(f"%{i}" for i in range(36))
    outs36 = ", ".join(f'"+f"(d[{i}])' for i in range(36))
    return f"""
__device__ __forceinline__ void wgmma_qk(float* d, uint64_t da, uint64_t db, int scale_d) {{
  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %34, 0;\\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {{{d32}}}, %32, %33, p, 1, 1;\\n}}\\n"
    : {outs32} : "l"(da), "l"(db), "r"(scale_d));
}}
__device__ __forceinline__ void wgmma_pv8(float* d, const uint32_t* a, uint64_t db) {{
  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %41, 0;\\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {{{d36}}}, {{%36, %37, %38, %39}}, %40, p, 1, 1;\\n}}\\n"
    : {outs36} : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}}
"""


VF_STAGES, VF_ST8, VF_ST16, VF_PD = 4, 3, 4, 3
VF_MERGE2, VF_MSP, VF_MW = True, 32, 4
_VFULL_SRC = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#define VF_STAGES STAGES_
#include <cuda_fp16.h>
#include <stdint.h>
#include <c10/cuda/CUDAException.h>
namespace a22v11 {
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(uint32_t s, const void* g, bool valid) {
int n = valid ? 16 : 0;
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(g), "r"(n) : "memory");
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void cp_async_arrive(uint32_t bar) {
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
uint32_t ok = 0;
for (int it = 0; !ok; it++) {
asm volatile("{\n.reg .pred P1;\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2;\nselp.u32 %0, 1, 0, P1;\n}\n"
: "=r"(ok) : "r"(bar), "r"(parity) : "memory");
if (it > (1 << 22)) __trap();
}
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
uint4 v; asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
return v;
}
__device__ __forceinline__ void sts128(uint32_t a, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ uint64_t desc_plain(uint32_t saddr) {
return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(256 >> 4) << 32);
}
__device__ __forceinline__ uint32_t pack_f16(float lo, float hi) {
uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ float ex2f(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ uint32_t pack_e4m3(float x0, float x1, float x2, float x3) {
uint32_t r;
asm("{\n.reg .b16 lo, hi;\ncvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\ncvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\nmov.b32 %0, {lo, hi};\n}\n"
: "=r"(r) : "f"(x0), "f"(x1), "f"(x2), "f"(x3));
return r;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
uint32_t r; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r;
}
__device__ __forceinline__ uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(a)); return v; }
__device__ __forceinline__ uint32_t e4m3x2_to_h2(uint32_t x) {
uint32_t r; asm("{\n.reg .b16 lo;\nmov.b32 {lo, _}, %1;\ncvt.rn.f16x2.e4m3x2 %0, lo;\n}\n" : "=r"(r) : "r"(x)); return r;
}
template <int N> __device__ __forceinline__ void fence_f(float* r) {
#pragma unroll
for (int i = 0; i < N; i++) asm volatile("" : "+f"(r[i]) :: "memory");
}
template <int N> __device__ __forceinline__ void fence_u(uint32_t* r) {
#pragma unroll
for (int i = 0; i < N; i++) asm volatile("" : "+r"(r[i]) :: "memory");
}
template <int N> __device__ __forceinline__ void undef_f(float* r) {
#pragma unroll
for (int i = 0; i < N; i++) asm volatile("" : "=f"(r[i]));
}
__device__ __forceinline__ int swz(int row, int c) { return row * 128 + ((c ^ (row & 7)) << 4); }
WGMMA_FNS
constexpr int TN = 128;
constexpr int TILE_B = 64 * 128;
constexpr int STAGE_B = TN * 128;
constexpr int MAXB = 256;
constexpr int NTHR = 640;
constexpr float LAZY = 1.5f;
constexpr int VT_B = 72 * 128;
constexpr int STK = STK_, ST8 = ST8_, ST16 = ST16_;
constexpr int PD = PD_, NPT = PD_ + 2;
template <int ST>
struct Layout {
static constexpr int Q = 0;
static constexpr int K = Q + 2 * TILE_B;
static constexpr int V = K + STK * STAGE_B;
static constexpr int V16 = V + ST8 * STAGE_B;
static constexpr int PTR = V16 + ST16 * 2 * VT_B;
static constexpr int BARS = PTR + NPT * TN * 4;
static constexpr int TSTART = BARS + 16 * (STK + ST8 + ST16) + 8 * NPT;
static constexpr int BYTES = TSTART + 4 * (MAXB + 1);
};
struct Params {
const uint8_t* Q; const uint8_t* KC; const uint8_t* VC; const int* PT; int stride_pt;
const int* SEQ; int B; float* OP; float* LSEP; int* META; const float* kscale; const float* vscale;
float qk_scale_log2; int scaled;
};
__device__ __forceinline__ void pdlw() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
template <int ST, int PAGE, int PDLV, bool TRG = false>
__global__ void __launch_bounds__(NTHR, 1) attn_verify(const Params p) {
extern __shared__ __align__(1024) uint8_t smem_raw[];
using LY = Layout<ST>;
const uint32_t sbase = (smem_u32(smem_raw) + 1023) & ~1023u;
uint8_t* sgen = smem_raw + (sbase - smem_u32(smem_raw));
int* tstart = reinterpret_cast<int*>(sgen + LY::TSTART);
const uint32_t kfull0 = sbase + LY::BARS, kempty0 = kfull0 + 8 * STK;
const uint32_t v8full0 = kempty0 + 8 * STK, v8empty0 = v8full0 + 8 * ST8;
const uint32_t v16full0 = v8empty0 + 8 * ST8, v16empty0 = v16full0 + 8 * ST16;
const uint32_t ptfull0 = v16empty0 + 8 * ST16;
const int tid = threadIdx.x, lane = tid & 31;
const int warp = __shfl_sync(0xffffffff, tid >> 5, 0), wg = warp >> 2;
const int B = p.B, G = gridDim.x, cta = blockIdx.x;
if (warp == 0) {
int carry = 0;
for (int b0 = 0; b0 < B; b0 += 32) {
int b = b0 + lane;
int t = b < B ? (p.SEQ[b] + TN - 1) / TN : 0;
int x = t;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) { int y = __shfl_up_sync(0xffffffff, x, o); if (lane >= o) x += y; }
if (b < B) tstart[b + 1] = carry + x;
carry += __shfl_sync(0xffffffff, x, 31);
}
if (lane == 0) tstart[0] = 0;
if (lane == 0) {
for (int s = 0; s < STK; s++) { mbar_init(kfull0 + 8 * s, 64); mbar_init(kempty0 + 8 * s, 16); }
for (int s = 0; s < ST8; s++) { mbar_init(v8full0 + 8 * s, 64); mbar_init(v8empty0 + 8 * s, 2); }
for (int s = 0; s < ST16; s++) { mbar_init(v16full0 + 8 * s, 2); mbar_init(v16empty0 + 8 * s, 16); }
for (int s = 0; s < NPT; s++) mbar_init(ptfull0 + 8 * s, 64);
}
} else if (warp == 1) {
for (int x = lane; x < ST16 * 2 * 64; x += 32)
reinterpret_cast<uint4*>(sgen + LY::V16 + (x >> 6) * VT_B + 64 * 128)[x & 63] =
make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
}
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
fence_async_smem();
__syncthreads();
const int T = tstart[B];
const int g0 = (int)(((long long)cta * T) / G), g1 = (int)(((long long)(cta + 1) * T) / G);
if (cta == 0) {
if (PDLV) {
if (tid >= 128) {
pdlw();
for (int b2 = tid - 128; b2 <= B; b2 += NTHR - 128) p.META[b2] = tstart[b2];
}
} else {
for (int b = tid; b <= B; b += NTHR) p.META[b] = tstart[b];
}
}
if (g0 >= g1) return;
int b = 0;
while (tstart[b + 1] <= g0) b++;
if (wg == 0 && warp < 2) {
const int ltid = tid, crow = ltid >> 3, cc = ltid & 7;
int n = p.SEQ[b], tb = tstart[b];
int bl = b, nl = n, tbl = tb;
const int* ptl = p.PT + (long)b * p.stride_pt;
const uint8_t* kc = p.KC + cc * 16;
const uint8_t* vc = p.VC + cc * 16;
const int* ptr = reinterpret_cast<const int*>(sgen + LY::PTR);
auto fetch = [&](int gl, int j) {
if (gl >= g1) return;
if (gl >= tstart[bl + 1]) {
while (gl >= tstart[bl + 1]) bl++;
nl = p.SEQ[bl]; tbl = tstart[bl]; ptl = p.PT + (long)bl * p.stride_pt;
}
const int key0 = (gl - tbl) * TN, s = j % NPT;
const uint32_t dst = sbase + LY::PTR + s * TN * 4;
#pragma unroll
for (int k = 0; k < 2; k++) {
int key = key0 + ltid + 64 * k;
int kk = key < nl ? key : nl - 1;
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst + 4 * (ltid + 64 * k)), "l"(ptl + kk / PAGE) : "memory");
}
cp_async_arrive(ptfull0 + 8 * s);
};
for (int d = 0; d < PD; d++) fetch(g0 + d, d);
bool waited = PDLV == 0;
for (int g = g0, i = 0; g < g1; g++, i++) {
if (g >= tstart[b + 1]) {
b++;
n = p.SEQ[b]; tb = tstart[b];
}
const int key0 = (g - tb) * TN;
bar_sync(12, 64);
fetch(g + PD, i + PD);
const int sp = i % NPT;
mbar_wait(ptfull0 + 8 * sp, (i / NPT) & 1);
const int* pr = ptr + sp * TN;
int rows[16];
#pragma unroll
for (int k = 0; k < 16; k++) {
const int row = crow + 8 * k, kk = key0 + row;
rows[k] = PAGE == 1 ? pr[row] : pr[row] * PAGE + kk % PAGE;
}
{
const int s = i % STK;
mbar_wait(kempty0 + 8 * s, ((i / STK) & 1) ^ 1);
const uint32_t ks = sbase + LY::K + s * STAGE_B;
if (PDLV && !waited && (i >= PDLV - 1 || key0 + TN > n - 8)) { pdlw(); waited = true; }
#pragma unroll
for (int k = 0; k < 16; k++) {
int row = crow + 8 * k;
cp_async16(ks + swz(row, cc), kc + (long)rows[k] * 128, key0 + row < n);
}
cp_async_arrive(kfull0 + 8 * s);
}
{
const int s = i % ST8;
mbar_wait(v8empty0 + 8 * s, ((i / ST8) & 1) ^ 1);
const uint32_t vs = sbase + LY::V + s * STAGE_B;
if (PDLV && !waited && (i >= (PDLV - 1 < ST8 ? PDLV - 1 : ST8) || key0 + TN > n - 8)) { pdlw(); waited = true; }
#pragma unroll
for (int k = 0; k < 16; k++) {
int row = crow + 8 * k;
cp_async16(vs + swz(row, cc), vc + (long)rows[k] * 128, key0 + row < n);
}
cp_async_arrive(v8full0 + 8 * s);
}
}
if (PDLV && !waited) pdlw();
return;
}
if (wg == 0) {
const int cw2 = warp - 2, uh = lane >> 4, dg = lane & 15;
const int nst = g1 - g0;
for (int i = 0; i < nst; i++) {
const int s8 = i % ST8, s16 = i % ST16;
mbar_wait(v8full0 + 8 * s8, (i / ST8) & 1);
mbar_wait(v16empty0 + 8 * s16, ((i / ST16) & 1) ^ 1);
const uint32_t vsrc = sbase + LY::V + s8 * STAGE_B + (dg & 3) * 4;
const int vc = 4 * uh + (dg >> 2);
const uint32_t vdst = sbase + LY::V16 + s16 * 2 * VT_B + uh * VT_B;
#pragma unroll
for (int it = 0; it < 4; it++) {
const int kb = (4 * cw2 + it + dg) & 7;
uint32_t x[16];
#pragma unroll
for (int r = 0; r < 16; r++) {
x[r] = lds32(vsrc + (16 * kb + r) * 128 + ((vc ^ (r & 7)) << 4));
}
uint32_t ow[4][4];
#pragma unroll
for (int c = 0; c < 4; c++) {
const uint32_t t0 = prmt(x[2 * c], x[2 * c + 1], 0x5140), t1 = prmt(x[2 * c], x[2 * c + 1], 0x7362);
const uint32_t u0 = prmt(x[2 * c + 8], x[2 * c + 9], 0x5140), u1 = prmt(x[2 * c + 8], x[2 * c + 9], 0x7362);
ow[0][c] = prmt(t0, u0, 0x5410); ow[1][c] = prmt(t0, u0, 0x7632);
ow[2][c] = prmt(t1, u1, 0x5410); ow[3][c] = prmt(t1, u1, 0x7632);
}
#pragma unroll
for (int dd = 0; dd < 4; dd++) {
const int row = 4 * dg + dd;
sts128(vdst + swz(row, kb), ow[dd][0], ow[dd][1], ow[dd][2], ow[dd][3]);
}
}
fence_async_smem();
__syncwarp();
if (lane == 0) { mbar_arrive(v8empty0 + 8 * s8); mbar_arrive(v16full0 + 8 * s16); }
}
return;
}
const int cwg = wg - 1, h = cwg & 1, w = cwg >> 1;
const int wtid = tid & 127, cw = wtid >> 5;
const int g = lane >> 2, c4 = lane & 3;
const int tok0 = 2 * cw;
float scale = p.qk_scale_log2;
if (p.scaled) scale *= *p.kscale;
const float vscale = p.scaled ? *p.vscale : 1.f;
const uint32_t q_s = sbase + LY::Q + w * TILE_B + h * 64;
const uint32_t vtbase = sbase + LY::V16 + h * VT_B + 64 * w;
const uint64_t dq0 = desc_sw128(q_s), dq1 = desc_sw128(q_s + 32);
const uint64_t dk0 = desc_sw128(sbase + LY::K + w * TILE_B + h * 64), dv0 = desc_sw128(vtbase);
const int qh = h * 8 + g;
float o[36], lacc[4], sa[32];
uint32_t pa[8];
int i = 0;
for (int gs = g0; gs < g1; b++) {
const int tb = tstart[b];
const int ge = min(g1, tstart[b + 1]);
const int nt = ge - gs, lt0 = gs - tb;
const int slot = 2 * (cta + b) + w;
const int n = p.SEQ[b];
const int qpos0 = n - 8 + tok0;
if (PDLV && gs == g0) pdlw();
bar_sync(1 + w, 256);
{
const int mt = h * 128 + wtid;
#pragma unroll
for (int k = 0; k < 2; k++) {
int idx = mt + k * 256, r = idx >> 3, c = idx & 7;
int ti = r >> 3, gq = r & 7;
int head = (c < 4) ? gq : 8 + gq;
uint4 x = *reinterpret_cast<const uint4*>(p.Q + ((long)(b * 8 + ti) * 16 + head) * 64 + (c & 3) * 16);
sts128(sbase + LY::Q + w * TILE_B + swz(r, c), x.x, x.y, x.z, x.w);
}
}
fence_async_smem();
bar_sync(1 + w, 256);
#pragma unroll
for (int j = 0; j < 36; j++) o[j] = 0.f;
float ref0 = -INFINITY, ref1 = -INFINITY;
for (int t = 0; t < nt; t++) {
const int ii = i + t;
const int s = ii % STK;
mbar_wait(kfull0 + 8 * s, (ii / STK) & 1);
{
const uint32_t kb = sbase + LY::K + s * STAGE_B + w * TILE_B + h * 64;
undef_f<32>(sa);
wg_fence();
const uint64_t dk = dk0 + (uint64_t)((s * STAGE_B) >> 4);
wgmma_qk(sa, dq0, dk, 0);
wgmma_qk(sa, dq1, dk + 2, 1);
wg_commit();
}
wg_wait<0>();
fence_f<32>(sa);
__syncwarp();
if (lane == 0) mbar_arrive(kempty0 + 8 * s);
const int key0 = (lt0 + t) * TN + 64 * w;
if (key0 + 64 > n - 8) {
#pragma unroll
for (int j = 0; j < 8; j++) {
#pragma unroll
for (int e = 0; e < 4; e++) {
int key = key0 + 8 * j + 2 * c4 + (e & 1);
if (!(key < n && key <= qpos0 + (e >> 1))) sa[4 * j + e] = -INFINITY;
}
}
}
float m0[8], m1[8];
#pragma unroll
for (int j = 0; j < 8; j++) { m0[j] = fmaxf(sa[4 * j], sa[4 * j + 1]); m1[j] = fmaxf(sa[4 * j + 2], sa[4 * j + 3]); }
#pragma unroll
for (int k = 4; k > 0; k >>= 1)
#pragma unroll
for (int j = 0; j < k; j++) { m0[j] = fmaxf(m0[j], m0[j + k]); m1[j] = fmaxf(m1[j], m1[j + k]); }
float mx0 = m0[0], mx1 = m1[0];
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
mx0 *= scale; mx1 *= scale;
float a0 = 1.f, a1 = 1.f;
if (mx0 > ref0 + (7.f + LAZY)) { a0 = ex2f(ref0 - (mx0 - 7.f)); ref0 = mx0 - 7.f; }
if (mx1 > ref1 + (7.f + LAZY)) { a1 = ex2f(ref1 - (mx1 - 7.f)); ref1 = mx1 - 7.f; }
const float r0 = ref0 == -INFINITY ? 0.f : ref0, r1 = ref1 == -INFINITY ? 0.f : ref1;
#pragma unroll
for (int j = 0; j < 8; j++) {
sa[4 * j] = ex2f(fmaf(sa[4 * j], scale, -r0));
sa[4 * j + 1] = ex2f(fmaf(sa[4 * j + 1], scale, -r0));
sa[4 * j + 2] = ex2f(fmaf(sa[4 * j + 2], scale, -r1));
sa[4 * j + 3] = ex2f(fmaf(sa[4 * j + 3], scale, -r1));
}
if (a0 != 1.f || a1 != 1.f) {
#pragma unroll
for (int j = 0; j < 9; j++) { o[4 * j] *= a0; o[4 * j + 1] *= a0; o[4 * j + 2] *= a1; o[4 * j + 3] *= a1; }
}
#pragma unroll
for (int kk = 0; kk < 2; kk++) {
#pragma unroll
for (int a = 0; a < 2; a++) {
const int j = 4 * kk + 2 * a;
pa[4 * kk + 2 * a] = pack_e4m3(sa[4 * j], sa[4 * j + 1], sa[4 * j + 4], sa[4 * j + 5]);
pa[4 * kk + 2 * a + 1] = pack_e4m3(sa[4 * j + 2], sa[4 * j + 3], sa[4 * j + 6], sa[4 * j + 7]);
}
}
const int s16 = ii % ST16;
mbar_wait(v16full0 + 8 * s16, (ii / ST16) & 1);
{
const uint32_t vt = vtbase + s16 * 2 * VT_B;
wg_fence();
const uint64_t dv = dv0 + (uint64_t)((s16 * 2 * VT_B) >> 4);
wgmma_pv8(o, pa, dv);
wgmma_pv8(o, pa + 4, dv + 2);
wg_commit();
wg_wait<0>();
fence_f<36>(o);
}
__syncwarp();
if (lane == 0) mbar_arrive(v16empty0 + 8 * s16);
}
if (TRG && ge == g1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
lacc[0] = o[32]; lacc[2] = o[34];
#pragma unroll
for (int e = 0; e < 2; e++) {
const float l = lacc[2 * e];
const float ref = e ? ref1 : ref0;
const long base = (long)slot * 128 + (tok0 + e) * 16 + qh;
const float inv = l > 0.f ? vscale / l : 0.f;
float* dst = p.OP + base * 64;
#pragma unroll
for (int j = 0; j < 8; j++)
*reinterpret_cast<float2*>(dst + 8 * j + 2 * c4) = make_float2(o[4 * j + 2 * e] * inv, o[4 * j + 2 * e + 1] * inv);
if (c4 == 0) p.LSEP[base] = l > 0.f ? ref + __log2f(l) : -INFINITY;
}
i += nt;
gs = ge;
}
}
}
int attn_smem_bytes() { return 1024 + a22v11::Layout<VF_STAGES>::BYTES; }
void attn_verify(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
torch::Tensor op, torch::Tensor lsep, torch::Tensor meta, torch::Tensor ks, torch::Tensor vs,
double qk_scale_log2, int64_t scaled, int64_t page, int64_t grid, int64_t pdl) {
constexpr int ST = VF_STAGES;
TORCH_CHECK(seq.size(0) <= a22v11::MAXB, "batch");
a22v11::Params p{q.data_ptr<uint8_t>(), kc.data_ptr<uint8_t>(), vc.data_ptr<uint8_t>(), pt.data_ptr<int>(),
(int)pt.stride(0), seq.data_ptr<int>(), (int)seq.size(0), op.data_ptr<float>(), lsep.data_ptr<float>(),
meta.data_ptr<int>(), ks.data_ptr<float>(), vs.data_ptr<float>(), (float)qk_scale_log2, (int)scaled};
size_t smem = 1024 + a22v11::Layout<ST>::BYTES;
TORCH_CHECK(page == 1 || page == 64, "page size");
if (page == 1 && pdl) {
auto k = (pdl & 4) ? a22v11::attn_verify<ST, 1, 4, true> : a22v11::attn_verify<ST, 1, 4>;
cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
cudaLaunchConfig_t lc = {};
lc.gridDim = dim3((int)grid);
lc.blockDim = dim3(a22v11::NTHR);
lc.dynamicSmemBytes = smem;
lc.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
lc.attrs = attr;
lc.numAttrs = 1;
C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, k, p));
return;
}
auto k = page == 1 ? a22v11::attn_verify<ST, 1, 0> : a22v11::attn_verify<ST, 64, 0>;
cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
k<<<(int)grid, a22v11::NTHR, smem, at::cuda::getCurrentCUDAStream()>>>(p);
}
""".replace("WGMMA_FNS", _vfull_wgmma_src()).replace("STAGES_", str(VF_STAGES)).replace("STK_", str(VF_STAGES)).replace("ST8_", str(VF_ST8)).replace("ST16_", str(VF_ST16)).replace("PD_", str(VF_PD))
_VFULL_CPP = """
void attn_verify(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
                 torch::Tensor op, torch::Tensor lsep, torch::Tensor meta, torch::Tensor ks, torch::Tensor vs,
                 double qk_scale_log2, int64_t scaled, int64_t page, int64_t grid, int64_t pdl);
int attn_smem_bytes();
"""
_vfull_mod = None


def _vfull_ext():
    global _vfull_mod
    if _vfull_mod is None:
        _vfull_mod = load_inline(f"okc_a22s119_vfull_v11_a336l_k{VF_STAGES}_v{VF_ST8}_w{VF_ST16}_pd{VF_PD}", cpp_sources=_VFULL_CPP, cuda_sources=_VFULL_SRC,
                                 functions=["attn_verify", "attn_smem_bytes"],
                                 extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"])
    return _vfull_mod


_vfull_ext()


@triton.jit
def _vfull_merge_kernel(OP, LSEP, META, QKV, OUT, B, G, SP: tl.constexpr, NS: tl.constexpr):
    """One (token, head): merge the partials of its request (slots c + b for the CTAs c that ran its tiles),
    RMSNorm over the head, times sigmoid(gate); BF16 out."""
    t = tl.program_id(0)
    h = tl.program_id(1)
    b = t // 8
    i = t % 8
    T = tl.load(META + B)
    first = tl.load(META + b)
    last = tl.load(META + b + 1) - 1
    c_lo = ((first + 1) * G + T - 1) // T - 1
    c_hi = ((last + 1) * G + T - 1) // T - 1
    d = tl.arange(0, 64)
    m = float("-inf")
    den = 0.0
    acc = tl.zeros((64,), dtype=tl.float32)
    for c0 in range(NS * (c_lo + b), NS * (c_hi + b) + NS, SP):
        sp = c0 + tl.arange(0, SP)
        c = sp // NS - b
        ok = (sp <= NS * (c_hi + b) + NS - 1) & ((c + 1) * T // G > c * T // G)
        row = sp * 128 + i * 16 + h
        lse = tl.load(LSEP + row, mask=ok, other=float("-inf"))
        mn = tl.maximum(m, tl.max(lse, 0))
        mu = tl.where(mn == float("-inf"), 0.0, mn)
        w = tl.exp2(lse - mu)
        o = tl.load(OP + row[:, None] * 64 + d[None, :], mask=ok[:, None] & (w > 0)[:, None], other=0.0)
        alpha = tl.exp2(m - mu)
        acc = acc * alpha + tl.sum(o * w[:, None], 0)
        den = den * alpha + tl.sum(w, 0)
        m = mn
    acc = acc / den
    acc = acc.to(tl.bfloat16).to(tl.float32)
    acc = acc * tl.rsqrt(tl.sum(acc * acc, 0) / 64 + 1e-5)
    g = tl.load(QKV + t * 2304 + 1280 + h * 64 + d).to(tl.float32)
    acc = acc * tl.sigmoid(g)
    tl.store(OUT + t * 1024 + h * 64 + d, acc.to(tl.bfloat16))


@triton.jit
def _vfull_merge2_kernel(OP, LSEP, META, QKV, OUT, B, G, SP: tl.constexpr, NS: tl.constexpr, TRIG: tl.constexpr,
                         WAIT: tl.constexpr = False):
    """One (request, q head), its 8 tokens at once: merge the partials of the CTAs that ran its tiles, RMSNorm over
    the head, times sigmoid(gate); BF16 out. TRIG (a211): launch the PDL dependent (gemm_bnd) at entry; it reads only
    inputs no kernel writes before its griddepcontrol.wait. WAIT (a336): launched as attn_verify's PDL dependent, so
    griddepcontrol.wait comes before everything."""
    if WAIT:
        tl.extra.cuda.gdc_wait()
    if TRIG:
        tl.extra.cuda.gdc_launch_dependents()
    b = tl.program_id(0)
    h = tl.program_id(1)
    i = tl.arange(0, 8)
    d = tl.arange(0, 64)
    t = b * 8 + i
    g = tl.load(QKV + t[:, None] * 2304 + 1280 + h * 64 + d[None, :]).to(tl.float32)
    T = tl.load(META + B)
    first = tl.load(META + b)
    last = tl.load(META + b + 1) - 1
    c_lo = ((first + 1) * G + T - 1) // T - 1
    c_hi = ((last + 1) * G + T - 1) // T - 1
    m = tl.full((8,), float("-inf"), tl.float32)
    den = tl.zeros((8,), dtype=tl.float32)
    acc = tl.zeros((8, 64), dtype=tl.float32)
    for c0 in range(NS * (c_lo + b), NS * (c_hi + b) + NS, SP):
        sp = c0 + tl.arange(0, SP)
        c = sp // NS - b
        ok = (sp <= NS * (c_hi + b) + NS - 1) & ((c + 1) * T // G > c * T // G)
        row = sp[:, None] * 128 + i[None, :] * 16 + h
        lse = tl.load(LSEP + row, mask=ok[:, None], other=float("-inf"))
        mn = tl.maximum(m, tl.max(lse, 0))
        mu = tl.where(mn == float("-inf"), 0.0, mn)
        w = tl.exp2(lse - mu[None, :])
        o = tl.load(OP + row[:, :, None] * 64 + d[None, None, :], mask=(ok[:, None] & (w > 0))[:, :, None], other=0.0)
        alpha = tl.exp2(m - mu)
        acc = acc * alpha[:, None] + tl.sum(o * w[:, :, None], 0)
        den = den * alpha + tl.sum(w, 0)
        m = mn
    acc = acc / den[:, None]
    acc = acc.to(tl.bfloat16).to(tl.float32)
    acc = acc * tl.rsqrt(tl.sum(acc * acc, 1) / 64 + 1e-5)[:, None]
    acc = acc * tl.sigmoid(g)
    tl.store(OUT + t[:, None] * 1024 + h * 64 + d[None, :], acc.to(tl.bfloat16))


VF_M2PDL = True
VF_PDL = 6
VBLK = True


def _vfull_ok(cfg):
    return (cfg["q_len"] == 8 and not cfg["window"] and cfg["page_size"] in (1, 64) and 1 <= cfg["batch"] <= 256
            and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64)


def _attention_full_verify(qkv, data, cfg, cos_sin, slices=None, trig=False):
    """Full layer, q_len 8: qkv [T, 2304] -> rmsnorm(attention) * sigmoid(gate), [T, 1024] BF16; writes the new
    cache rows (the Triton prep, as _attention_decode)."""
    batch, tokens = cfg["batch"], cfg["tokens"]
    scaled = cfg["kv_scale"] != 1.0
    kc = data["k_cache"].view(-1, 128)
    vc = data["v_cache"].view(-1, 128)
    dev = qkv.device
    qf = torch.empty((tokens, 1024), dtype=FP8, device=dev)
    if slices is not None:
        _prep_kernel[(tokens,)](slices, data["positions"], data["cache_loc"], cos_sin, kc, vc, qf,
                                data["k_scale"], data["v_scale"], ROPE=False, SCALED=scaled, GOUT=qkv,
                                SL=slices.stride(0), NSL=slices.shape[0], TRIG=bool(VF_PDL & 4), num_warps=4)
    else:
        _prep_kernel[(tokens,)](qkv, data["positions"], data["cache_loc"], cos_sin, kc, vc, qf,
                                data["k_scale"], data["v_scale"], ROPE=False, SCALED=scaled, TRIG=bool(VF_PDL & 4), num_warps=4)
    G = torch.cuda.get_device_properties(dev).multi_processor_count
    ns = 2
    op = torch.empty((ns * (G + batch), 128, 64), dtype=torch.float32, device=dev)
    lsep = torch.empty((ns * (G + batch), 128), dtype=torch.float32, device=dev)
    meta = torch.empty((batch + 1,), dtype=torch.int32, device=dev)
    m2pdl = VF_M2PDL and VF_MERGE2 and batch >= 2 and cfg["page_size"] == 1 and bool(VF_PDL & 3)
    qk_scale = cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E
    _vfull_ext().attn_verify(qf.view(torch.uint8), kc.view(torch.uint8), vc.view(torch.uint8), data["page_table"],
                             data["cache_seqlens"], op, lsep, meta, data["k_scale"], data["v_scale"], qk_scale,
                             int(scaled), cfg["page_size"], G, (VF_PDL & 3) | (4 if m2pdl else 0))
    out = torch.empty((tokens, 1024), dtype=torch.bfloat16, device=dev)
    sp = min(256, triton.next_power_of_2(max(2, ns * (G // batch + 2))))
    if VF_MERGE2 and batch >= 2:
        _vfull_merge2_kernel[(batch, 16)](op, lsep, meta, qkv, out, batch, G, SP=min(VF_MSP, sp), NS=ns, TRIG=trig,
                                          WAIT=m2pdl, launch_pdl=m2pdl, num_warps=VF_MW)
    else:
        _vfull_merge_kernel[(tokens, 16)](op, lsep, meta, qkv, out, batch, G, SP=sp, NS=ns, num_warps=4)
    return out


_VBLK_SRC = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#define VF_STAGES STAGES_
#define PB16 0
#define PDLA 1
#define PDLT 0
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <c10/cuda/CUDAException.h>
namespace a69blk {
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(uint32_t s, const void* g, bool valid) {
int n = valid ? 16 : 0;
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(g), "r"(n) : "memory");
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void cp_async_arrive(uint32_t bar) {
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
uint32_t ok = 0;
for (int it = 0; !ok; it++) {
asm volatile("{\n.reg .pred P1;\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2;\nselp.u32 %0, 1, 0, P1;\n}\n"
: "=r"(ok) : "r"(bar), "r"(parity) : "memory");
if (it > (1 << 22)) __trap();
}
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
uint4 v; asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
return v;
}
__device__ __forceinline__ void sts128(uint32_t a, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ uint64_t desc_plain(uint32_t saddr) {
return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(256 >> 4) << 32);
}
__device__ __forceinline__ uint32_t pack_f16(float lo, float hi) {
uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ float ex2f(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ uint32_t pack_e4m3(float x0, float x1, float x2, float x3) {
uint32_t r;
asm("{\n.reg .b16 lo, hi;\ncvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\ncvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\nmov.b32 %0, {lo, hi};\n}\n"
: "=r"(r) : "f"(x0), "f"(x1), "f"(x2), "f"(x3));
return r;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
uint32_t r; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r;
}
__device__ __forceinline__ uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(a)); return v; }
__device__ __forceinline__ uint32_t e4m3x2_to_h2(uint32_t x) {
uint32_t r; asm("{\n.reg .b16 lo;\nmov.b32 {lo, _}, %1;\ncvt.rn.f16x2.e4m3x2 %0, lo;\n}\n" : "=r"(r) : "r"(x)); return r;
}
template <int N> __device__ __forceinline__ void fence_f(float* r) {
#pragma unroll
for (int i = 0; i < N; i++) asm volatile("" : "+f"(r[i]) :: "memory");
}
template <int N> __device__ __forceinline__ void fence_u(uint32_t* r) {
#pragma unroll
for (int i = 0; i < N; i++) asm volatile("" : "+r"(r[i]) :: "memory");
}
template <int N> __device__ __forceinline__ void undef_f(float* r) {
#pragma unroll
for (int i = 0; i < N; i++) asm volatile("" : "=f"(r[i]));
}
__device__ __forceinline__ int swz(int row, int c) { return row * 128 + ((c ^ (row & 7)) << 4); }
WGMMA_FNS
constexpr int TN = 128;
constexpr int TILE_B = 64 * 128;
constexpr int STAGE_B = TN * 128;
constexpr int MAXB = 256;
constexpr int NTHR = 640;
constexpr float LAZY = 1.5f;
constexpr int VT_B = 72 * 128;
constexpr int STK = STK_, ST8 = ST8_, ST16 = ST16_;
constexpr int PD = PD_, NPT = PD_ + 2;
template <int ST>
struct Layout {
static constexpr int Q = 0;
static constexpr int K = Q + 2 * TILE_B;
static constexpr int V = K + STK * STAGE_B;
static constexpr int V16 = V + ST8 * STAGE_B;
static constexpr int PTR = V16 + ST16 * 2 * VT_B;
static constexpr int BARS = PTR + NPT * TN * 4;
static constexpr int TSTART = BARS + 16 * (STK + ST8 + ST16) + 8 * NPT;
static constexpr int RR = (TSTART + 4 * (MAXB + 1) + 7) & ~7;
static constexpr int BYTES = RR + 8;
};
struct Params {
const uint8_t* Q; const uint8_t* KC; const uint8_t* VC; const int* PT; int stride_pt;
const int* SEQ; int B; float* OP; float* LSEP; int* META; const float* kscale; const float* vscale;
float qk_scale_log2; int scaled;
const __nv_bfloat16* QKV; const int64_t* LOC; uint8_t* KCW; uint8_t* VCW; unsigned* CNT; __nv_bfloat16* OUT; unsigned long long* STAMP;
};
__device__ __forceinline__ unsigned long long gtime() {
unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t;
}
#define STAMP_AT(k) do { if (p.STAMP) p.STAMP[blockIdx.x * 8 + (k)] = gtime(); } while (0)
__device__ __forceinline__ uint32_t bf2_lo(uint32_t x) { return x << 16; }
__device__ __forceinline__ uint32_t bf2_hi(uint32_t x) { return x & 0xffff0000u; }
__device__ __forceinline__ void bf16x16(const __nv_bfloat16* g, float* f) {
const uint4 a = __ldg(reinterpret_cast<const uint4*>(g)), b = __ldg(reinterpret_cast<const uint4*>(g) + 1);
const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
for (int i = 0; i < 8; i++) { f[2 * i] = __uint_as_float(bf2_lo(w[i])); f[2 * i + 1] = __uint_as_float(bf2_hi(w[i])); }
}
__device__ __forceinline__ uint4 e4m3x16(const float* f) {
return make_uint4(pack_e4m3(f[0], f[1], f[2], f[3]), pack_e4m3(f[4], f[5], f[6], f[7]),
pack_e4m3(f[8], f[9], f[10], f[11]), pack_e4m3(f[12], f[13], f[14], f[15]));
}
__device__ __forceinline__ void rms16(float* f, bool apply = true) {
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 16; i++) ss = fmaf(f[i], f[i], ss);
ss += __shfl_xor_sync(0xffffffff, ss, 1);
ss += __shfl_xor_sync(0xffffffff, ss, 2);
const float r = apply ? rsqrtf(ss * (1.f / 64.f) + 1e-5f) : 1.f;
#pragma unroll
for (int i = 0; i < 16; i++) f[i] *= r;
}
template <int ST, int PAGE, int PRO, int TAIL>
__global__ void __launch_bounds__(NTHR, 1) attn_blk(const Params p) {
extern __shared__ __align__(1024) uint8_t smem_raw[];
using LY = Layout<ST>;
const uint32_t sbase = (smem_u32(smem_raw) + 1023) & ~1023u;
uint8_t* sgen = smem_raw + (sbase - smem_u32(smem_raw));
int* tstart = reinterpret_cast<int*>(sgen + LY::TSTART);
const uint32_t kfull0 = sbase + LY::BARS, kempty0 = kfull0 + 8 * STK;
const uint32_t v8full0 = kempty0 + 8 * STK, v8empty0 = v8full0 + 8 * ST8;
const uint32_t v16full0 = v8empty0 + 8 * ST8, v16empty0 = v16full0 + 8 * ST16;
const uint32_t ptfull0 = v16empty0 + 8 * ST16;
const int tid = threadIdx.x, lane = tid & 31;
const int warp = __shfl_sync(0xffffffff, tid >> 5, 0), wg = warp >> 2;
const int B = p.B, G = gridDim.x, cta = blockIdx.x;
if (tid == 0) STAMP_AT(0);
if (warp == 0) {
int carry = 0;
for (int b0 = 0; b0 < B; b0 += 32) {
int b = b0 + lane;
int t = b < B ? (p.SEQ[b] + TN - 1) / TN : 0;
int x = t;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) { int y = __shfl_up_sync(0xffffffff, x, o); if (lane >= o) x += y; }
if (b < B) tstart[b + 1] = carry + x;
carry += __shfl_sync(0xffffffff, x, 31);
}
if (lane == 0) tstart[0] = 0;
if (lane == 0) {
for (int s = 0; s < STK; s++) { mbar_init(kfull0 + 8 * s, 64); mbar_init(kempty0 + 8 * s, 16); }
for (int s = 0; s < ST8; s++) { mbar_init(v8full0 + 8 * s, 64); mbar_init(v8empty0 + 8 * s, 2); }
for (int s = 0; s < ST16; s++) { mbar_init(v16full0 + 8 * s, 2); mbar_init(v16empty0 + 8 * s, 16); }
for (int s = 0; s < NPT; s++) mbar_init(ptfull0 + 8 * s, 64);
mbar_init(sbase + LY::RR, 4);
}
} else if (warp == 1) {
for (int x = lane; x < ST16 * 2 * 64; x += 32)
reinterpret_cast<uint4*>(sgen + LY::V16 + (x >> 6) * VT_B + 64 * 128)[x & 63] =
make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
}
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
fence_async_smem();
__syncthreads();
const int T = tstart[B];
const int g0 = (int)(((long long)cta * T) / G), g1 = (int)(((long long)(cta + 1) * T) / G);
if (cta == 0) {
if (!TAIL) for (int b = tid; b <= B; b += NTHR) p.META[b] = tstart[b];
}
if (g0 >= g1 && !TAIL) return;
int b = 0;
if (g0 < g1) while (tstart[b + 1] <= g0) b++;
if (wg == 0 && warp < 2) {
const int ltid = tid, crow = ltid >> 3, cc = ltid & 7;
int n = p.SEQ[b], tb = tstart[b];
int bl = b, nl = n, tbl = tb;
const int* ptl = p.PT + (long)b * p.stride_pt;
const uint8_t* kc = p.KC + cc * 16;
const uint8_t* vc = p.VC + cc * 16;
const int* ptr = reinterpret_cast<const int*>(sgen + LY::PTR);
auto fetch = [&](int gl, int j) {
if (gl >= g1) return;
if (gl >= tstart[bl + 1]) {
while (gl >= tstart[bl + 1]) bl++;
nl = p.SEQ[bl]; tbl = tstart[bl]; ptl = p.PT + (long)bl * p.stride_pt;
}
const int key0 = (gl - tbl) * TN, s = j % NPT;
const uint32_t dst = sbase + LY::PTR + s * TN * 4;
#pragma unroll
for (int k = 0; k < 2; k++) {
int key = key0 + ltid + 64 * k;
int kk = key < nl ? key : nl - 1;
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst + 4 * (ltid + 64 * k)), "l"(ptl + kk / PAGE) : "memory");
}
cp_async_arrive(ptfull0 + 8 * s);
};
for (int d = 0; d < PD; d++) fetch(g0 + d, d);
for (int g = g0, i = 0; g < g1; g++, i++) {
if (g >= tstart[b + 1]) {
b++;
n = p.SEQ[b]; tb = tstart[b];
}
const int key0 = (g - tb) * TN;
bar_sync(12, 64);
fetch(g + PD, i + PD);
const int sp = i % NPT;
mbar_wait(ptfull0 + 8 * sp, (i / NPT) & 1);
const int* pr = ptr + sp * TN;
int rows[16];
#pragma unroll
for (int k = 0; k < 16; k++) {
const int row = crow + 8 * k, kk = key0 + row;
rows[k] = PAGE == 1 ? pr[row] : pr[row] * PAGE + kk % PAGE;
}
if (PRO && key0 + TN > n - 8) mbar_wait(sbase + LY::RR, 0);
{
const int s = i % STK;
mbar_wait(kempty0 + 8 * s, ((i / STK) & 1) ^ 1);
const uint32_t ks = sbase + LY::K + s * STAGE_B;
#pragma unroll
for (int k = 0; k < 16; k++) {
int row = crow + 8 * k;
cp_async16(ks + swz(row, cc), kc + (long)rows[k] * 128, key0 + row < n);
}
cp_async_arrive(kfull0 + 8 * s);
}
{
const int s = i % ST8;
mbar_wait(v8empty0 + 8 * s, ((i / ST8) & 1) ^ 1);
const uint32_t vs = sbase + LY::V + s * STAGE_B;
#pragma unroll
for (int k = 0; k < 16; k++) {
int row = crow + 8 * k;
cp_async16(vs + swz(row, cc), vc + (long)rows[k] * 128, key0 + row < n);
}
cp_async_arrive(v8full0 + 8 * s);
}
}
return;
}
if (wg == 0) {
const int cw2 = warp - 2, uh = lane >> 4, dg = lane & 15;
const int nst = g1 - g0;
for (int i = 0; i < nst; i++) {
const int s8 = i % ST8, s16 = i % ST16;
mbar_wait(v8full0 + 8 * s8, (i / ST8) & 1);
mbar_wait(v16empty0 + 8 * s16, ((i / ST16) & 1) ^ 1);
const uint32_t vsrc = sbase + LY::V + s8 * STAGE_B + (dg & 3) * 4;
const int vc = 4 * uh + (dg >> 2);
const uint32_t vdst = sbase + LY::V16 + s16 * 2 * VT_B + uh * VT_B;
#pragma unroll
for (int it = 0; it < 4; it++) {
const int kb = (4 * cw2 + it + dg) & 7;
uint32_t x[16];
#pragma unroll
for (int r = 0; r < 16; r++) {
x[r] = lds32(vsrc + (16 * kb + r) * 128 + ((vc ^ (r & 7)) << 4));
}
uint32_t ow[4][4];
#pragma unroll
for (int c = 0; c < 4; c++) {
const uint32_t t0 = prmt(x[2 * c], x[2 * c + 1], 0x5140), t1 = prmt(x[2 * c], x[2 * c + 1], 0x7362);
const uint32_t u0 = prmt(x[2 * c + 8], x[2 * c + 9], 0x5140), u1 = prmt(x[2 * c + 8], x[2 * c + 9], 0x7362);
ow[0][c] = prmt(t0, u0, 0x5410); ow[1][c] = prmt(t0, u0, 0x7632);
ow[2][c] = prmt(t1, u1, 0x5410); ow[3][c] = prmt(t1, u1, 0x7632);
}
#pragma unroll
for (int dd = 0; dd < 4; dd++) {
const int row = 4 * dg + dd;
sts128(vdst + swz(row, kb), ow[dd][0], ow[dd][1], ow[dd][2], ow[dd][3]);
}
}
fence_async_smem();
__syncwarp();
if (lane == 0) { mbar_arrive(v8empty0 + 8 * s8); mbar_arrive(v16full0 + 8 * s16); }
}
return;
}
const int cwg = wg - 1, h = cwg & 1, w = cwg >> 1;
const int wtid = tid & 127, cw = wtid >> 5;
const int g = lane >> 2, c4 = lane & 3;
const int tok0 = 2 * cw;
float scale = p.qk_scale_log2;
if (p.scaled) scale *= *p.kscale;
const float vscale = p.scaled ? *p.vscale : 1.f;
const uint32_t q_s = sbase + LY::Q + w * TILE_B + h * 64;
const uint32_t vtbase = sbase + LY::V16 + h * VT_B + 64 * w;
const uint64_t dq0 = desc_sw128(q_s), dq1 = desc_sw128(q_s + 32);
const uint64_t dk0 = desc_sw128(sbase + LY::K + w * TILE_B + h * 64), dv0 = desc_sw128(vtbase);
const int qh = h * 8 + g;
asm volatile("griddepcontrol.wait;" ::: "memory");
if (PDLT) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
if (PRO && cwg == 0) {
if (g0 < g1) {
int bb = 0;
while (tstart[bb + 1] <= g0) bb++;
for (; bb < B && tstart[bb] < g1; bb++) {
const int n = p.SEQ[bb];
const int t_lo = tstart[bb] + (n - 8) / TN, t_hi = tstart[bb + 1] - 1;
if (t_hi < g0 || t_lo >= g1) continue;
const int tok = wtid >> 4, hk = (wtid >> 3) & 1, isv = (wtid >> 2) & 1, ch = wtid & 3;
const long t = (long)bb * 8 + tok;
float f[16];
bf16x16(p.QKV + t * 2304 + 1024 + isv * 128 + hk * 64 + ch * 16, f);
rms16(f, !isv);
if (p.scaled) {
const float sc = isv ? *p.vscale : *p.kscale;
#pragma unroll
for (int e = 0; e < 16; e++) f[e] = __fdiv_rn(f[e], sc);
}
const uint4 x = e4m3x16(f);
uint8_t* dst = (isv ? p.VCW : p.KCW) + (long)p.LOC[t] * 128 + hk * 64 + ch * 16;
*reinterpret_cast<uint4*>(dst) = x;
}
}
__threadfence();
__syncwarp();
if (lane == 0) mbar_arrive(sbase + LY::RR);
}
float o[36], lacc[4], sa[32];
float ref0 = -INFINITY, ref1 = -INFINITY;
#pragma unroll
for (int j = 0; j < 36; j++) o[j] = 0.f;
uint32_t pa[8];
int i = 0;
for (int gs = g0; gs < g1; b++) {
const int tb = tstart[b];
const int ge = min(g1, tstart[b + 1]);
const int nt = ge - gs, lt0 = gs - tb;
const int slot = 2 * (cta + b) + w;
const int n = p.SEQ[b];
const int qpos0 = n - 8 + tok0;
bar_sync(1 + w, 256);
{
const int mt = h * 128 + wtid;
#pragma unroll
for (int k = 0; k < 2; k++) {
int idx = mt + k * 256, r = idx >> 3, c = idx & 7;
int ti = r >> 3, gq = r & 7;
int head = (c < 4) ? gq : 8 + gq;
uint4 x;
if (PRO) {
float f[16];
bf16x16(p.QKV + (long)(b * 8 + ti) * 2304 + head * 64 + (c & 3) * 16, f);
rms16(f);
x = e4m3x16(f);
} else {
x = *reinterpret_cast<const uint4*>(p.Q + ((long)(b * 8 + ti) * 16 + head) * 64 + (c & 3) * 16);
}
sts128(sbase + LY::Q + w * TILE_B + swz(r, c), x.x, x.y, x.z, x.w);
}
}
fence_async_smem();
bar_sync(1 + w, 256);
#pragma unroll
for (int j = 0; j < 36; j++) o[j] = 0.f;
ref0 = -INFINITY; ref1 = -INFINITY;
for (int t = 0; t < nt; t++) {
const int ii = i + t;
const int s = ii % STK;
mbar_wait(kfull0 + 8 * s, (ii / STK) & 1);
{
const uint32_t kb = sbase + LY::K + s * STAGE_B + w * TILE_B + h * 64;
undef_f<32>(sa);
wg_fence();
const uint64_t dk = dk0 + (uint64_t)((s * STAGE_B) >> 4);
wgmma_qk(sa, dq0, dk, 0);
wgmma_qk(sa, dq1, dk + 2, 1);
wg_commit();
}
wg_wait<0>();
fence_f<32>(sa);
__syncwarp();
if (lane == 0) mbar_arrive(kempty0 + 8 * s);
const int key0 = (lt0 + t) * TN + 64 * w;
if (key0 + 64 > n - 8) {
#pragma unroll
for (int j = 0; j < 8; j++) {
#pragma unroll
for (int e = 0; e < 4; e++) {
int key = key0 + 8 * j + 2 * c4 + (e & 1);
if (!(key < n && key <= qpos0 + (e >> 1))) sa[4 * j + e] = -INFINITY;
}
}
}
float m0[8], m1[8];
#pragma unroll
for (int j = 0; j < 8; j++) { m0[j] = fmaxf(sa[4 * j], sa[4 * j + 1]); m1[j] = fmaxf(sa[4 * j + 2], sa[4 * j + 3]); }
#pragma unroll
for (int k = 4; k > 0; k >>= 1)
#pragma unroll
for (int j = 0; j < k; j++) { m0[j] = fmaxf(m0[j], m0[j + k]); m1[j] = fmaxf(m1[j], m1[j + k]); }
float mx0 = m0[0], mx1 = m1[0];
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
mx0 *= scale; mx1 *= scale;
float a0 = 1.f, a1 = 1.f;
if (mx0 > ref0 + (7.f + LAZY)) { a0 = ex2f(ref0 - (mx0 - 7.f)); ref0 = mx0 - 7.f; }
if (mx1 > ref1 + (7.f + LAZY)) { a1 = ex2f(ref1 - (mx1 - 7.f)); ref1 = mx1 - 7.f; }
const float r0 = ref0 == -INFINITY ? 0.f : ref0, r1 = ref1 == -INFINITY ? 0.f : ref1;
#pragma unroll
for (int j = 0; j < 8; j++) {
sa[4 * j] = ex2f(fmaf(sa[4 * j], scale, -r0));
sa[4 * j + 1] = ex2f(fmaf(sa[4 * j + 1], scale, -r0));
sa[4 * j + 2] = ex2f(fmaf(sa[4 * j + 2], scale, -r1));
sa[4 * j + 3] = ex2f(fmaf(sa[4 * j + 3], scale, -r1));
}
if (a0 != 1.f || a1 != 1.f) {
#pragma unroll
for (int j = 0; j < 9; j++) { o[4 * j] *= a0; o[4 * j + 1] *= a0; o[4 * j + 2] *= a1; o[4 * j + 3] *= a1; }
}
#pragma unroll
for (int kk = 0; kk < 2; kk++) {
#pragma unroll
for (int a = 0; a < 2; a++) {
const int j = 4 * kk + 2 * a;
pa[4 * kk + 2 * a] = pack_e4m3(sa[4 * j], sa[4 * j + 1], sa[4 * j + 4], sa[4 * j + 5]);
pa[4 * kk + 2 * a + 1] = pack_e4m3(sa[4 * j + 2], sa[4 * j + 3], sa[4 * j + 6], sa[4 * j + 7]);
}
}
const int s16 = ii % ST16;
mbar_wait(v16full0 + 8 * s16, (ii / ST16) & 1);
{
const uint32_t vt = vtbase + s16 * 2 * VT_B;
wg_fence();
const uint64_t dv = dv0 + (uint64_t)((s16 * 2 * VT_B) >> 4);
wgmma_pv8(o, pa, dv);
wgmma_pv8(o, pa + 4, dv + 2);
wg_commit();
wg_wait<0>();
fence_f<36>(o);
}
__syncwarp();
if (lane == 0) mbar_arrive(v16empty0 + 8 * s16);
}
if (TAIL) { i += nt; gs = ge; continue; }
lacc[0] = o[32]; lacc[2] = o[34];
#pragma unroll
for (int e = 0; e < 2; e++) {
const float l = lacc[2 * e];
const float ref = e ? ref1 : ref0;
const long base = (long)slot * 128 + (tok0 + e) * 16 + qh;
const float inv = l > 0.f ? vscale / l : 0.f;
float* dst = p.OP + base * 64;
#pragma unroll
for (int j = 0; j < 8; j++)
*reinterpret_cast<float2*>(dst + 8 * j + 2 * c4) = make_float2(o[4 * j + 2 * e] * inv, o[4 * j + 2 * e + 1] * inv);
if (c4 == 0) p.LSEP[base] = l > 0.f ? ref + __log2f(l) : -INFINITY;
}
i += nt;
gs = ge;
}
if (!TAIL) return;
float* X = reinterpret_cast<float*>(sgen + LY::K) + (h * 128 + wtid) * 36;
if (wtid == 0) STAMP_AT(1 + cwg);
bar_sync(5, 512);
if (w == 1) {
#pragma unroll
for (int j = 0; j < 8; j++) *reinterpret_cast<float4*>(X + 4 * j) = make_float4(o[4 * j], o[4 * j + 1], o[4 * j + 2], o[4 * j + 3]);
*reinterpret_cast<float4*>(X + 32) = make_float4(o[32], o[34], ref0, ref1);
}
bar_sync(5, 512);
if (w == 0) {
const float4 xl = *reinterpret_cast<const float4*>(X + 32);
const float rb[2] = {xl.z, xl.w}, lb[2] = {xl.x, xl.y};
float ra[2] = {ref0, ref1}, la[2] = {o[32], o[34]}, wa[2], wb[2];
#pragma unroll
for (int e = 0; e < 2; e++) {
const float m = fmaxf(ra[e], rb[e]);
wa[e] = m == -INFINITY ? 0.f : ex2f(ra[e] - m);
wb[e] = m == -INFINITY ? 0.f : ex2f(rb[e] - m);
la[e] = la[e] * wa[e] + lb[e] * wb[e];
ra[e] = m;
}
#pragma unroll
for (int j = 0; j < 8; j++) {
const float4 v = *reinterpret_cast<const float4*>(X + 4 * j);
o[4 * j] = o[4 * j] * wa[0] + v.x * wb[0]; o[4 * j + 1] = o[4 * j + 1] * wa[0] + v.y * wb[0];
o[4 * j + 2] = o[4 * j + 2] * wa[1] + v.z * wb[1]; o[4 * j + 3] = o[4 * j + 3] * wa[1] + v.w * wb[1];
}
#pragma unroll
for (int e = 0; e < 2; e++) {
const float l = la[e];
const long base = (long)cta * 128 + (tok0 + e) * 16 + qh;
const float inv = l > 0.f ? vscale / l : 0.f;
float* dst = p.OP + base * 64;
#pragma unroll
for (int j = 0; j < 8; j++) {
if (PB16) {
__nv_bfloat162 bv = __floats2bfloat162_rn(o[4 * j + 2 * e] * inv, o[4 * j + 2 * e + 1] * inv);
__stcg(reinterpret_cast<unsigned*>(p.OP) + base * 32 + 4 * j + c4, *reinterpret_cast<unsigned*>(&bv));
} else {
__stcg(reinterpret_cast<float2*>(dst + 8 * j + 2 * c4), make_float2(o[4 * j + 2 * e] * inv, o[4 * j + 2 * e + 1] * inv));
}
}
if (c4 == 0) __stcg(p.LSEP + base, l > 0.f ? ra[e] + __log2f(l) : -INFINITY);
}
}
bar_sync(6, 512);
if (tid == 128) STAMP_AT(5);
const int mt = tid - 128, mw = mt >> 5;
if (mt == 0) {
unsigned old;
asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], 1;" : "=r"(old) : "l"(p.CNT) : "memory");
const unsigned target = (old / G + 1) * G;
unsigned cur;
for (int it = 0;; it++) {
asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(cur) : "l"(p.CNT) : "memory");
if ((int)(cur - target) >= 0) break;
if (it > (1 << 24)) __trap();
}
STAMP_AT(6);
}
bar_sync(6, 512);
float* red = reinterpret_cast<float*>(sgen + LY::V);
constexpr int NW = 16, PS = 9;
for (int R = cta; R < 128; R += G) {
float M = -INFINITY, den = 0.f, a0 = 0.f, a1 = 0.f;
for (int s0 = mw; s0 < G; s0 += NW * PS) {
const int sl = s0 + NW * lane;
const float lse = (lane < PS && sl < G) ? __ldcg(p.LSEP + (long)sl * 128 + R) : -INFINITY;
float2 v[PS];
#pragma unroll
for (int k = 0; k < PS; k++) {
const int sk = s0 + NW * k;
if (PB16) {
const unsigned u = sk < G ? __ldcg(reinterpret_cast<const unsigned*>(p.OP) + ((long)sk * 128 + R) * 32 + lane) : 0u;
v[k] = make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
} else {
v[k] = sk < G ? __ldcg(reinterpret_cast<const float2*>(p.OP + ((long)sk * 128 + R) * 64) + lane) : make_float2(0.f, 0.f);
}
}
float mx = lse;
#pragma unroll
for (int k = 8; k; k >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, k));
mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 16));
const float mn = fmaxf(M, mx);
const float wl = lse == -INFINITY ? 0.f : ex2f(lse - mn);
const float al = M == -INFINITY ? 0.f : ex2f(M - mn);
a0 *= al; a1 *= al; den *= al;
float ds = wl;
#pragma unroll
for (int k = 16; k; k >>= 1) ds += __shfl_xor_sync(0xffffffff, ds, k);
den += ds;
#pragma unroll
for (int k = 0; k < PS; k++) {
const float wk = __shfl_sync(0xffffffff, wl, k);
a0 = fmaf(wk, v[k].x, a0); a1 = fmaf(wk, v[k].y, a1);
}
M = mn;
}
float* rw = red + mw * 66;
rw[2 * lane] = a0; rw[2 * lane + 1] = a1;
if (lane == 0) { rw[64] = M; rw[65] = den; }
bar_sync(6, 512);
if (mw == 0) {
float MM = -INFINITY;
#pragma unroll
for (int q = 0; q < NW; q++) MM = fmaxf(MM, red[q * 66 + 64]);
float x0 = 0.f, x1 = 0.f, dd = 0.f;
#pragma unroll
for (int q = 0; q < NW; q++) {
const float mq = red[q * 66 + 64];
const float wq = mq == -INFINITY ? 0.f : ex2f(mq - MM);
x0 = fmaf(wq, red[q * 66 + 2 * lane], x0); x1 = fmaf(wq, red[q * 66 + 2 * lane + 1], x1);
dd = fmaf(wq, red[q * 66 + 65], dd);
}
const float id = 1.f / dd;
x0 = __bfloat162float(__float2bfloat16_rn(x0 * id));
x1 = __bfloat162float(__float2bfloat16_rn(x1 * id));
float ss = x0 * x0 + x1 * x1;
#pragma unroll
for (int k = 16; k; k >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, k);
const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
const int t = R >> 4, hh = R & 15;
const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(p.QKV + (long)t * 2304 + 1280 + hh * 64 + 2 * lane);
const float g0f = __bfloat162float(gv.x), g1f = __bfloat162float(gv.y);
const float y0 = x0 * r / (1.f + __expf(-g0f)), y1 = x1 * r / (1.f + __expf(-g1f));
*reinterpret_cast<__nv_bfloat162*>(p.OUT + (long)t * 1024 + hh * 64 + 2 * lane) = __floats2bfloat162_rn(y0, y1);
}
bar_sync(6, 512);
}
if (tid == 128) STAMP_AT(7);
}
}
int attn_smem_bytes() { return 1024 + a69blk::Layout<VF_STAGES>::BYTES; }
template <int PRO, int TAIL>
static void launch(const a69blk::Params& p, int page, int grid) {
constexpr int ST = VF_STAGES;
size_t smem = 1024 + a69blk::Layout<ST>::BYTES;
auto k = page == 1 ? a69blk::attn_blk<ST, 1, PRO, TAIL> : a69blk::attn_blk<ST, 64, PRO, TAIL>;
cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(grid);
cfg.blockDim = dim3(a69blk::NTHR);
cfg.dynamicSmemBytes = smem;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[2];
int na = 0;
if (TAIL) { attr[na].id = cudaLaunchAttributeCooperative; attr[na].val.cooperative = 1; na++; }
if (PDLA) {
attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[na].val.programmaticStreamSerializationAllowed = 1; na++;
}
cfg.attrs = attr;
cfg.numAttrs = na;
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, p));
}
void attn_blk(torch::Tensor q, torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
torch::Tensor loc, torch::Tensor op, torch::Tensor lsep, torch::Tensor meta, torch::Tensor ks,
torch::Tensor vs, torch::Tensor cnt, torch::Tensor out, double qk_scale_log2, int64_t scaled,
int64_t page, int64_t grid, int64_t pro, int64_t tail, torch::Tensor stamp) {
TORCH_CHECK(seq.size(0) <= a69blk::MAXB, "batch");
TORCH_CHECK(page == 1 || page == 64, "page size");
TORCH_CHECK(!tail || seq.size(0) == 1, "tail needs B == 1");
a69blk::Params p{q.data_ptr<uint8_t>(), kc.data_ptr<uint8_t>(), vc.data_ptr<uint8_t>(), pt.data_ptr<int>(),
(int)pt.stride(0), seq.data_ptr<int>(), (int)seq.size(0), op.data_ptr<float>(), lsep.data_ptr<float>(),
meta.data_ptr<int>(), ks.data_ptr<float>(), vs.data_ptr<float>(), (float)qk_scale_log2, (int)scaled,
reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), loc.data_ptr<int64_t>(), kc.data_ptr<uint8_t>(),
vc.data_ptr<uint8_t>(), reinterpret_cast<unsigned*>(cnt.data_ptr<int>()),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), nullptr};
if (stamp.numel()) p.STAMP = reinterpret_cast<unsigned long long*>(stamp.data_ptr<int64_t>());
if (pro && tail) launch<1, 1>(p, (int)page, (int)grid);
else if (pro) launch<1, 0>(p, (int)page, (int)grid);
else if (tail) launch<0, 1>(p, (int)page, (int)grid);
else launch<0, 0>(p, (int)page, (int)grid);
}
""".replace("WGMMA_FNS", _vfull_wgmma_src()).replace("STAGES_", str(VF_STAGES)).replace(
    "STK_", str(VF_STAGES)).replace("ST8_", str(VF_ST8)).replace("ST16_", str(VF_ST16)).replace("PD_", str(VF_PD))
_VBLK_CPP = """
void attn_blk(torch::Tensor q, torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
              torch::Tensor loc, torch::Tensor op, torch::Tensor lsep, torch::Tensor meta, torch::Tensor ks,
              torch::Tensor vs, torch::Tensor cnt, torch::Tensor out, double qk_scale_log2, int64_t scaled,
              int64_t page, int64_t grid, int64_t pro, int64_t tail, torch::Tensor stamp);
"""
_vblk_mod = None


def _vblk_ext():
    global _vblk_mod
    if _vblk_mod is None:
        _vblk_mod = load_inline("okc_a69s156_vblk_v3_p10_p18bkmlp2", cpp_sources=_VBLK_CPP, cuda_sources=_VBLK_SRC,
                                functions=["attn_blk"],
                                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"])
    return _vblk_mod


_vblk_ext()


def _attention_verify1(qkv, data, cfg, state):
    """_attention_full_verify at batch 1 in one launch: qkv [8, 2304] -> [8, 1024] BF16; writes the new cache rows."""
    scaled = cfg["kv_scale"] != 1.0
    dev = qkv.device
    G = torch.cuda.get_device_properties(dev).multi_processor_count
    op = torch.empty((G, 128, 64), dtype=torch.float32, device=dev)
    lsep = torch.empty((G, 128), dtype=torch.float32, device=dev)
    meta = torch.empty((2,), dtype=torch.int32, device=dev)
    out = torch.empty((8, 1024), dtype=torch.bfloat16, device=dev)
    qk_scale = cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E
    _vblk_ext().attn_blk(qkv.view(torch.uint8), qkv, data["k_cache"].view(torch.uint8), data["v_cache"].view(torch.uint8),
                         data["page_table"], data["cache_seqlens"], data["cache_loc"], op, lsep, meta, data["k_scale"],
                         data["v_scale"], state["vblk_cnt"], out, qk_scale, int(scaled), cfg["page_size"], G, 1, 1,
                         state["vblk_cnt"][:0].long())
    return out


_SLIDING_SRC = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#include <c10/cuda/CUDAException.h>
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
namespace a58 {
constexpr int D = 64, G = 8, OS = D + 4;
__device__ __forceinline__ uint4 ld_v4(const void* p) {
uint4 r;
asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
return r;
}
__device__ __forceinline__ uint2 ld_v2(const void* p) {
uint2 r;
asm volatile("ld.global.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p) : "memory");
return r;
}
__device__ __forceinline__ uint32_t ld_u32(const void* p) {
uint32_t r;
asm volatile("ld.global.u32 %0, [%1];" : "=r"(r) : "l"(p) : "memory");
return r;
}
__device__ __forceinline__ uint32_t fp8x2_to_h2(uint32_t x) {
__half2_raw r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(x & 0xffff), __NV_E4M3);
return (uint32_t)r.x | ((uint32_t)r.y << 16);
}
__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
__half2 h = __floats2half2_rn(a, b);
return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16816_nv(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint8_t to_e4m3(float x) {
return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
template <int PRE> __device__ __forceinline__ uint4 ld_pre16(const void* p) {
if (PRE == 0) return __ldg(reinterpret_cast<const uint4*>(p));
uint4 r;
if (PRE == 1)
asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
else
asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
return r;
}
template <int PRE> __device__ __forceinline__ uint2 ld_pre8(const void* p) {
if (PRE == 0) return __ldg(reinterpret_cast<const uint2*>(p));
uint2 r;
if (PRE == 1)
asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p) : "memory");
else
asm volatile("ld.global.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p) : "memory");
return r;
}
__device__ __forceinline__ uint32_t mapa(uint32_t a, int rank) {
uint32_t r;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
return r;
}
template <int CLX, int NW, int TPR, int MAXST, int MERGE, int PRE = 0, int DV = 0, int GD = 0>
__global__ void __launch_bounds__(NW * 32)
fused_sliding(const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens,
const int64_t* __restrict__ cache_loc, const int* __restrict__ page_table,
uint8_t* k_cache, uint8_t* v_cache, const float* __restrict__ k_scale_p,
const float* __restrict__ v_scale_p, const float* __restrict__ cos_sin,
__nv_bfloat16* __restrict__ out, int L, int hq, int hkv, int page, int max_pages, int window,
float qk_factor, float sm_scale, int use_rope) {
__shared__ __align__(16) __half qs[16][D];
__shared__ __align__(16) uint8_t newk[8][D];
__shared__ __align__(16) uint8_t newv[8][D];
__shared__ int rows[NW][MAXST * 16];
__shared__ __align__(16) float part_o[NW][16][OS];
__shared__ float part_m[NW][16];
__shared__ float part_l[NW][16];
__shared__ __align__(16) float recv[CLX][TPR][OS];
__shared__ __align__(8) uint64_t mbar;
cg::cluster_group cluster = cg::this_cluster();
const int rank = blockIdx.x;
const int rt = blockIdx.y;
const int b = blockIdx.z / hkv, h = blockIdx.z % hkv;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const bool recv_rank = rank < 8;
if (MERGE) {
if (tid == 0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&mbar)));
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
if (recv_rank)
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
:: "r"(smem_u32(&mbar)), "r"(TPR * CLX * (D + 2) * 4) : "memory");
}
__syncthreads();
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
const int g = lane >> 2, c = lane & 3;
const int row_stride = (2 * hq + 2 * hkv) * D;
const int gw = rank * NW + warp;
const int p0 = seq_lens[b];
const bool lo = tid < 128;
const int kj = (tid & 127) >> 4, kd0 = (tid & 15) * 4;
const bool klive = lo && kj < L;
const int qr = (tid & 127) >> 3, qd0 = (tid & 7) * 8;
const int qj = rt * TPR + (qr >> 3);
const bool qlive = (qr >> 3) < TPR && qj < L;
const int mr = rank * TPR + warp;
const int mj = rt * TPR + (mr >> 3);
const bool mlive = warp < TPR && mj < L;
const size_t mt = (size_t)(b * L + (mlive ? mj : 0));
const float k_scale = *k_scale_p, v_scale = *v_scale_p;
const float ik = 1.f / k_scale, iv = 1.f / v_scale;
const int start = window ? max(0, p0 - window + 1) : 0;
const int end = p0 + L;
const int nsteps = (end - start + 15) >> 4;
float4 cs_k, cs_q0, cs_q1;
if (use_rope) {
const float* ck = cos_sin + (size_t)(p0 + (klive ? kj : 0)) * D + (kd0 >> 1);
const float2 a = *reinterpret_cast<const float2*>(ck), s = *reinterpret_cast<const float2*>(ck + D / 2);
cs_k = make_float4(a.x, a.y, s.x, s.y);
const float* cq = cos_sin + (size_t)(p0 + (qlive ? qj : 0)) * D + (qd0 >> 1);
cs_q0 = *reinterpret_cast<const float4*>(cq);
cs_q1 = *reinterpret_cast<const float4*>(cq + D / 2);
}
{
const int* pt = page_table + (size_t)b * max_pages;
#pragma unroll
for (int it = 0; it < (MAXST * 16 + 31) / 32; it++) {
const int e = it * 32 + lane;
if (e < MAXST * 16) {
const int kp = min(start + (gw + (e >> 4) * CLX * NW) * 16 + (e & 15), end - 1);
rows[warp][e] = pt[kp / page] * page + kp % page;
}
}
}
__syncwarp();
uint4 kr[MAXST][2];
uint2 vr[MAXST][4];
#pragma unroll
for (int i = 0; i < MAXST; i++) {
#pragma unroll
for (int t = 0; t < 2; t++) {
const uint8_t* pk = k_cache + ((int64_t)rows[warp][i * 16 + t * 8 + g] * hkv + h) * D + 16 * c;
kr[i][t] = PRE ? ld_v4(pk) : __ldg(reinterpret_cast<const uint4*>(pk));
}
#pragma unroll
for (int t = 0; t < 4; t++) {
const int e = i * 16 + 2 * c + (t & 1) + (t >> 1) * 8;
const uint8_t* pv = v_cache + ((int64_t)rows[warp][e] * hkv + h) * D + 8 * g;
vr[i][t] = make_uint2(0u, 0u);
if (start + (gw + i * CLX * NW) * 16 + (e & 15) < end)
vr[i][t] = PRE ? ld_v2(pv) : __ldg(reinterpret_cast<const uint2*>(pv));
}
}
const int64_t new_row = klive && rank == 0 && rt == 0 ? cache_loc[b * L + kj] : 0;
static_assert(GD == 0 || (GD == 2 && PRE && DV), "GD: the B = 1 PRE + DV instances");
if (GD == 2) pdl_trigger();
pdl_wait();
if (GD != 2) pdl_trigger();
uint2 kin, vin;
uint4 qin;
__nv_bfloat162 gate;
{
const __nv_bfloat16* src = qkv + (size_t)(b * L + (klive ? kj : 0)) * row_stride;
const __nv_bfloat16* qsrc = qkv + (size_t)(b * L + (qlive ? qj : 0)) * row_stride + (h * G + (qr & 7)) * D + qd0;
const __nv_bfloat16* gsrc = qkv + mt * row_stride + (hq + 2 * hkv) * D + (h * G + (mr & 7)) * D + 2 * lane;
if (PRE) {
qin = ld_v4(qsrc);
kin = ld_v2(src + (hq + h) * D + kd0);
vin = ld_v2(src + (hq + hkv + h) * D + kd0);
const uint32_t gw32 = GD ? 0u : ld_u32(gsrc);
gate = *reinterpret_cast<const __nv_bfloat162*>(&gw32);
} else {
kin = *reinterpret_cast<const uint2*>(src + (hq + h) * D + kd0);
vin = *reinterpret_cast<const uint2*>(src + (hq + hkv + h) * D + kd0);
qin = *reinterpret_cast<const uint4*>(qsrc);
gate = *reinterpret_cast<const __nv_bfloat162*>(gsrc);
}
}
if (lo) {
const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&kin);
const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&vin);
float x[4];
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 4; e++) { x[e] = __bfloat162float(kb[e]); ss += x[e] * x[e]; }
#pragma unroll
for (int o = 8; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
const float r = rsqrtf(ss / D + 1e-5f);
#pragma unroll
for (int e = 0; e < 4; e++) x[e] *= r;
if (use_rope) {
const float cs[2] = {cs_k.x, cs_k.y}, sn[2] = {cs_k.z, cs_k.w};
#pragma unroll
for (int e = 0; e < 2; e++) {
const float a = x[2 * e], d = x[2 * e + 1];
x[2 * e] = a * cs[e] - d * sn[e];
x[2 * e + 1] = a * sn[e] + d * cs[e];
}
}
if (klive) {
uint32_t kw = 0, vw = 0;
#pragma unroll
for (int e = 0; e < 4; e++) {
kw |= (uint32_t)to_e4m3(DV ? x[e] * ik : x[e] / k_scale) << (8 * e);
vw |= (uint32_t)to_e4m3(DV ? __bfloat162float(vb[e]) * iv : __bfloat162float(vb[e]) / v_scale) << (8 * e);
}
*reinterpret_cast<uint32_t*>(&newk[kj][kd0]) = kw;
*reinterpret_cast<uint32_t*>(&newv[kj][kd0]) = vw;
if (rank == 0 && rt == 0) {
const int64_t row = new_row;
*reinterpret_cast<uint32_t*>(k_cache + (row * hkv + h) * D + kd0) = kw;
*reinterpret_cast<uint32_t*>(v_cache + (row * hkv + h) * D + kd0) = vw;
}
}
const __nv_bfloat16* qb = reinterpret_cast<const __nv_bfloat16*>(&qin);
float y[8];
ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; e++) { y[e] = __bfloat162float(qb[e]); ss += y[e] * y[e]; }
#pragma unroll
for (int o = 4; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
const float rr = rsqrtf(ss / D + 1e-5f) * qk_factor;
#pragma unroll
for (int e = 0; e < 8; e++) y[e] *= rr;
if (use_rope) {
const float cs[4] = {cs_q0.x, cs_q0.y, cs_q0.z, cs_q0.w}, sn[4] = {cs_q1.x, cs_q1.y, cs_q1.z, cs_q1.w};
#pragma unroll
for (int e = 0; e < 4; e++) {
const float a = y[2 * e], d = y[2 * e + 1];
y[2 * e] = a * cs[e] - d * sn[e];
y[2 * e + 1] = a * sn[e] + d * cs[e];
}
}
#pragma unroll
for (int e = 0; e < 8; e++) qs[qr][qd0 + e] = __float2half_rn(qlive ? y[e] : 0.f);
}
__syncthreads();
uint32_t qa[4][4];
#pragma unroll
for (int s = 0; s < 4; s++) {
const int d = 16 * c + 4 * s;
qa[s][0] = *reinterpret_cast<const uint32_t*>(&qs[g][d]);
qa[s][1] = *reinterpret_cast<const uint32_t*>(&qs[g + 8][d]);
qa[s][2] = *reinterpret_cast<const uint32_t*>(&qs[g][d + 2]);
qa[s][3] = *reinterpret_cast<const uint32_t*>(&qs[g + 8][d + 2]);
}
#pragma unroll
for (int i = 0; i < MAXST; i++) {
const int base = start + (gw + i * CLX * NW) * 16;
if (base + 15 >= p0) {
#pragma unroll
for (int t = 0; t < 2; t++) {
const int kp = base + t * 8 + g;
if (kp >= p0 && kp < end) kr[i][t] = *reinterpret_cast<const uint4*>(&newk[kp - p0][16 * c]);
}
#pragma unroll
for (int t = 0; t < 4; t++) {
const int kp = base + 2 * c + (t & 1) + (t >> 1) * 8;
if (kp >= p0 && kp < end) vr[i][t] = *reinterpret_cast<const uint2*>(&newv[kp - p0][8 * g]);
}
}
}
const float scale = sm_scale * k_scale * 1.4426950408889634f;
const int qpos0 = p0 + rt * TPR, qpos1 = qpos0 + (TPR == 2 ? 1 : 0);
float sc[MAXST][2][4];
float m0 = -INFINITY, m1 = -INFINITY;
float qacc[MAXST][2][4];
#pragma unroll
for (int i = 0; i < MAXST; i++)
#pragma unroll
for (int t = 0; t < 2; t++)
#pragma unroll
for (int e = 0; e < 4; e++) qacc[i][t][e] = 0.f;
#pragma unroll
for (int s = 0; s < 4; s++)
#pragma unroll
for (int i = 0; i < MAXST; i++)
#pragma unroll
for (int t = 0; t < 2; t++) {
const uint32_t w = s == 0 ? kr[i][t].x : s == 1 ? kr[i][t].y : s == 2 ? kr[i][t].z : kr[i][t].w;
mma16816_nv(qacc[i][t], qa[s], fp8x2_to_h2(w), fp8x2_to_h2(w >> 16));
}
#pragma unroll
for (int i = 0; i < MAXST; i++) {
const int st = gw + i * CLX * NW;
const int base = start + st * 16;
#pragma unroll
for (int t = 0; t < 2; t++) {
float* acc = qacc[i][t];
#pragma unroll
for (int e = 0; e < 4; e++) {
const int kp = base + t * 8 + 2 * c + (e & 1);
const int qp = e < 2 ? qpos0 : qpos1;
const bool ok = st < nsteps && kp <= qp && (window == 0 || kp > qp - window);
sc[i][t][e] = ok ? acc[e] * scale : -INFINITY;
}
m0 = fmaxf(m0, fmaxf(sc[i][t][0], sc[i][t][1]));
m1 = fmaxf(m1, fmaxf(sc[i][t][2], sc[i][t][3]));
}
}
#pragma unroll
for (int o = 1; o <= 2; o <<= 1) {
m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, o));
m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, o));
}
const float ms0 = m0 == -INFINITY ? 0.f : m0, ms1 = m1 == -INFINITY ? 0.f : m1;
float l0 = 0.f, l1 = 0.f;
float oacc[8][4];
#pragma unroll
for (int j = 0; j < 8; j++)
#pragma unroll
for (int e = 0; e < 4; e++) oacc[j][e] = 0.f;
#pragma unroll
for (int i = 0; i < MAXST; i++) {
float p[2][4];
#pragma unroll
for (int t = 0; t < 2; t++)
#pragma unroll
for (int e = 0; e < 4; e++) p[t][e] = exp2f(sc[i][t][e] - (e < 2 ? ms0 : ms1));
l0 += p[0][0] + p[0][1] + p[1][0] + p[1][1];
l1 += p[0][2] + p[0][3] + p[1][2] + p[1][3];
const uint32_t pa[4] = {pack_h2(p[0][0], p[0][1]), pack_h2(p[0][2], p[0][3]), pack_h2(p[1][0], p[1][1]),
pack_h2(p[1][2], p[1][3])};
#pragma unroll
for (int half = 0; half < 2; half++) {
const uint32_t x0 = half ? vr[i][0].y : vr[i][0].x, x1 = half ? vr[i][1].y : vr[i][1].x;
const uint32_t y0 = half ? vr[i][2].y : vr[i][2].x, y1 = half ? vr[i][3].y : vr[i][3].x;
const uint32_t lo0 = __byte_perm(x0, x1, 0x5140), hi0 = __byte_perm(x0, x1, 0x7362);
const uint32_t lo1 = __byte_perm(y0, y1, 0x5140), hi1 = __byte_perm(y0, y1, 0x7362);
mma16816(oacc[half * 4 + 0], pa, fp8x2_to_h2(lo0), fp8x2_to_h2(lo1));
mma16816(oacc[half * 4 + 1], pa, fp8x2_to_h2(lo0 >> 16), fp8x2_to_h2(lo1 >> 16));
mma16816(oacc[half * 4 + 2], pa, fp8x2_to_h2(hi0), fp8x2_to_h2(hi1));
mma16816(oacc[half * 4 + 3], pa, fp8x2_to_h2(hi0 >> 16), fp8x2_to_h2(hi1 >> 16));
}
}
#pragma unroll
for (int o = 1; o <= 2; o <<= 1) {
l0 += __shfl_xor_sync(0xffffffff, l0, o);
l1 += __shfl_xor_sync(0xffffffff, l1, o);
}
#pragma unroll
for (int j = 0; j < 8; j++) {
part_o[warp][g][16 * c + j] = oacc[j][0];
part_o[warp][g][16 * c + 8 + j] = oacc[j][1];
part_o[warp][g + 8][16 * c + j] = oacc[j][2];
part_o[warp][g + 8][16 * c + 8 + j] = oacc[j][3];
}
if (c == 0) {
part_m[warp][g] = m0; part_m[warp][g + 8] = m1;
part_l[warp][g] = l0; part_l[warp][g + 8] = l1;
}
__syncthreads();
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
if (lo) {
const int r = tid >> 4, d0 = (tid & 15) * 4;
#pragma unroll
for (int pass = 0; pass < TPR; pass++) {
const int row = pass * 8 + r;
float M = -INFINITY;
#pragma unroll
for (int w = 0; w < NW; w++) M = fmaxf(M, part_m[w][row]);
const float Ms = M == -INFINITY ? 0.f : M;
float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
float l = 0.f;
#pragma unroll
for (int w = 0; w < NW; w++) {
const float f = exp2f(part_m[w][row] - Ms);
const float4 v = *reinterpret_cast<const float4*>(&part_o[w][row][d0]);
o.x += f * v.x; o.y += f * v.y; o.z += f * v.z; o.w += f * v.w;
l += f * part_l[w][row];
}
if (MERGE) {
const int dst_rank = row / TPR;
const uint32_t dst = mapa(smem_u32(&recv[rank][row % TPR][0]), dst_rank);
const uint32_t bar = mapa(smem_u32(&mbar), dst_rank);
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(dst + d0 * 4), "f"(o.x), "f"(o.y), "f"(o.z), "f"(o.w), "r"(bar) : "memory");
if (d0 == 0)
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
:: "r"(dst + D * 4), "f"(M), "f"(l), "r"(bar) : "memory");
} else {
float* dst = cluster.map_shared_rank(&recv[rank][row % TPR][0], row / TPR);
*reinterpret_cast<float4*>(dst + d0) = o;
if (d0 == 0) { dst[D] = M; dst[D + 1] = l; }
}
}
}
if (MERGE) {
if (!recv_rank || !mlive) return;
asm volatile(
"{\n.reg .pred p;\nWAIT_%=:\n"
"mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
"@!p bra WAIT_%=;\n}\n" :: "r"(smem_u32(&mbar)) : "memory");
} else {
cluster.sync();
}
if (mlive) {
float mi[CLX];
float M = -INFINITY;
#pragma unroll
for (int q = 0; q < CLX; q++) { mi[q] = recv[q][warp][D]; M = fmaxf(M, mi[q]); }
float o0 = 0.f, o1 = 0.f, lsum = 0.f;
#pragma unroll
for (int q = 0; q < CLX; q++) {
const float f = mi[q] == -INFINITY ? 0.f : exp2f(mi[q] - M);
const float2 v = *reinterpret_cast<const float2*>(&recv[q][warp][2 * lane]);
o0 += f * v.x; o1 += f * v.y; lsum += f * recv[q][warp][D + 1];
}
const float inv = DV ? __fdividef(v_scale, lsum) : v_scale / lsum;
o0 *= inv; o1 *= inv;
float ss = o0 * o0 + o1 * o1;
#pragma unroll
for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
const float rn = rsqrtf(ss / D + 1e-5f);
if (GD) {
*reinterpret_cast<float2*>(reinterpret_cast<float*>(out) + mt * hq * D + (h * G + (mr & 7)) * D + 2 * lane) =
make_float2(o0 * rn, o1 * rn);
return;
}
const float g0 = DV ? __fdividef(1.f, 1.f + __expf(-__bfloat162float(gate.x))) : 1.f / (1.f + __expf(-__bfloat162float(gate.x)));
const float g1 = DV ? __fdividef(1.f, 1.f + __expf(-__bfloat162float(gate.y))) : 1.f / (1.f + __expf(-__bfloat162float(gate.y)));
*reinterpret_cast<__nv_bfloat162*>(out + mt * hq * D + (h * G + (mr & 7)) * D + 2 * lane) =
__floats2bfloat162_rn(o0 * rn * g0, o1 * rn * g1);
}
}
template <typename... KArgs, typename... Args>
static inline void launch_cl(void (*k)(KArgs...), int cl, dim3 grid, dim3 block, cudaStream_t st, Args... args) {
if (cl > 8) C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
cudaLaunchConfig_t cfg = {};
cfg.gridDim = grid;
cfg.blockDim = block;
cfg.dynamicSmemBytes = 0;
cfg.stream = st;
cudaLaunchAttribute attr[2];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
attr[1].id = cudaLaunchAttributeClusterDimension;
attr[1].val.clusterDim.x = cl;
attr[1].val.clusterDim.y = 1;
attr[1].val.clusterDim.z = 1;
cfg.attrs = attr;
cfg.numAttrs = 2;
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, static_cast<KArgs>(args)...));
}
}
torch::Tensor sliding_attention(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc,
torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache,
torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor cos_sin, int64_t B,
int64_t L, int64_t hq, int64_t hkv, int64_t page, int64_t window, double qk_factor,
double sm_scale, int64_t use_rope, int64_t steps, int64_t sel) {
const bool gd = sel & 256;
sel &= 255;
auto out = torch::empty({B, L, hq * a58::D}, gd ? qkv.options().dtype(torch::kFloat32) : qkv.options());
const int tpr = L == 1 ? 1 : 2;
auto stream = at::cuda::getCurrentCUDAStream();
#define ARGS (const __nv_bfloat16*)qkv.data_ptr(), seq_lens.data_ptr<int>(), cache_loc.data_ptr<int64_t>(), \
page_table.data_ptr<int>(), (uint8_t*)k_cache.data_ptr(), (uint8_t*)v_cache.data_ptr(), k_scale.data_ptr<float>(), \
v_scale.data_ptr<float>(), cos_sin.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), (int)L, (int)hq, (int)hkv, \
(int)page, (int)page_table.size(1), (int)window, (float)qk_factor, (float)sm_scale, (int)use_rope
#define V(CLX, NW, TPR, MAXST, MG) VP(CLX, NW, TPR, MAXST, MG, 0)
#define VP(CLX, NW, TPR, MAXST, MG, P) VPD(CLX, NW, TPR, MAXST, MG, P, P)
#define VPD(CLX, NW, TPR, MAXST, MG, P, DVV) \
if (tpr == TPR && steps <= (int64_t)(CLX) * (NW) * (MAXST)) { \
a58::launch_cl(a58::fused_sliding<CLX, NW, TPR, MAXST, MG, P, DVV>, CLX, dim3(CLX, L / TPR, B * hkv), dim3(NW * 32), \
stream, ARGS); \
return out; }
#define VG(CLX, NW, TPR, MAXST) \
if (tpr == TPR && steps <= (int64_t)(CLX) * (NW) * (MAXST)) { \
a58::launch_cl(a58::fused_sliding<CLX, NW, TPR, MAXST, 1, 1, 1, 2>, CLX, dim3(CLX, L / TPR, B * hkv), \
dim3(NW * 32), stream, ARGS); \
return out; }
if (gd) {
TORCH_CHECK(B == 1 && sel >= 1, "gd: batch 1, sel >= 1 only");
VG(8, 8, 1, 2) VG(8, 8, 2, 3)
TORCH_CHECK(false, "gd: unsupported shape");
}
#undef VG
if (sel >= 1 && B == 1) { VP(8, 8, 1, 2, 1, 1) VP(8, 8, 2, 3, 1, 1) }
if (sel == 4 && L == 1 && B < 24) { VPD(8, 4, 1, 4, 1, 1, 1) }
if (sel == 2) { V(8, 4, 1, 4, 1) V(8, 4, 2, 5, 1) }
V(8, 4, 1, 4, 0) V(8, 4, 2, 5, 0)
#undef V
#undef VP
#undef VPD
#undef ARGS
TORCH_CHECK(false, "unsupported shape");
return out;
}
"""

_SLIDING_CPP = """
torch::Tensor sliding_attention(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc,
                                torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache,
                                torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor cos_sin, int64_t B,
                                int64_t L, int64_t hq, int64_t hkv, int64_t page, int64_t window, double qk_factor,
                                double sm_scale, int64_t use_rope, int64_t steps, int64_t sel);
"""
_sliding_mod = None
V8_A74E = True
if not V8_A74E:
    _SLIDING_SRC = _SLIDING_SRC.replace("{ VP(8, 4, 1, 4, 1, 1) VP(8, 8, 2, 3, 1, 1) }",
                                        "{ V(16, 4, 1, 2, 1) V(8, 8, 2, 3, 1) }")


def _sliding_ext():
    global _sliding_mod
    if _sliding_mod is None:
        _sliding_mod = load_inline(name="muse_fused_sliding_v8a96_nzp_a160m1_a177gd", cpp_sources=_SLIDING_CPP,
                                   cuda_sources=_SLIDING_SRC,
                                   functions=["sliding_attention"],
                                   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _sliding_mod


_sliding_ext()


def _fused_ok(cfg):
    L, w = cfg["q_len"], cfg["window"]
    if not w or cfg["head_dim"] != 64 or cfg["num_q_heads"] != 8 * cfg["num_kv_heads"]:
        return False
    if not (L == 1 or (L % 2 == 0 and L <= 8)):
        return False
    steps = (w + L - 1 + 15) // 16
    return (steps + 31) // 32 <= (4 if L == 1 else 5)


V8_P3_PRE = True
SLIDING_SEL = 4 if V8_P3_PRE else 1


def _attention_fused_sliding(qkv, data, cfg, cos_sin, gd=False):
    """qkv [T, 2304] -> rmsnorm(attention) * sigmoid(gate), [T, 1024] BF16; writes the new cache rows."""
    L = cfg["q_len"]
    steps = (cfg["window"] + L - 1 + 15) // 16
    out = _sliding_ext().sliding_attention(
        qkv, data["seq_lens"], data["cache_loc"], data["page_table"], data["k_cache"], data["v_cache"],
        data["k_scale"], data["v_scale"], cos_sin, cfg["batch"], L, cfg["num_q_heads"], cfg["num_kv_heads"],
        cfg["page_size"], cfg["window"], cfg["qk_scale_factor"], cfg["sm_scale"], 1 if cfg["rope_theta"] else 0,
        steps, SLIDING_SEL | (256 if gd else 0))
    return out.view(cfg["tokens"], -1)


_SLD_SRC = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
namespace {
constexpr int D = 64, HQ = 16, HKV = 2, OS = D + 4, ROWB = HKV * D, QKVW = (2 * HQ + 2 * HKV) * D;
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ float4 ldp_f4(const float* p) {
float4 r;
asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p) : "memory");
return r;
}
__device__ __forceinline__ float2 ldp_f2(const float* p) {
float2 r;
asm volatile("ld.global.v2.f32 {%0,%1}, [%2];" : "=f"(r.x), "=f"(r.y) : "l"(p) : "memory");
return r;
}
__device__ __forceinline__ int64_t ldp_s64(const int64_t* p) {
int64_t r;
asm volatile("ld.global.s64 %0, [%1];" : "=l"(r) : "l"(p) : "memory");
return r;
}
__device__ __forceinline__ void cp_async16(uint32_t s, const void* g, int n) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(g), "r"(n) : "memory");
}
__device__ __forceinline__ uint32_t fp8x2_to_h2(uint32_t x) {
__half2_raw r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(x & 0xffff), __NV_E4M3);
return (uint32_t)r.x | ((uint32_t)r.y << 16);
}
__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
__half2 h = __floats2half2_rn(a, b);
return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint8_t to_e4m3(float x) {
return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ int swz(int r, int ch) { return r * ROWB + ((ch ^ (r & 7)) << 4); }
template <int NT, int KPC>
struct Smem {
static constexpr int W = NT / 32, WH = W / 2;
struct Part { float o[W][8][OS]; float m[W][8]; float l[W][8]; };
union {
struct { uint8_t ks[KPC * ROWB]; uint8_t vs[KPC * ROWB]; };
Part part;
};
__half qs[HQ][D];
float recv[HQ][OS];
uint64_t bar;
};
static_assert(sizeof(Smem<128, 128>::Part) <= 2 * 128 * ROWB, "partials fit in the K/V tiles");
template <int NT, int KPC, int CL, int MINB, bool TL, int FR, int MG>
__global__ void __launch_bounds__(NT, MINB) sliding_decode(
const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens, const int64_t* __restrict__ cache_loc,
const int* __restrict__ page_table, uint8_t* k_cache, uint8_t* v_cache, const float* __restrict__ k_scale_p,
const float* __restrict__ v_scale_p, const float* __restrict__ cos_sin, __nv_bfloat16* __restrict__ out,
int page, int max_pages, int window, float qk_factor, float sm_scale, int use_rope) {
constexpr bool F3 = FR == 3 || FR == 4;
using S = Smem<NT, KPC>;
constexpr int W = S::W, WH = S::WH, KW = KPC / WH, NS = KW / 16;
constexpr int RPP = NT / 8, NP = KPC / RPP;
static_assert(NS >= 1 && NP >= 1 && KW % 16 == 0, "shape");
extern __shared__ __align__(128) uint8_t smem_raw[];
S& sm = *reinterpret_cast<S*>(smem_raw);
cg::cluster_group cluster = cg::this_cluster();
if (MG == 1 && threadIdx.x == 0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(smem_u32(&sm.bar)) : "memory");
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
:: "r"(smem_u32(&sm.bar)), "r"(HQ * (D + 2) * 4) : "memory");
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
const int rank = blockIdx.x, b = blockIdx.y;
constexpr int RPR = HQ / CL;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int g = lane >> 2, c = lane & 3;
const int p0 = seq_lens[b];
const int end = p0 + 1;
const int start = window ? max(0, end - window) : 0;
const int kbase = end - (CL - rank) * KPC;
constexpr int GT = FR == 2 ? NT / 2 : NT, GRPP = GT / 8, GNP = KPC / GRPP;
const bool gw = FR == 2 ? tid >= NT - GT : true;
const int gtid = FR == 2 ? tid - (NT - GT) : tid;
if (FR == 1) pdl_wait();
uint4 fq = make_uint4(0, 0, 0, 0);
float4 fc = make_float4(0.f, 0.f, 0.f, 0.f), fs = fc;
if (FR == 1 && tid < 128) {
const int qr = tid >> 3, qd0 = (tid & 7) * 8;
fq = *reinterpret_cast<const uint4*>(qkv + (size_t)b * QKVW + qr * D + qd0);
if (use_rope) {
const float* cq = cos_sin + (size_t)p0 * D + (qd0 >> 1);
fc = *reinterpret_cast<const float4*>(cq); fs = *reinterpret_cast<const float4*>(cq + D / 2);
}
}
float4 pc = make_float4(0.f, 0.f, 0.f, 0.f), ps = pc;
float2 pkc = make_float2(0.f, 0.f), pks = pkc;
int64_t prow_new = 0;
if (F3) {
if (use_rope && tid < 128) {
const float* cq = cos_sin + (size_t)p0 * D + ((tid & 7) * 4);
pc = ldp_f4(cq); ps = ldp_f4(cq + D / 2);
}
if (rank == CL - 1 && warp < 2) {
if (use_rope && warp == 0) {
const float* ck = cos_sin + (size_t)p0 * D + ((lane & 15) * 2);
pkc = ldp_f2(ck); pks = ldp_f2(ck + D / 2);
}
prow_new = ldp_s64(cache_loc + b);
}
}
if (gw) {
constexpr int RPP = GRPP, NP = GNP;
const int r0 = gtid >> 3, ch = gtid & 7;
const int* pt = page_table + (size_t)b * max_pages;
const int hi = max(p0 - 1, 0);
int prow[NP];
#pragma unroll
for (int i = 0; i < NP; i++) {
const int kp = min(max(kbase + i * RPP + r0, start), hi);
prow[i] = pt[kp / page] * page + kp % page;
}
const uint32_t ksb = smem_u32(sm.ks), vsb = smem_u32(sm.vs);
#pragma unroll
for (int i = 0; i < NP; i++) {
const int sr = i * RPP + r0, kp = kbase + sr;
if (kp != p0) {
const int n = (kp >= start && kp < p0) ? 16 : 0;
const int64_t off = (int64_t)prow[i] * ROWB + ch * 16;
cp_async16(ksb + swz(sr, ch), k_cache + off, n);
cp_async16(vsb + swz(sr, ch), v_cache + off, n);
}
}
asm volatile("cp.async.commit_group;\n" ::: "memory");
}
const float k_scale = *k_scale_p, v_scale = *v_scale_p;
if (FR != 1) pdl_wait();
if (!TL) pdl_trigger();
const __nv_bfloat16* qrow = qkv + (size_t)b * QKVW;
uint2 nkv = make_uint2(0u, 0u);
if (FR == 4 && rank == CL - 1 && warp < 2) {
const __nv_bfloat16* p = qrow + (HQ + warp * HKV + (lane >> 4)) * D + (lane & 15) * 4;
asm volatile("ld.global.v2.u32 {%0,%1}, [%2];" : "=r"(nkv.x), "=r"(nkv.y) : "l"(p) : "memory");
}
if (FR != 9) {
if (FR == 2 && tid < 64) {
const int qr = tid >> 2, qd0 = (tid & 3) * 16;
const uint4 qin0 = *reinterpret_cast<const uint4*>(qrow + qr * D + qd0);
const uint4 qin1 = *reinterpret_cast<const uint4*>(qrow + qr * D + qd0 + 8);
float4 c4[2], s4[2];
if (use_rope) {
const float* cq = cos_sin + (size_t)p0 * D + (qd0 >> 1);
c4[0] = *reinterpret_cast<const float4*>(cq); c4[1] = *reinterpret_cast<const float4*>(cq + 4);
s4[0] = *reinterpret_cast<const float4*>(cq + D / 2); s4[1] = *reinterpret_cast<const float4*>(cq + D / 2 + 4);
}
const __nv_bfloat16* qb0 = reinterpret_cast<const __nv_bfloat16*>(&qin0);
const __nv_bfloat16* qb1 = reinterpret_cast<const __nv_bfloat16*>(&qin1);
float x[16];
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; e++) { x[e] = __bfloat162float(qb0[e]); x[e + 8] = __bfloat162float(qb1[e]); }
#pragma unroll
for (int e = 0; e < 16; e++) ss += x[e] * x[e];
#pragma unroll
for (int o = 2; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
const float rr = rsqrtf(ss / D + 1e-5f) * qk_factor;
#pragma unroll
for (int e = 0; e < 16; e++) x[e] *= rr;
if (use_rope) {
const float cs[8] = {c4[0].x, c4[0].y, c4[0].z, c4[0].w, c4[1].x, c4[1].y, c4[1].z, c4[1].w};
const float sn[8] = {s4[0].x, s4[0].y, s4[0].z, s4[0].w, s4[1].x, s4[1].y, s4[1].z, s4[1].w};
#pragma unroll
for (int e = 0; e < 8; e++) {
const float a = x[2 * e], d = x[2 * e + 1];
x[2 * e] = a * cs[e] - d * sn[e];
x[2 * e + 1] = a * sn[e] + d * cs[e];
}
}
uint4 hv;
hv.x = pack_h2(x[0], x[1]); hv.y = pack_h2(x[2], x[3]); hv.z = pack_h2(x[4], x[5]); hv.w = pack_h2(x[6], x[7]);
*reinterpret_cast<uint4*>(&sm.qs[qr][qd0]) = hv;
hv.x = pack_h2(x[8], x[9]); hv.y = pack_h2(x[10], x[11]); hv.z = pack_h2(x[12], x[13]); hv.w = pack_h2(x[14], x[15]);
*reinterpret_cast<uint4*>(&sm.qs[qr][qd0 + 8]) = hv;
}
if (FR != 2 && tid < 128) {
const int qr = tid >> 3, qd0 = (tid & 7) * 8;
const uint4 qin = FR == 1 ? fq : *reinterpret_cast<const uint4*>(qrow + qr * D + qd0);
const __nv_bfloat16* qb = reinterpret_cast<const __nv_bfloat16*>(&qin);
float x[8];
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; e++) { x[e] = __bfloat162float(qb[e]); ss += x[e] * x[e]; }
#pragma unroll
for (int o = 4; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
const float rr = rsqrtf(ss / D + 1e-5f) * qk_factor;
#pragma unroll
for (int e = 0; e < 8; e++) x[e] *= rr;
if (use_rope) {
const float* cq = cos_sin + (size_t)p0 * D + (qd0 >> 1);
const float4 c4 = FR == 1 ? fc : F3 ? pc : *reinterpret_cast<const float4*>(cq);
const float4 s4 = FR == 1 ? fs : F3 ? ps : *reinterpret_cast<const float4*>(cq + D / 2);
const float cs[4] = {c4.x, c4.y, c4.z, c4.w}, sn[4] = {s4.x, s4.y, s4.z, s4.w};
#pragma unroll
for (int e = 0; e < 4; e++) {
const float a = x[2 * e], d = x[2 * e + 1];
x[2 * e] = a * cs[e] - d * sn[e];
x[2 * e + 1] = a * sn[e] + d * cs[e];
}
}
uint4 hv;
hv.x = pack_h2(x[0], x[1]); hv.y = pack_h2(x[2], x[3]); hv.z = pack_h2(x[4], x[5]); hv.w = pack_h2(x[6], x[7]);
*reinterpret_cast<uint4*>(&sm.qs[qr][qd0]) = hv;
}
if (rank == CL - 1 && warp < 2) {
const int hh = lane >> 4, dd = (lane & 15) * 4;
const uint2 in = FR == 4 ? nkv : *reinterpret_cast<const uint2*>(qrow + (HQ + warp * HKV + hh) * D + dd);
const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&in);
float x[4];
#pragma unroll
for (int e = 0; e < 4; e++) x[e] = __bfloat162float(xb[e]);
uint32_t wv = 0;
if (warp == 0) {
float ss = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
#pragma unroll
for (int o = 8; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
const float r = rsqrtf(ss / D + 1e-5f);
#pragma unroll
for (int e = 0; e < 4; e++) x[e] *= r;
if (use_rope) {
const float* ck = cos_sin + (size_t)p0 * D + (dd >> 1);
const float2 a = F3 ? pkc : *reinterpret_cast<const float2*>(ck);
const float2 s = F3 ? pks : *reinterpret_cast<const float2*>(ck + D / 2);
const float cs[2] = {a.x, a.y}, sn[2] = {s.x, s.y};
#pragma unroll
for (int e = 0; e < 2; e++) {
const float u = x[2 * e], v = x[2 * e + 1];
x[2 * e] = u * cs[e] - v * sn[e];
x[2 * e + 1] = u * sn[e] + v * cs[e];
}
}
#pragma unroll
for (int e = 0; e < 4; e++) wv |= (uint32_t)to_e4m3(x[e] / k_scale) << (8 * e);
} else {
#pragma unroll
for (int e = 0; e < 4; e++) wv |= (uint32_t)to_e4m3(x[e] / v_scale) << (8 * e);
}
const int byte = hh * D + dd;
uint8_t* dst = (warp == 0 ? sm.ks : sm.vs) + swz(KPC - 1, byte >> 4) + (byte & 15);
*reinterpret_cast<uint32_t*>(dst) = wv;
const int64_t row = F3 ? prow_new : cache_loc[b];
*reinterpret_cast<uint32_t*>((warp == 0 ? k_cache : v_cache) + row * ROWB + byte) = wv;
}
}
if (FR == 2 && gw) pdl_wait();
asm volatile("cp.async.wait_all;\n" ::: "memory");
__syncthreads();
const int hh = warp / WH, sub = warp % WH;
uint32_t qa[4][4];
#pragma unroll
for (int s = 0; s < 4; s++) {
const int d = 16 * c + 4 * s;
qa[s][0] = *reinterpret_cast<const uint32_t*>(&sm.qs[hh * 8 + g][d]);
qa[s][2] = *reinterpret_cast<const uint32_t*>(&sm.qs[hh * 8 + g][d + 2]);
qa[s][1] = 0u; qa[s][3] = 0u;
}
const float scale = sm_scale * k_scale * 1.4426950408889634f;
const int l0k = sub * KW;
float sc[NS][2][2];
float m0 = -INFINITY;
#pragma unroll
for (int i = 0; i < NS; i++) {
#pragma unroll
for (int t = 0; t < 2; t++) {
const int r = l0k + i * 16 + t * 8 + g;
const uint4 kv = *reinterpret_cast<const uint4*>(sm.ks + swz(r, hh * 4 + c));
const uint32_t w[4] = {kv.x, kv.y, kv.z, kv.w};
float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int s = 0; s < 4; s++) mma16816(acc, qa[s], fp8x2_to_h2(w[s]), fp8x2_to_h2(w[s] >> 16));
#pragma unroll
for (int e = 0; e < 2; e++) {
const int kp = kbase + l0k + i * 16 + t * 8 + 2 * c + e;
sc[i][t][e] = kp >= start ? acc[e] * scale : -INFINITY;
}
m0 = fmaxf(m0, fmaxf(sc[i][t][0], sc[i][t][1]));
}
}
#pragma unroll
for (int o = 1; o <= 2; o <<= 1) m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, o));
const float ms0 = m0 == -INFINITY ? 0.f : m0;
float l0 = 0.f;
float oacc[8][4];
#pragma unroll
for (int j = 0; j < 8; j++)
#pragma unroll
for (int e = 0; e < 4; e++) oacc[j][e] = 0.f;
#pragma unroll
for (int i = 0; i < NS; i++) {
float p[2][2];
#pragma unroll
for (int t = 0; t < 2; t++)
#pragma unroll
for (int e = 0; e < 2; e++) p[t][e] = exp2f(sc[i][t][e] - ms0);
l0 += p[0][0] + p[0][1] + p[1][0] + p[1][1];
const uint32_t pa[4] = {pack_h2(p[0][0], p[0][1]), 0u, pack_h2(p[1][0], p[1][1]), 0u};
uint2 vr[4];
#pragma unroll
for (int t = 0; t < 4; t++) {
const int r = l0k + i * 16 + 2 * c + (t & 1) + (t >> 1) * 8;
vr[t] = *reinterpret_cast<const uint2*>(sm.vs + swz(r, hh * 4 + (g >> 1)) + (g & 1) * 8);
}
#pragma unroll
for (int half = 0; half < 2; half++) {
const uint32_t x0 = half ? vr[0].y : vr[0].x, x1 = half ? vr[1].y : vr[1].x;
const uint32_t y0 = half ? vr[2].y : vr[2].x, y1 = half ? vr[3].y : vr[3].x;
const uint32_t lo0 = __byte_perm(x0, x1, 0x5140), hi0 = __byte_perm(x0, x1, 0x7362);
const uint32_t lo1 = __byte_perm(y0, y1, 0x5140), hi1 = __byte_perm(y0, y1, 0x7362);
mma16816(oacc[half * 4 + 0], pa, fp8x2_to_h2(lo0), fp8x2_to_h2(lo1));
mma16816(oacc[half * 4 + 1], pa, fp8x2_to_h2(lo0 >> 16), fp8x2_to_h2(lo1 >> 16));
mma16816(oacc[half * 4 + 2], pa, fp8x2_to_h2(hi0), fp8x2_to_h2(hi1));
mma16816(oacc[half * 4 + 3], pa, fp8x2_to_h2(hi0 >> 16), fp8x2_to_h2(hi1 >> 16));
}
}
#pragma unroll
for (int o = 1; o <= 2; o <<= 1) l0 += __shfl_xor_sync(0xffffffff, l0, o);
__syncthreads();
#pragma unroll
for (int j = 0; j < 8; j++) {
sm.part.o[warp][g][16 * c + j] = oacc[j][0];
sm.part.o[warp][g][16 * c + 8 + j] = oacc[j][1];
}
if (c == 0) { sm.part.m[warp][g] = m0; sm.part.l[warp][g] = l0; }
const int fr = rank * RPR + warp;
const bool fl = warp < RPR;
__nv_bfloat162 gate;
if (fl) gate = *reinterpret_cast<const __nv_bfloat162*>(qrow + (HQ + 2 * HKV) * D + fr * D + 2 * lane);
__syncthreads();
{
constexpr int TPRW = NT / HQ, DPT = D / TPRW;
const int row = tid / TPRW, d0 = (tid % TPRW) * DPT;
const int rh = row >> 3, rg = row & 7;
float M = -INFINITY;
#pragma unroll
for (int j = 0; j < WH; j++) M = fmaxf(M, sm.part.m[rh * WH + j][rg]);
const float Ms = M == -INFINITY ? 0.f : M;
float o[DPT];
#pragma unroll
for (int e = 0; e < DPT; e++) o[e] = 0.f;
float l = 0.f;
#pragma unroll
for (int j = 0; j < WH; j++) {
const int w = rh * WH + j;
const float f = exp2f(sm.part.m[w][rg] - Ms);
#pragma unroll
for (int e = 0; e < DPT; e += 4) {
const float4 v = *reinterpret_cast<const float4*>(&sm.part.o[w][rg][d0 + e]);
o[e] += f * v.x; o[e + 1] += f * v.y; o[e + 2] += f * v.z; o[e + 3] += f * v.w;
}
l += f * sm.part.l[w][rg];
}
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
if (MG == 0) {
float* dst = cluster.map_shared_rank(&sm.recv[rank * RPR + row % RPR][0], row / RPR);
#pragma unroll
for (int e = 0; e < DPT; e += 4)
*reinterpret_cast<float4*>(dst + d0 + e) = make_float4(o[e], o[e + 1], o[e + 2], o[e + 3]);
if (d0 == 0) { dst[D] = M; dst[D + 1] = l; }
} else {
const uint32_t dr = row / RPR;
uint32_t ra, rb;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(ra) : "r"(smem_u32(&sm.recv[rank * RPR + row % RPR][0])), "r"(dr));
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rb) : "r"(smem_u32(&sm.bar)), "r"(dr));
#pragma unroll
for (int e = 0; e < DPT; e += 4)
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
:: "r"(ra + 4 * (d0 + e)), "f"(o[e]), "f"(o[e + 1]), "f"(o[e + 2]), "f"(o[e + 3]), "r"(rb) : "memory");
if (d0 == 0)
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
:: "r"(ra + 4 * D), "f"(M), "f"(l), "r"(rb) : "memory");
}
}
if (MG == 0) cluster.sync();
else if (fl) {
const uint32_t ba = smem_u32(&sm.bar);
asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n@!p bra WAIT_%=;\n}\n"
:: "r"(ba) : "memory");
}
if (fl) {
float M = -INFINITY;
#pragma unroll
for (int q = 0; q < CL; q++) M = fmaxf(M, sm.recv[q * RPR + warp][D]);
float o0 = 0.f, o1 = 0.f, lsum = 0.f;
#pragma unroll
for (int q = 0; q < CL; q++) {
const float* rv = sm.recv[q * RPR + warp];
const float mi = rv[D];
const float f = mi == -INFINITY ? 0.f : exp2f(mi - M);
const float2 v = *reinterpret_cast<const float2*>(rv + 2 * lane);
o0 += f * v.x; o1 += f * v.y; lsum += f * rv[D + 1];
}
const float inv = v_scale / lsum;
o0 *= inv; o1 *= inv;
float ss = o0 * o0 + o1 * o1;
#pragma unroll
for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
const float rn = rsqrtf(ss / D + 1e-5f);
const float g0 = 1.f / (1.f + __expf(-__bfloat162float(gate.x)));
const float g1 = 1.f / (1.f + __expf(-__bfloat162float(gate.y)));
*reinterpret_cast<__nv_bfloat162*>(out + (size_t)b * HQ * D + fr * D + 2 * lane) =
__floats2bfloat162_rn(o0 * rn * g0, o1 * rn * g1);
}
if (TL) pdl_trigger();
}
template <int NT, int KPC, int CL, int MINB, bool TL, int FR = 0, int MG = 0, bool LB = false>
void launch(int B, cudaStream_t st, const __nv_bfloat16* qkv, const int* seq, const int64_t* loc,
const int* pt, uint8_t* kc, uint8_t* vc, const float* ks, const float* vs, const float* cs,
__nv_bfloat16* out, int page, int max_pages, int window, float qk_factor, float sm_scale, int rope) {
auto k = sliding_decode<NT, KPC, CL, MINB, TL, FR, MG>;
const int smem = (int)sizeof(Smem<NT, KPC>);
static bool init = false;
if (!init) {
C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
if (CL > 8) C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
init = true;
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(CL, B);
cfg.blockDim = dim3(NT);
cfg.dynamicSmemBytes = smem;
cfg.stream = st;
cudaLaunchAttribute attr[3];
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = CL; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[1].val.programmaticStreamSerializationAllowed = 1;
attr[2].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
attr[2].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicyLoadBalancing;
cfg.attrs = attr;
cfg.numAttrs = LB ? 3 : 2;
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, qkv, seq, loc, pt, kc, vc, ks, vs, cs, out, page, max_pages, window,
qk_factor, sm_scale, rope));
}
}
torch::Tensor sliding_decode_attention(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc,
torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache,
torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor cos_sin, int64_t B,
int64_t page, int64_t window, double qk_factor, double sm_scale,
int64_t use_rope, int64_t variant) {
auto out = torch::empty({B, HQ * D}, qkv.options());
TORCH_CHECK(window > 0 && window <= 2048, "window");
#define SLD_ARGS (int)B, at::cuda::getCurrentCUDAStream(), (const __nv_bfloat16*)qkv.data_ptr(), \
seq_lens.data_ptr<int>(), cache_loc.data_ptr<int64_t>(), page_table.data_ptr<int>(), \
(uint8_t*)k_cache.data_ptr(), (uint8_t*)v_cache.data_ptr(), k_scale.data_ptr<float>(), \
v_scale.data_ptr<float>(), cos_sin.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), (int)page, \
(int)page_table.size(1), (int)window, (float)qk_factor, (float)sm_scale, (int)use_rope
switch (variant) {
case 0: launch<128, 128, 16, 5, false>(SLD_ARGS); break;
case 2: launch<128, 256, 8, 3, false>(SLD_ARGS); break;
case 3: launch<128, 128, 16, 5, true>(SLD_ARGS); break;
case 4: launch<128, 256, 8, 3, true>(SLD_ARGS); break;
case 1021: launch<128, 128, 16, 5, true, 2, 1>(SLD_ARGS); break;
case 5: launch<128, 128, 16, 5, true, 3>(SLD_ARGS); break;
case 6: launch<128, 128, 16, 5, true, 4>(SLD_ARGS); break;
case 7: launch<128, 128, 16, 5, false, 4>(SLD_ARGS); break;
case 7001: launch<128, 128, 16, 5, false, 4, 0, true>(SLD_ARGS); break;
default: TORCH_CHECK(false, "variant");
}
#undef SLD_ARGS
return out;
}
"""

_SLD_CPP = """
torch::Tensor sliding_decode_attention(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc,
                                      torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache,
                                      torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor cos_sin, int64_t B,
                                      int64_t page, int64_t window, double qk_factor, double sm_scale,
                                      int64_t use_rope, int64_t variant);
"""
_sld_mod = None


def _sld_ext():
   global _sld_mod
   if _sld_mod is None:
       _sld_mod = load_inline(name="okc_a69_sld_b1_a167f4_a174t_a213lb", cpp_sources=_SLD_CPP, cuda_sources=_SLD_SRC,
                              functions=["sliding_decode_attention"],
                              extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
   return _sld_mod


_sld_ext()

SLD_MIN_BATCH = 24
SLD_BIG_BATCH = 24
# stack v8 piece: okc-p3 a69 sld3 FR2+MG1 (variant 1021; a71-s161 scratch/c_both.py on 89.169.108.166): q front on
# warps 0-1 under the gather, st.async push merge on an mbarrier; kbench d32S -0.9 us (F139), in-layer d32S
# 0.998-1.002x (F148). Off: variant 3.
V8_P3_SLD = False
SLD_SMALL_VARIANT = 1021 if V8_P3_SLD else 6
SLD_BIG_VARIANT = 1021 if V8_P3_SLD else 7001


def _sld_ok(cfg):
   return (cfg["q_len"] == 1 and cfg["batch"] >= SLD_MIN_BATCH and 0 < cfg["window"] <= 2048
           and cfg["head_dim"] == 64 and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2)


def _attention_sliding_decode(qkv, data, cfg, cos_sin):
   """qkv [B, 2304] -> rmsnorm(attention) * sigmoid(gate), [B, 1024] BF16; writes the new cache rows."""
   return _sld_ext().sliding_decode_attention(
       qkv, data["seq_lens"], data["cache_loc"], data["page_table"], data["k_cache"], data["v_cache"],
       data["k_scale"], data["v_scale"], cos_sin, cfg["batch"], cfg["page_size"], cfg["window"],
       cfg["qk_scale_factor"], cfg["sm_scale"], 1 if cfg["rope_theta"] else 0,
       SLD_SMALL_VARIANT if cfg["batch"] < SLD_BIG_BATCH else SLD_BIG_VARIANT)


@triton.jit
def _qk_norm_store_kernel(
    QKV, Q_OUT, POS, COS_SIN, K_CACHE, V_CACHE, CACHE_LOC, K_SCALE, V_SCALE,
    eps, stride_qkv, n_rows,
    NUM_Q_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr,
    HAS_ROPE: tl.constexpr, HAS_SCALE: tl.constexpr,
    PAGE_TABLE, stride_pt, CACHE_SEQLENS, CHUNK_PT, CHUNK_LENS, HEAD_ROWS, n_main, CHUNKED: tl.constexpr,
    SPLITS: tl.constexpr, CHUNK: tl.constexpr, WINDOW: tl.constexpr, QLEN: tl.constexpr, CHUNK_BLOCK: tl.constexpr,
    HEAD_KEYS: tl.constexpr, GOUT=None, SL=0, NSL: tl.constexpr = 0, GROWS: tl.constexpr = 1,
):
    """SGLang's FusedQKNorm with kv_store (one launch: per-head RMSNorm of q and k, interleaved RoPE, the FP8
    k/v cache write and the FP8 q), with two changes: slot 0 is a live row (no padding skip), and the cache
    scales are applied in the kernel. One (token, head) row per lane; q, k and v heads are adjacent in qkv."""
    HEADS: tl.constexpr = NUM_Q_HEADS + 2 * NUM_KV_HEADS + (NUM_Q_HEADS if (NSL > 0 and GROWS) else 0)
    if CHUNKED:
        if tl.program_id(0) >= n_main:
            _chunk_rows(tl.program_id(0) - n_main, PAGE_TABLE, stride_pt, CACHE_SEQLENS, CHUNK_PT, CHUNK_LENS,
                        HEAD_ROWS, SPLITS, CHUNK, WINDOW, QLEN, CHUNK_BLOCK, HEAD_KEYS)
            return
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < n_rows
    cols = tl.arange(0, D)
    mask = row_mask[:, None]
    token = rows // HEADS
    head = rows % HEADS
    is_q = head < NUM_Q_HEADS
    is_k = (head >= NUM_Q_HEADS) & (head < NUM_Q_HEADS + NUM_KV_HEADS)
    is_v = (head >= NUM_Q_HEADS + NUM_KV_HEADS) & (head < NUM_Q_HEADS + 2 * NUM_KV_HEADS)

    src = token * stride_qkv + head * D
    if NSL > 0:
        raw = _slice_sum(QKV + src[:, None] + cols[None, :], SL, NSL, mask)
        if GROWS:
            tl.store(GOUT + src[:, None] + cols[None, :], raw.to(tl.bfloat16),
                     mask=mask & (head >= NUM_Q_HEADS + 2 * NUM_KV_HEADS)[:, None])
    else:
        raw = tl.load(QKV + src[:, None] + cols[None, :], mask=mask, other=0.0)
    x = raw.to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / D + eps)
    x = x * rstd[:, None]
    if HAS_ROPE:
        x = x.to(tl.bfloat16).to(tl.float32)
        if NSL > 0:
            xp = _slice_sum(QKV + src[:, None] + (cols ^ 1)[None, :], SL, NSL, mask)
        else:
            xp = tl.load(QKV + src[:, None] + (cols ^ 1)[None, :], mask=mask, other=0.0).to(tl.float32)
        xp = (xp * rstd[:, None]).to(tl.bfloat16).to(tl.float32)
        pos = tl.load(POS + token, mask=row_mask, other=0).to(tl.int64)
        cs = COS_SIN + pos[:, None] * D + (cols // 2)[None, :]
        cos = tl.load(cs, mask=mask, other=1.0)
        sin = tl.load(cs + D // 2, mask=mask, other=0.0)
        x = tl.where((cols % 2 == 0)[None, :], x * cos - xp * sin, xp * sin + x * cos)
    x = tl.where(is_v[:, None], raw.to(tl.float32), x.to(tl.bfloat16).to(tl.float32))
    if HAS_SCALE:
        inv_k = 1.0 / tl.load(K_SCALE)
        inv_v = 1.0 / tl.load(V_SCALE)
        kx = tl.where(is_v[:, None], x * inv_v, x * inv_k)
        x = tl.where(is_q[:, None], x, kx.to(tl.bfloat16).to(tl.float32))
    x = tl.minimum(tl.maximum(x, -448.0), 448.0).to(tl.float8e4nv)
    loc = tl.load(CACHE_LOC + token, mask=row_mask, other=0).to(tl.int64)
    kv_head = tl.where(is_v, head - NUM_Q_HEADS - NUM_KV_HEADS, head - NUM_Q_HEADS)
    kv_dst = loc * (NUM_KV_HEADS * D) + kv_head * D
    tl.store(K_CACHE + kv_dst[:, None] + cols[None, :], x, mask=mask & is_k[:, None])
    tl.store(V_CACHE + kv_dst[:, None] + cols[None, :], x, mask=mask & is_v[:, None])
    entry = (token // QLEN) * SPLITS
    for c in tl.static_range(SPLITS):
        q_dst = tl.where(is_q, (((entry + c) * QLEN + token % QLEN) * NUM_Q_HEADS + head) * D, 0)
        tl.store(Q_OUT + q_dst[:, None] + cols[None, :], x, mask=mask & is_q[:, None])


@triton.jit
def _chunk_rows(idx, PAGE_TABLE, stride_pt, CACHE_SEQLENS, CHUNK_PT, CHUNK_LENS, HEAD_ROWS,
                SPLITS: tl.constexpr, CHUNK: tl.constexpr, WINDOW: tl.constexpr, QLEN: tl.constexpr,
                BLOCK: tl.constexpr, HEAD_KEYS: tl.constexpr):
    """Page-table row and length of chunk c of request b's shared keys (page size 1: one row per token). Every token
    of a block attends [n_keys - WINDOW, n_keys - QLEN] with n_keys = cache_seqlens (the last token's keys); that
    range is cut into SPLITS chunks of CHUNK. The rest of each token's keys (the block's own after the first, and
    on sliding layers those of the HEAD_KEYS >= QLEN - 1 positions just before the shared range) are the merge's;
    chunk 0 also writes the rows of those HEAD_KEYS positions (the first row where there is none). An empty chunk gets one real key so
    FA3 has work, and the merge drops it by its length."""
    b = idx // SPLITS
    c = idx % SPLITS
    n_keys = tl.load(CACHE_SEQLENS + b)
    lo = tl.maximum(n_keys - WINDOW, 0)
    start = lo + c * CHUNK
    length = tl.minimum(tl.maximum(n_keys - QLEN + 1 - start, 0), CHUNK)
    n = tl.maximum(length, 1)
    for off in tl.range(0, CHUNK, BLOCK):
        j = off + tl.arange(0, BLOCK)
        src = tl.where(length > 0, start + j, n_keys - 1)
        rows = tl.load(PAGE_TABLE + b.to(tl.int64) * stride_pt + src, mask=j < n)
        tl.store(CHUNK_PT + idx.to(tl.int64) * CHUNK + j, rows, mask=j < n)
    tl.store(CHUNK_LENS + idx, n)
    if HEAD_KEYS > 0:
        if c == 0:
            e = tl.arange(0, HEAD_KEYS)
            pos = lo - HEAD_KEYS + e
            rows = tl.load(PAGE_TABLE + b.to(tl.int64) * stride_pt + tl.maximum(pos, 0))
            tl.store(HEAD_ROWS + b * HEAD_KEYS + e, rows)


@triton.jit
def _merge_norm_gate_kernel(O, LSE, Q, K_CACHE, V_CACHE, HEAD_ROWS, CACHE_LOC, K_SCALE, V_SCALE, sm_scale,
                            QKV, OUT, CACHE_SEQLENS, eps, stride_qkv,
                            NUM_Q_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr, D: tl.constexpr,
                            SPLITS: tl.constexpr, CHUNK: tl.constexpr, WINDOW: tl.constexpr, GATE_OFF: tl.constexpr,
                            QLEN: tl.constexpr, EDGES: tl.constexpr, HEAD_KEYS: tl.constexpr,
                            HEADS: tl.constexpr, HAS_SCALE: tl.constexpr, GSL=0, GNSL: tl.constexpr = 0):
    """Merges a token's SPLITS chunk partials (bf16 o, fp32 lse) for HEADS heads with its edge keys, attended here
    from the FP8 cache and the FP8 q: the block's own keys after the first, up to this token, and on sliding layers
    the window's first keys before the shared range. Then rmsnorm(o) * sigmoid(gate)."""
    t = tl.program_id(0)
    b = t // QLEN
    i = t % QLEN
    heads = tl.program_id(1) * HEADS + tl.arange(0, HEADS)
    chunks = tl.arange(0, SPLITS)
    cols = tl.arange(0, D)
    entry = b * SPLITS + chunks
    lse = tl.load(LSE + (entry[:, None] * NUM_Q_HEADS + heads[None, :]) * QLEN + i)
    o = tl.load(O + (((entry * QLEN + i)[:, None] * NUM_Q_HEADS + heads[None, :]) * D)[:, :, None]
                + cols[None, None, :]).to(tl.float32)
    n_keys = tl.load(CACHE_SEQLENS + b)
    lo = tl.maximum(n_keys - WINDOW, 0)
    live = lo + chunks * CHUNK <= n_keys - QLEN
    lse = tl.where(live[:, None], lse, float("-inf"))
    m = tl.max(lse, axis=0)
    if QLEN > 1:
        q = tl.load(Q + ((b * SPLITS * QLEN + i) * NUM_Q_HEADS + heads[:, None]) * D + cols[None, :]).to(tl.float32)
        kv_head = (heads // (NUM_Q_HEADS // NUM_KV_HEADS))[None, :, None] * D + cols[None, None, :]
        e = tl.arange(0, EDGES)
        own = (e >= 1) & (e <= i)
        row = tl.load(CACHE_LOC + b * QLEN + e, mask=own, other=0)
        kv = row[:, None, None] * (NUM_KV_HEADS * D) + kv_head
        k = tl.load(K_CACHE + kv, mask=own[:, None, None], other=0.0).to(tl.float32)
        v = tl.load(V_CACHE + kv, mask=own[:, None, None], other=0.0).to(tl.float32)
        s = tl.sum(q[None, :, :] * k, axis=2) * sm_scale
        if HAS_SCALE:
            s = s * tl.load(K_SCALE)
        s = tl.where(own[:, None], s, float("-inf"))
        if HEAD_KEYS > 0:
            h = tl.arange(0, HEAD_KEYS)
            seen = lo - HEAD_KEYS + h >= tl.maximum(n_keys - QLEN + i + 1 - WINDOW, 0)
            hrow = tl.load(HEAD_ROWS + b * HEAD_KEYS + h).to(tl.int64)
            hkv = hrow[:, None, None] * (NUM_KV_HEADS * D) + kv_head
            hk = tl.load(K_CACHE + hkv).to(tl.float32)
            hv = tl.load(V_CACHE + hkv).to(tl.float32)
            hs = tl.sum(q[None, :, :] * hk, axis=2) * sm_scale
            if HAS_SCALE:
                hs = hs * tl.load(K_SCALE)
            hs = tl.where(seen[:, None], hs, float("-inf"))
            m = tl.maximum(m, tl.max(hs, axis=0))
        m = tl.maximum(m, tl.max(s, axis=0))
    w = tl.exp(lse - m[None, :])
    acc = tl.sum(o * w[:, :, None], axis=0)
    den = tl.sum(w, axis=0)
    if QLEN > 1:
        p = tl.exp(s - m[None, :])
        vsum = tl.sum(v * p[:, :, None], axis=0)
        den += tl.sum(p, axis=0)
        if HEAD_KEYS > 0:
            hp = tl.exp(hs - m[None, :])
            vsum += tl.sum(hv * hp[:, :, None], axis=0)
            den += tl.sum(hp, axis=0)
        if HAS_SCALE:
            vsum = vsum * tl.load(V_SCALE)
        acc += vsum
    o = acc / den[:, None]
    o = o.to(tl.bfloat16).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(o * o, axis=1) / D + eps)
    if GNSL > 0:
        gp = QKV + t * stride_qkv + GATE_OFF + heads[:, None] * D + cols[None, :]
        g = tl.load(gp)
        for i in tl.static_range(1, GNSL):
            g += tl.load(gp + i * GSL)
        g = g.to(tl.bfloat16).to(tl.float32)
    else:
        g = tl.load(QKV + t * stride_qkv + GATE_OFF + heads[:, None] * D + cols[None, :]).to(tl.float32)
    y = o * rstd[:, None] * tl.sigmoid(g)
    tl.store(OUT + (t * NUM_Q_HEADS + heads[:, None]) * D + cols[None, :], y.to(tl.bfloat16))


_MG8_SRC = r"""#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
__device__ __forceinline__ void fp8x8_to_f32(uint2 raw, float* f) {
const __nv_fp8x2_storage_t* p = reinterpret_cast<const __nv_fp8x2_storage_t*>(&raw);
#pragma unroll
for (int j = 0; j < 4; ++j) {
__half2_raw h = __nv_cvt_fp8x2_to_halfraw2(p[j], __NV_E4M3);
float2 v = __half22float2(*reinterpret_cast<__half2*>(&h));
f[2 * j] = v.x; f[2 * j + 1] = v.y;
}
}
__device__ __forceinline__ void bf16x8_to_f32(uint4 raw, float* f) {
const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
for (int j = 0; j < 4; ++j) { float2 v = __bfloat1622float2(p[j]); f[2 * j] = v.x; f[2 * j + 1] = v.y; }
}
template <int S>
__global__ void __launch_bounds__(128) edge8_kernel(
const uint8_t* __restrict__ Q, const uint8_t* __restrict__ KC, const uint8_t* __restrict__ VC,
const int* __restrict__ HEAD_ROWS, const long* __restrict__ CACHE_LOC, const float* __restrict__ K_SCALE,
const float* __restrict__ V_SCALE, const int* __restrict__ SEQLENS, __nv_bfloat16* __restrict__ OE,
float* __restrict__ LE, float sm_scale, int window, int scaled) {
constexpr int QLEN = 8, HQ = 16, D = 64, NK = 14, HG = 8, TG = 2;
__shared__ __align__(16) float sk[NK][D], sv[NK][D];
__shared__ long srow[NK];
const int b = blockIdx.x, g = blockIdx.y;
const int tid = threadIdx.x;
const int row = tid >> 3, part = tid & 7;
const int i = blockIdx.z * TG + row / HG, h = g * HG + row % HG;
const int t = b * QLEN + i;
if (tid < NK) srow[tid] = tid < 7 ? CACHE_LOC[b * QLEN + 1 + tid] : (long)HEAD_ROWS[b * 8 + tid - 6];
const int n_keys = SEQLENS[b];
const int lo = max(n_keys - window, 0);
const uint2 qraw = *reinterpret_cast<const uint2*>(Q + ((size_t)(b * S * QLEN + i) * HQ + h) * D + part * 8);
__syncthreads();
for (int x = tid; x < NK * 16; x += 128) {
const int key = x >> 4, kv = (x >> 3) & 1, c = x & 7;
float f[8];
fp8x8_to_f32(*reinterpret_cast<const uint2*>((kv ? VC : KC) + srow[key] * (2 * D) + g * D + c * 8), f);
float4* d = reinterpret_cast<float4*>(&(kv ? sv : sk)[key][c * 8]);
d[0] = make_float4(f[0], f[1], f[2], f[3]);
d[1] = make_float4(f[4], f[5], f[6], f[7]);
}
float q[8];
fp8x8_to_f32(qraw, q);
const float sc = sm_scale * (scaled ? *K_SCALE : 1.f);
const float vscale = scaled ? *V_SCALE : 1.f;
const int seen_lo = max(n_keys - QLEN + i + 1 - window, 0);
__syncthreads();
float s[7];
#pragma unroll
for (int j = 0; j < 7; ++j) {
const float4* kp = reinterpret_cast<const float4*>(&sk[j < i ? j : 7 + j][part * 8]);
const float4 k0 = kp[0], k1 = kp[1];
float a = q[0] * k0.x;
a = fmaf(q[1], k0.y, a); a = fmaf(q[2], k0.z, a); a = fmaf(q[3], k0.w, a);
a = fmaf(q[4], k1.x, a); a = fmaf(q[5], k1.y, a); a = fmaf(q[6], k1.z, a); a = fmaf(q[7], k1.w, a);
s[j] = a;
}
#pragma unroll
for (int j = 0; j < 7; ++j) {
s[j] += __shfl_xor_sync(0xffffffff, s[j], 1);
s[j] += __shfl_xor_sync(0xffffffff, s[j], 2);
s[j] += __shfl_xor_sync(0xffffffff, s[j], 4);
}
float m = -INFINITY;
#pragma unroll
for (int j = 0; j < 7; ++j) {
s[j] = j < i || lo - 7 + j >= seen_lo ? s[j] * sc : -INFINITY;
m = fmaxf(m, s[j]);
}
float vs[8], den = 0.f;
#pragma unroll
for (int x = 0; x < 8; ++x) vs[x] = 0.f;
#pragma unroll
for (int j = 0; j < 7; ++j) {
const float p = s[j] == -INFINITY ? 0.f : __expf(s[j] - m);
const float4* vp = reinterpret_cast<const float4*>(&sv[j < i ? j : 7 + j][part * 8]);
const float4 v0 = vp[0], v1 = vp[1];
vs[0] = fmaf(v0.x, p, vs[0]); vs[1] = fmaf(v0.y, p, vs[1]); vs[2] = fmaf(v0.z, p, vs[2]);
vs[3] = fmaf(v0.w, p, vs[3]); vs[4] = fmaf(v1.x, p, vs[4]); vs[5] = fmaf(v1.y, p, vs[5]);
vs[6] = fmaf(v1.z, p, vs[6]); vs[7] = fmaf(v1.w, p, vs[7]);
den += p;
}
const float inv = den > 0.f ? vscale / den : 0.f;
uint4 out;
__nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
for (int x = 0; x < 4; ++x) po[x] = __floats2bfloat162_rn(vs[2 * x] * inv, vs[2 * x + 1] * inv);
*reinterpret_cast<uint4*>(OE + ((size_t)t * HQ + h) * D + part * 8) = out;
if (part == 0) LE[t * HQ + h] = den > 0.f ? m + __logf(den) : -INFINITY;
}
__device__ __forceinline__ uint4 ld_vol_u4(const void* p) {
uint4 v;
asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
return v;
}
template <int S, int HG, int TG>
__global__ void __launch_bounds__(8 * HG * TG) fin8_kernel(
const __nv_bfloat16* __restrict__ O, const float* __restrict__ LSE, const __nv_bfloat16* __restrict__ OE,
const float* __restrict__ LE, const __nv_bfloat16* __restrict__ QKV, __nv_bfloat16* __restrict__ OUT,
const int* __restrict__ SEQLENS, float eps, int stride_qkv, int chunk, int window, int tw) {
constexpr int QLEN = 8, HQ = 16, D = 64;
if (!tw) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const int b = blockIdx.x;
const int tid = threadIdx.x;
const int row = tid >> 3, part = tid & 7;
const int i = blockIdx.z * TG + row / HG, h = blockIdx.y * HG + row % HG;
const int t = b * QLEN + i;
float lse[S + 1];
uint4 oraw[S + 1];
const uint4 graw = ld_vol_u4(QKV + (size_t)t * stride_qkv + (HQ + 4) * D + h * D + part * 8);
int n_keys;
asm volatile("ld.volatile.global.s32 %0, [%1];" : "=r"(n_keys) : "l"(SEQLENS + b));
asm volatile("griddepcontrol.wait;" ::: "memory");
if (tw) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
lse[S] = LE[t * HQ + h];
oraw[S] = *reinterpret_cast<const uint4*>(OE + ((size_t)t * HQ + h) * D + part * 8);
#pragma unroll
for (int c = 0; c < S; ++c) {
const int e = b * S + c;
lse[c] = LSE[(e * HQ + h) * QLEN + i];
oraw[c] = *reinterpret_cast<const uint4*>(O + ((size_t)(e * QLEN + i) * HQ + h) * D + part * 8);
}
const int lo = max(n_keys - window, 0);
float mt = -INFINITY;
#pragma unroll
for (int c = 0; c <= S; ++c) {
if (c < S && !(lo + c * chunk <= n_keys - QLEN)) lse[c] = -INFINITY;
mt = fmaxf(mt, lse[c]);
}
float acc[8], den = 0.f;
#pragma unroll
for (int x = 0; x < 8; ++x) acc[x] = 0.f;
#pragma unroll
for (int c = 0; c <= S; ++c) {
const float w = __expf(lse[c] - mt);
float o[8];
bf16x8_to_f32(oraw[c], o);
#pragma unroll
for (int x = 0; x < 8; ++x) acc[x] = fmaf(o[x], w, acc[x]);
den += w;
}
const float inv = 1.f / den;
float y[8], ss = 0.f;
#pragma unroll
for (int x = 0; x < 8; ++x) {
y[x] = __bfloat162float(__float2bfloat16(acc[x] * inv));
ss = fmaf(y[x], y[x], ss);
}
ss += __shfl_xor_sync(0xffffffff, ss, 1);
ss += __shfl_xor_sync(0xffffffff, ss, 2);
ss += __shfl_xor_sync(0xffffffff, ss, 4);
const float rstd = rsqrtf(ss / D + eps);
float gf[8];
bf16x8_to_f32(graw, gf);
uint4 out;
__nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
for (int x = 0; x < 4; ++x)
po[x] = __floats2bfloat162_rn(y[2 * x] * rstd / (1.f + __expf(-gf[2 * x])),
y[2 * x + 1] * rstd / (1.f + __expf(-gf[2 * x + 1])));
*reinterpret_cast<uint4*>(OUT + ((size_t)t * HQ + h) * D + part * 8) = out;
}
template <typename... KArgs, typename... Args>
static inline void launch_pdl8(void (*k)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, Args... args) {
cudaLaunchConfig_t cfg = {};
cfg.gridDim = grid;
cfg.blockDim = block;
cfg.dynamicSmemBytes = smem;
cfg.stream = st;
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, static_cast<KArgs>(args)...));
}
void edge8(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor head_rows, torch::Tensor cache_loc,
torch::Tensor ks, torch::Tensor vsc, torch::Tensor seqlens, torch::Tensor oe, torch::Tensor le,
double sm_scale, int64_t splits, int64_t window, int64_t scaled) {
auto st = at::cuda::getCurrentCUDAStream();
dim3 grid(seqlens.size(0), 2, 4);
#define E8(SS) if (splits == SS) { edge8_kernel<SS><<<grid, 128, 0, st>>>((const uint8_t*)q.data_ptr(), \
(const uint8_t*)kc.data_ptr(), (const uint8_t*)vc.data_ptr(), head_rows.data_ptr<int>(), cache_loc.data_ptr<long>(), \
ks.data_ptr<float>(), vsc.data_ptr<float>(), seqlens.data_ptr<int>(), (__nv_bfloat16*)oe.data_ptr(), \
le.data_ptr<float>(), (float)sm_scale, (int)window, (int)scaled); return; }
E8(2) E8(4) E8(8) E8(16)
#undef E8
}
void fin8(torch::Tensor o, torch::Tensor lse, torch::Tensor oe, torch::Tensor le, torch::Tensor qkv, torch::Tensor out,
torch::Tensor seqlens, int64_t splits, int64_t chunk, int64_t window, int64_t mode) {
auto st = at::cuda::getCurrentCUDAStream();
dim3 grid(seqlens.size(0), 2, 4);
#define F8(SS) if (splits == SS) { \
if (mode & 1) launch_pdl8(fin8_kernel<SS, 8, 2>, grid, dim3(128), 0, st, (const __nv_bfloat16*)o.data_ptr(), \
lse.data_ptr<float>(), (const __nv_bfloat16*)oe.data_ptr(), le.data_ptr<float>(), \
(const __nv_bfloat16*)qkv.data_ptr(), (__nv_bfloat16*)out.data_ptr(), seqlens.data_ptr<int>(), 1e-5f, \
(int)qkv.stride(0), (int)chunk, (int)window, (int)((mode >> 1) & 1)); \
else fin8_kernel<SS, 8, 2><<<grid, 128, 0, st>>>((const __nv_bfloat16*)o.data_ptr(), \
lse.data_ptr<float>(), (const __nv_bfloat16*)oe.data_ptr(), le.data_ptr<float>(), \
(const __nv_bfloat16*)qkv.data_ptr(), (__nv_bfloat16*)out.data_ptr(), seqlens.data_ptr<int>(), 1e-5f, \
(int)qkv.stride(0), (int)chunk, (int)window, (int)((mode >> 1) & 1)); \
return; }
F8(2) F8(4) F8(8) F8(16)
#undef F8
TORCH_CHECK(false, "fin8: splits");
}
"""
# a147-s372: s359/s361's CUDA port of _qk_norm_store for the verify sliding front (T>=128 slices, edge8/fin8
# path): bit-exact vs the Triton kernel; loads that don't depend on the qkv GEMM run before griddepcontrol.wait.
_QKN8_SRC = r"""namespace okcq {
__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float div_full(float a, float b) {
float r; asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r;
}
__device__ __forceinline__ float rsqrt_ftz(float a) { float r; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
constexpr int CHR = 8;
template <int NSL, int ROPE, int SCALED, int GROWS, int PRE, int RPC>
__global__ void __launch_bounds__(RPC * 16) qkn_kernel(
const float* __restrict__ sl, int64_t sls, int64_t stride, const int64_t* __restrict__ pos,
const float* __restrict__ cos_sin, const int64_t* __restrict__ loc, uint8_t* __restrict__ kc,
uint8_t* __restrict__ vc, const float* __restrict__ ks, const float* __restrict__ vs,
uint8_t* __restrict__ qo, __nv_bfloat16* __restrict__ gout, int n_rows, int n_main, float eps,
const int* __restrict__ pt, int64_t pts, const int* __restrict__ seqlens, int* __restrict__ chunk_pt,
int* __restrict__ chunk_lens, int* __restrict__ head_rows, int splits, int chunk, int window, int qlen,
int head_keys) {
constexpr int D = 64, HQ = 16, HKV = 2, HEADS = HQ + 2 * HKV + (GROWS ? HQ : 0), NT = RPC * 16;
if (!PRE) { pdl_wait(); pdl_trigger(); }
if ((int)blockIdx.x >= n_main) {
const int idx = blockIdx.x - n_main;
const int b = idx / splits, c = idx % splits;
const int n_keys = seqlens[b];
const int lo = max(n_keys - window, 0);
const int start = lo + c * chunk;
const int length = min(max(n_keys - qlen + 1 - start, 0), chunk);
const int n = max(length, 1);
const int* row = pt + (int64_t)b * pts;
int v[CHR];
#pragma unroll
for (int k = 0; k < CHR; ++k) {
const int j = threadIdx.x + k * NT;
v[k] = j < n ? row[length > 0 ? start + j : n_keys - 1] : 0;
}
int hr = 0;
const bool do_hr = head_keys > 0 && c == 0 && (int)threadIdx.x < head_keys;
if (do_hr) { const int p = lo - head_keys + (int)threadIdx.x; hr = row[max(p, 0)]; }
if (PRE) { pdl_wait(); pdl_trigger(); }
#pragma unroll
for (int k = 0; k < CHR; ++k) {
const int j = threadIdx.x + k * NT;
if (j < n) chunk_pt[(int64_t)idx * chunk + j] = v[k];
}
for (int j = threadIdx.x + CHR * NT; j < n; j += NT)
chunk_pt[(int64_t)idx * chunk + j] = row[length > 0 ? start + j : n_keys - 1];
if (threadIdx.x == 0) chunk_lens[idx] = n;
if (do_hr) head_rows[b * head_keys + threadIdx.x] = hr;
return;
}
const int r = blockIdx.x * RPC + (threadIdx.x >> 4);
if (r >= n_rows) { if (PRE) pdl_wait(); return; }
const int l = threadIdx.x & 15;
const int token = r / HEADS, head = r % HEADS;
const bool is_q = head < HQ, is_v = head >= HQ + HKV && head < HQ + 2 * HKV, is_g = head >= HQ + 2 * HKV;
const int64_t src = (int64_t)token * stride + head * D + l * 4;
float2 cv = make_float2(1.f, 1.f), sv = make_float2(0.f, 0.f);
int64_t lc = 0;
float inv = 1.f;
if (!is_g) {
if (ROPE && !is_v) {
const float* cs = cos_sin + pos[token] * D + l * 2;
cv = *reinterpret_cast<const float2*>(cs);
sv = *reinterpret_cast<const float2*>(cs + D / 2);
}
if (!is_q) lc = loc[token];
if (SCALED && !is_q) inv = div_full(1.0f, is_v ? vs[0] : ks[0]);
}
if (PRE) { pdl_wait(); pdl_trigger(); }
float4 a = *reinterpret_cast<const float4*>(sl + src);
#pragma unroll
for (int i = 1; i < NSL; ++i) {
float4 b = *reinterpret_cast<const float4*>(sl + src + i * sls);
a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
}
float x[4] = {bf(a.x), bf(a.y), bf(a.z), bf(a.w)};
if (GROWS && is_g) {
__nv_bfloat162 g0 = __floats2bfloat162_rn(x[0], x[1]), g1 = __floats2bfloat162_rn(x[2], x[3]);
uint2 w;
w.x = *reinterpret_cast<uint32_t*>(&g0);
w.y = *reinterpret_cast<uint32_t*>(&g1);
*reinterpret_cast<uint2*>(gout + src) = w;
return;
}
float y[4];
if (!is_v) {
float ss = __fadd_rn(__fmaf_rn(x[0], x[0], __fmul_rn(x[1], x[1])), __fmaf_rn(x[2], x[2], __fmul_rn(x[3], x[3])));
#pragma unroll
for (int o = 8; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
float rstd = rsqrt_ftz(__fadd_rn(div_full(ss, (float)D), eps));
#pragma unroll
for (int j = 0; j < 4; ++j) y[j] = bf(__fmul_rn(x[j], rstd));
if (ROPE) {
const float c2[2] = {cv.x, cv.y}, s2[2] = {sv.x, sv.y};
#pragma unroll
for (int p = 0; p < 2; ++p) {
float c = c2[p], s = s2[p];
float e = y[2 * p], od = y[2 * p + 1];
y[2 * p] = __fmaf_rn(e, c, -__fmul_rn(od, s));
y[2 * p + 1] = __fmaf_rn(od, c, __fmul_rn(e, s));
}
}
#pragma unroll
for (int j = 0; j < 4; ++j) y[j] = bf(y[j]);
} else {
#pragma unroll
for (int j = 0; j < 4; ++j) y[j] = x[j];
}
if (SCALED && !is_q) {
#pragma unroll
for (int j = 0; j < 4; ++j) y[j] = bf(__fmul_rn(y[j], inv));
}
#pragma unroll
for (int j = 0; j < 4; ++j) y[j] = fminf(fmaxf(y[j], -448.f), 448.f);
__nv_fp8x2_storage_t p0 = __nv_cvt_float2_to_fp8x2(make_float2(y[0], y[1]), __NV_SATFINITE, __NV_E4M3);
__nv_fp8x2_storage_t p1 = __nv_cvt_float2_to_fp8x2(make_float2(y[2], y[3]), __NV_SATFINITE, __NV_E4M3);
uint32_t w = (uint32_t)p0 | ((uint32_t)p1 << 16);
if (is_q) {
int entry = (token / qlen) * splits, t = token % qlen;
for (int c = 0; c < splits; ++c)
*reinterpret_cast<uint32_t*>(qo + (((int64_t)(entry + c) * qlen + t) * HQ + head) * D + l * 4) = w;
} else {
int kvh = is_v ? head - HQ - HKV : head - HQ;
int64_t dst = lc * (HKV * D) + kvh * D + l * 4;
*reinterpret_cast<uint32_t*>((is_v ? vc : kc) + dst) = w;
}
}
}
void qkn8(torch::Tensor slices, torch::Tensor positions, torch::Tensor cos_sin, torch::Tensor cache_loc,
torch::Tensor kc, torch::Tensor vc, torch::Tensor ks, torch::Tensor vs, torch::Tensor q_out,
torch::Tensor gout, torch::Tensor page_table, torch::Tensor seqlens, torch::Tensor chunk_pt,
torch::Tensor chunk_lens, torch::Tensor head_rows, int64_t splits, int64_t chunk, int64_t window,
int64_t qlen, int64_t head_keys, int64_t scaled, double eps) {
constexpr int R = 8;
const int nsl = slices.size(0), T = slices.size(1);
const int n_rows = T * 36, n_main = (n_rows + R - 1) / R;
const int grid = n_main + (int)chunk_lens.size(0);
TORCH_CHECK(slices.size(2) == 2304 && slices.stride(1) == 2304 && gout.stride(0) == 2304, "qkn8: layout");
auto st = at::cuda::getCurrentCUDAStream();
#define QKN8(N, S) if (nsl == N && scaled == S) { launch_pdl(okcq::qkn_kernel<N, 1, S, 1, 1, R>, dim3(grid), dim3(R * 16), \
0, st, slices.data_ptr<float>(), (int64_t)slices.stride(0), (int64_t)2304, positions.data_ptr<int64_t>(), \
cos_sin.data_ptr<float>(), cache_loc.data_ptr<int64_t>(), (uint8_t*)kc.data_ptr(), (uint8_t*)vc.data_ptr(), \
ks.data_ptr<float>(), vs.data_ptr<float>(), (uint8_t*)q_out.data_ptr(), (__nv_bfloat16*)gout.data_ptr(), n_rows, \
n_main, (float)eps, page_table.data_ptr<int>(), (int64_t)page_table.stride(0), seqlens.data_ptr<int>(), \
chunk_pt.data_ptr<int>(), chunk_lens.data_ptr<int>(), head_rows.data_ptr<int>(), (int)splits, (int)chunk, \
(int)window, (int)qlen, (int)head_keys); return; }
QKN8(4, 0) QKN8(4, 1) QKN8(2, 0) QKN8(2, 1)
#undef QKN8
TORCH_CHECK(false, "qkn8: config");
}
"""
QKN8 = True
FA3_PT = 1
FA3_TRIG = 1
FA3_FIN = 1
V8_EDGE8 = True
_merge8_mod = load_inline(
    "okc_a73_merge8_v2_a147qkn_s377hr_a226t_a320b",
    "void edge8(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor head_rows, torch::Tensor cache_loc,"
    " torch::Tensor ks, torch::Tensor vsc, torch::Tensor seqlens, torch::Tensor oe, torch::Tensor le,"
    " double sm_scale, int64_t splits, int64_t window, int64_t scaled);\n"
    "void fin8(torch::Tensor o, torch::Tensor lse, torch::Tensor oe, torch::Tensor le, torch::Tensor qkv,"
    " torch::Tensor out, torch::Tensor seqlens, int64_t splits, int64_t chunk, int64_t window, int64_t mode);\n"
    "void qkn8(torch::Tensor slices, torch::Tensor positions, torch::Tensor cos_sin, torch::Tensor cache_loc,"
    " torch::Tensor kc, torch::Tensor vc, torch::Tensor ks, torch::Tensor vs, torch::Tensor q_out,"
    " torch::Tensor gout, torch::Tensor page_table, torch::Tensor seqlens, torch::Tensor chunk_pt,"
    " torch::Tensor chunk_lens, torch::Tensor head_rows, int64_t splits, int64_t chunk, int64_t window,"
    " int64_t qlen, int64_t head_keys, int64_t scaled, double eps);",
    cuda_sources=_MG8_SRC + _PDL_FNS + _QKN8_SRC, functions=["edge8", "fin8", "qkn8"],
    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])


def _merge8_ok(cfg, length, splits, hq, hkv, d):
    return bool(cfg["window"]) and length == 8 and splits in (2, 4, 8, 16) and hq == 16 and hkv == 2 and d == 64


def _qk_norm_store(qkv, positions, cos_sin, k_cache, v_cache, cache_loc, k_scale, v_scale, hq, hkv, d, scaled,
                   chunks=None, slices=None, grows=None):
    """FP8 q [tokens * splits, hq*d]; writes the new FP8 k and v at cache_loc. With chunks = (page_table,
    cache_seqlens, chunk_pt, chunk_lens, head_rows, splits, chunk, window, head_keys), also writes each chunk's
    page-table row and the rows of the head_keys positions before each request's shared keys."""
    tokens = qkv.shape[0]
    splits = chunks[5] if chunks else 1
    q_out = torch.empty(tokens * splits, hq * d, dtype=FP8, device=qkv.device)
    if grows is None:
        grows = 0 if GATE_IN_MERGE else 1
    n_rows = tokens * (hq + 2 * hkv + (hq if slices is not None and grows else 0))
    block_m = 4 if n_rows < 1024 else 8
    warps = 8 if slices is not None else 4
    if slices is not None:
        block_m, warps = QKN_BM, QKN_WARPS
    n_main = triton.cdiv(n_rows, block_m)
    has_rope = positions is not None
    if chunks:
        page_table, cache_seqlens, chunk_pt, chunk_lens, head_rows, splits, chunk, window, head_keys = chunks
        grid, extra = n_main + chunk_lens.shape[0], (page_table, page_table.stride(0), cache_seqlens, chunk_pt,
                                                     chunk_lens, head_rows, n_main, True, splits, chunk, window,
                                                     tokens // cache_seqlens.shape[0],
                                                     min(triton.next_power_of_2(chunk), 1024), head_keys)
    else:
        grid, extra = n_main, (qkv, 0, qkv, qkv, qkv, qkv, n_main, False, 1, 1, 1, 1, 1, 0)
    sl = (qkv, slices.stride(0), slices.shape[0]) if slices is not None else (None, 0, 0)
    _qk_norm_store_kernel[(grid,)](
        qkv if slices is None else slices, q_out, positions if has_rope else qkv, cos_sin if has_rope else qkv,
        k_cache, v_cache, cache_loc, k_scale, v_scale, RMS_EPS, qkv.stride(0), n_rows,
        hq, hkv, d, block_m, has_rope, scaled, *extra, *sl, GROWS=grows, num_warps=warps)
    return q_out


def _splits(cfg):
    if cfg["page_size"] != 1:
        return 0
    b = cfg["batch"]
    if not cfg["window"]:
        return 64 if b == 1 else 0
    if cfg["q_len"] != 1:
        return min(16, 1 << (64 // b).bit_length() - 1) if b <= 32 else 0
    return 16 if b <= 2 else 8 if b <= 4 else 4 if b <= 16 else 2 if b <= 32 else 0


_FULL = 1 << 30
def _merge_grid(tokens, length, splits, hq):
    """(heads per program, warps) of the merge: decode keeps ~256 partial rows per program; verify blocks use one or
    two heads per program for a single request and 8-16 at batch 16-32 (graph replay sweep, cold L2)."""
    if length == 1:
        return min(hq, 1 << (256 // splits).bit_length() - 1), 4
    if tokens <= 8:
        return min(hq, 1 if splits <= 16 else 2), 4
    return min(hq, 8 if tokens < 256 else 16), 4


def _chunked(data, cfg, qkv, k_cache, v_cache, scaled, splits, cos_sin, slices=None, side=None):
    """Attention as batch*splits FA3 batch entries, one per chunk of the keys a request's block shares, merged
    with each token's own edge keys by our epilogue."""
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    tokens = batch * length
    window = cfg["window"] or _FULL
    page_table = data["page_table"]
    shared = cfg["window"] - length + 1 if cfg["window"] else page_table.shape[1]
    chunk = triton.cdiv(max(shared, 1), splits)
    head_keys = triton.next_power_of_2(length - 1) if cfg["window"] and length > 1 else 0
    device = qkv.device
    entries = batch * splits
    chunk_pt = torch.empty(entries, chunk, dtype=torch.int32, device=device)
    chunk_lens = torch.empty(entries, dtype=torch.int32, device=device)
    head_rows = torch.empty(batch * max(head_keys, 1), dtype=torch.int32, device=device)
    rope = cfg["rope_theta"]
    use8 = V8_EDGE8 and side is not None and _merge8_ok(cfg, length, splits, hq, hkv, d)
    if (QKN8 and use8 and slices is not None and rope and slices.shape[0] in (2, 4) and qkv.stride(0) == 2304
            and data["positions"].dtype == torch.int64 and data["cache_loc"].dtype == torch.int64
            and k_cache.is_contiguous() and v_cache.is_contiguous()):
        q = torch.empty(tokens * splits, hq * d, dtype=FP8, device=device)
        _merge8_mod.qkn8(slices, data["positions"], cos_sin, data["cache_loc"], k_cache, v_cache, data["k_scale"],
                         data["v_scale"], q, qkv, page_table, data["cache_seqlens"], chunk_pt, chunk_lens, head_rows,
                         splits, chunk, window, length, head_keys, int(scaled), RMS_EPS)
    else:
        q = _qk_norm_store(qkv, data["positions"] if rope else None, cos_sin if rope else None,
                           k_cache, v_cache, data["cache_loc"], data["k_scale"], data["v_scale"], hq, hkv, d, scaled,
                           (page_table, data["cache_seqlens"], chunk_pt, chunk_lens, head_rows, splits, chunk, window,
                            head_keys), slices, 1 if (use8 and slices is not None) else None)
    descale = {}
    if scaled:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(entries, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(entries, hkv))
    sm_scale = cfg["sm_scale"] * cfg["qk_scale_factor"]
    edge = None
    if use8:
        edge = (torch.empty(tokens, hq * d, dtype=torch.bfloat16, device=device),
                torch.empty(tokens * hq, dtype=torch.float32, device=device))
        main = torch.cuda.current_stream()
        side.wait_stream(main)
        with torch.cuda.stream(side):
            _merge8_mod.edge8(q, k_cache, v_cache, head_rows, data["cache_loc"], data["k_scale"], data["v_scale"],
                              data["cache_seqlens"], *edge, sm_scale, splits, window, int(scaled))
    if FA3_OWN and use8:  # a313: the vendored FA3 (SingleTile, PDL, REG-160 allocation + max smem carveout: sched code 5)
        o, lse, *_ = torch.ops.fa3lt.fwd(
            q.view(entries, length, hq, d), k_cache, v_cache, None, None, None, None, None, None, None, None,
            chunk_lens, None, None, chunk_pt, None, None, None, None, None,
            None, descale.get("k_descale"), descale.get("v_descale"), sm_scale, False, -1, -1, 0, 0.0, False, None,
            -10 - ((5 << 12) | ((FA3_PT if tokens >= 128 else 0) << 4) | (FA3_TRIG << 11)), None, 0)
    else:
        o, lse, *_ = flash_attn_with_kvcache(
            q=q.view(entries, length, hq, d), k_cache=k_cache, v_cache=v_cache, page_table=chunk_pt,
            cache_seqlens=chunk_lens, softmax_scale=sm_scale, causal=False, num_splits=1, return_softmax_lse=True,
            **descale)
    out = torch.empty(tokens, hq * d, dtype=torch.bfloat16, device=device)
    edges = triton.next_power_of_2(length)
    if edge is not None:
        main.wait_stream(side)
        _merge8_mod.fin8(o, lse, *edge, qkv, out, data["cache_seqlens"], splits, chunk, window, FA3_FIN)
        return out
    heads, warps = _merge_grid(tokens, length, splits, hq)
    gm = slices if (slices is not None and GATE_IN_MERGE) else None
    _merge_norm_gate_kernel[(tokens, hq // heads)](
        o, lse, q, k_cache, v_cache, head_rows, data["cache_loc"], data["k_scale"], data["v_scale"], sm_scale,
        qkv if gm is None else gm, out, data["cache_seqlens"], RMS_EPS, qkv.stride(0), hq, hkv, d, splits, chunk,
        window, (hq + 2 * hkv) * d, length, edges, head_keys, heads, scaled,
        GSL=0 if gm is None else gm.stride(0), GNSL=0 if gm is None else gm.shape[0], num_warps=warps)
    return out


def _attention_comp(qkv, data, cfg, cos_sin, slices=None, side=None):
    """The attention component's kernel_fn outside its fused kernel: qkv [T, 2304] -> [T, 1024] BF16."""
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    scaled = cfg["kv_scale"] != 1.0
    splits = _splits(cfg)
    if splits:
        return _chunked(data, cfg, qkv, k_cache, v_cache, scaled, splits, cos_sin, slices, side)
    rope = cfg["rope_theta"]
    q = _qk_norm_store(qkv, data["positions"] if rope else None, cos_sin if rope else None,
                       k_cache, v_cache, data["cache_loc"], data["k_scale"], data["v_scale"], hq, hkv, d, scaled)
    window = cfg["window"]
    descale = {}
    if scaled:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
    out = flash_attn_with_kvcache(
        q=q.view(tokens, hq, d), k_cache=k_cache, v_cache=v_cache, page_table=data["page_table"],
        cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=length,
        softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
        window_size=(window - 1, 0) if window else (-1, -1), scheduler_metadata=data["scheduler_metadata"],
        **descale)
    if isinstance(out, tuple):
        out = out[0]
    gate = qkv[:, (hq + 2 * hkv) * d:]
    return rms_norm_gate(out.reshape(tokens, hq * d).to(torch.bfloat16), gate, None, head_dim=d, eps=RMS_EPS,
                         has_norm=True)


MOE_SRC = r"""#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
PDL_FNS
namespace okc_moe {
__global__ void __launch_bounds__(1024) route(const int* __restrict__ topk_ids, const int* __restrict__ local_start,
int n_routes, int bm, int* __restrict__ sorted_ids,
int* __restrict__ block_experts, int* __restrict__ n_padded,
int* __restrict__ slot_local, const __nv_bfloat16* __restrict__ x,
const float* __restrict__ nw, __nv_bfloat16* __restrict__ xn, int rows,
float eps) {
__shared__ int cnt[32], fill[32], off[33];
__shared__ float red[32];
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
if (tid < 32) { cnt[tid] = 0; fill[tid] = 0; }
for (int t = 0; t < rows; t++) {
const uint2 u = *reinterpret_cast<const uint2*>(x + (size_t)t * 4096 + tid * 4);
const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
float ss = a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y;
#pragma unroll
for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
if (lane == 0) red[warp] = ss;
__syncthreads();
float tot = lane < 32 ? red[lane] : 0.f;
#pragma unroll
for (int o = 16; o; o >>= 1) tot += __shfl_xor_sync(0xffffffff, tot, o);
const float r = rsqrtf(tot / 4096 + eps);
const float4 w = *reinterpret_cast<const float4*>(nw + tid * 4);
__nv_bfloat162 lo = __floats2bfloat162_rn(a.x * r * w.x, a.y * r * w.y);
__nv_bfloat162 hi = __floats2bfloat162_rn(b.x * r * w.z, b.y * r * w.w);
uint2 o;
o.x = *reinterpret_cast<uint32_t*>(&lo);
o.y = *reinterpret_cast<uint32_t*>(&hi);
*reinterpret_cast<uint2*>(xn + (size_t)t * 4096 + tid * 4) = o;
__syncthreads();
}
__syncthreads();
const int ls = local_start[0];
for (int r = tid; r < n_routes; r += blockDim.x) {
const int e = (topk_ids[r] - ls) & 255;
if (e < 32) atomicAdd(&cnt[e], 1);
slot_local[r] = e < 32 ? e : -1;
}
__syncthreads();
if (warp == 0) {
const int p = (cnt[lane] + bm - 1) / bm * bm;
int x = p;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
const int y = __shfl_up_sync(0xffffffff, x, o);
if (lane >= o) x += y;
}
off[lane] = x - p;
if (lane == 31) { off[32] = x; n_padded[0] = x; }
}
__syncthreads();
for (int r = tid; r < n_routes; r += blockDim.x) {
const int e = slot_local[r];
if (e >= 0) sorted_ids[off[e] + atomicAdd(&fill[e], 1)] = r;
}
for (int e = warp; e < 32; e += blockDim.x >> 5) {
const int o = off[e], c = cnt[e], p = off[e + 1] - o;
for (int j = c + lane; j < p; j += 32) sorted_ids[o + j] = n_routes;
for (int j = lane; j < p / bm; j += 32) block_experts[o / bm + j] = e;
}
}
__global__ void __launch_bounds__(512) finalize(const __nv_bfloat16* __restrict__ y, const float* __restrict__ s,
const int* __restrict__ slot_local, const __nv_bfloat16* __restrict__ nw,
__nv_bfloat16* __restrict__ out, float eps) {
constexpr int H = 4096, K = 8;
__shared__ float red[16][K];
const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
bool live[K];
#pragma unroll
for (int k = 0; k < K; k++) live[k] = slot_local[t * K + k] >= 0;
float w[8];
{
const uint4 u = *reinterpret_cast<const uint4*>(nw + tid * 8);
const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&u);
#pragma unroll
for (int j = 0; j < 8; j++) w[j] = __bfloat162float(b[j]);
}
float x[K][8], ss[K];
#pragma unroll
for (int k = 0; k < K; k++) {
uint4 u = make_uint4(0, 0, 0, 0);
if (live[k]) u = *reinterpret_cast<const uint4*>(y + ((size_t)(t * K + k)) * H + tid * 8);
const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&u);
ss[k] = 0.f;
#pragma unroll
for (int j = 0; j < 8; j++) { x[k][j] = __bfloat162float(b[j]) * w[j]; ss[k] += x[k][j] * x[k][j]; }
}
#pragma unroll
for (int k = 0; k < K; k++) {
#pragma unroll
for (int o = 16; o; o >>= 1) ss[k] += __shfl_xor_sync(0xffffffff, ss[k], o);
}
if (lane == 0) {
#pragma unroll
for (int k = 0; k < K; k++) red[warp][k] = ss[k];
}
__syncthreads();
float acc[8];
#pragma unroll
for (int j = 0; j < 8; j++) acc[j] = 0.f;
#pragma unroll
for (int k = 0; k < K; k++) {
if (!live[k]) continue;
float tot = 0.f;
#pragma unroll
for (int i = 0; i < 16; i++) tot += red[i][k];
const float f = rsqrtf(tot / H + eps) * s[t * K + k];
#pragma unroll
for (int j = 0; j < 8; j++) acc[j] += x[k][j] * f;
}
uint4 o;
__nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
for (int j = 0; j < 8; j++) ob[j] = __float2bfloat16_rn(acc[j]);
*reinterpret_cast<uint4*>(out + (size_t)t * H + tid * 8) = o;
}
__global__ void __launch_bounds__(512) pre_norm(const __nv_bfloat16* __restrict__ x, const float* __restrict__ nw,
__nv_bfloat16* __restrict__ xn, float eps) {
__shared__ float red[16];
const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const float4 w0 = *reinterpret_cast<const float4*>(nw + tid * 8);
const float4 w1 = *reinterpret_cast<const float4*>(nw + tid * 8 + 4);
pdl_wait();
pdl_trigger();
const uint4 u = *reinterpret_cast<const uint4*>(x + (size_t)t * 4096 + tid * 8);
const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
float v[8], ss = 0.f;
#pragma unroll
for (int j = 0; j < 4; j++) {
const float2 f = __bfloat1622float2(p[j]);
v[2 * j] = f.x; v[2 * j + 1] = f.y;
ss += f.x * f.x + f.y * f.y;
}
#pragma unroll
for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
if (lane == 0) red[warp] = ss;
__syncthreads();
float tot = lane < 16 ? red[lane] : 0.f;
#pragma unroll
for (int o = 16; o; o >>= 1) tot += __shfl_xor_sync(0xffffffff, tot, o);
const float r = rsqrtf(tot / 4096 + eps);
const float w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
uint4 o;
__nv_bfloat162* q = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
for (int j = 0; j < 4; j++) q[j] = __floats2bfloat162_rn(v[2 * j] * r * w[2 * j], v[2 * j + 1] * r * w[2 * j + 1]);
*reinterpret_cast<uint4*>(xn + (size_t)t * 4096 + tid * 8) = o;
}
}
void moe_pre_norm(torch::Tensor x, torch::Tensor nw, torch::Tensor xn, double eps) {
TORCH_CHECK(x.size(1) == 4096 && x.is_contiguous() && xn.is_contiguous());
launch_pdl(okc_moe::pre_norm, dim3(x.size(0)), dim3(512), 0, at::cuda::getCurrentCUDAStream(),
(const __nv_bfloat16*)x.data_ptr(), nw.data_ptr<float>(), (__nv_bfloat16*)xn.data_ptr(), (float)eps);
}
void moe_route(torch::Tensor topk_ids, torch::Tensor local_start, int64_t bm, torch::Tensor sorted_ids,
torch::Tensor block_experts, torch::Tensor n_padded, torch::Tensor slot_local, torch::Tensor x,
torch::Tensor nw, torch::Tensor xn, int64_t rows, double eps) {
TORCH_CHECK(rows == 0 || (x.size(1) == 4096 && x.is_contiguous() && xn.is_contiguous()));
okc_moe::route<<<1, 1024, 0, at::cuda::getCurrentCUDAStream()>>>(
topk_ids.data_ptr<int>(), local_start.data_ptr<int>(), (int)topk_ids.numel(), (int)bm,
sorted_ids.data_ptr<int>(), block_experts.data_ptr<int>(), n_padded.data_ptr<int>(), slot_local.data_ptr<int>(),
(const __nv_bfloat16*)x.data_ptr(), nw.data_ptr<float>(), (__nv_bfloat16*)xn.data_ptr(), (int)rows, (float)eps);
}
void moe_finalize(torch::Tensor y, torch::Tensor s, torch::Tensor slot_local, torch::Tensor nw, torch::Tensor out,
double eps) {
okc_moe::finalize<<<out.size(0), 512, 0, at::cuda::getCurrentCUDAStream()>>>(
(const __nv_bfloat16*)y.data_ptr(), s.data_ptr<float>(), slot_local.data_ptr<int>(),
(const __nv_bfloat16*)nw.data_ptr(), (__nv_bfloat16*)out.data_ptr(), (float)eps);
}
"""
MOE_CPP = """
void moe_route(torch::Tensor topk_ids, torch::Tensor local_start, int64_t bm, torch::Tensor sorted_ids,
               torch::Tensor block_experts, torch::Tensor n_padded, torch::Tensor slot_local, torch::Tensor x,
               torch::Tensor nw, torch::Tensor xn, int64_t rows, double eps);
void moe_finalize(torch::Tensor y, torch::Tensor s, torch::Tensor slot_local, torch::Tensor nw, torch::Tensor out,
                  double eps);
void moe_pre_norm(torch::Tensor x, torch::Tensor nw, torch::Tensor xn, double eps);
"""
_moe_mod = None


def _moe_ext():
    global _moe_mod
    if _moe_mod is None:
        _moe_mod = load_inline("okc_moe_glue_s30_v4pdl", cpp_sources=MOE_CPP, cuda_sources=MOE_SRC.replace("PDL_FNS", _PDL_FNS),
                               functions=["moe_route", "moe_finalize", "moe_pre_norm"],
                               extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
    return _moe_mod


_moe_ext()


OWN_LOCAL = 32
NT_MAX = 64
OWN_MIN_TOKENS = 8
MAX_UNITS = 128

def _wgmma_fns():
    out = []
    for n in range(8, 65, 8):
        nr = n // 2
        dregs = ",".join(f"%{i}" for i in range(nr))
        a0 = nr
        args_d = ", ".join(f'"+f"(d[{i}])' for i in range(nr))
        out.append(f"""
__device__ __forceinline__ void wgmma_n{n}(float* d, const uint32_t* a, uint64_t desc) {{
  asm volatile(
      "{{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"
      "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{dregs}}}, {{%{a0},%{a0+1},%{a0+2},%{a0+3}}}, %{a0+4}, p, 1, 1, 0;\\n}}\\n"
      : {args_d}
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}}""")
    return "\n".join(out)


OWN_MOE_SRC = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define NT_MAX 64
#define THREADS 256
#define KSTEP 64
#define STAGES 8
#define LOCAL 32
#define MAX_UNITS 128
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
uint32_t d;
asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
return d;
}
__device__ __forceinline__ void dequant8(uint32_t q, uint32_t* r) {
const uint32_t T = 0x81C081C0u;
r[0] = q & T;
r[1] = (q << 4) & T;
r[2] = __funnelshift_r(q, q, 6) & T;
r[3] = ((q << 6) ^ (q >> 2)) & T;
}
__device__ __forceinline__ uint32_t scale_splat(uint32_t w, uint32_t sel) {
uint32_t x = __byte_perm(w, 0, sel);
return x * 16u + ((232u << 7) | (232u << 23));
}
WGMMA_FNS
struct Units {
int n;
int total;
int e[MAX_UNITS];
int start[MAX_UNITS];
int len[MAX_UNITS];
};
__global__ void route_kernel(const int* __restrict__ ids, int R, const int* __restrict__ local_start_p, int* __restrict__ route_of_pos,
int* __restrict__ pos_of_route, int* __restrict__ units_out) {
__shared__ int cnt[LOCAL], off[LOCAL + 1], cur[LOCAL], order[LOCAL];
int tid = threadIdx.x;
const int local_start = local_start_p[0];
if (tid < LOCAL) { cnt[tid] = 0; cur[tid] = 0; }
__syncthreads();
for (int r = tid; r < R; r += blockDim.x) {
int e = (ids[r] - local_start) & 255;
if (e < LOCAL) atomicAdd(&cnt[e], 1);
}
__syncthreads();
if (tid < 32) {
int c = cnt[tid];
int incl = c;
for (int o = 1; o < 32; o <<= 1) {
int v = __shfl_up_sync(0xffffffffu, incl, o);
if (tid >= o) incl += v;
}
off[tid] = incl - c;
if (tid == 31) off[32] = incl;
int rank = 0;
for (int j = 0; j < 32; j++) {
int cj = __shfl_sync(0xffffffffu, c, j);
rank += (cj > c) || (cj == c && j < tid);
}
order[rank] = tid;
}
__syncthreads();
if (tid == 0) {
Units* u = reinterpret_cast<Units*>(units_out);
int n = 0;
for (int i = 0; i < LOCAL; i++) {
int e = order[i];
int T = cnt[e];
if (T == 0) break;
int nch = (T + NT_MAX - 1) / NT_MAX;
int per = (T + nch - 1) / nch;
per = (per + 7) & ~7;
for (int s = 0; s < T; s += per) {
u->e[n] = e;
u->start[n] = off[e] + s;
u->len[n] = min(per, T - s);
n++;
}
}
u->n = n;
u->total = off[32];
}
for (int r = tid; r < R; r += blockDim.x) {
int e = (ids[r] - local_start) & 255;
if (e < LOCAL) {
int p = off[e] + atomicAdd(&cur[e], 1);
route_of_pos[p] = r;
pos_of_route[r] = p;
} else {
pos_of_route[r] = -1;
}
}
}
__device__ __forceinline__ uint32_t norm_pair(uint32_t v, float r, const float* w) {
const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v));
__nv_bfloat162 o = __floats2bfloat162_rn(f.x * r * w[0], f.y * r * w[1]);
return *reinterpret_cast<uint32_t*>(&o);
}
__global__ void gather_kernel(const __nv_bfloat16* __restrict__ x, const int* __restrict__ route_of_pos,
const int* __restrict__ units, __nv_bfloat16* __restrict__ xs, int H,
const float* __restrict__ nw, float eps) {
__shared__ float red[32];
const Units* U = reinterpret_cast<const Units*>(units);
int p = blockIdx.x;
if (p >= U->total) return;
int tok = route_of_pos[p] >> 3;
const uint32_t* src = reinterpret_cast<const uint32_t*>(x + (size_t)tok * H);
uint4* dst = reinterpret_cast<uint4*>(xs + (size_t)p * H);
float ss = 0.f;
for (int i = threadIdx.x; i < H / 2; i += blockDim.x) {
const uint32_t v = src[i];
const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v));
ss += f.x * f.x + f.y * f.y;
}
#pragma unroll
for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = blockDim.x >> 5;
if (lane == 0) red[warp] = ss;
__syncthreads();
float tot = lane < nwarps ? red[lane] : 0.f;
#pragma unroll
for (int o = 16; o; o >>= 1) tot += __shfl_xor_sync(0xffffffff, tot, o);
const float r = rsqrtf(tot / H + eps);
for (int i = threadIdx.x; i < H / 8; i += blockDim.x) {
int c = i >> 3, kt = (i >> 1) & 3, h = i & 1;
int base = (c * 64 + 4 * kt + 2 * h) >> 1;
uint4 v;
v.x = norm_pair(src[base], r, nw + 2 * base);
v.y = norm_pair(src[base + 8], r, nw + 2 * (base + 8));
v.z = norm_pair(src[base + 16], r, nw + 2 * (base + 16));
v.w = norm_pair(src[base + 24], r, nw + 2 * (base + 24));
dst[i] = v;
}
}
struct __align__(1024) Smem {
__nv_bfloat16 x[STAGES][NT_MAX * KSTEP];
uint4 w[STAGES][THREADS];
uint16_t s[STAGES][THREADS];
};
template <int N>
__device__ __forceinline__ void wgmma_n(float* d, const uint32_t* a, uint64_t desc);
#define WG_SPEC(n) template <> __device__ __forceinline__ void wgmma_n<n>(float* d, const uint32_t* a, uint64_t desc) { wgmma_n##n(d, a, desc); }
WG_SPEC(8) WG_SPEC(16) WG_SPEC(24) WG_SPEC(32) WG_SPEC(40) WG_SPEC(48) WG_SPEC(56) WG_SPEC(64)
__device__ __forceinline__ void dequant_step(uint4 wv, uint32_t sv, uint32_t (*a)[4]) {
uint32_t sg = scale_splat(sv, 0x4040), sh = scale_splat(sv, 0x4141);
const uint32_t wa[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
for (int kt = 0; kt < 4; kt++) {
dequant8(wa[kt], a[kt]);
a[kt][0] = hmul2(a[kt][0], sg);
a[kt][2] = hmul2(a[kt][2], sg);
a[kt][1] = hmul2(a[kt][1], sh);
a[kt][3] = hmul2(a[kt][3], sh);
}
}
__device__ __forceinline__ void keep(uint32_t (*a)[4]) {
#pragma unroll
for (int kt = 0; kt < 4; kt++)
asm volatile("" : "+r"(a[kt][0]), "+r"(a[kt][1]), "+r"(a[kt][2]), "+r"(a[kt][3]));
}
__device__ __forceinline__ uint64_t evict_first_policy() {
uint64_t pol;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
return pol;
}
__device__ __forceinline__ void cp_async16_hint(uint32_t s, const void* gmem, uint64_t pol) {
asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "l"(pol));
}
__device__ __forceinline__ void cp_async16_pred_hint(uint32_t s, const void* gmem, bool p, uint64_t pol) {
asm volatile(
"{\n.reg .pred q;\nsetp.ne.b32 q, %2, 0;\n@q cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %3;\n}\n"
::"r"(s), "l"(gmem), "r"((int)p), "l"(pol));
}
__device__ __forceinline__ void cp_async16_pred(uint32_t s, const void* gmem, bool p) {
asm volatile(
"{\n.reg .pred q;\nsetp.ne.b32 q, %2, 0;\n@q cp.async.cg.shared.global [%0], [%1], 16;\n}\n" ::"r"(s), "l"(gmem),
"r"((int)p));
}
#define XS_BYTES (NT_MAX * KSTEP * 2)
#define OFF_W (STAGES * XS_BYTES)
#define OFF_S (OFF_W + STAGES * THREADS * 16)
template <int N>
__device__ __forceinline__ void mainloop(unsigned char* smem, const uint4* __restrict__ wbase,
const uint16_t* __restrict__ sbase, const __nv_bfloat16* __restrict__ act,
int K, int T, float* acc) {
int tid = threadIdx.x;
int nks = K / KSTEP;
const uint64_t pol_w = evict_first_policy();
uint32_t sbase_addr = (uint32_t)__cvta_generic_to_shared(smem);
const char* wsrc = reinterpret_cast<const char*>(wbase + tid);
uint32_t wdst = sbase_addr + OFF_W + tid * 16;
const char* ssrc = reinterpret_cast<const char*>(sbase) + tid * 16;
uint32_t sdst = sbase_addr + OFF_S + tid * 16;
bool sload = tid < THREADS * 2 / 16;
constexpr int NJ = (N * 8 + THREADS - 1) / THREADS;
const char* asrc[NJ];
uint32_t adst[NJ];
bool aok[NJ];
#pragma unroll
for (int j = 0; j < NJ; j++) {
int i = tid + j * THREADS;
int r = i >> 3, c = i & 7;
aok[j] = (i < N * 8) && (r < T);
asrc[j] = reinterpret_cast<const char*>(act + (size_t)(aok[j] ? r : 0) * K + c * 8);
adst[j] = sbase_addr + r * 128 + ((c ^ (r & 7)) * 16);
}
auto load = [&](int ks, int st) {
cp_async16_hint(wdst + st * THREADS * 16, wsrc + (size_t)ks * THREADS * 16, pol_w);
cp_async16_pred_hint(sdst + st * THREADS * 2, ssrc + (size_t)ks * THREADS * 2, sload, pol_w);
#pragma unroll
for (int j = 0; j < NJ; j++) cp_async16_pred(adst[j] + st * XS_BYTES, asrc[j] + ks * KSTEP * 2, aok[j]);
};
#pragma unroll
for (int s = 0; s < STAGES - 2; s++) {
if (s < nks) load(s, s);
cp_commit();
}
const uint4* wsm = reinterpret_cast<const uint4*>(smem + OFF_W) + tid;
const uint16_t* ssm = reinterpret_cast<const uint16_t*>(smem + OFF_S) + tid;
uint32_t aA[4][4], aB[4][4];
cp_wait<STAGES - 3>();
__syncthreads();
dequant_step(wsm[0], ssm[0], aA);
const uint64_t desc0 = ((uint64_t)(1024 >> 4) << 32) | (1ull << 62) | (uint64_t)((sbase_addr & 0x3FFFF) >> 4);
for (int ks0 = 0; ks0 < nks; ks0 += STAGES) {
#pragma unroll
for (int u = 0; u < STAGES; u++) {
int ks = ks0 + u;
uint32_t (*cur)[4] = (u & 1) ? aB : aA;
uint32_t (*nxt)[4] = (u & 1) ? aA : aB;
wg_fence();
#pragma unroll
for (int kt = 0; kt < 4; kt++) wgmma_n<N>(acc, cur[kt], desc0 + (uint64_t)((u * XS_BYTES + kt * 32) >> 4));
wg_commit();
cp_wait<STAGES - 4>();
__syncthreads();
if (ks + STAGES - 2 < nks) load(ks + STAGES - 2, (u + STAGES - 2) & (STAGES - 1));
cp_commit();
if (ks + 1 < nks) {
dequant_step(wsm[((u + 1) & (STAGES - 1)) * THREADS], ssm[((u + 1) & (STAGES - 1)) * THREADS], nxt);
}
wg_wait<0>();
keep(cur);
}
}
cp_wait<0>();
}
template <int MODE>
__global__ void __launch_bounds__(THREADS, 2)
gemm_kernel(const uint4* __restrict__ wq, const uint16_t* __restrict__ ws, const float* __restrict__ gs,
const __nv_bfloat16* __restrict__ act, const int* __restrict__ units, __nv_bfloat16* __restrict__ out,
int K, int n_rb, int out_ld) {
extern __shared__ __align__(1024) unsigned char smem_raw[];
const Units* U = reinterpret_cast<const Units*>(units);
int u = blockIdx.y;
if (u >= U->n) return;
int rb = blockIdx.x;
int e = U->e[u], start = U->start[u], T = U->len[u];
int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5;
int nks = K / KSTEP;
const uint4* wbase = wq + ((size_t)(e * n_rb + rb) * nks) * THREADS;
const uint16_t* sbase = ws + ((size_t)(e * n_rb + rb) * nks) * THREADS;
const __nv_bfloat16* abase = act + (size_t)start * K;
float acc[32];
#pragma unroll
for (int i = 0; i < 32; i++) acc[i] = 0.f;
int nt = (T + 7) >> 3;
switch (nt) {
case 1: mainloop<8>(smem_raw, wbase, sbase, abase, K, T, acc); break;
case 2: mainloop<16>(smem_raw, wbase, sbase, abase, K, T, acc); break;
case 3: mainloop<24>(smem_raw, wbase, sbase, abase, K, T, acc); break;
case 4: mainloop<32>(smem_raw, wbase, sbase, abase, K, T, acc); break;
case 5: mainloop<40>(smem_raw, wbase, sbase, abase, K, T, acc); break;
case 6: mainloop<48>(smem_raw, wbase, sbase, abase, K, T, acc); break;
case 7: mainloop<56>(smem_raw, wbase, sbase, abase, K, T, acc); break;
default: mainloop<64>(smem_raw, wbase, sbase, abase, K, T, acc); break;
}
float scale = gs[e] * 16384.0f;
int g = lane >> 2, t2 = (lane & 3) * 2;
if (MODE == 1) {
int col = rb * 64 + wi * 8 + g;
int o = col & 63;
int lcol = (col & ~63) + ((o >> 2) & 3) * 16 + ((o >> 1) & 1) * 8 + (o >> 4) * 2 + (o & 1);
#pragma unroll
for (int j = 0; j < 8; j++) {
if (j < nt) {
#pragma unroll
for (int q = 0; q < 2; q++) {
int tok = j * 8 + t2 + q;
if (tok < T) {
float gt = acc[j * 4 + q] * scale, up = acc[j * 4 + 2 + q] * scale;
float h = gt / (1.f + __expf(-gt)) * up;
out[(size_t)(start + tok) * out_ld + lcol] = __float2bfloat16(h);
}
}
}
}
} else {
int col = rb * 128 + wi * 16 + g;
#pragma unroll
for (int j = 0; j < 8; j++) {
if (j < nt) {
#pragma unroll
for (int q = 0; q < 4; q++) {
int tok = j * 8 + t2 + (q & 1);
int cc = col + (q >> 1) * 8;
if (tok < T) out[(size_t)(start + tok) * out_ld + cc] = __float2bfloat16(acc[j * 4 + q] * scale);
}
}
}
}
}
__global__ void finalize_kernel(const __nv_bfloat16* __restrict__ y, const int* __restrict__ pos_of_route,
const float* __restrict__ topk_w, const float* __restrict__ nw,
__nv_bfloat16* __restrict__ out, int H, float eps) {
int t = blockIdx.x, tid = threadIdx.x;
__shared__ float red[16][8];
float o[8];
#pragma unroll
for (int i = 0; i < 8; i++) o[i] = 0.f;
float wn[8];
{
float4 a = reinterpret_cast<const float4*>(nw)[tid * 2], b = reinterpret_cast<const float4*>(nw)[tid * 2 + 1];
wn[0] = a.x; wn[1] = a.y; wn[2] = a.z; wn[3] = a.w; wn[4] = b.x; wn[5] = b.y; wn[6] = b.z; wn[7] = b.w;
}
float v[8][8];
float ss[8];
int any = 0;
#pragma unroll
for (int s = 0; s < 8; s++) {
int p = pos_of_route[t * 8 + s];
ss[s] = 0.f;
if (p >= 0) {
uint4 raw = reinterpret_cast<const uint4*>(y + (size_t)p * H)[tid];
const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
for (int i = 0; i < 8; i++) {
v[s][i] = __bfloat162float(h[i]) * wn[i];
ss[s] += v[s][i] * v[s][i];
}
any |= 1 << s;
} else {
#pragma unroll
for (int i = 0; i < 8; i++) v[s][i] = 0.f;
}
}
#pragma unroll
for (int s = 0; s < 8; s++) {
float x = ss[s];
for (int o2 = 16; o2 > 0; o2 >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o2);
if ((tid & 31) == 0) red[tid >> 5][s] = x;
}
__syncthreads();
float inv[8];
#pragma unroll
for (int s = 0; s < 8; s++) {
float x = 0.f;
for (int i = 0; i < 16; i++) x += red[i][s];
inv[s] = ((any >> s) & 1) ? topk_w[t * 8 + s] * rsqrtf(x / H + eps) : 0.f;
}
#pragma unroll
for (int s = 0; s < 8; s++)
#pragma unroll
for (int i = 0; i < 8; i++) o[i] += v[s][i] * inv[s];
uint4 res;
__nv_bfloat16* rh = reinterpret_cast<__nv_bfloat16*>(&res);
#pragma unroll
for (int i = 0; i < 8; i++) rh[i] = __float2bfloat16(o[i]);
reinterpret_cast<uint4*>(out + (size_t)t * H)[tid] = res;
}
void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topk_w, torch::Tensor w13q, torch::Tensor w13s,
torch::Tensor gs13, torch::Tensor w2q, torch::Tensor w2s, torch::Tensor gs2, torch::Tensor nw,
torch::Tensor route_of_pos, torch::Tensor pos_of_route, torch::Tensor units, torch::Tensor xs,
torch::Tensor inter, torch::Tensor y, torch::Tensor out, torch::Tensor local_start, int64_t max_units,
torch::Tensor pre_w, double pre_eps) {
auto stream = at::cuda::getCurrentCUDAStream();
int M = x.size(0), H = x.size(1);
int I = inter.size(1);
int R = M * 8;
route_kernel<<<1, 1024, 0, stream>>>(ids.data_ptr<int>(), R, local_start.data_ptr<int>(), route_of_pos.data_ptr<int>(),
pos_of_route.data_ptr<int>(), units.data_ptr<int>());
gather_kernel<<<R, 512, 0, stream>>>((const __nv_bfloat16*)x.data_ptr(), route_of_pos.data_ptr<int>(),
units.data_ptr<int>(), (__nv_bfloat16*)xs.data_ptr(), H, pre_w.data_ptr<float>(),
(float)pre_eps);
size_t smem = sizeof(Smem);
static bool init = false;
if (!init) {
cudaFuncSetAttribute(gemm_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
cudaFuncSetAttribute(gemm_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
init = true;
}
int nrb1 = 2 * I / 128, nrb2 = H / 128;
gemm_kernel<1><<<dim3(nrb1, max_units), THREADS, smem, stream>>>(
(const uint4*)w13q.data_ptr(), (const uint16_t*)w13s.data_ptr(), gs13.data_ptr<float>(),
(const __nv_bfloat16*)xs.data_ptr(), units.data_ptr<int>(), (__nv_bfloat16*)inter.data_ptr(), H, nrb1, I);
gemm_kernel<2><<<dim3(nrb2, max_units), THREADS, smem, stream>>>(
(const uint4*)w2q.data_ptr(), (const uint16_t*)w2s.data_ptr(), gs2.data_ptr<float>(),
(const __nv_bfloat16*)inter.data_ptr(), units.data_ptr<int>(), (__nv_bfloat16*)y.data_ptr(), I, nrb2, H);
finalize_kernel<<<M, H / 8, 0, stream>>>((const __nv_bfloat16*)y.data_ptr(), pos_of_route.data_ptr<int>(),
topk_w.data_ptr<float>(), nw.data_ptr<float>(),
(__nv_bfloat16*)out.data_ptr(), H, 1e-8f);
}
""".replace("WGMMA_FNS", _wgmma_fns())

OWN_MOE_CPP = r"""
void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topk_w, torch::Tensor w13q, torch::Tensor w13s,
                 torch::Tensor gs13, torch::Tensor w2q, torch::Tensor w2s, torch::Tensor gs2, torch::Tensor nw,
                 torch::Tensor route_of_pos, torch::Tensor pos_of_route, torch::Tensor units, torch::Tensor xs,
                 torch::Tensor inter, torch::Tensor y, torch::Tensor out, torch::Tensor local_start, int64_t max_units,
                 torch::Tensor pre_w, double pre_eps);
"""


_own_ext = None


def _own_module():
    global _own_ext
    if _own_ext is None:
        _own_ext = load_inline(
            name="okc_moe_own_s37_v1ef_x3", cpp_sources=OWN_MOE_CPP, cuda_sources=OWN_MOE_SRC, functions=["moe_forward"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-lineinfo"],
            verbose=False)
    return _own_ext



_ELEM = [(0, 0), (0, 1), (8, 0), (8, 1), (0, 2), (0, 3), (8, 2), (8, 3)]
_DQ_TARGET = {0: (6, 22), 1: (7, 23), 2: (8, 24), 3: (15, 31)}
_DQ_SRC_OF_TARGET = [
    {t: t for t in (6, 7, 8, 15, 22, 23, 24, 31)},
    {t: t - 4 for t in (6, 7, 8, 15, 22, 23, 24, 31)},
    {t: (t + 6) % 32 for t in (6, 7, 8, 15, 22, 23, 24, 31)},
    {6: 0, 7: 1, 15: 9, 22: 16, 23: 17, 31: 25, 8: 10, 24: 26},
]
_DQ_SRC = [[_DQ_SRC_OF_TARGET[i // 2][_DQ_TARGET[cb][i % 2]] for cb in range(4)] for i in range(8)]
assert sorted(b for e in _DQ_SRC for b in e) == list(range(32))


def _tile_rows(mode, n_rows, device):
    """[n_rb, warp (8), 16] global weight row of each tile row."""
    r16 = torch.arange(16, device=device)
    w = torch.arange(8, device=device).view(1, -1, 1)
    if mode == 1:
        half = n_rows // 2
        nrb = half // 64
        rb = torch.arange(nrb, device=device).view(-1, 1, 1)
        return rb * 64 + w * 8 + (r16 % 8).view(1, 1, -1) + (r16 // 8).view(1, 1, -1) * half
    nrb = n_rows // 128
    rb = torch.arange(nrb, device=device).view(-1, 1, 1)
    return rb * 128 + w * 16 + r16.view(1, 1, -1)


def _index_maps(mode, n_rows, K, device):
    rows = _tile_rows(mode, n_rows, device)
    nrb = rows.shape[0]
    nks = K // 64
    lane = torch.arange(32, device=device)
    g, t = lane // 4, lane % 4
    nib_r = torch.tensor([_ELEM[j][0] for j in range(8)], device=device)
    nib_k = torch.tensor([_ELEM[j][1] for j in range(8)], device=device)
    i_rb = torch.arange(nrb, device=device).view(-1, 1, 1, 1, 1, 1)
    i_w = torch.arange(8, device=device).view(1, 1, -1, 1, 1, 1)
    i_r = g.view(1, 1, 1, -1, 1, 1) + nib_r.view(1, 1, 1, 1, 1, -1)
    row = rows[i_rb, i_w, i_r]
    k = (torch.arange(nks, device=device).view(1, -1, 1, 1, 1, 1) * 64
         + 16 * t.view(1, 1, 1, -1, 1, 1)
         + 4 * torch.arange(4, device=device).view(1, 1, 1, 1, -1, 1) + nib_k.view(1, 1, 1, 1, 1, -1))
    code_map = (row * K + k).reshape(-1)
    j_rb = torch.arange(nrb, device=device).view(-1, 1, 1, 1, 1)
    j_w = torch.arange(8, device=device).view(1, 1, -1, 1, 1)
    j_r = g.view(1, 1, 1, -1, 1) + 8 * torch.arange(2, device=device).view(1, 1, 1, 1, -1)
    srow = rows[j_rb, j_w, j_r]
    kb = torch.arange(nks, device=device).view(1, -1, 1, 1, 1) * 4 + t.view(1, 1, 1, -1, 1)
    scale_map = (srow * (K // 16) + kb).reshape(-1)
    return code_map, scale_map


def _dq_xor3(w):
    """Register 3 as ((q << 6) ^ (q >> 2)) & T (8 ops per word instead of 9; a88-s223): re-solve its 8 source bits
    {0, 1, 9, 10, 16, 17, 25, 26} so each XOR gives the bit _DQ_SRC put there (the other registers' bits stay)."""
    b = lambda i: (w >> i) & 1  # noqa: E731
    q25 = b(25)
    q17 = b(17) ^ q25
    q9 = b(9) ^ q17
    q1 = b(1) ^ q9
    q0 = b(0) ^ b(8)
    q10 = b(10) ^ b(2)
    q16 = b(16) ^ b(24)
    q26 = b(26) ^ b(18)
    m = sum(1 << i for i in (0, 1, 9, 10, 16, 17, 25, 26))
    return ((w & ~m) | q0 | (q1 << 1) | (q9 << 9) | (q10 << 10) | (q16 << 16) | (q17 << 17) | (q25 << 25)
            | (q26 << 26))


def _prepack(wq, wsf, maps):
    """wq uint8 [E, R, K/2], wsf e4m3 [E, R, K/16] -> int32 codes [E, *], uint8 scales [E, *]."""
    E = wq.shape[0]
    code_map, scale_map = maps
    src = torch.tensor(_DQ_SRC, device=wq.device, dtype=torch.int64)
    cbit = torch.arange(4, device=wq.device, dtype=torch.int64)
    outq, outs = [], []
    for e in range(E):
        p = wq[e].reshape(-1)
        codes = torch.stack((p & 0xF, p >> 4), dim=-1).reshape(-1)
        c = codes[code_map].view(-1, 8, 1).to(torch.int64)
        word = _dq_xor3((((c >> cbit) & 1) << src).sum((1, 2)))
        word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
        outq.append(word)
        outs.append(wsf[e].view(torch.uint8).reshape(-1)[scale_map])
        del codes, c
    return torch.stack(outq), torch.stack(outs)


def _scales_fast_ok(sf):
    b = sf.view(torch.uint8)
    return bool(((b & 0x80) == 0).all()) and bool(((b & 0x78) != 0).all())


_own_module()


FUSED_THREADS = 256
FUSED_SCHED_INTS = 3 + MAX_UNITS
FUSED_MIN_TOKENS = 16

V6_P1 = True

FUSED_MOE_SRC = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAException.h>
#include <stdint.h>
PDL_FNS
#ifndef A146_MASK
#define A146_MASK 0
#endif
#ifndef A146_PRB
#define A146_PRB 0
#endif
#ifndef A151_ORD
#define A151_ORD 0
#endif
#ifndef A151_FREE
#define A151_FREE 0
#endif
#ifndef NT_MAX
#define NT_MAX 64
#endif
#define THREADS 256
#ifndef VCTA
#define VCTA 1
#endif
#ifndef VC_DUP
#define VC_DUP 0
#endif
#ifndef NT16
#define NT16 0
#endif
#if NT16 && NT_MAX != 32
#error "NT16 needs NT_MAX 32"
#endif
#define KSTEP 64
#define STAGES 8
#define LOCAL 32
#define MAX_UNITS 128
#ifndef MOE_BIG
#define MOE_BIG 0
#endif
#ifndef MOE_PDL
#define MOE_PDL 0
#endif
#define CTA_THREADS (VCTA * (THREADS + (MOE_BIG ? 64 : 32)) + (A146_MASK ? 32 : 0))
#if VCTA > 1 && MOE_BIG
#error "VCTA 2 needs MOE_BIG 0"
#endif
#if VCTA > 1 && A146_MASK
#error "a151 masks (A146_MASK) are written for VCTA 1"
#endif
#ifndef MOE_SPLIT
#define MOE_SPLIT 0
#endif
#ifndef SPLIT_LF
#define SPLIT_LF 0
#endif
#ifndef SPLIT_CYC
#define SPLIT_CYC 1
#endif
#ifndef SPLIT_STUB
#define SPLIT_STUB 0
#endif
#ifndef SPLIT_REM_LO
#define SPLIT_REM_LO 24
#endif
#ifndef SPLIT_REM_HI
#define SPLIT_REM_HI 200
#endif
#define RPW_REG 8
#define MOE_GRP 2
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
uint32_t d;
asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
return d;
}
__device__ __forceinline__ void dequant8(uint32_t q, uint32_t* r) {
const uint32_t T = 0x81C081C0u;
r[0] = q & T;
r[1] = (q << 4) & T;
r[2] = __funnelshift_r(q, q, 6) & T;
r[3] = ((q << 6) ^ (q >> 2)) & T;
}
__device__ __forceinline__ uint32_t scale_splat(uint32_t w, uint32_t sel) {
uint32_t x = __byte_perm(w, 0, sel);
return x * 16u + ((232u << 7) | (232u << 23));
}
WGMMA_FNS
struct Units {
int n;
int total;
int e[MAX_UNITS];
int start[MAX_UNITS];
int len[MAX_UNITS];
};
template <int N>
__device__ __forceinline__ void wgmma_n(float* d, const uint32_t* a, uint64_t desc);
#define WG_SPEC(n) template <> __device__ __forceinline__ void wgmma_n<n>(float* d, const uint32_t* a, uint64_t desc) { wgmma_n##n(d, a, desc); }
WG_SPEC(8) WG_SPEC(16) WG_SPEC(24) WG_SPEC(32) WG_SPEC(40) WG_SPEC(48) WG_SPEC(56) WG_SPEC(64)
__device__ __forceinline__ uint32_t hmul2_lo(uint32_t a, uint32_t s) {
uint32_t d;
asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\nmov.b32 %0, {l, l};\nmul.rn.bf16x2 %0, %1, %0;\n}\n" : "=&r"(d) : "r"(a), "r"(s));
return d;
}
__device__ __forceinline__ uint32_t hmul2_hi(uint32_t a, uint32_t s) {
uint32_t d;
asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\nmov.b32 %0, {h, h};\nmul.rn.bf16x2 %0, %1, %0;\n}\n" : "=&r"(d) : "r"(a), "r"(s));
return d;
}
__device__ __forceinline__ void dequant_step(uint4 wv, uint32_t sv, uint32_t (*a)[4]) {
const uint32_t s2 = scale_splat(sv, 0x4140);
const uint32_t wa[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
for (int kt = 0; kt < 4; kt++) {
dequant8(wa[kt], a[kt]);
a[kt][0] = hmul2_lo(a[kt][0], s2);
a[kt][2] = hmul2_lo(a[kt][2], s2);
a[kt][1] = hmul2_hi(a[kt][1], s2);
a[kt][3] = hmul2_hi(a[kt][3], s2);
}
}
__device__ __forceinline__ void keep(uint32_t (*a)[4]) {
#pragma unroll
for (int kt = 0; kt < 4; kt++)
asm volatile("" : "+r"(a[kt][0]), "+r"(a[kt][1]), "+r"(a[kt][2]), "+r"(a[kt][3]));
}
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
asm volatile(
"{\n.reg .pred p;\nWAIT:\n"
"mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
"@!p bra WAIT;\n}\n" ::"r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ uint64_t evict_first_policy() {
uint64_t pol;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
return pol;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma_2d(uint32_t dst, const CUtensorMap* map, int x, int y, uint32_t bar) {
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
::"r"(dst), "l"(map), "r"(x), "r"(y), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma_3d(uint32_t dst, const CUtensorMap* map, int x, int y, int z, uint32_t bar) {
asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];\n"
::"r"(dst), "l"(map), "r"(x), "r"(y), "r"(z), "r"(bar) : "memory");
}
__device__ __forceinline__ void consumer_sync() {
asm volatile("bar.sync %0, %1;\n" ::"r"(VCTA > 1 && threadIdx.x >= THREADS ? 3 : 1), "n"(THREADS) : "memory");
}
#define NKS 64
#define XB (NT_MAX * KSTEP * 2)
#define WS_BYTES (THREADS * 18)
#define OFF_W (STAGES * XB)
#define OFF_BAR (OFF_W + STAGES * WS_BYTES)
#define BAR_FULL 0
#define BAR_EMPTY (STAGES * 8)
#define BAR_TFULL (2 * STAGES * 8)
#define BAR_TEMPTY (2 * STAGES * 8 + 16)
#define OFF_TINFO (OFF_BAR + 2 * STAGES * 8 + 32)
#define SMEM_BYTES (OFF_TINFO + (MOE_SPLIT ? 64 : 32) + 1024)
#define TINFO_INTS (MOE_SPLIT ? 8 : 4)
#define GROUP_BYTES (((SMEM_BYTES - 1024) + 1023) & ~1023)
#define SMEM_TOTAL (VCTA == 1 ? SMEM_BYTES : VCTA * GROUP_BYTES + 1024)
struct ActMaps {
CUtensorMap m[8];
};
struct TileDesc {
int mode, u, rb, ks0, nks, j, p;
};
__device__ __forceinline__ TileDesc decode_tile(int tile, int n1, int ntiles, int nrb1, int nrb2, int L, int S) {
TileDesc d;
d.ks0 = 0;
d.nks = NKS;
d.j = -1;
d.p = 0;
const int nw = ntiles - L;
if (MOE_SPLIT && tile >= nw && tile < nw + L * S) {
const int q = tile - nw, j = q / S, p = q - j * S, t2 = nw + j - n1;
d.mode = 2; d.u = t2 / nrb2; d.rb = t2 - d.u * nrb2; d.j = j; d.p = p; d.nks = NKS / S; d.ks0 = p * (NKS / S);
}
else if (tile >= ntiles) { d.mode = 0; d.u = d.rb = 0; }
else if (tile < n1) {
d.mode = 1; d.u = tile / nrb1; d.rb = tile - d.u * nrb1;
#if A151_ORD
const int nu = n1 / nrb1;
const int tw = A151_ORD == 1 ? n1 : A151_ORD == 2 ? (int)gridDim.x : 2 * (int)gridDim.x;
const int ut = max(0, (n1 - tw) / nrb1);
const int t0 = ut * nrb1, ntu = nu - ut;
if (tile >= t0) { const int q = tile - t0; d.rb = q / ntu; d.u = ut + (q - d.rb * ntu); }
#endif
}
else { const int t2 = tile - n1; d.mode = 2; d.u = t2 / nrb2; d.rb = t2 - d.u * nrb2; }
return d;
}
#ifndef S5
#define S5 0
#endif
#if S5
#if STAGES != 8 || MOE_GRP != 2
#error "S5 needs STAGES 8, GRP 2"
#endif
#define S5_M 0x001F001Fu
#define S5_C (((0x50u << 4) + (232u << 7)) * 0x10001u)
#define S5_GB (2 * THREADS * 16 + THREADS * 4)
#define S5_PASS (4 * 2 * THREADS * 16 + 3 * THREADS * 4)
__device__ __forceinline__ uint32_t s5_word(const unsigned char* smem, int q, int tid) {
return *reinterpret_cast<const uint32_t*>(smem + OFF_W + q * (2 * WS_BYTES) + 2 * THREADS * 16 + tid * 4);
}
__device__ __forceinline__ uint32_t s5_field(uint32_t w, int f, uint32_t add) {
if (f == 0) {
uint32_t r;
asm("mad.lo.u32 %0, %1, 16, %2;" : "=r"(r) : "r"(w & S5_M), "r"(add));
return r;
}
return ((w & (S5_M << (5 * f))) >> (5 * f - 4)) + add;
}
__device__ __forceinline__ uint32_t s5_pair(const unsigned char* smem, int un, int tid, uint32_t& w, uint32_t& base,
bool first) {
const int j = un + 1;
if (un == 0 || j % 3 == 0) w = s5_word(smem, j / 3, tid);
if (first || un == 0) base = s5_field(w, 0, S5_C);
return s5_field(w, j % 3, base);
}
__device__ __forceinline__ const uint4* s5_codes(const unsigned char* smem, int un, int tid) {
return reinterpret_cast<const uint4*>(smem + OFF_W + (un >> 1) * (2 * WS_BYTES) + (un & 1) * (THREADS * 16)) + tid;
}
__device__ __forceinline__ void dequant_step_s2(uint4 wv, uint32_t s2, uint32_t (*a)[4]) {
const uint32_t wa[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
for (int kt = 0; kt < 4; kt++) {
dequant8(wa[kt], a[kt]);
a[kt][0] = hmul2_lo(a[kt][0], s2);
a[kt][2] = hmul2_lo(a[kt][2], s2);
a[kt][1] = hmul2_hi(a[kt][1], s2);
a[kt][3] = hmul2_hi(a[kt][3], s2);
}
}
#endif
template <int N, int GRP>
__device__ __forceinline__ void mainloop(uint32_t sb, const unsigned char* smem, float* acc, int nks, uint32_t ph0) {
const int tid = threadIdx.x & (THREADS - 1);
const uint4* wsm = reinterpret_cast<const uint4*>(smem + OFF_W) + tid;
const uint16_t* ssm = reinterpret_cast<const uint16_t*>(smem + OFF_W + THREADS * 16) + tid;
const uint32_t full0 = sb + OFF_BAR + BAR_FULL, empty0 = sb + OFF_BAR + BAR_EMPTY;
uint32_t aA[4][4], aB[4][4];
mbar_wait(full0, ph0);
#if S5
uint32_t s5w, s5b;
{ const uint32_t s2 = s5_pair(smem, 0, tid, s5w, s5b, true); dequant_step_s2(*s5_codes(smem, 0, tid), s2, aA); }
#else
dequant_step(wsm[0], ssm[0], aA);
#endif
const uint64_t desc0 = ((uint64_t)(1024 >> 4) << 32) | (1ull << 62) | (uint64_t)((sb & 0x3FFFF) >> 4);
#pragma unroll 1
for (int ks0 = 0; ks0 < nks; ks0 += STAGES) {
const uint32_t ph = ph0 ^ ((ks0 / STAGES) & 1);
#pragma unroll
for (int u = 0; u < STAGES; u++) {
uint32_t (*cur)[4] = (u & 1) ? aB : aA;
uint32_t (*nxt)[4] = (u & 1) ? aA : aB;
wg_fence();
#pragma unroll
for (int kt = 0; kt < 4; kt++)
wgmma_n<N>(acc, cur[kt], desc0 + (uint64_t)(((GRP == 2 ? (u & ~1) * XB + (u & 1) * N * 128 : u * XB) + kt * 32) >> 4));
wg_commit();
if (u + 1 < STAGES || ks0 + STAGES < nks) {
const int un = (u + 1) & (STAGES - 1);
if ((un & (GRP - 1)) == 0) mbar_wait(full0 + un * 8, (u + 1 < STAGES) ? ph : ph ^ 1);
#if S5
const uint32_t s2 = s5_pair(smem, un, tid, s5w, s5b, false);
dequant_step_s2(*s5_codes(smem, un, tid), s2, nxt);
#else
dequant_step(wsm[un * (WS_BYTES / 16)], ssm[un * (WS_BYTES / 2)], nxt);
#endif
}
wg_wait<0>();
keep(cur);
if (u % GRP == GRP - 1) mbar_arrive(empty0 + u * 8);
}
}
}
__device__ __forceinline__ void mma_bf16(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t* r) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
template <int N, int GRP>
__device__ __forceinline__ void mainloop_mma(uint32_t sb, const unsigned char* smem, float* acc, int nks, uint32_t ph0) {
constexpr int NB = N / 8;
const int tid = threadIdx.x & (THREADS - 1), lane = tid & 31;
const uint4* wsm = reinterpret_cast<const uint4*>(smem + OFF_W) + tid;
const uint16_t* ssm = reinterpret_cast<const uint16_t*>(smem + OFF_W + THREADS * 16) + tid;
const uint32_t full0 = sb + OFF_BAR + BAR_FULL, empty0 = sb + OFF_BAR + BAR_EMPTY;
const int r8 = lane & 7, m = lane >> 3;
const uint32_t boff0 = r8 * 128 + ((m ^ r8) << 4), boff1 = r8 * 128 + (((m + 4) ^ r8) << 4);
uint4 wv[2];
uint32_t sv[2], bf[2][NB][8];
#if S5
uint32_t s5w, s5b;
#endif
auto load = [&](int s, int b, bool first) {
const uint32_t base = sb + (GRP == 2 ? (s & ~1) * XB + (s & 1) * N * 128 : s * XB);
#if S5
wv[b] = *s5_codes(smem, s, tid);
sv[b] = s5_pair(smem, s, tid, s5w, s5b, first);
#else
wv[b] = wsm[s * (WS_BYTES / 16)];
sv[b] = ssm[s * (WS_BYTES / 2)];
#endif
#pragma unroll
for (int nb = 0; nb < NB; nb++) {
ldsm_x4(base + nb * 1024 + boff0, bf[b][nb]);
ldsm_x4(base + nb * 1024 + boff1, bf[b][nb] + 4);
}
};
mbar_wait(full0, ph0);
load(0, 0, true);
#pragma unroll 1
for (int ks0 = 0; ks0 < nks; ks0 += STAGES) {
const uint32_t ph = ph0 ^ ((ks0 / STAGES) & 1);
#pragma unroll
for (int u = 0; u < STAGES; u++) {
const int c = u & 1;
uint32_t a[4][4];
#if S5
dequant_step_s2(wv[c], sv[c], a);
#else
dequant_step(wv[c], sv[c], a);
#endif
#pragma unroll
for (int kt = 0; kt < 4; kt++)
#pragma unroll
for (int nb = 0; nb < NB; nb++) mma_bf16(acc + nb * 4, a[kt], bf[c][nb][2 * kt], bf[c][nb][2 * kt + 1]);
if (u % GRP == GRP - 1) mbar_arrive(empty0 + u * 8);
if (u + 1 < STAGES || ks0 + STAGES < nks) {
const int un = (u + 1) & (STAGES - 1);
if ((un & (GRP - 1)) == 0) mbar_wait(full0 + un * 8, (u + 1 < STAGES) ? ph : ph ^ 1);
load(un, c ^ 1, false);
}
}
}
}
__device__ __forceinline__ void spin_until_geq(const int* p, int v);
template <int MODE, int GRP, int NTM = NT_MAX>
__device__ __forceinline__ bool gemm_tile(uint32_t sb, const unsigned char* smem, const float* __restrict__ gs,
const Units* __restrict__ U, int u, int rb, int nks, uint32_t ph0,
__nv_bfloat16* __restrict__ out, int out_ld, int pj = -1, int pp = 0, int S = 1,
float* __restrict__ ws = nullptr, int* __restrict__ flags = nullptr) {
int e = U->e[u], start = U->start[u], T = U->len[u];
int tid = threadIdx.x & (THREADS - 1), lane = tid & 31, wi = tid >> 5;
float acc[NTM / 2];
#pragma unroll
for (int i = 0; i < NTM / 2; i++) acc[i] = 0.f;
int nt = (T + 7) >> 3;
constexpr int QN = NTM == 16 ? 2 : 4;
if constexpr (NTM == 16) {
if (nt == 1) mainloop_mma<8, GRP>(sb, smem, acc, nks, ph0);
else mainloop_mma<16, GRP>(sb, smem, acc, nks, ph0);
} else {
switch (nt) {
case 1: mainloop_mma<8, GRP>(sb, smem, acc, nks, ph0); break;
case 2: mainloop_mma<16, GRP>(sb, smem, acc, nks, ph0); break;
case 3: mainloop<24, GRP>(sb, smem, acc, nks, ph0); break;
#if NT_MAX == 64
case 4: mainloop<32, GRP>(sb, smem, acc, nks, ph0); break;
case 5: mainloop<40, GRP>(sb, smem, acc, nks, ph0); break;
case 6: mainloop<48, GRP>(sb, smem, acc, nks, ph0); break;
case 7: mainloop<56, GRP>(sb, smem, acc, nks, ph0); break;
default: mainloop<64, GRP>(sb, smem, acc, nks, ph0); break;
#else
default: mainloop<32, GRP>(sb, smem, acc, nks, ph0); break;
#endif
}
}
#if MOE_SPLIT
if (MODE == 2 && pj >= 0) {
float4* wsb = reinterpret_cast<float4*>(ws);
#if SPLIT_STUB
if (pp < S - 1) return false;
#if SPLIT_STUB == 1
if (tid == 0) { spin_until_geq(flags + pj, S - 1); flags[pj] = 0; }
consumer_sync();
#else
if (tid == 0) flags[pj] = 0;
#endif
#else
if (pp < S - 1) {
#pragma unroll
for (int q = 0; q < QN; q++)
if (q < nt)
__stcg(wsb + ((size_t)(pj * S + pp) * 4 + q) * THREADS + tid,
make_float4(acc[q * 4], acc[q * 4 + 1], acc[q * 4 + 2], acc[q * 4 + 3]));
return false;
}
if (tid == 0) { spin_until_geq(flags + pj, S - 1); flags[pj] = 0; }
consumer_sync();
float tot[QN * 4];
#pragma unroll
for (int i = 0; i < QN * 4; i++) tot[i] = 0.f;
for (int q2 = 0; q2 < S - 1; q2++) {
#pragma unroll
for (int q = 0; q < QN; q++)
if (q < nt) {
const float4 v = __ldcg(wsb + ((size_t)(pj * S + q2) * 4 + q) * THREADS + tid);
tot[q * 4] += v.x; tot[q * 4 + 1] += v.y; tot[q * 4 + 2] += v.z; tot[q * 4 + 3] += v.w;
}
}
#pragma unroll
for (int i = 0; i < QN * 4; i++) acc[i] = tot[i] + acc[i];
#endif
}
#endif
float scale = gs[e] * 16384.0f;
int g = lane >> 2, t2 = (lane & 3) * 2;
if (MODE == 1) {
int col = rb * 64 + wi * 8 + g;
int o = col & 63;
int lcol = (col & ~63) + ((o >> 2) & 3) * 16 + ((o >> 1) & 1) * 8 + (o >> 4) * 2 + (o & 1);
#pragma unroll
for (int j = 0; j < NTM / 8; j++) {
if (j < nt) {
#pragma unroll
for (int q = 0; q < 2; q++) {
int tok = j * 8 + t2 + q;
if (tok < T) {
float gt = acc[j * 4 + q] * scale, up = acc[j * 4 + 2 + q] * scale;
float h = gt / (1.f + __expf(-gt)) * up;
out[(size_t)(start + tok) * out_ld + lcol] = __float2bfloat16(h);
}
}
}
}
} else {
int col = rb * 128 + wi * 16 + g;
#pragma unroll
for (int j = 0; j < NTM / 8; j++) {
if (j < nt) {
#pragma unroll
for (int q = 0; q < 4; q++) {
int tok = j * 8 + t2 + (q & 1);
int cc = col + (q >> 1) * 8;
if (tok < T) out[(size_t)(start + tok) * out_ld + cc] = __float2bfloat16(acc[j * 4 + q] * scale);
}
}
}
}
return true;
}
__device__ __forceinline__ uint32_t norm_pair(uint32_t v, float r, const float* w) {
const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v));
__nv_bfloat162 o = __floats2bfloat162_rn(f.x * r * __ldg(w), f.y * r * __ldg(w + 1));
return *reinterpret_cast<uint32_t*>(&o);
}
__device__ __forceinline__ int ld_acquire(const int* p) {
int v;
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
return v;
}
#define Q_HEAD 0
#define Q_GATHER 1
#define Q_EXIT 2
#define Q_DONE 3
#define SCHED_INTS (Q_DONE + MAX_UNITS)
#define MAX_GP 32
#if MOE_BIG
#define ROUTE_ID(e)                                                            \
int e = -1;                                                                  \
_Pragma("unroll") for (int q = 0; q < RPW_REG; q++) if (j == j0 + q) e = ev[q]; \
if (j >= j0 + RPW_REG) e = r < R ? __ldg(ids + r) - local_start : -1
#else
#define ROUTE_ID(e) int e = r < R ? __ldg(ids + r) - local_start : -1
#endif
struct RouteSmem {
int wc[8][LOCAL];
int off[LOCAL + 1];
Units u;
int my_tok[VCTA * MAX_GP];
float red[VCTA * 8];
#if MOE_BIG
int rel[2];
#endif
int last;
};
__device__ __forceinline__ void spin_until_geq(const int* p, int v) {
int n = 0;
while (ld_acquire(p) < v) {
__nanosleep(64);
if (++n > (1 << 25)) __trap();
}
}
#define Q_MASK 4
__device__ __forceinline__ unsigned long long ld_acquire64(const unsigned long long* p) {
unsigned long long v;
asm volatile("ld.acquire.gpu.global.b64 %0, [%1];\n" : "=l"(v) : "l"(p) : "memory");
return v;
}
template <int GRP>
__device__ __forceinline__ void act_loop(uint32_t sb, int* __restrict__ sched, const Units* __restrict__ U, int total,
const ActMaps* maps1, const ActMaps* maps2, volatile int* tinfo) {
static_assert(GRP == 2, "a146 act thread: stage pairs only");
const uint32_t full0 = sb + OFF_BAR + BAR_FULL, empty0 = sb + OFF_BAR + BAR_EMPTY;
const uint32_t tfull0 = sb + OFF_BAR + BAR_TFULL, tempty0 = sb + OFF_BAR + BAR_TEMPTY;
const unsigned long long* masks = reinterpret_cast<const unsigned long long*>(sched + Q_MASK);
int slot = 0;
uint32_t tpar = 0, par = 1;
bool gathered = false;
for (;;) {
mbar_wait(tfull0 + slot * 8, tpar);
const int mode = tinfo[slot * TINFO_INTS + 0], u = tinfo[slot * TINFO_INTS + 1];
const int nks = tinfo[slot * TINFO_INTS + 3];
#if MOE_SPLIT
const int ks0 = tinfo[slot * TINFO_INTS + 5] * nks;
#else
const int ks0 = 0;
#endif
mbar_arrive(tempty0 + slot * 8);
if (++slot == 2) { slot = 0; tpar ^= 1; }
if (mode == 0) break;
const bool g1 = mode == 1;
const int start = U->start[u], T = U->len[u];
const int nt = min((T + 7) >> 3, 8);
const CUtensorMap* map = g1 ? &maps1->m[nt - 1] : &maps2->m[nt - 1];
unsigned long long have = ~0ull;
if (g1) {
if (!gathered) {
spin_until_geq(&sched[Q_GATHER], total);
asm volatile("fence.proxy.async.global;\n" ::: "memory");
gathered = true;
}
} else {
have = ld_acquire64(masks + u);
asm volatile("fence.proxy.async.global;\n" ::: "memory");
}
#pragma unroll 1
for (int ks = 0; ks < nks; ks += 2) {
const int s = ks & (STAGES - 1);
mbar_wait(empty0 + (s + 1) * 8, par);
fence_async_smem();
const unsigned long long need = (A151_FREE && !g1) ? 0ull : A146_MASK == 2 ? ~0ull : 3ull << (ks0 + ks);
if ((have & need) != need) {
int n = 0;
#if A146_PRB
const unsigned long long t0 = prb_gt();
#endif
do {
__nanosleep(32);
if (++n > (1 << 25)) __trap();
have = ld_acquire64(masks + u);
} while ((have & need) != need);
#if A146_PRB
{
unsigned long long* pr = g_prb + blockIdx.x * 8;
const unsigned long long dt = prb_gt() - t0;
pr[0] += dt; pr[1] = pr[1] > dt ? pr[1] : dt; pr[2] += 1;
if (tinfo[((slot + 1) & 1) * TINFO_INTS + 4] >= 0) pr[3] += dt;
}
#endif
asm volatile("fence.proxy.async.global;\n" ::: "memory");
}
tma_3d(sb + s * XB, map, 0, start, ks0 + ks, full0 + s * 8);
if (s + 2 == STAGES) par ^= 1;
}
}
}
template <int GRP>
__device__ __forceinline__ void producer_loop(uint32_t sb, int* __restrict__ sched, const Units* __restrict__ U,
int n1, int ntiles, int nrb1, int nrb2, int total,
const unsigned char* __restrict__ w13, const unsigned char* __restrict__ w2,
const ActMaps* maps1, const ActMaps* maps2, volatile int* tinfo,
int L, int S) {
const uint32_t full0 = sb + OFF_BAR + BAR_FULL, empty0 = sb + OFF_BAR + BAR_EMPTY;
const uint32_t tfull0 = sb + OFF_BAR + BAR_TFULL, tempty0 = sb + OFF_BAR + BAR_TEMPTY;
const uint64_t pol = evict_first_policy();
int slot = 0;
uint32_t tpar = 1;
uint32_t par0 = 1;
bool gathered = false;
if (MOE_SPLIT && L < 0) {
const int rem = ntiles % ((int)gridDim.x * VCTA);
L = (rem >= SPLIT_REM_LO && rem <= SPLIT_REM_HI) ? (SPLIT_LF ? rem * SPLIT_LF / 8 : -L) : 0;
}
L = MOE_SPLIT ? min(L, ntiles - n1) : 0;
for (;;) {
const TileDesc d = decode_tile(atomicAdd(&sched[Q_HEAD], 1), n1, ntiles, nrb1, nrb2, L, S);
mbar_wait(tempty0 + slot * 8, tpar);
tinfo[slot * TINFO_INTS + 0] = d.mode;
tinfo[slot * TINFO_INTS + 1] = d.u;
tinfo[slot * TINFO_INTS + 2] = d.rb;
tinfo[slot * TINFO_INTS + 3] = d.nks;
#if MOE_SPLIT
tinfo[slot * TINFO_INTS + 4] = d.j;
tinfo[slot * TINFO_INTS + 5] = d.p;
#endif
mbar_arrive(tfull0 + slot * 8);
if (++slot == 2) { slot = 0; tpar ^= 1; }
if (d.mode == 0) { pdl_trigger(); break; }
const bool g1 = d.mode == 1;
const int u = d.u, rb = d.rb;
const int e = U->e[u], start = U->start[u], T = U->len[u];
const int nt = min((T + 7) >> 3, 8);
#if S5
const unsigned char* wsrc = (g1 ? w13 + (size_t)(e * nrb1 + rb) * (NKS / 8) * S5_PASS
: w2 + (size_t)(e * nrb2 + rb) * (NKS / 8) * S5_PASS) + (size_t)(d.ks0 / 8) * S5_PASS;
#else
const unsigned char* wsrc = (g1 ? w13 + (size_t)(e * nrb1 + rb) * NKS * WS_BYTES
: w2 + (size_t)(e * nrb2 + rb) * NKS * WS_BYTES) + (size_t)d.ks0 * WS_BYTES;
#endif
const int kx0 = d.ks0 * KSTEP;
const CUtensorMap* map = g1 ? &maps1->m[nt - 1] : &maps2->m[nt - 1];
const uint32_t bytes = WS_BYTES + nt * 1024;
#pragma unroll 1
for (int s = 0; s < STAGES; s += GRP) {
mbar_wait(empty0 + (s + GRP - 1) * 8, par0);
fence_async_smem();
#if S5
{
const uint32_t gw = s == 6 ? 2 * THREADS * 16 : S5_GB;
mbar_expect_tx(full0 + s * 8, gw + GRP * nt * 1024);
bulk_g2s(sb + OFF_W + s * WS_BYTES, wsrc + (size_t)(s / 2) * S5_GB, gw, full0 + s * 8, pol);
}
#else
mbar_expect_tx(full0 + s * 8, GRP * bytes);
bulk_g2s(sb + OFF_W + s * WS_BYTES, wsrc + (size_t)s * WS_BYTES, GRP * WS_BYTES, full0 + s * 8, pol);
#endif
}
#if A146_MASK
(void)gathered; (void)start; (void)map; (void)kx0;
if (0) {
#else
if (g1) {
if (!gathered) {
spin_until_geq(&sched[Q_GATHER], total);
asm volatile("fence.proxy.async.global;\n" ::: "memory");
gathered = true;
}
} else {
#endif
spin_until_geq(&sched[Q_DONE + u], nrb1);
asm volatile("fence.proxy.async.global;\n" ::: "memory");
}
#pragma unroll 1
if (A146_MASK) {
} else if (GRP == 2) {
for (int s = 0; s < STAGES; s += 2) tma_3d(sb + s * XB, map, 0, start, d.ks0 + s, full0 + s * 8);
} else {
for (int s = 0; s < STAGES; s++) tma_2d(sb + s * XB, map, kx0 + s * KSTEP, start, full0 + s * 8);
}
uint32_t par = par0 ^ 1;
#if MOE_SPLIT && SPLIT_CYC
#pragma unroll 1
for (int kb = STAGES; kb < d.nks; kb += STAGES) {
#if S5
const unsigned char* wk = wsrc + (size_t)(kb / 8) * S5_PASS;
#else
const unsigned char* wk = wsrc + (size_t)kb * WS_BYTES;
#endif
const int xk = kx0 + kb * KSTEP;
#pragma unroll
for (int s = 0; s < STAGES; s += GRP) {
mbar_wait(empty0 + (s + GRP - 1) * 8, par);
fence_async_smem();
#if S5
{
const uint32_t gw = s == 6 ? 2 * THREADS * 16 : S5_GB;
mbar_expect_tx(full0 + s * 8, gw + GRP * nt * 1024);
bulk_g2s(sb + OFF_W + s * WS_BYTES, wk + (size_t)(s / 2) * S5_GB, gw, full0 + s * 8, pol);
}
#else
mbar_expect_tx(full0 + s * 8, GRP * bytes);
bulk_g2s(sb + OFF_W + s * WS_BYTES, wk + (size_t)s * WS_BYTES, GRP * WS_BYTES, full0 + s * 8, pol);
#endif
if (A146_MASK) {}
else if (GRP == 2) tma_3d(sb + s * XB, map, 0, start, d.ks0 + kb + s, full0 + s * 8);
else tma_2d(sb + s * XB, map, xk + s * KSTEP, start, full0 + s * 8);
}
par ^= 1;
}
#else
#pragma unroll 1
for (int ks = STAGES; ks < d.nks; ks += GRP) {
const int s = ks & (STAGES - 1);
#if S5
#error "S5 needs MOE_SPLIT and SPLIT_CYC (the per-cycle producer loop)"
#endif
mbar_wait(empty0 + (s + GRP - 1) * 8, par);
fence_async_smem();
mbar_expect_tx(full0 + s * 8, GRP * bytes);
bulk_g2s(sb + OFF_W + s * WS_BYTES, wsrc + (size_t)ks * WS_BYTES, GRP * WS_BYTES, full0 + s * 8, pol);
if (GRP == 2) tma_3d(sb + s * XB, map, 0, start, d.ks0 + ks, full0 + s * 8);
else tma_2d(sb + s * XB, map, kx0 + ks * KSTEP, start, full0 + s * 8);
if (s + GRP == STAGES) par ^= 1;
}
#endif
par0 ^= (d.nks / STAGES) & 1;
}
}
template <int GRP, int NTM = NT_MAX>
__global__ void __launch_bounds__(CTA_THREADS, VCTA == 1 ? 2 : 1)
moe_fused(const __nv_bfloat16* __restrict__ x, const int* __restrict__ ids, int R, const int* __restrict__ local_start_p,
const unsigned char* __restrict__ w13q, const float* __restrict__ gs13,
const unsigned char* __restrict__ w2q, const float* __restrict__ gs2,
const __grid_constant__ ActMaps maps1, const __grid_constant__ ActMaps maps2,
__nv_bfloat16* __restrict__ xs, __nv_bfloat16* __restrict__ inter, __nv_bfloat16* __restrict__ y,
int* __restrict__ pos_of_route, int* __restrict__ sched, int H, int I,
const float* __restrict__ pre_w, float pre_eps, float* __restrict__ skws, int* __restrict__ skflags,
int sk_L, int sk_S) {
extern __shared__ unsigned char smem_dyn[];
__shared__ RouteSmem rs;
const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
const int local_start = __ldg(local_start_p);
const uint32_t sb0 = (uint32_t)__cvta_generic_to_shared(smem_dyn);
const uint32_t pad = (1024 - (sb0 & 1023)) & 1023;
unsigned char* smem = smem_dyn + pad;
uint32_t sb = sb0 + pad;
if (tid == 0) {
for (int v = 0; v < VCTA; v++) {
const uint32_t sv = sb + v * GROUP_BYTES;
for (int s = 0; s < STAGES; s++) {
mbar_init(sv + OFF_BAR + BAR_FULL + s * 8, 1);
mbar_init(sv + OFF_BAR + BAR_EMPTY + s * 8, THREADS);
}
for (int s = 0; s < 2; s++) {
mbar_init(sv + OFF_BAR + BAR_TFULL + s * 8, 1);
mbar_init(sv + OFF_BAR + BAR_TEMPTY + s * 8, THREADS + (A146_MASK ? 1 : 0));
}
}
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
#if MOE_PDL
pdl_wait();
#endif
const int nrounds = (R + 31) >> 5, rpw = (nrounds + 7) >> 3;
const int j0 = w * rpw, j1 = w < 8 ? min(nrounds, j0 + rpw) : 0;
const unsigned lt = (1u << lane) - 1;
if (w < 8) rs.wc[w][lane] = 0;
__syncwarp();
#if MOE_BIG
int ev[RPW_REG];
#pragma unroll
for (int q = 0; q < RPW_REG; q++) {
const int r = (j0 + q) * 32 + lane;
ev[q] = (j0 + q < j1 && r < R) ? __ldg(ids + r) - local_start : -1;
}
#endif
for (int j = j0; j < j1; j++) {
int r = j * 32 + lane;
ROUTE_ID(e);
if ((unsigned)e >= LOCAL) e = -1;
unsigned m = __match_any_sync(0xffffffffu, e);
if (e >= 0 && (m & lt) == 0) rs.wc[w][e] += __popc(m);
__syncwarp();
}
__syncthreads();
int pre = 0, c = 0;
if (w < 8) {
#pragma unroll
for (int w2 = 0; w2 < 8; w2++) {
int v = rs.wc[w2][lane];
pre += w2 < w ? v : 0;
c += v;
}
}
if (w == 0) {
int incl = c;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
int v = __shfl_up_sync(0xffffffffu, incl, o);
if (lane >= o) incl += v;
}
rs.off[lane] = incl - c;
int total = __shfl_sync(0xffffffffu, incl, 31);
if (lane == 31) rs.off[32] = incl;
int rank = 0;
for (int j = 0; j < 32; j++) {
int cj = __shfl_sync(0xffffffffu, c, j);
rank += (cj > c) || (cj == c && j < lane);
}
int nch = (c + NT_MAX - 1) / NT_MAX;
int ubase = 0, nu = 0;
for (int j = 0; j < 32; j++) {
int rj = __shfl_sync(0xffffffffu, rank, j), nj = __shfl_sync(0xffffffffu, nch, j);
ubase += rj < rank ? nj : 0;
nu += nj;
}
int per = nch ? (((c + nch - 1) / nch + 7) & ~7) : 0;
for (int q = 0; q < nch; q++) {
rs.u.e[ubase + q] = lane;
rs.u.start[ubase + q] = incl - c + q * per;
rs.u.len[ubase + q] = min(per, c - q * per);
}
if (lane == 0) { rs.u.n = nu; rs.u.total = total; }
}
__syncthreads();
const int total = rs.u.total;
const int vgrid = gridDim.x * VCTA, gp = (total + vgrid - 1) / vgrid;
const int G0 = min(total, (int)blockIdx.x * VCTA * gp), G1 = min(total, G0 + VCTA * gp);
if (w < 8) rs.wc[w][lane] = rs.off[lane] + pre;
__syncwarp();
for (int j = j0; j < j1; j++) {
int r = j * 32 + lane;
ROUTE_ID(e);
if ((unsigned)e >= LOCAL) e = -1;
unsigned m = __match_any_sync(0xffffffffu, e);
int p = -1;
if (e >= 0) p = rs.wc[w][e] + __popc(m & lt);
__syncwarp();
if (e >= 0 && (m & lt) == 0) rs.wc[w][e] += __popc(m);
__syncwarp();
if (blockIdx.x == 0 && r < R) pos_of_route[r] = p;
if (p >= G0 && p < G1) rs.my_tok[p - G0] = r >> 3;
}
__syncthreads();
if (tid < VCTA * THREADS) {
const int vg = tid / THREADS, ct = tid & (THREADS - 1), cw = ct >> 5;
const int g0 = min(total, G0 + vg * gp), g1 = min(total, g0 + gp);
for (int p = g0; p < g1; p++) {
const uint32_t* src = reinterpret_cast<const uint32_t*>(x + (size_t)rs.my_tok[p - G0] * H);
uint4* dst = reinterpret_cast<uint4*>(xs + (size_t)p * H);
float ss = 0.f;
for (int i = ct; i < H / 8; i += THREADS) {
const uint4 v = __ldg(reinterpret_cast<const uint4*>(src) + i);
const uint32_t vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
for (int j = 0; j < 4; j++) {
const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv[j]));
ss += f.x * f.x + f.y * f.y;
}
}
#pragma unroll
for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
if (lane == 0) rs.red[vg * 8 + cw] = ss;
consumer_sync();
float tot = 0.f;
#pragma unroll
for (int j = 0; j < THREADS / 32; j++) tot += rs.red[vg * 8 + j];
const float rn = rsqrtf(tot / H + pre_eps);
for (int i = ct; i < H / 8; i += THREADS) {
int c8 = i >> 3, kt = (i >> 1) & 3, h = i & 1;
int base = (c8 * 64 + 4 * kt + 2 * h) >> 1;
const float* wp = pre_w + 2 * base;
uint4 v;
v.x = norm_pair(__ldg(src + base), rn, wp);
v.y = norm_pair(__ldg(src + base + 8), rn, wp + 16);
v.z = norm_pair(__ldg(src + base + 16), rn, wp + 32);
v.w = norm_pair(__ldg(src + base + 24), rn, wp + 48);
dst[i] = v;
}
consumer_sync();
}
}
__syncthreads();
if (tid == 0 && G1 > G0)
asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(&sched[Q_GATHER]), "r"(G1 - G0) : "memory");
const Units* U = &rs.u;
const int nrb1 = 2 * I / 128, nrb2 = H / 128;
const int nu = U->n, n1 = nu * nrb1, ntiles = n1 + nu * nrb2;
const int vc = w < 8 * VCTA ? w >> 3 : w - 8 * VCTA;
const uint32_t gofs = VCTA > 1 ? vc * GROUP_BYTES : 0;
if (w >= 8 * VCTA && w < 9 * VCTA) {
volatile int* tinfo = reinterpret_cast<volatile int*>(smem + gofs + OFF_TINFO);
if (lane == 0)
producer_loop<GRP>(sb + gofs, sched, U, n1, ntiles, nrb1, nrb2, total, w13q, w2q, &maps1, &maps2, tinfo, sk_L, sk_S);
#if MOE_BIG
} else if (w == 9) {
for (int k = 0;; k++) {
asm volatile("bar.sync 2, %0;\n" ::"n"(THREADS + 32) : "memory");
const int uu = ((volatile int*)rs.rel)[k & 1];
if (uu < 0) break;
if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" ::"l"(&sched[Q_DONE + uu]) : "memory");
}
#endif
#if A146_MASK
} else if (w == 9) {
volatile int* tinfo = reinterpret_cast<volatile int*>(smem + OFF_TINFO);
if (lane == 0) act_loop<GRP>(sb, sched, U, total, &maps1, &maps2, tinfo);
#endif
} else {
auto consumers = [&](const uint32_t sb, unsigned char* const smem) {
volatile int* tinfo = reinterpret_cast<volatile int*>(smem + OFF_TINFO);
const uint32_t tfull0 = sb + OFF_BAR + BAR_TFULL, tempty0 = sb + OFF_BAR + BAR_TEMPTY;
int slot = 0;
uint32_t tpar = 0, ph0 = 0;
int nrel = 0;
(void)nrel;
for (;;) {
mbar_wait(tfull0 + slot * 8, tpar);
const int mode = tinfo[slot * TINFO_INTS + 0], u = tinfo[slot * TINFO_INTS + 1], rb = tinfo[slot * TINFO_INTS + 2];
const int nks = tinfo[slot * TINFO_INTS + 3];
#if MOE_SPLIT
const int pj = tinfo[slot * TINFO_INTS + 4], pp = tinfo[slot * TINFO_INTS + 5];
#endif
mbar_arrive(tempty0 + slot * 8);
if (++slot == 2) { slot = 0; tpar ^= 1; }
if (mode == 0) {
#if MOE_BIG
if ((tid & (THREADS - 1)) == 0) ((volatile int*)rs.rel)[nrel & 1] = -1;
asm volatile("bar.arrive 2, %0;\n" ::"n"(THREADS + 32) : "memory");
#endif
break;
}
if (mode == 1) {
gemm_tile<1, GRP, NTM>(sb, smem, gs13, U, u, rb, nks, ph0, inter, I);
#if MOE_BIG
if ((tid & (THREADS - 1)) == 0) ((volatile int*)rs.rel)[nrel & 1] = u;
nrel++;
asm volatile("bar.arrive 2, %0;\n" ::"n"(THREADS + 32) : "memory");
#else
consumer_sync();
#if A146_MASK
if (tid == 0)
asm volatile("red.release.gpu.global.or.b64 [%0], %1;\n" ::"l"(sched + Q_MASK + 2 * u), "l"(1ull << rb)
: "memory");
#else
if ((tid & (THREADS - 1)) == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" ::"l"(&sched[Q_DONE + u]) : "memory");
#endif
#endif
} else {
#if MOE_SPLIT
if (!gemm_tile<2, GRP, NTM>(sb, smem, gs2, U, u, rb, nks, ph0, y, H, pj, pp, sk_S, skws, skflags)) {
consumer_sync();
if ((tid & (THREADS - 1)) == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" ::"l"(skflags + pj) : "memory");
}
#else
gemm_tile<2, GRP, NTM>(sb, smem, gs2, U, u, rb, nks, ph0, y, H);
#endif
}
ph0 ^= (nks / STAGES) & 1;
}
};
#if VCTA > 1 && VC_DUP
if (vc) consumers(sb + GROUP_BYTES, smem + GROUP_BYTES);
else consumers(sb, smem);
#else
consumers(sb + gofs, smem + gofs);
#endif
}
}
__global__ void finalize_kernel(const __nv_bfloat16* __restrict__ y, const int* __restrict__ pos_of_route,
const float* __restrict__ topk_w, const float* __restrict__ nw,
__nv_bfloat16* __restrict__ out, int H, float eps) {
pdl_wait();
pdl_trigger();
int t = blockIdx.x, tid = threadIdx.x;
__shared__ float red[16][8];
float o[8];
#pragma unroll
for (int i = 0; i < 8; i++) o[i] = 0.f;
float wn[8];
{
float4 a = reinterpret_cast<const float4*>(nw)[tid * 2], b = reinterpret_cast<const float4*>(nw)[tid * 2 + 1];
wn[0] = a.x; wn[1] = a.y; wn[2] = a.z; wn[3] = a.w; wn[4] = b.x; wn[5] = b.y; wn[6] = b.z; wn[7] = b.w;
}
float v[8][8];
float ss[8];
int any = 0;
#pragma unroll
for (int s = 0; s < 8; s++) {
int p = pos_of_route[t * 8 + s];
ss[s] = 0.f;
if (p >= 0) {
uint4 raw = reinterpret_cast<const uint4*>(y + (size_t)p * H)[tid];
const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
for (int i = 0; i < 8; i++) {
v[s][i] = __bfloat162float(h[i]) * wn[i];
ss[s] += v[s][i] * v[s][i];
}
any |= 1 << s;
} else {
#pragma unroll
for (int i = 0; i < 8; i++) v[s][i] = 0.f;
}
}
#pragma unroll
for (int s = 0; s < 8; s++) {
float x = ss[s];
for (int o2 = 16; o2 > 0; o2 >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o2);
if ((tid & 31) == 0) red[tid >> 5][s] = x;
}
__syncthreads();
float inv[8];
#pragma unroll
for (int s = 0; s < 8; s++) {
float x = 0.f;
for (int i = 0; i < 16; i++) x += red[i][s];
inv[s] = ((any >> s) & 1) ? topk_w[t * 8 + s] * rsqrtf(x / H + eps) : 0.f;
}
#pragma unroll
for (int s = 0; s < 8; s++)
#pragma unroll
for (int i = 0; i < 8; i++) o[i] += v[s][i] * inv[s];
uint4 res;
__nv_bfloat16* rh = reinterpret_cast<__nv_bfloat16*>(&res);
#pragma unroll
for (int i = 0; i < 8; i++) rh[i] = __float2bfloat16(o[i]);
reinterpret_cast<uint4*>(out + (size_t)t * H)[tid] = res;
}
#define FIN_CL 4
#define FIN_NT (512 / FIN_CL)
__global__ void __launch_bounds__(FIN_NT) finalize_cl(const __nv_bfloat16* __restrict__ y, const int* __restrict__ pos_of_route,
const float* __restrict__ topk_w, const float* __restrict__ nw,
__nv_bfloat16* __restrict__ out, float eps, int* __restrict__ sched) {
constexpr int NW = FIN_NT / 32, H = FIN_NT * FIN_CL * 8;
const int t = blockIdx.y, tid = threadIdx.x, g = blockIdx.x * FIN_NT + tid, lane = tid & 31, sl = lane & 7;
const int warp = tid >> 5, rank = blockIdx.x;
__shared__ float red[FIN_CL][NW][8];
__shared__ __align__(8) unsigned long long bar;
const uint32_t bar_a = (uint32_t)__cvta_generic_to_shared(&bar);
if (tid == 0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bar_a) : "memory");
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
float wn[8];
{
float4 a = reinterpret_cast<const float4*>(nw)[g * 2], b = reinterpret_cast<const float4*>(nw)[g * 2 + 1];
wn[0] = a.x; wn[1] = a.y; wn[2] = a.z; wn[3] = a.w; wn[4] = b.x; wn[5] = b.y; wn[6] = b.z; wn[7] = b.w;
}
const float tw = topk_w[t * 8 + sl];
pdl_trigger();
pdl_wait();
if (blockIdx.x == 0 && blockIdx.y == 0)
for (int i = tid; i < SCHED_INTS; i += FIN_NT) sched[i] = 0;
int p[8];
{
int4 a = reinterpret_cast<const int4*>(pos_of_route)[t * 2], b = reinterpret_cast<const int4*>(pos_of_route)[t * 2 + 1];
p[0] = a.x; p[1] = a.y; p[2] = a.z; p[3] = a.w; p[4] = b.x; p[5] = b.y; p[6] = b.z; p[7] = b.w;
}
int any = 0;
uint4 raw[8];
#pragma unroll
for (int s = 0; s < 8; s++) {
any |= (p[s] >= 0) << s;
raw[s] = p[s] >= 0 ? reinterpret_cast<const uint4*>(y + (size_t)p[s] * H)[g] : make_uint4(0, 0, 0, 0);
}
float ss[8];
#pragma unroll
for (int s = 0; s < 8; s++) {
const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw[s]);
float x = 0.f;
#pragma unroll
for (int i = 0; i < 8; i++) {
float v = __bfloat162float(h[i]) * wn[i];
x += v * v;
}
ss[s] = x;
}
const int b4 = (lane >> 4) & 1, b3 = (lane >> 3) & 1, b2 = (lane >> 2) & 1;
float k4[4], k2[2], k1;
#pragma unroll
for (int j = 0; j < 4; j++)
k4[j] = (b4 ? ss[j + 4] : ss[j]) + __shfl_xor_sync(0xffffffffu, b4 ? ss[j] : ss[j + 4], 16);
#pragma unroll
for (int j = 0; j < 2; j++)
k2[j] = (b3 ? k4[j + 2] : k4[j]) + __shfl_xor_sync(0xffffffffu, b3 ? k4[j] : k4[j + 2], 8);
k1 = (b2 ? k2[1] : k2[0]) + __shfl_xor_sync(0xffffffffu, b2 ? k2[0] : k2[1], 4);
k1 += __shfl_xor_sync(0xffffffffu, k1, 2);
k1 += __shfl_xor_sync(0xffffffffu, k1, 1);
const float val = __shfl_sync(0xffffffffu, k1, sl * 4);
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
if (tid == 0)
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar_a), "r"(FIN_CL * NW * 32) : "memory");
if (lane < 8) {
const uint32_t la = (uint32_t)__cvta_generic_to_shared(&red[rank][warp][lane]);
#pragma unroll
for (int r = 0; r < FIN_CL; r++) {
uint32_t ra, rb;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(la), "r"(r));
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(bar_a), "r"(r));
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
::"r"(ra), "r"(__float_as_uint(val)), "r"(rb) : "memory");
}
}
for (uint32_t done = 0; !done;)
asm volatile("{ .reg .pred P; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%1], 0; selp.u32 %0, 1, 0, P; }"
: "=r"(done) : "r"(bar_a) : "memory");
float x = 0.f;
#pragma unroll
for (int r = 0; r < FIN_CL; r++)
#pragma unroll
for (int w = 0; w < NW; w++) x += red[r][w][sl];
const float iv = ((any >> sl) & 1) ? tw * rsqrtf(x / H + eps) : 0.f;
float o[8];
#pragma unroll
for (int i = 0; i < 8; i++) o[i] = 0.f;
#pragma unroll
for (int s = 0; s < 8; s++) {
const float inv = __shfl_sync(0xffffffffu, iv, s);
const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw[s]);
#pragma unroll
for (int i = 0; i < 8; i++) o[i] += __bfloat162float(h[i]) * wn[i] * inv;
}
uint4 res;
__nv_bfloat16* rh = reinterpret_cast<__nv_bfloat16*>(&res);
#pragma unroll
for (int i = 0; i < 8; i++) rh[i] = __float2bfloat16(o[i]);
reinterpret_cast<uint4*>(out + (size_t)t * H)[g] = res;
}
typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static ActMaps act_maps(void* base, int rows, int K, bool pair) {
static EncodeTiledFn encode = nullptr;
if (!encode) {
void* fn = nullptr;
cudaDriverEntryPointQueryResult q;
TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) ==
cudaSuccess && fn && q == cudaDriverEntryPointSuccess);
encode = reinterpret_cast<EncodeTiledFn>(fn);
}
ActMaps maps;
for (int j = 0; j < 8; j++) {
cuuint64_t dims[3] = {(cuuint64_t)(pair ? KSTEP : K), (cuuint64_t)rows, (cuuint64_t)(K / KSTEP)};
cuuint64_t strides[2] = {(cuuint64_t)K * 2, (cuuint64_t)KSTEP * 2};
cuuint32_t box[3] = {KSTEP, (cuuint32_t)(8 * (j + 1)), 2};
cuuint32_t es[3] = {1, 1, 1};
CUresult r = encode(&maps.m[j], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair ? 3 : 2, base, dims, strides, box, es,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed");
}
return maps;
}
void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topk_w, torch::Tensor w13q, torch::Tensor gs13,
torch::Tensor w2q, torch::Tensor gs2, torch::Tensor nw, torch::Tensor pos_of_route, torch::Tensor xs,
torch::Tensor inter, torch::Tensor y, torch::Tensor out, torch::Tensor sched, torch::Tensor local_start,
torch::Tensor pre_w, double pre_eps, int64_t fin_mode, torch::Tensor skws, torch::Tensor skflags,
int64_t L, int64_t S) {
auto stream = at::cuda::getCurrentCUDAStream();
int M = x.size(0), H = x.size(1);
int I = inter.size(1);
int R = M * 8;
TORCH_CHECK(H == NKS * KSTEP && I == NKS * KSTEP);
size_t smem = SMEM_TOTAL;
static int grid = 0;
if (!grid) {
cudaFuncSetAttribute(moe_fused<MOE_GRP>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
#if NT16
cudaFuncSetAttribute(moe_fused<MOE_GRP, 16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
#endif
int per_sm = 0, sms = 0, dev = 0;
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, moe_fused<MOE_GRP>, CTA_THREADS, smem);
grid = sms * (per_sm > 0 ? per_sm : 1);
}
TORCH_CHECK(R <= MAX_GP * grid * VCTA, "too many routes for the gather slices");
TORCH_CHECK(!A146_MASK || (M <= NT_MAX && Q_MASK + 2 * LOCAL <= SCHED_INTS), "a146 masks: one unit per expert");
if (!MOE_SPLIT) L = 0;
TORCH_CHECK(L == 0 || (M <= 32 && (S == 2 || S == 4 || S == 8) && skws.numel() >= std::abs(L) * S * 4 * THREADS * 4 &&
skflags.numel() >= std::abs(L)), "split GEMM2 pieces: N <= 32 instances, workspace too small");
const bool pair = MOE_GRP == 2;
ActMaps maps1 = act_maps(xs.data_ptr(), R, H, pair), maps2 = act_maps(inter.data_ptr(), R, I, pair);
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(grid);
cfg.blockDim = dim3(CTA_THREADS);
cfg.dynamicSmemBytes = smem;
cfg.stream = stream;
cudaLaunchAttribute attr[2];
attr[0].id = cudaLaunchAttributeCooperative;
attr[0].val.cooperative = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
#if MOE_PDL
attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[1].val.programmaticStreamSerializationAllowed = 1;
cfg.numAttrs = 2;
#endif
#if NT16
auto* kfn = M <= 16 ? moe_fused<MOE_GRP, 16> : moe_fused<MOE_GRP>;
#else
auto* kfn = moe_fused<MOE_GRP>;
#endif
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kfn, (const __nv_bfloat16*)x.data_ptr(), (const int*)ids.data_ptr<int>(),
R, (const int*)local_start.data_ptr<int>(), (const unsigned char*)w13q.data_ptr(), (const float*)gs13.data_ptr<float>(),
(const unsigned char*)w2q.data_ptr(), (const float*)gs2.data_ptr<float>(), maps1, maps2,
(__nv_bfloat16*)xs.data_ptr(), (__nv_bfloat16*)inter.data_ptr(),
(__nv_bfloat16*)y.data_ptr(), pos_of_route.data_ptr<int>(), sched.data_ptr<int>(), H, I,
(const float*)pre_w.data_ptr<float>(), (float)pre_eps, skws.data_ptr<float>(), skflags.data_ptr<int>(),
(int)L, (int)S));
TORCH_CHECK(H == FIN_NT * FIN_CL * 8);
cudaLaunchConfig_t fcfg = {};
fcfg.gridDim = dim3(FIN_CL, M);
fcfg.blockDim = dim3(FIN_NT);
fcfg.stream = stream;
cudaLaunchAttribute fattr[2];
fattr[0].id = cudaLaunchAttributeClusterDimension;
fattr[0].val.clusterDim.x = FIN_CL;
fattr[0].val.clusterDim.y = 1;
fattr[0].val.clusterDim.z = 1;
fattr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
fattr[1].val.programmaticStreamSerializationAllowed = 1;
fcfg.attrs = fattr;
fcfg.numAttrs = fin_mode ? 2 : 1;
C10_CUDA_CHECK(cudaLaunchKernelEx(&fcfg, finalize_cl, (const __nv_bfloat16*)y.data_ptr(), (const int*)pos_of_route.data_ptr<int>(),
(const float*)topk_w.data_ptr<float>(), (const float*)nw.data_ptr<float>(),
(__nv_bfloat16*)out.data_ptr(), 1e-8f, sched.data_ptr<int>()));
}
""".replace("WGMMA_FNS", _wgmma_fns())

FUSED_MOE_CPP = r"""
void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topk_w, torch::Tensor w13q, torch::Tensor gs13,
                 torch::Tensor w2q, torch::Tensor gs2, torch::Tensor nw, torch::Tensor pos_of_route, torch::Tensor xs,
                 torch::Tensor inter, torch::Tensor y, torch::Tensor out, torch::Tensor sched, torch::Tensor local_start,
                 torch::Tensor pre_w, double pre_eps, int64_t fin_mode, torch::Tensor skws, torch::Tensor skflags,
                 int64_t L, int64_t S);
"""

FUSED_MOE_SRC_V5 = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAException.h>
#include <stdint.h>
PDL_FNS
#define NT_MAX 64
#define THREADS 256
#define KSTEP 64
#define STAGES 8
#define LOCAL 32
#define MAX_UNITS 128
#ifndef MOE_BIG
#define MOE_BIG 0
#endif
#define CTA_THREADS (THREADS + (MOE_BIG ? 64 : 32))
#define RPW_REG 8
#define MOE_GRP 2
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
uint32_t d;
asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
return d;
}
__device__ __forceinline__ void dequant8(uint32_t q, uint32_t* r) {
const uint32_t T = 0x81C081C0u;
r[0] = q & T;
r[1] = (q << 4) & T;
r[2] = __funnelshift_r(q, q, 6) & T;
r[3] = ((q << 6) ^ (q >> 2)) & T;
}
__device__ __forceinline__ uint32_t scale_splat(uint32_t w, uint32_t sel) {
uint32_t x = __byte_perm(w, 0, sel);
return x * 16u + ((232u << 7) | (232u << 23));
}
WGMMA_FNS
struct Units {
int n;
int total;
int e[MAX_UNITS];
int start[MAX_UNITS];
int len[MAX_UNITS];
};
template <int N>
__device__ __forceinline__ void wgmma_n(float* d, const uint32_t* a, uint64_t desc);
#define WG_SPEC(n) template <> __device__ __forceinline__ void wgmma_n<n>(float* d, const uint32_t* a, uint64_t desc) { wgmma_n##n(d, a, desc); }
WG_SPEC(8) WG_SPEC(16) WG_SPEC(24) WG_SPEC(32) WG_SPEC(40) WG_SPEC(48) WG_SPEC(56) WG_SPEC(64)
__device__ __forceinline__ void dequant_step(uint4 wv, uint32_t sv, uint32_t (*a)[4]) {
uint32_t sg = scale_splat(sv, 0x4040), sh = scale_splat(sv, 0x4141);
const uint32_t wa[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
for (int kt = 0; kt < 4; kt++) {
dequant8(wa[kt], a[kt]);
a[kt][0] = hmul2(a[kt][0], sg);
a[kt][2] = hmul2(a[kt][2], sg);
a[kt][1] = hmul2(a[kt][1], sh);
a[kt][3] = hmul2(a[kt][3], sh);
}
}
__device__ __forceinline__ void keep(uint32_t (*a)[4]) {
#pragma unroll
for (int kt = 0; kt < 4; kt++)
asm volatile("" : "+r"(a[kt][0]), "+r"(a[kt][1]), "+r"(a[kt][2]), "+r"(a[kt][3]));
}
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
asm volatile(
"{\n.reg .pred p;\nWAIT:\n"
"mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
"@!p bra WAIT;\n}\n" ::"r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ uint64_t evict_first_policy() {
uint64_t pol;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
return pol;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma_2d(uint32_t dst, const CUtensorMap* map, int x, int y, uint32_t bar) {
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
::"r"(dst), "l"(map), "r"(x), "r"(y), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma_3d(uint32_t dst, const CUtensorMap* map, int x, int y, int z, uint32_t bar) {
asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];\n"
::"r"(dst), "l"(map), "r"(x), "r"(y), "r"(z), "r"(bar) : "memory");
}
__device__ __forceinline__ void consumer_sync() { asm volatile("bar.sync 1, %0;\n" ::"n"(THREADS) : "memory"); }
#define NKS 64
#define XB (NT_MAX * KSTEP * 2)
#define WS_BYTES (THREADS * 18)
#define OFF_W (STAGES * XB)
#define OFF_BAR (OFF_W + STAGES * WS_BYTES)
#define BAR_FULL 0
#define BAR_EMPTY (STAGES * 8)
#define BAR_TFULL (2 * STAGES * 8)
#define BAR_TEMPTY (2 * STAGES * 8 + 16)
#define OFF_TINFO (OFF_BAR + 2 * STAGES * 8 + 32)
#define SMEM_BYTES (OFF_TINFO + 32 + 1024)
struct ActMaps {
CUtensorMap m[8];
};
struct TileDesc {
int mode, u, rb, ks0, nks;
};
__device__ __forceinline__ TileDesc decode_tile(int tile, int n1, int ntiles, int nrb1, int nrb2) {
TileDesc d;
d.ks0 = 0;
d.nks = NKS;
if (tile >= ntiles) { d.mode = 0; d.u = d.rb = 0; }
else if (tile < n1) { d.mode = 1; d.u = tile / nrb1; d.rb = tile - d.u * nrb1; }
else { const int t2 = tile - n1; d.mode = 2; d.u = t2 / nrb2; d.rb = t2 - d.u * nrb2; }
return d;
}
template <int N, int GRP>
__device__ __forceinline__ void mainloop(uint32_t sb, const unsigned char* smem, float* acc, int nks, uint32_t ph0) {
const int tid = threadIdx.x;
const uint4* wsm = reinterpret_cast<const uint4*>(smem + OFF_W) + tid;
const uint16_t* ssm = reinterpret_cast<const uint16_t*>(smem + OFF_W + THREADS * 16) + tid;
const uint32_t full0 = sb + OFF_BAR + BAR_FULL, empty0 = sb + OFF_BAR + BAR_EMPTY;
uint32_t aA[4][4], aB[4][4];
mbar_wait(full0, ph0);
dequant_step(wsm[0], ssm[0], aA);
const uint64_t desc0 = ((uint64_t)(1024 >> 4) << 32) | (1ull << 62) | (uint64_t)((sb & 0x3FFFF) >> 4);
#pragma unroll 1
for (int ks0 = 0; ks0 < nks; ks0 += STAGES) {
const uint32_t ph = ph0 ^ ((ks0 / STAGES) & 1);
#pragma unroll
for (int u = 0; u < STAGES; u++) {
uint32_t (*cur)[4] = (u & 1) ? aB : aA;
uint32_t (*nxt)[4] = (u & 1) ? aA : aB;
wg_fence();
#pragma unroll
for (int kt = 0; kt < 4; kt++)
wgmma_n<N>(acc, cur[kt], desc0 + (uint64_t)(((GRP == 2 ? (u & ~1) * XB + (u & 1) * N * 128 : u * XB) + kt * 32) >> 4));
wg_commit();
if (u + 1 < STAGES || ks0 + STAGES < nks) {
const int un = (u + 1) & (STAGES - 1);
if ((un & (GRP - 1)) == 0) mbar_wait(full0 + un * 8, (u + 1 < STAGES) ? ph : ph ^ 1);
dequant_step(wsm[un * (WS_BYTES / 16)], ssm[un * (WS_BYTES / 2)], nxt);
}
wg_wait<0>();
keep(cur);
mbar_arrive(empty0 + u * 8);
}
}
}
template <int MODE, int GRP>
__device__ __forceinline__ void gemm_tile(uint32_t sb, const unsigned char* smem, const float* __restrict__ gs,
const Units* __restrict__ U, int u, int rb, int nks, uint32_t ph0,
__nv_bfloat16* __restrict__ out, int out_ld) {
int e = U->e[u], start = U->start[u], T = U->len[u];
int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5;
float acc[32];
#pragma unroll
for (int i = 0; i < 32; i++) acc[i] = 0.f;
int nt = (T + 7) >> 3;
switch (nt) {
case 1: mainloop<8, GRP>(sb, smem, acc, nks, ph0); break;
case 2: mainloop<16, GRP>(sb, smem, acc, nks, ph0); break;
case 3: mainloop<24, GRP>(sb, smem, acc, nks, ph0); break;
case 4: mainloop<32, GRP>(sb, smem, acc, nks, ph0); break;
case 5: mainloop<40, GRP>(sb, smem, acc, nks, ph0); break;
case 6: mainloop<48, GRP>(sb, smem, acc, nks, ph0); break;
case 7: mainloop<56, GRP>(sb, smem, acc, nks, ph0); break;
default: mainloop<64, GRP>(sb, smem, acc, nks, ph0); break;
}
float scale = gs[e] * 16384.0f;
int g = lane >> 2, t2 = (lane & 3) * 2;
if (MODE == 1) {
int col = rb * 64 + wi * 8 + g;
int o = col & 63;
int lcol = (col & ~63) + ((o >> 2) & 3) * 16 + ((o >> 1) & 1) * 8 + (o >> 4) * 2 + (o & 1);
#pragma unroll
for (int j = 0; j < 8; j++) {
if (j < nt) {
#pragma unroll
for (int q = 0; q < 2; q++) {
int tok = j * 8 + t2 + q;
if (tok < T) {
float gt = acc[j * 4 + q] * scale, up = acc[j * 4 + 2 + q] * scale;
float h = gt / (1.f + __expf(-gt)) * up;
out[(size_t)(start + tok) * out_ld + lcol] = __float2bfloat16(h);
}
}
}
}
} else {
int col = rb * 128 + wi * 16 + g;
#pragma unroll
for (int j = 0; j < 8; j++) {
if (j < nt) {
#pragma unroll
for (int q = 0; q < 4; q++) {
int tok = j * 8 + t2 + (q & 1);
int cc = col + (q >> 1) * 8;
if (tok < T) out[(size_t)(start + tok) * out_ld + cc] = __float2bfloat16(acc[j * 4 + q] * scale);
}
}
}
}
}
__device__ __forceinline__ uint32_t norm_pair(uint32_t v, float r, const float* w) {
const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v));
__nv_bfloat162 o = __floats2bfloat162_rn(f.x * r * __ldg(w), f.y * r * __ldg(w + 1));
return *reinterpret_cast<uint32_t*>(&o);
}
__device__ __forceinline__ int ld_acquire(const int* p) {
int v;
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
return v;
}
#define Q_HEAD 0
#define Q_GATHER 1
#define Q_EXIT 2
#define Q_DONE 3
#define SCHED_INTS (Q_DONE + MAX_UNITS)
#define MAX_GP 32
#if MOE_BIG
#define ROUTE_ID(e)                                                            \
int e = -1;                                                                  \
_Pragma("unroll") for (int q = 0; q < RPW_REG; q++) if (j == j0 + q) e = ev[q]; \
if (j >= j0 + RPW_REG) e = r < R ? __ldg(ids + r) - local_start : -1
#else
#define ROUTE_ID(e) int e = r < R ? __ldg(ids + r) - local_start : -1
#endif
struct RouteSmem {
int wc[8][LOCAL];
int off[LOCAL + 1];
Units u;
int my_tok[MAX_GP];
float red[8];
#if MOE_BIG
int rel[2];
#endif
int last;
};
__device__ __forceinline__ void spin_until_geq(const int* p, int v) {
int n = 0;
while (ld_acquire(p) < v) {
__nanosleep(64);
if (++n > (1 << 25)) __trap();
}
}
template <int GRP>
__device__ __forceinline__ void producer_loop(uint32_t sb, int* __restrict__ sched, const Units* __restrict__ U,
int n1, int ntiles, int nrb1, int nrb2, int total,
const unsigned char* __restrict__ w13, const unsigned char* __restrict__ w2,
const ActMaps* maps1, const ActMaps* maps2, volatile int* tinfo) {
const uint32_t full0 = sb + OFF_BAR + BAR_FULL, empty0 = sb + OFF_BAR + BAR_EMPTY;
const uint32_t tfull0 = sb + OFF_BAR + BAR_TFULL, tempty0 = sb + OFF_BAR + BAR_TEMPTY;
const uint64_t pol = evict_first_policy();
int slot = 0;
uint32_t tpar = 1;
uint32_t par0 = 1;
bool gathered = false;
for (;;) {
const TileDesc d = decode_tile(atomicAdd(&sched[Q_HEAD], 1), n1, ntiles, nrb1, nrb2);
mbar_wait(tempty0 + slot * 8, tpar);
tinfo[slot * 4 + 0] = d.mode;
tinfo[slot * 4 + 1] = d.u;
tinfo[slot * 4 + 2] = d.rb;
tinfo[slot * 4 + 3] = d.nks;
mbar_arrive(tfull0 + slot * 8);
if (++slot == 2) { slot = 0; tpar ^= 1; }
if (d.mode == 0) break;
const bool g1 = d.mode == 1;
const int u = d.u, rb = d.rb;
const int e = U->e[u], start = U->start[u], T = U->len[u];
const int nt = min((T + 7) >> 3, 8);
const unsigned char* wsrc = (g1 ? w13 + (size_t)(e * nrb1 + rb) * NKS * WS_BYTES
: w2 + (size_t)(e * nrb2 + rb) * NKS * WS_BYTES) + (size_t)d.ks0 * WS_BYTES;
const int kx0 = d.ks0 * KSTEP;
const CUtensorMap* map = g1 ? &maps1->m[nt - 1] : &maps2->m[nt - 1];
const uint32_t bytes = WS_BYTES + nt * 1024;
#pragma unroll 1
for (int s = 0; s < STAGES; s += GRP) {
mbar_wait(empty0 + (s + GRP - 1) * 8, par0);
mbar_expect_tx(full0 + s * 8, GRP * bytes);
bulk_g2s(sb + OFF_W + s * WS_BYTES, wsrc + (size_t)s * WS_BYTES, GRP * WS_BYTES, full0 + s * 8, pol);
}
if (g1) {
if (!gathered) {
spin_until_geq(&sched[Q_GATHER], total);
asm volatile("fence.proxy.async.global;\n" ::: "memory");
gathered = true;
}
} else {
spin_until_geq(&sched[Q_DONE + u], nrb1);
asm volatile("fence.proxy.async.global;\n" ::: "memory");
}
#pragma unroll 1
if (GRP == 2) {
for (int s = 0; s < STAGES; s += 2) tma_3d(sb + s * XB, map, 0, start, d.ks0 + s, full0 + s * 8);
} else {
for (int s = 0; s < STAGES; s++) tma_2d(sb + s * XB, map, kx0 + s * KSTEP, start, full0 + s * 8);
}
uint32_t par = par0 ^ 1;
#pragma unroll 1
for (int ks = STAGES; ks < d.nks; ks += GRP) {
const int s = ks & (STAGES - 1);
mbar_wait(empty0 + (s + GRP - 1) * 8, par);
mbar_expect_tx(full0 + s * 8, GRP * bytes);
bulk_g2s(sb + OFF_W + s * WS_BYTES, wsrc + (size_t)ks * WS_BYTES, GRP * WS_BYTES, full0 + s * 8, pol);
if (GRP == 2) tma_3d(sb + s * XB, map, 0, start, d.ks0 + ks, full0 + s * 8);
else tma_2d(sb + s * XB, map, kx0 + ks * KSTEP, start, full0 + s * 8);
if (s + GRP == STAGES) par ^= 1;
}
par0 ^= (d.nks / STAGES) & 1;
}
}
template <int GRP>
__global__ void __launch_bounds__(CTA_THREADS, 2)
moe_fused(const __nv_bfloat16* __restrict__ x, const int* __restrict__ ids, int R, const int* __restrict__ local_start_p,
const unsigned char* __restrict__ w13q, const float* __restrict__ gs13,
const unsigned char* __restrict__ w2q, const float* __restrict__ gs2,
const __grid_constant__ ActMaps maps1, const __grid_constant__ ActMaps maps2,
__nv_bfloat16* __restrict__ xs, __nv_bfloat16* __restrict__ inter, __nv_bfloat16* __restrict__ y,
int* __restrict__ pos_of_route, int* __restrict__ sched, int H, int I,
const float* __restrict__ pre_w, float pre_eps) {
extern __shared__ unsigned char smem_dyn[];
__shared__ RouteSmem rs;
const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
const int local_start = __ldg(local_start_p);
const uint32_t sb0 = (uint32_t)__cvta_generic_to_shared(smem_dyn);
const uint32_t pad = (1024 - (sb0 & 1023)) & 1023;
unsigned char* smem = smem_dyn + pad;
const uint32_t sb = sb0 + pad;
if (tid == 0) {
for (int s = 0; s < STAGES; s++) {
mbar_init(sb + OFF_BAR + BAR_FULL + s * 8, 1);
mbar_init(sb + OFF_BAR + BAR_EMPTY + s * 8, THREADS);
}
for (int s = 0; s < 2; s++) {
mbar_init(sb + OFF_BAR + BAR_TFULL + s * 8, 1);
mbar_init(sb + OFF_BAR + BAR_TEMPTY + s * 8, THREADS);
}
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
const int nrounds = (R + 31) >> 5, rpw = (nrounds + 7) >> 3;
const int j0 = w * rpw, j1 = w < 8 ? min(nrounds, j0 + rpw) : 0;
const unsigned lt = (1u << lane) - 1;
if (w < 8) rs.wc[w][lane] = 0;
__syncwarp();
#if MOE_BIG
int ev[RPW_REG];
#pragma unroll
for (int q = 0; q < RPW_REG; q++) {
const int r = (j0 + q) * 32 + lane;
ev[q] = (j0 + q < j1 && r < R) ? __ldg(ids + r) - local_start : -1;
}
#endif
for (int j = j0; j < j1; j++) {
int r = j * 32 + lane;
ROUTE_ID(e);
if ((unsigned)e >= LOCAL) e = -1;
unsigned m = __match_any_sync(0xffffffffu, e);
if (e >= 0 && (m & lt) == 0) rs.wc[w][e] += __popc(m);
__syncwarp();
}
__syncthreads();
int pre = 0, c = 0;
if (w < 8) {
#pragma unroll
for (int w2 = 0; w2 < 8; w2++) {
int v = rs.wc[w2][lane];
pre += w2 < w ? v : 0;
c += v;
}
}
if (w == 0) {
int incl = c;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
int v = __shfl_up_sync(0xffffffffu, incl, o);
if (lane >= o) incl += v;
}
rs.off[lane] = incl - c;
int total = __shfl_sync(0xffffffffu, incl, 31);
if (lane == 31) rs.off[32] = incl;
int rank = 0;
for (int j = 0; j < 32; j++) {
int cj = __shfl_sync(0xffffffffu, c, j);
rank += (cj > c) || (cj == c && j < lane);
}
int nch = (c + NT_MAX - 1) / NT_MAX;
int ubase = 0, nu = 0;
for (int j = 0; j < 32; j++) {
int rj = __shfl_sync(0xffffffffu, rank, j), nj = __shfl_sync(0xffffffffu, nch, j);
ubase += rj < rank ? nj : 0;
nu += nj;
}
int per = nch ? (((c + nch - 1) / nch + 7) & ~7) : 0;
for (int q = 0; q < nch; q++) {
rs.u.e[ubase + q] = lane;
rs.u.start[ubase + q] = incl - c + q * per;
rs.u.len[ubase + q] = min(per, c - q * per);
}
if (lane == 0) { rs.u.n = nu; rs.u.total = total; }
}
__syncthreads();
const int total = rs.u.total;
const int gp = (total + gridDim.x - 1) / gridDim.x;
const int g0 = blockIdx.x * gp, g1 = min(total, g0 + gp);
if (w < 8) rs.wc[w][lane] = rs.off[lane] + pre;
__syncwarp();
for (int j = j0; j < j1; j++) {
int r = j * 32 + lane;
ROUTE_ID(e);
if ((unsigned)e >= LOCAL) e = -1;
unsigned m = __match_any_sync(0xffffffffu, e);
int p = -1;
if (e >= 0) p = rs.wc[w][e] + __popc(m & lt);
__syncwarp();
if (e >= 0 && (m & lt) == 0) rs.wc[w][e] += __popc(m);
__syncwarp();
if (blockIdx.x == 0 && r < R) pos_of_route[r] = p;
if (p >= g0 && p < g1) rs.my_tok[p - g0] = r >> 3;
}
__syncthreads();
if (tid < THREADS) {
for (int p = g0; p < g1; p++) {
const uint32_t* src = reinterpret_cast<const uint32_t*>(x + (size_t)rs.my_tok[p - g0] * H);
uint4* dst = reinterpret_cast<uint4*>(xs + (size_t)p * H);
float ss = 0.f;
for (int i = tid; i < H / 8; i += THREADS) {
const uint4 v = __ldg(reinterpret_cast<const uint4*>(src) + i);
const uint32_t vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
for (int j = 0; j < 4; j++) {
const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv[j]));
ss += f.x * f.x + f.y * f.y;
}
}
#pragma unroll
for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
if (lane == 0) rs.red[w] = ss;
consumer_sync();
float tot = 0.f;
#pragma unroll
for (int j = 0; j < THREADS / 32; j++) tot += rs.red[j];
const float rn = rsqrtf(tot / H + pre_eps);
for (int i = tid; i < H / 8; i += THREADS) {
int c8 = i >> 3, kt = (i >> 1) & 3, h = i & 1;
int base = (c8 * 64 + 4 * kt + 2 * h) >> 1;
const float* wp = pre_w + 2 * base;
uint4 v;
v.x = norm_pair(__ldg(src + base), rn, wp);
v.y = norm_pair(__ldg(src + base + 8), rn, wp + 16);
v.z = norm_pair(__ldg(src + base + 16), rn, wp + 32);
v.w = norm_pair(__ldg(src + base + 24), rn, wp + 48);
dst[i] = v;
}
consumer_sync();
}
}
__syncthreads();
if (tid == 0 && g1 > g0)
asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(&sched[Q_GATHER]), "r"(g1 - g0) : "memory");
const Units* U = &rs.u;
const int nrb1 = 2 * I / 128, nrb2 = H / 128;
const int nu = U->n, n1 = nu * nrb1, ntiles = n1 + nu * nrb2;
volatile int* tinfo = reinterpret_cast<volatile int*>(smem + OFF_TINFO);
if (w == 8) {
if (lane == 0)
producer_loop<GRP>(sb, sched, U, n1, ntiles, nrb1, nrb2, total, w13q, w2q, &maps1, &maps2, tinfo);
#if MOE_BIG
} else if (w == 9) {
for (int k = 0;; k++) {
asm volatile("bar.sync 2, %0;\n" ::"n"(THREADS + 32) : "memory");
const int uu = ((volatile int*)rs.rel)[k & 1];
if (uu < 0) break;
if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" ::"l"(&sched[Q_DONE + uu]) : "memory");
}
#endif
} else {
const uint32_t tfull0 = sb + OFF_BAR + BAR_TFULL, tempty0 = sb + OFF_BAR + BAR_TEMPTY;
int slot = 0;
uint32_t tpar = 0, ph0 = 0;
int nrel = 0;
(void)nrel;
for (;;) {
mbar_wait(tfull0 + slot * 8, tpar);
const int mode = tinfo[slot * 4 + 0], u = tinfo[slot * 4 + 1], rb = tinfo[slot * 4 + 2];
const int nks = tinfo[slot * 4 + 3];
mbar_arrive(tempty0 + slot * 8);
if (++slot == 2) { slot = 0; tpar ^= 1; }
if (mode == 0) {
#if MOE_BIG
if (tid == 0) ((volatile int*)rs.rel)[nrel & 1] = -1;
asm volatile("bar.arrive 2, %0;\n" ::"n"(THREADS + 32) : "memory");
#endif
break;
}
if (mode == 1) {
gemm_tile<1, GRP>(sb, smem, gs13, U, u, rb, nks, ph0, inter, I);
#if MOE_BIG
if (tid == 0) ((volatile int*)rs.rel)[nrel & 1] = u;
nrel++;
asm volatile("bar.arrive 2, %0;\n" ::"n"(THREADS + 32) : "memory");
#else
consumer_sync();
if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" ::"l"(&sched[Q_DONE + u]) : "memory");
#endif
} else {
gemm_tile<2, GRP>(sb, smem, gs2, U, u, rb, nks, ph0, y, H);
}
ph0 ^= (nks / STAGES) & 1;
}
}
__syncthreads();
if (tid == 0) {
int v;
asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(v) : "l"(&sched[Q_EXIT]) : "memory");
rs.last = v == (int)gridDim.x - 1;
}
__syncthreads();
if (rs.last)
for (int i = tid; i < SCHED_INTS; i += CTA_THREADS) sched[i] = 0;
}
__global__ void finalize_kernel(const __nv_bfloat16* __restrict__ y, const int* __restrict__ pos_of_route,
const float* __restrict__ topk_w, const float* __restrict__ nw,
__nv_bfloat16* __restrict__ out, int H, float eps) {
pdl_wait();
pdl_trigger();
int t = blockIdx.x, tid = threadIdx.x;
__shared__ float red[16][8];
float o[8];
#pragma unroll
for (int i = 0; i < 8; i++) o[i] = 0.f;
float wn[8];
{
float4 a = reinterpret_cast<const float4*>(nw)[tid * 2], b = reinterpret_cast<const float4*>(nw)[tid * 2 + 1];
wn[0] = a.x; wn[1] = a.y; wn[2] = a.z; wn[3] = a.w; wn[4] = b.x; wn[5] = b.y; wn[6] = b.z; wn[7] = b.w;
}
float v[8][8];
float ss[8];
int any = 0;
#pragma unroll
for (int s = 0; s < 8; s++) {
int p = pos_of_route[t * 8 + s];
ss[s] = 0.f;
if (p >= 0) {
uint4 raw = reinterpret_cast<const uint4*>(y + (size_t)p * H)[tid];
const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
for (int i = 0; i < 8; i++) {
v[s][i] = __bfloat162float(h[i]) * wn[i];
ss[s] += v[s][i] * v[s][i];
}
any |= 1 << s;
} else {
#pragma unroll
for (int i = 0; i < 8; i++) v[s][i] = 0.f;
}
}
#pragma unroll
for (int s = 0; s < 8; s++) {
float x = ss[s];
for (int o2 = 16; o2 > 0; o2 >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o2);
if ((tid & 31) == 0) red[tid >> 5][s] = x;
}
__syncthreads();
float inv[8];
#pragma unroll
for (int s = 0; s < 8; s++) {
float x = 0.f;
for (int i = 0; i < 16; i++) x += red[i][s];
inv[s] = ((any >> s) & 1) ? topk_w[t * 8 + s] * rsqrtf(x / H + eps) : 0.f;
}
#pragma unroll
for (int s = 0; s < 8; s++)
#pragma unroll
for (int i = 0; i < 8; i++) o[i] += v[s][i] * inv[s];
uint4 res;
__nv_bfloat16* rh = reinterpret_cast<__nv_bfloat16*>(&res);
#pragma unroll
for (int i = 0; i < 8; i++) rh[i] = __float2bfloat16(o[i]);
reinterpret_cast<uint4*>(out + (size_t)t * H)[tid] = res;
}
typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static ActMaps act_maps(void* base, int rows, int K, bool pair) {
static EncodeTiledFn encode = nullptr;
if (!encode) {
void* fn = nullptr;
cudaDriverEntryPointQueryResult q;
TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) ==
cudaSuccess && fn && q == cudaDriverEntryPointSuccess);
encode = reinterpret_cast<EncodeTiledFn>(fn);
}
ActMaps maps;
for (int j = 0; j < 8; j++) {
cuuint64_t dims[3] = {(cuuint64_t)(pair ? KSTEP : K), (cuuint64_t)rows, (cuuint64_t)(K / KSTEP)};
cuuint64_t strides[2] = {(cuuint64_t)K * 2, (cuuint64_t)KSTEP * 2};
cuuint32_t box[3] = {KSTEP, (cuuint32_t)(8 * (j + 1)), 2};
cuuint32_t es[3] = {1, 1, 1};
CUresult r = encode(&maps.m[j], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair ? 3 : 2, base, dims, strides, box, es,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed");
}
return maps;
}
void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topk_w, torch::Tensor w13q, torch::Tensor gs13,
torch::Tensor w2q, torch::Tensor gs2, torch::Tensor nw, torch::Tensor pos_of_route, torch::Tensor xs,
torch::Tensor inter, torch::Tensor y, torch::Tensor out, torch::Tensor sched, torch::Tensor local_start,
torch::Tensor pre_w, double pre_eps, int64_t fin_mode) {
auto stream = at::cuda::getCurrentCUDAStream();
int M = x.size(0), H = x.size(1);
int I = inter.size(1);
int R = M * 8;
TORCH_CHECK(H == NKS * KSTEP && I == NKS * KSTEP);
size_t smem = SMEM_BYTES;
static int grid = 0;
if (!grid) {
cudaFuncSetAttribute(moe_fused<MOE_GRP>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
int per_sm = 0, sms = 0, dev = 0;
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, moe_fused<MOE_GRP>, CTA_THREADS, smem);
grid = sms * (per_sm > 0 ? per_sm : 1);
}
TORCH_CHECK(R <= MAX_GP * grid, "too many routes for the gather slices");
const bool pair = MOE_GRP == 2;
ActMaps maps1 = act_maps(xs.data_ptr(), R, H, pair), maps2 = act_maps(inter.data_ptr(), R, I, pair);
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(grid);
cfg.blockDim = dim3(CTA_THREADS);
cfg.dynamicSmemBytes = smem;
cfg.stream = stream;
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeCooperative;
attr[0].val.cooperative = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, moe_fused<MOE_GRP>, (const __nv_bfloat16*)x.data_ptr(), (const int*)ids.data_ptr<int>(),
R, (const int*)local_start.data_ptr<int>(), (const unsigned char*)w13q.data_ptr(), (const float*)gs13.data_ptr<float>(),
(const unsigned char*)w2q.data_ptr(), (const float*)gs2.data_ptr<float>(), maps1, maps2,
(__nv_bfloat16*)xs.data_ptr(), (__nv_bfloat16*)inter.data_ptr(),
(__nv_bfloat16*)y.data_ptr(), pos_of_route.data_ptr<int>(), sched.data_ptr<int>(), H, I,
(const float*)pre_w.data_ptr<float>(), (float)pre_eps));
if (fin_mode)
launch_pdl(finalize_kernel, dim3(M), dim3(H / 8), 0, stream, (const __nv_bfloat16*)y.data_ptr(),
pos_of_route.data_ptr<int>(), topk_w.data_ptr<float>(), nw.data_ptr<float>(),
(__nv_bfloat16*)out.data_ptr(), H, 1e-8f);
else
finalize_kernel<<<M, H / 8, 0, stream>>>((const __nv_bfloat16*)y.data_ptr(), pos_of_route.data_ptr<int>(),
topk_w.data_ptr<float>(), nw.data_ptr<float>(),
(__nv_bfloat16*)out.data_ptr(), H, 1e-8f);
}
""".replace("WGMMA_FNS", _wgmma_fns())

FUSED_MOE_CPP_V5 = r"""
void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topk_w, torch::Tensor w13q, torch::Tensor gs13,
                 torch::Tensor w2q, torch::Tensor gs2, torch::Tensor nw, torch::Tensor pos_of_route, torch::Tensor xs,
                 torch::Tensor inter, torch::Tensor y, torch::Tensor out, torch::Tensor sched, torch::Tensor local_start,
                 torch::Tensor pre_w, double pre_eps, int64_t fin_mode);
"""

_fused_own_ext = None


def _fused_own_module():
    global _fused_own_ext
    if _fused_own_ext is None and not V6_P1:
        _fused_own_ext = load_inline(
            name="okc_moe_fused_s185_g2a3d_fp_x3", cpp_sources=FUSED_MOE_CPP_V5,
            cuda_sources=FUSED_MOE_SRC_V5.replace("PDL_FNS", _PDL_FNS),
            functions=["moe_forward"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-lineinfo"],
            verbose=False)
    if _fused_own_ext is None:
        _fused_own_ext = load_inline(
            name="okc_moe_fused_a67_spl_mmao_v6p1_a69f_x3nxsp_a131_s286fm_a139_a135v1_a151w_pdl0_n16t_a156d", cpp_sources=FUSED_MOE_CPP,
            cuda_sources=FUSED_MOE_SRC.replace("PDL_FNS", _PDL_FNS),
            functions=["moe_forward"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-lineinfo",
                               "-DMOE_SPLIT=1", "-DSPLIT_STUB=0", "-DSPLIT_REM_LO=24", "-DSPLIT_REM_HI=170",
                               "-DSPLIT_LF=0", "-DSPLIT_CYC=1"],
            verbose=False)
    return _fused_own_ext


_fused_n32_ext = {}

V12_N32_S5 = True
N32_MOE_PDL = True


def _fused_n32_module(s5=False):
    """The same build with units of <= 32 tokens (NT_MAX 32, s142), for M <= 32 (no expert can see more tokens).
    s5: the 5-bit-scale variant (a125), which takes the w13m5/w2m5 bank."""
    if s5 not in _fused_n32_ext:
        _fused_n32_ext[s5] = load_inline(
            name="okc_moe_fused_a67_spl_mmao_n32_v6p1_a69f_x3nxsp" + ("_a125s5pp" if s5 else "_a131f8") + "_s286fm_a139_a135v1_a151m1o2w_a157n16_a156d" + ("_a162pdl" if N32_MOE_PDL else ""), cpp_sources=FUSED_MOE_CPP,
            cuda_sources=FUSED_MOE_SRC.replace("PDL_FNS", _PDL_FNS),
            functions=["moe_forward"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-lineinfo",
                               "-DMOE_SPLIT=1", "-DSPLIT_STUB=0", "-DSPLIT_REM_LO=24", "-DSPLIT_REM_HI=170",
                               "-DSPLIT_LF=0", "-DSPLIT_CYC=1", "-DNT_MAX=32", "-DA146_MASK=1", "-DA151_ORD=2", "-DNT16=1"] + (["-DS5=1"] if s5 else []) + (["-DMOE_PDL=1"] if N32_MOE_PDL else []),
            verbose=False)
    return _fused_n32_ext[s5]


FUSED_BIG_SRC = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAException.h>
#include <stdint.h>
#define NT_MAX 64
#define THREADS 256
#define KSTEP 64
#define STAGES 8
#define LOCAL 32
#define MAX_UNITS 128
#ifndef SP16
#define SP16 0
#endif
#ifndef BARFIX
#define BARFIX 0
#endif
#ifndef MOE_BIG
#define MOE_BIG 0
#endif
#define CTA_THREADS (THREADS + (MOE_BIG ? 64 : 32))
#ifndef S5
#define S5 0
#endif
#ifndef GRP
#define GRP 1
#endif
#ifndef WB
#define WB 0
#endif
#ifndef A3D
#define A3D 0
#endif
#define RPW_REG 8
#ifndef PAR
#define PAR 0
#endif
#ifndef XW
#define XW 0
#endif
#ifndef MMAN
#define MMAN 0
#endif
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
uint32_t d;
asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
return d;
}
__device__ __forceinline__ void dequant8(uint32_t q, uint32_t* r) {
const uint32_t T = 0x81C081C0u;
r[0] = q & T;
r[1] = (q << 4) & T;
r[2] = __funnelshift_r(q, q, 6) & T;
r[3] = ((q << 6) ^ (q >> 2)) & T;
}
__device__ __forceinline__ uint32_t scale_splat(uint32_t w, uint32_t sel) {
uint32_t x = __byte_perm(w, 0, sel);
return x * 16u + ((232u << 7) | (232u << 23));
}
WGMMA_FNS
struct Units {
int n;
int total;
int e[MAX_UNITS];
int start[MAX_UNITS];
int len[MAX_UNITS];
};
template <int N>
__device__ __forceinline__ void wgmma_n(float* d, const uint32_t* a, uint64_t desc);
#define WG_SPEC(n) template <> __device__ __forceinline__ void wgmma_n<n>(float* d, const uint32_t* a, uint64_t desc) { wgmma_n##n(d, a, desc); }
WG_SPEC(8) WG_SPEC(16) WG_SPEC(24) WG_SPEC(32) WG_SPEC(40) WG_SPEC(48) WG_SPEC(56) WG_SPEC(64)
__device__ __forceinline__ uint32_t hmul2_lo(uint32_t a, uint32_t s) {
uint32_t d;
asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\nmov.b32 %0, {l, l};\nmul.rn.bf16x2 %0, %1, %0;\n}\n" : "=&r"(d) : "r"(a), "r"(s));
return d;
}
__device__ __forceinline__ uint32_t hmul2_hi(uint32_t a, uint32_t s) {
uint32_t d;
asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\nmov.b32 %0, {h, h};\nmul.rn.bf16x2 %0, %1, %0;\n}\n" : "=&r"(d) : "r"(a), "r"(s));
return d;
}
__device__ __forceinline__ void dequant_step(uint4 wv, uint32_t sv, uint32_t (*a)[4]) {
const uint32_t s2 = scale_splat(sv, 0x4140);
const uint32_t wa[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
for (int kt = 0; kt < 4; kt++) {
dequant8(wa[kt], a[kt]);
a[kt][0] = hmul2_lo(a[kt][0], s2);
a[kt][2] = hmul2_lo(a[kt][2], s2);
a[kt][1] = hmul2_hi(a[kt][1], s2);
a[kt][3] = hmul2_hi(a[kt][3], s2);
}
}
#if MMAN
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t* r) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
template <int N>
__device__ __forceinline__ void mma_step(float* acc, uint32_t (*a)[4], uint32_t xbase) {
const int lane = threadIdx.x & 31, row = lane & 7, mi = lane >> 3;
#pragma unroll
for (int nb = 0; nb < N / 8; nb++) {
const uint32_t ra = xbase + (nb * 8 + row) * 128;
#pragma unroll
for (int p = 0; p < 2; p++) {
uint32_t b[4];
ldsm4(ra + (((4 * p + mi) ^ row) << 4), b);
mma16816(acc + nb * 4, a[2 * p], b[0], b[1]);
mma16816(acc + nb * 4, a[2 * p + 1], b[2], b[3]);
}
}
}
#endif
__device__ __forceinline__ void keep(uint32_t (*a)[4]) {
#pragma unroll
for (int kt = 0; kt < 4; kt++)
asm volatile("" : "+r"(a[kt][0]), "+r"(a[kt][1]), "+r"(a[kt][2]), "+r"(a[kt][3]));
}
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
asm volatile(
"{\n.reg .pred p;\nWAIT:\n"
"mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
"@!p bra WAIT;\n}\n" ::"r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ uint64_t evict_first_policy() {
uint64_t pol;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
return pol;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma_2d(uint32_t dst, const CUtensorMap* map, int x, int y, uint32_t bar) {
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
::"r"(dst), "l"(map), "r"(x), "r"(y), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma_3d(uint32_t dst, const CUtensorMap* map, int x, int y, int z, uint32_t bar) {
asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];\n"
::"r"(dst), "l"(map), "r"(x), "r"(y), "r"(z), "r"(bar) : "memory");
}
__device__ __forceinline__ void consumer_sync() { asm volatile("bar.sync 1, %0;\n" ::"n"(THREADS) : "memory"); }
#define NKS 64
#define XB (NT_MAX * KSTEP * 2)
#define WS_BYTES (THREADS * 18)
#define OFF_W (STAGES * XB)
#define OFF_BAR (OFF_W + STAGES * WS_BYTES)
#define BAR_FULL 0
#define BAR_EMPTY (STAGES * 8)
#define BAR_TFULL (2 * STAGES * 8)
#define BAR_TEMPTY (2 * STAGES * 8 + 16)
#if XW
#define BAR_EMPTYW (2 * STAGES * 8 + 32)
#define OFF_TINFO (OFF_BAR + 3 * STAGES * 8 + 32)
#else
#define OFF_TINFO (OFF_BAR + 2 * STAGES * 8 + 32)
#endif
#define SMEM_BYTES (OFF_TINFO + 32 + 1024)
struct ActMaps {
CUtensorMap m[8];
};
struct TileDesc {
int mode, u, rb, ks0, nks;
};
__device__ __forceinline__ TileDesc decode_tile(int tile, int n1, int ntiles, int nrb1, int nrb2) {
TileDesc d;
d.ks0 = 0;
d.nks = NKS;
if (tile >= ntiles) { d.mode = 0; d.u = d.rb = 0; }
else if (tile < n1) { d.mode = 1; d.u = tile / nrb1; d.rb = tile - d.u * nrb1; }
else { const int t2 = tile - n1; d.mode = 2; d.u = t2 / nrb2; d.rb = t2 - d.u * nrb2; }
return d;
}
#if S5
#if STAGES != 8 || GRP != 2 || !WB
#error "S5 needs STAGES 8, GRP 2, WB"
#endif
#define S5_M 0x001F001Fu
#define S5_C (((0x50u << 4) + (232u << 7)) * 0x10001u)
#define S5_GB (2 * THREADS * 16 + THREADS * 4)
#define S5_PASS (4 * 2 * THREADS * 16 + 3 * THREADS * 4)
__device__ __forceinline__ uint32_t s5_word(const unsigned char* smem, int q, int tid) {
return *reinterpret_cast<const uint32_t*>(smem + OFF_W + q * (2 * WS_BYTES) + 2 * THREADS * 16 + tid * 4);
}
__device__ __forceinline__ uint32_t s5_field(uint32_t w, int f, uint32_t add) {
if (f == 0) {
uint32_t r;
asm("mad.lo.u32 %0, %1, 16, %2;" : "=r"(r) : "r"(w & S5_M), "r"(add));
return r;
}
return f == 0 ? (w & S5_M) * 16u + add : ((w & (S5_M << (5 * f))) >> (5 * f - 4)) + add;
}
__device__ __forceinline__ uint32_t s5_pair(const unsigned char* smem, int un, int tid, uint32_t& w, uint32_t& base,
bool first) {
const int j = un + 1;
if (un == 0 || j % 3 == 0) w = s5_word(smem, j / 3, tid);
if (first || un == 0) base = s5_field(w, 0, S5_C);
return s5_field(w, j % 3, base);
}
__device__ __forceinline__ const uint4* s5_codes(const unsigned char* smem, int un, int tid) {
return reinterpret_cast<const uint4*>(smem + OFF_W + (un >> 1) * (2 * WS_BYTES) + (un & 1) * (THREADS * 16)) + tid;
}
__device__ __forceinline__ void dequant_step_s2(uint4 wv, uint32_t s2, uint32_t (*a)[4]) {
const uint32_t wa[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
for (int kt = 0; kt < 4; kt++) {
dequant8(wa[kt], a[kt]);
a[kt][0] = hmul2_lo(a[kt][0], s2);
a[kt][2] = hmul2_lo(a[kt][2], s2);
a[kt][1] = hmul2_hi(a[kt][1], s2);
a[kt][3] = hmul2_hi(a[kt][3], s2);
}
}
#endif
template <int N>
__device__ __forceinline__ void mainloop(uint32_t sb, const unsigned char* smem, float* acc, int nks, uint32_t ph0) {
const int tid = threadIdx.x;
const uint4* wsm = reinterpret_cast<const uint4*>(smem + OFF_W) + tid;
const uint16_t* ssm = reinterpret_cast<const uint16_t*>(smem + OFF_W + THREADS * 16) + tid;
const uint32_t full0 = sb + OFF_BAR + BAR_FULL, empty0 = sb + OFF_BAR + BAR_EMPTY;
#if XW
const uint32_t emptyw0 = sb + OFF_BAR + BAR_EMPTYW;
#else
const uint32_t emptyw0 = empty0;
#endif
uint32_t aA[4][4], aB[4][4];
mbar_wait(full0, ph0);
#if S5
uint32_t s5w, s5b;
{ const uint32_t s2 = s5_pair(smem, 0, tid, s5w, s5b, true); dequant_step_s2(*s5_codes(smem, 0, tid), s2, aA); }
#else
dequant_step(wsm[0], ssm[0], aA);
#endif
const uint64_t desc0 = ((uint64_t)(1024 >> 4) << 32) | (1ull << 62) | (uint64_t)((sb & 0x3FFFF) >> 4);
#if PAR
uint32_t ph = ph0;
#pragma unroll 1
for (int ks0 = 0; ks0 < NKS; ks0 += STAGES, ph ^= 1) {
#else
#pragma unroll 1
for (int ks0 = 0; ks0 < nks; ks0 += STAGES) {
const uint32_t ph = ph0 ^ ((ks0 / STAGES) & 1);
#endif
#pragma unroll
for (int u = 0; u < STAGES; u++) {
uint32_t (*cur)[4] = (u & 1) ? aB : aA;
uint32_t (*nxt)[4] = (u & 1) ? aA : aB;
#if MMAN
if constexpr (N <= MMAN) {
mma_step<N>(acc, cur, sb + (A3D ? (u - u % GRP) * XB + (u % GRP) * N * 128 : u * XB));
} else
#endif
{
wg_fence();
#pragma unroll
for (int kt = 0; kt < 4; kt++) wgmma_n<N>(acc, cur[kt], desc0 + (uint64_t)(((A3D ? (u - u % GRP) * XB + (u % GRP) * N * 128 : u * XB) + kt * 32) >> 4));
wg_commit();
}
if (u + 1 < STAGES || ks0 + STAGES < (PAR ? NKS : nks)) {
const int un = (u + 1) & (STAGES - 1);
if (un % GRP == 0) mbar_wait(full0 + un * 8, (u + 1 < STAGES) ? ph : ph ^ 1);
#if S5
const uint32_t s2 = s5_pair(smem, un, tid, s5w, s5b, false);
dequant_step_s2(*s5_codes(smem, un, tid), s2, nxt);
#else
dequant_step(wsm[un * (WS_BYTES / 16)], ssm[un * (WS_BYTES / 2)], nxt);
#endif
if (XW && un % GRP == GRP - 1) mbar_arrive(emptyw0 + un * 8);
}
#if MMAN
if constexpr (N > MMAN)
#endif
{
wg_wait<0>();
keep(cur);
}
if (u % GRP == GRP - 1) mbar_arrive(empty0 + u * 8);
}
}
}
#if SP16
template <int MODE, int NT>
__device__ __forceinline__ void epilogue(const float* acc, float scale, int start, int T, int rb, int lane, int wi,
__nv_bfloat16* __restrict__ out, int out_ld) {
const int g = lane >> 2, t2 = (lane & 3) * 2;
const bool odd = g & 1;
if (MODE == 1) {
const int col = rb * 64 + wi * 8 + g;
const int o = col & 63;
const int lcol = (col & ~63) + ((o >> 2) & 3) * 16 + ((o >> 1) & 1) * 8 + (o >> 4) * 2 + (o & 1);
#pragma unroll
for (int j = 0; j < NT; j++) {
float h[2];
#pragma unroll
for (int q = 0; q < 2; q++) {
const float gt = acc[j * 4 + q] * scale, up = acc[j * 4 + 2 + q] * scale;
h[q] = gt / (1.f + __expf(-gt)) * up;
}
const __nv_bfloat16 mine = __float2bfloat16(odd ? h[1] : h[0]), give = __float2bfloat16(odd ? h[0] : h[1]);
const __nv_bfloat16 rcv = __ushort_as_bfloat16(
(unsigned short)__shfl_xor_sync(0xffffffffu, (int)__bfloat16_as_ushort(give), 4));
__nv_bfloat162 pr;
pr.x = odd ? rcv : mine;
pr.y = odd ? mine : rcv;
const int tok = j * 8 + t2 + (odd ? 1 : 0);
if (tok < T) *reinterpret_cast<__nv_bfloat162*>(out + (size_t)(start + tok) * out_ld + (lcol & ~1)) = pr;
}
} else {
const int col = rb * 128 + wi * 16 + g;
#pragma unroll
for (int j = 0; j < NT; j++) {
const __nv_bfloat162 t0 = __floats2bfloat162_rn(acc[j * 4 + 0] * scale, acc[j * 4 + 2] * scale);
const __nv_bfloat162 t1 = __floats2bfloat162_rn(acc[j * 4 + 1] * scale, acc[j * 4 + 3] * scale);
const __nv_bfloat162 give = odd ? t0 : t1, mine = odd ? t1 : t0;
const uint32_t rv = __shfl_xor_sync(0xffffffffu, *reinterpret_cast<const uint32_t*>(&give), 4);
const __nv_bfloat162 rcv = *reinterpret_cast<const __nv_bfloat162*>(&rv);
__nv_bfloat162 r0, r1;
r0.x = odd ? rcv.x : mine.x; r0.y = odd ? mine.x : rcv.x;
r1.x = odd ? rcv.y : mine.y; r1.y = odd ? mine.y : rcv.y;
const int tok = j * 8 + t2 + (odd ? 1 : 0);
if (tok < T) {
__nv_bfloat16* row = out + (size_t)(start + tok) * out_ld + (col & ~1);
*reinterpret_cast<__nv_bfloat162*>(row) = r0;
*reinterpret_cast<__nv_bfloat162*>(row + 8) = r1;
}
}
}
}
#endif
#if SP16
template <int MODE>
__device__ __forceinline__ void gemm_tile(uint32_t sb, const unsigned char* smem, const float* __restrict__ gs,
const Units* __restrict__ U, int u, int rb, int nks, uint32_t ph0,
__nv_bfloat16* __restrict__ out, int out_ld, int mrt = 0) {
int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5;
float acc[32];
#pragma unroll
for (int i = 0; i < 32; i++) acc[i] = 0.f;
int nt = min((U->len[u] + 7) >> 3, 8);
switch (nt) {
case 1: mainloop<8>(sb, smem, acc, nks, ph0); break;
case 2: mainloop<16>(sb, smem, acc, nks, ph0); break;
case 3: mainloop<24>(sb, smem, acc, nks, ph0); break;
case 4: mainloop<32>(sb, smem, acc, nks, ph0); break;
case 5: mainloop<40>(sb, smem, acc, nks, ph0); break;
case 6: mainloop<48>(sb, smem, acc, nks, ph0); break;
case 7: mainloop<56>(sb, smem, acc, nks, ph0); break;
default: mainloop<64>(sb, smem, acc, nks, ph0); break;
}
asm volatile("" : "+r"(nt));
const int e = U->e[u], start = U->start[u], T = U->len[u];
const float scale = __ldg(gs + e) * 16384.0f;
const int key = (MODE == 1 || (MODE == 0 && mrt == 1)) ? nt : nt + 8;
#define EPI_CASE(K) case K: epilogue<1, K>(acc, scale, start, T, rb, lane, wi, out, out_ld); break; \
case K + 8: epilogue<2, K>(acc, scale, start, T, rb, lane, wi, out, out_ld); break;
switch (key) {
EPI_CASE(1) EPI_CASE(2) EPI_CASE(3) EPI_CASE(4) EPI_CASE(5) EPI_CASE(6) EPI_CASE(7) EPI_CASE(8)
}
#undef EPI_CASE
}
#else
template <int MODE>
__device__ __forceinline__ void gemm_tile(uint32_t sb, const unsigned char* smem, const float* __restrict__ gs,
const Units* __restrict__ U, int u, int rb, int nks, uint32_t ph0,
__nv_bfloat16* __restrict__ out, int out_ld) {
int e = U->e[u], start = U->start[u], T = U->len[u];
int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5;
float acc[32];
#pragma unroll
for (int i = 0; i < 32; i++) acc[i] = 0.f;
int nt = (T + 7) >> 3;
switch (nt) {
case 1: mainloop<8>(sb, smem, acc, nks, ph0); break;
case 2: mainloop<16>(sb, smem, acc, nks, ph0); break;
case 3: mainloop<24>(sb, smem, acc, nks, ph0); break;
case 4: mainloop<32>(sb, smem, acc, nks, ph0); break;
case 5: mainloop<40>(sb, smem, acc, nks, ph0); break;
case 6: mainloop<48>(sb, smem, acc, nks, ph0); break;
case 7: mainloop<56>(sb, smem, acc, nks, ph0); break;
default: mainloop<64>(sb, smem, acc, nks, ph0); break;
}
float scale = gs[e] * 16384.0f;
int g = lane >> 2, t2 = (lane & 3) * 2;
if (MODE == 1) {
int col = rb * 64 + wi * 8 + g;
int o = col & 63;
int lcol = (col & ~63) + ((o >> 2) & 3) * 16 + ((o >> 1) & 1) * 8 + (o >> 4) * 2 + (o & 1);
#pragma unroll
for (int j = 0; j < 8; j++) {
if (j < nt) {
#pragma unroll
for (int q = 0; q < 2; q++) {
int tok = j * 8 + t2 + q;
if (tok < T) {
float gt = acc[j * 4 + q] * scale, up = acc[j * 4 + 2 + q] * scale;
float h = gt / (1.f + __expf(-gt)) * up;
out[(size_t)(start + tok) * out_ld + lcol] = __float2bfloat16(h);
}
}
}
}
} else {
int col = rb * 128 + wi * 16 + g;
#pragma unroll
for (int j = 0; j < 8; j++) {
if (j < nt) {
#pragma unroll
for (int q = 0; q < 4; q++) {
int tok = j * 8 + t2 + (q & 1);
int cc = col + (q >> 1) * 8;
if (tok < T) out[(size_t)(start + tok) * out_ld + cc] = __float2bfloat16(acc[j * 4 + q] * scale);
}
}
}
}
}
#endif
__device__ __forceinline__ uint32_t norm_pair(uint32_t v, float r, const float* w) {
const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v));
__nv_bfloat162 o = __floats2bfloat162_rn(f.x * r * __ldg(w), f.y * r * __ldg(w + 1));
return *reinterpret_cast<uint32_t*>(&o);
}
__device__ __forceinline__ int ld_acquire(const int* p) {
int v;
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
return v;
}
#define Q_HEAD 0
#define Q_GATHER 1
#define Q_EXIT 2
#define Q_DONE 3
#define SCHED_INTS (Q_DONE + MAX_UNITS)
#define MAX_GP 32
#if MOE_BIG
#define ROUTE_ID(e)                                                            \
int e = -1;                                                                  \
_Pragma("unroll") for (int q = 0; q < RPW_REG; q++) if (j == j0 + q) e = ev[q]; \
if (j >= j0 + RPW_REG) e = r < R ? __ldg(ids + r) - local_start : -1
#else
#define ROUTE_ID(e) int e = r < R ? __ldg(ids + r) - local_start : -1
#endif
struct RouteSmem {
int wc[8][LOCAL];
int off[LOCAL + 1];
Units u;
int my_tok[MAX_GP];
float red[8];
#if MOE_BIG
int rel[2];
#endif
int last;
};
__device__ __forceinline__ void spin_until_geq(const int* p, int v) {
int n = 0;
while (ld_acquire(p) < v) {
__nanosleep(64);
if (++n > (1 << 25)) __trap();
}
}
__device__ __forceinline__ void producer_loop(uint32_t sb, int* __restrict__ sched, const Units* __restrict__ U,
int n1, int ntiles, int nrb1, int nrb2, int total,
const unsigned char* __restrict__ w13, const unsigned char* __restrict__ w2,
const ActMaps* maps1, const ActMaps* maps2, volatile int* tinfo, int fin_mode) {
const uint32_t full0 = sb + OFF_BAR + BAR_FULL, empty0 = sb + OFF_BAR + BAR_EMPTY;
#if XW
const uint32_t emptyw0 = sb + OFF_BAR + BAR_EMPTYW;
#else
const uint32_t emptyw0 = empty0;
#endif
const uint32_t tfull0 = sb + OFF_BAR + BAR_TFULL, tempty0 = sb + OFF_BAR + BAR_TEMPTY;
const uint64_t pol = evict_first_policy();
int slot = 0;
uint32_t tpar = 1;
uint32_t par0 = 1;
bool gathered = false;
for (;;) {
const TileDesc d = decode_tile(atomicAdd(&sched[Q_HEAD], 1), n1, ntiles, nrb1, nrb2);
mbar_wait(tempty0 + slot * 8, tpar);
tinfo[slot * 4 + 0] = d.mode;
tinfo[slot * 4 + 1] = d.u;
tinfo[slot * 4 + 2] = d.rb;
tinfo[slot * 4 + 3] = d.nks;
mbar_arrive(tfull0 + slot * 8);
if (++slot == 2) { slot = 0; tpar ^= 1; }
if (d.mode == 0) {
if (fin_mode == 2) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
break;
}
const bool g1 = d.mode == 1;
const int u = d.u, rb = d.rb;
const int e = U->e[u], start = U->start[u], T = U->len[u];
const int nt = min((T + 7) >> 3, 8);
#if S5
const unsigned char* wsrc = (g1 ? w13 + (size_t)(e * nrb1 + rb) * (NKS / 8) * S5_PASS
: w2 + (size_t)(e * nrb2 + rb) * (NKS / 8) * S5_PASS) + (size_t)(d.ks0 / 8) * S5_PASS;
#else
const unsigned char* wsrc = (g1 ? w13 + (size_t)(e * nrb1 + rb) * NKS * WS_BYTES
: w2 + (size_t)(e * nrb2 + rb) * NKS * WS_BYTES) + (size_t)d.ks0 * WS_BYTES;
#endif
const int kx0 = d.ks0 * KSTEP;
const CUtensorMap* map = g1 ? &maps1->m[nt - 1] : &maps2->m[nt - 1];
const uint32_t bytes = WS_BYTES + nt * 1024;
#if GRP > 1
#pragma unroll 1
for (int s = 0; s < STAGES; s += GRP) {
mbar_wait(emptyw0 + (s + GRP - 1) * 8, par0);
asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#if S5
{
const uint32_t gw = s == 6 ? 2 * THREADS * 16 : S5_GB;
mbar_expect_tx(full0 + s * 8, gw + GRP * nt * 1024);
bulk_g2s(sb + OFF_W + s * WS_BYTES, wsrc + (size_t)(s / 2) * S5_GB, gw, full0 + s * 8, pol);
}
if (0)
#else
mbar_expect_tx(full0 + s * 8, GRP * bytes);
#endif
if (WB) bulk_g2s(sb + OFF_W + s * WS_BYTES, wsrc + (size_t)s * WS_BYTES, GRP * WS_BYTES, full0 + s * 8, pol);
else for (int j = 0; j < GRP; j++)
bulk_g2s(sb + OFF_W + (s + j) * WS_BYTES, wsrc + (size_t)(s + j) * WS_BYTES, WS_BYTES, full0 + s * 8, pol);
}
if (g1) {
if (!gathered) {
spin_until_geq(&sched[Q_GATHER], total);
asm volatile("fence.proxy.async.global;\n" ::: "memory");
gathered = true;
}
} else {
spin_until_geq(&sched[Q_DONE + u], nrb1);
asm volatile("fence.proxy.async.global;\n" ::: "memory");
}
#pragma unroll 1
for (int s = 0; s < STAGES; s += GRP) {
if (XW) mbar_wait(empty0 + (s + GRP - 1) * 8, par0);
asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
if (A3D) tma_3d(sb + s * XB, map, 0, start, (kx0 >> 6) + s, full0 + s * 8);
else for (int j = 0; j < GRP; j++) tma_2d(sb + (s + j) * XB, map, kx0 + (s + j) * KSTEP, start, full0 + s * 8);
}
uint32_t par = par0 ^ 1;
#pragma unroll 1
for (int ks = STAGES; ks < d.nks; ks += GRP) {
const int s = ks & (STAGES - 1);
mbar_wait(emptyw0 + (s + GRP - 1) * 8, par);
asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#if S5
{
const uint32_t gw = s == 6 ? 2 * THREADS * 16 : S5_GB;
mbar_expect_tx(full0 + s * 8, gw + GRP * nt * 1024);
bulk_g2s(sb + OFF_W + s * WS_BYTES, wsrc + (size_t)(ks / 8) * S5_PASS + (size_t)(s / 2) * S5_GB, gw,
full0 + s * 8, pol);
}
if (0)
#else
mbar_expect_tx(full0 + s * 8, GRP * bytes);
#endif
if (WB) bulk_g2s(sb + OFF_W + s * WS_BYTES, wsrc + (size_t)ks * WS_BYTES, GRP * WS_BYTES, full0 + s * 8, pol);
else for (int j = 0; j < GRP; j++)
bulk_g2s(sb + OFF_W + (s + j) * WS_BYTES, wsrc + (size_t)(ks + j) * WS_BYTES, WS_BYTES, full0 + s * 8, pol);
if (XW) mbar_wait(empty0 + (s + GRP - 1) * 8, par);
asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
if (A3D) tma_3d(sb + s * XB, map, 0, start, (kx0 >> 6) + ks, full0 + s * 8);
else for (int j = 0; j < GRP; j++) tma_2d(sb + (s + j) * XB, map, kx0 + (ks + j) * KSTEP, start, full0 + s * 8);
if (s + GRP == STAGES) par ^= 1;
}
#else
#pragma unroll 1
for (int s = 0; s < STAGES; s++) {
mbar_wait(empty0 + s * 8, par0);
mbar_expect_tx(full0 + s * 8, bytes);
bulk_g2s(sb + OFF_W + s * WS_BYTES, wsrc + (size_t)s * WS_BYTES, WS_BYTES, full0 + s * 8, pol);
}
if (g1) {
if (!gathered) {
spin_until_geq(&sched[Q_GATHER], total);
asm volatile("fence.proxy.async.global;\n" ::: "memory");
gathered = true;
}
} else {
spin_until_geq(&sched[Q_DONE + u], nrb1);
asm volatile("fence.proxy.async.global;\n" ::: "memory");
}
#pragma unroll 1
for (int s = 0; s < STAGES; s++) tma_2d(sb + s * XB, map, kx0 + s * KSTEP, start, full0 + s * 8);
uint32_t par = par0 ^ 1;
#pragma unroll 1
for (int ks = STAGES; ks < d.nks; ks++) {
const int s = ks & (STAGES - 1);
mbar_wait(empty0 + s * 8, par);
mbar_expect_tx(full0 + s * 8, bytes);
bulk_g2s(sb + OFF_W + s * WS_BYTES, wsrc + (size_t)ks * WS_BYTES, WS_BYTES, full0 + s * 8, pol);
tma_2d(sb + s * XB, map, kx0 + ks * KSTEP, start, full0 + s * 8);
if (s == STAGES - 1) par ^= 1;
}
#endif
par0 ^= (d.nks / STAGES) & 1;
}
}
__global__ void __launch_bounds__(CTA_THREADS, 2)
moe_fused(const __nv_bfloat16* __restrict__ x, const int* __restrict__ ids, int R, const int* __restrict__ local_start_p,
const unsigned char* __restrict__ w13q, const float* __restrict__ gs13,
const unsigned char* __restrict__ w2q, const float* __restrict__ gs2,
const __grid_constant__ ActMaps maps1, const __grid_constant__ ActMaps maps2,
__nv_bfloat16* __restrict__ xs, __nv_bfloat16* __restrict__ inter, __nv_bfloat16* __restrict__ y,
int* __restrict__ pos_of_route, int* __restrict__ sched, int H, int I,
const float* __restrict__ pre_w, float pre_eps, int fin_mode) {
extern __shared__ unsigned char smem_dyn[];
__shared__ RouteSmem rs;
const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
const int local_start = __ldg(local_start_p);
const uint32_t sb0 = (uint32_t)__cvta_generic_to_shared(smem_dyn);
const uint32_t pad = (1024 - (sb0 & 1023)) & 1023;
unsigned char* smem = smem_dyn + pad;
const uint32_t sb = sb0 + pad;
if (tid == 0) {
for (int s = 0; s < STAGES; s++) {
mbar_init(sb + OFF_BAR + BAR_FULL + s * 8, 1);
mbar_init(sb + OFF_BAR + BAR_EMPTY + s * 8, THREADS);
#if XW
mbar_init(sb + OFF_BAR + BAR_EMPTYW + s * 8, THREADS);
#endif
}
for (int s = 0; s < 2; s++) {
mbar_init(sb + OFF_BAR + BAR_TFULL + s * 8, 1);
mbar_init(sb + OFF_BAR + BAR_TEMPTY + s * 8, THREADS);
}
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
const int nrounds = (R + 31) >> 5, rpw = (nrounds + 7) >> 3;
const int j0 = w * rpw, j1 = w < 8 ? min(nrounds, j0 + rpw) : 0;
const unsigned lt = (1u << lane) - 1;
if (w < 8) rs.wc[w][lane] = 0;
__syncwarp();
#if MOE_BIG
int ev[RPW_REG];
#pragma unroll
for (int q = 0; q < RPW_REG; q++) {
const int r = (j0 + q) * 32 + lane;
ev[q] = (j0 + q < j1 && r < R) ? __ldg(ids + r) - local_start : -1;
}
#endif
for (int j = j0; j < j1; j++) {
int r = j * 32 + lane;
ROUTE_ID(e);
if ((unsigned)e >= LOCAL) e = -1;
unsigned m = __match_any_sync(0xffffffffu, e);
if (e >= 0 && (m & lt) == 0) rs.wc[w][e] += __popc(m);
__syncwarp();
}
__syncthreads();
int pre = 0, c = 0;
if (w < 8) {
#pragma unroll
for (int w2 = 0; w2 < 8; w2++) {
int v = rs.wc[w2][lane];
pre += w2 < w ? v : 0;
c += v;
}
}
if (w == 0) {
int incl = c;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
int v = __shfl_up_sync(0xffffffffu, incl, o);
if (lane >= o) incl += v;
}
rs.off[lane] = incl - c;
int total = __shfl_sync(0xffffffffu, incl, 31);
if (lane == 31) rs.off[32] = incl;
int rank = 0;
for (int j = 0; j < 32; j++) {
int cj = __shfl_sync(0xffffffffu, c, j);
rank += (cj > c) || (cj == c && j < lane);
}
int nch = (c + NT_MAX - 1) / NT_MAX;
int ubase = 0, nu = 0;
for (int j = 0; j < 32; j++) {
int rj = __shfl_sync(0xffffffffu, rank, j), nj = __shfl_sync(0xffffffffu, nch, j);
ubase += rj < rank ? nj : 0;
nu += nj;
}
int per = nch ? (((c + nch - 1) / nch + 7) & ~7) : 0;
for (int q = 0; q < nch; q++) {
rs.u.e[ubase + q] = lane;
rs.u.start[ubase + q] = incl - c + q * per;
rs.u.len[ubase + q] = min(per, c - q * per);
}
if (lane == 0) { rs.u.n = nu; rs.u.total = total; }
}
__syncthreads();
const int total = rs.u.total;
const int gp = (total + gridDim.x - 1) / gridDim.x;
const int g0 = blockIdx.x * gp, g1 = min(total, g0 + gp);
if (w < 8) rs.wc[w][lane] = rs.off[lane] + pre;
__syncwarp();
for (int j = j0; j < j1; j++) {
int r = j * 32 + lane;
ROUTE_ID(e);
if ((unsigned)e >= LOCAL) e = -1;
unsigned m = __match_any_sync(0xffffffffu, e);
int p = -1;
if (e >= 0) p = rs.wc[w][e] + __popc(m & lt);
__syncwarp();
if (e >= 0 && (m & lt) == 0) rs.wc[w][e] += __popc(m);
__syncwarp();
if (blockIdx.x == 0 && r < R) pos_of_route[r] = p;
if (p >= g0 && p < g1) rs.my_tok[p - g0] = r >> 3;
}
__syncthreads();
if (tid < THREADS) {
for (int p = g0; p < g1; p++) {
const uint32_t* src = reinterpret_cast<const uint32_t*>(x + (size_t)rs.my_tok[p - g0] * H);
uint4* dst = reinterpret_cast<uint4*>(xs + (size_t)p * H);
float ss = 0.f;
for (int i = tid; i < H / 8; i += THREADS) {
const uint4 v = __ldg(reinterpret_cast<const uint4*>(src) + i);
const uint32_t vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
for (int j = 0; j < 4; j++) {
const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv[j]));
ss += f.x * f.x + f.y * f.y;
}
}
#pragma unroll
for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
if (lane == 0) rs.red[w] = ss;
consumer_sync();
float tot = 0.f;
#pragma unroll
for (int j = 0; j < THREADS / 32; j++) tot += rs.red[j];
const float rn = rsqrtf(tot / H + pre_eps);
for (int i = tid; i < H / 8; i += THREADS) {
int c8 = i >> 3, kt = (i >> 1) & 3, h = i & 1;
int base = (c8 * 64 + 4 * kt + 2 * h) >> 1;
const float* wp = pre_w + 2 * base;
uint4 v;
v.x = norm_pair(__ldg(src + base), rn, wp);
v.y = norm_pair(__ldg(src + base + 8), rn, wp + 16);
v.z = norm_pair(__ldg(src + base + 16), rn, wp + 32);
v.w = norm_pair(__ldg(src + base + 24), rn, wp + 48);
dst[i] = v;
}
consumer_sync();
}
}
__syncthreads();
if (tid == 0 && g1 > g0)
asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(&sched[Q_GATHER]), "r"(g1 - g0) : "memory");
const Units* U = &rs.u;
const int nrb1 = 2 * I / 128, nrb2 = H / 128;
const int nu = U->n, n1 = nu * nrb1, ntiles = n1 + nu * nrb2;
volatile int* tinfo = reinterpret_cast<volatile int*>(smem + OFF_TINFO);
if (w == 8) {
if (lane == 0)
producer_loop(sb, sched, U, n1, ntiles, nrb1, nrb2, total, w13q, w2q, &maps1, &maps2, tinfo, fin_mode);
#if MOE_BIG
} else if (w == 9) {
for (int k = 0;; k++) {
asm volatile("bar.sync 2, %0;\n" ::"n"(THREADS + 32) : "memory");
const int uu = ((volatile int*)rs.rel)[k & 1];
if (uu < 0) break;
if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" ::"l"(&sched[Q_DONE + uu]) : "memory");
}
#endif
} else {
const uint32_t tfull0 = sb + OFF_BAR + BAR_TFULL, tempty0 = sb + OFF_BAR + BAR_TEMPTY;
int slot = 0;
uint32_t tpar = 0, ph0 = 0;
int nrel = 0;
(void)nrel;
for (;;) {
mbar_wait(tfull0 + slot * 8, tpar);
const int mode = tinfo[slot * 4 + 0], u = tinfo[slot * 4 + 1], rb = tinfo[slot * 4 + 2];
const int nks = tinfo[slot * 4 + 3];
mbar_arrive(tempty0 + slot * 8);
if (++slot == 2) { slot = 0; tpar ^= 1; }
if (mode == 0) {
#if MOE_BIG
if (tid == 0) ((volatile int*)rs.rel)[nrel & 1] = -1;
#if BARFIX
asm volatile("bar.sync 2, %0;\n" ::"n"(THREADS + 32) : "memory");
#else
asm volatile("bar.arrive 2, %0;\n" ::"n"(THREADS + 32) : "memory");
#endif
#endif
if (fin_mode == 3) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
break;
}
#if SP16
gemm_tile<0>(sb, smem, mode == 1 ? gs13 : gs2, U, u, rb, nks, ph0, mode == 1 ? inter : y, mode == 1 ? I : H, mode);
if (mode == 1) {
#else
if (mode == 1) {
gemm_tile<1>(sb, smem, gs13, U, u, rb, nks, ph0, inter, I);
#endif
#if MOE_BIG
if (tid == 0) ((volatile int*)rs.rel)[nrel & 1] = u;
nrel++;
#if BARFIX
asm volatile("bar.sync 2, %0;\n" ::"n"(THREADS + 32) : "memory");
#else
asm volatile("bar.arrive 2, %0;\n" ::"n"(THREADS + 32) : "memory");
#endif
#else
consumer_sync();
if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" ::"l"(&sched[Q_DONE + u]) : "memory");
#endif
#if !SP16
} else {
gemm_tile<2>(sb, smem, gs2, U, u, rb, nks, ph0, y, H);
#endif
}
ph0 ^= (nks / STAGES) & 1;
}
}
}
#define FIN_NT 512
#define FIN_SMEM (8 * 4096 * 2)
template <bool PDLF>
__global__ void __launch_bounds__(FIN_NT) finalize_kernel(__nv_bfloat16* y, int* pos_of_route,
float* topk_w, const float* __restrict__ nw,
__nv_bfloat16* __restrict__ out, int H, float eps, int* __restrict__ sched) {
extern __shared__ uint4 rows_s[];
__shared__ float red[FIN_NT / 32][8];
__shared__ float inv_s[8];
int t = blockIdx.x, tid = threadIdx.x;
float wn[8];
{
float4 a = reinterpret_cast<const float4*>(nw)[tid * 2], b = reinterpret_cast<const float4*>(nw)[tid * 2 + 1];
wn[0] = a.x; wn[1] = a.y; wn[2] = a.z; wn[3] = a.w; wn[4] = b.x; wn[5] = b.y; wn[6] = b.z; wn[7] = b.w;
}
if (PDLF) asm volatile("griddepcontrol.wait;" ::: "memory");
if (t == 0)
for (int i = tid; i < SCHED_INTS; i += FIN_NT) sched[i] = 0;
int pp[8];
#pragma unroll
for (int s = 0; s < 8; s++) pp[s] = pos_of_route[t * 8 + s];
const float tw = tid < 8 ? topk_w[t * 8 + tid] : 0.f;
float ss[8];
#pragma unroll
for (int s = 0; s < 8; s++) {
ss[s] = 0.f;
if (pp[s] >= 0) {
uint4 raw = reinterpret_cast<const uint4*>(y + (size_t)pp[s] * H)[tid];
rows_s[s * FIN_NT + tid] = raw;
const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
for (int i = 0; i < 8; i++) {
float v = __bfloat162float(h[i]) * wn[i];
ss[s] += v * v;
}
}
}
#pragma unroll
for (int s = 0; s < 8; s++) {
float x = ss[s];
for (int o2 = 16; o2 > 0; o2 >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o2);
if ((tid & 31) == 0) red[tid >> 5][s] = x;
}
__syncthreads();
if (tid < 8) {
float x = 0.f;
for (int i = 0; i < FIN_NT / 32; i++) x += red[i][tid];
inv_s[tid] = pp[tid] >= 0 ? tw * rsqrtf(x / H + eps) : 0.f;
}
__syncthreads();
float o[8];
#pragma unroll
for (int i = 0; i < 8; i++) o[i] = 0.f;
#pragma unroll
for (int s = 0; s < 8; s++) {
if (pp[s] >= 0) {
const float iv = inv_s[s];
uint4 raw = rows_s[s * FIN_NT + tid];
const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
for (int i = 0; i < 8; i++) o[i] += (__bfloat162float(h[i]) * wn[i]) * iv;
}
}
uint4 res;
__nv_bfloat16* rh = reinterpret_cast<__nv_bfloat16*>(&res);
#pragma unroll
for (int i = 0; i < 8; i++) rh[i] = __float2bfloat16(o[i]);
reinterpret_cast<uint4*>(out + (size_t)t * H)[tid] = res;
}
typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static ActMaps act_maps(void* base, int rows, int K) {
static EncodeTiledFn encode = nullptr;
if (!encode) {
void* fn = nullptr;
cudaDriverEntryPointQueryResult q;
TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) ==
cudaSuccess && fn && q == cudaDriverEntryPointSuccess);
encode = reinterpret_cast<EncodeTiledFn>(fn);
}
ActMaps maps;
for (int j = 0; j < 8; j++) {
#if A3D
cuuint64_t dims[3] = {(cuuint64_t)KSTEP, (cuuint64_t)rows, (cuuint64_t)(K / KSTEP)};
cuuint64_t strides[2] = {(cuuint64_t)K * 2, (cuuint64_t)KSTEP * 2};
cuuint32_t box[3] = {KSTEP, (cuuint32_t)(8 * (j + 1)), (cuuint32_t)GRP};
cuuint32_t es[3] = {1, 1, 1};
CUresult r = encode(&maps.m[j], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, base, dims, strides, box, es,
#else
cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)rows};
cuuint64_t strides[1] = {(cuuint64_t)K * 2};
cuuint32_t box[2] = {KSTEP, (cuuint32_t)(8 * (j + 1))};
cuuint32_t es[2] = {1, 1};
CUresult r = encode(&maps.m[j], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, base, dims, strides, box, es,
#endif
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed");
}
return maps;
}
void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topk_w, torch::Tensor w13q, torch::Tensor gs13,
torch::Tensor w2q, torch::Tensor gs2, torch::Tensor nw, torch::Tensor pos_of_route, torch::Tensor xs,
torch::Tensor inter, torch::Tensor y, torch::Tensor out, torch::Tensor sched, torch::Tensor local_start,
torch::Tensor pre_w, double pre_eps, int64_t fin_mode) {
auto stream = at::cuda::getCurrentCUDAStream();
int M = x.size(0), H = x.size(1);
int I = inter.size(1);
int R = M * 8;
TORCH_CHECK(H == NKS * KSTEP && I == NKS * KSTEP);
size_t smem = SMEM_BYTES;
static int grid = 0;
if (!grid) {
cudaFuncSetAttribute(moe_fused, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
int per_sm = 0, sms = 0, dev = 0;
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, moe_fused, CTA_THREADS, smem);
grid = sms * (per_sm > 0 ? per_sm : 1);
}
TORCH_CHECK(R <= MAX_GP * grid, "too many routes for the gather slices");
ActMaps maps1 = act_maps(xs.data_ptr(), R, H), maps2 = act_maps(inter.data_ptr(), R, I);
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(grid);
cfg.blockDim = dim3(CTA_THREADS);
cfg.dynamicSmemBytes = smem;
cfg.stream = stream;
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeCooperative;
attr[0].val.cooperative = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, moe_fused, (const __nv_bfloat16*)x.data_ptr(), (const int*)ids.data_ptr<int>(),
R, (const int*)local_start.data_ptr<int>(), (const unsigned char*)w13q.data_ptr(), (const float*)gs13.data_ptr<float>(),
(const unsigned char*)w2q.data_ptr(), (const float*)gs2.data_ptr<float>(), maps1, maps2,
(__nv_bfloat16*)xs.data_ptr(), (__nv_bfloat16*)inter.data_ptr(),
(__nv_bfloat16*)y.data_ptr(), pos_of_route.data_ptr<int>(), sched.data_ptr<int>(), H, I,
(const float*)pre_w.data_ptr<float>(), (float)pre_eps, (int)fin_mode));
static bool fin_attr = false;
if (!fin_attr) {
C10_CUDA_CHECK(cudaFuncSetAttribute(finalize_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, FIN_SMEM));
C10_CUDA_CHECK(cudaFuncSetAttribute(finalize_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, FIN_SMEM));
fin_attr = true;
}
TORCH_CHECK(H == FIN_NT * 8, "finalize_kernel: one thread per 8 columns");
if (fin_mode >= 1) {
cudaLaunchConfig_t fcfg = {};
fcfg.gridDim = dim3(M);
fcfg.blockDim = dim3(FIN_NT);
fcfg.dynamicSmemBytes = FIN_SMEM;
fcfg.stream = stream;
cudaLaunchAttribute fattr[1];
fattr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
fattr[0].val.programmaticStreamSerializationAllowed = 1;
fcfg.attrs = fattr;
fcfg.numAttrs = 1;
C10_CUDA_CHECK(cudaLaunchKernelEx(&fcfg, finalize_kernel<true>, (__nv_bfloat16*)y.data_ptr(), pos_of_route.data_ptr<int>(),
topk_w.data_ptr<float>(), (const float*)nw.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(),
H, 1e-8f, sched.data_ptr<int>()));
} else {
finalize_kernel<false><<<M, FIN_NT, FIN_SMEM, stream>>>((__nv_bfloat16*)y.data_ptr(), pos_of_route.data_ptr<int>(),
topk_w.data_ptr<float>(), nw.data_ptr<float>(),
(__nv_bfloat16*)out.data_ptr(), H, 1e-8f, sched.data_ptr<int>());
}
}
""".replace("WGMMA_FNS", _wgmma_fns())

FUSED_BIG_CPP = r"""
void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topk_w, torch::Tensor w13q, torch::Tensor gs13,
                 torch::Tensor w2q, torch::Tensor gs2, torch::Tensor nw, torch::Tensor pos_of_route, torch::Tensor xs,
                 torch::Tensor inter, torch::Tensor y, torch::Tensor out, torch::Tensor sched, torch::Tensor local_start,
                 torch::Tensor pre_w, double pre_eps, int64_t fin_mode);
"""

FIN_MODE_BIG = 2
FUSED_BIG_MIN_TOKENS = 128
_fused_big_ext = {}


V6_P5FIX = True
V6_P5PERF = True
V6_S5 = True
V10_P5_PXM = True
V10_P5PXM_FLAGS = ["-DPAR=1", "-DXW=1", "-DMMAN=8"]


def _fused_big_module(s5=None):
    """The MOE_BIG build; s5: the 5-bit-scale (S5) variant, which takes the w13m5/w2m5 bank (default V6_S5)."""
    s5 = V6_S5 if s5 is None else s5
    if s5 not in _fused_big_ext:
        tag = "_v6p5" + ("fix" if V6_P5FIX else "") + ("perf" if V6_P5PERF else "") + ("_s5pp" if s5 else "") + ("_v10pxm" if V10_P5_PXM else "")
        _fused_big_ext[s5] = load_inline(
            name="okc_moe_fused_a77_big_g2wa_x3sp_v9h_a131_pf2_a163fs_a226ex_a362" + tag, cpp_sources=FUSED_BIG_CPP, cuda_sources=FUSED_BIG_SRC,
            functions=["moe_forward"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-lineinfo",
                               "-DMOE_BIG=1", "-DGRP=2", "-DWB=1", "-DA3D=1",
                               f"-DBARFIX={int(V6_P5FIX)}", f"-DSP16={int(V6_P5PERF)}", f"-DS5={int(s5)}"] + (V10_P5PXM_FLAGS if V10_P5_PXM else []),
            verbose=False)
    return _fused_big_ext[s5]


S5_LO = 0x50


def _s5_repack(m):
    """merged bank [E, n, 4608] (stage rb * 64 + ks: 4096 B codes, then 256 threads x 2 B scales: row g, row g + 8)
    -> the S5 layout [E, n / 8, 35840] (see FUSED_BIG_SRC), or None if a pass's scales don't fit the 5-bit code.
    a122: the base is per (thread, row, pass), over its 8 scales, so it fits unless they span >= 32 codes."""
    E, n, _ = m.shape
    nrb = n // 64
    s = m[:, :, 4096:].reshape(E, nrb, 8, 8, 8, 8, 4, 2)
    lo, hi = s.amin(3, keepdim=True).int(), s.amax(3, keepdim=True).int()
    lo = lo.clamp(max=S5_LO + 31)
    if not bool(((lo >= S5_LO) & (hi - lo < 32)).all()):
        return None
    dev = m.device
    sh = 5 * torch.arange(3, device=dev).view(1, 1, 1, 3, 1, 1) + 16 * torch.arange(2, device=dev).view(1, 1, 1, 1, 1, 2)
    out = torch.empty((E, nrb, 8, 35840), dtype=torch.uint8, device=dev)
    for e in range(E):
        codes = m[e, :, :4096].reshape(nrb, 8, 8, 4096)
        d = (s[e].int() - lo[e]).reshape(nrb, 8, 8, 256, 2)
        b = (lo[e] - S5_LO).reshape(nrb, 8, 1, 256, 2)
        f = torch.cat((b, d), dim=2).view(nrb, 8, 3, 3, 256, 2).long()
        w = (f << sh).sum((3, 5))
        w = torch.where(w >= 2**31, w - 2**32, w).int().contiguous().view(torch.uint8).view(nrb, 8, 3, 1024)
        parts = []
        for q in range(4):
            parts += [codes[:, :, 2 * q], codes[:, :, 2 * q + 1]] + ([w[:, :, q]] if q < 3 else [])
        out[e] = torch.cat(parts, dim=2)
    return out.view(E, nrb * 8, 35840)


def _merge(q, s):
    """codes [E, n*256*4] int32 + scales [E, n*256] uint8 pairs -> [E, n, 256*16 + 256*2] bytes: per (row block,
    k step) the 4 KB of codes then the 512 B of scales, which the producer warp loads with one bulk copy."""
    E = q.shape[0]
    qb = q.view(torch.uint8).view(E, -1, FUSED_THREADS * 16)
    sb = s.view(E, -1, FUSED_THREADS * 2)
    return torch.cat((qb, sb), dim=2).contiguous()


_fused_own_module()
if V6_P1:
    _fused_n32_module(V6_S5 and V12_N32_S5)
_fused_big_module()


M8_MAX_TOKENS = 8
M8_SRC = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
PDL_FNS
namespace okc_m8 {
constexpr int ITEM = 36864, CODES = 32768, KW = 8, CH = 8, NT = (KW + 2) * 32, T1 = 512, T2 = 256, H = 4096, RR = 4;
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(b)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t tx) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(b)), "r"(tx) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
asm volatile(
"{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n" ::"r"(
smem_u32(b)),
"r"(parity)
: "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
asm volatile(
"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(
smem_u32(dst)),
"l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol)
: "memory");
}
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ int ld_acquire(const int* p) {
int v;
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
return v;
}
__device__ __forceinline__ void red_release_add(int* p, int v) {
asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
uint32_t d;
asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
return d;
}
__device__ __forceinline__ void dequant8(uint32_t q, uint32_t* r) {
const uint32_t T = 0x81C081C0u;
r[0] = q & T;
r[1] = (q << 4) & T;
r[2] = __funnelshift_r(q, q, 6) & T;
r[3] = ((q << 6) ^ (q >> 2)) & T;
}
__device__ __forceinline__ uint32_t scale_splat(uint32_t w, uint32_t sel) {
uint32_t x = __byte_perm(w, 0, sel);
return x * 16u + ((232u << 7) | (232u << 23));
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
asm volatile(
"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ bool mbar_test(uint64_t* b, uint32_t parity) {
uint32_t ok;
asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok) : "r"(smem_u32(b)), "r"(parity) : "memory");
return ok != 0;
}
__device__ __forceinline__ int nth_bit(uint32_t m, int k) {
for (int i = 0; i < k; i++) m &= m - 1;
return __ffs(m) - 1;
}
__device__ __forceinline__ uint32_t active_mask(const int* __restrict__ ids, int T, int ls, int lane) {
uint32_t bits = 0;
for (int r = lane; r < T * 8; r += 32) {
const int e = (ids[r] - ls) & 255;
if (e < 32) bits |= 1u << e;
}
return __reduce_or_sync(0xffffffffu, bits);
}
__device__ __forceinline__ uint32_t active_mask_poll(const int* fids, int T, int ls, int lane, int nap = 0) {
uint32_t bits = 0;
for (int r = lane; r < T * 8; r += 32) {
int v;
while (true) {
asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(fids + r) : "memory");
if (v != 0) break;
if (nap) __nanosleep(nap);
}
const int e = (v - 1 - ls) & 255;
if (e < 32) bits |= 1u << e;
}
return __reduce_or_sync(0xffffffffu, bits);
}
__host__ __device__ constexpr size_t INTER_OFF(int S) {
return (S * ITEM + 16 * S + 16 * RR + RR * KW * 32 * 16 + 127) / 128 * 128;
}
constexpr int UN = 1024, UOUT = 8192;
__host__ __device__ constexpr size_t UROWS_OFF(int S) { return (INTER_OFF(S) + 8 * H * 2 + 24 + 127) / 128 * 128; }
#ifndef M8_TRIG
#define M8_TRIG 3
#endif
template <bool CG>
__device__ __forceinline__ void load_b(uint32_t (*b)[8], const __nv_bfloat16* src, int T, int warp, int lane) {
const int g = lane >> 2, t = lane & 3;
#pragma unroll
for (int i = 0; i < CH; i++) {
uint4 u0 = make_uint4(0, 0, 0, 0), u1 = u0;
if (g < T) {
const uint4* p = reinterpret_cast<const uint4*>(src + (size_t)g * H + (warp * CH + i) * 64 + 16 * t);
if (CG) {
u0 = __ldcg(p);
u1 = __ldcg(p + 1);
} else {
u0 = p[0];
u1 = p[1];
}
}
b[i][0] = u0.x; b[i][1] = u0.y; b[i][2] = u0.z; b[i][3] = u0.w;
b[i][4] = u1.x; b[i][5] = u1.y; b[i][6] = u1.z; b[i][7] = u1.w;
}
}
template <int STAGES, bool NORM, bool UNP = false, int POLL = NORM>
__global__ void __launch_bounds__(NT, 1)
fused(const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w2, const float* __restrict__ gs1,
const float* __restrict__ gs2, const __nv_bfloat16* __restrict__ x, const int* __restrict__ ids,
const int* __restrict__ local_start, int T, __nv_bfloat16* __restrict__ inter, __nv_bfloat16* __restrict__ y,
int* __restrict__ sync, const float* __restrict__ ssq, float eps, const __nv_bfloat16* __restrict__ post_w,
float* __restrict__ rssq, const float* __restrict__ tw, float feps, float* __restrict__ ssqw,
const __nv_bfloat16* __restrict__ uw, __nv_bfloat16* __restrict__ fout) {
extern __shared__ __align__(128) uint8_t smem[];
uint64_t* full = reinterpret_cast<uint64_t*>(smem + STAGES * ITEM);
uint64_t* empty = full + STAGES;
uint64_t* rfull = empty + STAGES;
uint64_t* rempty = rfull + RR;
float4* red = reinterpret_cast<float4*>(rempty + RR);
__nv_bfloat16* binter = reinterpret_cast<__nv_bfloat16*>(smem + INTER_OFF(STAGES));
uint64_t* bfull = reinterpret_cast<uint64_t*>(binter + 8 * H);
uint64_t* bempty = bfull + 1;
int* done1 = sync;
int* exit_cnt = sync + 32;
uint64_t* ubar = bempty + 1;
const uint8_t* urows = smem + UROWS_OFF(STAGES);
int* fids = sync + 40;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
if (UNP && tid == 0 && blockIdx.x * KW < UN) {
uint64_t pol;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
mbar_init(ubar, 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
mbar_expect_tx(ubar, KW * H * 2);
bulk_g2s((void*)urows, uw + (size_t)blockIdx.x * KW * H, KW * H * 2, ubar, pol);
}
if (!UNP || M8_TRIG == 3) pdl_trigger();
const uint32_t mask = POLL ? active_mask_poll(fids, T, local_start[0], lane,
POLL == 2 && warp != KW ? 256 : 0)
: active_mask(ids, T, local_start[0], lane);
const int n_act = __popc(mask);
const int G = gridDim.x, c = blockIdx.x;
const int N1 = n_act * T1, N2 = n_act * T2;
const int cnt1 = c < N1 ? (N1 - 1 - c) / G + 1 : 0;
constexpr bool A2 = !NORM;
const int NA2 = n_act > 1 ? N2 - (A2 ? 2 : 1) * T2 : 0, NM2 = n_act > 1 ? N2 - T2 : 0;
const int bA2 = (int)((long long)c * NA2 / G), ca2 = (int)((long long)(c + 1) * NA2 / G) - bA2;
const int bB2 = c * T2 / G, cb2 = (c + 1) * T2 / G - bB2;
const int cm2 = A2 && n_act > 1 ? cb2 : 0, cnt2 = n_act > 0 ? ca2 + cm2 + cb2 : 0;
const int cnt = cnt1 + cnt2;
auto tile_of = [&](int n) {
const int k = n - cnt1;
return n < cnt1 ? c + n * G : k < ca2 ? bA2 + k : k < ca2 + cm2 ? NA2 + bB2 + (k - ca2) : NM2 + bB2 + (k - ca2 - cm2);
};
if (tid == 0) {
for (int s = 0; s < STAGES; s++) {
mbar_init(&full[s], 1);
mbar_init(&empty[s], KW);
}
for (int r = 0; r < RR; r++) {
mbar_init(&rfull[r], KW);
mbar_init(&rempty[r], 1);
}
mbar_init(bfull, 1);
mbar_init(bempty, KW);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
if (warp == KW) {
if (lane == 0) {
uint64_t pol;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
int pend = -1, plast = -1, nb = 0;
auto try_inter = [&]() -> bool {
if (ld_acquire(done1 + pend) < T1) return false;
if (nb > 0) mbar_wait(bempty, (nb - 1) & 1);
asm volatile("fence.proxy.async.global;\n\tfence.proxy.async.shared::cta;" ::: "memory");
mbar_expect_tx(bfull, T * H * 2);
bulk_g2s(binter, inter + (size_t)pend * 8 * H, T * H * 2, bfull, pol);
nb++;
pend = -1;
return true;
};
for (int n = 0; n < cnt; n++) {
const int s = n % STAGES;
if (n >= STAGES) {
const uint32_t par = ((n / STAGES) & 1) ^ 1;
if (pend >= 0)
while (!mbar_test(&empty[s], par))
if (pend >= 0) try_inter();
mbar_wait(&empty[s], par);
}
const int j = tile_of(n);
const uint8_t* src = n < cnt1 ? w1 + ((size_t)nth_bit(mask, j / T1) * T1 + j % T1) * ITEM
: w2 + ((size_t)nth_bit(mask, j / T2) * T2 + j % T2) * ITEM;
mbar_expect_tx(&full[s], ITEM);
bulk_g2s(smem + s * ITEM, src, ITEM, &full[s], pol);
if (n >= cnt1 && j / T2 != plast) {
if (pend >= 0) while (!try_inter()) __nanosleep(32);
pend = plast = j / T2;
try_inter();
}
}
while (pend >= 0 && !try_inter()) __nanosleep(32);
}
return;
}
const int e_lane = lane < n_act ? nth_bit(mask, lane) : 0;
const float gs1_lane = lane < n_act ? gs1[e_lane] * 16384.0f : 0.f;
const float gs2_lane = lane < n_act ? gs2[e_lane] * 16384.0f : 0.f;
const int g = lane >> 2, t = lane & 3;
pdl_wait();
if (warp == KW + 1) {
int pcount = 0;
if (NORM && c == 0)
for (int i = lane; i < 32 * 8; i += 32) rssq[i] = 0.f;
float rs[2] = {1.f, 1.f};
if constexpr (NORM) {
#pragma unroll
for (int q = 0; q < 2; q++)
if (2 * t + q < T) rs[q] = rsqrtf(__ldcg(ssq + 2 * t + q) / 4096 + eps);
}
for (int n = 0; n < cnt; n++) {
const bool p2 = n >= cnt1;
const int j = tile_of(n);
const int slot = p2 ? j / T2 : j / T1, tile = p2 ? j % T2 : j % T1;
const int r = n % RR;
mbar_wait(&rfull[r], (n / RR) & 1);
float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int w = 0; w < KW; w++) {
const float4 v = red[(r * KW + w) * 32 + lane];
sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
}
__syncwarp();
if (lane == 0) mbar_arrive(&rempty[r]);
if (!p2) {
const float sc = __shfl_sync(0xffffffffu, gs1_lane, slot);
const float gt[2] = {sum.x * sc * rs[0], sum.y * sc * rs[1]}, up[2] = {sum.z * sc * rs[0], sum.w * sc * rs[1]};
#pragma unroll
for (int q = 0; q < 2; q++) {
const int tok = 2 * t + q;
if (tok < T)
inter[((size_t)slot * 8 + tok) * H + tile * 8 + g] =
__float2bfloat16(__fdividef(gt[q], 1.f + __expf(-gt[q])) * up[q]);
}
pcount++;
if (n + 1 == cnt1 || tile_of(n + 1) / T1 != slot) {
__syncwarp();
if (lane == 0) red_release_add(done1 + slot, pcount);
pcount = 0;
}
} else {
const float sc = __shfl_sync(0xffffffffu, gs2_lane, slot);
const float v[4] = {sum.x * sc, sum.y * sc, sum.z * sc, sum.w * sc};
if constexpr (NORM) {
const float pw[2] = {__bfloat162float(post_w[tile * 16 + g]), __bfloat162float(post_w[tile * 16 + g + 8])};
float sq[2] = {0.f, 0.f};
#pragma unroll
for (int q = 0; q < 4; q++) {
const int tok = 2 * t + (q & 1);
const __nv_bfloat16 yb = __float2bfloat16(v[q]);
if (tok < T) y[((size_t)slot * 8 + tok) * H + tile * 16 + g + (q >> 1) * 8] = yb;
const float xv = __bfloat162float(yb) * pw[q >> 1];
sq[q & 1] += xv * xv;
}
#pragma unroll
for (int q = 0; q < 2; q++) {
sq[q] += __shfl_xor_sync(0xffffffffu, sq[q], 4);
sq[q] += __shfl_xor_sync(0xffffffffu, sq[q], 8);
sq[q] += __shfl_xor_sync(0xffffffffu, sq[q], 16);
if (g == 0 && 2 * t + q < T) atomicAdd(rssq + slot * 8 + 2 * t + q, sq[q]);
}
} else {
#pragma unroll
for (int q = 0; q < 4; q++) {
const int tok = 2 * t + (q & 1);
if (tok < T) y[((size_t)slot * 8 + tok) * H + tile * 16 + g + (q >> 1) * 8] = __float2bfloat16(v[q]);
}
}
}
}
} else {
uint32_t b[CH][8];
load_b<false>(b, x, T, warp, lane);
auto item = [&](const int n) {
const int s = n % STAGES;
mbar_wait(&full[s], (n / STAGES) & 1);
const uint8_t* st = smem + s * ITEM;
uint4 wv[CH];
#pragma unroll
for (int i = 0; i < CH; i++) wv[i] = *reinterpret_cast<const uint4*>(st + ((warp * CH + i) * 32 + lane) * 16);
const uint4 sv = *reinterpret_cast<const uint4*>(st + CODES + (warp * 32 + lane) * 16);
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
__syncwarp();
if (lane == 0) mbar_arrive(&empty[s]);
const uint32_t sw[4] = {sv.x, sv.y, sv.z, sv.w};
float acc[4][4] = {};
#pragma unroll
for (int i = 0; i < CH; i++) {
const uint32_t sg = scale_splat(sw[i >> 1], (i & 1) ? 0x4242 : 0x4040);
const uint32_t sh = scale_splat(sw[i >> 1], (i & 1) ? 0x4343 : 0x4141);
const uint32_t wa[4] = {wv[i].x, wv[i].y, wv[i].z, wv[i].w};
#pragma unroll
for (int kt = 0; kt < 4; kt++) {
uint32_t a[4];
dequant8(wa[kt], a);
a[0] = hmul2(a[0], sg);
a[2] = hmul2(a[2], sg);
a[1] = hmul2(a[1], sh);
a[3] = hmul2(a[3], sh);
mma16816(acc[kt], a, b[i][2 * kt], b[i][2 * kt + 1]);
}
}
const int r = n % RR;
if (n >= RR) mbar_wait(&rempty[r], ((n / RR) & 1) ^ 1);
red[(r * KW + warp) * 32 + lane] =
make_float4((acc[0][0] + acc[2][0]) + (acc[1][0] + acc[3][0]), (acc[0][1] + acc[2][1]) + (acc[1][1] + acc[3][1]),
(acc[0][2] + acc[2][2]) + (acc[1][2] + acc[3][2]), (acc[0][3] + acc[2][3]) + (acc[1][3] + acc[3][3]));
__syncwarp();
if (lane == 0) mbar_arrive(&rfull[r]);
};
for (int n = 0; n < cnt1; n++) item(n);
int n = cnt1, nbr = 0;
while (n < cnt) {
const int slot = tile_of(n) / T2;
mbar_wait(bfull, nbr & 1);
load_b<false>(b, binter, T, warp, lane);
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
__syncwarp();
if (lane == 0) mbar_arrive(bempty);
nbr++;
const int k = n - cnt1;
const int end = cnt1 + (k < ca2 ? min(ca2, (slot + 1) * T2 - bA2) : k < ca2 + cm2 ? ca2 + cm2 : cnt2);
for (; n < end; n++) item(n);
}
}
bar_sync(1, (KW + 1) * 32);
if constexpr (!UNP) {
(void)exit_cnt;
} else {
static_assert(NORM, "the in-kernel finalize uses the GEMM2 epilogue's route sums of squares (T = 1)");
if (M8_TRIG == 0) pdl_trigger();
const int ls = local_start[0];
const int lt = warp < KW ? tid : tid - 32;
constexpr int XNT = (KW + 1) * 32, XP = (H / 8 + XNT - 1) / XNT;
int rslot[8];
float rtw[8];
#pragma unroll
for (int k = 0; k < 8; k++) {
const int e = (ids[k] - ls) & 255;
rslot[k] = e < 32 ? __popc(mask & ((1u << e) - 1u)) : -1;
rtw[k] = tw[k];
}
float pw[XP][8];
#pragma unroll
for (int p = 0; p < XP; p++) {
const int sidx = lt + p * XNT;
if (sidx < H / 8) {
const uint4 u = *reinterpret_cast<const uint4*>(post_w + sidx * 8);
const __nv_bfloat16* bb = reinterpret_cast<const __nv_bfloat16*>(&u);
#pragma unroll
for (int j = 0; j < 8; j++) pw[p][j] = __bfloat162float(bb[j]);
}
}
if (tid == 0) {
unsigned long long* ep = reinterpret_cast<unsigned long long*>(sync + 34);
__threadfence();
const unsigned long long old = atomicAdd(ep, 1ull), target = (old / G + 1) * G;
if (old + 1 == target) {
for (int k = 0; k < 32; k++) done1[k] = 0;
if (POLL)
for (int r = 0; r < T * 8; r++) fids[r] = 0;
}
unsigned long long v;
do asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(ep) : "memory"); while (v < target);
}
bar_sync(1, (KW + 1) * 32);
__nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem);
{
float fc[8];
uint4 yv[XP][8];
#pragma unroll
for (int k = 0; k < 8; k++)
if (rslot[k] >= 0) {
fc[k] = __ldcg(rssq + rslot[k] * 8);
#pragma unroll
for (int p = 0; p < XP; p++)
if (lt + p * XNT < H / 8)
yv[p][k] = __ldcg(reinterpret_cast<const uint4*>(y + (size_t)rslot[k] * 8 * H + (lt + p * XNT) * 8));
}
#pragma unroll
for (int k = 0; k < 8; k++)
if (rslot[k] >= 0) fc[k] = rsqrtf(fc[k] / H + feps) * rtw[k];
#pragma unroll
for (int p = 0; p < XP; p++) {
const int sidx = lt + p * XNT;
if (sidx < H / 8) {
float acc[8];
#pragma unroll
for (int j = 0; j < 8; j++) acc[j] = 0.f;
#pragma unroll
for (int k = 0; k < 8; k++) {
if (rslot[k] < 0) continue;
const __nv_bfloat16* bb = reinterpret_cast<const __nv_bfloat16*>(&yv[p][k]);
#pragma unroll
for (int j = 0; j < 8; j++) acc[j] += __bfloat162float(bb[j]) * pw[p][j] * fc[k];
}
uint4 o;
__nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
for (int j = 0; j < 8; j++) ob[j] = __float2bfloat16_rn(acc[j]);
*reinterpret_cast<uint4*>(xs + sidx * 8) = o;
}
}
}
if (c == 0 && tid == 0) ssqw[0] = 0.f;
bar_sync(1, (KW + 1) * 32);
if (c * KW < UN) {
mbar_wait(ubar, 0);
if (warp < KW) {
const uint4* xs4 = reinterpret_cast<const uint4*>(xs);
const uint4* wr = reinterpret_cast<const uint4*>(urows) + warp * (H / 8);
float v = 0.f;
#pragma unroll
for (int h = 0; h < 16; ++h) {
const uint4 xr = xs4[h * 32 + lane], wq = wr[h * 32 + lane];
const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xr);
const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wq);
#pragma unroll
for (int j = 0; j < 4; ++j) {
const float2 xf = __bfloat1622float2(xp[j]), wf = __bfloat1622float2(wp[j]);
v = fmaf(wf.x, xf.x, v);
v = fmaf(wf.y, xf.y, v);
}
}
#pragma unroll
for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
if (lane == 0) fout[c * KW + warp] = __float2bfloat16(v);
}
}
for (int i = c * (KW + 1) * 32 + lt; i < (UOUT - UN) / 8; i += G * (KW + 1) * 32)
*reinterpret_cast<uint4*>(fout + UN + i * 8) = make_uint4(0u, 0u, 0u, 0u);
}
}
__global__ void __launch_bounds__(512) finalize_blk(const __nv_bfloat16* __restrict__ y, const float* __restrict__ tw,
const int* __restrict__ ids, const int* __restrict__ local_start,
const __nv_bfloat16* __restrict__ nw, __nv_bfloat16* __restrict__ out,
int T, float eps, float* __restrict__ ssq, int* __restrict__ sync) {
constexpr int K = 8;
__shared__ float red[16][K];
const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
pdl_trigger();
float w[8];
{
const uint4 u = *reinterpret_cast<const uint4*>(nw + tid * 8);
const __nv_bfloat16* bb = reinterpret_cast<const __nv_bfloat16*>(&u);
#pragma unroll
for (int j = 0; j < 8; j++) w[j] = __bfloat162float(bb[j]);
}
#pragma unroll 1
for (int pass = 0; pass < 2; pass++) {
const int* ids_p = pass ? ids : reinterpret_cast<const int*>(nw);
const float* tw_p = pass ? tw : reinterpret_cast<const float*>(nw);
const int* ls_p = pass ? local_start : reinterpret_cast<const int*>(nw);
if (pass) {
pdl_wait();
pdl_trigger();
if (tid == 0) ssq[t] = 0.f;
if (t == 0 && tid < 32) sync[tid] = 0;
if (t == 0 && tid < T * K) sync[40 + tid] = 0;
}
const int ls = ls_p[0];
const int ia = lane < T * K ? ids_p[lane] : 0, ib = lane + 32 < T * K ? ids_p[lane + 32] : 0;
int tid8[K];
float twv[K];
#pragma unroll
for (int k = 0; k < K; k++) {
tid8[k] = ids_p[t * K + k];
twv[k] = tw_p[t * K + k];
}
uint32_t bits = 0;
{
int e = (ia - ls) & 255;
if (lane < T * K && e < 32) bits |= 1u << e;
e = (ib - ls) & 255;
if (lane + 32 < T * K && e < 32) bits |= 1u << e;
}
for (int r = lane + 64; r < T * K; r += 32) {
const int e = (ids_p[r] - ls) & 255;
if (e < 32) bits |= 1u << e;
}
const uint32_t mask = __reduce_or_sync(0xffffffffu, bits);
int slot[K];
#pragma unroll
for (int k = 0; k < K; k++) {
const int e = (tid8[k] - ls) & 255;
slot[k] = e < 32 ? __popc(mask & ((1u << e) - 1u)) : -1;
}
float xv[K][8], ss[K];
#pragma unroll
for (int k = 0; k < K; k++) {
uint4 u = make_uint4(0, 0, 0, 0);
if (pass && slot[k] >= 0) u = __ldcg(reinterpret_cast<const uint4*>(y + ((size_t)slot[k] * 8 + t) * H + tid * 8));
const __nv_bfloat16* bb = reinterpret_cast<const __nv_bfloat16*>(&u);
ss[k] = 0.f;
#pragma unroll
for (int j = 0; j < 8; j++) {
xv[k][j] = __bfloat162float(bb[j]) * w[j];
ss[k] += xv[k][j] * xv[k][j];
}
}
#pragma unroll
for (int k = 0; k < K; k++) {
#pragma unroll
for (int o = 16; o; o >>= 1) ss[k] += __shfl_xor_sync(0xffffffffu, ss[k], o);
}
if (lane == 0) {
#pragma unroll
for (int k = 0; k < K; k++) red[warp][k] = ss[k];
}
__syncthreads();
float acc[8];
#pragma unroll
for (int j = 0; j < 8; j++) acc[j] = 0.f;
#pragma unroll
for (int k = 0; k < K; k++) {
if (slot[k] < 0) continue;
float tot = 0.f;
#pragma unroll
for (int i = 0; i < 16; i++) tot += red[i][k];
const float f = rsqrtf(tot / H + eps) * twv[k];
#pragma unroll
for (int j = 0; j < 8; j++) acc[j] += xv[k][j] * f;
}
uint4 o;
__nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
for (int j = 0; j < 8; j++) ob[j] = __float2bfloat16_rn(acc[j]);
if (pass) *reinterpret_cast<uint4*>(out + (size_t)t * H + tid * 8) = o;
}
}
// T = 1 routing for the NORM m8: FusedMuseSparkRouting's JIT kernel (sglang routing.cuh: 256 experts, sigmoid, biased
// stable top 8, renormalize) with the same float ops, so the same ids and weights. One warp per token. It triggers at
// its start, so m8 launches beside it, and writes each id + 1 into m8's fids as well, which m8 polls.
__device__ __forceinline__ float ex2_approx(float x) {
float r;
asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
return r;
}
__device__ __forceinline__ float div_full(float a, float b) {
float r;
asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
return r;
}
__device__ __forceinline__ uint32_t ord_key(float f) {
const uint32_t u = __float_as_uint(f + 0.0f);
return u ^ ((uint32_t)((int)u >> 31) | 0x80000000u);
}
__global__ void __launch_bounds__(256) route8(const float* __restrict__ logits, const float* __restrict__ bias,
float* __restrict__ tw, int* __restrict__ ids, int* __restrict__ fids,
int T, float mult, float route_scale, float eps) {
constexpr int EPL = 8;
pdl_trigger();
const int lane = threadIdx.x & 31, token = threadIdx.x >> 5;
float bs[EPL];
#pragma unroll
for (int v = 0; v < 2; v++) {
const float4 b = *reinterpret_cast<const float4*>(bias + v * 128 + lane * 4);
bs[v * 4 + 0] = b.x; bs[v * 4 + 1] = b.y; bs[v * 4 + 2] = b.z; bs[v * 4 + 3] = b.w;
}
pdl_wait();
if (token >= T) return;
float score[EPL], key[EPL];
int expert[EPL];
#pragma unroll
for (int v = 0; v < 2; v++) {
const float4 g = __ldcg(reinterpret_cast<const float4*>(logits + (size_t)token * 256 + v * 128 + lane * 4));
score[v * 4 + 0] = g.x; score[v * 4 + 1] = g.y; score[v * 4 + 2] = g.z; score[v * 4 + 3] = g.w;
#pragma unroll
for (int j = 0; j < 4; j++) expert[v * 4 + j] = v * 128 + lane * 4 + j;
}
#pragma unroll
for (int s = 0; s < EPL; s++) {
score[s] = div_full(1.0f, ex2_approx((0.0f - score[s] * mult) * 1.4426950408889634f) + 1.0f);
key[s] = bs[s] + score[s];
}
#pragma unroll
for (int r = 0; r < EPL; r++) {
#pragma unroll
for (int i = r % 2; i + 1 < EPL; i += 2) {
const bool sw = key[i + 1] > key[i];
const float k0 = sw ? key[i + 1] : key[i], k1 = sw ? key[i] : key[i + 1];
const int e0 = sw ? expert[i + 1] : expert[i], e1 = sw ? expert[i] : expert[i + 1];
const float s0 = sw ? score[i + 1] : score[i], s1 = sw ? score[i] : score[i + 1];
key[i] = k0; key[i + 1] = k1; expert[i] = e0; expert[i + 1] = e1; score[i] = s0; score[i + 1] = s1;
}
}
float score_sum = 0.0f, out_score = 0.0f;
int out_id = 0;
#pragma unroll
for (int k = 0; k < 8; k++) {
const uint32_t kk = ord_key(key[0]);
const bool head = kk == __reduce_max_sync(0xffffffffu, kk);
unsigned owners = 0;
#pragma unroll
for (int g = 1; g >= 0; --g) {
const unsigned b = __ballot_sync(0xffffffffu, head && expert[0] / 128 == g);
owners = b != 0u ? b : owners;
}
const int owner = __ffs(owners) - 1;
const int winner = __shfl_sync(0xffffffffu, expert[0], owner);
const float sel = __shfl_sync(0xffffffffu, score[0], owner);
const bool pop = expert[0] == winner;
#pragma unroll
for (int s = 0; s + 1 < EPL; s++)
if (s + k <= 6) {
key[s] = pop ? key[s + 1] : key[s];
expert[s] = pop ? expert[s + 1] : expert[s];
score[s] = pop ? score[s + 1] : score[s];
}
score_sum += sel;
if (lane == k) {
out_id = winner;
out_score = sel;
}
}
const float inv = div_full(route_scale, score_sum + eps);
if (lane < 8) {
ids[token * 8 + lane] = out_id;
tw[token * 8 + lane] = out_score * inv;
asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" ::"l"(fids + token * 8 + lane), "r"(out_id + 1) : "memory");
}
}
__global__ void __launch_bounds__(512) pre_norm_early(const __nv_bfloat16* __restrict__ x, const float* __restrict__ nw,
__nv_bfloat16* __restrict__ xn, float eps) {
pdl_trigger();
__shared__ float red[16];
const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const float4 w0 = *reinterpret_cast<const float4*>(nw + tid * 8);
const float4 w1 = *reinterpret_cast<const float4*>(nw + tid * 8 + 4);
pdl_wait();
const uint4 u = *reinterpret_cast<const uint4*>(x + (size_t)t * 4096 + tid * 8);
const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
float v[8], ss = 0.f;
#pragma unroll
for (int j = 0; j < 4; j++) {
const float2 f = __bfloat1622float2(p[j]);
v[2 * j] = f.x; v[2 * j + 1] = f.y;
ss += f.x * f.x + f.y * f.y;
}
#pragma unroll
for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
if (lane == 0) red[warp] = ss;
__syncthreads();
float tot = lane < 16 ? red[lane] : 0.f;
#pragma unroll
for (int o = 16; o; o >>= 1) tot += __shfl_xor_sync(0xffffffff, tot, o);
const float r = rsqrtf(tot / 4096 + eps);
const float w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
uint4 o;
__nv_bfloat162* q = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
for (int j = 0; j < 4; j++) q[j] = __floats2bfloat162_rn(v[2 * j] * r * w[2 * j], v[2 * j + 1] * r * w[2 * j + 1]);
*reinterpret_cast<uint4*>(xn + (size_t)t * 4096 + tid * 8) = o;
}
}
void m8_pre_norm(torch::Tensor x, torch::Tensor nw, torch::Tensor xn, double eps) {
TORCH_CHECK(x.size(1) == 4096 && x.is_contiguous() && xn.is_contiguous());
launch_pdl(okc_m8::pre_norm_early, dim3(x.size(0)), dim3(512), 0, at::cuda::getCurrentCUDAStream(),
(const __nv_bfloat16*)x.data_ptr(), nw.data_ptr<float>(), (__nv_bfloat16*)xn.data_ptr(), (float)eps);
}
namespace {
template <int S, bool NORM, bool UNP = false, int POLL = NORM>
void m8_launch(torch::Tensor w1, torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor x,
torch::Tensor ids, torch::Tensor local_start, torch::Tensor inter, torch::Tensor y, torch::Tensor sync,
int64_t grid, cudaStream_t stream, torch::Tensor ssq, double eps, torch::Tensor post_w,
torch::Tensor rssq, torch::Tensor tw, torch::Tensor uw, torch::Tensor fout) {
const size_t smem = UNP ? okc_m8::UROWS_OFF(S) + okc_m8::KW * okc_m8::H * 2 : okc_m8::INTER_OFF(S) + 8 * okc_m8::H * 2 + 16;
static bool init = false;
if (!init) {
cudaFuncSetAttribute(okc_m8::fused<S, NORM, UNP, POLL>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
init = true;
}
launch_pdl(okc_m8::fused<S, NORM, UNP, POLL>, dim3(grid), dim3(okc_m8::NT), smem, stream,
w1.data_ptr<uint8_t>(), w2.data_ptr<uint8_t>(), gs1.data_ptr<float>(), gs2.data_ptr<float>(),
(const __nv_bfloat16*)x.data_ptr(), ids.data_ptr<int>(), local_start.data_ptr<int>(), (int)x.size(0),
(__nv_bfloat16*)inter.data_ptr(), (__nv_bfloat16*)y.data_ptr(), sync.data_ptr<int>(), ssq.data_ptr<float>(),
(float)eps, (const __nv_bfloat16*)post_w.data_ptr(), rssq.data_ptr<float>(), tw.data_ptr<float>(), 1e-8f,
ssq.data_ptr<float>(), (const __nv_bfloat16*)uw.data_ptr(), (__nv_bfloat16*)fout.data_ptr());
}
}
void m8_route(torch::Tensor logits, torch::Tensor bias, torch::Tensor tw, torch::Tensor ids, torch::Tensor sync,
double mult, double route_scale, double eps) {
const int T = logits.size(0);
TORCH_CHECK(T <= 3 && logits.size(1) == 256 && sync.numel() >= 40 + 8 * T, "m8_route: T <= 3, 256 experts");
launch_pdl(okc_m8::route8, dim3(1), dim3(32 * T), 0, at::cuda::getCurrentCUDAStream(), logits.data_ptr<float>(),
bias.data_ptr<float>(), tw.data_ptr<float>(), ids.data_ptr<int>(), sync.data_ptr<int>() + 40, T,
(float)mult, (float)route_scale, (float)eps);
}
void m8_moe(torch::Tensor w1, torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor x,
torch::Tensor ids, torch::Tensor tw, torch::Tensor local_start, torch::Tensor nw, torch::Tensor inter,
torch::Tensor y, torch::Tensor out, torch::Tensor sync, int64_t grid, int64_t stages, int64_t do_final,
torch::Tensor ssq, int64_t norm, double eps, torch::Tensor rssq, torch::Tensor uw) {
auto stream = at::cuda::getCurrentCUDAStream();
const int T = x.size(0);
TORCH_CHECK(grid <= okc_m8::T1 && do_final && rssq.numel() >= 256, "m8: CTA 0 zeroes rssq; the finalize reads it");
TORCH_CHECK(!norm || do_final, "m8: the finalize zeroes ssq");
TORCH_CHECK(norm != 1 || (T == 1 && grid * okc_m8::KW >= okc_m8::UN && out.numel() == okc_m8::UOUT && sync.numel() >= 34 &&
uw.size(0) == okc_m8::UN && uw.size(1) == okc_m8::H), "m8: the NORM tail");
TORCH_CHECK(norm != 2 || (stages == 3 && sync.numel() >= 40 + 8 * T), "m8: polled ids at 3 stages");
if (stages == 2 && norm)
m8_launch<2, true, true>(w1, w2, gs1, gs2, x, ids, local_start, inter, y, sync, grid, stream, ssq, eps, nw, rssq, tw,
uw, out);
else if (stages == 2)
m8_launch<2, false>(w1, w2, gs1, gs2, x, ids, local_start, inter, y, sync, grid, stream, ssq, eps, nw, rssq, tw, uw,
out);
else if (norm == 2)
m8_launch<3, false, false, 2>(w1, w2, gs1, gs2, x, ids, local_start, inter, y, sync, grid, stream, ssq, eps, nw, rssq,
tw, uw, out);
else
m8_launch<3, false>(w1, w2, gs1, gs2, x, ids, local_start, inter, y, sync, grid, stream, ssq, eps, nw, rssq, tw, uw,
out);
if (do_final && norm != 1)
launch_pdl(okc_m8::finalize_blk, dim3(T), dim3(512), 0, stream, (const __nv_bfloat16*)y.data_ptr(),
tw.data_ptr<float>(), ids.data_ptr<int>(), local_start.data_ptr<int>(),
(const __nv_bfloat16*)nw.data_ptr(), (__nv_bfloat16*)out.data_ptr(), T, 1e-8f, ssq.data_ptr<float>(),
sync.data_ptr<int>());
}
"""
M8_CPP = """
void m8_moe(torch::Tensor w1, torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor x,
            torch::Tensor ids, torch::Tensor tw, torch::Tensor local_start, torch::Tensor nw, torch::Tensor inter,
            torch::Tensor y, torch::Tensor out, torch::Tensor sync, int64_t grid, int64_t stages, int64_t do_final,
            torch::Tensor ssq, int64_t norm, double eps, torch::Tensor rssq, torch::Tensor uw);
void m8_route(torch::Tensor logits, torch::Tensor bias, torch::Tensor tw, torch::Tensor ids, torch::Tensor sync,
              double mult, double route_scale, double eps);
void m8_pre_norm(torch::Tensor x, torch::Tensor nw, torch::Tensor xn, double eps);
"""
_m8_mod = None


M8_TRIG = 3


def _m8_module():
    global _m8_mod
    if _m8_mod is None:
        _m8_mod = load_inline(f"okc_a64a59_moe8_bpf2_fx146_a2f_v9ssq_x3_a77unp_a83rt64_a81rp_v10xbep_pf_fx_t{M8_TRIG}_a151fd_a471ft", cpp_sources=M8_CPP,
                              cuda_sources=M8_SRC.replace("PDL_FNS", _PDL_FNS),
                              functions=["m8_moe", "m8_route", "m8_pre_norm"],
                              extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", f"-DM8_TRIG={M8_TRIG}"])
    return _m8_mod


_m8_module()


def _m8_prepack(w, sf, mode):
    """NVFP4 [32, R, 2048] u8 + [32, R, 256] e4m3 -> [32, tiles, 36864] u8 items, a tile's full K contiguous (lossless:
    the own GEMM's fragment-order codes and scale bytes, reordered). mode 1 (w13): a tile is 8 gate rows and the
    matching 8 up rows; mode 2 (w2): 16 consecutive rows."""
    E, R = w.shape[0], w.shape[1]
    cm, sm = _index_maps(mode, R, 4096, w.device)
    nrb = R // 128
    cm = cm.view(nrb, 64, 8, 32, 4, 8).permute(0, 2, 1, 3, 4, 5).reshape(-1)
    sm = sm.view(nrb, 8, 8, 8, 32, 2).permute(0, 3, 1, 4, 2, 5).reshape(-1)
    q, s = _prepack(w, sf, (cm, sm))
    del cm, sm
    tiles = nrb * 8
    return torch.cat([q.view(torch.uint8).view(E, tiles, 32768), s.view(E, tiles, 4096)], dim=2).contiguous()


def _m8_bank(weights):
    w13 = weights["w13"]
    if w13.shape[0] != OWN_LOCAL or tuple(w13.shape[1:]) != (8192, 2048) or tuple(weights["w2"].shape[1:]) != (4096, 2048):
        return None
    if not (_scales_fast_ok(weights["w13_sf"]) and _scales_fast_ok(weights["w2_sf"])):
        return None
    return {"w1": _m8_prepack(w13, weights["w13_sf"], 1), "w2": _m8_prepack(weights["w2"], weights["w2_sf"], 2),
            "gs1": weights["w13_gs"].float().contiguous(), "gs2": weights["w2_gs"].float().contiguous(),
            "sync": torch.zeros(128, dtype=torch.int32, device=w13.device),
            "ssq": torch.zeros(8, dtype=torch.float32, device=w13.device),
            "rssq": torch.zeros(256, dtype=torch.float32, device=w13.device),
            "grid": torch.cuda.get_device_properties(w13.device).multi_processor_count}


def _m8_route_ok(state):
    """m8_route reproduces this routing: 256 experts, sigmoid scores with a multiplier, renormalized top 8."""
    r = state["routing"]
    return (state["router_t"].shape[1] == 256 and r.router_score_normalization == "sigmoid"
            and r.router_output_multiplier is not None and r.router_score_division_eps is not None
            and r.local_expert_mapping is None and r.num_valid_tokens is None
            and r.expert_bias.dtype == torch.float32 and r.expert_bias.is_contiguous())


def _m8_experts(x, topk_weights, topk_ids, local_start, state, norm=False):
    """norm 1 (T = 1): returns the unpooled f [1, HIDDEN] (the finalize and the unpooler slice run in m8's tail); norm 2 (T = 2..8): polled ids."""
    b = state["m8"]
    T = x.shape[0]
    dev = x.device
    inter = torch.empty((32, 8, 4096), dtype=torch.bfloat16, device=dev)
    y = torch.empty((32, 8, 4096), dtype=torch.bfloat16, device=dev)
    out = torch.empty((T, HIDDEN if norm == 1 else 4096), dtype=torch.bfloat16, device=dev)
    _m8_module().m8_moe(b["w1"], b["w2"], b["gs1"], b["gs2"], x.contiguous(), topk_ids.to(torch.int32).contiguous(),
                        topk_weights.to(torch.float32).contiguous(), local_start, state["post_expert_w"], inter, y,
                        out, b["sync"], b["grid"], 2 if T == 1 else 3, 1,
                        b["ssq"], int(norm), RMS_EPS, b["rssq"], state["unpool_w"])
    return out





FMOE_CUDA_SRC = r"""#include <torch/extension.h>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>
#define BLK 1152
#define NKB 64
#define KS 4
#define KBW 16
#define TC 16
#define HID 4096
__device__ __forceinline__ uint4 ldg_stream(const void* p) {
uint4 r;
asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
: "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
return r;
}
__device__ __forceinline__ uint32_t ldg_stream32(const void* p) {
uint32_t r;
asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(r) : "l"(p));
return r;
}
__device__ __forceinline__ uint32_t bmul(uint32_t a, uint32_t b) {
uint32_t d;
asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
return d;
}
__device__ __forceinline__ void deq(uint32_t q, uint32_t s0, uint32_t s8, uint32_t (&a)[4]) {
const uint32_t r0 = q & 0x81C081C0u;
const uint32_t r1 = (q << 3) & 0x81C081C0u;
const uint32_t r2 = (q << 6) & 0x81C081C0u;
const uint32_t r3 = ((q >> 6) & 0x01800180u) | ((q >> 4) & 0x00400040u) | ((q << 4) & 0x80008000u);
a[0] = bmul(r0, s0); a[1] = bmul(r1, s8); a[2] = bmul(r2, s0); a[3] = bmul(r3, s8);
}
__device__ __forceinline__ uint32_t scale2(uint32_t sc, uint32_t sel) {
return __byte_perm(sc, 0u, sel) * 16u + 0x75807580u;
}
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#define NST 4
#define WBYTES 9216
#define XPITCH 528
#define STAGE_BYTES (WBYTES + 16 * XPITCH)
#define MAXR 2048
#define MAXCH 160
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}"
:: "r"(smem_u32(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
:: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
__device__ __forceinline__ uint4 lds128(const uint8_t* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ uint4 ldg_cg(const void* p) {
uint4 r;
asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
return r;
}
__device__ __forceinline__ void bar_consumers() { asm volatile("bar.sync 1, 256;" ::: "memory"); }
struct Plan {
int cnt[32], off[33], chs[32], cp[33];
};
struct ItemInfo { int p2, e, q, rstart, ntok, cid; };
__device__ __forceinline__ ItemInfo decode_item(const Plan& P, int i) {
ItemInfo it;
const int nch = P.cp[32];
int per = 128;
it.p2 = 0;
if (i >= 128 * nch) { i -= 128 * nch; per = 64; it.p2 = 1; }
int e = 0;
#pragma unroll 1
while (e < 31 && per * P.cp[e + 1] <= i) ++e;
const int idx = i - per * P.cp[e];
const int ch = P.chs[e];
it.e = e; it.q = idx / ch;
const int k = idx - it.q * ch;
it.cid = P.cp[e] + k;
it.rstart = P.off[e] + TC * k;
it.ntok = min(TC, P.cnt[e] - TC * k);
return it;
}
template <int NT, bool STREAM>
__device__ __forceinline__ void consume_item(uint8_t* ring, uint64_t* full, uint64_t* empty, int& slot, uint32_t& phase,
int ntok, int rg, int ks, int lane, int g, int c, float (&acc)[2][2][4]) {
bool valid[2];
#pragma unroll
for (int j = 0; j < 2; ++j) valid[j] = 8 * j + g < ntok;
#pragma unroll 1
for (int i = 0; i < 16; ++i) {
mbar_wait(&full[slot], phase);
const uint8_t* stw = ring + slot * STAGE_BYTES;
const uint8_t* st = stw + rg * 4608 + ks * 1152;
const uint4 wa4 = lds128(st + lane * 16);
const uint4 wb4 = lds128(st + 512 + lane * 16);
const uint32_t sc = *reinterpret_cast<const uint32_t*>(st + 1024 + (c * 8 + g) * 4);
uint4 xb[2][2];
#pragma unroll
for (int j = 0; j < NT; ++j) {
if (!STREAM && valid[j]) {
const uint8_t* px = stw + WBYTES + (8 * j + g) * XPITCH + ks * 128 + 32 * c;
xb[j][0] = lds128(px); xb[j][1] = lds128(px + 16);
} else { xb[j][0] = make_uint4(0, 0, 0, 0); xb[j][1] = make_uint4(0, 0, 0, 0); }
}
const int cur = slot;
if (++slot == NST) { slot = 0; phase ^= 1; }
if (STREAM) {
acc[0][0][0] += __int_as_float((wa4.x ^ wa4.y ^ wa4.z ^ wa4.w ^ sc) & 0x3fffffff) * 1e-30f;
acc[1][0][0] += __int_as_float((wb4.x ^ wb4.y ^ wb4.z ^ wb4.w) & 0x3fffffff) * 1e-30f;
__syncwarp();
if (lane == 0) mbar_arrive(&empty[cur]);
continue;
}
const uint32_t sa0 = scale2(sc, 0x4040), sa8 = scale2(sc, 0x4141);
const uint32_t sb0 = scale2(sc, 0x4242), sb8 = scale2(sc, 0x4343);
const uint32_t wa[4] = {wa4.x, wa4.y, wa4.z, wa4.w};
const uint32_t wb[4] = {wb4.x, wb4.y, wb4.z, wb4.w};
#pragma unroll
for (int s = 0; s < 4; ++s) {
uint32_t a[4];
deq(wa[s], sa0, sa8, a);
#pragma unroll
for (int j = 0; j < NT; ++j) {
const uint4& v = xb[j][s >> 1];
mma(acc[0][j], a, (s & 1) ? v.z : v.x, (s & 1) ? v.w : v.y);
}
deq(wb[s], sb0, sb8, a);
#pragma unroll
for (int j = 0; j < NT; ++j) {
const uint4& v = xb[j][s >> 1];
mma(acc[1][j], a, (s & 1) ? v.z : v.x, (s & 1) ? v.w : v.y);
}
}
__syncwarp();
if (lane == 0) mbar_arrive(&empty[cur]);
}
}
template <bool STREAM>
__global__ void __launch_bounds__(288, 2)
moe_fused(const uint8_t* __restrict__ W13, const uint8_t* __restrict__ W2, const __nv_bfloat16* __restrict__ X,
const int* __restrict__ topk_ids, const int* __restrict__ local_start, int R,
const float* __restrict__ gs13, const float* __restrict__ gs2, const float* __restrict__ pe,
__nv_bfloat16* __restrict__ H, float* __restrict__ Y, float* __restrict__ ssq_part,
int* __restrict__ route_pos, int* __restrict__ done1) {
extern __shared__ __align__(128) uint8_t smem[];
uint8_t* ring = smem;
float (*part)[2][2][16][16] = reinterpret_cast<float (*)[2][2][16][16]>(smem + NST * STAGE_BYTES);
int* sorted_tok = reinterpret_cast<int*>(smem + NST * STAGE_BYTES + 16384);
uint8_t* lid = smem + NST * STAGE_BYTES + 16384 + 4 * MAXR;
__shared__ uint64_t full[NST], empty[NST];
__shared__ Plan P;
__shared__ int cntw[8][32], runw[8][32];
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
if (tid < NST) { mbar_init(&full[tid], 1); mbar_init(&empty[tid], 8); }
if (tid < 256) cntw[tid >> 5][tid & 31] = 0;
const int ls = *local_start;
for (int r = tid; r < R; r += blockDim.x) {
const int l = ((topk_ids[r] - ls) % 256 + 256) % 256;
lid[r] = l < 32 ? l : 255;
}
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
__syncthreads();
const int seg = ((R + 8 * 32 - 1) / (8 * 32)) * 32;
if (warp < 8) {
for (int base = warp * seg; base < min(R, (warp + 1) * seg); base += 32) {
const int r = base + lane;
const int l = r < R ? lid[r] : 255;
const unsigned m = __match_any_sync(0xffffffffu, l);
if (l < 32 && lane == __ffs(m) - 1) cntw[warp][l] += __popc(m);
}
}
__syncthreads();
if (warp == 0) {
int run = 0;
for (int w = 0; w < 8; ++w) { runw[w][lane] = run; run += cntw[w][lane]; }
int incl = run;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += v; }
const int off = incl - run;
const int ch = (run + TC - 1) / TC;
int chi = ch;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, chi, o); if (lane >= o) chi += v; }
P.cnt[lane] = run; P.off[lane] = off; P.chs[lane] = ch; P.cp[lane] = chi - ch;
if (lane == 31) { P.off[32] = incl; P.cp[32] = chi; }
for (int w = 0; w < 8; ++w) runw[w][lane] += off;
}
__syncthreads();
if (warp < 8) {
for (int base = warp * seg; base < min(R, (warp + 1) * seg); base += 32) {
const int r = base + lane;
const int l = r < R ? lid[r] : 255;
const unsigned m = __match_any_sync(0xffffffffu, l);
int pos = -1;
if (l < 32) {
pos = runw[warp][l] + __popc(m & ((1u << lane) - 1));
sorted_tok[pos] = r >> 3;
}
__syncwarp();
if (l < 32 && lane == __ffs(m) - 1) runw[warp][l] += __popc(m);
__syncwarp();
if (blockIdx.x == 0 && r < R) route_pos[r] = pos;
}
}
__syncthreads();
const int n_items = 192 * P.cp[32];
if (warp == 8) {
{
uint64_t pol, pol_x;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol_x));
int slot = 0; uint32_t phase = 0;
for (int i = blockIdx.x; i < n_items; i += gridDim.x) {
const ItemInfo it = decode_item(P, i);
const uint8_t* src = it.p2 ? W2 + ((size_t)(it.e * 128 + 2 * it.q) * 64) * BLK
: W13 + ((size_t)(it.e * 256 + 2 * it.q) * 64) * BLK;
if (it.p2 && lane == 0) {
for (int spin = 0; spin < (1 << 22); ++spin) {
int v;
asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(done1 + it.cid) : "memory");
if (v >= 128) break;
__nanosleep(32);
if (spin == (1 << 22) - 1) atomicAdd(done1 + 200, 1);
}
asm volatile("fence.proxy.async.global;" ::: "memory");
}
__syncwarp();
const __nv_bfloat16* xsrc = X;
if (lane < it.ntok) {
const int row = it.p2 ? it.rstart + lane : sorted_tok[it.rstart + lane];
xsrc = (it.p2 ? H : X) + (size_t)row * HID;
}
for (int s = 0; s < 16; ++s) {
if (lane == 0) {
mbar_wait(&empty[slot], phase ^ 1);
mbar_expect_tx(&full[slot], WBYTES + it.ntok * 512);
bulk_g2s(ring + slot * STAGE_BYTES, src + (4 * s) * BLK, 4608, &full[slot], pol);
bulk_g2s(ring + slot * STAGE_BYTES + 4608, src + (64 + 4 * s) * BLK, 4608, &full[slot], pol);
}
__syncwarp();
if (lane < it.ntok)
bulk_g2s(ring + slot * STAGE_BYTES + WBYTES + lane * XPITCH, xsrc + 256 * s, 512, &full[slot], pol_x);
if (++slot == NST) { slot = 0; phase ^= 1; }
}
}
}
return;
}
const int g = lane >> 2, c = lane & 3, rg = warp >> 2, ks = warp & 3;
int slot = 0; uint32_t phase = 0;
for (int i = blockIdx.x; i < n_items; i += gridDim.x) {
const ItemInfo it = decode_item(P, i);
float acc[2][2][4];
#pragma unroll
for (int t = 0; t < 2; ++t)
#pragma unroll
for (int j = 0; j < 2; ++j)
#pragma unroll
for (int r = 0; r < 4; ++r) acc[t][j][r] = 0.f;
if (it.ntok > 8) consume_item<2, STREAM>(ring, full, empty, slot, phase, it.ntok, rg, ks, lane, g, c, acc);
else consume_item<1, STREAM>(ring, full, empty, slot, phase, it.ntok, rg, ks, lane, g, c, acc);
#pragma unroll
for (int t = 0; t < 2; ++t)
#pragma unroll
for (int j = 0; j < 2; ++j)
#pragma unroll
for (int r = 0; r < 4; ++r) part[ks][rg][t][g + 8 * (r >> 1)][8 * j + 2 * c + (r & 1)] = acc[t][j][r];
bar_consumers();
const int tok = tid & 15;
const int e = it.e, q = it.q, ntok = it.ntok, rstart = it.rstart;
if (!it.p2) {
const float sc = gs13[e] * 256.f;
const int fp = tid >> 4, erg = fp >> 3, row = 2 * (fp & 7);
if (tok < ntok) {
float h[2];
#pragma unroll
for (int u = 0; u < 2; ++u) {
float G = 0.f, U = 0.f;
#pragma unroll
for (int k = 0; k < KS; ++k) { G += part[k][erg][0][row + u][tok]; U += part[k][erg][1][row + u][tok]; }
G *= sc; U *= sc;
h[u] = G / (1.f + __expf(-G)) * U;
}
const int feat = (q * 2 + erg) * 16 + row;
*reinterpret_cast<__nv_bfloat162*>(H + (size_t)(rstart + tok) * HID + feat) = __floats2bfloat162_rn(h[0], h[1]);
}
} else {
const float sc = gs2[e] * 256.f;
const int rgrp = tid >> 4;
float ss = 0.f, y[4];
#pragma unroll
for (int u = 0; u < 4; ++u) {
const int lr = 4 * rgrp + u, erg = lr >> 5, t = (lr >> 4) & 1, row = lr & 15;
float v = 0.f;
#pragma unroll
for (int k = 0; k < KS; ++k) v += part[k][erg][t][row][tok];
v = v * sc * pe[64 * q + lr];
y[u] = v;
ss += v * v;
}
if (tok < ntok)
*reinterpret_cast<float4*>(Y + (size_t)(rstart + tok) * HID + 64 * q + 4 * rgrp) = make_float4(y[0], y[1], y[2], y[3]);
ss += __shfl_xor_sync(0xffffffffu, ss, 16);
if ((tid & 16) == 0 && tok < ntok) ssq_part[((size_t)(rstart + tok) * 64 + q) * 8 + warp] = ss;
}
__threadfence();
bar_consumers();
if (!it.p2 && tid == 0) { __threadfence(); atomicAdd(done1 + it.cid, 1); }
}
}
__global__ void __launch_bounds__(256) moe_combine2(const float* __restrict__ Y, const float* __restrict__ ssq_part,
const int* __restrict__ route_pos, const float* __restrict__ topk_w,
__nv_bfloat16* __restrict__ out, int* __restrict__ done1) {
const int t = blockIdx.x;
__shared__ float coef[8];
__shared__ int spos[8];
if (t == 0) for (int i = threadIdx.x; i < MAXCH; i += blockDim.x) done1[i] = 0;
const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
{
const int s = warp;
const int pos = route_pos[t * 8 + s];
float v = 0.f;
if (pos >= 0)
for (int i = lane; i < 512; i += 32) v += ssq_part[(size_t)pos * 512 + i];
#pragma unroll
for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
if (lane == 0) {
spos[s] = pos;
coef[s] = pos >= 0 ? topk_w[t * 8 + s] * rsqrtf(v * (1.f / HID) + 1e-8f) : 0.f;
}
}
__syncthreads();
for (int col = threadIdx.x * 4; col < HID; col += blockDim.x * 4) {
float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int s = 0; s < 8; ++s) {
if (spos[s] >= 0) {
const float4 v = *reinterpret_cast<const float4*>(Y + (size_t)spos[s] * HID + col);
a.x += coef[s] * v.x; a.y += coef[s] * v.y; a.z += coef[s] * v.z; a.w += coef[s] * v.w;
}
}
__nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(out + (size_t)t * HID + col);
o[0] = __floats2bfloat162_rn(a.x, a.y);
o[1] = __floats2bfloat162_rn(a.z, a.w);
}
}
static int g_grid[2] = {0, 0};
static size_t fused_smem() { return NST * STAGE_BYTES + 16384 + 4 * MAXR + MAXR; }
void moe_forward2(torch::Tensor x, torch::Tensor topk_w, torch::Tensor topk_ids, torch::Tensor local_start,
torch::Tensor w13, torch::Tensor gs13, torch::Tensor w2, torch::Tensor gs2, torch::Tensor pe,
torch::Tensor route_pos, torch::Tensor ssq_part, torch::Tensor done1, torch::Tensor H,
torch::Tensor Y, torch::Tensor out, bool stream_only, bool combine) {
const int T = x.size(0);
auto st = at::cuda::getCurrentCUDAStream();
const size_t smem = fused_smem();
const int si = stream_only ? 1 : 0;
if (!g_grid[si]) {
auto k = stream_only ? moe_fused<true> : moe_fused<false>;
cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
int nb = 0, dev = 0, sms = 0;
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k, 288, smem);
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
g_grid[si] = nb * sms;
}
auto bx = (const __nv_bfloat16*)x.data_ptr<at::BFloat16>();
auto bH = (__nv_bfloat16*)H.data_ptr<at::BFloat16>();
auto bpe = pe.data_ptr<float>();
auto k = stream_only ? moe_fused<true> : moe_fused<false>;
k<<<g_grid[si], 288, smem, st>>>(w13.data_ptr<uint8_t>(), w2.data_ptr<uint8_t>(), bx, topk_ids.data_ptr<int>(),
local_start.data_ptr<int>(), T * 8, gs13.data_ptr<float>(), gs2.data_ptr<float>(), bpe, bH,
Y.data_ptr<float>(), ssq_part.data_ptr<float>(), route_pos.data_ptr<int>(), done1.data_ptr<int>());
if (combine) moe_combine2<<<T, 256, 0, st>>>(Y.data_ptr<float>(), ssq_part.data_ptr<float>(), route_pos.data_ptr<int>(),
topk_w.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr<at::BFloat16>(), done1.data_ptr<int>());
}
"""



FMOE_CPP_SRC = r"""#include <torch/extension.h>
void moe_forward2(torch::Tensor x, torch::Tensor topk_w, torch::Tensor topk_ids, torch::Tensor local_start,
torch::Tensor w13, torch::Tensor gs13, torch::Tensor w2, torch::Tensor gs2, torch::Tensor pe,
torch::Tensor route_pos, torch::Tensor ssq_part, torch::Tensor done1, torch::Tensor H,
torch::Tensor Y, torch::Tensor out, bool stream_only, bool combine);
"""
_MOE = load_inline("okc_fmoe_s61_v1", FMOE_CPP_SRC, cuda_sources=FMOE_CUDA_SRC, functions=["moe_forward2"],
                   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"],
                   verbose=False)


_BITPOS = [
    [(6, 7, 8, 15), (22, 23, 24, 31)],
    [(3, 4, 5, 12), (19, 20, 21, 28)],
    [(0, 1, 2, 9), (16, 17, 18, 25)],
    [(10, 13, 14, 11), (26, 29, 30, 27)],
]


def _scale_lut(device):
    """E4M3 byte -> byte b' whose bf16 bits (b' << 4) + (235 << 7) equal the scale x 2^118. -1: unsupported."""
    lut = torch.full((256,), -1, dtype=torch.int32)
    for b in range(256):
        if b & 0x80:
            continue
        E, m = (b >> 3) & 15, b & 7
        if E == 15 and m == 7:
            continue
        if b == 0:
            lut[b] = 0
        elif E >= 1:
            lut[b] = b + 24
        else:
            lut[b] = {1: 8, 2: 16, 3: 20, 4: 24, 5: 26, 6: 28, 7: 30}[m]
    vals = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).double()
    ok = lut >= 0
    bits = ((lut.clamp(min=0) << 4) + (235 << 7)).to(torch.int32)
    dec = (bits << 16).view(torch.float32).double()
    good = ok & (lut > 0)
    assert torch.equal(dec[good], vals[good] * 2.0 ** 118)
    return lut.to(device)


def _pack_tiles(codes, sf, rows_a, rows_b, lut):
    """codes uint8 [R, 2048], sf fp8 [R, 256] for one expert -> blocks uint8 [npair, 64, 1152]."""
    lo = codes & 15
    hi = codes >> 4
    nib = torch.stack((lo, hi), -1).view(codes.shape[0], 4096)

    def tile_codes(rows):
        t = nib[rows].to(torch.int64)
        npair = t.shape[0]
        t = t.view(npair, 2, 8, 64, 4, 4, 4)
        t = t.permute(0, 3, 2, 4, 5, 1, 6)
        word = torch.zeros(t.shape[:-2], dtype=torch.int64, device=t.device)
        for h in range(2):
            for i in range(4):
                v = t[..., h, i]
                pos = _BITPOS[(i >> 1) * 2 + h][i & 1]
                for bit in range(4):
                    word |= ((v >> bit) & 1) << pos[bit]
        b = torch.stack([(word >> (8 * k)) & 0xFF for k in range(4)], -1).to(torch.uint8)
        return b.reshape(npair, 64, 512)

    def tile_scales(rows):
        s = lut[sf[rows].view(torch.uint8).long()]
        npair = s.shape[0]
        return s.view(npair, 2, 8, 64, 4).permute(0, 3, 4, 2, 1)

    sa, sb = tile_scales(rows_a), tile_scales(rows_b)
    sc = torch.stack((sa, sb), -2).reshape(sa.shape[0], 64, 128).to(torch.uint8)
    return torch.cat((tile_codes(rows_a), tile_codes(rows_b), sc), -1).contiguous()


def check_scales(sf, codes, lut):
    """True if every scale maps through the LUT and zero scales only cover zero codes."""
    s = sf.view(torch.uint8)
    if bool((lut[s.long()] < 0).any()):
        return False
    zero = s == 0
    if bool(zero.any()):
        nib = torch.stack((codes & 7, (codes >> 4) & 7), -1).view(*codes.shape[:-1], -1, 16)
        if bool(((nib.amax(-1) > 0) & zero).any()):
            return False
    return True


def pack_bank(w13, w13_sf, w2, w2_sf):
    device = w13.device
    lut = _scale_lut(device)
    E = w13.shape[0]
    ft = torch.arange(256, device=device)
    rows_g = (ft[:, None] * 16 + torch.arange(16, device=device)[None]).long()
    rows_u = rows_g + 4096
    fb = torch.arange(128, device=device)
    rows_a = (fb[:, None] * 32 + torch.arange(16, device=device)[None]).long()
    rows_b = rows_a + 16
    p13 = torch.empty((E, 256, 64, 1152), dtype=torch.uint8, device=device)
    p2 = torch.empty((E, 128, 64, 1152), dtype=torch.uint8, device=device)
    ok = True
    for e in range(E):
        ok &= check_scales(w13_sf[e], w13[e], lut) and check_scales(w2_sf[e], w2[e], lut)
        p13[e] = _pack_tiles(w13[e], w13_sf[e], rows_g, rows_u, lut)
        p2[e] = _pack_tiles(w2[e], w2_sf[e], rows_a, rows_b, lut)
    return p13, p2, ok




def _fused_experts(x, topk_weights, topk_ids, local_start, fm):
    tokens = x.shape[0]
    routes = tokens * TOP_K
    dev = x.device
    route_pos = torch.empty(routes, dtype=torch.int32, device=dev)
    ssq_part = torch.empty((routes, 512), dtype=torch.float32, device=dev)
    h = torch.empty((routes, D_EXPERT), dtype=torch.bfloat16, device=dev)
    y = torch.empty((routes, D_EXPERT), dtype=torch.float32, device=dev)
    out = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=dev)
    _MOE.moe_forward2(x.contiguous(), topk_weights.float().contiguous(), topk_ids.to(torch.int32).contiguous(),
                      local_start, fm["w13"], fm["w13_gs"], fm["w2"], fm["w2_gs"], fm["pe"], route_pos, ssq_part,
                      fm["done"], h, y, out, False, True)
    return out


def _fused_experts_parts(x, topk_weights, topk_ids, local_start, fm):
    """_fused_experts without its combine kernel: (Y, ssq_part, route_pos, topk_w) for unpool_slice to combine."""
    tokens = x.shape[0]
    routes = tokens * TOP_K
    dev = x.device
    route_pos = torch.empty(routes, dtype=torch.int32, device=dev)
    ssq_part = torch.empty((routes, 512), dtype=torch.float32, device=dev)
    h = torch.empty((routes, D_EXPERT), dtype=torch.bfloat16, device=dev)
    y = torch.empty((routes, D_EXPERT), dtype=torch.float32, device=dev)
    topk_w = topk_weights.float().contiguous()
    _MOE.moe_forward2(x.contiguous(), topk_w, topk_ids.to(torch.int32).contiguous(),
                      local_start, fm["w13"], fm["w13_gs"], fm["w2"], fm["w2_gs"], fm["pe"], route_pos, ssq_part,
                      fm["done"], h, y, h, False, False)
    return y, ssq_part, route_pos, topk_w


def _fused_bank(weights, pe):
    """The local experts repacked for the fused kernel (None if a block scale falls outside its remap)."""
    p13, p2, ok = pack_bank(weights["w13"], weights["w13_sf"], weights["w2"], weights["w2_sf"])
    if not ok:
        return None
    return {"w13": p13, "w2": p2, "w13_gs": weights["w13_gs"].float().contiguous(),
            "w2_gs": weights["w2_gs"].float().contiguous(), "pe": pe.contiguous(),
            "done": torch.zeros(256, dtype=torch.int32, device=p13.device)}


UNPOOL_SRC = r"""#include <torch/extension.h>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <stdint.h>
PDL_FNS
#define UK 4096
#define UN 1024
#define UOUT 8192
#define RT 64
#define KC 512
#define NRT (UN / RT)
#define NKS (UK / KC)
#define MAXT 8
#define MAXCH 160
__device__ __forceinline__ uint4 ldg_nc(const void* p) {
uint4 r;
asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
: "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
return r;
}
template <bool COMBINE>
__global__ void __launch_bounds__(256) unpool_slice(
const __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ xin, const float* __restrict__ Y,
const float* __restrict__ ssq_part, const int* __restrict__ route_pos, const float* __restrict__ topk_w,
int* __restrict__ done1, float* __restrict__ ws, int* __restrict__ cnt, __nv_bfloat16* __restrict__ out, int T) {
const int rt = blockIdx.x % NRT, ks = blockIdx.x / NRT;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int k0 = ks * KC;
__shared__ __align__(16) float xs[MAXT][KC];
__shared__ float coef[MAXT * 8];
__shared__ int spos[MAXT * 8];
__shared__ int last;
uint4 wv[8][2];
#pragma unroll
for (int r = 0; r < 8; ++r) {
const __nv_bfloat16* row = W + (size_t)(rt * RT + warp * 8 + r) * UK + k0;
wv[r][0] = ldg_nc(row + lane * 8);
wv[r][1] = ldg_nc(row + 256 + lane * 8);
}
pdl_wait();
pdl_trigger();
for (int i = blockIdx.x * 256 + tid; i < T * ((UOUT - UN) / 8); i += gridDim.x * 256) {
const int t = i / ((UOUT - UN) / 8), c = UN + (i % ((UOUT - UN) / 8)) * 8;
*reinterpret_cast<uint4*>(out + (size_t)t * UOUT + c) = make_uint4(0u, 0u, 0u, 0u);
}
if (COMBINE) {
if (blockIdx.x == 0)
for (int i = tid; i < MAXCH; i += 256) done1[i] = 0;
for (int task = warp; task < T * 8; task += 8) {
const int pos = route_pos[task];
float v = 0.f;
if (pos >= 0)
for (int i = lane; i < 512; i += 32) v += ssq_part[(size_t)pos * 512 + i];
#pragma unroll
for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
if (lane == 0) {
spos[task] = pos;
coef[task] = pos >= 0 ? topk_w[task] * rsqrtf(v * (1.f / UK) + 1e-8f) : 0.f;
}
}
__syncthreads();
for (int i = tid; i < T * (KC / 4); i += 256) {
const int t = i / (KC / 4), c = (i % (KC / 4)) * 4;
float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int s = 0; s < 8; ++s) {
const int pos = spos[t * 8 + s];
if (pos >= 0) {
const float cf = coef[t * 8 + s];
const float4 v = *reinterpret_cast<const float4*>(Y + (size_t)pos * UK + k0 + c);
a.x += cf * v.x; a.y += cf * v.y; a.z += cf * v.z; a.w += cf * v.w;
}
}
xs[t][c] = __bfloat162float(__float2bfloat16(a.x));
xs[t][c + 1] = __bfloat162float(__float2bfloat16(a.y));
xs[t][c + 2] = __bfloat162float(__float2bfloat16(a.z));
xs[t][c + 3] = __bfloat162float(__float2bfloat16(a.w));
}
} else {
for (int i = tid; i < T * (KC / 8); i += 256) {
const int t = i / (KC / 8), c = (i % (KC / 8)) * 8;
const uint4 raw = *reinterpret_cast<const uint4*>(xin + (size_t)t * UK + k0 + c);
const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
for (int j = 0; j < 4; ++j) {
const float2 f = __bfloat1622float2(h[j]);
xs[t][c + 2 * j] = f.x;
xs[t][c + 2 * j + 1] = f.y;
}
}
}
__syncthreads();
float wf[8][16];
#pragma unroll
for (int r = 0; r < 8; ++r)
#pragma unroll
for (int h = 0; h < 2; ++h) {
const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&wv[r][h]);
#pragma unroll
for (int j = 0; j < 4; ++j) {
const float2 f = __bfloat1622float2(p[j]);
wf[r][h * 8 + 2 * j] = f.x;
wf[r][h * 8 + 2 * j + 1] = f.y;
}
}
const bool b4 = lane & 16, b3 = lane & 8, b2 = lane & 4;
const int myrow = (b4 ? 4 : 0) + (b3 ? 2 : 0) + (b2 ? 1 : 0);
for (int t = 0; t < T; ++t) {
float xv[16];
{
const float4* x0 = reinterpret_cast<const float4*>(&xs[t][lane * 8]);
const float4* x1 = reinterpret_cast<const float4*>(&xs[t][256 + lane * 8]);
float4 a = x0[0], b = x0[1], c = x1[0], d = x1[1];
xv[0] = a.x; xv[1] = a.y; xv[2] = a.z; xv[3] = a.w; xv[4] = b.x; xv[5] = b.y; xv[6] = b.z; xv[7] = b.w;
xv[8] = c.x; xv[9] = c.y; xv[10] = c.z; xv[11] = c.w; xv[12] = d.x; xv[13] = d.y; xv[14] = d.z; xv[15] = d.w;
}
float v[8];
#pragma unroll
for (int r = 0; r < 8; ++r) {
float acc = 0.f;
#pragma unroll
for (int j = 0; j < 16; ++j) acc = fmaf(wf[r][j], xv[j], acc);
v[r] = acc;
}
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float send = b4 ? v[i] : v[i + 4], keep = b4 ? v[i + 4] : v[i];
v[i] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
}
#pragma unroll
for (int i = 0; i < 2; ++i) {
const float send = b3 ? v[i] : v[i + 2], keep = b3 ? v[i + 2] : v[i];
v[i] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
}
{
const float send = b2 ? v[0] : v[1], keep = b2 ? v[1] : v[0];
v[0] = keep + __shfl_xor_sync(0xffffffffu, send, 4);
}
v[0] += __shfl_xor_sync(0xffffffffu, v[0], 2);
v[0] += __shfl_xor_sync(0xffffffffu, v[0], 1);
if ((lane & 3) == 0) ws[(size_t)(ks * MAXT + t) * UN + rt * RT + warp * 8 + myrow] = v[0];
}
__threadfence();
__syncthreads();
if (tid == 0) last = atomicAdd(cnt + rt, 1) == NKS - 1;
__syncthreads();
if (!last) return;
__threadfence();
for (int i = tid; i < T * RT; i += 256) {
const int t = i / RT, n = rt * RT + i % RT;
float a = 0.f;
#pragma unroll
for (int k = 0; k < NKS; ++k) a += __ldcg(ws + (size_t)(k * MAXT + t) * UN + n);
out[(size_t)t * UOUT + n] = __float2bfloat16(a);
}
if (tid == 0) cnt[rt] = 0;
}
// T = 2..8: a port of FlashInfer's tinygemm2 (from TensorRT-LLM's tinygemm2; Apache-2.0, NVIDIA): a TMA ring that
// holds the CTA's whole 16 x 4096 weight tile (issued before the grid dependency wait), mma.sync m16n8k16 with the
// tokens as N. Changed: it writes the padded [T, 8192] row (row stride ldo) and its idle DMA lanes write the zero
// columns after the wait; raw PTX mbarriers. Alone, T = 8: 7.1 us vs 11.0 for the split-K kernel above.
namespace {
constexpr int TG_TM = 16, TG_TN = 8, TG_TK = 64, TG_SU = 4, TG_ST = 16;
__device__ __forceinline__ void tg_ldsm4(uint32_t r[4], uint32_t p) {
asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];"
: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(p));
}
__device__ __forceinline__ void tg_ldsm2(uint32_t r[2], uint32_t p) {
asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(p));
}
__device__ __forceinline__ void tg_mma(float d[4], const uint32_t a[4], const uint32_t b[2]) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
"{%0,%1,%2,%3};\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ bool tg_try_wait(uint32_t bar, int phase) {
uint32_t ok;
asm volatile("{\n\t.reg .pred P1;\n\tmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2;\n\tselp.b32 %0, 1, 0, P1;\n\t}"
: "=r"(ok) : "r"(bar), "r"(phase) : "memory");
return ok;
}
__device__ __forceinline__ void tg_wait(uint32_t bar, int phase) { while (!tg_try_wait(bar, phase)) {} }
__global__ void __launch_bounds__(384, 1) tg_unpool(__nv_bfloat16* __restrict__ out, int ldo, int zend, int T, int K,
const __grid_constant__ CUtensorMap wmap, const __grid_constant__ CUtensorMap amap, int d3) {
extern __shared__ __align__(1024) char smem[];
__nv_bfloat16* sh_w = (__nv_bfloat16*)smem;
__nv_bfloat16* sh_a = (__nv_bfloat16*)&smem[TG_ST * TG_SU * TG_TM * TG_TK * 2];
__shared__ __align__(8) uint64_t bar_w[TG_ST], bar_a[TG_ST], bar_c[TG_ST];
__shared__ float4 red[128];
const int warp_id = threadIdx.x / 32, lane = threadIdx.x % 32;
if (threadIdx.x == 0) {
for (int i = 0; i < TG_ST; i++) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"((uint32_t)__cvta_generic_to_shared(&bar_w[i])), "r"(1));
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"((uint32_t)__cvta_generic_to_shared(&bar_a[i])), "r"(1));
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"((uint32_t)__cvta_generic_to_shared(&bar_c[i])), "r"(32));
}
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&wmap)) : "memory");
asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&amap)) : "memory");
}
__syncthreads();
const int M = gridDim.x * TG_TM;
const int mib = blockIdx.x * TG_TM;
float acc[4] = {0.f, 0.f, 0.f, 0.f};
const int KL = (K + 4 * TG_TK * TG_SU - 1) / (4 * TG_TK * TG_SU);
if (warp_id >= 4) {
const bool weight_warp = warp_id < 8;
if (lane == 0) {
int stage = warp_id % 4, phase = 0;
if (!weight_warp) { pdl_wait(); pdl_trigger(); }
for (int ki = 0; ki < KL; ki++) {
const int k = (ki * 4 + (warp_id % 4)) * TG_TK * TG_SU;
const uint32_t bw = __cvta_generic_to_shared(&bar_w[stage]), ba = __cvta_generic_to_shared(&bar_a[stage]);
tg_wait(__cvta_generic_to_shared(&bar_c[stage]), phase ^ 1);
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
if (weight_warp)
asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(bw), "r"(TG_SU * TG_TM * TG_TK * 2) : "memory");
else
asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(ba), "r"(TG_SU * TG_TN * TG_TK * 2) : "memory");
if (d3) {
if (weight_warp) {
const uint32_t sp = __cvta_generic_to_shared(&sh_w[stage * TG_SU * TG_TM * TG_TK]);
asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"
:: "r"(sp), "l"(reinterpret_cast<uint64_t>(&wmap)), "r"(bw), "r"(0), "r"(mib), "r"(k / TG_TK) : "memory");
} else {
const uint32_t sp = __cvta_generic_to_shared(&sh_a[stage * TG_SU * TG_TN * TG_TK]);
asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"
:: "r"(sp), "l"(reinterpret_cast<uint64_t>(&amap)), "r"(ba), "r"(0), "r"(0), "r"(k / TG_TK) : "memory");
}
} else
for (int i = 0; i < TG_SU; i++) {
const uint32_t c0 = k + i * TG_TK;
if (weight_warp) {
const uint32_t sp = __cvta_generic_to_shared(&sh_w[(stage * TG_SU + i) * TG_TM * TG_TK]);
asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
:: "r"(sp), "l"(reinterpret_cast<uint64_t>(&wmap)), "r"(bw), "r"(c0), "r"(mib) : "memory");
} else {
const uint32_t sp = __cvta_generic_to_shared(&sh_a[(stage * TG_SU + i) * TG_TN * TG_TK]);
asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
:: "r"(sp), "l"(reinterpret_cast<uint64_t>(&amap)), "r"(ba), "r"(c0), "r"(0) : "memory");
}
}
stage += 4;
if (stage >= TG_ST) { stage = warp_id % 4; phase ^= 1; }
}
for (int i = 0; i < (TG_ST / 4) - 1; i++) {
tg_wait(__cvta_generic_to_shared(&bar_c[stage]), phase ^ 1);
stage += 4;
if (stage >= TG_ST) { stage = warp_id % 4; phase ^= 1; }
}
} else {
pdl_wait();
const int nz = (zend - M) / 8, per = 8 * 31;
const int id = (warp_id - 4) * 31 + lane - 1;
for (int i = blockIdx.x * per + id; i < T * nz; i += gridDim.x * per) {
const int t = i / nz, c = M + (i % nz) * 8;
*reinterpret_cast<uint4*>(out + (size_t)t * ldo + c) = make_uint4(0u, 0u, 0u, 0u);
}
}
} else {
int stage = warp_id, phase = 0;
const int l8 = lane / 8, m8 = lane % 8;
const int row_wt = m8 + ((l8 % 2) ? 8 : 0), colo_wt = (l8 / 2) ? 1 : 0;
const int row_act = m8;
const int roff = (int)((reinterpret_cast<uintptr_t>(sh_w) / 128) % 8);
bool wr = tg_try_wait(__cvta_generic_to_shared(&bar_w[stage]), phase);
bool ar = tg_try_wait(__cvta_generic_to_shared(&bar_a[stage]), phase);
#pragma unroll 2
for (int ki = 0; ki < KL; ki++) {
int ns = stage + 4, np = phase;
if (ns >= TG_ST) { ns = warp_id; np ^= 1; }
while (!wr || !ar) {
wr = tg_try_wait(__cvta_generic_to_shared(&bar_w[stage]), phase);
ar = tg_try_wait(__cvta_generic_to_shared(&bar_a[stage]), phase);
}
if (ki + 1 < KL) {
wr = tg_try_wait(__cvta_generic_to_shared(&bar_w[ns]), np);
ar = tg_try_wait(__cvta_generic_to_shared(&bar_a[ns]), np);
}
#pragma unroll
for (int su = 0; su < TG_SU; su++) {
__nv_bfloat16* pw = &sh_w[(stage * TG_SU + su) * TG_TM * TG_TK];
__nv_bfloat16* pa = &sh_a[(stage * TG_SU + su) * TG_TN * TG_TK];
#pragma unroll
for (int kii = 0; kii < TG_TK / 16; kii++) {
uint32_t a[4], b[2];
int col = 2 * kii + colo_wt;
int csw = ((row_wt + roff) % 8) ^ col;
tg_ldsm4(a, __cvta_generic_to_shared(&pw[row_wt * TG_TK + csw * 8]));
col = 2 * kii + l8;
csw = ((row_act + roff) % 8) ^ col;
tg_ldsm2(b, __cvta_generic_to_shared(&pa[row_act * TG_TK + 8 * csw]));
tg_mma(acc, a, b);
}
}
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"((uint32_t)__cvta_generic_to_shared(&bar_c[stage])) : "memory");
stage = ns;
phase = np;
}
red[threadIdx.x] = make_float4(acc[0], acc[1], acc[2], acc[3]);
}
__syncthreads();
if (warp_id == 0) {
const int tm = mib + lane / 4, tn = 2 * (lane % 4);
const float4 a1 = red[32 + threadIdx.x], a2 = red[64 + threadIdx.x], a3 = red[96 + threadIdx.x];
acc[0] = acc[0] + a1.x + a2.x + a3.x;
acc[1] = acc[1] + a1.y + a2.y + a3.y;
acc[2] = acc[2] + a1.z + a2.z + a3.z;
acc[3] = acc[3] + a1.w + a2.w + a3.w;
if (tn < T) out[(size_t)tn * ldo + tm] = __float2bfloat16(acc[0]);
if (tn + 1 < T) out[(size_t)(tn + 1) * ldo + tm] = __float2bfloat16(acc[1]);
if (tn < T) out[(size_t)tn * ldo + tm + 8] = __float2bfloat16(acc[2]);
if (tn + 1 < T) out[(size_t)(tn + 1) * ldo + tm + 8] = __float2bfloat16(acc[3]);
}
}
typedef CUresult (*TgEncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
CUtensorMap tg_map(void* base, int rows, int K, int box_rows) {
static TgEncodeFn encode = nullptr;
if (!encode) {
void* fn = nullptr;
cudaDriverEntryPointQueryResult q;
TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) ==
cudaSuccess && fn && q == cudaDriverEntryPointSuccess);
encode = reinterpret_cast<TgEncodeFn>(fn);
}
CUtensorMap m;
cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)rows};
cuuint64_t strides[1] = {(cuuint64_t)K * 2};
cuuint32_t box[2] = {(cuuint32_t)TG_TK, (cuuint32_t)box_rows};
cuuint32_t es[2] = {1, 1};
TORCH_CHECK(encode(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, base, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) ==
CUDA_SUCCESS, "cuTensorMapEncodeTiled failed");
return m;
}
CUtensorMap tg_map3(void* base, int rows, int K, int box_rows) {
tg_map(base, rows, K, box_rows);
static TgEncodeFn encode = nullptr;
if (!encode) {
void* fn = nullptr;
cudaDriverEntryPointQueryResult q;
TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) ==
cudaSuccess && fn && q == cudaDriverEntryPointSuccess);
encode = reinterpret_cast<TgEncodeFn>(fn);
}
CUtensorMap m;
cuuint64_t dims[3] = {(cuuint64_t)TG_TK, (cuuint64_t)rows, (cuuint64_t)(K / TG_TK)};
cuuint64_t strides[2] = {(cuuint64_t)K * 2, (cuuint64_t)TG_TK * 2};
cuuint32_t box[3] = {(cuuint32_t)TG_TK, (cuuint32_t)box_rows, (cuuint32_t)TG_SU};
cuuint32_t es[3] = {1, 1, 1};
TORCH_CHECK(encode(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, base, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) ==
CUDA_SUCCESS, "cuTensorMapEncodeTiled failed (3d)");
return m;
}
}
static void tg_unpool_run(torch::Tensor W, torch::Tensor x, torch::Tensor out) {
const int M = W.size(0), K = W.size(1), T = x.size(0), ldo = out.size(1);
const int d3 = 1;
auto mp = d3 ? tg_map3 : tg_map;
const CUtensorMap wm = mp(W.data_ptr(), M, K, TG_TM), am = mp(x.data_ptr(), T, K, TG_TN);
const int smem = TG_ST * TG_SU * (TG_TM * TG_TK + TG_TN * TG_TK) * 2;
static bool attr = false;
if (!attr) { cudaFuncSetAttribute(tg_unpool, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); attr = true; }
launch_pdl(tg_unpool, dim3(M / TG_TM), dim3(384), smem, at::cuda::getCurrentCUDAStream(), (__nv_bfloat16*)out.data_ptr(),
ldo, ldo, T, K, wm, am, d3);
}
__global__ void __launch_bounds__(128) unpool_row1(const __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ xin,
__nv_bfloat16* __restrict__ out) {
__shared__ __align__(16) uint4 xs4[UK / 8];
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int row = blockIdx.x * 4 + warp;
uint4 wv[16];
#pragma unroll
for (int h = 0; h < 16; ++h) wv[h] = ldg_nc(W + (size_t)row * UK + h * 256 + lane * 8);
pdl_wait();
pdl_trigger();
for (int i = tid; i < UK / 8; i += 128) xs4[i] = reinterpret_cast<const uint4*>(xin)[i];
for (int i = blockIdx.x * 128 + tid; i < (UOUT - UN) / 8; i += gridDim.x * 128)
*reinterpret_cast<uint4*>(out + UN + i * 8) = make_uint4(0u, 0u, 0u, 0u);
__syncthreads();
float v = 0.f;
#pragma unroll
for (int h = 0; h < 16; ++h) {
const uint4 xr = xs4[h * 32 + lane];
const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xr);
const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv[h]);
#pragma unroll
for (int j = 0; j < 4; ++j) {
const float2 xf = __bfloat1622float2(xp[j]), wf = __bfloat1622float2(wp[j]);
v = fmaf(wf.x, xf.x, v);
v = fmaf(wf.y, xf.y, v);
}
}
#pragma unroll
for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
if (lane == 0) out[row] = __float2bfloat16(v);
}
void unpool_slice_run(torch::Tensor W, torch::Tensor x, torch::Tensor Y, torch::Tensor ssq_part,
torch::Tensor route_pos, torch::Tensor topk_w, torch::Tensor done1, torch::Tensor ws,
torch::Tensor cnt, torch::Tensor out, bool combine) {
const int T = out.size(0);
auto st = at::cuda::getCurrentCUDAStream();
if (T == 1 && !combine) {
launch_pdl(unpool_row1, dim3(UN / 4), dim3(128), 0, st, (const __nv_bfloat16*)W.data_ptr(),
(const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)out.data_ptr());
return;
}
if (T >= 2 && !combine) {
tg_unpool_run(W, x, out);
return;
}
auto k = combine ? unpool_slice<true> : unpool_slice<false>;
launch_pdl(k, dim3(NRT * NKS), dim3(256), 0, st, (const __nv_bfloat16*)W.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),
Y.data_ptr<float>(), ssq_part.data_ptr<float>(), route_pos.data_ptr<int>(), topk_w.data_ptr<float>(),
done1.data_ptr<int>(), ws.data_ptr<float>(), cnt.data_ptr<int>(), (__nv_bfloat16*)out.data_ptr(), T);
}
// Above 32 tokens: the pooler + router GEMM's FP32 row -> the BF16 pooler output and, in the same launch, SGLang's
// MuseSpark routing (sglang/kernels/jit/csrc/muse_spark_v12/routing.cuh, Apache-2.0: same float ops, same stable
// sort and lowest-id tie-break, so the same ids and weights) on the logits hi + lo. One CTA per token: warp 0 only
// routes, warps 1-7 convert the row. Pick rounds as SGLang #47641's route_warp.cuh (bd814d6ee6, Apache-2.0): one
// redux.sync max over order-preserving u32 keys, then a redux.sync min over the heads' ids (a217-s506: byte-exact on
// 333 router draws incl. tie seeds; T>=128 in-layer -0.7..-2.7 us).
__device__ __forceinline__ float pr_ex2(float x) { float r; asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float pr_div(float a, float b) { float r; asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ uint32_t pr_ord(float f) {
const uint32_t u = __float_as_uint(f + 0.0f);
return f == f ? u ^ ((uint32_t)((int)u >> 31) | 0x80000000u) : 0u;
}
__global__ void __launch_bounds__(256) pool_route(const float* __restrict__ P, int stride_p, __nv_bfloat16* __restrict__ out,
const float* __restrict__ bias, float* __restrict__ topk_w,
int* __restrict__ topk_ids, float mult, float route_scale, float eps,
int nsl, long sl) {
const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
const float* row = P + (size_t)t * stride_p;
auto ld4 = [&](int c) {
float4 v = *reinterpret_cast<const float4*>(row + c);
for (int i = 1; i < nsl; ++i) {
const float4 u = *reinterpret_cast<const float4*>(row + i * sl + c);
v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
}
return v;
};
if (tid >= 32) {
for (int i = tid - 32; i < 1024; i += 224) {
const int c = i * 4;
const float4 v = ld4(c);
__nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(out + (size_t)t * 4096 + c);
o[0] = __floats2bfloat162_rn(v.x, v.y);
o[1] = __floats2bfloat162_rn(v.z, v.w);
}
return;
}
constexpr int kEPL = 8, kTopK = 8;
float score[kEPL];
uint32_t key[kEPL];
int expert[kEPL];
float4 hi4[2], lo4[2];
float4 b4[2];
#pragma unroll
for (int v = 0; v < 2; ++v) {
const int base = v * 128 + lane * 4;
hi4[v] = ld4(4096 + base);
lo4[v] = ld4(4096 + 256 + base);
b4[v] = *reinterpret_cast<const float4*>(bias + base);
}
#pragma unroll
for (int v = 0; v < 2; ++v) {
const int base = v * 128 + lane * 4;
const float4 hi = hi4[v], lo = lo4[v], b = b4[v];
const float g[4] = {hi.x + lo.x, hi.y + lo.y, hi.z + lo.z, hi.w + lo.w};
const float bb[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
for (int j = 0; j < 4; ++j) {
const float s = pr_div(1.0f, pr_ex2((0.0f - g[j] * mult) * 1.4426950408889634f) + 1.0f);
score[v * 4 + j] = s;
key[v * 4 + j] = pr_ord(bb[j] + s);
expert[v * 4 + j] = base + j;
}
}
#pragma unroll
for (int r = 0; r < kEPL; ++r) {
#pragma unroll
for (int i = r % 2; i + 1 < kEPL; i += 2) {
const bool swap = key[i + 1] > key[i];
const uint32_t k0 = swap ? key[i + 1] : key[i], k1 = swap ? key[i] : key[i + 1];
const int e0 = swap ? expert[i + 1] : expert[i], e1 = swap ? expert[i] : expert[i + 1];
const float s0 = swap ? score[i + 1] : score[i], s1 = swap ? score[i] : score[i + 1];
key[i] = k0; key[i + 1] = k1; expert[i] = e0; expert[i + 1] = e1; score[i] = s0; score[i + 1] = s1;
}
}
float score_sum = 0.0f, out_score = 0.0f;
int out_id = 0;
#pragma unroll
for (int k = 0; k < kTopK; ++k) {
const bool is_head = key[0] == __reduce_max_sync(0xffffffffu, key[0]);
const int winner = (int)__reduce_min_sync(0xffffffffu, is_head ? (uint32_t)expert[0] : 0xffffffffu);
const float selected = __shfl_sync(0xffffffffu, score[0], (winner & 127) >> 2);
const bool pop = expert[0] == winner;
#pragma unroll
for (int s = 0; s + 1 < kEPL; ++s)
if (s + k <= kTopK - 2) {
key[s] = pop ? key[s + 1] : key[s];
expert[s] = pop ? expert[s + 1] : expert[s];
score[s] = pop ? score[s + 1] : score[s];
}
score_sum += selected;
if (lane == k) { out_id = winner; out_score = selected; }
}
score_sum += eps;
const float inv = pr_div(route_scale, score_sum);
if (lane < kTopK) {
topk_ids[t * 8 + lane] = out_id;
topk_w[t * 8 + lane] = out_score * inv;
}
}
void pool_route_run(torch::Tensor P, torch::Tensor out, torch::Tensor bias, torch::Tensor topk_w, torch::Tensor topk_ids,
double mult, double route_scale, double eps) {
const bool sliced = P.dim() == 3;
pool_route<<<out.size(0), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
P.data_ptr<float>(), (int)P.stride(sliced ? 1 : 0), (__nv_bfloat16*)out.data_ptr(), bias.data_ptr<float>(),
topk_w.data_ptr<float>(), topk_ids.data_ptr<int>(), (float)mult, (float)route_scale, (float)eps,
sliced ? (int)P.size(0) : 1, sliced ? (long)P.stride(0) : 0L);
}
"""

_UNPOOL = load_inline(
    "okc_unpool_s126_tg1_a71sl_pf_a177tg3_a217rx3",
    "void unpool_slice_run(torch::Tensor W, torch::Tensor x, torch::Tensor Y, torch::Tensor ssq_part, "
    "torch::Tensor route_pos, torch::Tensor topk_w, torch::Tensor done1, torch::Tensor ws, torch::Tensor cnt, "
    "torch::Tensor out, bool combine);\n"
    "void pool_route_run(torch::Tensor P, torch::Tensor out, torch::Tensor bias, torch::Tensor topk_w, "
    "torch::Tensor topk_ids, double mult, double route_scale, double eps);",
    cuda_sources=UNPOOL_SRC.replace("PDL_FNS", _PDL_FNS), functions=["unpool_slice_run", "pool_route_run"],
    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
UNPOOL_MAX_TOKENS = 8


def _unpool_slice(state, x=None, parts=None):
    """f [T, 8192] BF16 = [x @ unpooler[:1024].T, 0, ..., 0]; x is a BF16 tensor, or parts = the fused MoE's
    (Y, ssq_part, route_pos, topk_w) to combine first."""
    w = state["unpool_w"]
    if parts is None:
        tokens = x.shape[0]
        x = x.contiguous()
        y = ssq = tw = state["unpool_ws"]
        pos = done = state["unpool_cnt"]
        ref = x
    else:
        y, ssq, pos, tw = parts
        tokens = pos.shape[0] // TOP_K
        done = state["fmoe"]["done"]
        ref = w
    out = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=w.device)
    if parts is None and tokens >= UP12_MIN_TOKENS and state["up12"] is not None:
        wp, base, (eoff, ecode, edelta) = state["up12"]
        _UP12.unpool12_run(wp, base, eoff, ecode, edelta, x, out)
        return out
    _UNPOOL.unpool_slice_run(w, ref, y, ssq, pos, tw, done, state["unpool_ws"], state["unpool_cnt"], out,
                             parts is not None)
    return out


PR12_SRC = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
PDL_FNS
namespace pr {
constexpr int K = 8192, WARPS = 8;
constexpr int RN = 256, KS = 32, NTILE = 64, MAXT = 8, CG = NTILE / 4, PH = 256 / CG, ROWS = K / KS, ITERS = ROWS / PH,
RNT = RN / NTILE, RCTA = KS * RNT;
__device__ __forceinline__ float4 ldg_nc(const float* p) {
float4 r;
asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];"
: "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
return r;
}
__device__ __forceinline__ float4 ldg_pre(const float* p) {
float4 r;
asm volatile("ld.global.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];"
: "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
return r;
}
__device__ __forceinline__ float ex2(float x) { float r; asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float fdiv(float a, float b) { float r; asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
// SGLang's MuseSpark routing for one token (one warp): sglang/kernels/jit/csrc/muse_spark_v12/routing.cuh's float ops,
// stable sort and lowest-id tie-break (as pool_route in UNPOOL_SRC).
__device__ void route_token(const float* row, const float* __restrict__ bias, float* __restrict__ topk_w,
int* __restrict__ topk_ids, int t, float mult, float route_scale, float eps,
int* __restrict__ fids) {
const int lane = threadIdx.x & 31;
constexpr int kEPL = 8, kTopK = 8;
float score[kEPL], key[kEPL];
int expert[kEPL];
#pragma unroll
for (int v = 0; v < 2; ++v) {
const int base = v * 128 + lane * 4;
const float4 g4 = __ldcg(reinterpret_cast<const float4*>(row + base));
const float4 b = *reinterpret_cast<const float4*>(bias + base);
const float g[4] = {g4.x, g4.y, g4.z, g4.w};
const float bb[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
for (int j = 0; j < 4; ++j) {
const float s = fdiv(1.0f, ex2((0.0f - g[j] * mult) * 1.4426950408889634f) + 1.0f);
score[v * 4 + j] = s;
key[v * 4 + j] = bb[j] + s;
expert[v * 4 + j] = base + j;
}
}
#pragma unroll
for (int r = 0; r < kEPL; ++r) {
#pragma unroll
for (int i = r % 2; i + 1 < kEPL; i += 2) {
const bool swap = key[i + 1] > key[i];
const float k0 = swap ? key[i + 1] : key[i], k1 = swap ? key[i] : key[i + 1];
const int e0 = swap ? expert[i + 1] : expert[i], e1 = swap ? expert[i] : expert[i + 1];
const float s0 = swap ? score[i + 1] : score[i], s1 = swap ? score[i] : score[i + 1];
key[i] = k0; key[i + 1] = k1; expert[i] = e0; expert[i + 1] = e1; score[i] = s0; score[i + 1] = s1;
}
}
float score_sum = 0.0f, out_score = 0.0f;
int out_id = 0;
#pragma unroll
for (int k = 0; k < kTopK; ++k) {
float m = key[0];
#pragma unroll
for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
const bool is_head = key[0] == m;
unsigned owners = 0;
#pragma unroll
for (int g = 1; g >= 0; --g) {
const unsigned b = __ballot_sync(0xffffffffu, is_head && expert[0] / 128 == g);
owners = b != 0u ? b : owners;
}
const int owner = __ffs(owners) - 1;
const int winner = __shfl_sync(0xffffffffu, expert[0], owner);
const float selected = __shfl_sync(0xffffffffu, score[0], owner);
const bool pop = expert[0] == winner;
#pragma unroll
for (int s = 0; s + 1 < kEPL; ++s)
if (s + k <= kTopK - 2) {
key[s] = pop ? key[s + 1] : key[s];
expert[s] = pop ? expert[s + 1] : expert[s];
score[s] = pop ? score[s + 1] : score[s];
}
score_sum += selected;
if (lane == k) { out_id = winner; out_score = selected; }
}
score_sum += eps;
const float inv = fdiv(route_scale, score_sum);
if (lane < kTopK) {
topk_ids[t * 8 + lane] = out_id;
topk_w[t * 8 + lane] = out_score * inv;
if (fids) asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" ::"l"(fids + t * 8 + lane), "r"(out_id + 1) : "memory");
}
}
struct RouterArgs {
const float* x;
const float* w;
float* partials;
float* logits;
int* counters;
const float* bias;
float* topk_w;
int* topk_ids;
int* fids;
int T;
float mult, route_scale, eps;
};
template <int TT>
__device__ __forceinline__ void router_unit(const RouterArgs& a, int split, int n_tile, float* smem) {
const int group = threadIdx.x % CG, phase = threadIdx.x / CG, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
const int n = n_tile * NTILE + group * 4, k0 = split * ROWS, T = a.T;
float* x_s = smem;
float4* red = reinterpret_cast<float4*>(smem + TT * ROWS);
__shared__ int is_last;
constexpr int HALVES = TT > 1 ? 2 : 1, HI = ITERS / HALVES;
float4 wv[HI];
const float* w_col = a.w + (size_t)k0 * RN + n;
#pragma unroll
for (int i = 0; i < HI; ++i) wv[i] = ldg_pre(w_col + (size_t)(phase + i * PH) * RN);
__shared__ __align__(16) float bias_s[RN];
if (threadIdx.x < RN / 4) {
float4 r;
asm volatile("ld.global.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];"
: "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(a.bias + threadIdx.x * 4));
reinterpret_cast<float4*>(bias_s)[threadIdx.x] = r;
}
pdl_wait();
pdl_trigger();
for (int i = threadIdx.x; i < T * (ROWS / 4); i += 256) {
const int t = i / (ROWS / 4), kk = (i % (ROWS / 4)) * 4;
*reinterpret_cast<float4*>(&x_s[t * ROWS + kk]) = *reinterpret_cast<const float4*>(a.x + (size_t)t * K + k0 + kk);
}
__syncthreads();
float4 acc[TT];
#pragma unroll
for (int t = 0; t < TT; ++t) acc[t] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int h = 0; h < HALVES; ++h) {
if (h > 0) {
#pragma unroll
for (int i = 0; i < HI; ++i) wv[i] = ldg_nc(w_col + (size_t)(phase + (h * HI + i) * PH) * RN);
}
#pragma unroll
for (int i = 0; i < HI; ++i) {
const int kk = phase + (h * HI + i) * PH;
#pragma unroll
for (int t = 0; t < TT; ++t)
if (t < T) {
const float xv = x_s[t * ROWS + kk];
acc[t].x = fmaf(xv, wv[i].x, acc[t].x);
acc[t].y = fmaf(xv, wv[i].y, acc[t].y);
acc[t].z = fmaf(xv, wv[i].z, acc[t].z);
acc[t].w = fmaf(xv, wv[i].w, acc[t].w);
}
}
}
#pragma unroll
for (int t = 0; t < TT; ++t) {
acc[t].x += __shfl_xor_sync(0xffffffffu, acc[t].x, 16);
acc[t].y += __shfl_xor_sync(0xffffffffu, acc[t].y, 16);
acc[t].z += __shfl_xor_sync(0xffffffffu, acc[t].z, 16);
acc[t].w += __shfl_xor_sync(0xffffffffu, acc[t].w, 16);
if (lane < 16 && t < T) red[(warp * TT + t) * CG + group] = acc[t];
}
__syncthreads();
float* part = a.partials + (size_t)split * MAXT * RN;
if (threadIdx.x < T * CG) {
const int t = threadIdx.x / CG, gr = threadIdx.x % CG;
float4 s = red[t * CG + gr];
#pragma unroll
for (int p = 1; p < 8; ++p) {
const float4 o = red[(p * TT + t) * CG + gr];
s.x += o.x; s.y += o.y; s.z += o.z; s.w += o.w;
}
__stcg(reinterpret_cast<float4*>(part + t * RN + n_tile * NTILE + gr * 4), s);
}
__syncthreads();
if (threadIdx.x == 0) {
unsigned old;
asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], 1;" : "=r"(old) : "l"(a.counters + n_tile) : "memory");
is_last = old == KS - 1;
}
__syncthreads();
if (!is_last) return;
{
static_assert(MAXT * NTILE <= 512, "two outputs per thread");
float v[2][KS];
#pragma unroll
for (int j = 0; j < 2; ++j) {
const int i = threadIdx.x + j * 256, t = i / NTILE, c = n_tile * NTILE + i % NTILE;
#pragma unroll
for (int k = 0; k < KS; ++k) v[j][k] = i < T * NTILE ? __ldcg(a.partials + ((size_t)k * MAXT + t) * RN + c) : 0.f;
}
#pragma unroll
for (int j = 0; j < 2; ++j) {
const int i = threadIdx.x + j * 256, t = i / NTILE, c = n_tile * NTILE + i % NTILE;
float s = 0.f;
#pragma unroll
for (int k = 0; k < KS; ++k) s += v[j][k];
if (i < T * NTILE) __stcg(a.logits + t * RN + c, s);
}
}
__syncthreads();
if (threadIdx.x == 0) {
a.counters[n_tile] = 0;
unsigned old;
asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], 1;" : "=r"(old) : "l"(a.counters + RNT) : "memory");
is_last = old == RNT - 1;
}
__syncthreads();
if (!is_last) return;
if (warp < T) route_token(a.logits + warp * RN, bias_s, a.topk_w, a.topk_ids, warp, a.mult, a.route_scale, a.eps, a.fids);
if (threadIdx.x == 0) a.counters[RNT] = 0;
}
__device__ __forceinline__ uint64_t evict_first_policy() {
uint64_t p;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
return p;
}
__device__ __forceinline__ uint4 ldg_w(const uint4* ptr, uint64_t pol) {
uint4 r;
asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
: "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr), "l"(pol));
return r;
}
__device__ __forceinline__ uint4 ldg_w_pre(const uint4* ptr, uint64_t pol) {
uint4 r;
asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
: "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr), "l"(pol));
return r;
}
__device__ __forceinline__ void mma4(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
uint32_t d;
asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
return d;
}
__device__ __forceinline__ uint32_t hi_lo(uint32_t n, uint32_t base4) {
return ((n << 4) & 0x80808080u) | ((n & 0x07070707u) + base4);
}
__device__ __forceinline__ uint32_t hi_hi(uint32_t n, uint32_t base4) {
return (n & 0x80808080u) | (((n >> 4) & 0x07070707u) + base4);
}
struct Pool12Args {
const uint4* wp; uint32_t base4; const int* eoff; const int* ecode; const float* edelta;
};
__device__ __forceinline__ void pool_tile12(const Pool12Args& p, const __nv_bfloat16* __restrict__ x,
__nv_bfloat16* __restrict__ out, int m, int N, int ng, float* smem) {
constexpr int TB = 8, E = 16 * TB;
float (*red)[E] = reinterpret_cast<float (*)[E]>(smem);
const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
constexpr int units = K / 64, upw = units / WARPS;
const int u0 = warp * upw;
const uint64_t pol = evict_first_policy();
const uint4* wbase = p.wp + ((size_t)ng * units + u0) * 96 + lane;
const __nv_bfloat16* xbase = x + (size_t)g * K + u0 * 64 + 8 * t;
const bool tv = g < m;
uint4 w[2][3], xr[2][2];
auto load_w = [&](int buf, int u) {
#pragma unroll
for (int q = 0; q < 3; ++q) w[buf][q] = ldg_w(wbase + (size_t)u * 96 + q * 32, pol);
};
auto load_x = [&](int buf, int u) {
#pragma unroll
for (int kb = 0; kb < 2; ++kb)
xr[buf][kb] = tv ? __ldg(reinterpret_cast<const uint4*>(xbase + u * 64 + kb * 32)) : make_uint4(0, 0, 0, 0);
};
auto load = [&](int buf, int u) { load_w(buf, u); load_x(buf, u); };
float acc[4] = {};
auto compute = [&](int buf) {
const uint4 nb = w[buf][2];
const uint32_t nw[4] = {nb.x, nb.y, nb.z, nb.w};
#pragma unroll
for (int kb = 0; kb < 2; ++kb) {
const uint4 lb = w[buf][kb];
const uint32_t lw[4] = {lb.x, lb.y, lb.z, lb.w};
#pragma unroll
for (int jj = 0; jj < 2; ++jj) {
const int q0 = kb * 4 + 2 * jj;
const uint32_t h0 = hi_lo(nw[q0 / 2], p.base4), h1 = hi_hi(nw[q0 / 2], p.base4);
const uint32_t a0 = prmt(lw[2 * jj], h0, 0x5140), a1 = prmt(lw[2 * jj], h0, 0x7362);
const uint32_t a2 = prmt(lw[2 * jj + 1], h1, 0x5140), a3 = prmt(lw[2 * jj + 1], h1, 0x7362);
const uint4& xv = xr[buf][kb];
mma4(acc, a0, a1, a2, a3, jj ? xv.z : xv.x, jj ? xv.w : xv.y);
}
}
};
#pragma unroll
for (int q = 0; q < 3; ++q) w[0][q] = ldg_w_pre(wbase + q * 32, pol);
pdl_wait();
pdl_trigger();
load_x(0, 0);
int u = 0;
for (; u + 2 <= upw; u += 2) {
load(1, u + 1);
compute(0);
if (u + 2 < upw) load(0, u + 2);
compute(1);
}
if (u < upw) compute(0);
{
float* r = red[warp] + g * TB + 2 * t;
r[0] = acc[0];
r[1] = acc[1];
r[8 * TB] = acc[2];
r[8 * TB + 1] = acc[3];
}
__syncthreads();
{
const int e0 = p.eoff[ng], e1 = p.eoff[ng + 1];
for (int idx = e0 * TB + threadIdx.x; idx < e1 * TB; idx += blockDim.x) {
const int e = idx / TB, tl = idx % TB;
if (tl < m) {
const int c = p.ecode[e];
atomicAdd(&red[0][(c & 63) * TB + tl], p.edelta[e] * __bfloat162float(x[(size_t)tl * K + (c >> 6)]));
}
}
}
__syncthreads();
const int n0 = ng * 16;
for (int e = threadIdx.x; e < E; e += blockDim.x) {
float s = 0.f;
#pragma unroll
for (int q = 0; q < WARPS; ++q) s += red[q][e];
const int tok = e % TB;
if (tok < m) out[(size_t)tok * N + n0 + e / TB] = __float2bfloat16(s);
}
}
template <int TT, int MINB>
__global__ void __launch_bounds__(256, MINB) pool12_router(Pool12Args pa, const __nv_bfloat16* __restrict__ x,
__nv_bfloat16* __restrict__ out, int m, int N, RouterArgs ra) {
__shared__ __align__(16) float smem[TT * ROWS + 8 * TT * NTILE > WARPS * 128 ? TT * ROWS + 8 * TT * NTILE : WARPS * 128];
if (blockIdx.x < RCTA) {
router_unit<TT>(ra, blockIdx.x / RNT, blockIdx.x % RNT, smem);
return;
}
pool_tile12(pa, x, out, m, N, blockIdx.x - RCTA, smem);
}
}
static pr::RouterArgs make_args(torch::Tensor xr, torch::Tensor rw, torch::Tensor partials, torch::Tensor logits,
torch::Tensor counters, torch::Tensor bias, torch::Tensor topk_w, torch::Tensor topk_ids,
double mult, double route_scale, double eps) {
pr::RouterArgs a;
a.x = xr.data_ptr<float>(); a.w = rw.data_ptr<float>(); a.partials = partials.data_ptr<float>();
a.logits = logits.data_ptr<float>(); a.counters = counters.data_ptr<int>(); a.bias = bias.data_ptr<float>();
a.topk_w = topk_w.data_ptr<float>(); a.topk_ids = topk_ids.data_ptr<int>(); a.T = xr.size(0); a.fids = nullptr;
a.mult = (float)mult; a.route_scale = (float)route_scale; a.eps = (float)eps;
return a;
}
torch::Tensor pool12_router_run(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t base, torch::Tensor eoff,
torch::Tensor ecode, torch::Tensor edelta, torch::Tensor xr, torch::Tensor rw,
torch::Tensor partials, torch::Tensor logits, torch::Tensor counters, torch::Tensor bias,
torch::Tensor topk_w, torch::Tensor topk_ids, double mult, double route_scale, double eps,
torch::Tensor m8_sync, int64_t use_fids) {
const int m = x.size(0);
TORCH_CHECK(x.is_contiguous() && m >= 1 && m <= 8 && x.size(1) == pr::K && n % 16 == 0 && xr.size(0) == m);
auto out = torch::empty({m, n}, x.options());
auto a = make_args(xr, rw, partials, logits, counters, bias, topk_w, topk_ids, mult, route_scale, eps);
if (use_fids) {
TORCH_CHECK(m8_sync.numel() >= 40 + 8 * m);
a.fids = m8_sync.data_ptr<int>() + 40;
}
pr::Pool12Args pa{reinterpret_cast<const uint4*>(wp.data_ptr()), (uint32_t)base * 0x01010101u, eoff.data_ptr<int>(),
ecode.data_ptr<int>(), edelta.data_ptr<float>()};
auto st = at::cuda::getCurrentCUDAStream();
const int grid = pr::RCTA + n / 16;
const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
auto* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
if (m == 1) launch_pdl(pr::pool12_router<1, 3>, dim3(grid), dim3(256), 0, st, pa, xp, o, m, (int)n, a);
else launch_pdl(pr::pool12_router<8, 3>, dim3(grid), dim3(256), 0, st, pa, xp, o, m, (int)n, a);
return out;
}
"""
PR12_CPP = ("torch::Tensor pool12_router_run(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t base, "
            "torch::Tensor eoff, torch::Tensor ecode, torch::Tensor edelta, torch::Tensor xr, torch::Tensor rw, "
            "torch::Tensor partials, torch::Tensor logits, torch::Tensor counters, torch::Tensor bias, "
            "torch::Tensor topk_w, torch::Tensor topk_ids, double mult, double route_scale, double eps, "
            "torch::Tensor m8_sync, int64_t use_fids);")
_PR12 = load_inline("okc_a119_pr12_pw1_a145t_p18bkmlp2", PR12_CPP, cuda_sources=PR12_SRC.replace("PDL_FNS", _PDL_FNS),
                    functions=["pool12_router_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                    verbose=False)


def _pool_router12(x, router_input, state, fids=False):
    """T <= 8: (pooler output BF16 [T, 4096], topk weights, topk ids) from one launch, or None without 12-bit pooler."""
    entry = state["d12"].get(("pooler", 8))
    if entry is None or entry[0] != "a" or D12_PLAN[("pooler", 8)][2:] != (1, 0, 8, 1):
        return None
    _, lay, base, (eoff, ecode, edelta, *_) = entry
    m = x.shape[0]
    topk_weights = torch.empty((m, TOP_K), dtype=torch.float32, device=x.device)
    topk_ids = torch.empty((m, TOP_K), dtype=torch.int32, device=x.device)
    r = state["routing"]
    out = _PR12.pool12_router_run(x.contiguous(), lay, D_EXPERT, base, eoff, ecode, edelta, router_input.contiguous(),
                                  state["router_t"], state["pr_parts"], state["pr_logits"], state["pr_cnt"],
                                  state["router_bias32"], topk_weights, topk_ids, r.router_output_multiplier,
                                  r.route_scale, r.router_score_division_eps, state["pr_cnt"] if state["m8"] is None
                                  else state["m8"]["sync"], int(fids))
    return out, topk_weights, topk_ids


UP12_SRC = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
PDL_FNS
namespace {
namespace up12 {
__device__ __forceinline__ uint64_t evict_first_policy() {
uint64_t p;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
return p;
}
__device__ __forceinline__ void cp16_hint(uint32_t dst, const void* src, uint64_t pol) {
asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "l"(pol) : "memory");
}
__device__ __forceinline__ void cp16_zfill(uint32_t dst, const void* src, int bytes) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wait_group() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint4 lds128(uint32_t a) {
uint4 r;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
return r;
}
__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
uint32_t d;
asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
return d;
}
__device__ __forceinline__ uint32_t hi_lo(uint32_t n, uint32_t base4) {
return ((n << 4) & 0x80808080u) | ((n & 0x07070707u) + base4);
}
__device__ __forceinline__ uint32_t hi_hi(uint32_t n, uint32_t base4) {
return (n & 0x80808080u) | (((n >> 4) & 0x07070707u) + base4);
}
template <int TB, int NT, int NS, int W, int LDO>
__global__ void __launch_bounds__(W * 32)
unpool_b(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
int m, int N, int K, int upw, uint32_t base4, const int* __restrict__ eoff,
const int* __restrict__ ecode, const float* __restrict__ edelta, float* __restrict__ ws,
unsigned* __restrict__ cnt) {
constexpr int TG = TB / 8, E = NT * 16 * TB;
constexpr int WB = NT * 96 * 16, XB = TB * 128, SB = WB + XB;
extern __shared__ __align__(128) unsigned char smem[];
__shared__ unsigned prev;
const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
const int ng = blockIdx.y, tb = blockIdx.z;
const int GW = gridDim.x * gridDim.y * W, gw = (ng * gridDim.x + blockIdx.x) * W + warp;
const int k0 = (blockIdx.x * W + warp) * upw * 64;
const uint64_t pol = evict_first_policy();
const uint32_t ring = (uint32_t)__cvta_generic_to_shared(smem) + warp * NS * SB;
const uint4* wsrc = wp + (size_t)gw * NT * 96 + lane;
const size_t wstep = (size_t)GW * NT * 96;
auto issue_w = [&](int i) {
const uint32_t st = ring + (i % NS) * SB;
const uint4* src = wsrc + (size_t)i * wstep;
#pragma unroll
for (int q = 0; q < NT * 3; ++q) cp16_hint(st + (q * 32 + lane) * 16, src + q * 32, pol);
};
auto issue_x = [&](int i) {
const uint32_t st = ring + (i % NS) * SB;
#pragma unroll
for (int q = 0; q < TB / 4; ++q) {
const int idx = q * 32 + lane, r = idx / 8, c = idx % 8, tok = tb * TB + r;
const bool ok = tok < m;
const __nv_bfloat16* xs = x + (ok ? (size_t)tok * K + k0 + i * 64 + c * 8 : 0);
cp16_zfill(st + WB + r * 128 + ((c ^ ((r & 1) << 2)) * 16), xs, ok ? 16 : 0);
}
};
auto issue = [&](int i) { issue_w(i); issue_x(i); };
float acc[NT][TG][4] = {};
#pragma unroll
for (int s = 0; s < NS - 1; ++s) {
if (s < upw) issue_w(s);
commit();
}
pdl_wait();
pdl_trigger();
for (int i = (blockIdx.y * W * 32) + threadIdx.x; i < m * ((LDO - N) / 8); i += gridDim.y * W * 32) {
const int tt = i / ((LDO - N) / 8), c = N + (i % ((LDO - N) / 8)) * 8;
*reinterpret_cast<uint4*>(out + (size_t)tt * LDO + c) = make_uint4(0u, 0u, 0u, 0u);
}
#pragma unroll
for (int s = 0; s < NS - 1; ++s) {
if (s < upw) issue_x(s);
commit();
}
for (int i = 0; i < upw; ++i) {
wait_group<NS - 2>();
__syncwarp();
const uint32_t st = ring + (i % NS) * SB;
uint4 xr[2][TG];
#pragma unroll
for (int kb = 0; kb < 2; ++kb)
#pragma unroll
for (int j = 0; j < TG; ++j) {
const int r = j * 8 + g, c = kb * 4 + t;
xr[kb][j] = lds128(st + WB + r * 128 + ((c ^ ((r & 1) << 2)) * 16));
}
#pragma unroll
for (int nt = 0; nt < NT; ++nt) {
const uint4 lb0 = lds128(st + ((nt * 3 + 0) * 32 + lane) * 16);
const uint4 lb1 = lds128(st + ((nt * 3 + 1) * 32 + lane) * 16);
const uint4 nb = lds128(st + ((nt * 3 + 2) * 32 + lane) * 16);
const uint32_t nw[4] = {nb.x, nb.y, nb.z, nb.w};
#pragma unroll
for (int kb = 0; kb < 2; ++kb) {
const uint4 lb = kb ? lb1 : lb0;
const uint32_t lw[4] = {lb.x, lb.y, lb.z, lb.w};
#pragma unroll
for (int jj = 0; jj < 2; ++jj) {
const int q0 = kb * 4 + 2 * jj;
const uint32_t h0 = hi_lo(nw[q0 / 2], base4), h1 = hi_hi(nw[q0 / 2], base4);
const uint32_t a0 = prmt(lw[2 * jj], h0, 0x5140), a1 = prmt(lw[2 * jj], h0, 0x7362);
const uint32_t a2 = prmt(lw[2 * jj + 1], h1, 0x5140), a3 = prmt(lw[2 * jj + 1], h1, 0x7362);
#pragma unroll
for (int j = 0; j < TG; ++j) {
const uint4& xv = xr[kb][j];
mma(acc[nt][j], a0, a1, a2, a3, jj ? xv.z : xv.x, jj ? xv.w : xv.y);
}
}
}
}
__syncwarp();
if (i + NS - 1 < upw) issue(i + NS - 1);
commit();
}
wait_group<0>();
__syncthreads();
float* red = reinterpret_cast<float*>(smem);
#pragma unroll
for (int nt = 0; nt < NT; ++nt)
#pragma unroll
for (int j = 0; j < TG; ++j) {
float* r = red + warp * E + (nt * 16 + g) * TB + j * 8 + 2 * t;
r[0] = acc[nt][j][0];
r[1] = acc[nt][j][1];
r[8 * TB] = acc[nt][j][2];
r[8 * TB + 1] = acc[nt][j][3];
}
__syncthreads();
{
const int key = ng * gridDim.x + blockIdx.x, e0 = eoff[key], e1 = eoff[key + 1];
for (int idx = e0 * TB + threadIdx.x; idx < e1 * TB; idx += blockDim.x) {
const int e = idx / TB, tl = idx % TB, tok = tb * TB + tl;
if (tok < m) {
const int c = ecode[e];
atomicAdd(&red[(c & 127) * TB + tl], edelta[e] * __bfloat162float(x[(size_t)tok * K + (c >> 7)]));
}
}
}
__syncthreads();
const int n0 = ng * NT * 16;
if (gridDim.x == 1) {
for (int e = threadIdx.x; e < E; e += blockDim.x) {
float s = 0.f;
#pragma unroll
for (int q = 0; q < W; ++q) s += red[q * E + e];
const int tok = tb * TB + e % TB;
if (tok < m) out[(size_t)tok * LDO + n0 + e / TB] = __float2bfloat16(s);
}
return;
}
}
}
}
void unpool12_run(torch::Tensor wp, int64_t base, torch::Tensor eoff, torch::Tensor ecode, torch::Tensor edelta,
torch::Tensor x, torch::Tensor out) {
constexpr int TB = 8, NT = 1, NS = 4, W = 8, N = 1024, K = 4096, LDO = 8192;
const int m = x.size(0);
TORCH_CHECK(m >= 1 && m <= TB && x.is_contiguous() && x.size(1) == K && out.size(1) == LDO && out.size(0) == m);
constexpr int SB = NT * 96 * 16 + TB * 128, RING = W * NS * SB, RED = W * NT * 16 * TB * 4;
constexpr int SMEM = RING > RED ? RING : RED;
static bool init = false;
if (!init) {
cudaFuncSetAttribute(up12::unpool_b<TB, NT, NS, W, LDO>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
init = true;
}
launch_pdl(up12::unpool_b<TB, NT, NS, W, LDO>, dim3(1, N / (16 * NT), 1), dim3(W * 32), SMEM,
at::cuda::getCurrentCUDAStream(), reinterpret_cast<const uint4*>(wp.data_ptr()), (const __nv_bfloat16*)x.data_ptr(),
(__nv_bfloat16*)out.data_ptr(), m, N, K, K / 64 / W, (uint32_t)base * 0x01010101u, eoff.data_ptr<int>(),
ecode.data_ptr<int>(), edelta.data_ptr<float>(), (float*)nullptr, (unsigned*)nullptr);
}
"""
UP12_CPP = ("void unpool12_run(torch::Tensor wp, int64_t base, torch::Tensor eoff, torch::Tensor ecode, "
            "torch::Tensor edelta, torch::Tensor x, torch::Tensor out);")
_UP12 = load_inline("okc_s102_up12_v4", UP12_CPP, cuda_sources=UP12_SRC.replace("PDL_FNS", _PDL_FNS),
                    functions=["unpool12_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                    verbose=False)
UP12_MIN_TOKENS = 9


def _up12_bank(weights):
    """The slice's 12-bit stream (d12b layout, NT 1, 8 warps, nkc 1) and its escape table, or None."""
    pack = _pack12(weights["unpooler"][:UNPOOL_SLICE].contiguous())
    if pack is None:
        return None
    parts, base, er, ek, delta = pack
    return (_d12_layout(parts, "b", 1, 8, 1), base,
            _esc_table(UNPOOL_SLICE, D_EXPERT, er, ek, delta, 16, 1, 7))


PROJ_SRC = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
PDL_FNS
constexpr int K = 8192, N = 256, KB = K / 32, WARPS = 8, KPW = 2, NKC = KB / (WARPS * KPW);
__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
uint4 r;
asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
: "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
return r;
}
__device__ __forceinline__ void mma(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
template <int TB>
__global__ void __launch_bounds__(256)
router_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, float* __restrict__ out, int m,
float* __restrict__ ws, unsigned* __restrict__ cnt) {
constexpr int TG = TB / 8;
__shared__ float red[WARPS][16 * TB];
__shared__ unsigned prev;
const int kc = blockIdx.x, nt = blockIdx.y, tb = blockIdx.z;
const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
const int kb0 = kc * (WARPS * KPW) + warp * KPW;
uint4 w[KPW][4];
#pragma unroll
for (int i = 0; i < KPW; ++i) {
const uint4* p = wp + ((size_t)(nt * KB + kb0 + i) * 32 + lane) * 4;
#pragma unroll
for (int q = 0; q < 4; ++q) w[i][q] = ldg_stream(p + q);
}
pdl_wait();
pdl_trigger();
uint4 xr[KPW][TG];
#pragma unroll
for (int i = 0; i < KPW; ++i)
#pragma unroll
for (int j = 0; j < TG; ++j) {
const int tok = tb * TB + j * 8 + g;
xr[i][j] = tok < m ? *reinterpret_cast<const uint4*>(x + (size_t)tok * K + (kb0 + i) * 32 + 8 * t)
: make_uint4(0, 0, 0, 0);
}
float acc[TG][4] = {};
#pragma unroll
for (int i = 0; i < KPW; ++i)
#pragma unroll
for (int j = 0; j < TG; ++j) {
mma(acc[j], w[i][0], xr[i][j].x, xr[i][j].y);
mma(acc[j], w[i][1], xr[i][j].z, xr[i][j].w);
mma(acc[j], w[i][2], xr[i][j].x, xr[i][j].y);
mma(acc[j], w[i][3], xr[i][j].z, xr[i][j].w);
}
#pragma unroll
for (int j = 0; j < TG; ++j) {
red[warp][g * TB + j * 8 + 2 * t] = acc[j][0];
red[warp][g * TB + j * 8 + 2 * t + 1] = acc[j][1];
red[warp][(g + 8) * TB + j * 8 + 2 * t] = acc[j][2];
red[warp][(g + 8) * TB + j * 8 + 2 * t + 1] = acc[j][3];
}
__syncthreads();
float* tile = ws + (size_t)(tb * 16 + nt) * 16 * TB;
for (int e = threadIdx.x; e < 16 * TB; e += blockDim.x) {
float s = 0.f;
#pragma unroll
for (int q = 0; q < WARPS; ++q) s += red[q][e];
atomicAdd(tile + e, s);
}
__syncthreads();
if (threadIdx.x == 0)
asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], 1;" : "=r"(prev) : "l"(cnt + tb * 16 + nt) : "memory");
__syncthreads();
if (prev != NKC - 1) return;
for (int e = threadIdx.x; e < 16 * TB; e += blockDim.x) {
const float s = __ldcg(tile + e);
__stcg(tile + e, 0.f);
const int n = e / TB, tok = tb * TB + e % TB;
if (tok < m) out[(size_t)tok * N + nt * 16 + n] = s;
}
if (threadIdx.x == 0) cnt[tb * 16 + nt] = 0;
}
template <int TB, int U>
__global__ void __launch_bounds__(256)
dense_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
int m, int N, int K, int kpw, float* __restrict__ ws, unsigned* __restrict__ cnt) {
constexpr int TG = TB / 8, E = 16 * TB;
__shared__ float red[WARPS][E];
__shared__ unsigned prev;
const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
const int nt = blockIdx.y, tb = blockIdx.z, kblocks = K / 32;
const int kb0 = (blockIdx.x * WARPS + warp) * kpw;
const uint4* wbase = wp + ((size_t)nt * kblocks + kb0) * 64 + lane * 2;
const __nv_bfloat16* xbase = x + (size_t)(tb * TB + g) * K + kb0 * 32 + 8 * t;
bool tv[TG];
#pragma unroll
for (int j = 0; j < TG; ++j) tv[j] = tb * TB + j * 8 + g < m;
uint4 w[2][U][2], xr[2][U][TG];
auto load_w = [&](int buf, int i) {
#pragma unroll
for (int u = 0; u < U; ++u) {
w[buf][u][0] = ldg_stream(wbase + (size_t)(i + u) * 64);
w[buf][u][1] = ldg_stream(wbase + (size_t)(i + u) * 64 + 1);
}
};
auto load_x = [&](int buf, int i) {
#pragma unroll
for (int u = 0; u < U; ++u)
#pragma unroll
for (int j = 0; j < TG; ++j)
xr[buf][u][j] = tv[j] ? __ldg(reinterpret_cast<const uint4*>(xbase + (size_t)j * 8 * K + (i + u) * 32))
: make_uint4(0, 0, 0, 0);
};
auto load = [&](int buf, int i) { load_w(buf, i); load_x(buf, i); };
float acc[TG][4] = {};
auto compute = [&](int buf) {
#pragma unroll
for (int u = 0; u < U; ++u)
#pragma unroll
for (int j = 0; j < TG; ++j) {
mma(acc[j], w[buf][u][0], xr[buf][u][j].x, xr[buf][u][j].y);
mma(acc[j], w[buf][u][1], xr[buf][u][j].z, xr[buf][u][j].w);
}
};
load_w(0, 0);
pdl_wait();
pdl_trigger();
load_x(0, 0);
int i = 0;
for (; i + 2 * U <= kpw; i += 2 * U) {
load(1, i + U);
compute(0);
if (i + 2 * U < kpw) load(0, i + 2 * U);
compute(1);
}
if (i < kpw) compute(0);
#pragma unroll
for (int j = 0; j < TG; ++j) {
red[warp][g * TB + j * 8 + 2 * t] = acc[j][0];
red[warp][g * TB + j * 8 + 2 * t + 1] = acc[j][1];
red[warp][(g + 8) * TB + j * 8 + 2 * t] = acc[j][2];
red[warp][(g + 8) * TB + j * 8 + 2 * t + 1] = acc[j][3];
}
__syncthreads();
if (gridDim.x == 1) {
for (int e = threadIdx.x; e < E; e += blockDim.x) {
float s = 0.f;
#pragma unroll
for (int q = 0; q < WARPS; ++q) s += red[q][e];
const int tok = tb * TB + e % TB;
if (tok < m) out[(size_t)tok * N + nt * 16 + e / TB] = __float2bfloat16(s);
}
return;
}
float* tile = ws + (size_t)(tb * gridDim.y + nt) * E;
for (int e = threadIdx.x; e < E; e += blockDim.x) {
float s = 0.f;
#pragma unroll
for (int q = 0; q < WARPS; ++q) s += red[q][e];
atomicAdd(tile + e, s);
}
__syncthreads();
unsigned* c = cnt + tb * gridDim.y + nt;
if (threadIdx.x == 0) asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], 1;" : "=r"(prev) : "l"(c) : "memory");
__syncthreads();
if (prev != gridDim.x - 1) return;
for (int e = threadIdx.x; e < E; e += blockDim.x) {
const float s = __ldcg(tile + e);
__stcg(tile + e, 0.f);
const int tok = tb * TB + e % TB;
if (tok < m) out[(size_t)tok * N + nt * 16 + e / TB] = __float2bfloat16(s);
}
if (threadIdx.x == 0) *c = 0;
}
template <int TB, int U>
void dense_launch(const uint4* w, const __nv_bfloat16* x, __nv_bfloat16* o, int m, int n, int k, int nkc,
float* ws, unsigned* cnt, cudaStream_t s) {
const int kpw = k / 32 / (nkc * WARPS);
TORCH_CHECK(kpw % U == 0);
launch_pdl(dense_kernel<TB, U>, dim3(nkc, n / 16, (m + TB - 1) / TB), dim3(256), 0, s, w, x, o, m, n, k, kpw, ws, cnt);
}
torch::Tensor dense_mm(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t nkc, torch::Tensor ws, torch::Tensor cnt) {
const int m = x.size(0), k = x.size(1);
TORCH_CHECK(x.is_contiguous() && m <= 32 && n % 16 == 0 && k % 256 == 0);
TORCH_CHECK(nkc == 1 || ((m + 7) / 8 * 8) * n <= ws.numel());
auto out = torch::empty({m, n}, x.options());
auto s = at::cuda::getCurrentCUDAStream();
const auto* w = reinterpret_cast<const uint4*>(wp.data_ptr());
const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
auto* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
float* wsp = ws.data_ptr<float>();
auto* c = reinterpret_cast<unsigned*>(cnt.data_ptr<int>());
const int kpw = k / 32 / (nkc * WARPS);
if (m <= 4 && kpw >= 32 && kpw % 4 == 0) dense_launch<8, 4>(w, xp, o, m, n, k, nkc, wsp, c, s);
else if (m <= 8 && kpw % 2 == 0) dense_launch<8, 2>(w, xp, o, m, n, k, nkc, wsp, c, s);
else if (m <= 8) dense_launch<8, 1>(w, xp, o, m, n, k, nkc, wsp, c, s);
else if (m <= 16) dense_launch<16, 1>(w, xp, o, m, n, k, nkc, wsp, c, s);
else dense_launch<32, 1>(w, xp, o, m, n, k, nkc, wsp, c, s);
return out;
}
torch::Tensor router_mm(torch::Tensor x, torch::Tensor wp, torch::Tensor ws, torch::Tensor cnt) {
const int m = x.size(0);
TORCH_CHECK(x.is_contiguous() && x.size(1) == K && m <= 32);
auto out = torch::empty({m, N}, x.options().dtype(torch::kFloat32));
auto stream = at::cuda::getCurrentCUDAStream();
const auto* w = reinterpret_cast<const uint4*>(wp.data_ptr());
const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
auto* c = reinterpret_cast<unsigned*>(cnt.data_ptr<int>());
const dim3 grid(NKC, 16, 1);
auto k = m <= 8 ? router_kernel<8> : m <= 16 ? router_kernel<16> : router_kernel<32>;
launch_pdl(k, grid, dim3(256), 0, stream, w, xp, out.data_ptr<float>(), m, ws.data_ptr<float>(), c);
return out;
}
"""

_proj_mod = None


def _proj_ext():
    global _proj_mod
    if _proj_mod is None:
        _proj_mod = load_inline(
            "okc_bf16_proj_v3pdl",
            "torch::Tensor router_mm(torch::Tensor x, torch::Tensor wp, torch::Tensor ws, torch::Tensor cnt);\n"
            "torch::Tensor dense_mm(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t nkc, torch::Tensor ws, "
            "torch::Tensor cnt);",
            cuda_sources=PROJ_SRC.replace("PDL_FNS", _PDL_FNS), functions=["router_mm", "dense_mm"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
    return _proj_mod


_proj_ext()
ROUTER_MAX_M = 32
ROUTER12_MAX_M = 16
DENSE_MAX_M = 32


def _frag(a):
    """[N, K] -> mma.m16n8k16 A-fragment order (see PROJ_SRC), a permutation of the same values:
    [nt, row half, g, kb, t, j, k pair, h] -> [nt, kb, g, t, j, k pair, row half, h]."""
    n, k = a.shape
    return a.view(n // 16, 2, 8, k // 32, 4, 2, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)


def _pack_router(hi, lo):
    return torch.stack([_frag(hi), _frag(lo)], 4).contiguous()


R12_SRC = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
PDL_FNS
namespace {
constexpr int K = 8192, N = 256, KB = K / 32, WARPS = 8, KPW = 2, NKC = KB / (WARPS * KPW);
__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
uint4 r;
asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
: "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
return r;
}
__device__ __forceinline__ void mma(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
uint32_t r;
asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
return r;
}
__device__ __forceinline__ uint32_t hb_hi(uint32_t n, bool hn, uint32_t base4) {
return hn ? (n & 0x80808080u) | (((n >> 4) & 0x07070707u) + base4) : ((n << 4) & 0x80808080u) | ((n & 0x07070707u) + base4);
}
__device__ __forceinline__ uint32_t hb_lo(uint32_t n, bool hn, uint32_t hh) {
const uint32_t s = hn ? n & 0x80808080u : (n << 4) & 0x80808080u, o = hn ? (n >> 4) & 0x07070707u : n & 0x07070707u;
return s | ((hh & 0x7F7F7F7Fu) - 0x04040404u - o);
}
__device__ __forceinline__ void decode(const uint4* w, uint4* a, uint32_t base4) {
const uint32_t lh[4] = {w[0].x, w[0].y, w[0].z, w[0].w}, ll[4] = {w[1].x, w[1].y, w[1].z, w[1].w};
const uint32_t nb[4] = {w[2].x, w[2].y, w[2].z, w[2].w};
uint32_t r[16];
#pragma unroll
for (int q = 0; q < 4; ++q) {
const uint32_t hh = hb_hi(nb[q / 2], q & 1, base4), hl = hb_lo(nb[2 + q / 2], q & 1, hh);
r[2 * q] = prmt(lh[q], hh, 0x5140);
r[2 * q + 1] = prmt(lh[q], hh, 0x7362);
r[8 + 2 * q] = prmt(ll[q], hl, 0x5140);
r[8 + 2 * q + 1] = prmt(ll[q], hl, 0x7362);
}
#pragma unroll
for (int q = 0; q < 4; ++q) a[q] = make_uint4(r[4 * q], r[4 * q + 1], r[4 * q + 2], r[4 * q + 3]);
}
template <int TB>
__global__ void __launch_bounds__(256)
router12_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, float* __restrict__ out, int m,
uint32_t base4, const int* __restrict__ eoff, const int* __restrict__ ecode,
const float* __restrict__ edelta, float* __restrict__ ws, unsigned* __restrict__ cnt) {
constexpr int TG = TB / 8;
__shared__ float red[WARPS][16 * TB];
__shared__ unsigned prev;
const int kc = blockIdx.x, nt = blockIdx.y, tb = blockIdx.z;
const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
const int kb0 = kc * (WARPS * KPW) + warp * KPW;
uint4 w[KPW][3];
#pragma unroll
for (int i = 0; i < KPW; ++i) {
const uint4* p = wp + ((size_t)(nt * KB + kb0 + i) * 32 + lane) * 3;
#pragma unroll
for (int q = 0; q < 3; ++q) w[i][q] = ldg_stream(p + q);
}
pdl_wait();
pdl_trigger();
uint4 xr[KPW][TG];
#pragma unroll
for (int i = 0; i < KPW; ++i)
#pragma unroll
for (int j = 0; j < TG; ++j) {
const int tok = tb * TB + j * 8 + g;
xr[i][j] = tok < m ? *reinterpret_cast<const uint4*>(x + (size_t)tok * K + (kb0 + i) * 32 + 8 * t)
: make_uint4(0, 0, 0, 0);
}
float acc[TG][4] = {};
#pragma unroll
for (int i = 0; i < KPW; ++i) {
uint4 a[4];
decode(w[i], a, base4);
#pragma unroll
for (int j = 0; j < TG; ++j) {
mma(acc[j], a[0], xr[i][j].x, xr[i][j].y);
mma(acc[j], a[1], xr[i][j].z, xr[i][j].w);
mma(acc[j], a[2], xr[i][j].x, xr[i][j].y);
mma(acc[j], a[3], xr[i][j].z, xr[i][j].w);
}
}
#pragma unroll
for (int j = 0; j < TG; ++j) {
red[warp][g * TB + j * 8 + 2 * t] = acc[j][0];
red[warp][g * TB + j * 8 + 2 * t + 1] = acc[j][1];
red[warp][(g + 8) * TB + j * 8 + 2 * t] = acc[j][2];
red[warp][(g + 8) * TB + j * 8 + 2 * t + 1] = acc[j][3];
}
__syncthreads();
{
const int cta = nt * NKC + kc, e0 = eoff[cta] * TB, e1 = eoff[cta + 1] * TB;
for (int idx = e0 + threadIdx.x; idx < e1; idx += blockDim.x) {
const int e = idx / TB, tl = idx % TB, tok = tb * TB + tl;
if (tok < m) {
const int c = ecode[e];
atomicAdd(&red[0][(c & 15) * TB + tl], edelta[e] * __bfloat162float(x[(size_t)tok * K + (c >> 4)]));
}
}
}
__syncthreads();
float* tile = ws + (size_t)(tb * 16 + nt) * 16 * TB;
for (int e = threadIdx.x; e < 16 * TB; e += blockDim.x) {
float s = 0.f;
#pragma unroll
for (int q = 0; q < WARPS; ++q) s += red[q][e];
atomicAdd(tile + e, s);
}
__syncthreads();
if (threadIdx.x == 0)
asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], 1;" : "=r"(prev) : "l"(cnt + tb * 16 + nt) : "memory");
__syncthreads();
if (prev != NKC - 1) return;
for (int e = threadIdx.x; e < 16 * TB; e += blockDim.x) {
const float s = __ldcg(tile + e);
__stcg(tile + e, 0.f);
const int n = e / TB, tok = tb * TB + e % TB;
if (tok < m) out[(size_t)tok * N + nt * 16 + n] = s;
}
if (threadIdx.x == 0) cnt[tb * 16 + nt] = 0;
}
}
torch::Tensor router12_mm(torch::Tensor x, torch::Tensor wp, int64_t base, torch::Tensor eoff, torch::Tensor ecode,
torch::Tensor edelta, torch::Tensor ws, torch::Tensor cnt) {
const int m = x.size(0);
TORCH_CHECK(x.is_contiguous() && x.size(1) == K && m <= 32);
auto out = torch::empty({m, N}, x.options().dtype(torch::kFloat32));
auto stream = at::cuda::getCurrentCUDAStream();
const auto* w = reinterpret_cast<const uint4*>(wp.data_ptr());
const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
auto* c = reinterpret_cast<unsigned*>(cnt.data_ptr<int>());
const uint32_t base4 = (uint32_t)base * 0x01010101u;
const dim3 grid(NKC, 16, 1);
auto k = m <= 8 ? router12_kernel<8> : m <= 16 ? router12_kernel<16> : router12_kernel<32>;
launch_pdl(k, grid, dim3(256), 0, stream, w, xp, out.data_ptr<float>(), m, base4, eoff.data_ptr<int>(),
ecode.data_ptr<int>(), edelta.data_ptr<float>(), ws.data_ptr<float>(), c);
return out;
}
"""

_r12_mod = None


def _r12_ext():
    global _r12_mod
    if _r12_mod is None:
        _r12_mod = load_inline(
            "okc_router12_v1",
            "torch::Tensor router12_mm(torch::Tensor x, torch::Tensor wp, int64_t base, torch::Tensor eoff, "
            "torch::Tensor ecode, torch::Tensor edelta, torch::Tensor ws, torch::Tensor cnt);",
            cuda_sources=R12_SRC.replace("PDL_FNS", _PDL_FNS), functions=["router12_mm"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
    return _r12_mod


_r12_ext()


def _pack_router12(hi, lo):
    """router_frag's values in R12_SRC's 24-bit code -> (packed uint8 [16, 256, 32, 48], base, eoff, ecode, edelta),
    or None if an escape's delta isn't exact in FP32 (then the 9..16-token router reads router_frag)."""
    f = _pack_router(hi, lo).view(16, 256, 32, 2, 16).view(torch.int16).int() & 0xFFFF
    hib, lob = f[..., 0, :], f[..., 1, :]
    n_idx = _frag(torch.arange(256, device=hi.device)[:, None].expand(256, 8192).contiguous()).reshape(16, 256, 32, 16)
    k_idx = _frag(torch.arange(8192, device=hi.device)[None, :].expand(256, 8192).contiguous()).reshape(16, 256, 32, 16)
    hb7 = (hib >> 8) & 0x7F
    cnts = torch.bincount(hb7.flatten(), minlength=128)
    base = int(max(range(0, 121), key=lambda b: int(cnts[b:b + 8].sum())))
    c3 = hb7 - base
    hi_ok = (c3 >= 0) & (c3 <= 7)
    c3 = torch.where(hi_ok, c3, torch.zeros_like(c3))
    hs, ls = (hib >> 15) & 1, (lob >> 15) & 1
    hdec_hb = (hs << 7) | (base + c3)
    hdec = (hdec_hb << 8) | (hib & 0xFF)
    off = (base + c3) - 4 - ((lob >> 8) & 0x7F)
    lo_ok = (off >= 0) & (off <= 7)
    off = torch.where(lo_ok, off, torch.zeros_like(off))
    ldec = (((ls << 7) | ((base + c3) - 4 - off)) << 8) | (lob & 0xFF)
    cs_hi, cs_lo = (hs << 3) | c3, (ls << 3) | off

    def bf(v):
        return v.to(torch.int16).view(torch.bfloat16).double()
    ent = []
    for tv, dv in ((bf(hib), bf(hdec)), (bf(lob), bf(ldec))):
        d = tv - dv
        sel = d != 0
        dd = d[sel]
        n_s, k_s, d_s = n_idx[sel], k_idx[sel], dd.float()
        bad = d_s.double() + dv[sel] != tv[sel]
        if bool(bad.any()):
            d_s[bad] = (-dv[sel][bad]).float()
            n_s, k_s = torch.cat([n_s, n_s[bad]]), torch.cat([k_s, k_s[bad]])
            d_s = torch.cat([d_s, tv[sel][bad].float()])
        ent.append((n_s, k_s, d_s, int(sel.sum())))
    n_e = torch.cat([e[0] for e in ent]); k_e = torch.cat([e[1] for e in ent]); d_e = torch.cat([e[2] for e in ent])
    cta = (n_e // 16) * 16 + k_e // 512
    order = torch.argsort(cta * 8192 + k_e)
    cta, n_e, k_e, d_e = cta[order], n_e[order], k_e[order], d_e[order]
    eoff = torch.zeros(257, dtype=torch.int32, device=hi.device)
    eoff[1:] = torch.cumsum(torch.bincount(cta, minlength=256), 0).int()
    ecode = ((k_e << 4) | (n_e % 16)).int().contiguous()
    lb_hi, lb_lo = (hib & 0xFF), (lob & 0xFF)

    def nib(c):
        c = c.view(16, 256, 32, 4, 4)
        return torch.cat([c[..., 0, :] | (c[..., 1, :] << 4), c[..., 2, :] | (c[..., 3, :] << 4)], -1)
    packed = torch.cat([lb_hi, lb_lo, nib(cs_hi), nib(cs_lo)], -1).to(torch.uint8).contiguous()
    rec = torch.zeros(2, 256, 8192, dtype=torch.float64, device=hi.device)
    rec[0].index_put_((n_idx.flatten(), k_idx.flatten()), bf(hdec).flatten())
    rec[1].index_put_((n_idx.flatten(), k_idx.flatten()), bf(ldec).flatten())
    for h, (ne, ke, de, n0) in enumerate(ent):
        rec[h].index_put_((ne[:n0], ke[:n0]), de[:n0].double(), accumulate=True)
        rec[h].index_put_((ne[n0:], ke[n0:]), de[n0:].double(), accumulate=True)
    if not (torch.equal(rec[0], hi.double()) and torch.equal(rec[1], lo.double())):
        return None
    return packed, base, eoff, ecode, d_e.contiguous()

def _pack_rt(r12):
    """_pack_router12's code re-laid for the router units of d12b<., 2, ., 8, RT> (DEEP-27): CTA c (pooler n-tile pair c) owns
    router n-tile c % 16 and, for warp w, k = w * 1024 + (c // 16) * 128 + [0, 128): two units of 64 k per warp, each one
    stage of 2 x [part][lane] uint4 (the 32-k blocks' hi low bytes, lo low bytes, nibbles). Returns (units uint8
    [2048 * 3072], base, recode int32 [rpl, 32], redelta float32 [rpl, 32]): the routing CTAs' escape list. Lane l of a
    routing warp owns experts v * 128 + 4l + j (slot s = 4v + j), so row i of the table is its i-th escape, code
    k << 3 | s (-1 pad, delta 0), sorted by (v, k); rpl is the longest lane's count rounded up to a multiple of 4."""
    packed, base, eoff, ecode, edelta = r12
    dev = packed.device
    c = torch.arange(128, device=dev)
    w = torch.arange(8, device=dev)
    u = torch.arange(2, device=dev)
    s = torch.arange(2, device=dev)
    nt = c % 16
    kb = (w[None, :, None, None] * 32 + (c // 16)[:, None, None, None] * 4 + u[None, None, :, None] * 2
          + s[None, None, None, :])
    p = packed.view(16, 256, 32, 3, 16)
    g = p[nt[:, None, None, None], kb]
    units = g.permute(0, 1, 2, 3, 5, 4, 6).contiguous().view(-1)
    old_cta = torch.repeat_interleave(torch.arange(256, device=dev), (eoff[1:] - eoff[:-1]).long())
    k_e = (ecode >> 4).long()
    n_e = (old_cta // 16) * 16 + (ecode & 15).long()
    lane = (n_e // 4) % 32
    slot = (n_e // 128) * 4 + n_e % 4
    order = torch.argsort(((lane * 2 + n_e // 128) * 8192 + k_e) * 4 + n_e % 4, stable=True)
    lane, slot, k_e, d_e = lane[order], slot[order], k_e[order], edelta[order]
    cnt = torch.bincount(lane, minlength=32)
    rpl = max(4, (int(cnt.max()) + 3) // 4 * 4)
    row = torch.arange(lane.numel(), device=dev) - (torch.cumsum(cnt, 0) - cnt)[lane]
    rc = torch.full((rpl, 32), -1, dtype=torch.int32, device=dev)
    rd = torch.zeros((rpl, 32), dtype=torch.float32, device=dev)
    rc[row, lane], rd[row, lane] = ((k_e << 3) | slot).int(), d_e
    return units, base, rc.contiguous(), rd.contiguous()


D12_SRC = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
PDL_FNS
namespace {
namespace d12 {
constexpr int WARPS = 8;
constexpr bool A_STO = true;
constexpr int GU = 2;
constexpr int GU_T8 = 0;
constexpr bool PAD_WARP = true;
__device__ __forceinline__ void cp4(void* dst, const void* src) {
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_all;" ::: "memory"); }
__device__ __forceinline__ uint64_t evict_first_policy() {
uint64_t p;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
return p;
}
__device__ __forceinline__ uint4 ldg_w_pre(const uint4* ptr, uint64_t pol) {
uint4 r;
asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
: "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr), "l"(pol));
return r;
}
__device__ __forceinline__ uint4 ldg_w(const uint4* ptr, uint64_t pol) {
uint4 r;
asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
: "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr), "l"(pol));
return r;
}
__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
uint32_t d;
asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
return d;
}
__device__ __forceinline__ uint32_t hi_lo(uint32_t n, uint32_t base4) {
return ((n << 4) & 0x80808080u) | ((n & 0x07070707u) + base4);
}
__device__ __forceinline__ uint32_t hi_hi(uint32_t n, uint32_t base4) {
return (n & 0x80808080u) | (((n >> 4) & 0x07070707u) + base4);
}
template <int TB, int SHIFT, int MASK>
struct Esc {
static constexpr int EQ = 4;
int b0, b1, a[EQ], xi[EQ];
float d[EQ];
__nv_bfloat16 xv[EQ];
template <int RS, int TS>
__device__ __forceinline__ void load(const int* __restrict__ eoff, const int* __restrict__ ecode,
const float* __restrict__ edelta, int key, int tb, int m, int K) {
b0 = eoff[key] * TB;
b1 = eoff[key + 1] * TB;
#pragma unroll
for (int q = 0; q < EQ; ++q) {
const int idx = b0 + q * (int)blockDim.x + (int)threadIdx.x, tl = idx % TB;
a[q] = -1;
d[q] = 0.f;
xi[q] = 0;
if (idx < b1 && tb * TB + tl < m) {
const int c = __ldg(ecode + idx / TB);
d[q] = __ldg(edelta + idx / TB);
a[q] = (c & MASK) * RS + tl * TS;
xi[q] = (tb * TB + tl) * K + (c >> SHIFT);
}
}
}
__device__ __forceinline__ void load_x(const __nv_bfloat16* __restrict__ x) {
#pragma unroll
for (int q = 0; q < EQ; ++q) xv[q] = a[q] >= 0 ? x[xi[q]] : __float2bfloat16(0.f);
}
__device__ __forceinline__ void add(float* base) const {
#pragma unroll
for (int q = 0; q < EQ; ++q)
if (a[q] >= 0) atomicAdd(base + a[q], d[q] * __bfloat162float(xv[q]));
}
__device__ __forceinline__ int rest() const { return b0 + EQ * (int)blockDim.x + (int)threadIdx.x; }
};
template <int TB, int SHIFT, int MASK, int NTH>
struct EscN {
static constexpr int EQ = 4;
int b0, b1, a[EQ], xi[EQ];
float d[EQ];
__nv_bfloat16 xv[EQ];
template <int RS, int TS>
__device__ __forceinline__ void load(const int* __restrict__ eoff, const int* __restrict__ ecode,
const float* __restrict__ edelta, int key, int tb, int m, int K) {
b0 = eoff[key] * TB;
b1 = eoff[key + 1] * TB;
#pragma unroll
for (int q = 0; q < EQ; ++q) {
const int idx = b0 + q * NTH + (int)threadIdx.x, tl = idx % TB;
a[q] = -1;
d[q] = 0.f;
xi[q] = 0;
if (idx < b1 && tb * TB + tl < m) {
const int c = __ldg(ecode + idx / TB);
d[q] = __ldg(edelta + idx / TB);
a[q] = (c & MASK) * RS + tl * TS;
xi[q] = (tb * TB + tl) * K + (c >> SHIFT);
}
}
}
__device__ __forceinline__ void load_x(const __nv_bfloat16* __restrict__ x) {
#pragma unroll
for (int q = 0; q < EQ; ++q) xv[q] = a[q] >= 0 ? x[xi[q]] : __float2bfloat16(0.f);
}
__device__ __forceinline__ void add(float* base) const {
#pragma unroll
for (int q = 0; q < EQ; ++q)
if (a[q] >= 0) atomicAdd(base + a[q], d[q] * __bfloat162float(xv[q]));
}
__device__ __forceinline__ int rest() const { return b0 + EQ * NTH + (int)threadIdx.x; }
};
template <int TB, int NT, bool HOIST, bool SSQ = false, bool PAD = false, int TAIL = 0, int LATE = 0, bool GT = false,
int LAY = 0>
__global__ void __launch_bounds__(256, TB == 16 ? (NT == 1 ? 3 : 2) : 0)
dense12_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
int m, int N, int K, int upw, uint32_t base4, const int* __restrict__ eoff,
const int* __restrict__ ecode, const float* __restrict__ edelta, float* __restrict__ ws,
unsigned* __restrict__ cnt, const float* __restrict__ nw, float* __restrict__ ssq,
const int* __restrict__ pcode, const float* __restrict__ pdelta) {
constexpr int TG = TB / 8, E = NT * 16 * TB;
__shared__ float red[WARPS][E];
__shared__ unsigned prev;
const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
static_assert(LATE == 0 || (GT && TAIL == 2 && TB == 8 && NT == 1 && !SSQ && !HOIST), "LATE: the GT gate launch");
const int ng = blockIdx.y + LATE, tb = blockIdx.z, units = K / 64;
const int u0 = (blockIdx.x * WARPS + warp) * upw;
const uint64_t pol = evict_first_policy();
__shared__ float recv[TAIL == 2 ? E : 1];
__shared__ __align__(8) unsigned long long tbar;
const uint32_t tbar_a = (uint32_t)__cvta_generic_to_shared(&tbar);
if constexpr (TAIL == 2) {
if (threadIdx.x == 0 && blockIdx.x == 0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(tbar_a) : "memory");
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(tbar_a), "r"(E * 4) : "memory");
}
asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
}
static_assert(LAY == 0 || LAY == 5, "LAY");
static_assert(LAY == 0 || (NT == 1 && TAIL == 2), "LAY 5: one n-tile per CTA, the nkc 2 cluster instance");
const int lay_c = blockIdx.y * gridDim.x + blockIdx.x, lay_g = gridDim.x * gridDim.y;
const uint4* wbase = LAY == 0 ? wp + ((size_t)(ng * NT) * units + u0) * 96 + lane : wp + lane;
const size_t wstride = (size_t)units * 96;
auto wu = [&](int u, int p) -> size_t {
if constexpr (LAY == 5) return (((size_t)u * lay_g + lay_c) * WARPS + warp) * 96 + p * 32;
else return (size_t)u * 96 + p * 32;
};
const __nv_bfloat16* xbase = x + (size_t)(tb * TB + g) * K + u0 * 64 + 8 * t;
bool tv[TG];
#pragma unroll
for (int j = 0; j < TG; ++j) tv[j] = tb * TB + j * 8 + g < m;
uint4 w[2][NT][3], xr[2][2][TG];
auto load_w = [&](int buf, int u) {
#pragma unroll
for (int i = 0; i < NT; ++i)
#pragma unroll
for (int p = 0; p < 3; ++p) w[buf][i][p] = ldg_w(wbase + i * wstride + wu(u, p), pol);
};
auto load_x = [&](int buf, int u) {
#pragma unroll
for (int kb = 0; kb < 2; ++kb)
#pragma unroll
for (int j = 0; j < TG; ++j)
xr[buf][kb][j] = tv[j] ? __ldg(reinterpret_cast<const uint4*>(xbase + (size_t)j * 8 * K + u * 64 + kb * 32))
: make_uint4(0, 0, 0, 0);
};
auto load = [&](int buf, int u) { load_w(buf, u); load_x(buf, u); };
float acc[NT][TG][4] = {};
auto compute = [&](int buf) {
#pragma unroll
for (int i = 0; i < NT; ++i) {
const uint4 nb = w[buf][i][2];
const uint32_t nw[4] = {nb.x, nb.y, nb.z, nb.w};
#pragma unroll
for (int kb = 0; kb < 2; ++kb) {
const uint4 lb = w[buf][i][kb];
const uint32_t lw[4] = {lb.x, lb.y, lb.z, lb.w};
#pragma unroll
for (int jj = 0; jj < 2; ++jj) {
const int q0 = kb * 4 + 2 * jj;
const uint32_t h0 = hi_lo(nw[q0 / 2], base4), h1 = hi_hi(nw[q0 / 2], base4);
const uint32_t a0 = prmt(lw[2 * jj], h0, 0x5140), a1 = prmt(lw[2 * jj], h0, 0x7362);
const uint32_t a2 = prmt(lw[2 * jj + 1], h1, 0x5140), a3 = prmt(lw[2 * jj + 1], h1, 0x7362);
#pragma unroll
for (int j = 0; j < TG; ++j) {
const uint4& xv = xr[buf][kb][j];
mma(acc[i][j], a0, a1, a2, a3, jj ? xv.z : xv.x, jj ? xv.w : xv.y);
}
}
}
}
};
#pragma unroll
for (int i = 0; i < NT; ++i)
#pragma unroll
for (int p = 0; p < 3; ++p) w[0][i][p] = ldg_w_pre(wbase + i * wstride + wu(0, p), pol);
constexpr bool PADT = TB == 8 || (TB >= 16 && !SSQ);
constexpr int PQ = TB == 8 ? 1 : 2, PI = PADT ? PQ * 256 : 1, PE = PQ * 256 / TB;
static_assert(!PADT || 3 * PI <= WARPS * E, "pad table in red");
__shared__ int s_eo[2];
constexpr bool PW = PAD_WARP && TB == 8;
int* s_pc = PW ? reinterpret_cast<int*>(&red[warp][0]) + lane - (int)threadIdx.x : reinterpret_cast<int*>(&red[0][0]);
float* s_pd = PW ? &red[warp][0] + 32 + lane - (int)threadIdx.x : &red[0][0] + PI;
uint32_t* s_px = PW ? reinterpret_cast<uint32_t*>(&red[warp][0]) + 64 + lane - (int)threadIdx.x
: reinterpret_cast<uint32_t*>(&red[0][0]) + 2 * PI;
int eo0 = 0, eo1 = 0;
constexpr bool pad = PADT && PAD;
constexpr int GU8 = TB == 8 ? GU_T8 : GU;
if (pad) {
const int key = ng * gridDim.x + blockIdx.x;
#pragma unroll
for (int q = 0; q < PQ; ++q) {
const int it = q * 256 + (int)threadIdx.x, e = key * PE + it / TB;
cp4(s_pc + it, pcode + e);
cp4(s_pd + it, pdelta + e);
}
if constexpr (PW) {
eo0 = __ldg(eoff + key);
eo1 = __ldg(eoff + key + 1);
} else if (threadIdx.x < 2) {
cp4(s_eo + threadIdx.x, eoff + key + threadIdx.x);
}
cp_commit();
}
Esc<TB, 6, 63> esc;
if constexpr (HOIST) esc.template load<TB, 1>(eoff, ecode, edelta, ng * gridDim.x + blockIdx.x, tb, m, K);
if constexpr (LATE == 0) pdl_wait();
pdl_trigger();
load_x(0, 0);
if constexpr (HOIST) esc.load_x(x);
auto gather = [&]() {
cp_wait_all();
#pragma unroll
for (int q = 0; q < PQ; ++q) {
const int it = q * 256 + (int)threadIdx.x, c = s_pc[it], tok = tb * TB + it % TB;
if (c >= 0 && tok < m) cp4(s_px + it, x + (size_t)tok * K + ((c >> 6) & ~1));
}
cp_commit();
};
int u = 0;
auto step = [&]() {
load(1, u + 1);
compute(0);
if (u + 2 < upw) load(0, u + 2);
compute(1);
};
if constexpr (pad) {
for (; u + 2 <= upw && u < GU8; u += 2) step();
if (u + 2 <= upw) gather();
}
for (; u + 2 <= upw; u += 2) step();
if (u < upw) compute(0);
if (pad && upw < GU8 + 2) gather();
int pa[PQ];
float pv[PQ];
if (pad) {
cp_wait_all();
#pragma unroll
for (int q = 0; q < PQ; ++q) {
const int it = q * 256 + (int)threadIdx.x, c = s_pc[it];
pa[q] = -1;
pv[q] = 0.f;
if (c >= 0 && tb * TB + it % TB < m) {
const uint32_t v = s_px[it];
pa[q] = (c & 63) * TB + it % TB;
pv[q] = s_pd[it] * __uint_as_float((c >> 6) & 1 ? v & 0xffff0000u : v << 16);
}
}
if constexpr (PW) __syncwarp();
else __syncthreads();
}
#pragma unroll
for (int i = 0; i < NT; ++i)
#pragma unroll
for (int j = 0; j < TG; ++j) {
float* r = red[warp] + (i * 16 + g) * TB + j * 8 + 2 * t;
r[0] = acc[i][j][0];
r[1] = acc[i][j][1];
r[8 * TB] = acc[i][j][2];
r[8 * TB + 1] = acc[i][j][3];
}
if constexpr (pad && PW) {
__syncwarp();
if (pa[0] >= 0) atomicAdd(&red[warp][pa[0]], pv[0]);
for (int idx = (eo0 + PE) * TB + threadIdx.x; idx < eo1 * TB; idx += blockDim.x) {
const int e = idx / TB, tl = idx % TB, tok = tb * TB + tl;
if (tok < m) {
const int c = ecode[e];
atomicAdd(&red[warp][(c & 63) * TB + tl], edelta[e] * __bfloat162float(x[(size_t)tok * K + (c >> 6)]));
}
}
} else {
__syncthreads();
{
const int key = ng * gridDim.x + blockIdx.x;
int e0, e1;
if (pad) {
#pragma unroll
for (int q = 0; q < PQ; ++q)
if (pa[q] >= 0) atomicAdd(&red[0][pa[q]], pv[q]);
e0 = (s_eo[0] + PE) * TB;
e1 = s_eo[1] * TB;
} else {
e0 = eoff[key] * TB;
e1 = eoff[key + 1] * TB;
}
if constexpr (HOIST) esc.add(red[0]);
for (int idx = HOIST ? esc.rest() : e0 + threadIdx.x; idx < e1; idx += blockDim.x) {
const int e = idx / TB, tl = idx % TB, tok = tb * TB + tl;
if (tok < m) {
const int c = ecode[e];
atomicAdd(&red[0][(c & 63) * TB + tl], edelta[e] * __bfloat162float(x[(size_t)tok * K + (c >> 6)]));
}
}
}
}
__syncthreads();
const int n0 = ng * NT * 16;
if constexpr (SSQ) {
static_assert(E <= 256 && TB == 8, "SSQ: one element per thread");
__shared__ float sq[WARPS][TB];
const int e = threadIdx.x, wl = threadIdx.x % 32;
float hv = 0.f;
if (e < E) {
float s = 0.f;
#pragma unroll
for (int q = 0; q < WARPS; ++q) s += red[q][e];
const int tok = tb * TB + e % TB;
if (tok < m) {
const float h = __bfloat162float(__float2bfloat16(s));
out[(size_t)tok * N + n0 + e / TB] = __float2bfloat16(h * nw[n0 + e / TB]);
hv = h * h;
}
}
hv += __shfl_xor_sync(0xffffffffu, hv, 8);
hv += __shfl_xor_sync(0xffffffffu, hv, 16);
if (wl < TB) sq[threadIdx.x / 32][wl] = hv;
__syncthreads();
if (threadIdx.x < TB && tb * TB + (int)threadIdx.x < m) {
float t = 0.f;
#pragma unroll
for (int q = 0; q < WARPS; ++q) t += sq[q][threadIdx.x];
atomicAdd(ssq + tb * TB + threadIdx.x, t);
}
return;
}
constexpr bool STO = A_STO && TB >= 16 && !SSQ;
constexpr int OTS = NT * 16 + 8, CH = NT * 16 / 8;
__shared__ __align__(16) __nv_bfloat16 ot[STO ? TB * OTS : 8];
auto tile_out = [&]() {
__syncthreads();
for (int i = threadIdx.x; i < TB * CH; i += blockDim.x) {
const int r = i / CH, c = i % CH;
if (tb * TB + r < m)
*reinterpret_cast<uint4*>(out + (size_t)(tb * TB + r) * N + n0 + c * 8) =
*reinterpret_cast<const uint4*>(ot + r * OTS + c * 8);
}
};
if (gridDim.x == 1) {
for (int e = threadIdx.x; e < E; e += blockDim.x) {
float s = 0.f;
#pragma unroll
for (int q = 0; q < WARPS; ++q) s += red[q][e];
const int tok = tb * TB + e % TB;
if constexpr (STO) ot[(e % TB) * OTS + e / TB] = __float2bfloat16(s);
else if (tok < m) out[(size_t)tok * N + n0 + e / TB] = __float2bfloat16(s);
}
if constexpr (STO) tile_out();
return;
}
if constexpr (TAIL == 2) {
static_assert(E <= 256, "TAIL 2: one element per thread");
const int e = threadIdx.x;
float s = 0.f;
if (e < E) {
#pragma unroll
for (int q = 0; q < WARPS; ++q) s += red[q][e];
}
asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
if (blockIdx.x != 0) {
if (e < E) {
uint32_t ra, rb;
asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(ra) : "r"((uint32_t)__cvta_generic_to_shared(&recv[e])));
asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(rb) : "r"(tbar_a));
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
::"r"(ra), "r"(__float_as_uint(s)), "r"(rb) : "memory");
}
return;
}
if (e < E) {
for (uint32_t done = 0; !done;)
asm volatile("{ .reg .pred P; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%1], 0; selp.u32 %0, 1, 0, P; }"
: "=r"(done) : "r"(tbar_a) : "memory");
float r;
asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(0.f), "f"(s));
asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(r), "f"(recv[e]));
const int tok = tb * TB + e % TB;
if constexpr (GT) {
const int col = n0 - LATE * 16 + e / TB;
pdl_wait();
if (tok < m) {
float a;
asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(a) : "l"(nw + (size_t)tok * 1024 + col) : "memory");
const float gv = __fdividef(1.f, 1.f + __expf(-__bfloat162float(__float2bfloat16(r))));
out[(size_t)tok * 1024 + col] = __float2bfloat16(a * gv);
}
} else if constexpr (STO) ot[(e % TB) * OTS + e / TB] = __float2bfloat16(r);
else if (tok < m) out[(size_t)tok * N + n0 + e / TB] = __float2bfloat16(r);
}
if constexpr (STO) tile_out();
return;
}
float* tile = ws + (size_t)(tb * gridDim.y + ng) * E;
for (int e = threadIdx.x; e < E; e += blockDim.x) {
float s = 0.f;
#pragma unroll
for (int q = 0; q < WARPS; ++q) s += red[q][e];
atomicAdd(tile + e, s);
}
__syncthreads();
unsigned* c = cnt + tb * gridDim.y + ng;
if (threadIdx.x == 0) asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], 1;" : "=r"(prev) : "l"(c) : "memory");
__syncthreads();
if (prev != gridDim.x - 1) return;
for (int e = threadIdx.x; e < E; e += blockDim.x) {
const float s = __ldcg(tile + e);
__stcg(tile + e, 0.f);
const int tok = tb * TB + e % TB;
if constexpr (STO) ot[(e % TB) * OTS + e / TB] = __float2bfloat16(s);
else if (tok < m) out[(size_t)tok * N + n0 + e / TB] = __float2bfloat16(s);
}
if constexpr (STO) tile_out();
if (threadIdx.x == 0) *c = 0;
}
int g_carve = -1;
template <typename... KArgs, typename... Args>
static inline void launch_pdl_cl2(void (*k)(KArgs...), dim3 grid, dim3 block, cudaStream_t st, Args... args) {
cudaLaunchConfig_t cfg = {};
cfg.gridDim = grid;
cfg.blockDim = block;
cfg.stream = st;
cudaLaunchAttribute attr[2];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
attr[1].id = cudaLaunchAttributeClusterDimension;
attr[1].val.clusterDim.x = 2; attr[1].val.clusterDim.y = 1; attr[1].val.clusterDim.z = 1;
cfg.attrs = attr;
cfg.numAttrs = 2;
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, static_cast<KArgs>(args)...));
}
template <int TB, int NT, bool HOIST, bool SSQ, bool PAD, int LAY>
static void launch_t2(const uint4* w, const __nv_bfloat16* x, __nv_bfloat16* o, int m, int n, int k, int nkc, int upw,
uint32_t base4, const int* eoff, const int* ecode, const float* edelta, float* ws, unsigned* cnt,
cudaStream_t s, const float* nw, float* ssq, const int* pcode, const float* pdelta) {
static int c2 = -1;
if (g_carve >= 0 && c2 != g_carve) {
cudaFuncSetAttribute(dense12_kernel<TB, NT, HOIST, SSQ, PAD, 2, 0, false, LAY>, cudaFuncAttributePreferredSharedMemoryCarveout, g_carve);
c2 = g_carve;
}
launch_pdl_cl2(dense12_kernel<TB, NT, HOIST, SSQ, PAD, 2, 0, false, LAY>, dim3(nkc, n / (16 * NT), (m + TB - 1) / TB), dim3(256), s,
w, x, o, m, n, k, upw, base4, eoff, ecode, edelta, ws, cnt, nw, ssq, pcode, pdelta);
}
template <int TB, int NT, bool HOIST, bool SSQ = false, bool PAD = false>
void launch_(const uint4* w, const __nv_bfloat16* x, __nv_bfloat16* o, int m, int n, int k, int nkc, uint32_t base4,
const int* eoff, const int* ecode, const float* edelta, float* ws, unsigned* cnt, cudaStream_t s,
const float* nw = nullptr, float* ssq = nullptr, const int* pcode = nullptr,
const float* pdelta = nullptr) {
const int upw = k / 64 / (nkc * WARPS);
static int carve_set = -1;
if (g_carve >= 0 && carve_set != g_carve) {
cudaFuncSetAttribute(dense12_kernel<TB, NT, HOIST, SSQ, PAD>, cudaFuncAttributePreferredSharedMemoryCarveout,
g_carve);
carve_set = g_carve;
}
if constexpr (TB <= 16 && NT == 1 && !SSQ) {
if (nkc == 2) {
#define T2(LAY_) launch_t2<TB, NT, HOIST, SSQ, PAD, LAY_>(w, x, o, m, n, k, nkc, upw, base4, eoff, ecode, edelta, ws, cnt, s, nw, ssq, pcode, pdelta)
if constexpr (TB == 16) T2(5);
else T2(0);
#undef T2
return;
}
}
launch_pdl(dense12_kernel<TB, NT, HOIST, SSQ, PAD>, dim3(nkc, n / (16 * NT), (m + TB - 1) / TB), dim3(256), 0, s,
w, x, o, m, n, k, upw, base4, eoff, ecode, edelta, ws, cnt, nw, ssq, pcode, pdelta);
}
template <int TB, int NT, bool HOIST, bool SSQ = false>
void launch(const uint4* w, const __nv_bfloat16* x, __nv_bfloat16* o, int m, int n, int k, int nkc, uint32_t base4,
const int* eoff, const int* ecode, const float* edelta, float* ws, unsigned* cnt, cudaStream_t s,
const float* nw = nullptr, float* ssq = nullptr, const int* pcode = nullptr,
const float* pdelta = nullptr) {
if (!HOIST && pcode != nullptr)
launch_<TB, NT, HOIST, SSQ, !HOIST>(w, x, o, m, n, k, nkc, base4, eoff, ecode, edelta, ws, cnt, s, nw, ssq, pcode,
pdelta);
else
launch_<TB, NT, HOIST, SSQ, false>(w, x, o, m, n, k, nkc, base4, eoff, ecode, edelta, ws, cnt, s, nw, ssq, pcode,
pdelta);
}
}
}
void d12_carveout(int64_t c) { d12::g_carve = (int)c; }
torch::Tensor dense12_ssq(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t base, torch::Tensor eoff,
torch::Tensor ecode, torch::Tensor edelta, torch::Tensor ws, torch::Tensor cnt,
torch::Tensor nw, torch::Tensor ssq, torch::Tensor pcode, torch::Tensor pdelta) {
const int m = x.size(0), k = x.size(1);
TORCH_CHECK(x.is_contiguous() && m <= 8 && n % 16 == 0 && k % (64 * 8) == 0 && nw.numel() == n);
auto out = torch::empty({m, n}, x.options());
const bool pok = pcode.numel() && (reinterpret_cast<uintptr_t>(x.data_ptr()) & 3) == 0 && k % 2 == 0;
d12::launch<8, 1, false, true>(reinterpret_cast<const uint4*>(wp.data_ptr()),
reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), m, n, k, 1,
(uint32_t)base * 0x01010101u, eoff.data_ptr<int>(), ecode.data_ptr<int>(),
edelta.data_ptr<float>(), ws.data_ptr<float>(),
reinterpret_cast<unsigned*>(cnt.data_ptr<int>()), at::cuda::getCurrentCUDAStream(),
nw.data_ptr<float>(), ssq.data_ptr<float>(), pok ? pcode.data_ptr<int>() : nullptr,
pok ? pdelta.data_ptr<float>() : nullptr);
return out;
}
torch::Tensor dense12_mm(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t nkc, int64_t nt, int64_t tb,
int64_t hoist, int64_t base, torch::Tensor eoff, torch::Tensor ecode, torch::Tensor edelta,
torch::Tensor ws, torch::Tensor cnt, torch::Tensor pcode, torch::Tensor pdelta) {
const int m = x.size(0), k = x.size(1);
TORCH_CHECK(x.is_contiguous() && m <= 32 && n % (16 * nt) == 0 && k % (64 * 8 * nkc) == 0);
TORCH_CHECK(nkc == 1 || ((m + tb - 1) / tb * tb) * n <= ws.numel());
auto out = torch::empty({m, n}, x.options());
auto s = at::cuda::getCurrentCUDAStream();
const auto* w = reinterpret_cast<const uint4*>(wp.data_ptr());
const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
auto* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
const uint32_t base4 = (uint32_t)base * 0x01010101u;
auto* c = reinterpret_cast<unsigned*>(cnt.data_ptr<int>());
const int* eo = eoff.data_ptr<int>();
const int* ec = ecode.data_ptr<int>();
const float* ed = edelta.data_ptr<float>();
float* wsp = ws.data_ptr<float>();
const bool pok = pcode.numel() && (reinterpret_cast<uintptr_t>(xp) & 3) == 0 && k % 2 == 0;
const int* pc = pok ? pcode.data_ptr<int>() : nullptr;
const float* pd = pok ? pdelta.data_ptr<float>() : nullptr;
#define L(TB_, NT_, H_) d12::launch<TB_, NT_, H_>(w, xp, o, m, n, k, nkc, base4, eo, ec, ed, wsp, c, s, nullptr, nullptr, \
H_ ? nullptr : pc, pd)
if (tb == 16 && nt == 2) L(16, 2, false);
else if (tb == 8 && nt == 1 && hoist) L(8, 1, true);
else if (tb == 8 && nt == 1) L(8, 1, false);
else if (tb == 16 && nt == 1) L(16, 1, false);
else TORCH_CHECK(false, "dense12: no instance");
#undef L
return out;
}
void dense12_qkv_part(torch::Tensor x, torch::Tensor wp, torch::Tensor out, int64_t part, int64_t base,
torch::Tensor eoff, torch::Tensor ecode, torch::Tensor edelta, torch::Tensor ws, torch::Tensor cnt,
torch::Tensor pcode, torch::Tensor pdelta, torch::Tensor a) {
const int m = x.size(0), k = x.size(1), nkc = 2;
constexpr int QKV_T = 80, NTILE = 2304 / 16;
TORCH_CHECK(x.is_contiguous() && out.is_contiguous() && m <= 8 && k % (64 * 8 * nkc) == 0);
const int upw = k / 64 / (nkc * d12::WARPS);
const auto* w = reinterpret_cast<const uint4*>(wp.data_ptr());
const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
auto* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
const uint32_t base4 = (uint32_t)base * 0x01010101u;
auto* c = reinterpret_cast<unsigned*>(cnt.data_ptr<int>());
auto s = at::cuda::getCurrentCUDAStream();
const bool pok = pcode.numel() && (reinterpret_cast<uintptr_t>(xp) & 3) == 0 && k % 2 == 0;
const int* pc = pok ? pcode.data_ptr<int>() : nullptr;
const float* pd = pok ? pdelta.data_ptr<float>() : nullptr;
const float* ap = nullptr;
if (part == 0) {
TORCH_CHECK(out.size(0) == m && out.size(1) == 2304);
} else {
TORCH_CHECK(part == 2 && out.size(0) == m && out.size(1) == 1024 && a.scalar_type() == torch::kFloat32 &&
a.is_contiguous() && a.size(0) == m && a.size(1) == 1024);
ap = a.data_ptr<float>();
}
#define QP(PD_)                                                                                                       \
if (part == 0) {                                                                                                    \
static int c2 = -1;                    \
if (d12::g_carve >= 0 && c2 != d12::g_carve) {                                                                    \
cudaFuncSetAttribute(d12::dense12_kernel<8, 1, false, false, PD_, 2>,                                          \
cudaFuncAttributePreferredSharedMemoryCarveout, d12::g_carve);                            \
c2 = d12::g_carve;                                                                                              \
}                                                                                                                 \
d12::launch_pdl_cl2(d12::dense12_kernel<8, 1, false, false, PD_, 2>, dim3(nkc, QKV_T, 1), dim3(256), s, w, xp, o, \
m, 2304, k, upw, base4, eoff.data_ptr<int>(), ecode.data_ptr<int>(), edelta.data_ptr<float>(), \
ws.data_ptr<float>(), c, (const float*)nullptr, (float*)nullptr, pc, pd);                    \
} else {                                                                                                            \
d12::launch_pdl_cl2(d12::dense12_kernel<8, 1, false, false, PD_, 2, QKV_T, true>, dim3(nkc, NTILE - QKV_T, 1),    \
dim3(256), s, w, xp, o, m, 2304, k, upw, base4, eoff.data_ptr<int>(), ecode.data_ptr<int>(),  \
edelta.data_ptr<float>(), ws.data_ptr<float>(), c, ap, (float*)nullptr, pc, pd);             \
}
if (pc != nullptr) { QP(true) } else { QP(false) }
#undef QP
}
namespace {
namespace d12b {
__device__ __forceinline__ uint64_t evict_first_policy() {
uint64_t p;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
return p;
}
__device__ __forceinline__ void cp16_hint(uint32_t dst, const void* src, uint64_t pol) {
asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "l"(pol) : "memory");
}
__device__ __forceinline__ void cp16_zfill(uint32_t dst, const void* src, int bytes) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wait_group() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint4 lds128(uint32_t a) {
uint4 r;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
return r;
}
__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
uint32_t d;
asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
return d;
}
__device__ __forceinline__ uint32_t hi_lo(uint32_t n, uint32_t base4) {
return ((n << 4) & 0x80808080u) | ((n & 0x07070707u) + base4);
}
__device__ __forceinline__ uint32_t hi_hi(uint32_t n, uint32_t base4) {
return (n & 0x80808080u) | (((n >> 4) & 0x07070707u) + base4);
}
template <int TB, int NT, int NS, int W>
__global__ void __launch_bounds__(W * 32)
d12b_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
int m, int N, int K, int upw, uint32_t base4, const int* __restrict__ eoff,
const int* __restrict__ ecode, const float* __restrict__ edelta, float* __restrict__ ws,
unsigned* __restrict__ cnt, const int* __restrict__ pcode, const float* __restrict__ pdelta) {
constexpr int TG = TB / 8, E = NT * 16 * TB;
constexpr int WB = NT * 96 * 16, XB = TB * 128, SB = WB + XB;
extern __shared__ __align__(128) unsigned char smem[];
__shared__ unsigned prev;
const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
const int ng = blockIdx.y, tb = blockIdx.z;
const int GW = gridDim.x * gridDim.y * W, gw = (ng * gridDim.x + blockIdx.x) * W + warp;
const int k0 = (blockIdx.x * W + warp) * upw * 64;
const uint64_t pol = evict_first_policy();
const uint32_t ring = (uint32_t)__cvta_generic_to_shared(smem) + warp * NS * SB;
const uint4* wsrc = wp + (size_t)gw * NT * 96 + lane;
const size_t wstep = (size_t)GW * NT * 96;
auto issue_w = [&](int i) {
const uint32_t st = ring + (i % NS) * SB;
const uint4* src = wsrc + (size_t)i * wstep;
#pragma unroll
for (int q = 0; q < NT * 3; ++q) cp16_hint(st + (q * 32 + lane) * 16, src + q * 32, pol);
};
auto issue_x = [&](int i) {
const uint32_t st = ring + (i % NS) * SB;
#pragma unroll
for (int q = 0; q < TB / 4; ++q) {
const int idx = q * 32 + lane, r = idx / 8, c = idx % 8, tok = tb * TB + r;
const bool ok = tok < m;
const __nv_bfloat16* xs = x + (ok ? (size_t)tok * K + k0 + i * 64 + c * 8 : 0);
cp16_zfill(st + WB + r * 128 + ((c ^ ((r & 1) << 2)) * 16), xs, ok ? 16 : 0);
}
};
auto issue = [&](int i) { issue_w(i); issue_x(i); };
float acc[NT][TG][4] = {};
constexpr int PQ = TB >= 32 ? 8 : 4, PE = PQ * W * 32 / TB;
const bool pad = pcode != nullptr;
const int key = ng * gridDim.x + blockIdx.x;
int pc[PQ], pe0 = 0, pe1 = 0;
float pdv[PQ];
__nv_bfloat16 pxv[PQ];
if (pad) {
#pragma unroll
for (int q = 0; q < PQ; ++q) {
const int e = key * PE + (q * W * 32 + (int)threadIdx.x) / TB;
pc[q] = __ldg(pcode + e);
pdv[q] = __ldg(pdelta + e);
}
pe0 = __ldg(eoff + key);
pe1 = __ldg(eoff + key + 1);
}
#pragma unroll
for (int s = 0; s < NS - 1; ++s) {
if (s < upw) issue_w(s);
commit();
}
d12::Esc<TB, 7, 127> esc;
if (!pad) esc.template load<TB, 1>(eoff, ecode, edelta, ng * gridDim.x + blockIdx.x, tb, m, K);
else {
esc.b0 = esc.b1 = 0;
#pragma unroll
for (int q = 0; q < esc.EQ; ++q) esc.a[q] = -1;
}
pdl_wait();
pdl_trigger();
#pragma unroll
for (int s = 0; s < NS - 1; ++s) {
if (s < upw) issue_x(s);
commit();
}
if (!pad) esc.load_x(x);
else {
#pragma unroll
for (int q = 0; q < PQ; ++q) {
const int tok = tb * TB + (q * W * 32 + (int)threadIdx.x) % TB;
pxv[q] = pc[q] >= 0 && tok < m ? x[(size_t)tok * K + (pc[q] >> 7)] : __float2bfloat16(0.f);
}
}
for (int i = 0; i < upw; ++i) {
wait_group<NS - 2>();
__syncwarp();
const uint32_t st = ring + (i % NS) * SB;
uint4 xr[2][TG];
#pragma unroll
for (int kb = 0; kb < 2; ++kb)
#pragma unroll
for (int j = 0; j < TG; ++j) {
const int r = j * 8 + g, c = kb * 4 + t;
xr[kb][j] = lds128(st + WB + r * 128 + ((c ^ ((r & 1) << 2)) * 16));
}
#pragma unroll
for (int nt = 0; nt < NT; ++nt) {
const uint4 lb0 = lds128(st + ((nt * 3 + 0) * 32 + lane) * 16);
const uint4 lb1 = lds128(st + ((nt * 3 + 1) * 32 + lane) * 16);
const uint4 nb = lds128(st + ((nt * 3 + 2) * 32 + lane) * 16);
const uint32_t nw[4] = {nb.x, nb.y, nb.z, nb.w};
#pragma unroll
for (int kb = 0; kb < 2; ++kb) {
const uint4 lb = kb ? lb1 : lb0;
const uint32_t lw[4] = {lb.x, lb.y, lb.z, lb.w};
#pragma unroll
for (int jj = 0; jj < 2; ++jj) {
const int q0 = kb * 4 + 2 * jj;
const uint32_t h0 = hi_lo(nw[q0 / 2], base4), h1 = hi_hi(nw[q0 / 2], base4);
const uint32_t a0 = prmt(lw[2 * jj], h0, 0x5140), a1 = prmt(lw[2 * jj], h0, 0x7362);
const uint32_t a2 = prmt(lw[2 * jj + 1], h1, 0x5140), a3 = prmt(lw[2 * jj + 1], h1, 0x7362);
#pragma unroll
for (int j = 0; j < TG; ++j) {
const uint4& xv = xr[kb][j];
mma(acc[nt][j], a0, a1, a2, a3, jj ? xv.z : xv.x, jj ? xv.w : xv.y);
}
}
}
}
__syncwarp();
if (i + NS - 1 < upw) issue(i + NS - 1);
commit();
}
wait_group<0>();
__syncthreads();
float* red = reinterpret_cast<float*>(smem);
#pragma unroll
for (int nt = 0; nt < NT; ++nt)
#pragma unroll
for (int j = 0; j < TG; ++j) {
float* r = red + warp * E + (nt * 16 + g) * TB + j * 8 + 2 * t;
r[0] = acc[nt][j][0];
r[1] = acc[nt][j][1];
r[8 * TB] = acc[nt][j][2];
r[8 * TB + 1] = acc[nt][j][3];
}
__syncthreads();
{
esc.add(red);
if (pad) {
#pragma unroll
for (int q = 0; q < PQ; ++q)
if (pc[q] >= 0) atomicAdd(&red[(pc[q] & 127) * TB + (q * W * 32 + (int)threadIdx.x) % TB],
pdv[q] * __bfloat162float(pxv[q]));
esc.b0 = (pe0 + PE) * TB + (int)threadIdx.x;
esc.b1 = pe1 * TB;
}
for (int idx = pad ? esc.b0 : esc.rest(); idx < esc.b1; idx += blockDim.x) {
const int e = idx / TB, tl = idx % TB, tok = tb * TB + tl;
if (tok < m) {
const int c = ecode[e];
atomicAdd(&red[(c & 127) * TB + tl], edelta[e] * __bfloat162float(x[(size_t)tok * K + (c >> 7)]));
}
}
}
__syncthreads();
const int n0 = ng * NT * 16;
constexpr int OTS = NT * 16 + 8;
__nv_bfloat16* ot = reinterpret_cast<__nv_bfloat16*>(smem + W * E * 4);
if (gridDim.x == 1) {
for (int e = threadIdx.x; e < E; e += blockDim.x) {
float s = 0.f;
#pragma unroll
for (int q = 0; q < W; ++q) s += red[q * E + e];
const int tok = tb * TB + e % TB;
if (TB < 16) {
if (tok < m) out[(size_t)tok * N + n0 + e / TB] = __float2bfloat16(s);
} else {
ot[(e % TB) * OTS + e / TB] = __float2bfloat16(s);
}
}
if (TB >= 16) {
__syncthreads();
constexpr int CH = NT * 16 / 8;
for (int i = threadIdx.x; i < TB * CH; i += blockDim.x) {
const int r = i / CH, c = i % CH;
if (tb * TB + r < m)
*reinterpret_cast<uint4*>(out + (size_t)(tb * TB + r) * N + n0 + c * 8) =
*reinterpret_cast<const uint4*>(ot + r * OTS + c * 8);
}
}
return;
}
float* tile = ws + (size_t)(tb * gridDim.y + ng) * E;
for (int e = threadIdx.x; e < E; e += blockDim.x) {
float s = 0.f;
#pragma unroll
for (int q = 0; q < W; ++q) s += red[q * E + e];
atomicAdd(tile + e, s);
}
__syncthreads();
unsigned* c = cnt + tb * gridDim.y + ng;
if (threadIdx.x == 0) asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], 1;" : "=r"(prev) : "l"(c) : "memory");
__syncthreads();
if (prev != gridDim.x - 1) return;
for (int e = threadIdx.x; e < E; e += blockDim.x) {
const float s = __ldcg(tile + e);
__stcg(tile + e, 0.f);
const int tok = tb * TB + e % TB;
if (tok < m) out[(size_t)tok * N + n0 + e / TB] = __float2bfloat16(s);
}
if (threadIdx.x == 0) *c = 0;
}
template <int TB, int NT, int NS, int W>
void launch(const uint4* w, const __nv_bfloat16* x, __nv_bfloat16* o, int m, int n, int k, int nkc, uint32_t base4,
const int* eoff, const int* ecode, const float* edelta, float* ws, unsigned* cnt, const int* pcode,
const float* pdelta, cudaStream_t s) {
const int upw = k / 64 / (nkc * W);
constexpr int SB = NT * 96 * 16 + TB * 128;
constexpr int RING = W * NS * SB, RED = W * NT * 16 * TB * 4;
constexpr int SMEM = RING > RED ? RING : RED;
static bool init = false;
if (!init) {
cudaFuncSetAttribute(d12b_kernel<TB, NT, NS, W>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
if (TB == 16) cudaFuncSetAttribute(d12b_kernel<TB, NT, NS, W>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
init = true;
}
launch_pdl(d12b_kernel<TB, NT, NS, W>, dim3(nkc, n / (16 * NT), (m + TB - 1) / TB), dim3(W * 32), SMEM, s,
w, x, o, m, n, k, upw, base4, eoff, ecode, edelta, ws, cnt, pcode, pdelta);
}
// DEEP-27 (a197): the router folded into the pooler. Router units are R12's 24-bit code (hi low bytes, lo low bytes, 32
// nibbles), decoded as router12_kernel does; the routing CTAs port SGLang's sglang/kernels/jit/csrc/muse_spark_v12/
// routing.cuh (Apache-2.0) float ops, stable sort and lowest-id tie-break, as PR12_SRC's route_token does.
__device__ __forceinline__ uint32_t rb_hi(uint32_t n, bool hn, uint32_t base4) {
return hn ? (n & 0x80808080u) | (((n >> 4) & 0x07070707u) + base4) : ((n << 4) & 0x80808080u) | ((n & 0x07070707u) + base4);
}
__device__ __forceinline__ uint32_t rb_lo(uint32_t n, bool hn, uint32_t hh) {
const uint32_t s = hn ? n & 0x80808080u : (n << 4) & 0x80808080u, o = hn ? (n >> 4) & 0x07070707u : n & 0x07070707u;
return s | ((hh & 0x7F7F7F7Fu) - 0x04040404u - o);
}
__device__ __forceinline__ void r12_decode(const uint4& w0, const uint4& w1, const uint4& w2, uint4* a, uint32_t base4) {
const uint32_t lh[4] = {w0.x, w0.y, w0.z, w0.w}, ll[4] = {w1.x, w1.y, w1.z, w1.w};
const uint32_t nb[4] = {w2.x, w2.y, w2.z, w2.w};
uint32_t r[16];
#pragma unroll
for (int q = 0; q < 4; ++q) {
const uint32_t hh = rb_hi(nb[q / 2], q & 1, base4), hl = rb_lo(nb[2 + q / 2], q & 1, hh);
r[2 * q] = prmt(lh[q], hh, 0x5140);
r[2 * q + 1] = prmt(lh[q], hh, 0x7362);
r[8 + 2 * q] = prmt(ll[q], hl, 0x5140);
r[8 + 2 * q + 1] = prmt(ll[q], hl, 0x7362);
}
#pragma unroll
for (int q = 0; q < 4; ++q) a[q] = make_uint4(r[4 * q], r[4 * q + 1], r[4 * q + 2], r[4 * q + 3]);
}
__device__ __forceinline__ float ex2f(float x) { float r; asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float fdivf(float a, float b) { float r; asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
struct RtArgs {
const uint4* rw;
uint32_t rbase4;
const int* recode;
const float* redelta;
int rpl;
float* slots;
unsigned* rcnt;
const float* bias;
float* topk_w;
int* topk_ids;
float mult, route_scale, eps;
int nrt;
};
__device__ __forceinline__ uint32_t rx_key(float f) {
const uint32_t u = __float_as_uint(f + 0.0f);
return u ^ ((uint32_t)((int)u >> 31) | 0x80000000u);
}
__device__ __forceinline__ void route_warp(const RtArgs& r, int t, const float (&esc)[8], const float4 (&pb)[2]) {
const int lane = threadIdx.x & 31;
constexpr int kEPL = 8, kTopK = 8;
float score[kEPL], key[kEPL];
int expert[kEPL];
#pragma unroll
for (int v = 0; v < 2; ++v) {
const int base = v * 128 + lane * 4;
float4 g4 = __ldcg(reinterpret_cast<const float4*>(r.slots + (size_t)t * 256 + base));
#pragma unroll
for (int kc = 1; kc < 8; ++kc) {
const float4 h = __ldcg(reinterpret_cast<const float4*>(r.slots + ((size_t)kc * 32 + t) * 256 + base));
g4.x += h.x; g4.y += h.y; g4.z += h.z; g4.w += h.w;
}
const float4 b = pb[v];
const float g[4] = {g4.x + esc[v * 4], g4.y + esc[v * 4 + 1], g4.z + esc[v * 4 + 2], g4.w + esc[v * 4 + 3]};
const float bb[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
for (int j = 0; j < 4; ++j) {
const float s = fdivf(1.0f, ex2f((0.0f - g[j] * r.mult) * 1.4426950408889634f) + 1.0f);
score[v * 4 + j] = s;
key[v * 4 + j] = bb[j] + s;
expert[v * 4 + j] = base + j;
}
}
#pragma unroll
for (int rr = 0; rr < kEPL; ++rr) {
#pragma unroll
for (int i = rr % 2; i + 1 < kEPL; i += 2) {
const bool swap = key[i + 1] > key[i];
const float k0 = swap ? key[i + 1] : key[i], k1 = swap ? key[i] : key[i + 1];
const int e0 = swap ? expert[i + 1] : expert[i], e1 = swap ? expert[i] : expert[i + 1];
const float s0 = swap ? score[i + 1] : score[i], s1 = swap ? score[i] : score[i + 1];
key[i] = k0; key[i + 1] = k1; expert[i] = e0; expert[i + 1] = e1; score[i] = s0; score[i + 1] = s1;
}
}
float score_sum = 0.0f, out_score = 0.0f;
int out_id = 0;
#pragma unroll
for (int k = 0; k < kTopK; ++k) {
const uint32_t kk = rx_key(key[0]);
const bool is_head = kk == __reduce_max_sync(0xffffffffu, kk);
const int winner = (int)__reduce_min_sync(0xffffffffu, is_head ? (uint32_t)expert[0] : 0xffffffffu);
const int owner = (winner >> 2) & 31;
const float selected = __shfl_sync(0xffffffffu, score[0], owner);
const bool pop = expert[0] == winner;
#pragma unroll
for (int s = 0; s + 1 < kEPL; ++s)
if (s + k <= kTopK - 2) {
key[s] = pop ? key[s + 1] : key[s];
expert[s] = pop ? expert[s + 1] : expert[s];
score[s] = pop ? score[s + 1] : score[s];
}
score_sum += selected;
if (lane == k) { out_id = winner; out_score = selected; }
}
score_sum += r.eps;
const float inv = fdivf(r.route_scale, score_sum);
if (lane < kTopK) {
r.topk_ids[t * 8 + lane] = out_id;
r.topk_w[t * 8 + lane] = out_score * inv;
}
}
template <bool PRE, int EP>
__device__ __forceinline__ void route_cta(const RtArgs& r, const __nv_bfloat16* x, int K, int m, int ri) {
const int lane = threadIdx.x & 31;
const int t = ri * (blockDim.x / 32) + threadIdx.x / 32;
float esc[8] = {};
// The bias is a weight: it loads before the PDL wait in both paths (route_warp adds it to the logits).
float4 pb[2];
pb[0] = *reinterpret_cast<const float4*>(r.bias + lane * 4);
pb[1] = *reinterpret_cast<const float4*>(r.bias + 128 + lane * 4);
if constexpr (PRE) {
constexpr int CH = 4;
int c[EP];
float d[EP];
#pragma unroll
for (int q = 0; q < EP; ++q) {
const bool ok = q < r.rpl;
c[q] = ok ? __ldg(r.recode + q * 32 + lane) : -1;
d[q] = ok ? __ldg(r.redelta + q * 32 + lane) : 0.f;
}
pdl_wait();
pdl_trigger();
{
float xv[EP];
#pragma unroll
for (int q = 0; q < EP; ++q) xv[q] = c[q] >= 0 && t < m ? __bfloat162float(x[(size_t)t * K + (c[q] >> 3)]) : 0.f;
#pragma unroll
for (int q = 0; q < EP; ++q)
if (q < r.rpl)
#pragma unroll
for (int s = 0; s < 8; ++s)
esc[s] += (c[q] & 7) == s ? d[q] * xv[q] : 0.f;
}
for (int i0 = EP; i0 < r.rpl; i0 += CH) {
int cc[CH];
float dd[CH], xv[CH];
#pragma unroll
for (int q = 0; q < CH; ++q) {
cc[q] = __ldg(r.recode + (i0 + q) * 32 + lane);
dd[q] = __ldg(r.redelta + (i0 + q) * 32 + lane);
}
#pragma unroll
for (int q = 0; q < CH; ++q) xv[q] = cc[q] >= 0 && t < m ? __bfloat162float(x[(size_t)t * K + (cc[q] >> 3)]) : 0.f;
#pragma unroll
for (int q = 0; q < CH; ++q)
#pragma unroll
for (int s = 0; s < 8; ++s)
esc[s] += (cc[q] & 7) == s ? dd[q] * xv[q] : 0.f;
}
} else {
constexpr int CH = 4;
int c[CH];
float d[CH];
auto ld = [&](int i0) {
#pragma unroll
for (int q = 0; q < CH; ++q) {
const bool ok = i0 + q < r.rpl;
c[q] = ok ? __ldg(r.recode + (i0 + q) * 32 + lane) : -1;
d[q] = ok ? __ldg(r.redelta + (i0 + q) * 32 + lane) : 0.f;
}
};
ld(0);
pdl_wait();
pdl_trigger();
for (int i0 = 0; i0 < r.rpl; i0 += CH) {
float xv[CH];
#pragma unroll
for (int q = 0; q < CH; ++q) xv[q] = c[q] >= 0 && t < m ? __bfloat162float(x[(size_t)t * K + (c[q] >> 3)]) : 0.f;
int cc[CH];
float dd[CH];
#pragma unroll
for (int q = 0; q < CH; ++q) { cc[q] = c[q]; dd[q] = d[q]; }
ld(i0 + CH);
#pragma unroll
for (int q = 0; q < CH; ++q)
#pragma unroll
for (int s = 0; s < 8; ++s)
esc[s] += (cc[q] & 7) == s ? dd[q] * xv[q] : 0.f;
}
}
if (threadIdx.x == 0) {
unsigned v = 0;
unsigned long long t0;
asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t0));
do {
asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(r.rcnt) : "memory");
if (v < 128u) {
__nanosleep(64);
unsigned long long t1;
asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t1));
if (t1 - t0 > 1000000000ull) __trap();
}
} while (v < 128u);
}
__syncthreads();
if (t < m) route_warp(r, t, esc, pb);
__syncthreads();
if (threadIdx.x == 0) {
unsigned prev;
asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], 1;" : "=r"(prev) : "l"(r.rcnt + 1) : "memory");
if (prev == (unsigned)r.nrt - 1) {
asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(r.rcnt), "r"(0u) : "memory");
asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(r.rcnt + 1), "r"(0u) : "memory");
}
}
}
template <int TB, int NT, int NS, int W, bool RT, bool EH, int RTEP, int MB>
__global__ void __launch_bounds__((W + (RT ? 1 : 0) + (EH ? 1 : 0)) * 32, EH ? MB : 1)
d12b_rt_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
int m, int N, int K, int upw, uint32_t base4, const int* __restrict__ eoff,
const int* __restrict__ ecode, const float* __restrict__ edelta, float* __restrict__ ws,
unsigned* __restrict__ cnt, const int* __restrict__ pcode, const float* __restrict__ pdelta,
RtArgs rt) {
constexpr int TG = TB / 8, E = NT * 16 * TB;
constexpr int PH = RT ? 2 : 0;
static_assert(!EH || (RT && TB == 32), "EH: RT at 32 tokens only");
constexpr int WB = NT * 96 * 16, XB = TB * 128, SB = WB + XB;
extern __shared__ __align__(128) unsigned char smem[];
__shared__ unsigned prev;
const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
const int ng = blockIdx.y, tb = blockIdx.z;
const int GY = RT ? gridDim.y - rt.nrt : gridDim.y;
if (RT && ng >= GY) {
route_cta<(TB == 32), RTEP>(rt, x, K, m, ng - GY);
return;
}
if (EH && warp == W + 1) {
constexpr int E16 = 16 * TB;
float* P = reinterpret_cast<float*>(smem + (W * NS * (NT * 96 * 16 + TB * 128) > W * E * 4 ? W * NS * (NT * 96 * 16 + TB * 128) : W * E * 4)) + W * E16;
int* Cs = reinterpret_cast<int*>(P + 64 * TB);
const int ekey = ng * gridDim.x + blockIdx.x, etok = tb * TB + lane;
int ec[2];
float ed[2];
#pragma unroll
for (int h = 0; h < 2; ++h) {
ec[h] = __ldg(pcode + ekey * 64 + lane + 32 * h);
ed[h] = __ldg(pdelta + ekey * 64 + lane + 32 * h);
}
pdl_wait();
__nv_bfloat16 exv[2][32];
#pragma unroll
for (int h = 0; h < 2; ++h)
#pragma unroll
for (int q = 0; q < 32; ++q) {
const int c = __shfl_sync(0xffffffffu, ec[h], q);
exv[h][q] = (c >= 0 && etok < m) ? x[(size_t)etok * K + (c >> 7)] : __float2bfloat16(0.f);
}
#pragma unroll
for (int h = 0; h < 2; ++h) {
Cs[lane + 32 * h] = ec[h];
#pragma unroll
for (int q = 0; q < 32; ++q) P[(h * 32 + q) * TB + lane] = __fmul_rn(__shfl_sync(0xffffffffu, ed[h], q), __bfloat162float(exv[h][q]));
}
__syncwarp();
__syncthreads();
return;
}
if (RT && warp == W) {
constexpr int E16 = 16 * TB;
float* fl = reinterpret_cast<float*>(smem + (W * NS * (NT * 96 * 16 + TB * 128) > W * E * 4 ? W * NS * (NT * 96 * 16 + TB * 128) : W * E * 4));
asm volatile("bar.sync 1, %0;" :: "n"((W + 1) * 32) : "memory");
for (int pair = lane; pair < TB * 4; pair += 32) {
const int tl = pair % TB, rg = pair / TB;
float4 s4 = make_float4(0.f, 0.f, 0.f, 0.f);
float* sp = reinterpret_cast<float*>(&s4);
#pragma unroll
for (int rr = 0; rr < 4; ++rr)
#pragma unroll
for (int q = 0; q < W; ++q) sp[rr] += fl[q * E16 + (rg * 4 + rr) * TB + tl];
const int tok = tb * TB + tl;
if (tok < m) __stcg(reinterpret_cast<float4*>(rt.slots + ((size_t)(ng >> 4) * 32 + tok) * 256 + (ng & 15) * 16 + rg * 4), s4);
}
__threadfence();
__syncwarp();
if (lane == 0) {
unsigned prev;
asm volatile("atom.add.release.gpu.u32 %0, [%1], 1;" : "=r"(prev) : "l"(rt.rcnt) : "memory");
}
return;
}
const int GW = gridDim.x * GY * W, gw = (ng * gridDim.x + blockIdx.x) * W + warp;
const int k0 = (blockIdx.x * W + warp) * upw * 64;
const int rk = k0 + (ng >> 4) * 128;
const uint64_t pol = evict_first_policy();
const uint32_t ring = (uint32_t)__cvta_generic_to_shared(smem) + warp * NS * SB;
const uint4* wsrc = wp + (size_t)gw * NT * 96 + lane;
const size_t wstep = (size_t)GW * NT * 96;
auto issue_w = [&](int i) {
const uint32_t st = ring + (i % NS) * SB;
const uint4* src = (RT && i < PH) ? rt.rw + (size_t)(gw * PH + i) * (NT * 96) + lane
: wsrc + (size_t)(i - PH) * wstep;
#pragma unroll
for (int q = 0; q < NT * 3; ++q) cp16_hint(st + (q * 32 + lane) * 16, src + q * 32, pol);
};
auto issue_x = [&](int i) {
const uint32_t st = ring + (i % NS) * SB;
#pragma unroll
for (int q = 0; q < TB / 4; ++q) {
const int idx = q * 32 + lane, r = idx / 8, c = idx % 8, tok = tb * TB + r;
const bool ok = tok < m;
const size_t kk = (RT && i < PH) ? rk + i * 64 : k0 + (i - PH) * 64;
const __nv_bfloat16* xs = x + (ok ? (size_t)tok * K + kk + c * 8 : 0);
cp16_zfill(st + WB + r * 128 + ((c ^ ((r & 1) << 2)) * 16), xs, ok ? 16 : 0);
}
};
auto issue = [&](int i) { issue_w(i); issue_x(i); };
float acc[NT][TG][4] = {};
constexpr int PQ = TB >= 32 ? 8 : 4, PE = PQ * W * 32 / TB;
const bool pad = pcode != nullptr;
const int key = ng * gridDim.x + blockIdx.x;
const int upw_all = upw + PH;
int pc[PQ], pe0 = 0, pe1 = 0;
float pdv[PQ];
__nv_bfloat16 pxv[PQ];
if (pad) {
if constexpr (!EH) {
#pragma unroll
for (int q = 0; q < PQ; ++q) {
const int e = key * PE + (q * W * 32 + (int)threadIdx.x) / TB;
pc[q] = __ldg(pcode + e);
pdv[q] = __ldg(pdelta + e);
}
}
pe0 = __ldg(eoff + key);
pe1 = __ldg(eoff + key + 1);
}
#pragma unroll
for (int s = 0; s < NS - 1; ++s) {
if (s < upw_all) issue_w(s);
commit();
}
d12::EscN<TB, 7, 127, W * 32> esc;
if (!pad) esc.template load<TB, 1>(eoff, ecode, edelta, ng * gridDim.x + blockIdx.x, tb, m, K);
else {
esc.b0 = esc.b1 = 0;
#pragma unroll
for (int q = 0; q < esc.EQ; ++q) esc.a[q] = -1;
}
pdl_wait();
pdl_trigger();
#pragma unroll
for (int s = 0; s < NS - 1; ++s) {
if (s < upw_all) issue_x(s);
commit();
}
if (!pad) esc.load_x(x);
else if constexpr (!EH) {
#pragma unroll
for (int q = 0; q < PQ; ++q) {
const int tok = tb * TB + (q * W * 32 + (int)threadIdx.x) % TB;
pxv[q] = pc[q] >= 0 && tok < m ? x[(size_t)tok * K + (pc[q] >> 7)] : __float2bfloat16(0.f);
}
}
auto body = [&](int i, auto isr) {
constexpr bool IS_R = decltype(isr)::value;
wait_group<NS - 2>();
__syncwarp();
const uint32_t st = ring + (i % NS) * SB;
uint4 xr[2][TG];
#pragma unroll
for (int kb = 0; kb < 2; ++kb)
#pragma unroll
for (int j = 0; j < TG; ++j) {
const int r = j * 8 + g, c = kb * 4 + t;
xr[kb][j] = lds128(st + WB + r * 128 + ((c ^ ((r & 1) << 2)) * 16));
}
if constexpr (IS_R) {
#pragma unroll
for (int kb = 0; kb < 2; ++kb) {
uint4 a[4];
r12_decode(lds128(st + ((kb * 3 + 0) * 32 + lane) * 16), lds128(st + ((kb * 3 + 1) * 32 + lane) * 16),
lds128(st + ((kb * 3 + 2) * 32 + lane) * 16), a, rt.rbase4);
#pragma unroll
for (int j = 0; j < TG; ++j) {
const uint4& xv = xr[kb][j];
mma(acc[0][j], a[0].x, a[0].y, a[0].z, a[0].w, xv.x, xv.y);
mma(acc[0][j], a[1].x, a[1].y, a[1].z, a[1].w, xv.z, xv.w);
mma(acc[0][j], a[2].x, a[2].y, a[2].z, a[2].w, xv.x, xv.y);
mma(acc[0][j], a[3].x, a[3].y, a[3].z, a[3].w, xv.z, xv.w);
}
}
} else {
#pragma unroll
for (int nt = 0; nt < NT; ++nt) {
const uint4 lb0 = lds128(st + ((nt * 3 + 0) * 32 + lane) * 16);
const uint4 lb1 = lds128(st + ((nt * 3 + 1) * 32 + lane) * 16);
const uint4 nb = lds128(st + ((nt * 3 + 2) * 32 + lane) * 16);
const uint32_t nw[4] = {nb.x, nb.y, nb.z, nb.w};
#pragma unroll
for (int kb = 0; kb < 2; ++kb) {
const uint4 lb = kb ? lb1 : lb0;
const uint32_t lw[4] = {lb.x, lb.y, lb.z, lb.w};
#pragma unroll
for (int jj = 0; jj < 2; ++jj) {
const int q0 = kb * 4 + 2 * jj;
const uint32_t h0 = hi_lo(nw[q0 / 2], base4), h1 = hi_hi(nw[q0 / 2], base4);
const uint32_t a0 = prmt(lw[2 * jj], h0, 0x5140), a1 = prmt(lw[2 * jj], h0, 0x7362);
const uint32_t a2 = prmt(lw[2 * jj + 1], h1, 0x5140), a3 = prmt(lw[2 * jj + 1], h1, 0x7362);
#pragma unroll
for (int j = 0; j < TG; ++j) {
const uint4& xv = xr[kb][j];
mma(acc[nt][j], a0, a1, a2, a3, jj ? xv.z : xv.x, jj ? xv.w : xv.y);
}
}
}
}
}
__syncwarp();
if (i + NS - 1 < upw_all) issue(i + NS - 1);
commit();
};
if constexpr (RT) {
#pragma unroll 1
for (int i = 0; i < PH; ++i) body(i, std::true_type{});
{
const int i = PH - 1;
constexpr int E16 = 16 * TB;
float* fl = reinterpret_cast<float*>(smem + (W * NS * SB > W * E * 4 ? W * NS * SB : W * E * 4));
#pragma unroll
for (int j = 0; j < TG; ++j) {
float* r = fl + warp * E16 + g * TB + j * 8 + 2 * t;
r[0] = acc[0][j][0];
r[1] = acc[0][j][1];
r[8 * TB] = acc[0][j][2];
r[8 * TB + 1] = acc[0][j][3];
#pragma unroll
for (int q = 0; q < 4; ++q) acc[0][j][q] = 0.f;
}
asm volatile("bar.arrive 1, %0;" :: "n"((W + 1) * 32) : "memory");
}
}
for (int i = PH; i < upw_all; ++i) body(i, std::false_type{});
wait_group<0>();
__syncthreads();
float* red = reinterpret_cast<float*>(smem);
#pragma unroll
for (int nt = 0; nt < NT; ++nt)
#pragma unroll
for (int j = 0; j < TG; ++j) {
float* r = red + warp * E + (nt * 16 + g) * TB + j * 8 + 2 * t;
r[0] = acc[nt][j][0];
r[1] = acc[nt][j][1];
r[8 * TB] = acc[nt][j][2];
r[8 * TB + 1] = acc[nt][j][3];
}
__syncthreads();
{
esc.add(red);
if (pad) {
if constexpr (EH) {
const float* Ps = reinterpret_cast<const float*>(smem + (W * NS * SB > W * E * 4 ? W * NS * SB : W * E * 4)) + W * 16 * TB;
const int* Cs = reinterpret_cast<const int*>(Ps + 64 * TB);
#pragma unroll
for (int q = 0; q < PQ; ++q) {
const int ee = (q * W * 32 + (int)threadIdx.x) / TB;
const int c = Cs[ee];
if (c >= 0) atomicAdd(&red[(c & 127) * TB + (q * W * 32 + (int)threadIdx.x) % TB], Ps[ee * TB + (int)threadIdx.x % TB]);
}
} else {
#pragma unroll
for (int q = 0; q < PQ; ++q)
if (pc[q] >= 0) atomicAdd(&red[(pc[q] & 127) * TB + (q * W * 32 + (int)threadIdx.x) % TB],
pdv[q] * __bfloat162float(pxv[q]));
}
esc.b0 = (pe0 + PE) * TB + (int)threadIdx.x;
esc.b1 = pe1 * TB;
}
for (int idx = pad ? esc.b0 : esc.rest(); idx < esc.b1; idx += (W * 32)) {
const int e = idx / TB, tl = idx % TB, tok = tb * TB + tl;
if (tok < m) {
const int c = ecode[e];
atomicAdd(&red[(c & 127) * TB + tl], edelta[e] * __bfloat162float(x[(size_t)tok * K + (c >> 7)]));
}
}
}
__syncthreads();
const int n0 = ng * NT * 16;
constexpr int OTS = NT * 16 + 8;
__nv_bfloat16* ot = reinterpret_cast<__nv_bfloat16*>(smem + W * E * 4);
if (gridDim.x == 1) {
for (int e = threadIdx.x; e < E; e += (W * 32)) {
float s = 0.f;
#pragma unroll
for (int q = 0; q < W; ++q) s += red[q * E + e];
const int tok = tb * TB + e % TB;
if (TB < 16) {
if (tok < m) out[(size_t)tok * N + n0 + e / TB] = __float2bfloat16(s);
} else {
ot[(e % TB) * OTS + e / TB] = __float2bfloat16(s);
}
}
if (TB >= 16) {
__syncthreads();
constexpr int CH = NT * 16 / 8;
for (int i = threadIdx.x; i < TB * CH; i += (W * 32)) {
const int r = i / CH, c = i % CH;
if (tb * TB + r < m)
*reinterpret_cast<uint4*>(out + (size_t)(tb * TB + r) * N + n0 + c * 8) =
*reinterpret_cast<const uint4*>(ot + r * OTS + c * 8);
}
}
return;
}
float* tile = ws + (size_t)(tb * gridDim.y + ng) * E;
for (int e = threadIdx.x; e < E; e += (W * 32)) {
float s = 0.f;
#pragma unroll
for (int q = 0; q < W; ++q) s += red[q * E + e];
atomicAdd(tile + e, s);
}
__syncthreads();
unsigned* c = cnt + tb * gridDim.y + ng;
if (threadIdx.x == 0) asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], 1;" : "=r"(prev) : "l"(c) : "memory");
__syncthreads();
if (prev != gridDim.x - 1) return;
for (int e = threadIdx.x; e < E; e += (W * 32)) {
const float s = __ldcg(tile + e);
__stcg(tile + e, 0.f);
const int tok = tb * TB + e % TB;
if (tok < m) out[(size_t)tok * N + n0 + e / TB] = __float2bfloat16(s);
}
if (threadIdx.x == 0) *c = 0;
}
template <int TB, int NT, int NS, int W, bool RT, bool EH, int RTEP, int MB>
void launch_rt(const uint4* w, const __nv_bfloat16* x, __nv_bfloat16* o, int m, int n, int k, int nkc, uint32_t base4,
const int* eoff, const int* ecode, const float* edelta, float* ws, unsigned* cnt, const int* pcode,
const float* pdelta, const RtArgs& rt, cudaStream_t s) {
const int upw = k / 64 / (nkc * W);
constexpr int SB = NT * 96 * 16 + TB * 128;
constexpr int RING = W * NS * SB, RED = W * NT * 16 * TB * 4;
constexpr int SMEM = (RING > RED ? RING : RED) + (RT ? W * 16 * TB * 4 : 0) + (EH ? 64 * TB * 4 + 64 * 4 : 0);
static bool init = false;
if (!init) {
cudaFuncSetAttribute(d12b_rt_kernel<TB, NT, NS, W, RT, EH, RTEP, MB>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
if (TB == 16) cudaFuncSetAttribute(d12b_rt_kernel<TB, NT, NS, W, RT, EH, RTEP, MB>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
init = true;
}
launch_pdl(d12b_rt_kernel<TB, NT, NS, W, RT, EH, RTEP, MB>, dim3(nkc, n / (16 * NT) + (RT ? rt.nrt : 0), (m + TB - 1) / TB),
dim3((W + (RT ? 1 : 0) + (EH ? 1 : 0)) * 32), SMEM, s, w, x, o, m, n, k, upw, base4, eoff, ecode, edelta, ws, cnt, pcode, pdelta, rt);
}
}
}
torch::Tensor d12b_mm(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t nkc, int64_t cfg, int64_t base,
torch::Tensor eoff, torch::Tensor ecode, torch::Tensor edelta, torch::Tensor ws,
torch::Tensor cnt, torch::Tensor pcode, torch::Tensor pdelta) {
const int m = x.size(0), k = x.size(1);
TORCH_CHECK(x.is_contiguous() && m <= 32);
const int* pc = pcode.numel() ? pcode.data_ptr<int>() : nullptr;
const float* pd = pdelta.numel() ? pdelta.data_ptr<float>() : nullptr;
auto out = torch::empty({m, n}, x.options());
auto s = at::cuda::getCurrentCUDAStream();
const auto* w = reinterpret_cast<const uint4*>(wp.data_ptr());
const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
auto* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
const uint32_t base4 = (uint32_t)base * 0x01010101u;
auto* c = reinterpret_cast<unsigned*>(cnt.data_ptr<int>());
const int* eo = eoff.data_ptr<int>();
const int* ec = ecode.data_ptr<int>();
const float* ed = edelta.data_ptr<float>();
float* wsp = ws.data_ptr<float>();
#define L(TB_, NT_, NS_, W_) \
case TB_ * 10000 + NT_ * 1000 + NS_ * 10 + W_: d12b::launch<TB_, NT_, NS_, W_>(w, xp, o, m, n, k, nkc, base4, eo, ec, ed, wsp, c, \
TB_ >= 16 ? pc : nullptr, pd, s); break;
switch (cfg) {
L(8, 1, 4, 8) L(16, 2, 4, 8) L(32, 2, 3, 8)
default: TORCH_CHECK(false, "d12b: no instance ", cfg);
}
#undef L
return out;
}
torch::Tensor d12b_rt_mm(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t cfg, int64_t base, torch::Tensor eoff,
torch::Tensor ecode, torch::Tensor edelta, torch::Tensor ws, torch::Tensor cnt,
torch::Tensor pcode, torch::Tensor pdelta, torch::Tensor rwt, int64_t rbase,
torch::Tensor recode, torch::Tensor redelta, torch::Tensor slots, torch::Tensor rcnt,
torch::Tensor bias, torch::Tensor topk_w, torch::Tensor topk_ids, double mult,
double route_scale, double eps) {
const int m = x.size(0), k = x.size(1);
TORCH_CHECK(x.is_contiguous() && m > 8 && m <= 32 && n == 4096 && k == 8192 && slots.numel() >= 8 * 32 * 256);
TORCH_CHECK(topk_w.size(0) == m && topk_ids.size(0) == m && recode.numel() % 128 == 0 && redelta.numel() == recode.numel());
auto out = torch::empty({m, n}, x.options());
auto s = at::cuda::getCurrentCUDAStream();
const auto* w = reinterpret_cast<const uint4*>(wp.data_ptr());
const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
auto* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
const uint32_t base4 = (uint32_t)base * 0x01010101u;
d12b::RtArgs rt;
rt.rw = reinterpret_cast<const uint4*>(rwt.data_ptr());
rt.rbase4 = (uint32_t)rbase * 0x01010101u;
rt.recode = recode.data_ptr<int>(); rt.redelta = redelta.data_ptr<float>(); rt.rpl = (int)(recode.numel() / 32);
rt.slots = slots.data_ptr<float>(); rt.rcnt = reinterpret_cast<unsigned*>(rcnt.data_ptr<int>());
rt.bias = bias.data_ptr<float>(); rt.topk_w = topk_w.data_ptr<float>(); rt.topk_ids = topk_ids.data_ptr<int>();
rt.mult = (float)mult; rt.route_scale = (float)route_scale; rt.eps = (float)eps; rt.nrt = 4;
const int* pc = pcode.numel() ? pcode.data_ptr<int>() : nullptr;
const float* pd = pdelta.numel() ? pdelta.data_ptr<float>() : nullptr;
auto* c = reinterpret_cast<unsigned*>(cnt.data_ptr<int>());
const int* eo = eoff.data_ptr<int>();
const int* ec = ecode.data_ptr<int>();
const float* ed = edelta.data_ptr<float>();
float* wsp = ws.data_ptr<float>();
const int ev = (int)(cfg / 1000000);
cfg %= 1000000;
TORCH_CHECK(ev == 0 || ev == 3 || pc != nullptr);
if (cfg == 160000 + 2000 + 40 + 8) d12b::launch_rt<16, 2, 4, 8, true, false, 16, 1>(w, xp, o, m, n, k, 1, base4, eo, ec, ed, wsp, c, pc, pd, rt, s);
else if (cfg == 320000 + 2000 + 30 + 8 && ev == 0) d12b::launch_rt<32, 2, 3, 8, true, false, 16, 1>(w, xp, o, m, n, k, 1, base4, eo, ec, ed, wsp, c, pc, pd, rt, s);
else if (cfg == 320000 + 2000 + 30 + 8 && ev == 1) d12b::launch_rt<32, 2, 3, 8, true, true, 16, 1>(w, xp, o, m, n, k, 1, base4, eo, ec, ed, wsp, c, pc, pd, rt, s);
else if (cfg == 320000 + 2000 + 30 + 8 && ev == 2) d12b::launch_rt<32, 2, 3, 8, true, true, 4, 1>(w, xp, o, m, n, k, 1, base4, eo, ec, ed, wsp, c, pc, pd, rt, s);
else if (cfg == 320000 + 2000 + 30 + 8 && ev == 3) d12b::launch_rt<32, 2, 3, 8, true, false, 4, 1>(w, xp, o, m, n, k, 1, base4, eo, ec, ed, wsp, c, pc, pd, rt, s);
else if (cfg == 320000 + 2000 + 30 + 8 && ev == 4) d12b::launch_rt<32, 2, 3, 8, true, true, 4, 2>(w, xp, o, m, n, k, 1, base4, eo, ec, ed, wsp, c, pc, pd, rt, s);
else if (cfg == 320000 + 2000 + 30 + 8 && ev == 5) d12b::launch_rt<32, 2, 3, 8, true, true, 16, 2>(w, xp, o, m, n, k, 1, base4, eo, ec, ed, wsp, c, pc, pd, rt, s);
else if (cfg == 320000 + 2000 + 30 + 8 && ev == 6) d12b::launch_rt<32, 2, 3, 8, true, true, 8, 1>(w, xp, o, m, n, k, 1, base4, eo, ec, ed, wsp, c, pc, pd, rt, s);
else if (cfg == 320000 + 2000 + 30 + 8 && ev == 7) d12b::launch_rt<32, 2, 3, 8, true, true, 2, 1>(w, xp, o, m, n, k, 1, base4, eo, ec, ed, wsp, c, pc, pd, rt, s);
else TORCH_CHECK(false, "d12b_rt: no instance ", cfg);
return out;
}
namespace {
namespace d12c {
__device__ __forceinline__ uint64_t evict_first_policy() {
uint64_t p;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
return p;
}
__device__ __forceinline__ void cp16_hint(uint32_t dst, const void* src, uint64_t pol) {
asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "l"(pol) : "memory");
}
__device__ __forceinline__ void cp16_zfill(uint32_t dst, const void* src, int bytes) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wait_group() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint4 lds128(uint32_t a) {
uint4 r;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
return r;
}
__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
uint32_t d;
asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
return d;
}
__device__ __forceinline__ uint32_t hi_lo(uint32_t n, uint32_t base4) {
return ((n << 4) & 0x80808080u) | ((n & 0x07070707u) + base4);
}
__device__ __forceinline__ uint32_t hi_hi(uint32_t n, uint32_t base4) {
return (n & 0x80808080u) | (((n >> 4) & 0x07070707u) + base4);
}
__device__ __forceinline__ void red_v4(float* p, float a, float b, float c, float d) {
asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
template <int TB, int NT, int NS, int W>
__global__ void __launch_bounds__(W * 32, 1)
d12c_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
int m, int N, int K, int units, int smax, uint32_t base4, const int* __restrict__ eoff,
const int* __restrict__ ecode, const float* __restrict__ edelta, float* __restrict__ ws,
unsigned* __restrict__ cnt) {
constexpr int TG = TB / 8, ROWS = W * NT * 16, LD = TB + 4;
constexpr int WB = W * NT * 96 * 16, XB = TB * 128, SB = WB + XB;
extern __shared__ __align__(128) unsigned char smem[];
__shared__ unsigned prev;
const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
const int ng = blockIdx.y, kc = blockIdx.x, nkc = gridDim.x, tb = blockIdx.z;
const int ncta = gridDim.x * gridDim.y, cta = ng * nkc + kc;
const int u_lo = kc * units / nkc, nst = (kc + 1) * units / nkc - u_lo;
const uint64_t pol = evict_first_policy();
const uint32_t ring = (uint32_t)__cvta_generic_to_shared(smem);
const uint4* wsrc = wp + (size_t)cta * (W * NT * 96) + warp * NT * 96 + lane;
const size_t wstep = (size_t)ncta * W * NT * 96;
auto issue_w = [&](int i) {
const uint32_t st = ring + (i % NS) * SB;
const uint4* src = wsrc + (size_t)i * wstep;
#pragma unroll
for (int q = 0; q < NT * 3; ++q) cp16_hint(st + ((warp * NT * 3 + q) * 32 + lane) * 16, src + q * 32, pol);
};
auto issue_x = [&](int i) {
const uint32_t st = ring + (i % NS) * SB;
for (int idx = threadIdx.x; idx < TB * 8; idx += W * 32) {
const int r = idx / 8, c = idx % 8, tok = tb * TB + r;
const bool ok = tok < m;
const __nv_bfloat16* xs = x + (ok ? (size_t)tok * K + (size_t)(u_lo + i) * 64 + c * 8 : 0);
cp16_zfill(st + WB + r * 128 + ((c ^ ((r & 1) << 2)) * 16), xs, ok ? 16 : 0);
}
};
auto issue = [&](int i) { issue_w(i); issue_x(i); };
float acc[NT][TG][4] = {};
#pragma unroll
for (int s = 0; s < NS - 1; ++s) {
if (s < nst) issue_w(s);
commit();
}
pdl_wait();
pdl_trigger();
#pragma unroll
for (int s = 0; s < NS - 1; ++s) {
if (s < nst) issue_x(s);
commit();
}
for (int i = 0; i < nst; ++i) {
wait_group<NS - 2>();
__syncthreads();
if (i + NS - 1 < nst) issue(i + NS - 1);
commit();
const uint32_t st = ring + (i % NS) * SB;
uint4 xr[2][TG];
#pragma unroll
for (int kb = 0; kb < 2; ++kb)
#pragma unroll
for (int j = 0; j < TG; ++j) {
const int r = j * 8 + g, c = kb * 4 + t;
xr[kb][j] = lds128(st + WB + r * 128 + ((c ^ ((r & 1) << 2)) * 16));
}
#pragma unroll
for (int nt = 0; nt < NT; ++nt) {
const uint32_t wa = st + ((warp * NT + nt) * 3 * 32 + lane) * 16;
const uint4 lb0 = lds128(wa), lb1 = lds128(wa + 512), nb = lds128(wa + 1024);
const uint32_t nw[4] = {nb.x, nb.y, nb.z, nb.w};
#pragma unroll
for (int kb = 0; kb < 2; ++kb) {
const uint4 lb = kb ? lb1 : lb0;
const uint32_t lw[4] = {lb.x, lb.y, lb.z, lb.w};
#pragma unroll
for (int jj = 0; jj < 2; ++jj) {
const int q0 = kb * 4 + 2 * jj;
const uint32_t h0 = hi_lo(nw[q0 / 2], base4), h1 = hi_hi(nw[q0 / 2], base4);
const uint32_t a0 = prmt(lw[2 * jj], h0, 0x5140), a1 = prmt(lw[2 * jj], h0, 0x7362);
const uint32_t a2 = prmt(lw[2 * jj + 1], h1, 0x5140), a3 = prmt(lw[2 * jj + 1], h1, 0x7362);
#pragma unroll
for (int j = 0; j < TG; ++j) {
const uint4& xv = xr[kb][j];
mma(acc[nt][j], a0, a1, a2, a3, jj ? xv.z : xv.x, jj ? xv.w : xv.y);
}
}
}
}
}
wait_group<0>();
__syncthreads();
constexpr int LDR = ROWS + 4, NV = ROWS * TB / 4, PER = NV / (W * 32);
float* tile = reinterpret_cast<float*>(smem);
#pragma unroll
for (int nt = 0; nt < NT; ++nt)
#pragma unroll
for (int j = 0; j < TG; ++j) {
const int row = (warp * NT + nt) * 16 + g, tok = j * 8 + 2 * t;
tile[tok * LDR + row] = acc[nt][j][0];
tile[(tok + 1) * LDR + row] = acc[nt][j][1];
tile[tok * LDR + row + 8] = acc[nt][j][2];
tile[(tok + 1) * LDR + row + 8] = acc[nt][j][3];
}
__syncthreads();
{
const int e0 = eoff[cta] * TB, e1 = eoff[cta + 1] * TB;
for (int b = e0; b < e1; b += 4 * W * 32) {
float v[4];
int a[4];
#pragma unroll
for (int q = 0; q < 4; ++q) {
const int idx = b + q * W * 32 + threadIdx.x;
a[q] = -1;
v[q] = 0.f;
if (idx < e1) {
const int e = idx / TB, tl = idx % TB, tok = tb * TB + tl;
if (tok < m) {
const int c = __ldg(ecode + e);
v[q] = __ldg(edelta + e) * __bfloat162float(x[(size_t)tok * K + (c >> 9)]);
a[q] = tl * LDR + (c & 511);
}
}
}
#pragma unroll
for (int q = 0; q < 4; ++q)
if (a[q] >= 0) atomicAdd(&tile[a[q]], v[q]);
}
}
__syncthreads();
const int n0 = ng * ROWS;
auto store4 = [&](int tok, int r4, float4 s) {
if (tb * TB + tok < m) {
__nv_bfloat162 lo = __floats2bfloat162_rn(s.x, s.y), hi = __floats2bfloat162_rn(s.z, s.w);
uint2 u;
u.x = *reinterpret_cast<uint32_t*>(&lo);
u.y = *reinterpret_cast<uint32_t*>(&hi);
*reinterpret_cast<uint2*>(out + (size_t)(tb * TB + tok) * N + n0 + r4) = u;
}
};
if (nkc == 1) {
#pragma unroll
for (int p = 0; p < PER; ++p) {
const int v = p * W * 32 + threadIdx.x, tok = v / (ROWS / 4), r4 = v % (ROWS / 4) * 4;
store4(tok, r4, *reinterpret_cast<const float4*>(tile + tok * LDR + r4));
}
return;
}
float* wt = ws + (size_t)(tb * gridDim.y + ng) * ROWS * TB;
#pragma unroll
for (int p = 0; p < PER; ++p) {
const int v = p * W * 32 + threadIdx.x, tok = v / (ROWS / 4), r4 = v % (ROWS / 4) * 4;
const float4 s = *reinterpret_cast<const float4*>(tile + tok * LDR + r4);
red_v4(wt + tok * ROWS + r4, s.x, s.y, s.z, s.w);
}
__threadfence();
__syncthreads();
unsigned* cp = cnt + tb * gridDim.y + ng;
if (threadIdx.x == 0) asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], 1;" : "=r"(prev) : "l"(cp) : "memory");
__syncthreads();
if (prev != nkc - 1) return;
__threadfence();
float4 r[PER];
#pragma unroll
for (int p = 0; p < PER; ++p) r[p] = __ldcg(reinterpret_cast<const float4*>(wt) + p * W * 32 + threadIdx.x);
#pragma unroll
for (int p = 0; p < PER; ++p) __stcg(reinterpret_cast<float4*>(wt) + p * W * 32 + threadIdx.x, make_float4(0.f, 0.f, 0.f, 0.f));
#pragma unroll
for (int p = 0; p < PER; ++p) {
const int v = p * W * 32 + threadIdx.x;
store4(v / (ROWS / 4), v % (ROWS / 4) * 4, r[p]);
}
if (threadIdx.x == 0) *cp = 0;
}
template <int TB, int NT, int NS, int W>
void launch(const uint4* w, const __nv_bfloat16* x, __nv_bfloat16* o, int m, int n, int k, int nkc, uint32_t base4,
const int* eoff, const int* ecode, const float* edelta, float* ws, unsigned* cnt, cudaStream_t s) {
constexpr int SB = W * NT * 96 * 16 + TB * 128;
constexpr int RING = NS * SB, TILE = (W * NT * 16 + 4) * TB * 4;
constexpr int SMEM = RING > TILE ? RING : TILE;
static bool init = false;
if (!init) {
cudaFuncSetAttribute(d12c_kernel<TB, NT, NS, W>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
init = true;
}
const int units = k / 64;
launch_pdl(d12c_kernel<TB, NT, NS, W>, dim3(nkc, n / (16 * NT * W), (m + TB - 1) / TB), dim3(W * 32), SMEM, s,
w, x, o, m, n, k, units, (units + nkc - 1) / nkc, base4, eoff, ecode, edelta, ws, cnt);
}
}
}
torch::Tensor d12c_mm(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t nkc, int64_t cfg, int64_t base,
torch::Tensor eoff, torch::Tensor ecode, torch::Tensor edelta, torch::Tensor ws,
torch::Tensor cnt) {
const int m = x.size(0), k = x.size(1);
TORCH_CHECK(x.is_contiguous() && m <= 32 && k % 64 == 0);
auto out = torch::empty({m, n}, x.options());
auto s = at::cuda::getCurrentCUDAStream();
const auto* w = reinterpret_cast<const uint4*>(wp.data_ptr());
const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
auto* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
const uint32_t base4 = (uint32_t)base * 0x01010101u;
auto* c = reinterpret_cast<unsigned*>(cnt.data_ptr<int>());
const int* eo = eoff.data_ptr<int>();
const int* ec = ecode.data_ptr<int>();
const float* ed = edelta.data_ptr<float>();
float* wsp = ws.data_ptr<float>();
#define L(TB_, NT_, NS_, W_) \
case TB_ * 10000 + NT_ * 1000 + NS_ * 10 + W_: d12c::launch<TB_, NT_, NS_, W_>(w, xp, o, m, n, k, nkc, base4, eo, ec, ed, wsp, c, s); break;
switch (cfg) {
L(32, 1, 4, 8)
default: TORCH_CHECK(false, "d12c: no instance ", cfg);
}
#undef L
return out;
}
"""

_d12_mod = None


def _d12_ext():
    global _d12_mod
    if _d12_mod is None:
        _d12_mod = load_inline(
            "okc_a269_d12",
            "torch::Tensor dense12_mm(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t nkc, int64_t nt, "
            "int64_t tb, int64_t hoist, int64_t base, torch::Tensor eoff, torch::Tensor ecode, torch::Tensor edelta, "
            "torch::Tensor ws, torch::Tensor cnt, torch::Tensor pcode, torch::Tensor pdelta);\n"
            "torch::Tensor d12b_mm(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t nkc, int64_t cfg, "
            "int64_t base, torch::Tensor eoff, torch::Tensor ecode, torch::Tensor edelta, torch::Tensor ws, "
            "torch::Tensor cnt, torch::Tensor pcode, torch::Tensor pdelta);\n"
            "torch::Tensor d12c_mm(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t nkc, int64_t cfg, "
            "int64_t base, torch::Tensor eoff, torch::Tensor ecode, torch::Tensor edelta, torch::Tensor ws, "
            "torch::Tensor cnt);\n"
            "torch::Tensor dense12_ssq(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t base, torch::Tensor eoff, "
            "torch::Tensor ecode, torch::Tensor edelta, torch::Tensor ws, torch::Tensor cnt, torch::Tensor nw, "
            "torch::Tensor ssq, torch::Tensor pcode, torch::Tensor pdelta);\nvoid d12_carveout(int64_t c);\n"
            "void dense12_qkv_part(torch::Tensor x, torch::Tensor wp, torch::Tensor out, int64_t part, int64_t base, "
            "torch::Tensor eoff, torch::Tensor ecode, torch::Tensor edelta, torch::Tensor ws, torch::Tensor cnt, "
            "torch::Tensor pcode, torch::Tensor pdelta, torch::Tensor a);\n"
            "torch::Tensor d12b_rt_mm(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t cfg, int64_t base, "
            "torch::Tensor eoff, torch::Tensor ecode, torch::Tensor edelta, torch::Tensor ws, torch::Tensor cnt, "
            "torch::Tensor pcode, torch::Tensor pdelta, torch::Tensor rwt, int64_t rbase, "
            "torch::Tensor recode, torch::Tensor redelta, torch::Tensor slots, torch::Tensor rcnt, torch::Tensor bias, "
            "torch::Tensor topk_w, torch::Tensor topk_ids, double mult, double route_scale, double eps);",
            cuda_sources=D12_SRC.replace("PDL_FNS", _PDL_FNS),
            functions=["dense12_mm", "d12b_mm", "d12c_mm", "dense12_ssq", "d12_carveout", "dense12_qkv_part", "d12b_rt_mm"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
    return _d12_mod



D12_CARVE = 35
_d12_ext().d12_carveout(D12_CARVE)
D12_MIN_M, D12_MAX_M = 1, 32
D12_PLAN = {
    ("qkv_gate", 8): ("a", 8, 1, 0, 8, 2),
    ("pooler", 8): ("a", 8, 1, 0, 8, 1),
    ("o", 8): ("a", 8, 1, 0, 8, 1),
    ("qkv_gate", 16): ("a", 16, 1, 0, 8, 2),
    ("pooler", 16): ("b", 16, 2, 4, 8, 1),
    ("unpooler", 16): ("a", 16, 2, 0, 8, 1),
    ("qkv_gate", 32): ("c", 32, 1, 4, 8, 14),
    ("pooler", 32): ("b", 32, 2, 3, 8, 1),
    ("unpooler", 32): ("c", 32, 1, 4, 8, 4),
}


UB_SRC = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <vector>
PDL_FNS
namespace {
namespace ub {
__device__ __forceinline__ uint64_t evict_first_policy() {
uint64_t p;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
return p;
}
__device__ __forceinline__ void cp16_hint(uint32_t dst, const void* src, uint64_t pol) {
asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "l"(pol) : "memory");
}
__device__ __forceinline__ void cp16_zfill(uint32_t dst, const void* src, int bytes) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wait_group() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint4 lds128(uint32_t a) {
uint4 r;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
return r;
}
__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
uint32_t d;
asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
return d;
}
__device__ __forceinline__ uint32_t hi_lo(uint32_t n, uint32_t base4) {
return ((n << 4) & 0x80808080u) | ((n & 0x07070707u) + base4);
}
__device__ __forceinline__ uint32_t hi_hi(uint32_t n, uint32_t base4) {
return (n & 0x80808080u) | (((n >> 4) & 0x07070707u) + base4);
}
__device__ __forceinline__ void red_v4(float* p, float a, float b, float c, float d) {
asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
__device__ __forceinline__ float rbf(float a) { return __bfloat162float(__float2bfloat16_rn(a)); }
__device__ __forceinline__ float2 bf2f(uint32_t u) {
return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
}
__device__ __forceinline__ uint32_t f2bf(float a, float b) {
__nv_bfloat162 h = __floats2bfloat162_rn(a, b);
return *reinterpret_cast<uint32_t*>(&h);
}
constexpr int H = 8192, MAXT = 32;
__device__ __forceinline__ unsigned arrive(unsigned* c) {
unsigned old;
asm volatile("atom.add.release.gpu.u32 %0, [%1], 1;" : "=r"(old) : "l"(c) : "memory");
return old;
}
__device__ __forceinline__ void wait_until(const unsigned* c, unsigned target) {
unsigned v;
do {
asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(v) : "l"(c) : "memory");
} while ((int)(v - target) < 0);
}
template <int TB, int NS, int W, int NKC, int NCOPY>
__global__ void __launch_bounds__(W * 32, 1)
ub_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, int m, int K, int units, uint32_t base4,
const int* __restrict__ eoff, const int* __restrict__ ecode, const float* __restrict__ edelta,
const float* __restrict__ stream, __nv_bfloat16* __restrict__ out, float* __restrict__ new_stream,
const __nv_bfloat16* __restrict__ post_w, const __nv_bfloat16* __restrict__ pre_w,
const float* __restrict__ alpha, const float* __restrict__ beta, float post_eps, float pre_eps,
float* __restrict__ mom, unsigned* __restrict__ cnt, float* __restrict__ ws, float* __restrict__ esc_ws,
const int4* __restrict__ etab, const int* __restrict__ ecount, int nmax, int emode) {
constexpr int NT = 1, TG = TB / 8, ROWS = W * NT * 16, LDR = ROWS + 4;
constexpr int WB = W * NT * 96 * 16, XB = TB * 128, SB = WB + XB;
constexpr int CR = ROWS / NKC;
constexpr int TPT = CR / 4;
constexpr int ET = TB * TPT;
constexpr int EPT = (ET + W * 32 - 1) / (W * 32);
static_assert((TPT & (TPT - 1)) == 0 && TPT <= 32, "epilogue mapping");
extern __shared__ __align__(128) unsigned char smem[];
__shared__ __align__(16) float tot[MAXT][4];
__shared__ unsigned s_old;
const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
constexpr int NG = H / (16 * W), ER = 2, NE = ER * NKC, NGE = NG / NE;
const int er = emode ? ER : 0;
unsigned* ecnt = cnt + 1 + NG;
if ((int)blockIdx.y < er) {
constexpr int KE = 4096 / NE;
const int e = blockIdx.y * NKC + blockIdx.x, n = ecount[e];
int4* tab = reinterpret_cast<int4*>(smem + TB * KE * 2);
for (int i = threadIdx.x; i < n; i += W * 32) tab[i] = __ldg(etab + (size_t)e * nmax + i);
pdl_wait();
pdl_trigger();
for (int idx = threadIdx.x; idx < TB * KE / 8; idx += W * 32) {
const int r = idx / (KE / 8), c = idx % (KE / 8);
const bool ok = r < m;
cp16_zfill((uint32_t)__cvta_generic_to_shared(smem) + idx * 16, x + (ok ? (size_t)r * K + e * KE + c * 8 : 0), ok ? 16 : 0);
}
commit();
wait_group<0>();
__syncthreads();
const __nv_bfloat16* xs = reinterpret_cast<const __nv_bfloat16*>(smem);
constexpr int U = 8;
for (int b = 0; b < n * (TB / 4); b += U * W * 32) {
#pragma unroll
for (int q = 0; q < U; ++q) {
const int idx = b + q * W * 32 + threadIdx.x;
if (idx < n * (TB / 4)) {
const int4 t = tab[idx / (TB / 4)];
const int t0 = idx % (TB / 4) * 4;
const float d = __int_as_float(t.z);
red_v4(esc_ws + (size_t)t.y * TB + t0, d * __bfloat162float(xs[t0 * KE + t.x]),
d * __bfloat162float(xs[(t0 + 1) * KE + t.x]), d * __bfloat162float(xs[(t0 + 2) * KE + t.x]),
d * __bfloat162float(xs[(t0 + 3) * KE + t.x]));
}
}
}
__syncthreads();
if (threadIdx.x == 0) {
__threadfence();
asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(ecnt) : "memory");
}
return;
}
const int ng = blockIdx.y - er, kc = blockIdx.x, nkc = NKC;
const int ncta = NKC * NG, cta = ng * nkc + kc;
__shared__ unsigned s_gt, s_ep;
if (emode == 2 && threadIdx.x == 32) s_ep = *reinterpret_cast<volatile unsigned*>(cnt) / ncta;
float4* esc_s = reinterpret_cast<float4*>(smem + 17408);
const int u_lo = kc * units / nkc, nst = (kc + 1) * units / nkc - u_lo;
const uint64_t pol = evict_first_policy();
const uint32_t ring = (uint32_t)__cvta_generic_to_shared(smem);
const uint4* wsrc = wp + (size_t)cta * (W * NT * 96) + warp * NT * 96 + lane;
const size_t wstep = (size_t)ncta * W * NT * 96;
auto issue_w = [&](int i) {
const uint32_t st = ring + (i % NS) * SB;
const uint4* src = wsrc + (size_t)i * wstep;
#pragma unroll
for (int q = 0; q < NT * 3; ++q) cp16_hint(st + ((warp * NT * 3 + q) * 32 + lane) * 16, src + q * 32, pol);
};
auto issue_x = [&](int i) {
const uint32_t st = ring + (i % NS) * SB;
for (int idx = threadIdx.x; idx < TB * 8; idx += W * 32) {
const int r = idx / 8, c = idx % 8;
const bool ok = r < m;
const __nv_bfloat16* xs = x + (ok ? (size_t)r * K + (size_t)(u_lo + i) * 64 + c * 8 : 0);
cp16_zfill(st + WB + r * 128 + ((c ^ ((r & 1) << 2)) * 16), xs, ok ? 16 : 0);
}
};
auto issue = [&](int i) { issue_w(i); issue_x(i); };
int e_tok[EPT], e_col[EPT];
bool e_on[EPT];
float4 sv[EPT], av[EPT], bv[EPT];
uint2 pw[EPT], qw[EPT];
#pragma unroll
for (int p = 0; p < EPT; ++p) {
const int it = p * W * 32 + threadIdx.x;
e_tok[p] = it / TPT;
e_col[p] = ng * ROWS + kc * CR + (it % TPT) * 4;
e_on[p] = it < ET && e_tok[p] < m;
sv[p] = av[p] = bv[p] = make_float4(0.f, 0.f, 0.f, 0.f);
pw[p] = qw[p] = make_uint2(0, 0);
if (e_on[p]) {
sv[p] = __ldg(reinterpret_cast<const float4*>(stream + (size_t)e_tok[p] * H + e_col[p]));
av[p] = __ldg(reinterpret_cast<const float4*>(alpha + e_col[p]));
bv[p] = __ldg(reinterpret_cast<const float4*>(beta + e_col[p]));
pw[p] = __ldg(reinterpret_cast<const uint2*>(post_w + e_col[p]));
qw[p] = __ldg(reinterpret_cast<const uint2*>(pre_w + e_col[p]));
}
}
float acc[NT][TG][4] = {};
#pragma unroll
for (int s = 0; s < NS - 1; ++s) {
if (s < nst) issue_w(s);
commit();
}
pdl_wait();
pdl_trigger();
#pragma unroll
for (int s = 0; s < NS - 1; ++s) {
if (s < nst) issue_x(s);
commit();
}
for (int i = 0; i < nst; ++i) {
wait_group<NS - 2>();
__syncthreads();
if (i + NS - 1 < nst) issue(i + NS - 1);
commit();
const uint32_t st = ring + (i % NS) * SB;
uint4 xr[2][TG];
#pragma unroll
for (int kb = 0; kb < 2; ++kb)
#pragma unroll
for (int j = 0; j < TG; ++j) {
const int r = j * 8 + g, c = kb * 4 + t;
xr[kb][j] = lds128(st + WB + r * 128 + ((c ^ ((r & 1) << 2)) * 16));
}
#pragma unroll
for (int nt = 0; nt < NT; ++nt) {
const uint32_t wa = st + ((warp * NT + nt) * 3 * 32 + lane) * 16;
const uint4 lb0 = lds128(wa), lb1 = lds128(wa + 512), nb = lds128(wa + 1024);
const uint32_t nw[4] = {nb.x, nb.y, nb.z, nb.w};
#pragma unroll
for (int kb = 0; kb < 2; ++kb) {
const uint4 lb = kb ? lb1 : lb0;
const uint32_t lw[4] = {lb.x, lb.y, lb.z, lb.w};
#pragma unroll
for (int jj = 0; jj < 2; ++jj) {
const int q0 = kb * 4 + 2 * jj;
const uint32_t h0 = hi_lo(nw[q0 / 2], base4), h1 = hi_hi(nw[q0 / 2], base4);
const uint32_t a0 = prmt(lw[2 * jj], h0, 0x5140), a1 = prmt(lw[2 * jj], h0, 0x7362);
const uint32_t a2 = prmt(lw[2 * jj + 1], h1, 0x5140), a3 = prmt(lw[2 * jj + 1], h1, 0x7362);
#pragma unroll
for (int j = 0; j < TG; ++j) {
const uint4& xv = xr[kb][j];
mma(acc[nt][j], a0, a1, a2, a3, jj ? xv.z : xv.x, jj ? xv.w : xv.y);
}
}
}
}
}
wait_group<0>();
__syncthreads();
float* tile = reinterpret_cast<float*>(smem);
#pragma unroll
for (int nt = 0; nt < NT; ++nt)
#pragma unroll
for (int j = 0; j < TG; ++j) {
const int row = (warp * NT + nt) * 16 + g, tok = j * 8 + 2 * t;
tile[tok * LDR + row] = acc[nt][j][0];
tile[(tok + 1) * LDR + row] = acc[nt][j][1];
tile[tok * LDR + row + 8] = acc[nt][j][2];
tile[(tok + 1) * LDR + row + 8] = acc[nt][j][3];
}
__syncthreads();
if (emode == 0) {
const int e0 = eoff[cta] * TB, e1 = eoff[cta + 1] * TB;
for (int b = e0; b < e1; b += 4 * W * 32) {
float v[4];
int a[4];
#pragma unroll
for (int q = 0; q < 4; ++q) {
const int idx = b + q * W * 32 + threadIdx.x;
a[q] = -1;
v[q] = 0.f;
if (idx < e1) {
const int e = idx / TB, tl = idx % TB;
if (tl < m) {
const int c = __ldg(ecode + e);
v[q] = __ldg(edelta + e) * __bfloat162float(x[(size_t)tl * K + (c >> 9)]);
a[q] = tl * LDR + (c & 511);
}
}
}
#pragma unroll
for (int q = 0; q < 4; ++q)
if (a[q] >= 0) atomicAdd(&tile[a[q]], v[q]);
}
}
constexpr int SLAB = TB * CR;
float* slabs = ws + (size_t)ng * NKC * NKC * SLAB;
{
__syncthreads();
unsigned ef = 0;
for (int q = 0; q < NKC; ++q) {
if (q == kc) continue;
for (int v = threadIdx.x; v < SLAB / 4; v += W * 32) {
const int tok = v / (CR / 4), c4 = v % (CR / 4) * 4;
__stcg(reinterpret_cast<float4*>(slabs + ((size_t)q * NKC + kc) * SLAB) + v,
*reinterpret_cast<const float4*>(tile + tok * LDR + q * CR + c4));
}
}
if (emode == 2 && threadIdx.x == 32) {
const unsigned target = (s_ep + 1) * NE;
do asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(ef) : "l"(ecnt) : "memory");
while ((int)(ef - target) < 0);
}
__syncthreads();
if (threadIdx.x == 0) s_gt = (arrive(cnt + 1 + ng) / NKC + 1) * NKC;
float4 ev = make_float4(0.f, 0.f, 0.f, 0.f);
float4* eg = reinterpret_cast<float4*>(esc_ws + (size_t)(ng * ROWS + kc * CR) * TB) + threadIdx.x;
if (emode == 2 && threadIdx.x < CR * TB / 4) ev = __ldcg(eg);
if (threadIdx.x == 0) wait_until(cnt + 1 + ng, s_gt);
__syncthreads();
if (emode == 2) {
if (threadIdx.x < CR * TB / 4) {
esc_s[threadIdx.x] = ev;
__stcg(eg, make_float4(0.f, 0.f, 0.f, 0.f));
}
__syncthreads();
}
}
float val[EPT][4], res[EPT][4], m4[EPT][4];
#pragma unroll
for (int p = 0; p < EPT; ++p) {
const int it = p * W * 32 + threadIdx.x;
float f[4] = {0.f, 0.f, 0.f, 0.f};
if (it < ET) {
const int c4 = (it % TPT) * 4;
#pragma unroll
for (int q = 0; q < NKC; ++q) {
const float4 v = q == kc ? *reinterpret_cast<const float4*>(tile + e_tok[p] * LDR + kc * CR + c4)
: __ldcg(reinterpret_cast<const float4*>(slabs + ((size_t)kc * NKC + q) * SLAB +
e_tok[p] * CR + c4));
f[0] += v.x; f[1] += v.y; f[2] += v.z; f[3] += v.w;
}
if (emode == 2) {
const float* es = reinterpret_cast<const float*>(esc_s);
#pragma unroll
for (int c = 0; c < 4; ++c) f[c] += es[(c4 + c) * TB + e_tok[p]];
}
}
const float sva[4] = {sv[p].x, sv[p].y, sv[p].z, sv[p].w}, ava[4] = {av[p].x, av[p].y, av[p].z, av[p].w};
const float bva[4] = {bv[p].x, bv[p].y, bv[p].z, bv[p].w};
const float2 w0 = bf2f(pw[p].x), w1 = bf2f(pw[p].y);
const float wv[4] = {w0.x, w0.y, w1.x, w1.y};
float s_b = 0.f, s_r = 0.f, s_x = 0.f, s_s = 0.f;
#pragma unroll
for (int e = 0; e < 4; ++e) {
val[p][e] = rbf(rbf(f[e]) * wv[e]);
res[p][e] = ava[e] * sva[e];
const float sb = bva[e] * val[p][e];
s_b = fmaf(val[p][e], val[p][e], s_b);
s_r = fmaf(res[p][e], res[p][e], s_r);
s_x = fmaf(res[p][e], sb, s_x);
s_s = fmaf(sb, sb, s_s);
}
if (!e_on[p]) s_b = s_r = s_x = s_s = 0.f;
#pragma unroll
for (int o = TPT / 2; o; o >>= 1) {
s_b += __shfl_xor_sync(0xffffffffu, s_b, o);
s_r += __shfl_xor_sync(0xffffffffu, s_r, o);
s_x += __shfl_xor_sync(0xffffffffu, s_x, o);
s_s += __shfl_xor_sync(0xffffffffu, s_s, o);
}
m4[p][0] = s_b; m4[p][1] = s_r; m4[p][2] = s_x; m4[p][3] = s_s;
}
if (emode != 2) {
if (threadIdx.x == 0) s_old = *reinterpret_cast<volatile unsigned*>(cnt);
__syncthreads();
}
const unsigned epoch = emode == 2 ? s_ep : s_old / ncta;
float* mbuf = mom + (size_t)(epoch & 1) * NCOPY * MAXT * 4;
#pragma unroll
for (int p = 0; p < EPT; ++p)
if (e_on[p] && threadIdx.x % TPT == 0)
red_v4(mbuf + ((ng % NCOPY) * MAXT + e_tok[p]) * 4, m4[p][0], m4[p][1], m4[p][2], m4[p][3]);
__syncthreads();
if (threadIdx.x == 0) wait_until(cnt, (arrive(cnt) / ncta + 1) * ncta);
__syncthreads();
for (int i = threadIdx.x; i < TB * 4; i += W * 32) {
const int tok = i / 4, c = i % 4;
float s = 0.f;
#pragma unroll
for (int q = 0; q < NCOPY; ++q) s += __ldcg(mbuf + (q * MAXT + tok) * 4 + c);
tot[tok][c] = s;
}
__syncthreads();
if (cta == 0) {
float* nb = mom + (size_t)((epoch + 1) & 1) * NCOPY * MAXT * 4;
for (int i = threadIdx.x; i < NCOPY * MAXT * 4; i += W * 32) __stcg(nb + i, 0.f);
}
#pragma unroll
for (int p = 0; p < EPT; ++p) {
if (!e_on[p]) continue;
constexpr float inv = 1.0f / H;
const float4 tt = *reinterpret_cast<const float4*>(tot[e_tok[p]]);
const float post_rstd = rsqrtf(tt.x * inv + post_eps);
const float pre_sum = fmaf(post_rstd, fmaf(post_rstd, tt.w, 2.0f * tt.z), tt.y);
const float pre_rstd = rsqrtf(fmaxf(pre_sum, 0.0f) * inv + pre_eps);
const float bva[4] = {bv[p].x, bv[p].y, bv[p].z, bv[p].w};
const float2 q0 = bf2f(qw[p].x), q1 = bf2f(qw[p].y);
const float qv[4] = {q0.x, q0.y, q1.x, q1.y};
float up[4];
#pragma unroll
for (int e = 0; e < 4; ++e) up[e] = fmaf(bva[e], rbf(val[p][e] * post_rstd), res[p][e]);
const size_t o = (size_t)e_tok[p] * H + e_col[p];
*reinterpret_cast<float4*>(new_stream + o) = make_float4(up[0], up[1], up[2], up[3]);
*reinterpret_cast<uint2*>(out + o) = make_uint2(f2bf(up[0] * pre_rstd * qv[0], up[1] * pre_rstd * qv[1]),
f2bf(up[2] * pre_rstd * qv[2], up[3] * pre_rstd * qv[3]));
}
}
template <int TB, int NS, int W, int NKC, int NCOPY>
void launch(const uint4* w, const __nv_bfloat16* x, int m, int k, uint32_t base4, const int* eoff, const int* ecode,
const float* edelta, const float* stream, __nv_bfloat16* out, float* ns, const __nv_bfloat16* pw,
const __nv_bfloat16* qw, const float* al, const float* be, float pe, float qe, float* mom, unsigned* cnt,
float* ws, float* esc_ws, const int4* etab, const int* ecount, int nmax, int emode, cudaStream_t s) {
constexpr int SB = W * 96 * 16 + TB * 128;
constexpr int RING = NS * SB, TILE = (W * 16 + 4) * TB * 4;
constexpr int SMEM = RING > TILE ? RING : TILE;
auto kfn = ub_kernel<TB, NS, W, NKC, NCOPY>;
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(NKC, H / (16 * W) + (emode ? 2 : 0), 1);
cfg.blockDim = dim3(W * 32);
cfg.dynamicSmemBytes = SMEM;
cfg.stream = s;
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
static bool init = [&] {
cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
int per_sm = 0, sms = 0, dev = 0;
C10_CUDA_CHECK(cudaGetDevice(&dev));
C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kfn, W * 32, SMEM));
TORCH_CHECK(per_sm * sms >= (int)(cfg.gridDim.x * cfg.gridDim.y), "ub: only ", per_sm * sms,
" CTAs fit, need ", cfg.gridDim.x * cfg.gridDim.y);
return true;
}();
(void)init;
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kfn, w, x, m, k, k / 64, base4, eoff, ecode, edelta, stream, out, ns, pw, qw,
al, be, pe, qe, mom, cnt, ws, esc_ws, etab, ecount, nmax, emode));
}
}
}
std::vector<torch::Tensor> ub_run(torch::Tensor x, torch::Tensor wp, int64_t base, torch::Tensor eoff,
torch::Tensor ecode, torch::Tensor edelta, torch::Tensor stream, torch::Tensor post_w,
torch::Tensor pre_w, torch::Tensor alpha, torch::Tensor beta, double post_eps,
double pre_eps, torch::Tensor mom, torch::Tensor cnt, torch::Tensor ws,
torch::Tensor esc_ws, torch::Tensor etab, torch::Tensor ecount, int64_t emode) {
const int m = x.size(0), k = x.size(1);
TORCH_CHECK(m <= ub::MAXT && k == 4096 && stream.size(1) == ub::H && x.is_contiguous(), "ub: shape");
auto out = torch::empty({m, ub::H}, stream.options().dtype(torch::kBFloat16));
auto ns = torch::empty({m, ub::H}, stream.options());
ub::launch<32, 3, 8, 4, 16>(reinterpret_cast<const uint4*>(wp.data_ptr()),
reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), m, k, (uint32_t)base * 0x01010101u,
eoff.data_ptr<int>(), ecode.data_ptr<int>(), edelta.data_ptr<float>(),
stream.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
ns.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(post_w.data_ptr()),
reinterpret_cast<const __nv_bfloat16*>(pre_w.data_ptr()), alpha.data_ptr<float>(),
beta.data_ptr<float>(), (float)post_eps, (float)pre_eps, mom.data_ptr<float>(),
reinterpret_cast<unsigned*>(cnt.data_ptr<int>()), ws.data_ptr<float>(),
esc_ws.data_ptr<float>(), reinterpret_cast<const int4*>(etab.data_ptr<int>()),
ecount.data_ptr<int>(), (int)etab.size(1), (int)emode, at::cuda::getCurrentCUDAStream());
return {out, ns};
}
"""
UB_MIN_TOKENS, UB_MAX_TOKENS = 17, 32
UB_EMODE = 2
_ub_mod = None


def _ub_ext():
    global _ub_mod
    if _ub_mod is None:
        _ub_mod = load_inline(
            "okc_a148_ub_esc_v1_a207lfeaep",
            "std::vector<torch::Tensor> ub_run(torch::Tensor x, torch::Tensor wp, int64_t base, torch::Tensor eoff, "
            "torch::Tensor ecode, torch::Tensor edelta, torch::Tensor stream, torch::Tensor post_w, "
            "torch::Tensor pre_w, torch::Tensor alpha, torch::Tensor beta, double post_eps, double pre_eps, "
            "torch::Tensor mom, torch::Tensor cnt, torch::Tensor ws, torch::Tensor esc_ws, torch::Tensor etab, torch::Tensor ecount, int64_t emode);",
            cuda_sources=UB_SRC.replace("PDL_FNS", _PDL_FNS), functions=["ub_run"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
    return _ub_mod


_ub_ext()


def _ub_state(op, device):
    """The fused unpool + boundary's gates and norm weights (SGLang's cached BF16 / FP32 forms) and its scratch: the
    moments (zeroed, parity-buffered), monotone counters (grid, then 64 row groups) and the K-chunk slabs."""
    if D12_PLAN.get(("unpooler", 32)) != ("c", 32, 1, 4, 8, 4):
        return None
    op._ensure_cached_weights(torch.bfloat16)
    if not (op.jit_selected() and op._post_norm_is_input_scale and op._use_residual_gate
            and op._post_norm.has_weight and op._pre_norm.has_weight):
        return None
    return {
        "post_w": op._cc_post_weight.to(torch.bfloat16).contiguous(),
        "pre_w": op._cc_pre_weight.to(torch.bfloat16).contiguous(),
        "alpha": op._cc_alpha.float().reshape(-1).expand(HIDDEN).contiguous(),
        "beta": op._cc_beta.float().reshape(-1).expand(HIDDEN).contiguous(),
        "eps": (op._post_norm.eps, op._pre_norm.eps),
        "mom": torch.zeros(2 * 16 * 32 * 4, dtype=torch.float32, device=device),
        "cnt": torch.zeros(1 + 64 + 8, dtype=torch.int32, device=device),
        "esc_ws": torch.zeros(32 * HIDDEN, dtype=torch.float32, device=device),
        "ws": torch.empty(64 * 4 * 4 * 32 * 32, dtype=torch.float32, device=device),
    }


def _ub_etab(entry, ne=8, k=4096, rows=128, nkc=4):
    """The unpooler's escapes per escape CTA (K range of k / ne): int32 [ne][nmax][4] {k - k0, column, FP32 delta
    bits, 0}, zero-padded, and their counts [ne], or None if a CTA's table outgrows its smem (then no fused ub)."""
    _, _, _, (eoff, ecode, edelta) = entry
    nesc = int(eoff[-1])
    keys = torch.repeat_interleave(torch.arange(eoff.numel() - 1, device=eoff.device), eoff.diff().long())
    kk, col = ecode[:nesc] >> 9, (keys // nkc) * rows + (ecode[:nesc] & 511)
    e = kk // (k // ne)
    counts = torch.bincount(e, minlength=ne)
    nmax = max(4, (int(counts.max()) + 3) // 4 * 4) if nesc else 4
    if nmax * 16 > 16384:
        return None
    etab = torch.zeros(ne, nmax, 4, dtype=torch.int32, device=eoff.device)
    order = torch.argsort(e, stable=True)
    slot = torch.arange(nesc, device=eoff.device) - torch.repeat_interleave(torch.cumsum(counts, 0) - counts, counts)
    eo = e[order]
    etab[eo, slot, 0] = (kk - e * (k // ne))[order].int()
    etab[eo, slot, 1] = col[order].int()
    etab[eo, slot, 2] = edelta[:nesc].contiguous().view(torch.int32)[order]
    return {"etab": etab.contiguous(), "ecount": counts.int().contiguous()}


def _unpool_boundary(x, stream, state):
    """(next attention input, new stream) = the post-FFN boundary of x @ unpooler.T, in one launch."""
    _, lay, base, (eoff, ecode, edelta) = state["d12"][("unpooler", 32)]
    u = state["ub"]
    out, new_stream = _ub_ext().ub_run(x.contiguous(), lay, base, eoff, ecode, edelta, stream.contiguous(),
                                       u["post_w"], u["pre_w"], u["alpha"], u["beta"], u["eps"][0], u["eps"][1],
                                       u["mom"], u["cnt"], u["ws"], u["esc_ws"],
                                       u["etab"], u["ecount"], UB_EMODE)
    return out, new_stream


def _pack12(w):
    """w [N, K] BF16 -> (parts uint8 [N/16, K/64, 3, 32, 16], base, escape rows, escape ks, FP32 deltas), or None
    if more than 0.5% of the weights fall outside the best 16-binade window. parts 0/1 are the low bytes of k-blocks
    2u and 2u + 1 in A-fragment order, part 2 the lane's 32 codes (nibble v at byte (v / 8) * 4 + v % 4, bit
    4 * ((v / 4) % 2))."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    sign, e7, low = bits >> 15, (bits >> 8) & 0x7F, bits & 0xFF
    hist = torch.bincount(e7.flatten(), minlength=128)
    base = int(torch.stack([hist[b:b + 8].sum() for b in range(121)]).argmax())
    idx = e7 - base
    esc = (idx < 0) | (idx > 7)
    if int(esc.sum()) > 0.005 * w.numel():
        return None
    idx = torch.where(esc, torch.zeros_like(idx), idx)
    code = (sign << 3) | idx
    dec_bits = (sign << 15) | ((base + idx) << 8) | low
    dec = torch.where(dec_bits >= 32768, dec_bits - 65536, dec_bits).to(torch.int16).view(torch.bfloat16)
    er, ek = esc.nonzero(as_tuple=True)
    delta = w[er, ek].float() - dec[er, ek].float()
    bad = (delta.double() + dec[er, ek].double()) != w[er, ek].double()
    n0 = er.numel()
    if bool(bad.any()):
        br, bk = er[bad], ek[bad]
        delta[bad] = -dec[br, bk].float()
        er, ek, delta = torch.cat([er, br]), torch.cat([ek, bk]), torch.cat([delta, w[br, bk].float()])
    chk = dec.double()
    chk.index_put_((er[:n0], ek[:n0]), delta[:n0].double(), accumulate=True)
    chk.index_put_((er[n0:], ek[n0:]), delta[n0:].double(), accumulate=True)
    if not (torch.equal(chk, w.double()) and torch.equal(chk.to(torch.bfloat16).view(torch.int16), w.view(torch.int16))):
        return None
    lowf = _frag(low.to(torch.uint8)).reshape(n // 16, k // 64, 2, 32, 16).permute(0, 1, 3, 2, 4)
    codef = _frag(code.to(torch.uint8)).reshape(n // 16, k // 64, 2, 32, 16).permute(0, 1, 3, 2, 4)
    lowf = lowf.reshape(n // 16, k // 64, 32, 32)
    codef = codef.reshape(n // 16, k // 64, 32, 4, 2, 4)
    nib = (codef[..., 0, :] | (codef[..., 1, :] << 4)).reshape(n // 16, k // 64, 32, 16)
    parts = torch.stack([lowf[..., :16], lowf[..., 16:], nib], 2)
    return parts.contiguous(), base, er.to(torch.int32), ek.to(torch.int32), delta.contiguous()


def _k_ranges(units, nkc):
    return [(kc * units // nkc, (kc + 1) * units // nkc) for kc in range(nkc)]


def _esc_table(n, k, er, ek, delta, rows, nkc, shift):
    """Escapes grouped by CTA key ng * nkc + kc (ng: group of `rows` rows, kc: K chunk as _k_ranges);
    code = k << shift | row in the group. -> (offsets [keys + 1], codes, deltas)."""
    ng, rl = er // rows, er % rows
    bounds = torch.tensor([hi for _, hi in _k_ranges(k // 64, nkc)], device=er.device)
    kc = torch.searchsorted(bounds, (ek // 64).contiguous(), right=True)
    key = (ng * nkc + kc).long()
    order = torch.argsort(key, stable=True)
    nkeys = n // rows * nkc
    eoff = torch.zeros(nkeys + 1, dtype=torch.int32, device=er.device)
    eoff[1:] = torch.cumsum(torch.bincount(key, minlength=nkeys), 0).to(torch.int32)
    if er.numel() == 0:
        return eoff, torch.zeros(1, dtype=torch.int32, device=er.device), torch.zeros(1, device=er.device)
    return eoff, ((ek << shift) + rl)[order].to(torch.int32).contiguous(), delta[order].contiguous()


D12B_PAD = (32,)


def _esc_pad(eoff, ecode, edelta, per):
    """(codes [keys * per], deltas): each key's first `per` escapes of _esc_table's, padded with code -1."""
    keys = eoff.numel() - 1
    pc = torch.full((keys, per), -1, dtype=torch.int32, device=eoff.device)
    pd = torch.zeros((keys, per), dtype=torch.float32, device=eoff.device)
    cnt = (eoff[1:] - eoff[:-1]).long()
    if int(eoff[-1]) > 0:
        key = torch.repeat_interleave(torch.arange(keys, device=eoff.device), cnt)
        slot = torch.arange(key.numel(), device=eoff.device) - eoff[:-1].long()[key]
        keep = slot < per
        pc[key[keep], slot[keep]] = ecode[: key.numel()][keep]
        pd[key[keep], slot[keep]] = edelta[: key.numel()][keep]
    return pc.reshape(-1).contiguous(), pd.reshape(-1).contiguous()


def _d12_layout(parts, kind, nt, warps, nkc, tb=0):
    """The packed weights in the order kernel `kind` streams them."""
    ntiles, units = parts.shape[:2]
    if kind == "a":
        if nt == 1 and nkc == 2 and warps == 8 and tb == 16:
            ntl, units = parts.shape[:2]
            return parts.view(ntl, 2, warps, units // (2 * warps), *parts.shape[2:]).permute(3, 0, 1, 2, 4, 5, 6).contiguous()
        return parts
    if kind == "b":
        p = parts.view(ntiles // nt, nt, nkc, warps, units // (nkc * warps), 3, 32, 16)
        return p.permute(4, 0, 2, 3, 1, 5, 6, 7).contiguous()
    rows_t = nt * warps
    ng_n = ntiles // rows_t
    out = torch.zeros(((units + nkc - 1) // nkc, ng_n * nkc, rows_t, 3, 32, 16), dtype=torch.uint8,
                      device=parts.device)
    p = parts.view(ng_n, rows_t, units, 3, 32, 16)
    for kc, (lo, hi) in enumerate(_k_ranges(units, nkc)):
        out[: hi - lo, kc::nkc] = p[:, :, lo:hi].permute(2, 0, 1, 3, 4, 5)
    return out


D12A_PAD, D12A_PAD_PER = {("qkv_gate", 16), ("unpooler", 16), ("qkv_gate", 8), ("o", 8)}, 32


def _d12_bank(weights):
    """Per (projection, token block) of D12_PLAN: the 12-bit stream in its kernel's order and its escape table."""
    bank, packs = {}, {}
    for (name, tb), (kind, _, nt, ns, warps, nkc) in D12_PLAN.items():
        w = weights[name].contiguous()
        if name not in packs:
            packs[name] = _pack12(w)
        if packs[name] is None:
            continue
        parts, base, er, ek, delta = packs[name]
        n, k = w.shape
        rows, shift = {"a": (16 * nt, 6), "b": (16 * nt, 7), "c": (16 * nt * warps, 9)}[kind]
        if kind != "c":
            assert k // 64 % (nkc * warps) == 0
        esc = _esc_table(n, k, er, ek, delta, rows, nkc, shift)
        if kind == "b" and tb in D12B_PAD:
            esc = esc + _esc_pad(*esc, 64)
        if kind == "a" and (name, tb) in D12A_PAD:
            esc = esc + _esc_pad(*esc, D12A_PAD_PER)
        bank[(name, tb)] = (kind, _d12_layout(parts, kind, nt, warps, nkc, tb), base, esc)
    return bank


class _Empty(dict):
    def __init__(self, dt):
        super().__init__()
        self.dt = dt

    def __missing__(self, dev):
        self[dev] = torch.empty(0, dtype=self.dt, device=dev)
        return self[dev]


_EMPTY_I32, _EMPTY_F32 = _Empty(torch.int32), _Empty(torch.float32)


def _dense12(x, name, n, state):
    """x [m, K] @ w.T on the 12-bit weights for m <= 32, or None where D12_PLAN has no config."""
    tb = 8 if x.shape[0] <= 8 else 16 if x.shape[0] <= 16 else 32
    entry = state["d12"].get((name, tb))
    if entry is None or n != state["dense"][name].shape[0]:
        return None
    kind, lay, base, (eoff, ecode, edelta, *pad) = entry
    _, tb_, nt, ns, warps, nkc = D12_PLAN[(name, tb)]
    x = x.contiguous()
    ws, cnt = state["d12_ws"], state["d12_cnt"]
    if kind == "a":
        pcode, pdelta = pad if pad else (_EMPTY_I32[x.device], _EMPTY_F32[x.device])
        return _d12_ext().dense12_mm(x, lay, n, nkc, nt, tb_, ns, base, eoff, ecode, edelta, ws, cnt, pcode, pdelta)
    cfg = tb_ * 10000 + nt * 1000 + ns * 10 + warps
    if kind == "b":
        pcode, pdelta = pad if pad else (_EMPTY_I32[x.device], _EMPTY_F32[x.device])
        return _d12_ext().d12b_mm(x, lay, n, nkc, cfg, base, eoff, ecode, edelta, ws, cnt, pcode, pdelta)
    return _d12_ext().d12c_mm(x, lay, n, nkc, cfg, base, eoff, ecode, edelta, ws, cnt)


def _qkv_part(x, out, part, state, a=None):
    """GD2: part 0 = qkv_gate's q/k/v columns into out [m, 2304]; part 2 = the gate columns, out [m, 1024] =
    bf16(a * sigmoid(bf16(gate))) with a the attention's FP32 pre-gate output. _dense12's ("qkv_gate", 8) entry."""
    kind, lay, base, (eoff, ecode, edelta, *pad) = state["d12"][("qkv_gate", 8)]
    pcode, pdelta = pad if pad else (_EMPTY_I32[x.device], _EMPTY_F32[x.device])
    _d12_ext().dense12_qkv_part(x, lay, out, part, base, eoff, ecode, edelta, state["d12_ws"], state["d12_cnt"],
                                pcode, pdelta, _EMPTY_F32[x.device] if a is None else a)


SK_SRC = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ bool mbar_try(uint32_t bar, uint32_t parity) {
uint32_t ok;
asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.b32 %0, 1, 0, p;\n}"
: "=r"(ok) : "r"(bar), "r"(parity) : "memory");
return ok;
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) { while (!mbar_try(bar, parity)) {} }
__device__ __forceinline__ void tma_load(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, uint64_t pol) {
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
" [%0], [%1, {%3, %4}], [%2], %5;"
:: "r"(dst), "l"((uint64_t)map), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
__device__ __forceinline__ void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void fence_reg(float& r) { asm volatile("" : "+f"(r) :: "memory"); }
__device__ __forceinline__ void cluster_sync_relaxed() {
asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;" ::: "memory");
}
__device__ __forceinline__ void cluster_sync() {
asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ uint32_t mapa(uint32_t addr, uint32_t rank) {
uint32_t ra;
asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(addr), "r"(rank));
return ra;
}
__device__ __forceinline__ float4 ld_dsmem(uint32_t ra) {
float4 v;
asm("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(ra));
return v;
}
template <int BN> __device__ __forceinline__ void wgmma_bn(float* d, uint64_t da, uint64_t db);
template <> __device__ __forceinline__ void wgmma_bn<32>(float* d, uint64_t da, uint64_t db) {
asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, 1, 1, 1, 0, 0;"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) : "l"(da), "l"(db));
}
template <> __device__ __forceinline__ void wgmma_bn<64>(float* d, uint64_t da, uint64_t db) {
asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, 1, 1, 1, 0, 0;"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "l"(da), "l"(db));
}
template <> __device__ __forceinline__ void wgmma_bn<128>(float* d, uint64_t da, uint64_t db) {
asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, 1, 1, 1, 0, 0;"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "l"(da), "l"(db));
}
template <int BM, int PS, int S>
__device__ __forceinline__ void sk_reduce(const float* part, __nv_bfloat16* __restrict__ out, int mv, int N, int t, int kc) {
constexpr int R4 = BM / 4;
const int E = mv * R4, e0 = E * kc / S, e1 = E * (kc + 1) / S;
const uint32_t pbase = smem_u32(part);
uint32_t rb[S];
#pragma unroll
for (int q = 0; q < S; ++q) rb[q] = S == 1 ? pbase : mapa(pbase, q);
constexpr int U = S <= 2 ? 4 : 2;
for (int eb = e0 + (int)threadIdx.x - 128; eb < e1; eb += 256 * U) {
float4 v[U][S];
#pragma unroll
for (int u = 0; u < U; ++u) {
const int e = min(eb + u * 256, e1 - 1), tok = e / R4, n4 = e % R4;
const uint32_t off = (uint32_t)(tok * PS + n4 * 4) * 4;
#pragma unroll
for (int q = 0; q < S; ++q) v[u][q] = S == 1 ? *reinterpret_cast<const float4*>(part + tok * PS + n4 * 4) : ld_dsmem(rb[q] + off);
}
#pragma unroll
for (int u = 0; u < U; ++u) {
const int e = eb + u * 256, tok = e / R4, n4 = e % R4;
float4 a = v[u][0];
#pragma unroll
for (int q = 1; q < S; ++q) { a.x += v[u][q].x; a.y += v[u][q].y; a.z += v[u][q].z; a.w += v[u][q].w; }
__nv_bfloat162 lo2 = __floats2bfloat162_rn(a.x, a.y), hi2 = __floats2bfloat162_rn(a.z, a.w);
if (e < e1)
*reinterpret_cast<uint2*>(out + (size_t)tok * N + t * BM + n4 * 4) =
make_uint2(*reinterpret_cast<uint32_t*>(&lo2), *reinterpret_cast<uint32_t*>(&hi2));
}
}
}
template <int BM, int PS>
__device__ __forceinline__ void sk_reduce_dispatch(const float* part, __nv_bfloat16* __restrict__ out, int mv, int N, int t, int kc, int S) {
switch (S) {
case 1: sk_reduce<BM, PS, 1>(part, out, mv, N, t, kc); break;
case 2: sk_reduce<BM, PS, 2>(part, out, mv, N, t, kc); break;
case 3: sk_reduce<BM, PS, 3>(part, out, mv, N, t, kc); break;
case 4: sk_reduce<BM, PS, 4>(part, out, mv, N, t, kc); break;
case 5: sk_reduce<BM, PS, 5>(part, out, mv, N, t, kc); break;
case 6: sk_reduce<BM, PS, 6>(part, out, mv, N, t, kc); break;
case 7: sk_reduce<BM, PS, 7>(part, out, mv, N, t, kc); break;
default: sk_reduce<BM, PS, 8>(part, out, mv, N, t, kc); break;
}
}
template <int BN, int MB> struct SkCfg {
static constexpr int BM = 128 * MB, WB = BM * 128, XB = BN * 128, SB = WB + XB;
static constexpr int ST = (200 * 1024 / SB) < 12 ? (200 * 1024 / SB) : 12;
static constexpr int PS = BM + 4;
static_assert(BN * PS * 4 <= ST * SB, "partial tile must fit in the ring");
static constexpr int SMEM = ST * SB + 1024 + 2 * ST * 8;
};
template <int BN, int MB>
__global__ void __launch_bounds__(384, 1)
sk_kernel(const uint8_t* __restrict__ wp, const __grid_constant__ CUtensorMap tx, __nv_bfloat16* __restrict__ out,
int m, int N, int KB) {
using C = SkCfg<BN, MB>;
constexpr int BM = C::BM, ST = C::ST, SB = C::SB, WB = C::WB, PS = C::PS;
extern __shared__ uint8_t smem_raw[];
uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
uint64_t* full = (uint64_t*)(smem + ST * SB);
uint64_t* empty = full + ST;
const int tid = threadIdx.x, wg = tid / 128;
const int S = gridDim.x, kc = blockIdx.x, t = blockIdx.y;
const int kb0 = KB * kc / S, kb1 = KB * (kc + 1) / S;
if (tid == 0) {
for (int s = 0; s < ST; ++s) { mbar_init(smem_u32(full + s), 1); mbar_init(smem_u32(empty + s), 8); }
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
if (wg == 0) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
if (tid == 0) {
uint64_t pol_w, pol_x;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol_x));
const uint8_t* wt = wp + (size_t)(t * BM / 256) * KB * (256 * 128) + (size_t)((t * BM) % 256) * 128;
int s = 0; uint32_t ph = 0;
for (int kb = kb0; kb < kb1; ++kb) {
mbar_wait(smem_u32(empty + s), ph ^ 1);
const uint32_t fb = smem_u32(full + s), dst = smem_u32(smem + s * SB);
mbar_expect_tx(fb, SB);
bulk_load(dst, wt + (size_t)kb * (256 * 128), WB, fb, pol_w);
tma_load(dst + WB, &tx, fb, kb * 64, 0, pol_x);
if (kb == kb1 - 8) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
if (++s == ST) { s = 0; ph ^= 1; }
}
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
if (S > 1) { cluster_sync(); cluster_sync_relaxed(); }
return;
}
{
asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
const int cw = wg - 1, lane = tid % 32;
float acc[MB][BN / 2];
#pragma unroll
for (int i = 0; i < MB; ++i)
#pragma unroll
for (int j = 0; j < BN / 2; ++j) acc[i][j] = 0.f;
int s = 0, prev = -1; uint32_t ph = 0;
for (int kb = kb0; kb < kb1; ++kb) {
mbar_wait(smem_u32(full + s), ph);
const uint32_t a0 = smem_u32(smem + s * SB) + cw * (MB * 64 * 128), b0 = smem_u32(smem + s * SB) + WB;
#pragma unroll
for (int i = 0; i < MB; ++i)
#pragma unroll
for (int j = 0; j < BN / 2; ++j) fence_reg(acc[i][j]);
wg_fence();
#pragma unroll
for (int kk = 0; kk < 4; ++kk) {
const uint64_t db = desc_sw128(b0 + kk * 32);
#pragma unroll
for (int i = 0; i < MB; ++i) wgmma_bn<BN>(acc[i], desc_sw128(a0 + i * 64 * 128 + kk * 32), db);
}
wg_commit();
wg_wait<1>();
#pragma unroll
for (int i = 0; i < MB; ++i)
#pragma unroll
for (int j = 0; j < BN / 2; ++j) fence_reg(acc[i][j]);
if (prev >= 0 && lane == 0) mbar_arrive(smem_u32(empty + prev));
prev = s;
if (++s == ST) { s = 0; ph ^= 1; }
}
wg_wait<0>();
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#pragma unroll
for (int i = 0; i < MB; ++i)
#pragma unroll
for (int j = 0; j < BN / 2; ++j) fence_reg(acc[i][j]);
asm volatile("bar.sync 1, 256;" ::: "memory");
float* part = reinterpret_cast<float*>(smem);
const int warp = (tid % 128) / 32;
#pragma unroll
for (int i = 0; i < MB; ++i)
#pragma unroll
for (int c = 0; c < BN / 8; ++c)
#pragma unroll
for (int h = 0; h < 2; ++h) {
const int n = cw * MB * 64 + i * 64 + warp * 16 + lane / 4 + 8 * h, tok = 8 * c + 2 * (lane % 4);
part[tok * PS + n] = acc[i][4 * c + 2 * h];
part[(tok + 1) * PS + n] = acc[i][4 * c + 2 * h + 1];
}
if (S > 1) cluster_sync(); else asm volatile("bar.sync 1, 256;" ::: "memory");
sk_reduce_dispatch<BM, PS>(part, out, m < BN ? m : BN, N, t, kc, S);
if (S > 1) cluster_sync_relaxed();
}
}
static PFN_cuTensorMapEncodeTiled_v12000 encode_fn = nullptr;
static CUtensorMap make_map(const void* ptr, uint64_t rows, uint64_t cols, uint32_t box_rows) {
if (!encode_fn) {
cudaDriverEntryPointQueryResult q;
void* p = nullptr;
TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q) == cudaSuccess && p);
encode_fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
}
CUtensorMap mp;
cuuint64_t dims[2] = {cols, rows};
cuuint64_t strides[1] = {cols * 2};
cuuint32_t box[2] = {64, box_rows};
cuuint32_t estr[2] = {1, 1};
CUresult r = encode_fn(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed");
return mp;
}
template <int BN, int MB>
void sk_launch(const uint8_t* wp, const CUtensorMap& tx, __nv_bfloat16* out, int m, int N, int KB, int S, cudaStream_t st) {
using C = SkCfg<BN, MB>;
static bool init = false;
if (!init) {
TORCH_CHECK(cudaFuncSetAttribute(sk_kernel<BN, MB>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) == cudaSuccess);
init = true;
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(S, N / C::BM); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = C::SMEM; cfg.stream = st;
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = S; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
cfg.attrs = attr; cfg.numAttrs = 1;
const cudaError_t e = cudaLaunchKernelEx(&cfg, sk_kernel<BN, MB>, wp, tx, out, m, N, KB);
TORCH_CHECK(e == cudaSuccess, "sk launch: ", cudaGetErrorString(e));
}
torch::Tensor sk_mm(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t S, int64_t bn, int64_t mb) {
const int m = x.size(0), K = x.size(1);
TORCH_CHECK(x.is_contiguous() && K % 64 == 0 && m <= bn && n % (128 * mb) == 0 && S >= 1 && S <= 8 && K / 64 >= S);
auto out = torch::empty({m, n}, x.options());
const CUtensorMap tx = make_map(x.data_ptr(), m, K, bn);
auto st = at::cuda::getCurrentCUDAStream();
const auto* w = reinterpret_cast<const uint8_t*>(wp.data_ptr());
auto* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
#define L(BN_, MB_) if (bn == BN_ && mb == MB_) { sk_launch<BN_, MB_>(w, tx, o, m, n, K / 64, S, st); return out; }
L(32, 1)
L(32, 2)
L(128, 1)
TORCH_CHECK(false, "no such config");
return out;
}
// ---- gemm_bnd (a226, DEEP-34): the o projection + the post-attention boundary at 128 / 256 tokens in one PDL kernel,
// deleting the boundary node. Mainloop = a66-s170's ck c13s1 / c22s1 (BM = 64 weight rows per CTA, full K, the two
// consumer warpgroups split the tokens, MINB 3 register split; launch-only PDL), 128 CTAs (one per SM, all resident:
// grid barrier). Epilogue = o_bnd's (approach 53) four-moment recipe (SGLang norm_residual.cuh): sum a^2, (alpha s)^2,
// (alpha s)(beta a), (beta a)^2 per row over this CTA's 64 columns of the BF16-rounded projection, added into a [T][4]
// slot as int64 fixed point (red.add.u64 of rn(p * 2^32): integer adds commute, so the moments, and the layer, are
// bitwise repeatable; a float red.add is not), one epoch grid barrier on an only-growing counter (the slot alternates
// on its parity; every CTA zeroes its share of the other one), then both rstds and the new stream / pre-normed BF16
// out for this CTA's columns. v4s (a226 s569): F461 per-moment scales, X and D at 2^32, A at 2^8, B at 2^24 (F490:
// one 2^32 scale overflows A = sum (alpha s)^2 on large streams). Credit: CUTLASS's FinalReduction / DeepGEMM's split reductions for the shape (CODE-23).
template <int BN> struct GbCfg {
static constexpr int BM = 64, WN = BN / 2;
static constexpr int WB = BM * 128, XB = BN * 128, SB = WB + XB;
static constexpr int ST0 = 200 * 1024 / SB, ST = ST0 < 12 ? ST0 : 12;
static constexpr int PS = BM + 4;
static_assert(BN * PS * 4 <= ST * SB, "the fp32 tile must fit in the ring");
static constexpr int SMEM = ST * SB + 1024 + 2 * ST * 8;
static constexpr int CREG = 232, PREG = 40, RCAP = 168;
};
constexpr int GB_H = 8192, GB_MAXT = 256;
constexpr float GB_FX = 16777216.0f, GB_IFX = 5.9604644775390625e-08f;
__device__ __forceinline__ float gb_bf16r(float v) { return __bfloat162float(__float2bfloat16(v)); }
__device__ __forceinline__ float4 gb_ld4(const float* p) {
float4 r;
asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
return r;
}
__device__ __forceinline__ unsigned long long gb_gtime() {
unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}
template <int BN>
__global__ void __launch_bounds__(384) __maxnreg__((GbCfg<BN>::RCAP))
gbnd_kernel(const uint8_t* __restrict__ wp, const __grid_constant__ CUtensorMap tx, const float* __restrict__ stream,
const float* __restrict__ alpha, const float* __restrict__ beta, const __nv_bfloat16* __restrict__ pre_w,
__nv_bfloat16* __restrict__ out, float* __restrict__ new_stream, int m, int KB, float post_eps,
float pre_eps, unsigned long long* __restrict__ mom, unsigned* __restrict__ cnt, int mode,
unsigned long long* __restrict__ dbg) {
using C = GbCfg<BN>;
constexpr int BM = C::BM, ST = C::ST, SB = C::SB, WB = C::WB, PS = C::PS, WN = C::WN;
extern __shared__ uint8_t smem_raw[];
uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
uint64_t* full = (uint64_t*)(smem + ST * SB);
uint64_t* empty = full + ST;
__shared__ unsigned s_epoch;
const int tid = threadIdx.x, wg = tid / 128, t = blockIdx.x;
if (tid == 0) {
for (int s = 0; s < ST; ++s) { mbar_init(smem_u32(full + s), 1); mbar_init(smem_u32(empty + s), 8); }
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
s_epoch = __ldcg(cnt) / gridDim.x;
}
__syncthreads();
if (wg == 0) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(C::PREG));
if (tid == 0) {
uint64_t pol_w, pol_x;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
asm volatile("createpolicy.fractional.L2::evict_unchanged.b64 %0, 1.0;" : "=l"(pol_x));
const uint8_t* wt = wp + (size_t)(t * BM / 256) * KB * (256 * 128) + (size_t)((t * BM) % 256) * 128;
int s = 0; uint32_t ph = 0;
asm volatile("griddepcontrol.wait;" ::: "memory");
for (int kb = 0; kb < KB; ++kb) {
mbar_wait(smem_u32(empty + s), ph ^ 1);
const uint32_t fb = smem_u32(full + s), dst = smem_u32(smem + s * SB);
mbar_expect_tx(fb, SB);
bulk_load(dst, wt + (size_t)kb * (256 * 128), WB, fb, pol_w);
tma_load(dst + WB, &tx, fb, kb * 64, 0, pol_x);
if (++s == ST) { s = 0; ph ^= 1; }
}
}
return;
}
asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(C::CREG));
const int cw = wg - 1, lane = tid % 32, ctid = tid - 128;
#define GB_STAMP(i) if (dbg && ctid == 0) dbg[t * 8 + (i)] = gb_gtime();
GB_STAMP(0)
constexpr int TPR = 8, CPT = 8, RPP = 256 / TPR, NP = BN / RPP;
const int rr = ctid / TPR, cc = (ctid % TPR) * 4, col = t * BM + cc, k4 = ctid % TPR;
float al[CPT], be[CPT], rs[NP][CPT];
{
const float4 a0 = gb_ld4(alpha + col), a1 = gb_ld4(alpha + col + 32), b0 = gb_ld4(beta + col), b1 = gb_ld4(beta + col + 32);
al[0] = a0.x; al[1] = a0.y; al[2] = a0.z; al[3] = a0.w; al[4] = a1.x; al[5] = a1.y; al[6] = a1.z; al[7] = a1.w;
be[0] = b0.x; be[1] = b0.y; be[2] = b0.z; be[3] = b0.w; be[4] = b1.x; be[5] = b1.y; be[6] = b1.z; be[7] = b1.w;
}
#pragma unroll
for (int p = 0; p < NP; ++p) {
const float* sp = stream + (size_t)min(p * RPP + rr, m - 1) * GB_H + col;
const float4 s0 = gb_ld4(sp), s1 = gb_ld4(sp + 32);
rs[p][0] = s0.x; rs[p][1] = s0.y; rs[p][2] = s0.z; rs[p][3] = s0.w;
rs[p][4] = s1.x; rs[p][5] = s1.y; rs[p][6] = s1.z; rs[p][7] = s1.w;
}
{
float acc[WN / 2];
#pragma unroll
for (int j = 0; j < WN / 2; ++j) acc[j] = 0.f;
int s = 0, prev = -1; uint32_t ph = 0;
const uint32_t boff = cw * (WN * 128);
for (int kb = 0; kb < KB; ++kb) {
mbar_wait(smem_u32(full + s), ph);
const uint32_t a0 = smem_u32(smem + s * SB), b0 = smem_u32(smem + s * SB) + WB + boff;
#pragma unroll
for (int j = 0; j < WN / 2; ++j) fence_reg(acc[j]);
wg_fence();
#pragma unroll
for (int kk = 0; kk < 4; ++kk) wgmma_bn<WN>(acc, desc_sw128(a0 + kk * 32), desc_sw128(b0 + kk * 32));
wg_commit();
wg_wait<1>();
#pragma unroll
for (int j = 0; j < WN / 2; ++j) fence_reg(acc[j]);
if (prev >= 0 && lane == 0) mbar_arrive(smem_u32(empty + prev));
prev = s;
if (++s == ST) { s = 0; ph ^= 1; }
}
__syncwarp();
wg_wait<0>();
#pragma unroll
for (int j = 0; j < WN / 2; ++j) fence_reg(acc[j]);
asm volatile("bar.sync 1, 256;" ::: "memory");
float* part = reinterpret_cast<float*>(smem);
const int warp = (tid % 128) / 32;
#pragma unroll
for (int c = 0; c < WN / 8; ++c)
#pragma unroll
for (int h = 0; h < 2; ++h) {
const int n = warp * 16 + lane / 4 + 8 * h, tok = cw * WN + 8 * c + 2 * (lane % 4);
part[tok * PS + n] = gb_bf16r(acc[4 * c + 2 * h]);
part[(tok + 1) * PS + n] = gb_bf16r(acc[4 * c + 2 * h + 1]);
}
}
asm volatile("bar.sync 1, 256;" ::: "memory");
GB_STAMP(1)
if (mode & 8) return;
const float* part = reinterpret_cast<const float*>(smem);
const unsigned epoch = s_epoch;
unsigned long long* momb = mom + (epoch & 1) * GB_MAXT * 4;
for (int e = t * (GB_MAXT * 4 / 128) + ctid; e < (t + 1) * (GB_MAXT * 4 / 128) && e < GB_MAXT * 4; e += 256)
mom[((epoch + 1) & 1) * GB_MAXT * 4 + e] = 0ull;
#pragma unroll
for (int p = 0; p < NP; ++p) {
const int r = p * RPP + rr;
const float4 v0 = *reinterpret_cast<const float4*>(part + r * PS + cc);
const float4 v1 = *reinterpret_cast<const float4*>(part + r * PS + cc + 32);
const float av[CPT] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
float mo[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int q = 0; q < CPT; ++q) {
rs[p][q] *= al[q];
const float sc = be[q] * av[q];
mo[0] = fmaf(av[q], av[q], mo[0]);
mo[1] = fmaf(rs[p][q], rs[p][q], mo[1]);
mo[2] = fmaf(rs[p][q], sc, mo[2]);
mo[3] = fmaf(sc, sc, mo[3]);
}
const bool b2 = k4 & 4, b1 = k4 & 2;
const float r0 = (b2 ? mo[2] : mo[0]) + __shfl_xor_sync(0xffffffffu, b2 ? mo[0] : mo[2], 4);
const float r1 = (b2 ? mo[3] : mo[1]) + __shfl_xor_sync(0xffffffffu, b2 ? mo[1] : mo[3], 4);
const float u = (b1 ? r1 : r0) + __shfl_xor_sync(0xffffffffu, b1 ? r0 : r1, 2);
const float mine = u + __shfl_xor_sync(0xffffffffu, u, 1);
const int mi = k4 >> 1;
if (r < m && (k4 & 1) == 0 && (mode & 1) == 0)
asm volatile("red.global.add.u64 [%0], %1;" :: "l"(momb + r * 4 + mi), "l"(__float2ll_rn(mine * (mi == 1 ? 256.f : mi == 2 ? 16777216.f : GB_FX))) : "memory");
}
asm volatile("bar.sync 1, 256;" ::: "memory");
GB_STAMP(2)
if (ctid == 0) {
const unsigned target = (epoch + 1) * gridDim.x;
asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(cnt) : "memory");
const unsigned long long t0 = gb_gtime();
unsigned v;
while (true) {
asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(cnt) : "memory");
if ((int)(v - target) >= 0 || (mode & 4)) break;
if (gb_gtime() - t0 > 1000000000ull) __trap();
}
}
asm volatile("bar.sync 1, 256;" ::: "memory");
GB_STAMP(3)
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
if (mode & 16) return;
float pw[CPT];
{
uint4 w;
const uint2 w0 = __ldg(reinterpret_cast<const uint2*>(pre_w + col)), w1 = __ldg(reinterpret_cast<const uint2*>(pre_w + col + 32));
w.x = w0.x; w.y = w0.y; w.z = w1.x; w.w = w1.y;
const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w);
#pragma unroll
for (int q = 0; q < CPT / 2; ++q) { const float2 f = __bfloat1622float2(w2[q]); pw[2 * q] = f.x; pw[2 * q + 1] = f.y; }
}
constexpr float inv_h = 1.0f / GB_H;
float mm[NP][4];
#pragma unroll
for (int p = 0; p < NP; ++p) {
const int r = min(p * RPP + rr, m - 1);
const ulonglong2* mp = reinterpret_cast<const ulonglong2*>(momb + r * 4);
const ulonglong2 m01 = __ldcg(mp), m23 = __ldcg(mp + 1);
mm[p][0] = __ll2float_rn((long long)m01.x) * GB_IFX; mm[p][1] = __ll2float_rn((long long)m01.y) * 0.00390625f;
mm[p][2] = __ll2float_rn((long long)m23.x) * 5.9604644775390625e-08f; mm[p][3] = __ll2float_rn((long long)m23.y) * GB_IFX;
}
#pragma unroll
for (int p = 0; p < NP; ++p) {
const int r = p * RPP + rr;
if (r >= m) continue;
const float mx = mm[p][0], my = mm[p][1], mz = mm[p][2], mw = mm[p][3];
const float post_rstd = rsqrtf(mx * inv_h + post_eps);
const float pre_sum = fmaf(post_rstd, fmaf(post_rstd, mw, 2.0f * mz), my);
const float pre_rstd = rsqrtf(fmaxf(pre_sum, 0.0f) * inv_h + pre_eps);
const float4 v0 = *reinterpret_cast<const float4*>(part + r * PS + cc);
const float4 v1 = *reinterpret_cast<const float4*>(part + r * PS + cc + 32);
const float av[CPT] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
float ns[CPT];
__align__(16) __nv_bfloat16 ov[CPT];
#pragma unroll
for (int q = 0; q < CPT; ++q) {
const float normed = gb_bf16r(av[q] * post_rstd);
ns[q] = fmaf(be[q], normed, rs[p][q]);
ov[q] = __float2bfloat16(ns[q] * pre_rstd * pw[q]);
}
float4* np4 = reinterpret_cast<float4*>(new_stream + (size_t)r * GB_H + col);
np4[0] = make_float4(ns[0], ns[1], ns[2], ns[3]);
np4[8] = make_float4(ns[4], ns[5], ns[6], ns[7]);
const uint4 o4 = *reinterpret_cast<const uint4*>(ov);
*reinterpret_cast<uint2*>(out + (size_t)r * GB_H + col) = make_uint2(o4.x, o4.y);
*reinterpret_cast<uint2*>(out + (size_t)r * GB_H + col + 32) = make_uint2(o4.z, o4.w);
}
GB_STAMP(4)
#undef GB_STAMP
}
template <int BN>
static void gbnd_launch(const uint8_t* wp, const CUtensorMap& tx, const float* s, const float* a, const float* b,
const __nv_bfloat16* pw, __nv_bfloat16* o, float* ns, int m, int KB, float post_eps,
float pre_eps, unsigned long long* mom, unsigned* cnt, int mode, int pdl,
unsigned long long* dbg, cudaStream_t st) {
using C = GbCfg<BN>;
static bool init = false;
if (!init) {
TORCH_CHECK(cudaFuncSetAttribute(gbnd_kernel<BN>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) == cudaSuccess);
int per_sm = 0, dev = 0, sms = 0;
C10_CUDA_CHECK(cudaGetDevice(&dev));
C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, gbnd_kernel<BN>, 384, C::SMEM));
TORCH_CHECK(per_sm * sms >= GB_H / C::BM, "gemm_bnd: grid of ", GB_H / C::BM, " CTAs does not fit (", per_sm, " per SM)");
init = true;
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(GB_H / C::BM); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = C::SMEM; cfg.stream = st;
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr; cfg.numAttrs = pdl ? 1 : 0;
const cudaError_t e = cudaLaunchKernelEx(&cfg, gbnd_kernel<BN>, wp, tx, s, a, b, pw, o, ns, m, KB, post_eps, pre_eps,
mom, cnt, mode, dbg);
TORCH_CHECK(e == cudaSuccess, "gemm_bnd launch: ", cudaGetErrorString(e));
}
std::vector<torch::Tensor> gbnd_run(torch::Tensor x, torch::Tensor wp, torch::Tensor stream, torch::Tensor alpha,
torch::Tensor beta, torch::Tensor pre_w, double post_eps, double pre_eps,
torch::Tensor mom, torch::Tensor cnt, int64_t mode, int64_t pdl,
torch::Tensor dbg) {
const int m = x.size(0), K = x.size(1);
TORCH_CHECK(x.is_contiguous() && K % 64 == 0 && m >= 1 && m <= GB_MAXT && stream.is_contiguous() &&
stream.size(0) == m && stream.size(1) == GB_H && mom.numel() >= 2 * GB_MAXT * 4 &&
mom.scalar_type() == torch::kInt64);
auto out = torch::empty({m, GB_H}, x.options());
auto ns = torch::empty({m, GB_H}, stream.options());
auto st = at::cuda::getCurrentCUDAStream();
const int bn = m <= 128 ? 128 : 256;
const CUtensorMap tx = make_map(x.data_ptr(), m, K, bn);
auto* mp = reinterpret_cast<unsigned long long*>(mom.data_ptr<int64_t>());
auto* cp = reinterpret_cast<unsigned*>(cnt.data_ptr<int>());
#define GBL(BN_) gbnd_launch<BN_>(reinterpret_cast<const uint8_t*>(wp.data_ptr()), tx, stream.data_ptr<float>(), \
alpha.data_ptr<float>(), beta.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(pre_w.data_ptr()), \
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), ns.data_ptr<float>(), m, K / 64, (float)post_eps, \
(float)pre_eps, mp, cp, (int)mode, (int)pdl, \
dbg.numel() >= 8 * 128 ? reinterpret_cast<unsigned long long*>(dbg.data_ptr<int64_t>()) : nullptr, st)
if (bn == 128) GBL(128); else GBL(256);
#undef GBL
return {out, ns};
}
"""

_sk_mod = None


def _sk_ext():
    global _sk_mod
    if _sk_mod is None:
        _sk_mod = load_inline(
            "okc_a90_sk_v1_s369t2_a228p8_a226g_f461v1_a225m24_pu",
            "torch::Tensor sk_mm(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t S, int64_t bn, int64_t mb);"
            "std::vector<torch::Tensor> gbnd_run(torch::Tensor x, torch::Tensor wp, torch::Tensor stream, "
            "torch::Tensor alpha, torch::Tensor beta, torch::Tensor pre_w, double post_eps, double pre_eps, "
            "torch::Tensor mom, torch::Tensor cnt, int64_t mode, int64_t pdl, torch::Tensor dbg);",
            cuda_sources=SK_SRC, functions=["sk_mm", "gbnd_run"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
    return _sk_mod


_sk_ext()
SK_ROWS = 256
SK_QKV_MIN_M, SK_QKV_MAX_M = 17, 32
SK_QKV_CFG = (3, 32, 1)


GB_ON, GB_MIN, GB_MAX, GB_MODE, GB_PDL = 1, 128, 256, 0, 1
MZ_TRIG = 1
GB_DBG = None


def _gemm_bnd(o, data, state):
    """_dense(o, "o") + the attention boundary at 128..256 tokens -> (ffn_input BF16, new stream FP32)."""
    alpha, beta, pre_w, post_eps, pre_eps = state["obnd_consts"]
    out, ns = _sk_ext().gbnd_run(o.contiguous(), state["o_sk"], data["stream"].contiguous(), alpha, beta, pre_w,
                                 post_eps, pre_eps, state["gb_mom"], state["gb_cnt"], GB_MODE, GB_PDL,
                                 state["gb_mom"][:0] if GB_DBG is None else GB_DBG)
    return out, ns


def _sk_pack(w):
    """[N, K] bf16 -> [N/256, K/64, 256 rows, 64] with the 128B swizzle applied (16 B chunk c of row r stored at
    chunk c ^ (r % 8)), so a stage's rows are one contiguous bulk copy that wgmma reads in place. A permutation."""
    n, k = w.shape
    t = w.reshape(n // SK_ROWS, SK_ROWS, k // 64, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(SK_ROWS, device=w.device)
    idx = torch.arange(8, device=w.device)[None, :] ^ (r[:, None] % 8)
    idx = idx[None, None, :, :, None].expand(n // SK_ROWS, k // 64, SK_ROWS, 8, 8)
    return torch.gather(t, 3, idx).contiguous()



_LT = _fa3_mod  # a280: lt_plan/lt_mm build inside the vendored FA3 ext (okc_lt_pin_a71v2 folded in, ext-neutral)
V6_LTPINS = True
LT_PINS = {} if not V6_LTPINS else {
    "qkv_gate": (120, 128, 0, 66, 15, 4, 0, 35),
    "unpooler": (104, 128, 1, 66, 18, 5, 3, 35),
}
LT_PINS_HI = {"unpooler": (241, 256, 1, 66, 20, 5, 4, 35)}


def _dense_lt(x, name, n, state):
    """x @ w.T on the pinned cuBLASLt config for `name` at this token count, or None (not pinned / rejected)."""
    cfg = LT_PINS.get(name)
    m = x.shape[0]
    if name in LT_PINS_HI and LT_PINS_HI[name][0] <= m <= LT_PINS_HI[name][1]:
        cfg = LT_PINS_HI[name]
    if cfg is None or not cfg[0] <= m <= cfg[1] or n != state["dense"][name].shape[0] or not x.is_contiguous():
        return None
    w = state["dense_t"][name] if cfg[2] else state["dense"][name]
    if not _LT.lt_plan(m, n, x.shape[1], *cfg[2:]):
        return None
    return _LT.lt_mm(x, w, *cfg[2:])


RT_FOLD = True


D12_EV = 2


def _pool_rt(x, state):
    """9..32 tokens: (pooler output BF16 [T, 4096], topk weights, topk ids) from d12b's launch with the router units first
    in its ring and 4 routing CTAs on the SMs it leaves idle, or None where the plan has no d12b pooler."""
    m = x.shape[0]
    tb = 16 if m <= 16 else 32
    entry = state["d12"].get(("pooler", tb))
    if (state["rt"] is None or entry is None or entry[0] != "b"
            or D12_PLAN[("pooler", tb)] != ("b", tb, 2, 4 if tb == 16 else 3, 8, 1)):
        return None
    _, lay, base, (eoff, ecode, edelta, *pad) = entry
    pcode, pdelta = pad if pad else (_EMPTY_I32[x.device], _EMPTY_F32[x.device])
    cfg = tb * 10000 + 2 * 1000 + (4 if tb == 16 else 3) * 10 + 8 + (D12_EV if tb == 32 else 0) * 1000000
    topk_weights = torch.empty((m, TOP_K), dtype=torch.float32, device=x.device)
    topk_ids = torch.empty((m, TOP_K), dtype=torch.int32, device=x.device)
    r = state["routing"]
    rwt, rbase, recode, redelta = state["rt"]
    out = _d12_ext().d12b_rt_mm(x.contiguous(), lay, D_EXPERT, cfg, base, eoff, ecode, edelta, state["d12_ws"],
                                state["d12_cnt"], pcode, pdelta, rwt, rbase, recode, redelta, state["rt_slots"],
                                state["rt_cnt"], state["router_bias32"], topk_weights, topk_ids,
                                r.router_output_multiplier, r.route_scale, r.router_score_division_eps)
    return out, topk_weights, topk_ids


def _dense(x, name, n, state):
    """x [m, K] @ w[:n].T for the BF16 projection `name`, BF16 out (the bf16_proj component's dispatch)."""
    w = state["dense"][name][:n]
    m, k = x.shape
    if name == "qkv_gate" and SK_QKV_MIN_M <= m <= SK_QKV_MAX_M and "qkv_sk" in state:
        s, bn, mb = SK_QKV_CFG
        return _sk_ext().sk_mm(x.contiguous(), state["qkv_sk"], n, s, bn, mb)
    if n <= 1024 and m <= 8:
        if m == 1 and can_use_tiny_gemm(n, k, 16):
            return tiny_gemm_bf16(x, w, max_m=16)
        if k % 64 == 0 and n % 16 == 0:
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            tinygemm_bf16(x, w, out)
            return out
    if D12_MIN_M <= m <= D12_MAX_M:
        out = _dense12(x, name, n, state)
        if out is not None:
            return out
    if (m <= 16 or (m <= DENSE_MAX_M and k >= 8192 and n >= 4096)) and n % 16 == 0 and k % 256 == 0:
        nkc = 1
        while n // 16 * nkc < 256 and k // 256 % (2 * nkc) == 0:
            nkc *= 2
        return _proj_ext().dense_mm(x.contiguous(), state["frag"][name][: n // 16], n, nkc, state["dense_ws"],
                                    state["dense_cnt"])
    out = _dense_lt(x, name, n, state)
    if out is not None:
        return out
    return _bf16_gemm_dispatch_impl(x, w, None)


# o projection + post-attention boundary in one launch at 9..32 tokens (approach 53). 128 CTAs (one per SM, all
# resident), each owning 64 output columns: its 128 KB weight slab by cp.async.bulk into smem (before the PDL wait
# only with OBND_PREWAIT), x fragments from L2, mma.sync swap-AB on OBND_WARPS warps. The boundary is SGLang's
# cluster-kernel recipe (norm_residual.cuh: four moments per row, sum a^2, (alpha s)^2, (alpha s)(beta a),
# (beta a)^2, give both rstds): each CTA adds its rows' moments into a [32][4] FP32 buffer with red.add.v4, one
# grid barrier on an only-growing counter (epoch = count / grid; the buffer alternates on its parity and CTA 0
# zeroes the other one), then every CTA finishes its own columns.
OBND_SRC = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
PDL_FNS
namespace {
constexpr int OB_H = 8192, OB_K = 1024, OB_ARRIVE = 256;
constexpr int OB_KB = OB_K / 32, OB_KBC = 4, OB_CHUNKS = OB_KB / OB_KBC;
constexpr int OB_XSTRIDE = OB_K * 2 + 64;
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void ob_mbar_init(uint32_t bar, int count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void ob_expect_tx(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void ob_wait(uint32_t bar, uint32_t parity) {
asm volatile(
"{\n.reg .pred p;\nWAIT:\n"
"mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
"@!p bra WAIT;\n}\n" ::"r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void ob_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void ob_bulk_nohint(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void ob_mma(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float bf16r(float v) { return __bfloat162float(__float2bfloat16(v)); }
template <int TB, int WARPS, int COLS, int XM = 1>
struct ObSmem {
static constexpr int OB_COLS = COLS, OB_NT = COLS / 16;
static constexpr int OB_CHUNK = OB_NT * OB_KBC * 1024, OB_WBYTES = OB_CHUNKS * OB_CHUNK;
static constexpr int KS = WARPS / OB_NT;
static constexpr int RED = OB_WBYTES;
static constexpr int AF = RED + (KS - 1) * OB_NT * 16 * TB * 4;
static constexpr int BAR = AF + TB * OB_COLS * 4;
static constexpr int XS = (BAR + (OB_CHUNKS + 1) * 8 + 127) / 128 * 128;
static constexpr int BYTES = XM <= 0 ? XS + TB * OB_XSTRIDE : BAR + (OB_CHUNKS + 1) * 8;
};
template <int TB, int WARPS, int COLS, int XM>
__global__ void __launch_bounds__(WARPS * 32, 64 / COLS)
obnd_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, const float* __restrict__ stream,
const float* __restrict__ alpha, const float* __restrict__ beta, const __nv_bfloat16* __restrict__ pre_w,
__nv_bfloat16* __restrict__ out, float* __restrict__ new_stream, int m, float post_eps, float pre_eps,
float* __restrict__ mom, unsigned* __restrict__ cnt, int mode, int reps, int prewait, int depth) {
constexpr int TG = TB / 8, NTH = WARPS * 32;
using S = ObSmem<TB, WARPS, COLS, XM>;
constexpr int KS = S::KS, OB_COLS = COLS, OB_NT = S::OB_NT, OB_CHUNK = S::OB_CHUNK, OB_WBYTES = S::OB_WBYTES;
extern __shared__ __align__(128) unsigned char smem[];
const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
const int cta = blockIdx.x;
const uint32_t sbase = smem_u32(smem);
const uint32_t bar0 = sbase + S::BAR;
__shared__ unsigned s_epoch;
constexpr bool LATE_EPOCH = TB == 32;
unsigned cnt0 = 0;
if (tid == 32) {
if constexpr (LATE_EPOCH) cnt0 = __ldcg(cnt);
else s_epoch = __ldcg(cnt) / OB_ARRIVE;
}
uint64_t pol;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
const unsigned char* wsrc = reinterpret_cast<const unsigned char*>(wp) + (size_t)cta * OB_WBYTES;
auto issue_chunk = [&](int c) {
ob_expect_tx(bar0 + c * 8, OB_CHUNK);
ob_bulk(sbase + c * OB_CHUNK, wsrc + c * OB_CHUNK, OB_CHUNK, bar0 + c * 8, pol);
};
int issued = 0;
auto issue_weights = [&]() {
for (; issued < depth; ++issued) issue_chunk(issued);
};
if (tid == 0) {
for (int c = 0; c < OB_CHUNKS; ++c) ob_mbar_init(bar0 + c * 8, 1);
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
if (prewait) issue_weights();
}
__syncthreads();
constexpr int TPR = NTH / TB, CPT = OB_COLS / TPR;
const int er = tid / TPR, ec = (tid % TPR) * CPT, col = cta * OB_COLS + ec;
float al[CPT], be[CPT];
__nv_bfloat16 pw[CPT];
#pragma unroll
for (int q = 0; q < CPT; ++q) {
al[q] = __ldg(alpha + col + q);
be[q] = __ldg(beta + col + q);
pw[q] = pre_w[col + q];
}
pdl_wait();
if (!prewait && tid == 0) issue_weights();
if (!LATE_EPOCH && cta == 0 && tid < 32)
reinterpret_cast<float4*>(mom + ((s_epoch + 1) & 1) * 32 * 4)[tid] = make_float4(0.f, 0.f, 0.f, 0.f);
float sv[CPT];
const bool rv = er < m;
#pragma unroll
for (int q = 0; q < CPT; q += 2) {
float2 v = rv ? __ldcs(reinterpret_cast<const float2*>(stream + (size_t)er * OB_H + col + q)) : make_float2(0, 0);
sv[q] = v.x; sv[q + 1] = v.y;
}
const int nl = warp % OB_NT, h = warp / OB_NT;
float acc[TG][4] = {};
bool tv[TG];
#pragma unroll
for (int j = 0; j < TG; ++j) tv[j] = j * 8 + g < m;
const __nv_bfloat16* xg = x + (size_t)g * OB_K + 8 * t;
if (mode == 3) {
for (int c = 0; c < OB_CHUNKS; ++c) ob_wait(bar0 + c * 8, 0);
if (tid == 0 && m < 0) out[0] = __float2bfloat16(0.f);
return;
}
constexpr int ITER = OB_KB / KS;
constexpr int XD = XM > 0 ? (XM < ITER ? XM : ITER) : 1;
uint4 xr[XD][TG];
if constexpr (XM > 0) {
#pragma unroll
for (int d = 0; d < XD; ++d)
#pragma unroll
for (int j = 0; j < TG; ++j)
xr[d][j] = tv[j] ? __ldg(reinterpret_cast<const uint4*>(xg + (size_t)j * 8 * OB_K + (KS * d + h) * 32)) : make_uint4(0, 0, 0, 0);
} else {
const uint32_t xs = sbase + S::XS;
for (int e = tid; e < m * (OB_K / 8); e += NTH) {
const int r = e / (OB_K / 8), ch = e % (OB_K / 8);
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(xs + r * OB_XSTRIDE + ch * 16),
"l"(x + (size_t)r * OB_K + ch * 8) : "memory");
}
asm volatile("cp.async.commit_group;\n" ::: "memory");
if (XM < 0 && tid == 0)
for (; issued < OB_CHUNKS; ++issued) issue_chunk(issued);
asm volatile("cp.async.wait_all;\n" ::: "memory");
__syncthreads();
}
#pragma unroll
for (int i = 0; i < ITER; ++i) {
const int kb = KS * i + h, c = kb / OB_KBC;
uint4 xv[TG];
if constexpr (XM > 0) {
#pragma unroll
for (int j = 0; j < TG; ++j) xv[j] = xr[i % XD][j];
if (i + XD < ITER) {
#pragma unroll
for (int j = 0; j < TG; ++j)
xr[i % XD][j] = tv[j] ? __ldg(reinterpret_cast<const uint4*>(xg + (size_t)j * 8 * OB_K + (kb + KS * XD) * 32)) : make_uint4(0, 0, 0, 0);
}
} else {
#pragma unroll
for (int j = 0; j < TG; ++j)
xv[j] = tv[j] ? *reinterpret_cast<const uint4*>(smem + S::XS + (j * 8 + g) * OB_XSTRIDE + (kb * 32 + 8 * t) * 2)
: make_uint4(0, 0, 0, 0);
}
if (KS >= OB_KBC || i % (OB_KBC / KS) == 0) {
ob_wait(bar0 + c * 8, 0);
if (tid == 0)
for (; issued < OB_CHUNKS && issued <= c + depth; ++issued) issue_chunk(issued);
}
const uint4* wb = reinterpret_cast<const uint4*>(smem + c * OB_CHUNK + (nl * OB_KBC + kb % OB_KBC) * 1024);
const uint4 w0 = wb[lane], w1 = wb[32 + lane];
#pragma unroll
for (int j = 0; j < TG; ++j) {
ob_mma(acc[j], w0, xv[j].x, xv[j].y);
ob_mma(acc[j], w1, xv[j].z, xv[j].w);
}
}
float* red = reinterpret_cast<float*>(smem + S::RED);
float* af = reinterpret_cast<float*>(smem + S::AF);
if (h > 0) {
#pragma unroll
for (int j = 0; j < TG; ++j) {
float* rb = red + ((h - 1) * OB_NT * 16 + nl * 16) * TB + j * 8 + 2 * t;
rb[g * TB] = acc[j][0];
rb[g * TB + 1] = acc[j][1];
rb[(g + 8) * TB] = acc[j][2];
rb[(g + 8) * TB + 1] = acc[j][3];
}
}
if (LATE_EPOCH && tid == 32) {
asm volatile("mov.b32 %0, %0;" : "+r"(cnt0));
s_epoch = cnt0 / OB_ARRIVE;
}
__syncthreads();
if (LATE_EPOCH && cta == 0 && tid < 32)
reinterpret_cast<float4*>(mom + ((s_epoch + 1) & 1) * 32 * 4)[tid] = make_float4(0.f, 0.f, 0.f, 0.f);
if (h == 0) {
#pragma unroll
for (int j = 0; j < TG; ++j) {
float v[4] = {acc[j][0], acc[j][1], acc[j][2], acc[j][3]};
#pragma unroll
for (int q = 1; q < KS; ++q) {
const float* rb = red + ((q - 1) * OB_NT * 16 + nl * 16) * TB + j * 8 + 2 * t;
v[0] += rb[g * TB];
v[1] += rb[g * TB + 1];
v[2] += rb[(g + 8) * TB];
v[3] += rb[(g + 8) * TB + 1];
}
const int tok = j * 8 + 2 * t, c0 = nl * 16 + g;
af[tok * OB_COLS + c0] = bf16r(v[0]);
af[(tok + 1) * OB_COLS + c0] = bf16r(v[1]);
af[tok * OB_COLS + c0 + 8] = bf16r(v[2]);
af[(tok + 1) * OB_COLS + c0 + 8] = bf16r(v[3]);
}
}
__syncthreads();
if (mode == 2) {
for (int e = tid; e < m * OB_COLS; e += NTH) out[(size_t)(e / OB_COLS) * OB_H + cta * OB_COLS + e % OB_COLS] = __float2bfloat16(af[e]);
return;
}
float av[CPT], rs[CPT];
float bsum = 0.f, rsum = 0.f, xsum = 0.f, ssum = 0.f;
#pragma unroll
for (int q = 0; q < CPT; ++q) {
av[q] = af[er * OB_COLS + ec + q];
rs[q] = al[q] * sv[q];
const float sc = be[q] * av[q];
bsum = fmaf(av[q], av[q], bsum);
rsum = fmaf(rs[q], rs[q], rsum);
xsum = fmaf(rs[q], sc, xsum);
ssum = fmaf(sc, sc, ssum);
}
#pragma unroll
for (int o = TPR / 2; o > 0; o /= 2) {
bsum += __shfl_xor_sync(0xffffffffu, bsum, o);
rsum += __shfl_xor_sync(0xffffffffu, rsum, o);
xsum += __shfl_xor_sync(0xffffffffu, xsum, o);
ssum += __shfl_xor_sync(0xffffffffu, ssum, o);
}
const unsigned epoch = s_epoch;
float* momb = mom + (epoch & 1) * 32 * 4;
if (rv && tid % TPR == 0 && mode != 4)
asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(momb + er * 4), "f"(bsum),
"f"(rsum), "f"(xsum), "f"(ssum) : "memory");
__syncthreads();
if (tid == 0) {
const unsigned target = (epoch + 1) * OB_ARRIVE;
asm volatile("red.release.gpu.global.add.u32 [%0], %1;" ::"l"(cnt), "r"(OB_ARRIVE / gridDim.x) : "memory");
unsigned v;
do {
asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(cnt) : "memory");
} while ((int)(v - target) < 0 && mode != 1);
}
__syncthreads();
pdl_trigger();
if (rv) {
const float4 mo = __ldcg(reinterpret_cast<const float4*>(momb + er * 4));
constexpr float inv_h = 1.0f / OB_H;
const float post_rstd = rsqrtf(mo.x * inv_h + post_eps);
const float pre_sum = fmaf(post_rstd, fmaf(post_rstd, mo.w, 2.0f * mo.z), mo.y);
const float pre_rstd = rsqrtf(fmaxf(pre_sum, 0.0f) * inv_h + pre_eps);
float ns[CPT];
__align__(16) __nv_bfloat16 ov[CPT];
#pragma unroll
for (int q = 0; q < CPT; ++q) {
const float normed = bf16r(av[q] * post_rstd);
ns[q] = fmaf(be[q], normed, rs[q]);
ov[q] = __float2bfloat16(ns[q] * pre_rstd * __bfloat162float(pw[q]));
}
#pragma unroll
for (int q = 0; q < CPT; q += 2)
*reinterpret_cast<float2*>(new_stream + (size_t)er * OB_H + col + q) = make_float2(ns[q], ns[q + 1]);
if constexpr (CPT == 8) {
*reinterpret_cast<uint4*>(out + (size_t)er * OB_H + col) = *reinterpret_cast<const uint4*>(ov);
} else if constexpr (CPT == 4) {
*reinterpret_cast<uint2*>(out + (size_t)er * OB_H + col) = *reinterpret_cast<const uint2*>(ov);
} else {
*reinterpret_cast<uint32_t*>(out + (size_t)er * OB_H + col) = *reinterpret_cast<const uint32_t*>(ov);
}
}
}
template <int TB, int WARPS, int COLS, int XM = 1>
void obnd_launch(const uint4* w, const __nv_bfloat16* x, const float* s, const float* a, const float* b,
const __nv_bfloat16* pw, __nv_bfloat16* o, float* ns, int m, float post_eps, float pre_eps, float* mom,
unsigned* cnt, int mode, int reps, int prewait, int depth, cudaStream_t st) {
constexpr int SM = ObSmem<TB, WARPS, COLS, XM>::BYTES;
static bool attr = false;
if (!attr) {
C10_CUDA_CHECK(cudaFuncSetAttribute(obnd_kernel<TB, WARPS, COLS, XM>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM));
if (COLS == 32)
C10_CUDA_CHECK(cudaFuncSetAttribute(obnd_kernel<TB, WARPS, COLS, XM>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
int per_sm = 0, dev = 0, sms = 0;
C10_CUDA_CHECK(cudaGetDevice(&dev));
C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, obnd_kernel<TB, WARPS, COLS, XM>, WARPS * 32, SM));
TORCH_CHECK(per_sm * sms >= OB_H / COLS, "o_bnd: grid of ", OB_H / COLS, " CTAs does not fit (", per_sm, " per SM)");
attr = true;
}
launch_pdl(obnd_kernel<TB, WARPS, COLS, XM>, dim3(OB_H / COLS), dim3(WARPS * 32), SM, st, w, x, s, a, b, pw, o, ns, m, post_eps,
pre_eps, mom, cnt, mode, reps, prewait, depth);
}
}
std::vector<torch::Tensor> o_bnd(torch::Tensor x, torch::Tensor wp, torch::Tensor stream, torch::Tensor alpha,
torch::Tensor beta, torch::Tensor pre_w, double post_eps, double pre_eps,
torch::Tensor mom, torch::Tensor cnt, int64_t mode) {
const int m = x.size(0);
TORCH_CHECK(x.is_contiguous() && x.size(1) == OB_K && m >= 1 && m <= 32 && stream.is_contiguous());
auto out = torch::empty({m, OB_H}, x.options());
auto ns = torch::empty({m, OB_H}, stream.options());
auto st = at::cuda::getCurrentCUDAStream();
auto* w = reinterpret_cast<const uint4*>(wp.data_ptr());
auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
auto* pw = reinterpret_cast<const __nv_bfloat16*>(pre_w.data_ptr());
auto* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
auto* c = reinterpret_cast<unsigned*>(cnt.data_ptr<int>());
const int warps = (int)((mode >> 8) & 31), md = (int)(mode & 15), reps = (int)((mode >> 4) & 15) + 1;
const int prewait = (int)((mode >> 13) & 1), dp = (int)((mode >> 16) & 15), depth = dp ? dp : 8;
TORCH_CHECK(mom.numel() >= reps * 32 * 4);
#define OBLX(TB_, X_) obnd_launch<TB_, 8, 64, X_>(w, xp, stream.data_ptr<float>(), alpha.data_ptr<float>(), \
beta.data_ptr<float>(), pw, o, ns.data_ptr<float>(), m, (float)post_eps, (float)pre_eps, mom.data_ptr<float>(), c, \
md, reps, prewait, depth, st)
#define OBL(TB_, W_, C_) obnd_launch<TB_, W_, C_>(w, xp, stream.data_ptr<float>(), alpha.data_ptr<float>(), \
beta.data_ptr<float>(), pw, o, ns.data_ptr<float>(), m, (float)post_eps, (float)pre_eps, mom.data_ptr<float>(), c, \
md, reps, prewait, depth, st)
const int cols = (int)((mode >> 20) & 1) ? 32 : 64;
const int xm = (int)((mode >> 24) & 15);
#define OBX(TB_) if (xm == 14) OBLX(TB_, -1); else OBL(TB_, 8, 64);
if (m <= 16) {
if (cols == 32) { if (warps == 16) OBL(16, 16, 32); else OBL(16, 8, 32); }
else { if (warps == 16) OBL(16, 16, 64); else OBX(16); }
} else {
if (cols == 32) { if (warps == 16) OBL(32, 16, 32); else OBL(32, 8, 32); }
else { if (warps == 16) OBL(32, 16, 64); else OBL(32, 8, 64); }
}
#undef OBX
#undef OBLX
#undef OBL
return {out, ns};
}
"""

_obnd_mod = None


def _obnd_ext():
    global _obnd_mod
    if _obnd_mod is None:
        _obnd_mod = load_inline(
            "okc_a53_obnd_v10_a163t_a176er",
            "std::vector<torch::Tensor> o_bnd(torch::Tensor x, torch::Tensor wp, torch::Tensor stream, "
            "torch::Tensor alpha, torch::Tensor beta, torch::Tensor pre_w, double post_eps, double pre_eps, "
            "torch::Tensor mom, torch::Tensor cnt, int64_t mode);",
            cuda_sources=OBND_SRC.replace("PDL_FNS", _PDL_FNS), functions=["o_bnd"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
    return _obnd_mod


_obnd_ext()
OBND_PLAN = {k: v for k, v in ((16, (64, 8, 3)), (32, (64, 8, 3))) if v is not None}
OBND_XM = -1
OBND_PREWAIT = 1


def _pack_o(w, cols):
    """o [8192, 1024] BF16 -> [8192 / cols CTAs][8 chunks][cols / 16 n-tiles][4 k-blocks][j][32 lanes][8]: _frag's
    order regrouped per CTA and chunk, j-major inside a k-block so a warp's fragment load is one contiguous 512 B."""
    n, k = w.shape
    f = _frag(w).reshape(n // 16, k // 32, 32, 2, 8).permute(0, 1, 3, 2, 4)
    f = f.reshape(n // cols, cols // 16, k // 128, 4, 2, 32, 8).permute(0, 2, 1, 3, 4, 5, 6)
    return f.contiguous()


def _obnd_plan(tokens):
    return OBND_PLAN.get(16 if tokens <= 16 else 32) if 9 <= tokens <= 32 else None


def _o_boundary(o, data, state):
    """_dense(o, "o") + the attention boundary at 9..32 tokens -> (ffn_input BF16, new stream FP32)."""
    cols, warps, depth = _obnd_plan(o.shape[0])
    alpha, beta, pre_w, post_eps, pre_eps = state["obnd_consts"]
    return _obnd_ext().o_bnd(o.contiguous(), state["o_pack"][cols], data["stream"].contiguous(), alpha, beta, pre_w,
                             post_eps, pre_eps, state["obnd_mom"], state["obnd_cnt"],
                             ((14 if OBND_XM < 0 else 0) << 24) | ((cols == 32) << 20)
                             | (depth << 16) | (OBND_PREWAIT << 13) | (warps << 8))


@triton.jit
def _pool_split_kernel(P, stride_p, OUT, LOG):
    """One token's row of the pooler + router GEMM (FP32 out): the pooler's 4096 columns rounded to BF16 (the BF16
    pooler output SGLang has), and the router logits = hi + lo, FP32."""
    t = tl.program_id(0)
    d = tl.arange(0, 4096)
    tl.store(OUT + t * 4096 + d, tl.load(P + t * stride_p + d).to(tl.bfloat16))
    n = tl.arange(0, 256)
    row = P + t * stride_p + 4096
    tl.store(LOG + t * 256 + n, tl.load(row + n) + tl.load(row + 256 + n))


def _pool_router(x, state):
    """Above DENSE_MAX_M tokens: the pooler and the router's hi/lo rows as one GEMM (the other decode box's try 14),
    -> (pooler output BF16 [T, 4096], router logits FP32 [T, 256])."""
    m = x.shape[0]
    pooled = torch.mm(x, state["pool_router"].t(), out_dtype=torch.float32)
    out = torch.empty((m, D_EXPERT), dtype=torch.bfloat16, device=x.device)
    logits = torch.empty((m, N_EXPERTS), dtype=torch.float32, device=x.device)
    _pool_split_kernel[(m,)](pooled, pooled.stride(0), out, logits, num_warps=8)
    return out, logits


POOL_SLICES = 1
POOL_LT_MIN, POOL_LT_MAX = 224, 256


def _pool_route(x, state):
    """_pool_router + SGLang's routing in one launch after the GEMM -> (pooler output BF16, topk weights, topk ids)."""
    m, k = x.shape
    if POOL_SLICES > 1:
        s, w = POOL_SLICES, state["pool_router"]
        kc, n = k // s, w.shape[0]
        x = x.contiguous()
        pooled = torch.empty((s, m, n), dtype=torch.float32, device=x.device)
        torch.ops.aten.bmm.dtype_out(x.as_strided((s, m, kc), (kc, k, 1)), w.as_strided((s, kc, n), (kc, 1, k)),
                                     torch.float32, out=pooled)
    elif POOL_LT_MIN <= m <= POOL_LT_MAX or POOL_LT128_MIN <= m <= POOL_LT128_MAX:
        pooled = torch.empty((1, m, state["pool_router"].shape[0]), dtype=torch.float32, device=x.device)
        _LTB.lt_run(x.contiguous(), state["pool_router"], pooled, POOL_LT_CFG if m >= POOL_LT_MIN else POOL_LT128_CFG)
        pooled = pooled[0]
    else:
        pooled = torch.mm(x, state["pool_router"].t(), out_dtype=torch.float32)
    out = torch.empty((m, D_EXPERT), dtype=torch.bfloat16, device=x.device)
    topk_weights = torch.empty((m, TOP_K), dtype=torch.float32, device=x.device)
    topk_ids = torch.empty((m, TOP_K), dtype=torch.int32, device=x.device)
    r = state["routing"]
    _UNPOOL.pool_route_run(pooled, out, state["router_bias32"], topk_weights, topk_ids, r.router_output_multiplier,
                           r.route_scale, r.router_score_division_eps)
    return out, topk_weights, topk_ids


def _router_hilo(x, state):
    """FP32 logits [m, 256] of BF16 x on the router's BF16 hi/lo pair, FP32 accumulation (as SGLang above 8 tokens)."""
    m = x.shape[0]
    if m <= ROUTER12_MAX_M and state["router12"] is not None:
        wp, base, eoff, ecode, edelta = state["router12"]
        return _r12_ext().router12_mm(x.contiguous(), wp, base, eoff, ecode, edelta, state["router_ws"],
                                      state["router_cnt"])
    if m <= ROUTER_MAX_M:
        return _proj_ext().router_mm(x.contiguous(), state["router_frag"], state["router_ws"], state["router_cnt"])
    acc = torch.mm(x, state["router_hilo"].t(), out_dtype=torch.float32)
    return acc[:, :N_EXPERTS] + acc[:, N_EXPERTS:]


def _param(w):
    return nn.Parameter(w.contiguous(), requires_grad=False)


def _norm(cls, w, size, eps, **kw):
    """A Muse norm module holding w (applied as 1 + w), as the checkpoint loads it."""
    norm = cls(size, eps=eps, has_weight=w is not None, zero_centered_gamma=True, **kw)
    if w is not None:
        norm.weight = _param(w)
        norm.precompute_effective_weight()
    return norm


def _residual(w):
    gate = MuseSpark1xNormPreservingResidualConnection(HIDDEN, temperature=0.3)
    gate.gate = _param(w)
    gate.precompute_coefficients()
    return gate


def _marlin_bank(weights):
    """The local experts in Marlin's layout, via SGLang's own loader step."""
    device = weights["w13"].device
    layer = types.SimpleNamespace(
        quant_config=types.SimpleNamespace(group_size=16),
        moe_runner_config=types.SimpleNamespace(is_gated=True),
        intermediate_size_per_partition=weights["w13"].shape[1] // 2,
        params_dtype=torch.bfloat16,
        w13_weight=weights["w13"].contiguous(),
        w2_weight=weights["w2"].contiguous(),
        w13_weight_scale=weights["w13_sf"].contiguous(),
        w2_weight_scale=weights["w2_sf"].contiguous(),
        w13_weight_scale_2=weights["w13_gs"].contiguous(),
        w2_weight_scale_2=weights["w2_gs"].contiguous(),
    )
    prepare_moe_nvfp4_layer_for_marlin(layer)
    expert_map = torch.full((N_EXPERTS,), -1, dtype=torch.int32, device=device)
    expert_map[:LOCAL_EXPERTS] = torch.arange(LOCAL_EXPERTS, dtype=torch.int32, device=device)
    return {
        "w13": layer.w13_weight.data, "w13_s": layer.w13_weight_scale.data, "w13_gs": layer.w13_weight_scale_2.data,
        "w2": layer.w2_weight.data, "w2_s": layer.w2_weight_scale.data, "w2_gs": layer.w2_weight_scale_2.data,
        "expert_map": expert_map, "size_n": layer.intermediate_size_per_partition,
        "workspace": marlin_make_workspace(device, max_blocks_per_sm=4),
    }



def _own_bank(weights):
    """The local experts prepacked for the own grouped GEMM (lossless: E2M1 codes permuted, E4M3 scales as bytes),
    or None when a scale is not a positive normal E4M3 (the fast scale decode needs that; Marlin runs instead)."""
    w13, w13_sf, w2, w2_sf = weights["w13"], weights["w13_sf"], weights["w2"], weights["w2_sf"]
    if w13.shape[0] != OWN_LOCAL or not (_scales_fast_ok(w13_sf) and _scales_fast_ok(w2_sf)):
        return None
    device = w13.device
    I2, H2 = w13.shape[1], w13.shape[2] * 2
    H, I = w2.shape[1], w2.shape[2] * 2
    maps1 = _index_maps(1, I2, H2, device)
    q13, s13 = _prepack(w13, w13_sf, maps1)
    del maps1
    maps2 = _index_maps(2, H, I, device)
    q2, s2 = _prepack(w2, w2_sf, maps2)
    del maps2
    bank = {"w13q": q13, "w13s": s13, "gs13": weights["w13_gs"].float().contiguous(),
            "w2q": q2, "w2s": s2, "gs2": weights["w2_gs"].float().contiguous(), "I": I, "H": H,
            "w13m": _merge(q13, s13), "w2m": _merge(q2, s2),
            "sched": torch.zeros(FUSED_SCHED_INTS, dtype=torch.int32, device=device),
            "skws": torch.empty(264 * 8 * 16 * 256, dtype=torch.float32, device=device),
            "skflags": torch.zeros(264, dtype=torch.int32, device=device)}
    if V6_S5:
        w13m5, w2m5 = _s5_repack(bank["w13m"]), _s5_repack(bank["w2m"])
        if w13m5 is not None and w2m5 is not None:
            bank["w13m5"], bank["w2m5"] = w13m5, w2m5
        else:
            _fused_big_module(False)
            if V6_P1 and V12_N32_S5:
                _fused_n32_module(False)
    return bank


def prepare(weights):
    device = weights["qkv_gate"].device
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    r12 = _pack_router12(hi, lo)
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, 64, 2, dtype=torch.float, device=device) / 64))
    freqs = torch.einsum("i,j -> ij", torch.arange(ROPE_POSITIONS, dtype=torch.float, device=device), inv_freq)
    pre_ffn = _norm(MuseSpark1xRMSNorm, weights["pre_ffn_norm"], HIDDEN, RMS_EPS)
    next_pre_attn = _norm(MuseSpark1xRMSNorm, weights["next_pre_attn_norm"], HIDDEN, RMS_EPS)
    post_attn = _norm(MuseSpark1xRMSNorm, None, HIDDEN, POST_NORM_EPS, is_post_norm=True,
                      post_norm_gain_center_type="one", residual_id=1)
    post_ffn = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_ffn_norm"], HIDDEN, POST_NORM_EPS,
                     is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
    post_expert = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_expert_norm"], D_EXPERT, POST_NORM_EPS,
                        is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
    for name, cfg in list(LT_PINS.items()) + list(LT_PINS_HI.items()):
        _LT.lt_plan(cfg[1], weights[name].shape[0], weights[name].shape[1], *cfg[2:])
    state = {
        "dense": {name: weights[name].contiguous() for name in ("qkv_gate", "o", "pooler", "unpooler")},
        "dense_t": {name: weights[name].t().contiguous() for name, cfg in LT_PINS.items() if cfg[2]},
        "router": router.contiguous(),
        "router_t": router.t().contiguous(),
        "router_hilo": torch.cat([hi, lo], 0).contiguous(),
        "pool_router": torch.cat([weights["pooler"], hi, lo], 0).contiguous(),
        "router_frag": _pack_router(hi, lo),
        "router12": r12,
        "rt": None if r12 is None else _pack_rt(r12),
        "rt_slots": torch.zeros(8 * 32 * 256, dtype=torch.float32, device=device),
        "rt_cnt": torch.zeros(4, dtype=torch.int32, device=device),
        "router_ws": torch.zeros(16 * 16 * ROUTER_MAX_M, dtype=torch.float32, device=device),
        "router_cnt": torch.zeros(16, dtype=torch.int32, device=device),
        "frag": {name: _frag(weights[name].contiguous()).contiguous() for name in ("qkv_gate", "o", "pooler", "unpooler")},
        "dense_ws": torch.zeros(8192 * DENSE_MAX_M, dtype=torch.float32, device=device),
        "dense_cnt": torch.zeros(8192 // 16 * DENSE_MAX_M // 8, dtype=torch.int32, device=device),
        "d12": _d12_bank(weights),
        "d12_ws": torch.zeros(8192 * D12_MAX_M, dtype=torch.float32, device=device),
        "d12_cnt": torch.zeros(4096, dtype=torch.int32, device=device),
        "vblk_cnt": torch.zeros(1 + 64 * 1024, dtype=torch.int32, device=device),
        "routing": FusedMuseSparkRouting(expert_bias=weights["router_bias"].float().contiguous(), route_scale=1.0,
                                         router_output_multiplier=0.1767766952966369,
                                         router_score_division_eps=1e-15),
        "router_bias32": weights["router_bias"].float().contiguous(),
        "cos_sin": torch.cat((freqs.cos(), freqs.sin()), dim=-1),
        "qk_norm": FusedQKNorm(head_dim=64, num_q_heads=16, num_kv_heads=2, eps=RMS_EPS),
        "o_norm_gate": FusedRMSNormGate(MuseSpark1xRMSNorm(64, eps=RMS_EPS, has_weight=False), True, 64),
        "attn_boundary": FusedPostNormResidualPreNorm(post_attn, _residual(weights["attn_residual_gate"]), pre_ffn),
        "ffn_boundary": FusedPostNormResidualPreNorm(post_ffn, _residual(weights["ffn_residual_gate"]), next_pre_attn),
        "pre_expert_norm": _norm(MuseSpark1xRMSNorm, weights["pre_expert_norm"], D_EXPERT, RMS_EPS),
        "pre_expert_w32": (weights["pre_expert_norm"].float() + 1.0).contiguous(),
        "post_expert_w": post_expert._get_effective_weight().detach().to(torch.bfloat16),
        "post_expert_wf": post_expert._get_effective_weight().detach().to(torch.bfloat16).float().contiguous(),
        "bank": _marlin_bank(weights),
        "own": _own_bank(weights),
        "m8": _m8_bank(weights),
        "unpool_w": weights["unpooler"][:UNPOOL_SLICE].contiguous(),
        "unpool_ws": torch.zeros(8 * UNPOOL_MAX_TOKENS * UNPOOL_SLICE, dtype=torch.float32, device=device),
        "unpool_cnt": torch.zeros(16, dtype=torch.int32, device=device),
        "side_streams": (torch.cuda.Stream(device), torch.cuda.Stream(device)),
        "crit_stream": torch.cuda.Stream(device, priority=torch.cuda.Stream.priority_range()[1]),
        "pr_parts": torch.zeros(32 * 8 * N_EXPERTS, dtype=torch.float32, device=device),
        "pr_logits": torch.zeros(8 * N_EXPERTS, dtype=torch.float32, device=device),
        "pr_cnt": torch.zeros(8, dtype=torch.int32, device=device),
        "_modules": (pre_ffn, next_pre_attn, post_attn, post_ffn, post_expert),
    }
    bnd = state["attn_boundary"]
    bnd._ensure_cached_weights(torch.bfloat16)
    state["obnd_consts"] = (bnd._cc_alpha, bnd._cc_beta, bnd._cc_pre_weight, float(bnd._post_norm.eps),
                            float(bnd._pre_norm.eps))
    state["o_pack"] = {cols: _pack_o(weights["o"].contiguous(), cols) for cols in {p[0] for p in OBND_PLAN.values()}}
    state["obnd_mom"] = torch.zeros(2 * 32 * 4, dtype=torch.float32, device=device)
    state["obnd_cnt"] = torch.zeros(2, dtype=torch.int32, device=device)
    state["qkv_sk"] = _sk_pack(weights["qkv_gate"].contiguous())
    assert not bnd._post_norm.has_weight and not bnd._post_norm_is_input_scale
    state["o_sk"] = _sk_pack(weights["o"].contiguous())
    state["gb_mom"] = torch.zeros(2 * 256 * 4, dtype=torch.int64, device=device)
    state["gb_cnt"] = torch.zeros(1, dtype=torch.int32, device=device)
    state["up12"] = _up12_bank(weights)
    state["fmoe"] = _fused_bank(weights, weights["post_expert_norm"].float() + 1.0) if state["m8"] is None else None
    state["ub"] = _ub_state(state["ffn_boundary"], device) if ("unpooler", 32) in state["d12"] else None
    if state["ub"] is not None:
        etab = _ub_etab(state["d12"][("unpooler", 32)])
        state["ub"] = None if etab is None else {**state["ub"], **etab}
    del freqs
    torch.cuda.synchronize()
    return state


def _moe_block_m(tokens):
    """Marlin's moe_block_size: 8 up to 16 tokens, 16 above (SGLang's rule picks 48/64 at 128/256 tokens; F3)."""
    return 8 if tokens <= 16 else 16


def _moe_atomic(tokens):
    """Split-K partials reduced by atomic adds into the BF16 output, not Marlin's serial FP32 lock chain (F4)."""
    return True


FUSED_NORM_MAX_TOKENS = 8


def _experts(x, topk_weights, topk_ids, local_start, state, parts=False, normed=False, ramp=False):
    """The pre-expert norm and MuseSpark1xFp4Experts._marlin_expert_outputs with its post-expert-norm finalize, with
    our route and finalize; x is the pooler's output (the route or gather kernel applies the norm)."""
    num_tokens = x.shape[0]
    n_routes = num_tokens * TOP_K
    max_units = min(OWN_LOCAL, n_routes) + (n_routes + NT_MAX - 1) // NT_MAX
    if state["own"] is not None and num_tokens >= FUSED_MIN_TOKENS and max_units <= MAX_UNITS:
        return _fused_own_experts(x, topk_weights, topk_ids, local_start, state)
    if num_tokens <= M8_MAX_TOKENS and state["m8"] is not None:
        if normed:
            return _m8_experts(x, topk_weights, topk_ids, local_start, state, norm=True)
        xn = torch.empty_like(x)
        if ramp:
            _m8_module().m8_pre_norm(x.contiguous(), state["pre_expert_w32"], xn, RMS_EPS)
            return _m8_experts(xn, topk_weights, topk_ids, local_start, state, norm=2)
        _moe_ext().moe_pre_norm(x.contiguous(), state["pre_expert_w32"], xn, RMS_EPS)
        return _m8_experts(xn, topk_weights, topk_ids, local_start, state)
    if state["own"] is not None and num_tokens >= OWN_MIN_TOKENS and max_units <= MAX_UNITS:
        return _own_experts(x, topk_weights, topk_ids, local_start, state, max_units)
    if state["fmoe"] is not None and num_tokens < OWN_MIN_TOKENS:
        xn = torch.empty_like(x)
        _moe_ext().moe_pre_norm(x.contiguous(), state["pre_expert_w32"], xn, RMS_EPS)
        if parts:
            return _fused_experts_parts(xn, topk_weights, topk_ids, local_start, state["fmoe"])
        return _fused_experts(xn, topk_weights, topk_ids, local_start, state["fmoe"])
    norm_rows = num_tokens if num_tokens <= FUSED_NORM_MAX_TOKENS else 0
    if norm_rows:
        x = x.contiguous()
        xn = torch.empty_like(x)
    else:
        x = xn = state["pre_expert_norm"](x).contiguous()
    bank = state["bank"]
    num_tokens, size_k = x.shape
    size_n = bank["size_n"]
    gemm1_n = 2 * size_n
    dev = x.device
    bm = _moe_block_m(num_tokens)
    max_blocks = (n_routes + bm - 1) // bm + LOCAL_EXPERTS
    sorted_ids = torch.empty((max_blocks * bm,), dtype=torch.int32, device=dev)
    block_experts = torch.empty((max_blocks,), dtype=torch.int32, device=dev)
    n_padded = torch.empty((1,), dtype=torch.int32, device=dev)
    slot_local = torch.empty((n_routes,), dtype=torch.int32, device=dev)
    _moe_ext().moe_route(topk_ids, local_start, bm, sorted_ids, block_experts, n_padded, slot_local, x,
                         state["pre_expert_w32"], xn, norm_rows, RMS_EPS)
    x = xn
    topk_weights = topk_weights.to(torch.float32).contiguous()
    cache2 = torch.empty((n_routes, size_n), device=dev, dtype=x.dtype)
    cache13 = torch.empty((n_routes * max(gemm1_n, size_k),), device=dev, dtype=x.dtype)
    cache1 = cache13[: n_routes * gemm1_n].view(-1, gemm1_n)
    cache3 = cache13[: n_routes * size_k].view(-1, size_k)
    common = dict(moe_block_size=bm, mul_topk_weights=False, is_ep=False,
                  b_q_type=scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=_moe_atomic(num_tokens),
                  use_fp32_reduce=True, is_zp_float=False)
    ws = bank["workspace"]
    cache1 = moe_wna16_marlin_gemm(
        x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=TOP_K,
        size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
    silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=slot_local, expert_step=1)
    y = moe_wna16_marlin_gemm(
        cache2, cache3, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=1,
        size_m=n_routes, size_n=size_k, size_k=size_n, **common)
    out = torch.empty((num_tokens, size_k), device=dev, dtype=x.dtype)
    _moe_ext().moe_finalize(y, topk_weights, slot_local, state["post_expert_w"], out, POST_NORM_EPS)
    return out



def _own_experts(x, topk_weights, topk_ids, local_start, state, max_units):
    """Box A's grouped GEMM path: route, gather, GEMM1 + SwiGLU, GEMM2, post-expert norm and weighted sum."""
    own = state["own"]
    x = x.contiguous()
    M, H = x.shape
    I = own["I"]
    R = M * TOP_K
    dev = x.device
    route_of_pos = torch.empty(R, dtype=torch.int32, device=dev)
    pos_of_route = torch.empty(R, dtype=torch.int32, device=dev)
    units = torch.empty(2 + 3 * MAX_UNITS, dtype=torch.int32, device=dev)
    xs = torch.empty((R, H), dtype=torch.bfloat16, device=dev)
    inter = torch.empty((R, I), dtype=torch.bfloat16, device=dev)
    y = torch.empty((R, H), dtype=torch.bfloat16, device=dev)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    _own_module().moe_forward(x, topk_ids.to(torch.int32).contiguous(), topk_weights.to(torch.float32).contiguous(),
                              own["w13q"], own["w13s"], own["gs13"], own["w2q"], own["w2s"], own["gs2"],
                              state["post_expert_wf"], route_of_pos, pos_of_route, units, xs, inter, y, out,
                              local_start, max_units, state["pre_expert_w32"], RMS_EPS)
    return out


SPLIT_MAX_M = 32
SPLIT_L = -80
SPLIT_S = 2


def _fused_own_experts(x, topk_weights, topk_ids, local_start, state):
    """Box A's persistent fused path: one launch for routing, gather + pre-expert norm, GEMM1 + SwiGLU and GEMM2,
    then the post-expert norm and weighted sum."""
    own = state["own"]
    x = x.contiguous()
    M, H = x.shape
    I = own["I"]
    R = M * TOP_K
    dev = x.device
    pos_of_route = torch.empty(R, dtype=torch.int32, device=dev)
    xs = torch.empty((R, H), dtype=torch.bfloat16, device=dev)
    inter = torch.empty((R, I), dtype=torch.bfloat16, device=dev)
    y = torch.empty((R, H), dtype=torch.bfloat16, device=dev)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    args = (x, topk_ids.to(torch.int32).contiguous(), topk_weights.to(torch.float32).contiguous(),
            own["w13m"], own["gs13"], own["w2m"], own["gs2"], state["post_expert_wf"],
            pos_of_route, xs, inter, y, out, own["sched"], local_start, state["pre_expert_w32"], RMS_EPS)
    if M >= FUSED_BIG_MIN_TOKENS:
        if "w13m5" in own:
            args = args[:3] + (own["w13m5"], own["gs13"], own["w2m5"]) + args[6:]
        _fused_big_module("w13m5" in own).moe_forward(*args, FIN_MODE_BIG)
    elif not V6_P1:
        _fused_own_module().moe_forward(*args, int(x.shape[0] <= FIN_PDL_MAX_M))
    else:
        split = M <= SPLIT_MAX_M
        if M <= 32:
            n32_s5 = V12_N32_S5 and "w13m5" in own
            if n32_s5:
                args = args[:3] + (own["w13m5"], own["gs13"], own["w2m5"]) + args[6:]
            mod = _fused_n32_module(n32_s5)
        else:
            mod = _fused_own_module()
        mod.moe_forward(
            *args, int(x.shape[0] <= FIN_PDL_MAX_M), own["skws"], own["skflags"], SPLIT_L if split else 0, SPLIT_S)
    return out


FIN_PDL_MAX_M = D12_MAX_M

POOL_SSQ = True
T8_RAMP = True

FUSED_MAX_BATCH = 1


QKV_SLICES = 4
GATE_IN_MERGE = 1
QKN_WARPS = 4
QKN_BM = 8
QKV_SLICE_MIN = DENSE_MAX_M + 1


LTB_SRC = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <map>
#include <vector>
#include <tuple>
static cublasLtHandle_t g_lt = nullptr;
struct Desc { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a, b, c; };
static std::map<std::tuple<int64_t,int64_t,int64_t,int64_t>, Desc> g_desc;
static Desc& desc(int64_t T, int64_t N, int64_t K, int64_t S) {
auto key = std::make_tuple(T, N, K, S);
auto it = g_desc.find(key);
if (it != g_desc.end()) return it->second;
if (!g_lt) cublasLtCreate(&g_lt);
Desc d{};
int64_t kc = K / S;
cublasLtMatmulDescCreate(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, kc, N, K);
cublasLtMatrixLayoutCreate(&d.b, CUDA_R_16BF, kc, T, K);
cublasLtMatrixLayoutCreate(&d.c, CUDA_R_32F, N, T, N);
int32_t bc = (int32_t)S; int64_t sa = kc, sb = kc, sc = T * N;
for (auto l : {d.a, d.b, d.c}) cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
cublasLtMatrixLayoutSetAttribute(d.a, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sa, sizeof(sa));
cublasLtMatrixLayoutSetAttribute(d.b, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sb, sizeof(sb));
cublasLtMatrixLayoutSetAttribute(d.c, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sc, sizeof(sc));
return g_desc.emplace(key, d).first->second;
}
static bool make_algo(Desc& d, const int64_t* cfg, cublasLtMatmulAlgo_t* algo, size_t* ws) {
if (cublasLtMatmulAlgoInit(g_lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_32F, CUDA_R_32F,
(int)cfg[0], algo) != CUBLAS_STATUS_SUCCESS) return false;
uint32_t tile = cfg[1], st = cfg[2], cu = cfg[4], sk = cfg[5], red = cfg[6];
uint16_t cl = cfg[3];
cublasLtMatmulAlgoConfigSetAttribute(algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile));
cublasLtMatmulAlgoConfigSetAttribute(algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &st, sizeof(st));
cublasLtMatmulAlgoConfigSetAttribute(algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cl, sizeof(cl));
cublasLtMatmulAlgoConfigSetAttribute(algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &cu, sizeof(cu));
cublasLtMatmulAlgoConfigSetAttribute(algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk));
cublasLtMatmulAlgoConfigSetAttribute(algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red));
cublasLtMatmulHeuristicResult_t r;
if (cublasLtMatmulAlgoCheck(g_lt, d.op, d.a, d.b, d.c, d.c, algo, &r) != CUBLAS_STATUS_SUCCESS) return false;
*ws = r.workspaceSize;
return true;
}
static void read_cfg(const cublasLtMatmulAlgo_t& a, int64_t* cfg) {
int algo_id; uint32_t tile = 0, st = 0, cu = 0, sk = 0, red = 0; uint16_t cl = 0; size_t w;
cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_ID, &algo_id, sizeof(algo_id), &w);
cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &w);
cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_STAGES_ID, &st, sizeof(st), &w);
cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cl, sizeof(cl), &w);
cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &cu, sizeof(cu), &w);
cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk), &w);
cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red), &w);
cfg[0] = algo_id; cfg[1] = tile; cfg[2] = st; cfg[3] = cl; cfg[4] = cu; cfg[5] = sk; cfg[6] = red;
}
torch::Tensor lt_heur(int64_t T, int64_t N, int64_t K, int64_t S, int64_t n) {
Desc& d = desc(T, N, K, S);
cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref);
size_t ws = 0;
cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
std::vector<cublasLtMatmulHeuristicResult_t> r(n);
int got = 0;
cublasLtMatmulAlgoGetHeuristic(g_lt, d.op, d.a, d.b, d.c, d.c, pref, (int)n, r.data(), &got);
auto out = torch::zeros({got, 7}, torch::kInt64);
for (int i = 0; i < got; ++i) read_cfg(r[i].algo, out.data_ptr<int64_t>() + 7 * i);
return out;
}
torch::Tensor lt_check(int64_t T, int64_t N, int64_t K, int64_t S, torch::Tensor cfgs) {
Desc& d = desc(T, N, K, S);
auto ok = torch::zeros({cfgs.size(0)}, torch::kInt64);
for (int64_t i = 0; i < cfgs.size(0); ++i) {
cublasLtMatmulAlgo_t a; size_t w;
ok.data_ptr<int64_t>()[i] = make_algo(d, cfgs.data_ptr<int64_t>() + 7 * i, &a, &w) && w == 0;
}
return ok;
}
std::vector<std::vector<int64_t>> lt_caps(int64_t T, int64_t N, int64_t K, int64_t S) {
desc(T, N, K, S);
int ids[256]; int n = 0;
cublasLtMatmulAlgoGetIds(g_lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_32F, CUDA_R_32F,
256, ids, &n);
std::vector<std::vector<int64_t>> res;
for (int i = 0; i < n; ++i) {
cublasLtMatmulAlgo_t a;
if (cublasLtMatmulAlgoInit(g_lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_32F, CUDA_R_32F,
ids[i], &a) != CUBLAS_STATUS_SUCCESS) continue;
size_t sz = 0;
std::vector<int64_t> row{ids[i]};
cublasLtMatmulAlgoCapGetAttribute(&a, CUBLASLT_ALGO_CAP_TILE_IDS, nullptr, 0, &sz);
std::vector<uint32_t> tiles(sz / 4);
if (sz) cublasLtMatmulAlgoCapGetAttribute(&a, CUBLASLT_ALGO_CAP_TILE_IDS, tiles.data(), sz, &sz);
row.push_back((int64_t)tiles.size());
for (auto t : tiles) row.push_back(t);
sz = 0;
cublasLtMatmulAlgoCapGetAttribute(&a, CUBLASLT_ALGO_CAP_STAGES_IDS, nullptr, 0, &sz);
std::vector<uint32_t> sts(sz / 4);
if (sz) cublasLtMatmulAlgoCapGetAttribute(&a, CUBLASLT_ALGO_CAP_STAGES_IDS, sts.data(), sz, &sz);
row.push_back((int64_t)sts.size());
for (auto t : sts) row.push_back(t);
int32_t cmax = 0;
cublasLtMatmulAlgoCapGetAttribute(&a, CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX, &cmax, sizeof(cmax), &sz);
row.push_back(cmax);
res.push_back(row);
}
return res;
}
void lt_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor cfg) {
int64_t T = x.size(0), K = x.size(1), N = w.size(0), S = out.size(0);
Desc& d = desc(T, N, K, S);
cublasLtMatmulAlgo_t a; size_t ws;
static std::map<std::vector<int64_t>, cublasLtMatmulAlgo_t> cache;
std::vector<int64_t> key(cfg.data_ptr<int64_t>(), cfg.data_ptr<int64_t>() + 7);
key.push_back(T); key.push_back(S);
auto it = cache.find(key);
if (it == cache.end()) {
TORCH_CHECK(make_algo(d, cfg.data_ptr<int64_t>(), &a, &ws), "config rejected");
it = cache.emplace(key, a).first;
}
float alpha = 1.f, beta = 0.f;
TORCH_CHECK(cublasLtMatmul(g_lt, d.op, &alpha, w.data_ptr(), d.a, x.data_ptr(), d.b, &beta, out.data_ptr(), d.c,
out.data_ptr(), d.c, &it->second, nullptr, 0, at::cuda::getCurrentCUDAStream())
== CUBLAS_STATUS_SUCCESS, "lt_run failed");
}
"""
_LTB = load_inline("okc_ltb_s155v1", LTB_SRC, functions=["lt_run"], extra_ldflags=["-lcublasLt"], with_cuda=True,
                   verbose=False)
QKV_LT_MIN = DENSE_MAX_M + 97
QKV_LT_CFG = torch.tensor([66, 183, 35, 2, 0, 1, 0], dtype=torch.int64)
POOL_LT_CFG = torch.tensor([66, 183, 35, 2, 0, 1, 0], dtype=torch.int64)
POOL_LT128_MIN, POOL_LT128_MAX = 128, 128
POOL_LT128_CFG = torch.tensor([66, 124, 35, 5, 2, 1, 0], dtype=torch.int64)


def _qkv_slices(x, state):
    """(FP32 K-slices [S, T, 2304] of x @ qkv_gate.T, BF16 [T, 2304] buffer for the gate columns)."""
    m, k = x.shape
    x = x.contiguous()
    w = state["dense"]["qkv_gate"]
    if QKV_LT_MIN and m >= QKV_LT_MIN:
        slices = torch.empty((2, m, 2304), dtype=torch.float32, device=x.device)
        _LTB.lt_run(x, w, slices, QKV_LT_CFG)
        return slices, torch.empty((m, 2304), dtype=torch.bfloat16, device=x.device)
    s = QKV_SLICES
    kc = k // s
    slices = torch.empty((s, m, 2304), dtype=torch.float32, device=x.device)
    torch.ops.aten.bmm.dtype_out(x.as_strided((s, m, kc), (kc, k, 1)), w.as_strided((s, kc, 2304), (kc, 1, k)),
                                 torch.float32, out=slices)
    return slices, torch.empty((m, 2304), dtype=torch.bfloat16, device=x.device)


def _side_stream(state):
    """The prepared pool stream that isn't the current one (asserted while capturing: a side branch on the capture
    stream would serialize). One host print per prepare says whether the first pool stream collided."""
    main_stream = torch.cuda.current_stream()
    side_stream = next(st for st in state["side_streams"] if st != main_stream)
    if torch.cuda.is_current_stream_capturing():
        assert side_stream != main_stream, "the side branch would serialize on the capture stream"
        if not state.get("side_logged"):
            state["side_logged"] = True
            print(f"[side stream] capture collides with pool stream 0: {state['side_streams'][0] == main_stream}",
                  flush=True)
    return side_stream


import os


def _gd_ok(cfg, state):
    entry = state["d12"].get(("qkv_gate", 8))
    return (cfg["batch"] == 1 and 2 <= cfg["tokens"] <= 8 and bool(cfg["window"]) and not _sld_ok(cfg)
            and cfg["q_len"] >= 2 and (cfg["window"] + cfg["q_len"] - 1 + 15) // 16 <= 8 * 8 * 3
            and _fused_ok(cfg) and SLIDING_SEL >= 1 and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2
            and cfg["head_dim"] == 64 and _obnd_plan(cfg["tokens"]) is None and entry is not None
            and entry[0] == "a" and D12_PLAN[("qkv_gate", 8)] == ("a", 8, 1, 0, 8, 2)
            and state["dense"]["qkv_gate"].shape[0] == 2304)


def kernel_fn(data, state):
    cfg = data["config"]
    if not cfg["window"] or cfg["tokens"] < QKV_SLICE_MIN or cfg["q_len"] == 1:
        return _kernel_fn(data, state)
    main, crit = torch.cuda.current_stream(), state["crit_stream"]
    crit.wait_stream(main)
    with torch.cuda.stream(crit):
        out = _kernel_fn(data, state)
    main.wait_stream(crit)
    if not torch.cuda.is_current_stream_capturing():
        for tensor in out:
            tensor.record_stream(main)
    return out


def _kernel_fn(data, state):
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    if (QKV_SLICES and tokens >= QKV_SLICE_MIN and length > 1 and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2
            and cfg["head_dim"] == 64 and ((cfg["window"] and _splits(cfg)) or _vfull_ok(cfg))):
        slices, qkv = _qkv_slices(data["attn_input"], state)
        o = (_attention_comp(qkv, data, cfg, state["cos_sin"], slices, _side_stream(state)) if cfg["window"] else
             _attention_full_verify(qkv, data, cfg, state["cos_sin"], slices,
                                    bool(MZ_TRIG and GB_ON and GB_PDL and GB_MIN <= tokens <= GB_MAX)))
        if GB_ON and GB_MIN <= tokens <= GB_MAX:
            return _after_attention(data, cfg, state, None, _gemm_bnd(o, data, state))
        attn_output = _dense(o, "o", HIDDEN, state)
        return _after_attention(data, cfg, state, attn_output)
    if _gd_ok(cfg, state):
        x = data["attn_input"].contiguous()
        qkv = torch.empty((tokens, 2304), dtype=torch.bfloat16, device=x.device)
        _qkv_part(x, qkv, 0, state)
        a = _attention_fused_sliding(qkv, data, cfg, state["cos_sin"], gd=True)
        o = torch.empty((tokens, 1024), dtype=torch.bfloat16, device=x.device)
        _qkv_part(x, o, 2, state, a)
        attn_output = _dense(o, "o", HIDDEN, state)
        return _after_attention(data, cfg, state, attn_output)
    qkv = _dense(data["attn_input"], "qkv_gate", 2304, state)
    if _sld_ok(cfg):
        o = _attention_sliding_decode(qkv, data, cfg, state["cos_sin"])
    elif (batch <= FUSED_MAX_BATCH or length == 1) and _fused_ok(cfg):
        o = _attention_fused_sliding(qkv, data, cfg, state["cos_sin"])
    elif (length == 1 and cfg["page_size"] == 1 and not cfg["window"] and FLAT_MIN_BATCH <= batch <= 64
          and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64):
        o = _attention_full_decode(qkv, data, cfg, state["cos_sin"])
    elif length == 1 and cfg["page_size"] in (1, 64):
        o = _attention_decode(qkv, data, cfg, state["cos_sin"])
    elif _vfull_ok(cfg) and batch == 1 and VBLK:
        o = _attention_verify1(qkv, data, cfg, state)
    elif _vfull_ok(cfg):
        o = _attention_full_verify(qkv, data, cfg, state["cos_sin"])
    else:
        o = _attention_comp(qkv, data, cfg, state["cos_sin"], None, _side_stream(state))
    if _obnd_plan(tokens) is not None:
        return _after_attention(data, cfg, state, None, _o_boundary(o, data, state))
    attn_output = _dense(o, "o", HIDDEN, state)
    return _after_attention(data, cfg, state, attn_output)


def _attention_fa3(qkv, data, cfg, state):
    """SGLang's path: FusedQKNorm, the cache store, FA3 and FusedRMSNormGate."""
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    if cfg["rope_theta"]:
        q, k = state["qk_norm"](qkv, data["positions"], state["cos_sin"])
    else:
        q, k = state["qk_norm"](qkv)
    v = qkv[:, hq * d + hkv * d: hq * d + 2 * hkv * d]
    gate = qkv[:, hq * d + 2 * hkv * d:]
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    scaled = cfg["kv_scale"] != 1.0
    k = k.reshape(tokens, hkv * d)
    if scaled:
        k, v = k / data["k_scale"], v / data["v_scale"]
    store_cache(k.to(FP8).view(torch.uint8), v.to(FP8).view(torch.uint8),
                k_cache.view(-1, hkv * d).view(torch.uint8), v_cache.view(-1, hkv * d).view(torch.uint8),
                data["cache_loc"], reserved_skip_index=-1)
    window = cfg["window"]
    descale = {}
    if scaled:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
    out = flash_attn_with_kvcache(
        q=q.view(tokens, hq, d).to(FP8),
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=data["page_table"],
        cache_seqlens=data["cache_seqlens"],
        cu_seqlens_q=data["cu_seqlens_q"],
        max_seqlen_q=length,
        softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"],
        causal=True,
        window_size=(window - 1, 0) if window else (-1, -1),
        scheduler_metadata=data["scheduler_metadata"],
        **descale,
    )
    if isinstance(out, tuple):
        out = out[0]
    return state["o_norm_gate"](out.reshape(tokens, hq * d).to(torch.bfloat16), gate)


BOUNDARY_CLUSTER_MAX_TOKENS = 32


# Credit: BND_SRC below ports SGLang's device::norm_residual_cluster (python/sglang/kernels/jit/csrc/muse_spark_v12/
# norm_residual.cuh, SGLang commit a55ab7d5), Copyright 2023-2024 SGLang Team, licensed under the Apache License 2.0
# (http://www.apache.org/licenses/LICENSE-2.0); modified here (PDL trigger at the start, pre-wait loads).
# ---- T <= 8: the post-attention boundary as our own copy of SGLang's muse_spark_norm_residual_cluster (C 16, 64
# threads; same float ops and order, bit-identical outputs) whose PDL trigger fires at its start (a119), so the pooler
# / pool12_router launches during o's tail and its pre-wait weight loads fill the HBM-idle o -> pooler window.
BND_MODE = 3
BND_MODE1 = 2
BND2_OWN_MIN, BND2_OWN_MAX, BND2_MODE = 9, 16, 2
BND_SRC = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
PDL_FNS
namespace bnd {
constexpr int H = 8192, C = 16, NT = 64, NW = NT / 32;
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
for (int m = 16; m >= 1; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m, 32);
return v;
}
__device__ __forceinline__ float csum(float v) {
#pragma unroll
for (int m = 8; m >= 1; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m, 16);
return v;
}
__device__ __forceinline__ uint4 ld_u4(const void* p) {
uint4 r;
asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
return r;
}
__device__ __forceinline__ float4 ld_f4(const void* p) {
float4 r;
asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
return r;
}
__device__ __forceinline__ float ld_f(const void* p) {
float r;
asm volatile("ld.global.f32 %0, [%1];" : "=f"(r) : "l"(p));
return r;
}
__device__ __forceinline__ float2 rbf(float2 v) { return __bfloat1622float2(__float22bfloat162_rn(v)); }
struct Storage {
float warp_sums[4][NW];
alignas(16) float partials[C][4];
alignas(8) uint64_t barrier;
};
struct Params {
const __nv_bfloat16* branch; const float* stream; __nv_bfloat16* out; float* new_stream; float* router;
const __nv_bfloat16* post_w; const __nv_bfloat16* pre_w; const float* alpha; const float* beta;
float post_eps, pre_eps; int gate_cw; int has_pre;
};
template <bool SCALE, bool ROUTER, bool PW, bool GATE, bool EARLY, bool PRE, bool NOTRIG = false>
__global__ void __launch_bounds__(NT) bnd_cluster(const __grid_constant__ Params p) {
unsigned rank;
asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
const int cluster_rank = (int)rank;
const int row = blockIdx.x / C;
const long base = (long)row * H;
const bool channel_wise = GATE && p.gate_cw;
const bool has_pre = p.has_pre;
__shared__ Storage st;
const uint32_t bar = (uint32_t)__cvta_generic_to_shared(&st.barrier);
if (threadIdx.x == 0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(1) : "memory");
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"((C - 1) * 16) : "memory");
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
if (EARLY) pdl_trigger();
const int index = cluster_rank * NT + threadIdx.x;
float2 gate_a = {1.f, 1.f}, gate_b = {1.f, 1.f};
uint4 pwv = make_uint4(0, 0, 0, 0), prw = make_uint4(0, 0, 0, 0);
float4 sv[2], av[2] = {}, bev[2] = {};
auto load_indep = [&]() {
if (GATE && !channel_wise) {
gate_a.x = gate_a.y = ld_f(p.alpha);
gate_b.x = gate_b.y = ld_f(p.beta);
}
if (PW) pwv = ld_u4(reinterpret_cast<const uint4*>(p.post_w) + index);
if (has_pre) prw = ld_u4(reinterpret_cast<const uint4*>(p.pre_w) + index);
#pragma unroll
for (int part = 0; part < 2; ++part) {
const int fi = index * 2 + part;
sv[part] = ld_f4(reinterpret_cast<const float4*>(p.stream + base) + fi);
if (GATE && channel_wise) {
av[part] = ld_f4(reinterpret_cast<const float4*>(p.alpha) + fi);
bev[part] = ld_f4(reinterpret_cast<const float4*>(p.beta) + fi);
}
}
};
if (PRE) load_indep();
pdl_wait();
if (!PRE) load_indep();
float branch_sum = 0.f, residual_sum = 0.f, cross_sum = 0.f, scaled_branch_sum = 0.f;
float2 values[4], post_w[4], residual_terms[4], beta_values[4];
uint4 bv = reinterpret_cast<const uint4*>(p.branch + base)[index];
const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&pwv);
#pragma unroll
for (int pair = 0; pair < 4; ++pair) {
const int part = pair / 2, ln = pair % 2;
float2 value = __bfloat1622float2(b2[pair]);
if (PW) {
const float2 weight = __bfloat1622float2(w2[pair]);
post_w[pair] = weight;
if (SCALE) {
value.x *= weight.x;
value.y *= weight.y;
value = rbf(value);
}
}
float2 moment_value = value;
if (!SCALE && PW) {
moment_value.x *= post_w[pair].x;
moment_value.y *= post_w[pair].y;
}
const float2 stream_value = ln ? make_float2(sv[part].z, sv[part].w) : make_float2(sv[part].x, sv[part].y);
float2 alpha_value = gate_a, beta_value = gate_b;
if (GATE && channel_wise) {
alpha_value = ln ? make_float2(av[part].z, av[part].w) : make_float2(av[part].x, av[part].y);
beta_value = ln ? make_float2(bev[part].z, bev[part].w) : make_float2(bev[part].x, bev[part].y);
}
const float2 residual = {alpha_value.x * stream_value.x, alpha_value.y * stream_value.y};
const float2 scaled_branch = {beta_value.x * moment_value.x, beta_value.y * moment_value.y};
values[pair] = value;
residual_terms[pair] = residual;
beta_values[pair] = beta_value;
branch_sum = fmaf(value.x, value.x, branch_sum);
branch_sum = fmaf(value.y, value.y, branch_sum);
residual_sum = fmaf(residual.x, residual.x, residual_sum);
residual_sum = fmaf(residual.y, residual.y, residual_sum);
cross_sum = fmaf(residual.x, scaled_branch.x, cross_sum);
cross_sum = fmaf(residual.y, scaled_branch.y, cross_sum);
scaled_branch_sum = fmaf(scaled_branch.x, scaled_branch.x, scaled_branch_sum);
scaled_branch_sum = fmaf(scaled_branch.y, scaled_branch.y, scaled_branch_sum);
}
if (!EARLY && !NOTRIG) pdl_trigger();
{
const int lane = threadIdx.x % 32, w = threadIdx.x / 32;
branch_sum = wsum(branch_sum); residual_sum = wsum(residual_sum);
cross_sum = wsum(cross_sum); scaled_branch_sum = wsum(scaled_branch_sum);
if (lane == 0) {
st.warp_sums[0][w] = branch_sum; st.warp_sums[1][w] = residual_sum;
st.warp_sums[2][w] = cross_sum; st.warp_sums[3][w] = scaled_branch_sum;
}
__syncthreads();
branch_sum = wsum(lane < NW ? st.warp_sums[0][lane] : 0.f);
residual_sum = wsum(lane < NW ? st.warp_sums[1][lane] : 0.f);
cross_sum = wsum(lane < NW ? st.warp_sums[2][lane] : 0.f);
scaled_branch_sum = wsum(lane < NW ? st.warp_sums[3][lane] : 0.f);
}
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
{
if ((int)threadIdx.x < C && (int)threadIdx.x != cluster_rank) {
uint32_t rd, rb;
const uint32_t da = (uint32_t)__cvta_generic_to_shared(&st.partials[cluster_rank][0]);
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rd) : "r"(da), "r"((int)threadIdx.x));
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(bar), "r"((int)threadIdx.x));
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(rd), "f"(branch_sum), "f"(residual_sum), "f"(cross_sum), "f"(scaled_branch_sum), "r"(rb)
: "memory");
}
uint32_t ready = 0;
while (!ready) {
asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n\t"
"selp.b32 %0, 1, 0, p;\n\t}" : "=r"(ready) : "r"(bar) : "memory");
}
const int slot = threadIdx.x & (C - 1);
float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
if (slot != cluster_rank) {
const float4 r = reinterpret_cast<const float4*>(st.partials)[slot];
t0 = r.x; t1 = r.y; t2 = r.z; t3 = r.w;
}
t0 = csum(t0); t1 = csum(t1); t2 = csum(t2); t3 = csum(t3);
branch_sum += t0; residual_sum += t1; cross_sum += t2; scaled_branch_sum += t3;
}
constexpr float kInv = 1.0f / (float)H;
const float post_rstd = rsqrtf(branch_sum * kInv + p.post_eps);
const float pre_sum = fmaf(post_rstd, fmaf(post_rstd, scaled_branch_sum, 2.0f * cross_sum), residual_sum);
const float pre_rstd = rsqrtf(fmaxf(pre_sum, 0.0f) * kInv + p.pre_eps);
uint4 ov;
__nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&prw);
float4 ns[2], rv[2];
float* nsf = reinterpret_cast<float*>(ns);
float* rvf = reinterpret_cast<float*>(rv);
#pragma unroll
for (int pair = 0; pair < 4; ++pair) {
float2 normed = values[pair];
normed.x *= post_rstd;
normed.y *= post_rstd;
if (!SCALE && PW) {
normed.x *= post_w[pair].x;
normed.y *= post_w[pair].y;
}
normed = rbf(normed);
const float2 bvv = beta_values[pair], res = residual_terms[pair];
const float2 updated = {fmaf(bvv.x, normed.x, res.x), fmaf(bvv.y, normed.y, res.y)};
nsf[2 * pair] = updated.x;
nsf[2 * pair + 1] = updated.y;
float2 normalized = {updated.x * pre_rstd, updated.y * pre_rstd};
if (has_pre) {
const float2 wt = __bfloat1622float2(q2[pair]);
normalized.x *= wt.x;
normalized.y *= wt.y;
}
o2[pair] = __float22bfloat162_rn(normalized);
rvf[2 * pair] = normalized.x;
rvf[2 * pair + 1] = normalized.y;
}
reinterpret_cast<uint4*>(p.out + base)[index] = ov;
#pragma unroll
for (int part = 0; part < 2; ++part) {
reinterpret_cast<float4*>(p.new_stream + base)[index * 2 + part] = ns[part];
if (ROUTER) reinterpret_cast<float4*>(p.router + base)[index * 2 + part] = rv[part];
}
}
template <bool SCALE, bool ROUTER, bool PW, bool GATE, bool EARLY, bool PRE, bool NOTRIG = false>
static void launch_t(const Params& p, int rows, cudaStream_t s) {
auto k = bnd_cluster<SCALE, ROUTER, PW, GATE, EARLY, PRE, NOTRIG>;
static bool once = [k] {
C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
return true;
}();
(void)once;
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(rows * C);
cfg.blockDim = dim3(NT);
cfg.stream = s;
cudaLaunchAttribute attr[3];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
attr[1].id = cudaLaunchAttributeClusterDimension;
attr[1].val.clusterDim.x = C; attr[1].val.clusterDim.y = 1; attr[1].val.clusterDim.z = 1;
attr[2].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
attr[2].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicyLoadBalancing;
cfg.attrs = attr;
cfg.numAttrs = (!ROUTER && rows >= 2 && rows <= 8) ? 3 : 2;
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, p));
}
template <bool SCALE, bool ROUTER, bool PW, bool GATE>
static void launch_e(const Params& p, int rows, cudaStream_t s, int mode) {
if (mode == 4) { launch_t<SCALE, ROUTER, PW, GATE, false, true, true>(p, rows, s); return; }
switch (mode & 3) {
case 0: launch_t<SCALE, ROUTER, PW, GATE, false, false>(p, rows, s); break;
case 1: launch_t<SCALE, ROUTER, PW, GATE, true, false>(p, rows, s); break;
case 2: launch_t<SCALE, ROUTER, PW, GATE, false, true>(p, rows, s); break;
default: launch_t<SCALE, ROUTER, PW, GATE, true, true>(p, rows, s); break;
}
}
}
std::vector<torch::Tensor> bnd_run(torch::Tensor branch, torch::Tensor stream, c10::optional<torch::Tensor> post_w,
c10::optional<torch::Tensor> pre_w, c10::optional<torch::Tensor> alpha,
c10::optional<torch::Tensor> beta, double post_eps, double pre_eps, bool scale,
bool want_router, int64_t mode) {
const int m = branch.size(0);
TORCH_CHECK(branch.size(1) == bnd::H && stream.size(1) == bnd::H && branch.is_contiguous() && stream.is_contiguous());
auto out = torch::empty_like(branch);
auto ns = torch::empty_like(stream);
auto rt = want_router ? torch::empty_like(stream) : torch::empty({0}, stream.options());
const bool gate = alpha.has_value();
bnd::Params p{reinterpret_cast<const __nv_bfloat16*>(branch.data_ptr()), stream.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), ns.data_ptr<float>(),
want_router ? rt.data_ptr<float>() : nullptr,
post_w ? reinterpret_cast<const __nv_bfloat16*>(post_w->data_ptr()) : nullptr,
pre_w ? reinterpret_cast<const __nv_bfloat16*>(pre_w->data_ptr()) : nullptr,
gate ? alpha->data_ptr<float>() : nullptr, gate ? beta->data_ptr<float>() : nullptr,
(float)post_eps, (float)pre_eps, gate && alpha->numel() == bnd::H, pre_w.has_value()};
auto s = at::cuda::getCurrentCUDAStream();
const bool pw = post_w.has_value();
#define BND_L(S, R) \
if (pw && gate) bnd::launch_e<S, R, true, true>(p, m, s, (int)mode); \
else if (pw) bnd::launch_e<S, R, true, false>(p, m, s, (int)mode); \
else if (gate) bnd::launch_e<S, R, false, true>(p, m, s, (int)mode); \
else bnd::launch_e<S, R, false, false>(p, m, s, (int)mode);
if (scale) { if (want_router) { BND_L(true, true) } else { BND_L(true, false) } }
else { if (want_router) { BND_L(false, true) } else { BND_L(false, false) } }
#undef BND_L
return {out, ns, rt};
}
"""
BND_CPP = 'std::vector<torch::Tensor> bnd_run(torch::Tensor branch, torch::Tensor stream, c10::optional<torch::Tensor> post_w, c10::optional<torch::Tensor> pre_w, c10::optional<torch::Tensor> alpha, c10::optional<torch::Tensor> beta, double post_eps, double pre_eps, bool scale, bool want_router, int64_t mode);'
_BND = load_inline("okc_a169_bnd_lb8", BND_CPP, cuda_sources=BND_SRC.replace("PDL_FNS", _PDL_FNS), functions=["bnd_run"],
                   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)


def _boundary(op, stream, branch, router_dtype=None):
    if stream.shape[0] > BOUNDARY_CLUSTER_MAX_TOKENS or not op.jit_selected():
        return op(stream, branch, branch_dtype=torch.bfloat16, router_dtype=router_dtype)
    op._ensure_cached_weights(torch.bfloat16)
    bnd2_own = router_dtype is None and BND2_OWN_MIN <= stream.shape[0] <= BND2_OWN_MAX
    if stream.shape[0] <= 8 or bnd2_own:
        out, ns, rt = _BND.bnd_run(branch, stream, op._cc_post_weight if op._post_norm.has_weight else None,
                                   op._cc_pre_weight if op._pre_norm.has_weight else None,
                                   op._cc_alpha if op._use_residual_gate else None,
                                   op._cc_beta if op._use_residual_gate else None, op._post_norm.eps,
                                   op._pre_norm.eps, op._post_norm_is_input_scale, router_dtype is not None,
                                   BND2_MODE if bnd2_own else BND_MODE1 if stream.shape[0] == 1 else BND_MODE)
        return out, ns, rt
    return _fused_norm_residual(
        branch, stream, op._post_norm.eps, op._pre_norm.eps,
        post_norm_is_input_scale=op._post_norm_is_input_scale,
        post_weight=op._cc_post_weight if op._post_norm.has_weight else None,
        pre_weight=op._cc_pre_weight if op._pre_norm.has_weight else None,
        alpha=op._cc_alpha if op._use_residual_gate else None,
        beta=op._cc_beta if op._use_residual_gate else None,
        want_router=router_dtype is not None, cluster_size=16)


def _after_attention(data, cfg, state, attn_output, bnd1=None):
    tokens = cfg["tokens"]

    split_router = tokens > ROUTER_FP32_MAX_TOKENS
    if bnd1 is not None:
        (ffn_input, stream), router_input = bnd1, None
    else:
        ffn_input, stream, router_input = _boundary(
            state["attn_boundary"], data["stream"], attn_output, None if split_router else torch.float32)
    ramp = T8_RAMP and not split_router and tokens >= 2 and state["m8"] is not None and tokens <= M8_MAX_TOKENS
    fused = None if split_router or tokens < 2 else _pool_router12(ffn_input, router_input, state, fids=ramp)
    if fused is None and RT_FOLD and ROUTER_FP32_MAX_TOKENS < tokens <= DENSE_MAX_M:
        fused = _pool_rt(ffn_input, state)
    ramp = ramp and fused is not None
    normed = False
    if tokens > DENSE_MAX_M:
        expert_input, topk_weights, topk_ids = _pool_route(ffn_input, state)
    elif fused is not None:
        expert_input, topk_weights, topk_ids = fused
    else:
        main_stream, side_stream = torch.cuda.current_stream(), _side_stream(state)
        side_stream.wait_stream(main_stream)
        normed = (POOL_SSQ and tokens == 1 and state["m8"] is not None and ("pooler", 8) in state["d12"]
                  and D12_PLAN[("pooler", 8)][0] == "a" and D12_PLAN[("pooler", 8)][2:] == (1, 0, 8, 1)
                  and _m8_route_ok(state))
        if normed:
            _, lay, base, (eoff, ecode, edelta, *pad) = state["d12"][("pooler", 8)]
            pcode, pdelta = pad if pad else (_EMPTY_I32[ffn_input.device], _EMPTY_F32[ffn_input.device])
            expert_input = _d12_ext().dense12_ssq(ffn_input.contiguous(), lay, D_EXPERT, base, eoff, ecode, edelta,
                                                  state["d12_ws"], state["d12_cnt"], state["pre_expert_w32"],
                                                  state["m8"]["ssq"], pcode, pdelta)
        else:
            expert_input = _dense(ffn_input, "pooler", D_EXPERT, state)
        with torch.cuda.stream(side_stream):
            if split_router:
                logits = _router_hilo(ffn_input, state)
            else:
                logits = router_gemm(router_input, state["router_t"])
            if normed:
                topk_weights = torch.empty((tokens, TOP_K), dtype=torch.float32, device=logits.device)
                topk_ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=logits.device)
                r = state["routing"]
                _m8_module().m8_route(logits, r.expert_bias, topk_weights, topk_ids, state["m8"]["sync"],
                                      r.router_output_multiplier, r.route_scale, r.router_score_division_eps)
            else:
                topk_weights, topk_ids = state["routing"](None, logits, TOP_K, True)
        main_stream.wait_stream(side_stream)
        if not torch.cuda.is_current_stream_capturing():
            for tensor in (topk_weights, topk_ids):
                tensor.record_stream(main_stream)
    if tokens <= min(SLICED_UNPOOL_MAX_TOKENS, UNPOOL_MAX_TOKENS):
        expert_output = _experts(expert_input, topk_weights, topk_ids, data["local_start"], state, parts=True,
                                 normed=normed, ramp=ramp)
        if normed:
            ffn_output = expert_output
        elif isinstance(expert_output, tuple):
            ffn_output = _unpool_slice(state, parts=expert_output)
        else:
            ffn_output = _unpool_slice(state, x=expert_output)
    elif tokens <= SLICED_UNPOOL_MAX_TOKENS:
        expert_output = _experts(expert_input, topk_weights, topk_ids, data["local_start"], state)
        unpooled = _dense(expert_output, "unpooler", UNPOOL_SLICE, state)
        ffn_output = F.pad(unpooled, (0, HIDDEN - UNPOOL_SLICE))
    else:
        expert_output = _experts(expert_input, topk_weights, topk_ids, data["local_start"], state)
        if UB_MIN_TOKENS <= tokens <= UB_MAX_TOKENS and state["ub"] is not None:
            next_attn_input, stream = _unpool_boundary(expert_output, stream, state)
            return next_attn_input, stream, topk_ids
        ffn_output = _dense(expert_output, "unpooler", HIDDEN, state)

    next_attn_input, stream, _ = _boundary(state["ffn_boundary"], stream, ffn_output)
    return next_attn_input, stream, topk_ids
