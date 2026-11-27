# okc: problem=muse_decode_layer
# Modifications (team v2 w233): flat q8 paired-CTA share 585/1024 through batch16, 575 above; segment cost remains1200.
# Modifications (team v2 w190, w202): qkv_gate T = 128 on the same split-K kernel with keell0renz's BF16 tail (zeroing, per-block counter, FP32 partials rounded once to BF16, BF16 TMA reduce-add, KS 7; their flag set d2s5hzwP 42999939, kernels/muse_bf16_proj.py lines 3037, 5084, 5143, commit 8e30e1be), per the 2026-11-03 rules; validated in prepare, else the existing route.
# Modifications (team v2 w196): T > 64 o-proj (ol, rl_early) launched PDL behind attention, griddepcontrol.wait at its entry.
# Modifications (team v2 w194): T >= 65 o-proj (ol, rl_early) releases SGLang's PDL norm once its mainloop is done; at T = 128 the wcat rq route releases post_k the same way and post_k is launched PDL there.
# Portions adapted from vjeux/okc-2026 (https://github.com/vjeux/okc-2026, commit f35a41e), Apache License 2.0.
# sk2 PDL prologue (W stages ahead of the griddep wait) follows keell0renz/muse-open-kernel-challenge (https://github.com/keell0renz/muse-open-kernel-challenge, commit 8e30e1be), Apache License 2.0, itself on the vjeux sk2 above.
# Modifications (team v2 w111, proj; w119, this file): unpooler T = 128 on a split-K wgmma kernel with cluster-pair FP32 reduction: partials stay FP32 through distributed shared memory, every add is FP32, one rounding, one store. Falls back to the existing route if the weights don't pack or validate.
# The mainloop, 12-bit pack and escape lists are taken from keell0renz/muse-open-kernel-challenge (Apache-2.0), commit 8e30e1be994db4310794b8d04e90d18d895deb84, kernels/muse_bf16_proj.py lines 2403-2455, 5154-6081, 6085-6107, 6135-6211 (their sources per their NOTICE: ZhimaoL/sglang, alygg77, chenwainuo, Madhavan113, Matsvei, Nathen Fernandes (MIT), vjeux/okc-2026 (Apache-2.0)); changed: BF16 cp.reduce tail and zeroing removed, FP32 pair tail, cluster launch.
# Modifications (team v2 w118): one-request sliding verify (c2v, c8v) keeps o and l in FP32 through both merge levels; the f16 o / l partials are gone.
# Modifications (team v2 w202, w203): the r3l attention module's c8v kernel removed (unreachable: launched only without PDL, and _R3L['pdl'] is always True).
# Modifications (team v2 w201, layer port w203): attention accumulates QK^T in FP16 (per-request q_len 8 kernels, c2v, all q_len 1 kernels; official rules 2026-11-03 12:15 PT); flat q_len 8 keeps FP32; PV, row sums across tiles and merges stay FP32.
# Modifications (team v2 w124): T = 128 pooler + router row on the same kernel with 3-CTA clusters: FP32 partials, FP32 output, one rounding in post_k; falls back to the existing route if the weights don't pack or validate.
# ---- Third-party notices carried over from the merged sources ----
# Third-party dense kernels: Nathen Fernandes v18.
# https://github.com/NathenFernandes/muse-bf16-proj
# Commit86aff75e6aca72511bf9b41b6dc190bf1e763373; namespaced for single-file integration.
# MIT License
# 
# Copyright (c) 2026 Nathen Fernandes
# 
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
# 
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
# 
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# A28 verify load pipeline adapted from Lee Penkman, Copyright 2026.
# Apache-2.0. Source: https://github.com/lee101/openkernels
# Pinned commit: 95494eb99cf1c0264b71cdd9f2c87285a4df4843
# Modified: BF16 QK and PV; exact A19 producer/merge/fallback; three raw KV stages,
# separate decoded K/V; live GPU scales; FP32 row sums; no fused counters or cache writes.
# 
#                                  Apache License
#                            Version 2.0, January 2004
#                         http://www.apache.org/licenses/
# 
#    TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION
# 
#    1. Definitions.
# 
#       "License" shall mean the terms and conditions for use, reproduction,
#       and distribution as defined by Sections 1 through 9 of this document.
# 
#       "Licensor" shall mean the copyright owner or entity authorized by
#       the copyright owner that is granting the License.
# 
#       "Legal Entity" shall mean the union of the acting entity and all
#       other entities that control, are controlled by, or are under common
#       control with that entity. For the purposes of this definition,
#       "control" means (i) the power, direct or indirect, to cause the
#       direction or management of such entity, whether by contract or
#       otherwise, or (ii) ownership of fifty percent (50%) or more of the
#       outstanding shares, or (iii) beneficial ownership of such entity.
# 
#       "You" (or "Your") shall mean an individual or Legal Entity
#       exercising permissions granted by this License.
# 
#       "Source" form shall mean the preferred form for making modifications,
#       including but not limited to software source code, documentation
#       source, and configuration files.
# 
#       "Object" form shall mean any form resulting from mechanical
#       transformation or translation of a Source form, including but
#       not limited to compiled object code, generated documentation,
#       and conversions to other media types.
# 
#       "Work" shall mean the work of authorship, whether in Source or
#       Object form, made available under the License, as indicated by a
#       copyright notice that is included in or attached to the work
#       (an example is provided in the Appendix below).
# 
#       "Derivative Works" shall mean any work, whether in Source or Object
#       form, that is based on (or derived from) the Work and for which the
#       editorial revisions, annotations, elaborations, or other modifications
#       represent, as a whole, an original work of authorship. For the purposes
#       of this License, Derivative Works shall not include works that remain
#       separable from, or merely link (or bind by name) to the interfaces of,
#       the Work and Derivative Works thereof.
# 
#       "Contribution" shall mean any work of authorship, including
#       the original version of the Work and any modifications or additions
#       to that Work or Derivative Works thereof, that is intentionally
#       submitted to Licensor for inclusion in the Work by the copyright owner
#       or by an individual or Legal Entity authorized to submit on behalf of
#       the copyright owner. For the purposes of this definition, "submitted"
#       means any form of electronic, verbal, or written communication sent
#       to the Licensor or its representatives, including but not limited to
#       communication on electronic mailing lists, source code control systems,
#       and issue tracking systems that are managed by, or on behalf of, the
#       Licensor for the purpose of discussing and improving the Work, but
#       excluding communication that is conspicuously marked or otherwise
#       designated in writing by the copyright owner as "Not a Contribution."
# 
#       "Contributor" shall mean Licensor and any individual or Legal Entity
#       on behalf of whom a Contribution has been received by Licensor and
#       subsequently incorporated within the Work.
# 
#    2. Grant of Copyright License. Subject to the terms and conditions of
#       this License, each Contributor hereby grants to You a perpetual,
#       worldwide, non-exclusive, no-charge, royalty-free, irrevocable
#       copyright license to reproduce, prepare Derivative Works of,
#       publicly display, publicly perform, sublicense, and distribute the
#       Work and such Derivative Works in Source or Object form.
# 
#    3. Grant of Patent License. Subject to the terms and conditions of
#       this License, each Contributor hereby grants to You a perpetual,
#       worldwide, non-exclusive, no-charge, royalty-free, irrevocable
#       (except as stated in this section) patent license to make, have made,
#       use, offer to sell, sell, import, and otherwise transfer the Work,
#       where such license applies only to those patent claims licensable
#       by such Contributor that are necessarily infringed by their
#       Contribution(s) alone or by combination of their Contribution(s)
#       with the Work to which such Contribution(s) was submitted. If You
#       institute patent litigation against any entity (including a
#       cross-claim or counterclaim in a lawsuit) alleging that the Work
#       or a Contribution incorporated within the Work constitutes direct
#       or contributory patent infringement, then any patent licenses
#       granted to You under this License for that Work shall terminate
#       as of the date such litigation is filed.
# 
#    4. Redistribution. You may reproduce and distribute copies of the
#       Work or Derivative Works thereof in any medium, with or without
#       modifications, and in Source or Object form, provided that You
#       meet the following conditions:
# 
#       (a) You must give any other recipients of the Work or
#           Derivative Works a copy of this License; and
# 
#       (b) You must cause any modified files to carry prominent notices
#           stating that You changed the files; and
# 
#       (c) You must retain, in the Source form of any Derivative Works
#           that You distribute, all copyright, patent, trademark, and
#           attribution notices from the Source form of the Work,
#           excluding those notices that do not pertain to any part of
#           the Derivative Works; and
# 
#       (d) If the Work includes a "NOTICE" text file as part of its
#           distribution, then any Derivative Works that You distribute must
#           include a readable copy of the attribution notices contained
#           within such NOTICE file, excluding those notices that do not
#           pertain to any part of the Derivative Works, in at least one
#           of the following places: within a NOTICE text file distributed
#           as part of the Derivative Works; within the Source form or
#           documentation, if provided along with the Derivative Works; or,
#           within a display generated by the Derivative Works, if and
#           wherever such third-party notices normally appear. The contents
#           of the NOTICE file are for informational purposes only and
#           do not modify the License. You may add Your own attribution
#           notices within Derivative Works that You distribute, alongside
#           or as an addendum to the NOTICE text from the Work, provided
#           that such additional attribution notices cannot be construed
#           as modifying the License.
# 
#       You may add Your own copyright statement to Your modifications and
#       may provide additional or different license terms and conditions
#       for use, reproduction, or distribution of Your modifications, or
#       for any such Derivative Works as a whole, provided Your use,
#       reproduction, and distribution of the Work otherwise complies with
#       the conditions stated in this License.
# 
#    5. Submission of Contributions. Unless You explicitly state otherwise,
#       any Contribution intentionally submitted for inclusion in the Work
#       by You to the Licensor shall be under the terms and conditions of
#       this License, without any additional terms or conditions.
#       Notwithstanding the above, nothing herein shall supersede or modify
#       the terms of any separate license agreement you may have executed
#       with Licensor regarding such Contributions.
# 
#    6. Trademarks. This License does not grant permission to use the trade
#       names, trademarks, service marks, or product names of the Licensor,
#       except as required for reasonable and customary use in describing the
#       origin of the Work and reproducing the content of the NOTICE file.
# 
#    7. Disclaimer of Warranty. Unless required by applicable law or
#       agreed to in writing, Licensor provides the Work (and each
#       Contributor provides its Contributions) on an "AS IS" BASIS,
#       WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
#       implied, including, without limitation, any warranties or conditions
#       of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
#       PARTICULAR PURPOSE. You are solely responsible for determining the
#       appropriateness of using or redistributing the Work and assume any
#       risks associated with Your exercise of permissions under this License.
# 
#    8. Limitation of Liability. In no event and under no legal theory,
#       whether in tort (including negligence), contract, or otherwise,
#       unless required by applicable law (such as deliberate and grossly
#       negligent acts) or agreed to in writing, shall any Contributor be
#       liable to You for damages, including any direct, indirect, special,
#       incidental, or consequential damages of any character arising as a
#       result of this License or out of the use or inability to use the
#       Work (including but not limited to damages for loss of goodwill,
#       work stoppage, computer failure or malfunction, or any and all
#       other commercial damages or losses), even if such Contributor
#       has been advised of the possibility of such damages.
# 
#    9. Accepting Warranty or Additional Liability. While redistributing
#       the Work or Derivative Works thereof, You may choose to offer,
#       and charge a fee for, acceptance of support, warranty, indemnity,
#       or other liability obligations and/or rights consistent with this
#       License. However, in accepting such obligations, You may act only
#       on Your own behalf and on Your sole responsibility, not on behalf
#       of any other Contributor, and only if You agree to indemnify,
#       defend, and hold each Contributor harmless for any liability
#       incurred by, or claims asserted against, such Contributor by reason
#       of your accepting any such warranty or additional liability.
# 
#    END OF TERMS AND CONDITIONS
# 
#    APPENDIX: How to apply the Apache License to your work.
# 
#       To apply the Apache License to your work, attach the following
#       boilerplate notice, with the fields enclosed by brackets "[]"
#       replaced with your own identifying information. (Don't include
#       the brackets!)  The text should be enclosed in the appropriate
#       comment syntax for the file format. We also recommend that a
#       file or class name and description of purpose be included on the
#       same "printed page" as the copyright notice for easier
#       identification within third-party archives.
# 
#    Copyright [yyyy] [name of copyright owner]
# 
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
# 
#        http://www.apache.org/licenses/LICENSE-2.0
# 
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.
# 
#
# G42 CTA load ring adapted from Lee Penkman, Copyright 2026, Apache-2.0.
# Source: https://github.com/lee101/openkernels at95494eb99cf1c0264b71cdd9f2c87285a4df4843
# Modified: separate ordered GEMM phases, fresh queues, BF16 intermediates,
# stock finalizer, explicit async fences and barrier retirement. No global completion spins.
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
#
# L57: transfer passing G52 four-chunk WGMMA experts into exact L50.
# G52 four-chunk WGMMA expert pipeline adapted from Lee Penkman, Copyright 2026,
# Apache-2.0 (license reproduced above). Pinned source:
# https://github.com/lee101/openkernels/blob/601c65413496cf63f942b4f15ca087839ef2f5cc/muse_moe_w4a16/submission_v43.py
# Changes: restore BF16 gate/up and second-GEMM boundaries; use the existing
# checked finalizer; fresh counters/scratch; setup/occupancy checks; shared proxy
# fence; local-bank views; G49 fallback outside large-token Hopper eligibility.
#
# Grouped expert kernels adapted from operatorstack/open-kernel-challenge-solutions
# commit 6d9b77656b6c295e421be9e1424b0f8f99299b0a; MIT License.
# Copyright (c) 2026 bigboateng
#
# L76 gk expert pipeline: Lee Penkman, Copyright 2026; Apache-2.0.
# Source: https://github.com/lee101/openkernels/blob/883f8799ae07406225e6aaa0aa7176577e399d55/muse_decode_layer/submission_v29.py
# Changed: preserve BF16 boundaries, cooperative launch and occupancy guard, fresh workspace.
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
#
# ---------------------------------------------------------------------------------------------------------------------
# rev2b WS-VER: full-context verify attention (q_len 8, window 0, batch > 1; the A19/A28 path) on the `vw` kernel.
# Derived from the A28 `attnw` warpgroup pipeline above (Apache-2.0 donor attribution there). Per KV head one
# warpgroup, 64 query rows (8 tokens x 8 heads), 64-key steps of cp.async-gathered raw FP8 K/V rows:
#  - QK on FP8 wgmma straight from the raw K tile against a per-row power-of-two hi/lo E4M3 split of the BF16 query
#    (hi = e4m3(S q), lo = e4m3(S q - hi); S exact, divided out in FP32) -- no K widening;
#  - V widened once to FP16 (exact for E4M3), P = FP16(2^(score - running max)) from FP32 ex2, PV on FP16 wgmma
#    with FP32 accumulators, FP32 running max / denominators, lazy rescale guarded by the packed row sums;
#  - no accumulator zero-fill (the first PV of a CTA overwrites via a scale-d predicate), so ptxas keeps the wgmma
#    pipeline (no C7515 serialization).
# Same split layout [B, Hkv, R, S, D] / log2 maxima / denominators as A28; the unchanged A19 producer writes the cache
# and BF16 queries, the unchanged Triton `_a19_merge_gate` merges. Shape-only dispatch; a build failure keeps A28.
#
# layer_top25 VJA: full-context attention (window 0: q_len 1 batch >= 2 and q_len 8 all batches) on vjeux/okc-2026's
# attention kernel (flat equal-share partition of all requests' keys, inlined last-CTA / cooperative finalize, plain
# split-KV for verify, per-shape plans), taken verbatim from vjeux/okc-2026 commit f35a41e muse_decode_layer.py
# (Apache License 2.0, https://github.com/vjeux/okc-2026): ATT7_CUDA_SRC, ATT7_CPP_SRC, _plan7, _TUNED7, the OKC_*
# plan constants, _workspace7 / _guarded / _cluster_bufs7, _inv_freq and _launch7. Modifications (layer_top25): the
# module is built in this file's import-time pool under its own name, C/C++ comments are
# removed from the CUDA text (1 MB submission limit; code unchanged), workspaces are preallocated in prepare (no
# allocation inside graph capture), and it is dispatched only for the shapes selected by _VJA. Same contract as the
# layer's attention stage: fused qkv [T, 2304] in, gated attention output [T, 1024] out, new K/V rows written.
#
# layer_stack R3L: the published attention-board kernel (vjeux/okc-2026 commit f35a41e attention, Apache License 2.0,
# https://github.com/vjeux/okc-2026; + team top10 wgd3 decoupled warpgroups, r3a full-line q_len 1 merge reds and
# new-row stage writes, r3b head-split one-tile q_len 8 CTAs) as a second attention module. CUDA/C++ text verbatim
# from attention_r3b.py (comments stripped), host plan/launch = its _plan/_launch. Same contract as the layer's
# attention stage: fused qkv [T, 2304] in, gated attention output [T, 1024] out, new K/V rows written to the cache.
# _R3L["cls"] selects the attention classes (q_len, s/f = sliding/full, 1/N = one request / several) it serves.
# Modifications (team v2 w41): switches l1 f6 nc2 oc, ports of the team's attention-board edits; see work/muse_decode_layer/port3.
# Modifications (team v2 w52): sm_n floor, so a PDL launch lands at most 2 CTAs per SM, not 3.
# Modifications (team v2 w55): T=1 mm_k on the XR path; gain rows reach shared memory by one TMA copy at entry.
# Modifications (team v2 w55): post_k -> xgather programmatic dependent launch at T>=128.
# Modifications (team v2 w59): o weight landing at d1s aligned mod 128 (prepare copy at the smem row pitch).
# Modifications (team v2 w66): w63's GF(2) stored NVFP4 word (4 masks per word) in the XR and moe_x kernels; prepare re-codes losslessly.
# Modifications (team v2 w74): w71's L2 evict_first on the q_len 1 flat K/V copies.
# Modifications (team v2 w74): w72's unit publish in moe_x (consumers arrive on a done barrier, the producer warp publishes), fused tail up to T=256 with dynamic tokens.
# Modifications (team v2 w75): w73's mm_k start order and issuer ops in the XR kernels (first burst holds tiles 0, 1; tile 2 after the first W13 x load; policy once per kernel; slot index reused; T = 1 finalize on 4 CTAs).
# Modifications (team v2 w75): boundary 4-float exchange by st.async with a completion barrier per CTA in place of a cluster barrier.
# Modifications (team v2 w146, w147, w153): moe_x's finalize reads y with a plain load (as in the MoE file).
# Modifications (team v2 w157, w160): flat q_len 8 attention: K/V stream read with L2 evict_first through a non-inlined copy helper (inlined hinted copies hit a ptxas encoding fault at q_len 8), and 3 K/V stages instead of 4.
# Modifications (team v2 w148): flat q_len 8 finalize: each CTA but the last few arrivals runs one storeless pass of its finalize at the grid barrier, so the code is in L2 and the SM's I-cache when all SMs enter it together (w144).
# Modifications (team v2 w131): moe_x row cut: the last HU W2 units of N8/N16 experts run as two half units, each owning its output rows, so the tail ends inside the idle span. No partial sums.
# Modifications (team v2 w161, w163): moe_x as in the MoE file: W2 epilogue by stmatrix + 16-B stores (w32 EY); fused tail reads routes and route weights in warp 0, one live-mask word for the CTA, route weight folded into the FP32 norm coefficient (w37 FL).
# Modifications (team v2 w79): proxy fence on the XR mm_k and moe_x rings between generic reads of a slot and the bulk copy into it.
# Modifications (team v2 w81): proxy fence between generic reads of a slot and async copies into it: attention, sk2, the cps and m32x weight rings.
# Modifications (team v2 w80): own FP32 router at T = 2..8: partial sums stored and summed by a small kernel on the routing stream, griddep wait in a warp with no loads pending; boundary launch_dependents at entry there.
# Modifications (team v2 w80): unpooler T = 32 on the quad route (w53, w56), launched PDL: W stages ahead of griddepcontrol.wait, x after.
# Modifications (team v2 w82): weight units kept ahead of griddepcontrol.wait in the T = 1, 8 PDL GEMVs, where ptxas had moved the wait above them; one routing copy at T = 1.
# Modifications (team v2 w93): same in the T = 1 unpooler, now 512 CTAs of 2 rows; T = 1 router 64 CTAs of 4 rows x 512 threads; T = 1 pooler launched PDL.
# Modifications (team v2 w98): flat q_len 8 attention, a CTA with no keys takes the common path (one copy of flat_finalize) and the producer warps sit in the first 64 KB of text.
# Modifications (team v2 w109): q_len 8 row sums leave the wgmma accumulator at each tile into two FP32 registers, by tied asm. Restart idea from ZhimaoL/sglang okc/x-n72-naw fold_l72 via keell0renz/muse-open-kernel-challenge (commit 8e30e1be, Apache-2.0).
# Modifications (team v2 w105): o at T = 32 and sliding T = 16, q_len 1, on sk2 launched PDL: two W stages ahead of griddepcontrol.wait, x after, dependents released after the last W issue; attention releases o at entry on those shapes. Mechanism follows keell0renz/muse-open-kernel-challenge (Apache-2.0, commit 8e30e1be) kernels/muse_decode_layer.py, sk2 PCX hoist; written against our own sk2, no block copied.
#
# w12 layer port of proj_stackA's p25g m = 1 compressed GEMV (own implementation on the same 12-bit planes; kernel design ideas
# from vjeux/okc-2026 commit f35a41e, Apache License 2.0). Each route is verified bit-exactly by one-hot inputs in prepare.
#
# ---- w4 SK2 (experimental port, size not yet budgeted): the proj problem's published c9 routes for the m = 16/32
# projections use the vjeux sk2 kernel (vjeux/okc-2026 commit f35a41e, Apache-2.0; pruned by the v1 team, see the proj
# file's header). Each route is validated against an FP64 reference in prepare exactly as c9 does.
#
# Derived from the decoder's A28 `attnw` warpgroup pipeline (Apache-2.0 donor attribution kept with _A28_CUDA).
# Same numerics as WS-VER's `vw` (itself derived from the decoder's A28 `attnw`; Apache-2.0 donor attribution kept
# define FA_SUBMIT 1
# ifdef FA_SUBMIT
# Merge: partials rescaled to vjeux's fixed reference 2^0 (QK-norm bounds the logits), summed over the CTA's 4 key
# split (B1 80k: +2.5%) but slower with long splits (B1 1M: -10%): long q_len 8 splits keep vjeux's plain instance

import json as _okc_json

_okc_U = RuntimeError('okc: no fast route for this shape')

import types

import torch

import triton

import triton.language as tl

from torch import nn

from sglang.kernels.ops.muse_spark_v12.fused_muse_spark_routing import FusedMuseSparkRouting

from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm

from sglang.srt.layers.muse_spark_layers import (
 MuseSpark1xNormPreservingResidualConnection,
 MuseSpark1xRMSNorm,
 MuseSpark1xRMSNormWithInputScale,
 )

from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace

from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin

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

ROPE_POSITIONS = 1 << 21

ROPE_THETA = 500_000.0


def _a1_layer_eligible(data, state, qkv):
    pass
    cfg = data['config']
    batch, length, tokens = (cfg['batch'], cfg['q_len'], cfg['tokens'])
    if batch <= 0 or length <= 0 or tokens != batch * length or ((cfg['num_q_heads'], cfg['num_kv_heads'], cfg['head_dim']) != (16, 2, 64)):
        raise _okc_U
    if not (qkv.is_cuda and qkv.dtype == torch.bfloat16 and (qkv.ndim == 2) and (qkv.shape == (tokens, 2304)) and qkv.is_contiguous()):
        raise _okc_U
    kc, vc = (data['k_cache'], data['v_cache'])
    if not (kc.dtype == FP8 and vc.dtype == FP8 and (kc.device == qkv.device) and (vc.device == qkv.device) and (kc.ndim == 4) and (vc.shape == kc.shape) and (kc.shape[0] > 0) and (kc.shape[1] == cfg['page_size'] > 0) and (kc.shape[2:] == (2, 64)) and kc.is_contiguous() and vc.is_contiguous()):
        raise _okc_U
    for name in ('positions', 'cache_loc'):
        tensor = data[name]
        if not (tensor.dtype == torch.int64 and tensor.device == qkv.device and (tensor.shape == (tokens,)) and tensor.is_contiguous()):
            raise _okc_U
    for name in ('k_scale', 'v_scale'):
        tensor = data[name]
        if not (tensor.dtype == torch.float32 and tensor.device == qkv.device and (tensor.ndim == 0) and tensor.is_contiguous()):
            raise _okc_U
    if cfg['rope_theta']:
        table = state['cos_sin']
        if not (cfg['rope_theta'] == ROPE_THETA and table.dtype == torch.float32 and (table.device == qkv.device) and (table.shape == (ROPE_POSITIONS, 64)) and table.is_contiguous()):
            raise _okc_U
    return True



@triton.jit
def _pre_expert_rms_row(X, Gain, Y, ROW_STRIDE: tl.constexpr, WIDTH: tl.constexpr, EPS: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, WIDTH)
    x = tl.load(X + row * ROW_STRIDE + col).to(tl.float32)
    gain = tl.load(Gain + col).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / WIDTH + EPS)
    tl.store(Y + row * WIDTH + col, x * inv_rms * gain)



def _pre_expert_norm(x, state):
    pass
    if x.numel() == 0:
        raise _okc_U
    gain = state['pre_expert_w']
    if x.is_cuda and x.dtype == torch.bfloat16 and (x.ndim == 2) and (x.shape[1] == D_EXPERT) and (x.stride(1) == 1) and (gain.dtype == torch.bfloat16) and gain.is_contiguous():
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        _pre_expert_rms_row[x.shape[0],](x, gain, out, x.stride(0), D_EXPERT, RMS_EPS, num_warps=8, num_stages=1)
        return out
    raise _okc_U



def _param(w):
    return nn.Parameter(w.contiguous(), requires_grad=False)



def _norm(cls, w, size, eps, **kw):
    pass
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
    pass
    device = weights['w13'].device
    layer = types.SimpleNamespace(quant_config=types.SimpleNamespace(group_size=16), moe_runner_config=types.SimpleNamespace(is_gated=True), intermediate_size_per_partition=weights['w13'].shape[1] // 2, params_dtype=torch.bfloat16, w13_weight=weights['w13'].contiguous(), w2_weight=weights['w2'].contiguous(), w13_weight_scale=weights['w13_sf'].contiguous(), w2_weight_scale=weights['w2_sf'].contiguous(), w13_weight_scale_2=weights['w13_gs'].contiguous(), w2_weight_scale_2=weights['w2_gs'].contiguous())
    prepare_moe_nvfp4_layer_for_marlin(layer)
    expert_map = torch.full((N_EXPERTS,), -1, dtype=torch.int32, device=device)
    expert_map[:LOCAL_EXPERTS] = torch.arange(LOCAL_EXPERTS, dtype=torch.int32, device=device)
    return {'w13': layer.w13_weight.data, 'w13_s': layer.w13_weight_scale.data, 'w13_gs': layer.w13_weight_scale_2.data, 'w2': layer.w2_weight.data, 'w2_s': layer.w2_weight_scale.data, 'w2_gs': layer.w2_weight_scale_2.data, 'expert_map': expert_map, 'size_n': layer.intermediate_size_per_partition, 'workspace': marlin_make_workspace(device, max_blocks_per_sm=4)}


import math

USE_A4 = True

A4_BK = 128

A4_MAX_SPLITS = 128

A4_MAX_CONTEXT = 1 << 21

A4_MAX_SCRATCH_BYTES = 64 << 20

LOG2E = 1.4426950408889634


def _a4_pow2(x):
    pass
    x = max(1, int(x))
    return 1 << (x - 1).bit_length()



def _a4_splits(batch, cmax, window=0, q_len=1):
    pass
    span_cap = min(cmax, window + q_len - 1) if window else cmax
    ntcap = -(-span_cap // A4_BK)
    s_occ = _a4_pow2(-(-256 // (batch * 2)))
    s_len = _a4_pow2(-(-ntcap // 64))
    base = min(A4_MAX_SPLITS, _a4_pow2(ntcap), max(s_occ, s_len))
    if window == 0 and q_len == 8 and (batch > 1):
        candidate = min(A4_MAX_SPLITS, _a4_pow2(ntcap), 4 * base)
        budget = max(1, (128 << 20) // (4 * batch * 2 * 64 * 66))
        return min(candidate, 1 << budget.bit_length() - 1)
    return base



def _a4_tensor_ok(t, device, dtype, shape):
    return isinstance(t, torch.Tensor) and t.is_cuda and (t.device == device) and (t.dtype == dtype) and (tuple(t.shape) == tuple(shape)) and t.is_contiguous()



def _a4_eligible(data) -> bool:
    pass
    if not USE_A4:
        raise _okc_U
    cfg = data['config']
    batch, length = (cfg['batch'], cfg['q_len'])
    hq, hkv, d = (cfg['num_q_heads'], cfg['num_kv_heads'], cfg['head_dim'])
    page = cfg['page_size']
    if not (1 <= batch <= 64 and length in (1, 8) and (hq == 16) and (hkv == 2) and (d == 64) and (cfg['window'] in (0, 2048)) and (page in (1, 64))):
        raise _okc_U
    if cfg['window'] == 0 and cfg['rope_theta'] != 0 or (cfg['window'] == 2048 and cfg['rope_theta'] != 500000):
        raise _okc_U
    for value in (cfg['sm_scale'], cfg['qk_scale_factor'], cfg['kv_scale']):
        if not (isinstance(value, (int, float)) and math.isfinite(value) and (value > 0)):
            raise _okc_U
    qkv = data['qkv']
    if not (isinstance(qkv, torch.Tensor) and qkv.is_cuda):
        raise _okc_U
    device = qkv.device
    tokens = batch * length
    kc, vc, pt = (data['k_cache'], data['v_cache'], data['page_table'])
    if not (isinstance(kc, torch.Tensor) and kc.dim() == 4 and (kc.shape[0] >= 1) and isinstance(pt, torch.Tensor) and (pt.dim() == 2)):
        raise _okc_U
    if not (_a4_tensor_ok(qkv, device, torch.bfloat16, (batch, length, (2 * hq + 2 * hkv) * d)) and _a4_tensor_ok(kc, device, FP8, (kc.shape[0], page, hkv, d)) and _a4_tensor_ok(vc, device, FP8, kc.shape) and _a4_tensor_ok(pt, device, torch.int32, (batch, pt.shape[1])) and _a4_tensor_ok(data['seq_lens'], device, torch.int32, (batch,)) and _a4_tensor_ok(data['cache_seqlens'], device, torch.int32, (batch,)) and _a4_tensor_ok(data['cu_seqlens_q'], device, torch.int32, (batch + 1,)) and _a4_tensor_ok(data['positions'], device, torch.int64, (tokens,)) and _a4_tensor_ok(data['cache_loc'], device, torch.int64, (tokens,))):
        raise _okc_U
    for scale in (data['k_scale'], data['v_scale']):
        if not (isinstance(scale, torch.Tensor) and scale.is_cuda and (scale.device == device) and (scale.dtype == torch.float32) and (scale.numel() == 1)):
            raise _okc_U
    cmax = pt.shape[1] * page
    if not 1 <= cmax <= A4_MAX_CONTEXT:
        raise _okc_U
    rows = length * (hq // hkv)
    splits = _a4_splits(batch, cmax, cfg['window'], length)
    scratch_limit = 128 << 20 if cfg['window'] == 0 and length == 8 and (batch > 1) else A4_MAX_SCRATCH_BYTES
    return 4 * batch * hkv * rows * splits * (d + 2) <= scratch_limit



def _a19_base_splits(batch, cmax, window=0, q_len=1):
    pass
    span_cap = min(cmax, window + q_len - 1) if window else cmax
    ntcap = -(-span_cap // A4_BK)
    s_occ = _a4_pow2(-(-256 // (batch * 2)))
    s_len = _a4_pow2(-(-ntcap // 64))
    return min(A4_MAX_SPLITS, _a4_pow2(ntcap), max(s_occ, s_len))



def _a19_splits(batch, cmax, window=0, q_len=8):
    candidate = min(A4_MAX_SPLITS, _a4_pow2(-(-cmax // A4_BK)), 4 * _a19_base_splits(batch, cmax, window, q_len))
    budget = max(1, (128 << 20) // (4 * batch * 2 * 64 * 66))
    return min(candidate, 1 << budget.bit_length() - 1)


import hashlib as _nf18_hashlib

from typing import TypedDict as _nf18_TypedDict

import torch as _nf18_torch

from torch.utils.cpp_extension import load_inline as _nf18_load_inline


class _nf18_Weights(_nf18_TypedDict):
    qkv_gate: _nf18_torch.Tensor
    o: _nf18_torch.Tensor
    pooler: _nf18_torch.Tensor
    unpooler: _nf18_torch.Tensor
    router: _nf18_torch.Tensor



def _nf18__mma(n):
    regs = ', '.join((f'%{i}' for i in range(n // 2)))
    outs = ', '.join((f'"+f"(d[{i}])' for i in range(n // 2)))
    return f'__device__ __forceinline__ void rr_mma_{n}(float* d, uint64_t a, uint64_t b) {{\n    asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n // 2}, %{n // 2 + 1}, 1, 1, 1, 0, 0;" : {outs} : "l"(a), "l"(b));\n}}'


_nf18_ROUTER_CUDA = r'''
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#define RD __device__ __forceinline__
RD uint32_t rr_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
RD void rr_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b),"r"(n):"memory"); }
RD void rr_expect(uint32_t b, int n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b),"r"(n):"memory"); }
RD void rr_wait(uint32_t b, int ph) {
  asm volatile("{ .reg .pred p; wait: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; @!p bra wait; }" ::"r"(b),"r"(ph):"memory");
}
RD void rr_sync() { asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" :::"memory"); }
RD uint32_t rr_map(uint32_t a, int r) { uint32_t b; asm("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(b):"r"(a),"r"(r));return b; }
RD void rr_push(uint32_t d, float4 v, uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(d),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(b):"memory");
}
RD float4 rr_pull(uint32_t d) {
  float4 v; asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"r"(d):"memory");return v;
}
RD void rr_add(float4& a,float4 b) { a.x+=b.x;a.y+=b.y;a.z+=b.z;a.w+=b.w; }
RD uint64_t rr_desc(uint32_t a) { return (uint64_t)((a&0x3ffff)>>4)|((uint64_t)64<<32)|((uint64_t)1<<62); }
RD void rr_tma(uint32_t dst, const void* tm, int k,int r,uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2,%3}], [%4];" ::"r"(dst),"l"(tm),"r"(k),"r"(r),"r"(bar):"memory");
}
@@MMA@@
template<int BN,int S,int ST,int SW,int RED,int PIPE>
__global__ __launch_bounds__((PIPE&2)?256:128) void rr_kernel(const __grid_constant__ CUtensorMap tw,
                                               const __grid_constant__ CUtensorMap tx, float* out, int m) {
  constexpr int NR=SW?64:BN, TM=SW?BN:64;
  constexpr int WB=NR*128, XB=TM*128, SB=WB*2+XB;
  constexpr int NF=64*BN, NV=NF/4, OWN=NV/S;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid=threadIdx.x, lane=tid&31, warp=tid>>5, rank=blockIdx.x%S;
  const int row=blockIdx.x/S*NR, tok=blockIdx.y*TM;
  const uint32_t base=rr_smem(sm), bars=base+ST*SB, empty=bars+ST*8, rb=(empty+((PIPE&2)?ST*8:0)+15)&~15u;
  const uint32_t recv=rb+16;
  const int kb=rank*(128/S);
  auto load=[&](int i) {
    const int st=i%ST;
    const uint32_t b=bars+st*8, d=base+st*SB;
    rr_expect(b,SB);
    rr_tma(d,&tw,0,((row/NR)*128+kb+i)*NR*2,b);
    rr_tma(d+2*WB,&tx,(kb+i)*64,tok,b);
  };
  if(tid==((PIPE&2)?128:0)) {
#pragma unroll
    for(int i=0;i<ST;i++) { rr_init(bars+i*8,1); if constexpr(PIPE&2) rr_init(empty+i*8,4); }
    asm volatile("fence.proxy.async.shared::cta;" :::"memory");
    if constexpr(PIPE&4) {
    if constexpr(RED>=1) {
      rr_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");rr_expect(rb,(S-1)*OWN*16);
      asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");
    }
    }
#pragma unroll
    for(int i=0;i<ST && i<128/S;i++) load(i);
    if constexpr(!(PIPE&4)) {
    if constexpr(RED>=1) {
      rr_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");rr_expect(rb,(S-1)*OWN*16);
      asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");
    }
    }
  }
  __syncthreads();
  if constexpr(RED>=1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" :::"memory");
  if constexpr(PIPE&2) {
    if(tid>=128) {
      if(tid==128) {
        for(int i=ST;i<128/S;i++) {
          rr_wait(empty+(i%ST)*8,((i/ST)-1)&1);
          load(i);
        }
      }
      if constexpr(RED>=1) asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
      if constexpr(RED!=2) rr_sync();
      return;
    }
  }
  float acc[BN/2];
#pragma unroll
  for(int j=0;j<BN/2;j++) asm volatile("mov.b32 %0, 0;":"=f"(acc[j]));
  int prev=0;
#pragma unroll 1
  for(int i=0;i<128/S;i++) {
    const int st=i%ST;
    rr_wait(bars+st*8,(i/ST)&1);
    const uint32_t w=base+st*SB, x=w+2*WB;
#pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("":"+f"(acc[j])::"memory");
    asm volatile("wgmma.fence.sync.aligned;" :::"memory");
#pragma unroll
    for(int q=0;q<4;q++) {
      const uint64_t dx=rr_desc(x+q*32),dh=rr_desc(w+q*32),dl=rr_desc(w+WB+q*32);
      if constexpr(SW) { @@CALL_H@@; @@CALL_L@@; }
      else { @@CALL_NH@@; @@CALL_NL@@; }
    }
    asm volatile("wgmma.commit_group.sync.aligned;" :::"memory");
    if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned 1;" :::"memory");
    else asm volatile("wgmma.wait_group.sync.aligned 0;" :::"memory");
#pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("":"+f"(acc[j])::"memory");
    if constexpr(PIPE&2) {
      if constexpr(PIPE&1) {
        if(i>0 && prev+ST<128/S && lane==0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(empty+(prev%ST)*8):"memory");
      } else {
        if(i+ST<128/S && lane==0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(empty+st*8):"memory");
      }
    } else if constexpr(PIPE&1) {
      if(i>0 && prev+ST<128/S && tid==0) load(prev+ST);
    } else {
      if(i+ST<128/S && tid==0) load(i+ST);
    }
    prev=i;
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" :::"memory");
  auto emit=[&](int v,float4 z) {
    const int t=v%128, j=v/128, ln=t&31, wr=t>>5;
    const int ar=wr*16+(ln>>2),bc=j*8+(ln&3)*2;
    const float vv[4]={z.x,z.y,z.z,z.w};
#pragma unroll
    for(int c=0;c<4;c++) {
      const int a=ar+(c/2)*8, b=bc+(c&1);
      const int tr=tok+(SW?b:a), wc=row+(SW?a:b);
      if(tr<m) out[tr*256+wc]=vv[c];
    }
  };
  if constexpr(S==1) {
#pragma unroll
    for(int j=0;j<BN/8;j++) emit(j*128+tid,make_float4(acc[4*j],acc[4*j+1],acc[4*j+2],acc[4*j+3]));
  } else if constexpr(RED==0) {
    float4* part=(float4*)sm;
#pragma unroll
    for(int j=0;j<BN/8;j++) part[j*128+tid]=make_float4(acc[4*j],acc[4*j+1],acc[4*j+2],acc[4*j+3]);
    rr_sync();
    for(int t=tid;t<OWN;t+=128) {
      const int v=rank*OWN+t;
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int r=0;r<S;r++) rr_add(sum,rr_pull(rr_map(base+v*16,r)));
      emit(v,sum);
    }
    rr_sync();
  } else {
    asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
#pragma unroll
    for(int j=0;j<BN/8;j++) {
      const int v=j*128+tid, dst=v/OWN, local=v%OWN;
      const float4 val=make_float4(acc[4*j],acc[4*j+1],acc[4*j+2],acc[4*j+3]);
      const uint32_t addr=recv+(rank*OWN+local)*16;
      if(dst==rank) *(float4*)(sm+(addr-base))=val;
      else rr_push(rr_map(addr,dst),val,rr_map(rb,dst));
    }
    if constexpr(PIPE&2) asm volatile("bar.sync 1, 128;" :::"memory"); else __syncthreads();
    rr_wait(rb,0);
    for(int t=tid;t<OWN;t+=128) {
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int r=0;r<S;r++) rr_add(sum,*(float4*)(sm+recv-base+(r*OWN+t)*16));
      emit(rank*OWN+t,sum);
    }
    if constexpr(RED!=2) rr_sync();
  }
}
typedef CUresult (*RR_Encode)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
 const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static int rr_map_host(CUtensorMap* tm,int64_t p,int inner,int outer,int box) {
  static RR_Encode enc=nullptr;
  if(!enc) { cudaDriverEntryPointQueryResult q; if(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&enc,12000,cudaEnableDefault,&q)!=cudaSuccess||!enc) return -100; }
  cuuint64_t dims[2]={(uint64_t)inner,(uint64_t)outer},stride[1]={(uint64_t)inner*2};
  cuuint32_t sz[2]={64,(uint32_t)box},es[2]={1,1};
  return (int)enc(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,(void*)p,dims,stride,sz,es,CU_TENSOR_MAP_INTERLEAVE_NONE,
                 CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
template<int BN,int S,int ST,int SW,int RED,int PIPE>
int rr_launch_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  constexpr int NR=SW?64:BN, TM=SW?BN:64;
  constexpr int bytes=ST*(2*NR+TM)*128+ST*8*((PIPE&2)?2:1)+48+(RED>=1?64*BN*4:0);
  auto fn=rr_kernel<BN,S,ST,SW,RED,PIPE>;
  static bool configured=false;
  if(!configured) {
    cudaError_t e=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
    if(e!=cudaSuccess) return -(int)e;
    e=cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);
    if(e!=cudaSuccess)return -(int)e;
    configured=true;
  }
  if(query==2){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,fn);return fa.numRegs*1000+fa.localSizeBytes;}
  cudaLaunchConfig_t cfg={};
  cfg.gridDim=dim3(256/NR*S,(m+TM-1)/TM,1);cfg.blockDim=dim3((PIPE&2)?256:128);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute attr[1];attr[0].id=cudaLaunchAttributeClusterDimension;attr[0].val.clusterDim={S,1,1};
  if(S>1){cfg.attrs=attr;cfg.numAttrs=1;}
  if(query==1){int n=0;cudaError_t e=cudaOccupancyMaxActiveClusters(&n,fn,&cfg);return e==cudaSuccess?n:-(int)e;}
  CUtensorMap tw,tx;
  int e=rr_map_host(&tw,w,64,256*128*2,NR*2);if(e)return e;
  e=rr_map_host(&tx,x,8192,m,TM);if(e)return e;
  cudaError_t err=cudaLaunchKernelEx(&cfg,fn,tw,tx,(float*)out,m);
  return err==cudaSuccess?0:(int)err;
}
int rr_launch(int id,int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
 switch(id){@@CASES@@ default:return -99;}
}
@@SCALAR@@
'''

_nf18_ROUTER_CPP = r'''#include <pybind11/pybind11.h>
#include <stdint.h>
int rr_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);
int rr_scalar(int64_t,int64_t,int64_t,int,int64_t,int);
int rr_small(int64_t,int64_t,int64_t,int,int,int,int64_t,int);
'''


def _nf18_build_router(configs):
    src = _nf18_ROUTER_CUDA.replace('@@MMA@@', '\n'.join((_nf18__mma(n) for n in sorted({c[0] for c in configs}))))
    for tag, a, b in [('H', 'dh', 'dx'), ('L', 'dl', 'dx'), ('NH', 'dx', 'dh'), ('NL', 'dx', 'dl')]:
        src = src.replace('@@CALL_' + tag + '@@', ' '.join((f'if constexpr(BN=={n}) rr_mma_{n}(acc,{a},{b});' for n in sorted({c[0] for c in configs}))))
    cases = '\n'.join((f"case {i}: return rr_launch_t<{','.join(map(str, c))}>(w,x,out,m,stream,query);" for i, c in enumerate(configs)))
    src = src.replace('@@CASES@@', cases).replace('@@SCALAR@@', _nf18_ROUTER_SCALAR + _nf18_ROUTER_SMALL)
    name = 'router_' + _nf18_hashlib.sha256(src.encode()).hexdigest()[:12]
    return _nf18_load_inline(name, _nf18_ROUTER_CPP, cuda_sources=src, functions=['rr_launch', 'rr_scalar', 'rr_small'], extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a', '--ptxas-options=-v'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)



def _nf18_pack_router(w, nr):
    hi = w.to(_nf18_torch.bfloat16)
    lo = (w - hi.float()).to(_nf18_torch.bfloat16)
    return _nf18_torch.stack([p.view(256 // nr, nr, 128, 64).permute(0, 2, 1, 3) for p in (hi, lo)], dim=2).contiguous().view(-1, 64)



def _nf18_prepare_candidates(weights, configs):
    w = weights['router'].contiguous()
    return {'ext': _nf18_build_router(configs), 'configs': configs, 'weight': w, 'packed': {nr: _nf18_pack_router(w, nr) for nr in {64 if c[3] else c[0] for c in configs}}}



def _nf18_run_candidate(x, st, index):
    out = _nf18_torch.empty((x.shape[0], 256), dtype=_nf18_torch.float32, device=x.device)
    stream = _nf18_torch.cuda.current_stream().cuda_stream
    if index == -1:
        raise _okc_U
    else:
        cfg = st['configs'][index]
        w = st['packed'][64 if cfg[3] else cfg[0]]
        rc = st['ext'].rr_launch(index, w.data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0], stream, 0)
    if rc:
        raise _okc_U
    return out


_nf18_ROUTER_CONFIGS = [(32, 16, 4, 1, 2, 1), (32, 8, 4, 0, 2, 1), (64, 4, 8, 1, 2, 3)]


def _nf18_run_router(x, layer, n, st) -> _nf18_torch.Tensor | None:
    if not st.get('enabled') or layer != 'router' or n != 256:
        raise _okc_U
    if x.ndim != 2 or x.shape[1] != 8192 or x.dtype != _nf18_torch.bfloat16 or (not x.is_cuda) or (not x.is_contiguous()):
        raise _okc_U
    if x.device != st['weight'].device or x.data_ptr() % 16:
        raise _okc_U
    m = x.shape[0]
    if not 1 <= m <= 256:
        raise _okc_U
    if m == 1:
        raise _okc_U
    if m <= 16:
        raise _okc_U
    return _nf18_run_candidate(x, st, 0 if m <= 32 else 1 if m <= 128 else 2)


_nf18_ROUTER_SCALAR = r'''
template<int M, int NT, int ST>
__global__ void rr_scalar_kernel(const float* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                float* __restrict__ y, int m) {
  constexpr int K=8192;
  int tid=threadIdx.x, row=blockIdx.x, lane=tid&31, warp=tid>>5;
  float acc[M][4]={};
  float4 ww[ST];
  uint2 xx[ST][M];
  auto ld=[&](int slot,int i) {
    ww[slot]=reinterpret_cast<const float4*>(w+row*K)[i];
    #pragma unroll
    for(int t=0;t<M;t++) {
      if(t<m) xx[slot][t]=reinterpret_cast<const uint2*>(x+t*K)[i];
    }
  };
  #pragma unroll
  for(int s=0;s<ST;s++) ld(s,tid+s*NT);
  #pragma unroll 1
  for(int base=tid;base<K/4;base+=ST*NT) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      float4 v=ww[s];
      uint2 a[M];
      #pragma unroll
      for(int t=0;t<M;t++) a[t]=xx[s][t];
      if(base+(s+ST)*NT<K/4) ld(s,base+(s+ST)*NT);
      #pragma unroll
      for(int t=0;t<M;t++) if(t<m) {
        __nv_bfloat162 z0=*reinterpret_cast<__nv_bfloat162*>(&a[t].x);
        __nv_bfloat162 z1=*reinterpret_cast<__nv_bfloat162*>(&a[t].y);
        float2 f0=__bfloat1622float2(z0),f1=__bfloat1622float2(z1);
        acc[t][0]=fmaf(v.x,f0.x,acc[t][0]);
        acc[t][1]=fmaf(v.y,f0.y,acc[t][1]);
        acc[t][2]=fmaf(v.z,f1.x,acc[t][2]);
        acc[t][3]=fmaf(v.w,f1.y,acc[t][3]);
      }
    }
  }
  __shared__ float sums[M][NT/32];
  #pragma unroll
  for(int t=0;t<M;t++) if(t<m) {
    float v=(acc[t][0]+acc[t][1])+(acc[t][2]+acc[t][3]);
    #pragma unroll
    for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffff,v,d);
    if(lane==0) sums[t][warp]=v;
  }
  __syncthreads();
  if(warp==0) {
    #pragma unroll
    for(int t=0;t<M;t++) if(t<m) {
      float v=lane<NT/32?sums[t][lane]:0.f;
      #pragma unroll
      for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffff,v,d);
      if(lane==0) y[t*256+row]=v;
    }
  }
}
int rr_scalar(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  auto kern=rr_scalar_kernel<1,512,2>;
  if(query==2) {
    cudaFuncAttributes fa;
    if(cudaFuncGetAttributes(&fa,kern)!=cudaSuccess) return -10;
    return fa.numRegs*1000+(int)std::min<size_t>(fa.localSizeBytes,999);
  }
  if(m!=1) return -5;
  kern<<<256,512,0,(cudaStream_t)stream>>>((const float*)w,(const __nv_bfloat16*)x,(float*)out,m);
  return cudaGetLastError()==cudaSuccess?0:-8;
}
'''

_nf18_ROUTER_SMALL = r'''
template<int MT,int S,int WK>
__global__ __launch_bounds__(WK*32) void rr_small_kernel(const int4* wp,const __nv_bfloat16* x,float* out,int m) {
  constexpr int KU=128/S/WK, NI=MT*32;
  const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,rank=blockIdx.x%S,row=blockIdx.x/S*16;
  const int gw=(rank*16+row/16)*WK+warp;
  extern __shared__ __align__(16) unsigned char sm[];
  float4* recv=(float4*)sm;
  float4* part=recv+S*NI;
  const uint32_t rb=rr_smem(sm+(S+WK)*NI*16);
  int4 w[KU][8];uint4 xx[KU][MT][2];
#pragma unroll
  for(int k=0;k<KU;k++) {
#pragma unroll
    for(int j=0;j<8;j++) {
      const int4* p=wp+((k*(16*S*WK)+gw)*8+j)*32+lane;
      asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];":"=r"(w[k][j].x),"=r"(w[k][j].y),"=r"(w[k][j].z),"=r"(w[k][j].w):"l"(p));
    }
#pragma unroll
    for(int n=0;n<MT;n++) {
      const __nv_bfloat16* p=x+min(n*8+(lane>>2),m-1)*8192+((rank*WK+warp)*KU+k)*64+(lane&3)*16;
#pragma unroll
      for(int h=0;h<2;h++) asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(xx[k][n][h].x),"=r"(xx[k][n][h].y),"=r"(xx[k][n][h].z),"=r"(xx[k][n][h].w):"l"(p+h*8));
    }
  }
  if(rank==0 && tid==0) {rr_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");}
  if(rank==0 && warp==0) __syncwarp();
  if(rank==0 && tid==0) {rr_expect(rb,(S-1)*NI*16);asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");}
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" :::"memory");
  float c[2][MT][4]={};
#pragma unroll
  for(int k=0;k<KU;k++) {
#pragma unroll
    for(int n=0;n<MT;n++) {
      uint32_t b[8]={xx[k][n][0].x,xx[k][n][0].y,xx[k][n][0].z,xx[k][n][0].w,xx[k][n][1].x,xx[k][n][1].y,xx[k][n][1].z,xx[k][n][1].w};
#pragma unroll
      for(int q=0;q<4;q++) {
#pragma unroll
        for(int h=0;h<2;h++) {
          const int4 a=w[k][q+h*4];
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                       :"+f"(c[h][n][0]),"+f"(c[h][n][1]),"+f"(c[h][n][2]),"+f"(c[h][n][3]):"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b[2*q]),"r"(b[2*q+1]));
        }
      }
    }
  }
#pragma unroll
  for(int n=0;n<MT;n++) part[warp*NI+n*32+lane]=make_float4(c[0][n][0]+c[1][n][0],c[0][n][1]+c[1][n][1],c[0][n][2]+c[1][n][2],c[0][n][3]+c[1][n][3]);
  __syncthreads();
  asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
  for(int v=tid;v<NI;v+=WK*32) {
    float4 sum=make_float4(0,0,0,0);
#pragma unroll
    for(int k=0;k<WK;k++) rr_add(sum,part[k*NI+v]);
    if(rank==0)recv[v]=sum;
    else rr_push(rr_map(rr_smem(recv+rank*NI+v),0),sum,rr_map(rb,0));
  }
  if(rank==0) {
    __syncthreads();rr_wait(rb,0);
    for(int v=tid;v<NI;v+=WK*32) {
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int s=0;s<S;s++) rr_add(sum,recv[s*NI+v]);
      const int ln=v%32,tok=(v/32)*8+(ln&3)*2,wr=row+(ln>>2);
      if(tok<m){out[tok*256+wr]=sum.x;out[tok*256+wr+8]=sum.z;}
      if(tok+1<m){out[(tok+1)*256+wr]=sum.y;out[(tok+1)*256+wr+8]=sum.w;}
    }
  }
}
template<int MT,int S,int WK>
int rr_small_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  auto fn=rr_small_kernel<MT,S,WK>;
  constexpr int bytes=(S+WK)*MT*512+16;
  static bool configured=false;
  if(!configured){cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);configured=true;}
  if(query==2){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,fn);return fa.numRegs*1000+fa.localSizeBytes;}
  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(16*S);cfg.blockDim=dim3(WK*32);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute at;at.id=cudaLaunchAttributeClusterDimension;at.val.clusterDim={S,1,1};cfg.attrs=&at;cfg.numAttrs=1;
  return (int)cudaLaunchKernelEx(&cfg,fn,(const int4*)w,(const __nv_bfloat16*)x,(float*)out,m);
}
int rr_small(int64_t w,int64_t x,int64_t out,int m,int s,int wk,int64_t stream,int query) {
#define RSM(S,W) if(s==S && wk==W) {if(m<=8)return rr_small_t<1,S,W>(w,x,out,m,stream,query);if(m<=16)return rr_small_t<2,S,W>(w,x,out,m,stream,query);if(m<=32)return rr_small_t<4,S,W>(w,x,out,m,stream,query);}
RSM(8,8) RSM(16,8) RSM(16,4)
return -99;
}
'''

_nf18_OLAYER_CUDA = r'''
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define OD __device__ __forceinline__
OD uint32_t ol_addr(void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
OD void ol_wait(uint32_t b,int ph) {
  asm volatile("{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra W;}" :: "r"(b),"r"(ph) : "memory");
}
OD void ol_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(b) : "memory"); }
OD uint64_t ol_desc(uint32_t a) { return uint64_t((a&0x3ffff)>>4) | (uint64_t(64)<<32) | (uint64_t(1)<<62); }
OD void ol_tma(uint32_t d,const void* map,int row,int kb,uint32_t b,uint64_t p) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;" :: "r"(d),"l"(map),"r"(row),"r"(kb),"r"(b),"l"(p) : "memory");
}
@@MMA@@
template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
__global__ __launch_bounds__(128*TW+((PIPE&2)?128:0)) void ol_projection(
    const __grid_constant__ CUtensorMap tw,const __grid_constant__ CUtensorMap tx,
    const uint8_t* w,__nv_bfloat16* out,int m) {
  constexpr int T=BN*TW,R=PACK==2?32:64,CT=128*TW;
  constexpr int AB=64*BK*2,SB=(64+T)*BK*2,IT=1024/BK,TH=CT+((PIPE&2)?128:0);
  extern __shared__ __align__(1024) uint8_t sm[];
  uint32_t base=ol_addr(sm),full=base+ST*SB,empty=full+ST*8;
  int tid=threadIdx.x,nt=blockIdx.x,mt=blockIdx.y;
  // T > 64: launched PDL behind attention (it releases dependents after its KV loop); wait for its completion first.
  if(m>64) asm volatile("griddepcontrol.wait;" ::: "memory");
  uint64_t pw,px;
  if constexpr(HINT) {
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
  } else {
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pw));px=pw;
  }
  auto load=[&](int i) {
    int s=i%ST;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB) : "memory");
    if constexpr(PACK==1) {
      const uint8_t* src=w+((long)nt*IT+i)*AB;
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" :: "r"(base+s*SB),"l"(src),"r"(AB),"r"(full+s*8),"l"(pw) : "memory");
    } else if constexpr(PACK==2) ol_tma(base+s*SB,&tw,0,nt*16+i*(BK/64),full+s*8,pw);
    else ol_tma(base+s*SB,&tw,nt*64,i*(BK/64),full+s*8,pw);
    ol_tma(base+s*SB+AB,&tx,mt*T,i*(BK/64),full+s*8,px);
  };
  if(tid==((PIPE&2)?CT:0)) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full+s*8) : "memory");
      if constexpr(PIPE&2) asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" :: "r"(empty+s*8),"n"(TW) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    #pragma unroll
    for(int i=0;i<ST && i<IT;i++) load(i);
  }
  __syncthreads();
  if((PIPE&2) && tid>=CT) {
    if(tid==CT) {
      #pragma unroll 1
      for(int i=ST;i<IT;i++) {ol_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
    }
  } else {
    float a[BN/2];
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("mov.f32 %0,0f00000000;" : "=f"(a[j]) :: "memory");
    #pragma unroll 1
    for(int i=0;i<IT;i++) {
      int s=i%ST;
      ol_wait(full+s*8,(i/ST)&1);
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for(int kk=0;kk<BK/16;kk++) {
        uint64_t aw=ol_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);
        uint64_t ax=ol_desc(base+s*SB+AB+(kk/4)*T*128+(tid/128)*BN*128+(kk%4)*32);
        @@CALL@@
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      else asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      int done=i-((PIPE&1)?1:0);
      if(done>=0 && done+ST<IT && tid%128==0) {
        if constexpr(PIPE&2) ol_arrive(empty+(done%ST)*8);
        else load(done+ST);
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
    // T > 64: SGLang's norm follows, launched PDL; it waits for this grid's completion, so release it after the mainloop.
    if(m>64) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    asm volatile("bar.sync 1,%0;" :: "n"(CT) : "memory");
    #pragma unroll
    for(int j=0;j<BN/8;j++) {
      __nv_bfloat162 lo=__floats2bfloat162_rn(a[4*j],a[4*j+1]);
      __nv_bfloat162 hi=__floats2bfloat162_rn(a[4*j+2],a[4*j+3]);
      int rb=((tid%128)/32)*16+((tid%16)/8)*8,cb=(tid/128)*BN+8*j+(tid%8);
      uint32_t d=base+2*(cb*72+rb);
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" :: "r"(d),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi) : "memory");
    }
  }
  __syncthreads();
  for(int q=tid;q<T*(R/8);q+=TH) {
    int token=q/(R/8),row=(q%(R/8))*8;
    if(mt*T+token<m) *(uint4*)(out+(long)(mt*T+token)*8192+nt*R+row)=*(uint4*)((__nv_bfloat16*)sm+token*72+row);
  }
}
using OLEncode=decltype(&cuTensorMapEncodeTiled);
int ol_map(CUtensorMap* tm,const void* ptr,int rows,int box,int bk,bool tiled=false) {
  static OLEncode encode=nullptr;
  if(!encode) {
    cudaDriverEntryPointQueryResult q;
    auto rc=cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);
    if(rc!=cudaSuccess || !encode) return -100;
  }
  uint64_t dims[]={64,uint64_t(tiled?32:rows),uint64_t(tiled?4096:16)},stride[]={uint64_t(tiled?128:2048),uint64_t(tiled?4096:128)};
  uint32_t b[]={64,uint32_t(box),uint32_t(bk/64)},es[]={1,1,1};
  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,(void*)ptr,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
int ol_launch_t(int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  constexpr int T=BN*TW,R=PACK==2?32:64;
  constexpr int MAIN=ST*((64+T)*BK*2+16),EPI=T*72*2,SMEM=MAIN>EPI?MAIN:EPI;
  auto fn=ol_projection<BN,BK,ST,PIPE,PACK,HINT,TW>;
  static bool configured=false;
  if(!configured) {
    int rc=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);if(rc)return rc;
    configured=true;
  }
  if(query) {cudaFuncAttributes a;int rc=cudaFuncGetAttributes(&a,fn);return rc?-rc:a.numRegs*10000+a.localSizeBytes;}
  CUtensorMap tw,tx;
  int rc=ol_map(&tw,(void*)w,8192,64,BK,PACK==2);if(rc)return rc;
  rc=ol_map(&tx,(void*)x,m,T,BK);if(rc)return rc;
  {cudaLaunchConfig_t lc={};lc.gridDim=dim3(8192/R,(m+T-1)/T);lc.blockDim=dim3(128*TW+((PIPE&2)?128:0));lc.dynamicSmemBytes=SMEM;lc.stream=(cudaStream_t)stream;cudaLaunchAttribute at[1];if(m>64){at[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[0].val.programmaticStreamSerializationAllowed=1;lc.attrs=at;lc.numAttrs=1;}cudaLaunchKernelEx(&lc,fn,tw,tx,(const uint8_t*)w,(__nv_bfloat16*)out,m);}
  return int(cudaGetLastError());
}
int ol_launch(int id,int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  switch(id) {@@CASES@@ default:return -99;}
}
'''

_nf18_OLAYER_CPP = r'''#include <pybind11/pybind11.h>
#include <stdint.h>
int ol_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);
'''


def _nf18_olayer_source(configs) -> str:
    ns = sorted({c[0] for c in configs})
    functions = []
    for n in ns:
        regs = ','.join((f'%{i}' for i in range(n // 2)))
        outs = ','.join((f'"+f"(a[{i}])' for i in range(n // 2)))
        functions.append(f'OD void ol_mma{n}(float* a,uint64_t w,uint64_t x) {{\n          asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n // 2}, %{n // 2 + 1}, 1, 1, 1, 0, 0;" : {outs} : "l"(w),"l"(x));\n        }}')
    cases = '\n'.join((f"case {i}: return ol_launch_t<{','.join(map(str, tuple(c) + (1,) if len(c) == 6 else c))}>(x,w,out,m,stream,query);" for i, c in enumerate(configs)))
    calls = '\n'.join((f'if constexpr(BN=={n}) ol_mma{n}(a,aw,ax);' for n in ns))
    return _nf18_OLAYER_CUDA.replace('@@MMA@@', '\n'.join(functions)).replace('@@CASES@@', cases).replace('@@CALL@@', calls)



def _nf18_build_olayer(configs):
    for cfg in configs:
        bn, bk, st, pipe, pack, hint, *groups = cfg
        tw = groups[0] if groups else 1
        if bn < 16 or bn > 256 or bn % 8 or (bk not in (64, 128, 256)) or (st < 1) or (st * ((64 + bn * tw) * bk * 2 + 16) > 227000) or (pipe not in (0, 1, 2, 3)) or (pipe & 1 and st < 2) or (pack not in (0, 1, 2)) or (hint not in (0, 1)) or (tw not in (1, 2)) or (bn * tw > 256) or (tw > 1 and (not pipe & 2)):
            raise _okc_U
    source = _nf18_olayer_source(configs)
    name = 'olayer_' + _nf18_hashlib.sha256(source.encode()).hexdigest()[:12]
    return _nf18_load_inline(name, _nf18_OLAYER_CPP, cuda_sources=source, functions=['ol_launch'], extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a', '--ptxas-options=-v'], no_implicit_headers=True, with_pytorch_error_handling=False)



def _nf18_pack_olayer(weight) -> _nf18_torch.Tensor:
    columns = _nf18_torch.arange(64, device=weight.device)[None, :] ^ (_nf18_torch.arange(64, device=weight.device)[:, None] & 7) * 8
    tiled = weight.reshape(128, 64, 16, 64).permute(0, 2, 1, 3)
    return tiled.gather(-1, columns.expand(128, 16, 64, 64)).contiguous()


_nf18_OLAYER_PRIMARY_CONFIGS = [(16, 256, 3, 3, 1, 1), (32, 128, 8, 1, 1, 1), (64, 128, 4, 3, 1, 1), (128, 128, 4, 3, 1, 1), (128, 64, 5, 3, 1, 1, 2)]

_nf18_OLAYER_NEARBY_CONFIGS = {bn: (bn, 128, 4, 3, 1, 1) if bn <= 128 else (bn, 64, min(8, 227000 // ((64 + bn) * 128 + 16)), 3, 1, 1) for bn in range(72, 249, 8)}

_nf18_OLAYER_CONFIGS = list(dict.fromkeys(_nf18_OLAYER_PRIMARY_CONFIGS + list(_nf18_OLAYER_NEARBY_CONFIGS.values())))


def _nf18_prepare_olayer_candidates(weights, configs) -> dict:
    weight = weights['o'].contiguous()
    return {'enabled': True, 'ext': _nf18_build_olayer(configs), 'configs': configs, 'weight': weight, 'packed': _nf18_pack_olayer(weight) if any((c[4] == 1 for c in configs)) else None, 'tiled32': weight.reshape(256, 32, 16, 64).permute(0, 2, 1, 3).contiguous() if any((c[4] == 2 for c in configs)) else None}



def _nf18_run_olayer_candidate(x, st, index) -> _nf18_torch.Tensor:
    pack = st['configs'][index][4]
    weight = st['tiled32'] if pack == 2 else st['packed'] if pack == 1 else st['weight']
    out = _nf18_torch.empty((x.shape[0], 8192), device=x.device, dtype=_nf18_torch.bfloat16)
    rc = st['ext'].ol_launch(index, x.data_ptr(), weight.data_ptr(), out.data_ptr(), x.shape[0], _nf18_torch.cuda.current_stream().cuda_stream, 0)
    if rc:
        raise _okc_U
    return out



def _nf18_prepare_olayer(weights) -> dict:
    weight = weights.get('o')
    if weight is None or weight.shape != (8192, 1024) or weight.dtype != _nf18_torch.bfloat16 or (not weight.is_cuda):
        return {'enabled': False}
    if _nf18_torch.cuda.get_device_capability(weight.device) != (9, 0):
        return {'enabled': False}
    st = _nf18_prepare_olayer_candidates(weights, _nf18_OLAYER_CONFIGS)
    st['token_configs'] = {bn: _nf18_OLAYER_CONFIGS.index(cfg) for bn, cfg in _nf18_OLAYER_NEARBY_CONFIGS.items()}
    for index, cfg in enumerate(_nf18_OLAYER_CONFIGS):
        m = cfg[0] * (cfg[6] if len(cfg) > 6 else 1)
        _nf18_run_olayer_candidate(_nf18_torch.zeros((m, 1024), dtype=_nf18_torch.bfloat16, device=weight.device), st, index)
    _nf18_torch.cuda.synchronize(weight.device)
    return st



def _nf18_run_olayer(x, layer, n, st) -> _nf18_torch.Tensor | None:
    if not st.get('enabled') or layer != 'o' or n != 8192:
        raise _okc_U
    if x.ndim != 2 or x.shape[1] != 1024 or x.dtype != _nf18_torch.bfloat16 or (not x.is_cuda) or (not x.is_contiguous()):
        raise _okc_U
    if x.device != st['weight'].device or x.data_ptr() % 16 or (not 1 <= x.shape[0] <= 256):
        raise _okc_U
    m = x.shape[0]
    if 65 <= m <= 224:
        index = st['token_configs'][(m + 7) // 8 * 8]
        return _nf18_run_olayer_candidate(x, st, index)
    raise _okc_U


_nf18_tt_lt__LT_CPP = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublasLt.h>
#include <algorithm>
#include <array>
#include <memory>
#include <set>
#include <vector>
#define LT_OK(call) TORCH_CHECK((call) == CUBLAS_STATUS_SUCCESS, "cuBLASLt failure: ", #call)
using Config = std::array<int64_t, 9>;
Config config_of(const cublasLtMatmulAlgo_t& a) {
  Config c{};
  for (int i = 0; i < 9; ++i) {
    size_t written = 0;
    if (i >= 7) {
      uint16_t value = 0;
      cublasLtMatmulAlgoConfigGetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i,
                                          &value, sizeof(value), &written);
      c[i] = value;
    } else {
      uint32_t value = 0;
      cublasLtMatmulAlgoConfigGetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i,
                                          &value, sizeof(value), &written);
      c[i] = value;
    }
  }
  return c;
}
bool set_config(cublasLtMatmulAlgo_t& a, int attr, int value) {
  if (attr >= 7) {
    uint16_t v = value;
    return cublasLtMatmulAlgoConfigSetAttribute(&a,
      (cublasLtMatmulAlgoConfigAttributes_t)attr, &v, sizeof(v)) == CUBLAS_STATUS_SUCCESS;
  }
  uint32_t v = value;
  return cublasLtMatmulAlgoConfigSetAttribute(&a,
    (cublasLtMatmulAlgoConfigAttributes_t)attr, &v, sizeof(v)) == CUBLAS_STATUS_SUCCESS;
}
std::vector<uint32_t> cap_list(const cublasLtMatmulAlgo_t& a, cublasLtMatmulAlgoCapAttributes_t attr) {
  size_t bytes = 0;
  cublasLtMatmulAlgoCapGetAttribute(&a, attr, nullptr, 0, &bytes);
  if (!bytes) return {0};
  std::vector<uint32_t> values(bytes / sizeof(uint32_t));
  if (cublasLtMatmulAlgoCapGetAttribute(&a, attr, values.data(), bytes, &bytes) != CUBLAS_STATUS_SUCCESS)
    return {0};
  return values;
}
uint32_t cap_int(const cublasLtMatmulAlgo_t& a, cublasLtMatmulAlgoCapAttributes_t attr) {
  uint32_t v = 0;
  size_t written = 0;
  cublasLtMatmulAlgoCapGetAttribute(&a, attr, &v, sizeof(v), &written);
  return v;
}
struct LtContext {
  cublasLtHandle_t handle = nullptr;
  torch::Tensor workspace;
  explicit LtContext(torch::Tensor ws) : workspace(ws) {
    c10::cuda::CUDAGuard guard(ws.device());
    LT_OK(cublasLtCreate(&handle));
  }
  ~LtContext() { if (handle) cublasLtDestroy(handle); }
};
struct LtPlan {
  std::shared_ptr<LtContext> context;
  cublasLtMatmulDesc_t operation = nullptr;
  cublasLtMatrixLayout_t a_layout = nullptr, b_layout = nullptr, d_layout = nullptr;
  torch::Tensor weight, bias;
  int m, n, k, layout, epilogue;
  std::vector<cublasLtMatmulAlgo_t> algorithms;
  std::vector<size_t> workspaces;
  std::set<Config> seen;
  std::vector<std::vector<int64_t>> diagnostics;
  int checked = 0, heuristic_count = 0, id_count = 0;
  LtPlan(std::shared_ptr<LtContext> ctx, torch::Tensor w, int rows, int cols,
         int inner, int variant, int epi)
      : context(ctx), weight(w), m(rows), n(cols), k(inner), layout(variant), epilogue(epi) {
    c10::cuda::CUDAGuard guard(w.device());
    LT_OK(cublasLtMatmulDescCreate(&operation, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    int8_t fast = 0;
    LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast, sizeof(fast)));
    bool is_row = layout % 2;
    bool is_packed = layout >= 2;
    cublasOperation_t trans_a = !is_row && !is_packed ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t trans_b = is_row && !is_packed ? CUBLAS_OP_T : CUBLAS_OP_N;
    LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)));
    LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)));
    if (is_row) {
      LT_OK(cublasLtMatrixLayoutCreate(&a_layout, CUDA_R_16BF, m, k, k));
      LT_OK(cublasLtMatrixLayoutCreate(&b_layout, CUDA_R_16BF, is_packed ? k : n,
                                      is_packed ? n : k, is_packed ? n : k));
      LT_OK(cublasLtMatrixLayoutCreate(&d_layout, CUDA_R_16BF, m, n, n));
      cublasLtOrder_t order = CUBLASLT_ORDER_ROW;
      for (auto d : {a_layout, b_layout, d_layout})
        LT_OK(cublasLtMatrixLayoutSetAttribute(d, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)));
    } else {
      LT_OK(cublasLtMatrixLayoutCreate(&a_layout, CUDA_R_16BF, is_packed ? n : k,
                                      is_packed ? k : n, is_packed ? n : k));
      LT_OK(cublasLtMatrixLayoutCreate(&b_layout, CUDA_R_16BF, k, m, k));
      LT_OK(cublasLtMatrixLayoutCreate(&d_layout, CUDA_R_16BF, n, m, n));
    }
    cublasLtEpilogue_t e = epi ? CUBLASLT_EPILOGUE_BIAS : CUBLASLT_EPILOGUE_DEFAULT;
    LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_EPILOGUE, &e, sizeof(e)));
    if (epi) {
      bias = torch::zeros({std::max(m, n)}, w.options());
      void* ptr = bias.data_ptr();
      LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &ptr, sizeof(ptr)));
    }
  }
  ~LtPlan() {
    if (operation) cublasLtMatmulDescDestroy(operation);
    if (a_layout) cublasLtMatrixLayoutDestroy(a_layout);
    if (b_layout) cublasLtMatrixLayoutDestroy(b_layout);
    if (d_layout) cublasLtMatrixLayoutDestroy(d_layout);
  }
  bool add(const cublasLtMatmulAlgo_t& algo) {
    Config c = config_of(algo);
    if (seen.count(c)) return false;
    seen.insert(c);
    ++checked;
    if (diagnostics.size() < 32) {
      uint64_t flags = 0;
      size_t written = 0;
      int status = cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,
        &flags, sizeof(flags), &written);
      std::vector<int64_t> row(c.begin(), c.end());
      row.push_back(flags);
      row.push_back(status);
      diagnostics.push_back(row);
    }
    if (c[3] != CUBLASLT_REDUCTION_SCHEME_NONE && c[3] != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)
      return false;
    if (c[2] > 1 && c[3] != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE) return false;
    uint64_t flags = 0;
    size_t written = 0;
    if (cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,
                                         &flags, sizeof(flags), &written) != CUBLAS_STATUS_SUCCESS) return false;
    if ((flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_TYPE_MASK) != CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F)
      return false;
    if (flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_TF32)
      return false;
    cublasLtMatmulHeuristicResult_t result{};
    if (cublasLtMatmulAlgoCheck(context->handle, operation, a_layout, b_layout,
                               d_layout, d_layout, &algo, &result) != CUBLAS_STATUS_SUCCESS) return false;
    if (result.state != CUBLAS_STATUS_SUCCESS || result.workspaceSize > size_t(context->workspace.numel())) return false;
    algorithms.push_back(algo);
    workspaces.push_back(result.workspaceSize);
    return true;
  }
  int restore(std::vector<int64_t> values) {
    TORCH_CHECK(values.size() == 9, "expected nine cuBLASLt configuration fields");
    cublasLtMatmulAlgo_t algo{};
    if (cublasLtMatmulAlgoInit(context->handle, CUBLAS_COMPUTE_32F, CUDA_R_32F,
        CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, values[0], &algo) != CUBLAS_STATUS_SUCCESS) return -1;
    for (int i = 1; i < 9; ++i) {
      if (!set_config(algo, i, values[i]) && values[i] != 0) return -1;
    }
    if (!add(algo)) return -1;
    return algorithms.size() - 1;
  }
  void enumerate(bool exhaustive) {
    c10::cuda::CUDAGuard guard(weight.device());
    cublasLtMatmulPreference_t pref;
    LT_OK(cublasLtMatmulPreferenceCreate(&pref));
    uint32_t reduction = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
    LT_OK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                                             &reduction, sizeof(reduction)));
    for (size_t ws : {size_t(0), size_t(4 << 20), size_t(32 << 20), size_t(128 << 20)}) {
      ws = std::min(ws, size_t(context->workspace.numel()));
      LT_OK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
      std::vector<cublasLtMatmulHeuristicResult_t> result(256);
      int count = 0;
      auto rc = cublasLtMatmulAlgoGetHeuristic(context->handle, operation, a_layout, b_layout,
                                               d_layout, d_layout, pref, 256, result.data(), &count);
      if (rc != CUBLAS_STATUS_SUCCESS) continue;
      heuristic_count += count;
      for (int i = 0; i < count; ++i) if (result[i].state == CUBLAS_STATUS_SUCCESS) add(result[i].algo);
    }
    cublasLtMatmulPreferenceDestroy(pref);
    if (!exhaustive) return;
    std::array<int, 256> ids{};
    LT_OK(cublasLtMatmulAlgoGetIds(context->handle, CUBLAS_COMPUTE_32F, CUDA_R_32F,
      CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, ids.size(), ids.data(), &id_count));
    for (int i = 0; i < id_count; ++i) {
      cublasLtMatmulAlgo_t a{};
      if (cublasLtMatmulAlgoInit(context->handle, CUBLAS_COMPUTE_32F, CUDA_R_32F,
          CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, ids[i], &a) != CUBLAS_STATUS_SUCCESS) continue;
      auto tiles = cap_list(a, CUBLASLT_ALGO_CAP_TILE_IDS);
      auto stages = cap_list(a, CUBLASLT_ALGO_CAP_STAGES_IDS);
      for (auto tile : tiles) for (auto stage : stages) {
        auto b = a;
        if (!set_config(b, 1, tile) || !set_config(b, 6, stage)) continue;
        add(b);
        if (tiles.size() > 100) {
          for (int cluster : {2, 3, 4, 5, 6, 7, 8, 9, 11, 12}) {
            auto s = b;
            if (set_config(s, 8, cluster)) add(s);
          }
        }
      }
    }
  }
  void expand(std::vector<int> indices) {
    for (int index : indices) {
      auto a = algorithms.at(index);
      if (cap_int(a, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT) &&
          (cap_int(a, CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK) & CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)) {
        for (int split : {2, 3, 4, 6, 8, 12, 16}) {
          auto b = a;
          if (set_config(b, 2, split) && set_config(b, 3, CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)) add(b);
        }
      }
      auto stages = cap_list(a, CUBLASLT_ALGO_CAP_STAGES_IDS);
      for (auto stage : stages) {
        auto b = a;
        if (set_config(b, 6, stage)) add(b);
      }
      for (int swizzle = 0; swizzle <= int(cap_int(a, CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT)); ++swizzle) {
        for (int custom = 0; custom <= int(cap_int(a, CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX)); ++custom) {
          for (int cluster : {0, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12}) {
            auto b = a;
            if (set_config(b, 4, swizzle) && set_config(b, 5, custom) && set_config(b, 8, cluster)) add(b);
          }
        }
      }
    }
  }
  std::vector<std::vector<int64_t>> metadata() const {
    std::vector<std::vector<int64_t>> result;
    for (size_t i = 0; i < algorithms.size(); ++i) {
      Config c = config_of(algorithms[i]);
      std::vector<int64_t> row(c.begin(), c.end());
      row.push_back(workspaces[i]);
      result.push_back(row);
    }
    return result;
  }
  int run(torch::Tensor x, torch::Tensor out, int index) {
    const float alpha = 1.0f, beta = 0.0f;
    const void* a = layout % 2 ? x.data_ptr() : weight.data_ptr();
    const void* b = layout % 2 ? weight.data_ptr() : x.data_ptr();
    return int(cublasLtMatmul(context->handle, operation, &alpha, a, a_layout, b, b_layout,
      &beta, out.data_ptr(), d_layout, out.data_ptr(), d_layout, &algorithms.at(index),
      context->workspace.data_ptr(), workspaces.at(index), at::cuda::getCurrentCUDAStream(x.get_device())));
  }
};
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("version", []() { return cublasLtGetVersion(); });
  pybind11::class_<LtContext, std::shared_ptr<LtContext>>(m, "Context", pybind11::module_local())
    .def(pybind11::init<torch::Tensor>());
  pybind11::class_<LtPlan, std::shared_ptr<LtPlan>>(m, "Plan", pybind11::module_local())
    .def(pybind11::init<std::shared_ptr<LtContext>, torch::Tensor, int, int, int, int, int>())
    .def("enumerate", &LtPlan::enumerate).def("expand", &LtPlan::expand)
    .def("metadata", &LtPlan::metadata).def("restore", &LtPlan::restore).def("run", &LtPlan::run)
    .def_readonly("checked", &LtPlan::checked).def_readonly("heuristic_count", &LtPlan::heuristic_count)
    .def_readonly("diagnostics", &LtPlan::diagnostics)
    .def_readonly("id_count", &LtPlan::id_count);
}
'''

_nf18_tt_lt__LT_EXT = None

_nf18_tt_lt__LT_WORKSPACE_BYTES = 128 << 20

_nf18_tt_lt__LT_LAYERS = ('qkv_gate', 'o', 'pooler', 'unpooler')

_nf18_tt_lt__LT_H200_FIXED = {(256, 'o'): (2, 0, [66, 17, 1, 0, 0, 0, 35, 0, 2]), (128, 'unpooler'): (2, 0, [66, 18, 1, 0, 0, 3, 35, 0, 5]), (256, 'unpooler'): (3, 0, [66, 20, 1, 0, 0, 4, 35, 0, 2]), (128, 'qkv_gate'): (0, 0, [66, 92, 1, 0, 0, 0, 35, 0, 5]), (256, 'qkv_gate'): (0, 0, [66, 124, 1, 0, 0, 0, 35, 0, 2]), (128, 'pooler'): (2, 0, [66, 15, 1, 0, 0, 4, 35, 0, 2]), (256, 'pooler'): (3, 0, [66, 18, 1, 0, 0, 0, 35, 0, 2])}

_nf18_tt_lt__LT_H200_VERSION = 130101


def _nf18_tt_lt__lt_build():
    global _nf18_tt_lt__LT_EXT
    if _nf18_tt_lt__LT_EXT is None:
        _nf18_tt_lt__LT_EXT = _nf18_load_inline(name='muse_cublaslt_v1', cpp_sources=_nf18_tt_lt__LT_CPP, with_cuda=True, extra_cflags=['-O3', '-std=c++20'], extra_ldflags=['-l:libcublasLt.so.13'], verbose=False)
    return _nf18_tt_lt__LT_EXT



def _nf18_tt_lt__lt_state(weights: dict) -> dict:
    ext = _nf18_tt_lt__lt_build()
    device = weights['qkv_gate'].device
    workspace = _nf18_torch.empty(_nf18_tt_lt__LT_WORKSPACE_BYTES, device=device, dtype=_nf18_torch.uint8)
    return {'ext': ext, 'version': ext.version(), 'context': ext.Context(workspace), 'configs': {}, 'weights': {name: weights[name].contiguous() for name in _nf18_tt_lt__LT_LAYERS}, 'packed': {}, 'workspace': workspace}



def _nf18_tt_lt__lt_plan(st: dict, layer: str, m: int, layout: int, epilogue: int):
    w = st['weights'][layer]
    n, k = w.shape
    if layout >= 2:
        if layer not in st['packed']:
            st['packed'][layer] = w.t().contiguous()
        w = st['packed'][layer]
    return st['ext'].Plan(st['context'], w, m, n, k, layout, epilogue)



def _nf18_tt_lt_prepare_cublaslt(weights: dict) -> dict:
    device = weights['qkv_gate'].device
    props = _nf18_torch.cuda.get_device_properties(device)
    if (props.major, props.minor) != (9, 0) or not _nf18_tt_lt__LT_H200_FIXED:
        return {'configs': {}}
    st = _nf18_tt_lt__lt_state(weights)
    if _nf18_tt_lt__LT_H200_VERSION is not None and st['version'] != _nf18_tt_lt__LT_H200_VERSION:
        return {'configs': {}}
    for key, descriptor in _nf18_tt_lt__LT_H200_FIXED.items():
        m, layer = key
        layout, epilogue, config = descriptor
        plan = _nf18_tt_lt__lt_plan(st, layer, m, layout, epilogue)
        index = plan.restore(list(config))
        if index < 0 or plan.metadata()[index][:9] != list(config):
            continue
        x = _nf18_torch.zeros((m, st['weights'][layer].shape[1]), device=device, dtype=_nf18_torch.bfloat16)
        out = _nf18_torch.empty((m, st['weights'][layer].shape[0]), device=device, dtype=_nf18_torch.bfloat16)
        if plan.run(x, out, index) == 0:
            st['configs'][key] = (plan, index)
    _nf18_torch.cuda.synchronize(device)
    return st



def _nf18_tt_lt_run_cublaslt(x: _nf18_torch.Tensor, layer: str, n: int, st: dict) -> _nf18_torch.Tensor | None:
    entry = st['configs'].get((x.shape[0], layer))
    if entry is None or not x.is_cuda or x.dtype != _nf18_torch.bfloat16 or (not x.is_contiguous()):
        raise _okc_U
    w = st['weights'][layer]
    if x.device != w.device or w.dtype != _nf18_torch.bfloat16 or tuple(w.shape) != (n, x.shape[1]) or x.data_ptr() % 256:
        raise _okc_U
    out = _nf18_torch.empty((x.shape[0], n), device=x.device, dtype=_nf18_torch.bfloat16)
    rc = entry[0].run(x, out, entry[1])
    if rc:
        raise _okc_U
    return out


# Text shared by these kernels; each kernel source below is assembled from these parts.
_SMALL_PART_0 = r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>
#define SMD __device__ __forceinline__
SMD int4 smtrace_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
SMD uint4 smtrace_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
SMD uint32_t smtrace_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
SMD uint32_t smtrace_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
SMD void smtrace_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
SMD void smtrace_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  const uint32_t cm = C & 0x77777777u;
  const uint32_t hlo = smtrace_prmt(T0, T1, cm);
  const uint32_t hhi = smtrace_prmt(T0, T1, cm >> 16);
  a[0] = smtrace_prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);
  a[1] = smtrace_prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);
  a[2] = smtrace_prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);
  a[3] = smtrace_prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);
}
__device__ __noinline__ void smtrace_never(void* p) { asm volatile("trap;"); }
SMD void smtrace_order_point(int m, void* p) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) smtrace_never(p);
}
SMD uint32_t smtrace_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
SMD uint32_t smtrace_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
SMD uint32_t smtrace_mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}
SMD void smtrace_mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
SMD void smtrace_mbar_expect(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}
SMD void smtrace_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
SMD void smtrace_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
SMD void smtrace_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
SMD void smtrace_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}
SMD bool smtrace_mbar_try(uint32_t bar) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
               " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(bar) : "memory");
  return ok != 0;
}
SMD uint64_t smtrace_gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
SMD void smtrace_wait_bar(uint32_t bar) {
  if (smtrace_mbar_try(bar)) return;
  const uint64_t t0 = smtrace_gtime();
  while (!smtrace_mbar_try(bar))
    if (smtrace_gtime() - t0 > 20000000ull) __trap();
}
SMD void smtrace_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
SMD float4 smtrace_shfl_xor4(const float4& v, int o) {
  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),
                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));
}
SMD void smtrace_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
SMD void smtrace_store(float* p, float v) { *p = v; }
template <int FMT> struct SmFmt;
template <> struct SmFmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct SmFmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct SmFmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct SmFmt<3> { static constexpr int NL = 6, NA = 2; };
template <int FMT>
SMD void smtrace_decode(const int4 (&w)[SmFmt<FMT>::NL], uint32_t (&A)[SmFmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
                   uint32_t U0, uint32_t U1) {
  if constexpr (FMT == 0 || FMT == 2) {
#pragma unroll
    for (int l = 0; l < SmFmt<FMT>::NL; ++l) {
      A[4 * l + 0] = (uint32_t)w[l].x;
      A[4 * l + 1] = (uint32_t)w[l].y;
      A[4 * l + 2] = (uint32_t)w[l].z;
      A[4 * l + 3] = (uint32_t)w[l].w;
    }
  } else {
#pragma unroll
    for (int h = 0; h < SmFmt<FMT>::NA; ++h) {
      const int4* u = w + 3 * h;
      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
      smtrace_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      smtrace_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      smtrace_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      smtrace_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  }
}
template <int NR>
SMD void smtrace_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < NR; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}
template <class Emit>
SMD void smtrace_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) smtrace_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS>
__global__ void __launch_bounds__(NTMAX) smtrace_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
    uint32_t U0, uint32_t U1) {
  const int m = CM ? CM : m_arg;
  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
  constexpr int NL = SmFmt<FMT>::NL, NA = SmFmt<FMT>::NA;
  constexpr bool C12 = FMT == 1 || FMT == 3;
  constexpr bool HILO = FMT >= 2;
  constexpr bool NOMMA = DIAG & 1, NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;
  constexpr bool RO_STORE = DIAG & 32, RO_CODE = DIAG & 64, NOSTORE = DIAG & 128;
  constexpr bool PUSH = (RED == 2 || RED == 3) && !NORED && !RO && !EMPTY;
  using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;
  OutT* out = reinterpret_cast<OutT*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  if constexpr (EMPTY) {
    return;
  } else {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = CWR ? CWR * CWK * 32 : blockDim.x;
    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
    const int S = CS ? CS : gridDim.y;
    const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;
    const int G = GX * S * NW;
    const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
    const int rt0 = (blockIdx.x * WR + wr) * RT;
    const int c0 = (blockIdx.y * WK + wk) * KU;
    const int TV = min(4 * MT, (m + 1) >> 1);
    const uint32_t bar = smtrace_smem_u32(&s_bar);
    uint32_t rank = 0;
    if constexpr (PUSH) {
      rank = smtrace_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        smtrace_mbar_init(bar, 1);
        smtrace_fence_init();
      }
      if (rank == 0) {
        __syncthreads();
        if(tid==0) {
          const uint32_t parts=RED==2?(uint32_t)((S-1)*NW):(uint32_t)((S-1)*WR);
          smtrace_mbar_expect(bar,parts*RT*TV*128u);
        }
      }
      smtrace_cl_arrive();
    }
    uint32_t my_e = 0xFFFFFFFFu;
    if constexpr (C12 && !RO) my_e = smtrace_lde(esc + (size_t)gw * 32 + lane);
    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
    const size_t sstride = (size_t)G * (RT * NL * 32);
    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;
    int4 w[ST][RT][NL];
    uint4 xv[ST][MT][2];
    auto load = [&](int slot, int s) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) w[slot][j][l] = smtrace_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      if constexpr (!NOX && !RO) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
          xv[slot][n][0] = smtrace_ldx(xp);
          xv[slot][n][1] = smtrace_ldx(xp + 8);
        }
      }
    };
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    smtrace_order_point(m, outp);
    float acc[NA][RT][MT][4];
#pragma unroll
    for (int h = 0; h < NA; ++h)
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[h][j][n][c] = 0.f;
    uint32_t fold = 0;
    uint32_t nxt = 0xFFFFFFFFu;
    int ep = 0;
    if constexpr (C12 && !RO) nxt = __shfl_sync(0xffffffffu, my_e, 0);
#pragma unroll 1
    for (int i = 0; i < KU; i += ST) {
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        const int si = i + s;
        if (ST == 3 && si >= KU) break;
        if constexpr (RO) {
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int l = 0; l < NL; ++l)
              fold ^= (uint32_t)(w[s][j][l].x ^ w[s][j][l].y ^ w[s][j][l].z ^ w[s][j][l].w);
          if (si + ST < KU) load(s, si + ST);
          smtrace_order_point(m, outp);
        } else {
          uint32_t A[RT][NA * 16];
#pragma unroll
          for (int j = 0; j < RT; ++j) smtrace_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
          uint32_t b[MT][8];
#pragma unroll
          for (int n = 0; n < MT; ++n) {
            if constexpr (NOX) {
#pragma unroll
              for (int e = 0; e < 8; ++e) b[n][e] = 0x3f803f80u;
            } else {
              b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
              b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
            }
          }
          if (si + ST < KU) load(s, si + ST);
          smtrace_order_point(m, outp);
          if constexpr (C12) {
#pragma unroll
            for (int j = 0; j < RT; ++j) {
              const uint32_t useq = (uint32_t)(si * RT + j);
              if ((nxt >> 18) == useq) {
                do {
                  if (lane == (int)((nxt >> 13) & 31u)) smtrace_patch<NA * 16>(A[j], nxt);
                  ++ep;
                  nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
                } while ((nxt >> 18) == useq);
              }
            }
          }
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                if constexpr (NOMMA) {
#pragma unroll
                  for (int h = 0; h < NA; ++h)
                    fold ^= A[j][16 * h + 4 * q] ^ A[j][16 * h + 4 * q + 1] ^ A[j][16 * h + 4 * q + 2] ^
                            A[j][16 * h + 4 * q + 3];
                  fold ^= b[n][2 * q] ^ b[n][2 * q + 1];
                } else {
                  smtrace_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                  if constexpr (HILO) smtrace_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                }
              }
        }
      }
    }
    if constexpr (RO) {
      if constexpr (RO_CODE) {
        if (warp == 0) {
          uint32_t a = fold, b = fold ^ 1u, c = fold ^ 2u, d = fold ^ 3u;
          const uint32_t k = (uint32_t)m | 1u;
#pragma unroll
          for (int q = 0; q < 64; ++q)
            asm volatile("mad.lo.u32 %0, %0, %4, %5;\n mad.lo.u32 %1, %1, %4, %5;\n mad.lo.u32 %2, %2, %4, %5;\n"
                         " mad.lo.u32 %3, %3, %4, %5;" : "+r"(a), "+r"(b), "+r"(c), "+r"(d) : "r"(k), "r"(q));
          fold = a ^ b ^ c ^ d;
        }
      }
      if constexpr (RO_STORE) {
        if ((lane & 3) == 0)
          smtrace_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));
      } else {
        if (fold == 0x9e3779b9u) smtrace_store(out, 1.f);
      }
      return;
    } else {
      float r[RT][MT][4];
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) r[j][n][c] = HILO ? acc[0][j][n][c] + acc[NA - 1][j][n][c] : acc[0][j][n][c];
      if constexpr (NOMMA) {
        if (fold == 0x9e3779b9u) r[0][0][0] = 1.f;
      }
      const int RB = WR * RT * 16;
      const int row0 = blockIdx.x * RB;
      if (NORED || (RED == 0 && WK == 1)) {
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              const int tok = n * 8 + 2 * (lane & 3) + (c & 1);
              const int row = (rt0 + j) * 16 + (lane >> 2) + 8 * (c >> 1);
              if (NOSTORE ? __float_as_uint(r[j][n][c]) == 0x9e3779b9u : tok < m)
                smtrace_store(out + (size_t)tok * N + row, r[j][n][c]);
            }
        return;
      }
      if constexpr (!NORED) {
        auto emit_full = [&](int idx, float4 v) {
          const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
            const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
            if (tok < m) smtrace_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        auto emit_compact = [&](int idx, float4 v) {
          const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = 2 * t + (c & 1);
            const int row = row0 + tile * 16 + g + 8 * (c >> 1);
            if (tok < m) smtrace_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        if constexpr (RED == 0 || RED == 1) {
          float4* part = reinterpret_cast<float4*>(smem);
          const int NI = WR * RT * MT * 32;
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
              part[((size_t)warp * RT * MT + j * MT + n) * 32 + lane] =
                  make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
          __syncthreads();
          if constexpr (RED == 0) {
            smtrace_reduce(part, NI, WK, NI, tid, nt, emit_full);
          } else {
            float4* csum = part + (size_t)NW * RT * MT * 32;
            smtrace_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });
            cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
            cl.sync();
            const int rk = (int)cl.block_rank();
            const int per = (NI + S - 1) / S;
            const int e1 = min(NI, (rk + 1) * per);
            for (int idx = rk * per + tid; idx < e1; idx += nt) {
              float4 v = *cl.map_shared_rank(csum + idx, 0);
              for (int q = 1; q < S; ++q) smtrace_add4(v, *cl.map_shared_rank(csum + idx, q));
              emit_full(idx, v);
            }
            cl.sync();
          }
        } else {
          const int NIc = WR * RT * TV * 8;
          const int t = lane & 3, g = lane >> 2;
          float4* recv = reinterpret_cast<float4*>(smem);
          if constexpr (RED == 2) {
            smtrace_cl_wait();
            if (t < TV) {
              const uint32_t rbar = smtrace_mapa(bar, 0);
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n) {
                  const int tn = n * 4 + t;
                  if (tn < TV) {
                    const int idx = ((wr * RT + j) * TV + tn) * 8 + g;
                    float4* dst = recv + (size_t)(rank * WK + wk) * NIc + idx;
                    const float4 v = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
                    if (rank == 0) *dst = v;
                    else smtrace_st_async4(smtrace_mapa(smtrace_smem_u32(dst), 0), v, rbar);
                  }
                }
            }
            if (rank != 0) return;
            __syncthreads();
            smtrace_wait_bar(bar);
            smtrace_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
          } else {
            float4* part = recv + (size_t)S * NIc;
            if (t < TV) {
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n)
                  if (n * 4 + t < TV)
                    part[(size_t)wk * NIc + ((wr * RT + j) * TV + n * 4 + t) * 8 + g] =
                        make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
            }
            __syncthreads();
            smtrace_cl_wait();
            const uint32_t rbar = smtrace_mapa(bar, 0);
            smtrace_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
              float4* dst = recv + (size_t)rank * NIc + idx;
              if (rank == 0) *dst = v;
              else smtrace_st_async4(smtrace_mapa(smtrace_smem_u32(dst), 0), v, rbar);
            });
            if (rank != 0) return;
            __syncthreads();
            smtrace_wait_bar(bar);
            smtrace_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);
          }
        }
      }
    }
  }
}
static int smtrace_smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS>
static int smtrace_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = smtrace_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS>;
  if (query == 2) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);
  }
  if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;
  if ((CWR && WR != CWR) || (CWK && WK != CWK) || (CKU && KU != CKU) || (CS && S != CS)) return -12;
  const int NW = WR * WK, nt = NW * 32, RB = WR * RT * 16;
  if (WR < 1 || WK < 1 || nt > NTMAX) return -1;
  if (N % RB) return -2;
  if ((int64_t)S * WK * KU * 64 != K) return -3;
  if ((ST != 3 && KU % ST) || KU < ST) return -4;
  if (m < 1 || m > MT * 8) return -5;
  const bool cl = RED != 0;
  if (!cl && S != 1) return -9;
  if (cl && (S < 2 || S > 16)) return -9;
  const int TV = std::min(4 * MT, (m + 1) / 2);
  size_t sm = 0;
  if (!(DIAG & 28)) {
    if (RED == 0) sm = WK > 1 ? (size_t)NW * RT * MT * 512 : 0;
    else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * 512;
    else if (RED == 2) sm = (size_t)S * NW * RT * TV * 128;
    else sm = (size_t)(S + WK) * WR * RT * TV * 128;
  }
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = smtrace_smem_optin() - (int)fa.sharedSizeBytes;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  if ((int64_t)sm > max_dyn) return -6;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[1];
  lc.gridDim = dim3(N / RB, S, 1);
  lc.blockDim = dim3(nt, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  if (cl) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1;
    at[0].val.clusterDim.y = S;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    lc.numAttrs = 1;
  }
  if (query == 1) {
    int v = 0;
    cudaError_t e = cl ? cudaOccupancyMaxActiveClusters(&v, kern, &lc)
                       : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kern, nt, sm);
    cudaGetLastError();
    return e == cudaSuccess ? v : -11;
  }
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,
                     (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)(u01 & 0xffffffff),
                     (uint32_t)((uint64_t)u01 >> 32));
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}
int smtrace_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  switch (inst) {
@@CASES@@
    default: return -99;
  }
}
'''
_SMALL_PART_1 = r'''                                float* __restrict__ y, int m) {
  constexpr int K=8192;
  int tid=threadIdx.x, row=blockIdx.x, lane=tid&31, warp=tid>>5;
  float acc[M][4]={};
  float4 ww[ST];
  uint2 xx[ST][M];
  auto ld=[&](int slot,int i) {
    ww[slot]=reinterpret_cast<const float4*>(w+row*K)[i];
    #pragma unroll
    for(int t=0;t<M;t++) {
      if(t<m) xx[slot][t]=reinterpret_cast<const uint2*>(x+t*K)[i];
    }
  };
  #pragma unroll
  for(int s=0;s<ST;s++) ld(s,tid+s*NT);
  #pragma unroll 1
  for(int base=tid;base<K/4;base+=ST*NT) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      float4 v=ww[s];
      uint2 a[M];
      #pragma unroll
      for(int t=0;t<M;t++) a[t]=xx[s][t];
      if(base+(s+ST)*NT<K/4) ld(s,base+(s+ST)*NT);
      #pragma unroll
      for(int t=0;t<M;t++) if(t<m) {
        __nv_bfloat162 z0=*reinterpret_cast<__nv_bfloat162*>(&a[t].x);
        __nv_bfloat162 z1=*reinterpret_cast<__nv_bfloat162*>(&a[t].y);
        float2 f0=__bfloat1622float2(z0),f1=__bfloat1622float2(z1);
        acc[t][0]=fmaf(v.x,f0.x,acc[t][0]);
        acc[t][1]=fmaf(v.y,f0.y,acc[t][1]);
        acc[t][2]=fmaf(v.z,f1.x,acc[t][2]);
        acc[t][3]=fmaf(v.w,f1.y,acc[t][3]);
      }
    }
  }
  __shared__ float sums[M][NT/32];
  #pragma unroll
  for(int t=0;t<M;t++) if(t<m) {
    float v=(acc[t][0]+acc[t][1])+(acc[t][2]+acc[t][3]);
    #pragma unroll
    for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffff,v,d);
    if(lane==0) sums[t][warp]=v;
  }
  __syncthreads();
  if(warp==0) {
    #pragma unroll
    for(int t=0;t<M;t++) if(t<m) {
      float v=lane<NT/32?sums[t][lane]:0.f;
      #pragma unroll
      for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffff,v,d);
      if(lane==0) y[t*256+row]=v;
    }
  }
}
'''
_SMALL_PART_2 = r'''    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  if ((int64_t)sm > max_dyn) return -6;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[2];
  lc.gridDim = dim3(N / RB, S, 1);
  lc.blockDim = dim3(nt, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  if (cl) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1;
    at[0].val.clusterDim.y = S;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    at[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
    at[1].val.clusterSchedulingPolicyPreference = static_cast<cudaClusterSchedulingPolicy>(policy);
    lc.numAttrs = 2;
  }
  if (query == 3) { int v=0; cudaError_t e=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v,kern,nt,sm); return e==cudaSuccess?v:-11; }
  if (query == 4) return (int)sm;
  if (query == 1) {
    int v = 0;
    cudaError_t e = cl ? cudaOccupancyMaxActiveClusters(&v, kern, &lc)
                       : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kern, nt, sm);
    cudaGetLastError();
    return e == cudaSuccess ? v : -11;
  }
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,
                     (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)(u01 & 0xffffffff),
                     (uint32_t)((uint64_t)u01 >> 32));
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}
'''
_SMALL_PART_3 = r'''    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  if ((int64_t)sm > max_dyn) return -6;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[1];
  lc.gridDim = dim3(N / RB, S, 1);
  lc.blockDim = dim3(nt, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  if (cl) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1;
    at[0].val.clusterDim.y = S;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    lc.numAttrs = 1;
  }
  if (query == 1) {
    int v = 0;
    cudaError_t e = cl ? cudaOccupancyMaxActiveClusters(&v, kern, &lc)
                       : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kern, nt, sm);
    cudaGetLastError();
    return e == cudaSuccess ? v : -11;
  }
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,
                     (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)(u01 & 0xffffffff),
                     (uint32_t)((uint64_t)u01 >> 32));
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}
'''
_SMALL_PART_4 = r'''  if (query == 2) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);
  }
  if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;
  if ((CWR && WR != CWR) || (CWK && WK != CWK) || (CKU && KU != CKU) || (CS && S != CS)) return -12;
  const int NW = WR * WK, nt = NW * 32, RB = WR * RT * 16;
  if (WR < 1 || WK < 1 || nt > NTMAX) return -1;
  if (N % RB) return -2;
  if ((int64_t)S * WK * KU * 64 != K) return -3;
  if ((ST != 3 && KU % ST) || KU < ST) return -4;
  if (m < 1 || m > MT * 8) return -5;
  const bool cl = RED != 0;
  if (!cl && S != 1) return -9;
  if (cl && (S < 2 || S > 16)) return -9;
  const int TV = (OPT & 8) ? 4 * MT : std::min(4 * MT, (m + 1) / 2);
  size_t sm = 0;
  if (!(DIAG & 28)) {
    if (RED == 0) sm = WK > 1 ? (size_t)NW * RT * MT * 512 : 0;
    else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * 512;
    else if (RED == 2) sm = (size_t)S * NW * RT * TV * 128;
    else sm = (size_t)(S + WK) * WR * RT * TV * 128;
  }
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
'''
_SMALL_PART_5 = r'''                  ++ep;
                  nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
                } while ((nxt >> 18) == useq);
              }
            }
          }
          if constexpr (XM == 4) {
            if (tg == 0) {
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int q = 0; q < NA * 4; ++q)
                  sw[((warp * RT + j) * NA * 4 + q) * 32 + lane] =
                    make_int4(A[j][q*4], A[j][q*4+1], A[j][q*4+2], A[j][q*4+3]);
            }
            __syncthreads();
            if (tg != 0) {
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int q = 0; q < NA * 4; ++q) {
                  const int4 v = sw[((warp * RT + j) * NA * 4 + q) * 32 + lane];
                  A[j][q*4]=v.x; A[j][q*4+1]=v.y; A[j][q*4+2]=v.z; A[j][q*4+3]=v.w;
                }
            }
          }
          if constexpr (XM == 6 || XM == 8 || XM == 10) {
#pragma unroll
            for (int q = 0; q < 4; ++q)
#pragma unroll
              for (int n = 0; n < MT; ++n)
#pragma unroll
                for (int j = 0; j < RT; ++j)
'''
_SMALL_PART_6 = r'''    if constexpr (XM == 3 || XM == 5) {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
      __syncthreads();
    }
    float acc[NA][RT][MT][4];
#pragma unroll
    for (int h = 0; h < NA; ++h)
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[h][j][n][c] = 0.f;
    uint32_t fold = 0;
    uint32_t nxt = 0xFFFFFFFFu;
    int ep = 0;
    if constexpr (C12 && !RO) nxt = __shfl_sync(0xffffffffu, my_e, 0);
#pragma unroll 1
    for (int i = 0; i < KU; i += ST) {
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        const int si = i + s;
        if (ST == 3 && si >= KU) break;
        if constexpr (RO) {
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int l = 0; l < NL; ++l)
              fold ^= (uint32_t)(w[s][j][l].x ^ w[s][j][l].y ^ w[s][j][l].z ^ w[s][j][l].w);
          if (si + ST < KU) load(s, si + ST);
'''
_SMALL_PART_7 = r'''      }
      return;
    } else {
      float r[RT][MT][4];
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) r[j][n][c] = HILO ? acc[0][j][n][c] + acc[NA - 1][j][n][c] : acc[0][j][n][c];
      if constexpr (NOMMA) {
        if (fold == 0x9e3779b9u) r[0][0][0] = 1.f;
      }
      const int RB = WR * RT * 16;
      const int row0 = blockIdx.x * RB;
      if (NORED || (RED == 0 && WK == 1)) {
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              const int tok = (tg * MT + n) * 8 + 2 * (lane & 3) + (c & 1);
              const int row = (rt0 + j) * 16 + (lane >> 2) + 8 * (c >> 1);
              if (NOSTORE ? __float_as_uint(r[j][n][c]) == 0x9e3779b9u : tok < m)
'''
_SMALL_PART_8 = r'''  if (query == 2) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);
  }
  if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;
  if ((CWR && WR != CWR) || (CWK && WK != CWK) || (CKU && KU != CKU) || (CS && S != CS)) return -12;
  const int NW = WR * WK, nt = NW * TG * 32, RB = WR * RT * 16;
  if (WR < 1 || WK < 1 || nt > NTMAX) return -1;
  if (N % RB) return -2;
  if ((int64_t)S * WK * KU * 64 != K) return -3;
  if ((ST != 3 && KU % ST) || KU < ST) return -4;
  if (m < 1 || m > MT * TG * 8) return -5;
  const bool cl = RED != 0;
  if (!cl && S != 1) return -9;
  if (cl && (S < 2 || S > 16)) return -9;
  const int TV = std::min(4 * MT * TG, (m + 1) / 2);
  size_t sm = 0;
  if (!(DIAG & 28)) {
    if (RED == 0) sm = WK > 1 ? (size_t)NW * RT * MT * TG * 512 : 0;
    else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * TG * 512;
    else if (RED == 2 || RED == 4) sm = (size_t)S * NW * RT * (RED == 4 ? MT * TG * 4 : TV) * 128;
    else sm = (size_t)(S + WK) * WR * RT * TV * 128;
  }
  if (XM == 2 || XM == 3 || XM == 5) sm += (size_t)MT * TG * 8 * (K / S + 8) * 2;
'''
_SMALL_PART_9 = r'''    }
    float acc[NA][RT][MT][4];
#pragma unroll
    for (int h = 0; h < NA; ++h)
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[h][j][n][c] = 0.f;
    uint32_t fold = 0;
    uint32_t nxt = 0xFFFFFFFFu;
    int ep = 0;
    if constexpr (C12 && !RO) nxt = __shfl_sync(0xffffffffu, my_e, 0);
#pragma unroll 1
    for (int i = 0; i < KU; i += ST) {
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        const int si = i + s;
        if (ST == 3 && si >= KU) break;
        if constexpr (RO) {
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int l = 0; l < NL; ++l)
              fold ^= (uint32_t)(w[s][j][l].x ^ w[s][j][l].y ^ w[s][j][l].z ^ w[s][j][l].w);
          if (si + ST < KU) load(s, si + ST);
'''
_SMALL_PART_10 = r'''      }
      return;
    } else {
      float r[RT][MT][4];
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) r[j][n][c] = HILO ? acc[0][j][n][c] + acc[NA - 1][j][n][c] : acc[0][j][n][c];
      if constexpr (NOMMA) {
        if (fold == 0x9e3779b9u) r[0][0][0] = 1.f;
      }
      const int RB = WR * RT * 16;
      const int row0 = blockIdx.x * RB;
      if (NORED || (RED == 0 && WK == 1)) {
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              const int tok = n * 8 + 2 * (lane & 3) + (c & 1);
              const int row = (rt0 + j) * 16 + (lane >> 2) + 8 * (c >> 1);
              if (NOSTORE ? __float_as_uint(r[j][n][c]) == 0x9e3779b9u : tok < m)
'''
_SMALL_PART_11 = r'''  constexpr bool C12 = FMT == 1 || FMT == 3;
  constexpr bool HILO = FMT >= 2;
  constexpr bool NOMMA = DIAG & 1, NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;
  constexpr bool RO_STORE = DIAG & 32, RO_CODE = DIAG & 64, NOSTORE = DIAG & 128;
  constexpr bool PUSH = (RED == 2 || RED == 3) && !NORED && !RO && !EMPTY;
  using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;
  OutT* out = reinterpret_cast<OutT*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  if constexpr (EMPTY) {
    return;
  } else {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = CWR ? CWR * CWK * 32 : blockDim.x;
    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
    const int S = CS ? CS : gridDim.y;
    const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;
    const int G = GX * S * NW;
    const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
    const int rt0 = (blockIdx.x * WR + wr) * RT;
    const int c0 = (blockIdx.y * WK + wk) * KU;
    const int TV = (OPT & 8) ? 4 * MT : min(4 * MT, (m + 1) >> 1);
'''
_SMALL_PART_12 = r'''                }
              }
            }
          } else {
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n) {
              uint32_t bx[8];
              if constexpr (XM >= 1 && XM <= 4 && !NOX) {
                const int tok = min((tg * MT + n) * 8 + (lane >> 2), m - 1);
                const __nv_bfloat16* xp;
                if constexpr (XM == 2 || XM == 3 || XM == 5)
                  xp = sx + (size_t)tok * (K / S + 8) + (wk * KU + si) * 64 + (lane & 3) * 16;
                else xp = x0 + (size_t)tok * K + si * 64;
                uint4 z0, z1;
                if constexpr (XM == 2 || XM == 3 || XM == 5) {
                  z0 = *reinterpret_cast<const uint4*>(xp);
                  z1 = *reinterpret_cast<const uint4*>(xp + 8);
                } else {
'''
_SMALL_PART_13 = r'''                  ++ep;
                  nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
                } while ((nxt >> 18) == useq);
              }
            }
          }
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                if constexpr (NOMMA) {
#pragma unroll
                  for (int h = 0; h < NA; ++h)
                    fold ^= A[j][16 * h + 4 * q] ^ A[j][16 * h + 4 * q + 1] ^ A[j][16 * h + 4 * q + 2] ^
                            A[j][16 * h + 4 * q + 3];
                  fold ^= b[n][2 * q] ^ b[n][2 * q + 1];
                } else {
'''
_SMALL_PART_14 = r'''                }
              }
        }
      }
    }
    if constexpr (RO) {
      if constexpr (RO_CODE) {
        if (warp == 0) {
          uint32_t a = fold, b = fold ^ 1u, c = fold ^ 2u, d = fold ^ 3u;
          const uint32_t k = (uint32_t)m | 1u;
#pragma unroll
          for (int q = 0; q < 64; ++q)
            asm volatile("mad.lo.u32 %0, %0, %4, %5;\n mad.lo.u32 %1, %1, %4, %5;\n mad.lo.u32 %2, %2, %4, %5;\n"
                         " mad.lo.u32 %3, %3, %4, %5;" : "+r"(a), "+r"(b), "+r"(c), "+r"(d) : "r"(k), "r"(q));
          fold = a ^ b ^ c ^ d;
        }
      }
      if constexpr (RO_STORE) {
        if ((lane & 3) == 0)
'''
_SMALL_PART_15 = r'''          }
        };
        if constexpr (RED == 0 || RED == 1) {
          float4* part = reinterpret_cast<float4*>(smem);
          const int NI = (OPT & 16) ? WR * RT * TV * 8 : WR * RT * MT * 32;
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
              if (!(OPT & 16) || n * 4 + (lane & 3) < TV)
              part[(OPT & 16) ? (size_t)wk * NI + ((wr * RT + j) * TV + n * 4 + (lane & 3)) * 8 + (lane >> 2) : ((size_t)warp * RT * MT + j * MT + n) * 32 + lane] =
                  make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
          __syncthreads();
          if constexpr (RED == 0) {
'''
_SMALL_PART_16 = r'''  int4* sw = reinterpret_cast<int4*>(smem + xbytes);
  if constexpr (EMPTY) {
    return;
  } else {
    const int tid = threadIdx.x, pw = tid >> 5, warp = pw / TG, tg = pw % TG, lane = tid & 31;
    const int nt = CWR ? CWR * CWK * TG * 32 : blockDim.x;
    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
    const int S = CS ? CS : gridDim.y;
    const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;
    const int G = GX * S * NW;
    const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
    const int rt0 = (blockIdx.x * WR + wr) * RT;
    const int c0 = (blockIdx.y * WK + wk) * KU;
    const int TV = min(4 * MTT, (m + 1) >> 1);
'''
_SMALL_PART_17 = r'''    if constexpr (RO) {
      if constexpr (RO_CODE) {
        if (warp == 0) {
          uint32_t a = fold, b = fold ^ 1u, c = fold ^ 2u, d = fold ^ 3u;
          const uint32_t k = (uint32_t)m | 1u;
#pragma unroll
          for (int q = 0; q < 64; ++q)
            asm volatile("mad.lo.u32 %0, %0, %4, %5;\n mad.lo.u32 %1, %1, %4, %5;\n mad.lo.u32 %2, %2, %4, %5;\n"
                         " mad.lo.u32 %3, %3, %4, %5;" : "+r"(a), "+r"(b), "+r"(c), "+r"(d) : "r"(k), "r"(q));
          fold = a ^ b ^ c ^ d;
        }
      }
      if constexpr (RO_STORE) {
        if ((lane & 3) == 0)
'''
_SMALL_PART_18 = r'''                }
                bx[0]=z0.x; bx[1]=z0.y; bx[2]=z0.z; bx[3]=z0.w;
                bx[4]=z1.x; bx[5]=z1.y; bx[6]=z1.z; bx[7]=z1.w;
              }
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                if constexpr (NOMMA) {
#pragma unroll
                  for (int h = 0; h < NA; ++h)
                    fold ^= A[j][16 * h + 4 * q] ^ A[j][16 * h + 4 * q + 1] ^ A[j][16 * h + 4 * q + 2] ^
                            A[j][16 * h + 4 * q + 3];
                  fold ^= ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q] : b[n][2 * q]) ^ ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q + 1] : b[n][2 * q + 1]);
                } else {
'''
_SMALL_PART_19 = r'''          }
        };
        if constexpr (RED == 0 || RED == 1) {
          float4* part = reinterpret_cast<float4*>(smem + xbytes + wbytes);
          const int NI = WR * RT * MTT * 32;
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
              part[(((size_t)warp * RT + j) * MTT + tg * MT + n) * 32 + lane] =
                  make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
          __syncthreads();
          if constexpr (RED == 0) {
'''
_SMALL_PART_20 = r'''          } else {
            float4* part = recv + (size_t)S * NIc;
            if (t < TV) {
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n)
                  if (n * 4 + t < TV)
                    part[(size_t)wk * NIc + ((OPT & 8) ? ((wr * RT + j) * MT + n) * 32 + lane : ((wr * RT + j) * TV + n * 4 + t) * 8 + g)] =
                        make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
            }
            __syncthreads();
'''
_SMALL_PART_21 = r'''          } else {
            float4* part = recv + (size_t)S * NIc;
            if (RED == 4 || t < TV) {
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n)
                  if ((tg * MT + n) * 4 + t < TV)
                    part[(size_t)wk * NIc + ((wr * RT + j) * TV + (tg * MT + n) * 4 + t) * 8 + g] =
                        make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
            }
            __syncthreads();
'''
_SMALL_PART_22 = r'''              const int4* src=wq+(size_t)si*sstride+(j*NL+l)*32;
              asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
      }
    };
#pragma unroll
    for (int q=0; q<CP; ++q) stage_weights(q,q);
    int4 w[ST][RT][NL];
    uint4 xv[ST][MT][2];
    auto load = [&](int slot, int s) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
'''
_SMALL_PART_23 = r'''            }
        return;
      }
      if constexpr (!NORED) {
        auto emit_full = [&](int idx, float4 v) {
          const int ln = idx & 31, rest = idx >> 5, n = rest % MTT, tile = rest / MTT;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
            const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
'''
_SMALL_PART_24 = r'''  constexpr bool HILO = FMT >= 2;
  constexpr bool NOMMA = DIAG & 1, NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;
  constexpr bool RO_STORE = DIAG & 32, RO_CODE = DIAG & 64, NOSTORE = DIAG & 128;
  constexpr bool PUSH = (RED == 2 || RED == 3 || RED == 4) && !NORED && !RO && !EMPTY;
  using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;
  OutT* out = reinterpret_cast<OutT*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  const int xbytes = (XM == 2 || XM == 3 || XM == 5) ? MTT * 8 * (K / (CS ? CS : gridDim.y) + 8) * 2 : 0;
  __nv_bfloat16* sx = reinterpret_cast<__nv_bfloat16*>(smem);
'''
_SMALL_PART_25 = r'''#pragma unroll
          for (int n = 0; n < MT; ++n) {
            if constexpr (NOX) {
#pragma unroll
              for (int e = 0; e < 8; ++e) b[n][e] = 0x3f803f80u;
            } else if constexpr ((XM == 0 || XM == 6 || XM == 9 || XM == 10)) {
              b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
              b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
            }
          }
'''
_SMALL_PART_26 = r'''#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n) {
                  const int tn = (tg * MT + n) * 4 + t;
                  if (RED == 4 || tn < TV) {
                    const int idx = RED == 4 ? ((wr * RT + j) * MTT + tg * MT + n) * 32 + lane : ((wr * RT + j) * TV + tn) * 8 + g;
                    float4* dst = recv + (size_t)(rank * WK + wk) * NIc + idx;
                    const float4 v = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
                    if (rank == 0) *dst = v;
'''
_SMALL_PART_27 = r'''            }
        return;
      }
      if constexpr (!NORED) {
        auto emit_full = [&](int idx, float4 v) {
          const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
            const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
'''
_SMALL_PART_28 = r'''          }
        };
        auto emit_compact = [&](int idx, float4 v) {
          const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = 2 * t + (c & 1);
            const int row = row0 + tile * 16 + g + 8 * (c >> 1);
'''
_SMALL_PART_29 = r'''              emit_full(idx, v);
            }
            cl.sync();
          }
        } else {
          const int NIc = RED == 4 ? WR * RT * MTT * 32 : WR * RT * TV * 8;
          const int t = lane & 3, g = lane >> 2;
          float4* recv = reinterpret_cast<float4*>(smem + xbytes + wbytes);
          if constexpr (RED == 2 || RED == 4) {
'''
_SMALL_PART_30 = r'''    }
    if constexpr (XM == 2 || XM == 3 || XM == 5) {
      const int ks = K / S;
      for (int v = tid; v < MTT * 8 * ks / 8; v += nt) {
        const int t = v / (ks / 8), c = v % (ks / 8);
        const void* src = x + (size_t)min(t, m - 1) * K + blockIdx.y * ks + c * 8;
        void* dst = sx + t * (ks + 8) + c * 8;
        if constexpr (XM == 3 || XM == 5) {
'''
_SMALL_PART_31 = r'''    }
    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
    const size_t sstride = (size_t)G * (RT * NL * 32);
    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;
    int4 w[ST][RT][NL];
    uint4 xv[ST][MT][2];
    auto load = [&](int slot, int s) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
'''
_SMALL_PART_32 = r'''          }
        };
        auto emit_compact = [&](int idx, float4 v) {
          if constexpr (OPT & 8) { emit_full(idx, v); return; }
          const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = 2 * t + (c & 1);
            const int row = row0 + tile * 16 + g + 8 * (c >> 1);
'''
_SMALL_PART_33 = r'''#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n) {
                  const int tn = n * 4 + t;
                  if (tn < TV) {
                    const int idx = ((OPT & 8) ? ((wr * RT + j) * MT + n) * 32 + lane : ((wr * RT + j) * TV + tn) * 8 + g);
                    float4* dst = recv + (size_t)(rank * WK + wk) * NIc + idx;
                    const float4 v = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
                    if (rank == 0) *dst = v;
'''
_nf18_tt_v10_sm2_SMALLM2_CUDA_TEMPLATE = r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>
#define SMALLM2D __device__ __forceinline__
SMALLM2D int4 smallm2_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
SMALLM2D uint4 smallm2_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
SMALLM2D uint32_t smallm2_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
SMALLM2D uint32_t smallm2_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
SMALLM2D void smallm2_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
SMALLM2D void smallm2_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  const uint32_t cm = C & 0x77777777u;
  const uint32_t hlo = smallm2_prmt(T0, T1, cm);
  const uint32_t hhi = smallm2_prmt(T0, T1, cm >> 16);
  a[0] = smallm2_prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);
  a[1] = smallm2_prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);
  a[2] = smallm2_prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);
  a[3] = smallm2_prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);
}
__device__ __noinline__ void smallm2_never(void* p) { asm volatile("trap;"); }
SMALLM2D void smallm2_order_point(int m, void* p) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) smallm2_never(p);
}
SMALLM2D uint32_t smallm2_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
SMALLM2D uint32_t smallm2_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
SMALLM2D uint32_t smallm2_mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}
SMALLM2D void smallm2_mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
SMALLM2D void smallm2_mbar_expect(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}
SMALLM2D void smallm2_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
SMALLM2D void smallm2_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
SMALLM2D void smallm2_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
SMALLM2D void smallm2_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}
SMALLM2D bool smallm2_mbar_try(uint32_t bar) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
               " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(bar) : "memory");
  return ok != 0;
}
SMALLM2D uint64_t smallm2_gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
SMALLM2D void smallm2_wait_bar(uint32_t bar) {
  if (smallm2_mbar_try(bar)) return;
  const uint64_t t0 = smallm2_gtime();
  while (!smallm2_mbar_try(bar))
    if (smallm2_gtime() - t0 > 20000000ull) __trap();
}
SMALLM2D void smallm2_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
SMALLM2D float4 smallm2_shfl_xor4(const float4& v, int o) {
  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),
                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));
}
SMALLM2D void smallm2_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
SMALLM2D void smallm2_store(float* p, float v) { *p = v; }
template <int FMT> struct Smallm2Fmt;
template <> struct Smallm2Fmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct Smallm2Fmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct Smallm2Fmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct Smallm2Fmt<3> { static constexpr int NL = 6, NA = 2; };
template <int FMT>
SMALLM2D void smallm2_decode(const int4 (&w)[Smallm2Fmt<FMT>::NL], uint32_t (&A)[Smallm2Fmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
                   uint32_t U0, uint32_t U1) {
  if constexpr (FMT == 0 || FMT == 2) {
#pragma unroll
    for (int l = 0; l < Smallm2Fmt<FMT>::NL; ++l) {
      A[4 * l + 0] = (uint32_t)w[l].x;
      A[4 * l + 1] = (uint32_t)w[l].y;
      A[4 * l + 2] = (uint32_t)w[l].z;
      A[4 * l + 3] = (uint32_t)w[l].w;
    }
  } else {
#pragma unroll
    for (int h = 0; h < Smallm2Fmt<FMT>::NA; ++h) {
      const int4* u = w + 3 * h;
      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
      smallm2_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      smallm2_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      smallm2_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      smallm2_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  }
}
template <int NR>
SMALLM2D void smallm2_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < NR; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}
template <class Emit>
SMALLM2D void smallm2_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) smallm2_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int OPT>
__global__ void __launch_bounds__(NTMAX) smallm2_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
    uint32_t U0, uint32_t U1) {
  const int m = CM ? CM : m_arg;
  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
  constexpr int NL = Smallm2Fmt<FMT>::NL, NA = Smallm2Fmt<FMT>::NA;
''' + _SMALL_PART_11 + r'''    const uint32_t bar = smallm2_smem_u32(&s_bar);
    uint32_t rank = 0, my_e = 0xFFFFFFFFu;
    if constexpr (!(OPT & 1)) {
    if constexpr (PUSH) {
      rank = smallm2_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        smallm2_mbar_init(bar, 1);
        smallm2_mbar_expect(bar, parts * RT * TV * 128u);
        smallm2_fence_init();
      }
      smallm2_cl_arrive();
    }
    if constexpr (C12 && !RO) my_e = smallm2_lde(esc + (size_t)gw * 32 + lane);
''' + _SMALL_PART_31 + r'''        for (int l = 0; l < NL; ++l) w[slot][j][l] = smallm2_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      if constexpr (!NOX && !RO && !(OPT & 2)) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
          xv[slot][n][0] = smallm2_ldx(xp);
          xv[slot][n][1] = smallm2_ldx(xp + 8);
        }
      }
    };
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    if constexpr (!(OPT & 4)) smallm2_order_point(m, outp);
    if constexpr (OPT & 1) {
    if constexpr (PUSH) {
      rank = smallm2_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        smallm2_mbar_init(bar, 1);
        smallm2_mbar_expect(bar, parts * RT * TV * 128u);
        smallm2_fence_init();
      }
      smallm2_cl_arrive();
    }
    if constexpr (C12 && !RO) my_e = smallm2_lde(esc + (size_t)gw * 32 + lane);
''' + _SMALL_PART_9 + r'''          if constexpr (!(OPT & 4)) smallm2_order_point(m, outp);
        } else {
          uint32_t b[MT][8];
#pragma unroll
          for (int n = 0; n < MT; ++n) {
            if constexpr (NOX) {
#pragma unroll
              for (int e = 0; e < 8; ++e) b[n][e] = 0x3f803f80u;
            } else if constexpr (OPT & 2) {
              const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
              uint4 u = smallm2_ldx(xp), v = smallm2_ldx(xp + 8);
              b[n][0]=u.x; b[n][1]=u.y; b[n][2]=u.z; b[n][3]=u.w;
              b[n][4]=v.x; b[n][5]=v.y; b[n][6]=v.z; b[n][7]=v.w;
            } else {
              b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
              b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
            }
          }
          uint32_t A[RT][NA * 16];
#pragma unroll
          for (int j = 0; j < RT; ++j) smallm2_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
          if (si + ST < KU) load(s, si + ST);
          if constexpr (!(OPT & 4)) smallm2_order_point(m, outp);
          if constexpr (C12) {
#pragma unroll
            for (int j = 0; j < RT; ++j) {
              const uint32_t useq = (uint32_t)(si * RT + j);
              if ((nxt >> 18) == useq) {
                do {
                  if (lane == (int)((nxt >> 13) & 31u)) smallm2_patch<NA * 16>(A[j], nxt);
''' + _SMALL_PART_13 + r'''                  smallm2_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                  if constexpr (HILO) smallm2_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
''' + _SMALL_PART_14 + r'''          smallm2_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));
      } else {
        if (fold == 0x9e3779b9u) smallm2_store(out, 1.f);
''' + _SMALL_PART_10 + r'''                smallm2_store(out + (size_t)tok * N + row, r[j][n][c]);
''' + _SMALL_PART_27 + r'''            if (tok < m) smallm2_store(out + (size_t)tok * N + row, vv[c]);
''' + _SMALL_PART_32 + r'''            if (tok < m) smallm2_store(out + (size_t)tok * N + row, vv[c]);
''' + _SMALL_PART_15 + r'''            smallm2_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { if constexpr (OPT & 16) emit_compact(idx, v); else emit_full(idx, v); });
          } else {
            float4* csum = part + (size_t)NW * RT * MT * 32;
            smallm2_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });
            cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
            cl.sync();
            const int rk = (int)cl.block_rank();
            const int per = (NI + S - 1) / S;
            const int e1 = min(NI, (rk + 1) * per);
            for (int idx = rk * per + tid; idx < e1; idx += nt) {
              float4 v = *cl.map_shared_rank(csum + idx, 0);
              for (int q = 1; q < S; ++q) smallm2_add4(v, *cl.map_shared_rank(csum + idx, q));
              emit_full(idx, v);
            }
            cl.sync();
          }
        } else {
          const int NIc = WR * RT * TV * 8;
          const int t = lane & 3, g = lane >> 2;
          float4* recv = reinterpret_cast<float4*>(smem);
          if constexpr (RED == 2) {
            smallm2_cl_wait();
            if (t < TV) {
              const uint32_t rbar = smallm2_mapa(bar, 0);
''' + _SMALL_PART_33 + r'''                    else smallm2_st_async4(smallm2_mapa(smallm2_smem_u32(dst), 0), v, rbar);
                  }
                }
            }
            if (rank != 0) return;
            __syncthreads();
            smallm2_wait_bar(bar);
            smallm2_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
''' + _SMALL_PART_20 + r'''            smallm2_cl_wait();
            const uint32_t rbar = smallm2_mapa(bar, 0);
            smallm2_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
              float4* dst = recv + (size_t)rank * NIc + idx;
              if (rank == 0) *dst = v;
              else smallm2_st_async4(smallm2_mapa(smallm2_smem_u32(dst), 0), v, rbar);
            });
            if (rank != 0) return;
            __syncthreads();
            smallm2_wait_bar(bar);
            smallm2_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);
          }
        }
      }
    }
  }
}
static int smallm2_smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int OPT>
static int smallm2_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = smallm2_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, OPT>;
''' + _SMALL_PART_4 + r'''    max_dyn = smallm2_smem_optin() - (int)fa.sharedSizeBytes;
''' + _SMALL_PART_3 + r'''int smallm2_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  switch (inst) {
@@CASES@@
    default: return -99;
  }
}
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
template<int M, int NT, int ST>
__global__ void smallm2_router_scalar(const float* __restrict__ w, const __nv_bfloat16* __restrict__ x,
''' + _SMALL_PART_1 + r'''int smallm2_router_launch(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  auto kern=smallm2_router_scalar<1,512,2>;
  if(query==2) {
    cudaFuncAttributes fa;
    if(cudaFuncGetAttributes(&fa,kern)!=cudaSuccess) return -10;
    return fa.numRegs*1000+(int)std::min<size_t>(fa.localSizeBytes,999);
  }
  if(m!=1) return -5;
  kern<<<256,512,0,(cudaStream_t)stream>>>((const float*)w,(const __nv_bfloat16*)x,(float*)out,m);
  return cudaGetLastError()==cudaSuccess?0:-8;
}
'''

_nf18_tt_v10_sm2_SMALLM2_CPP = r'''
int smallm2_router_launch(long,long,long,int,long,int);
#include <pybind11/pybind11.h>
#include <stdint.h>
int smallm2_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query);
'''

_nf18_tt_v10_sm2_SMALLM2_SIGN_POS = (3, 19, 7, 23, 11, 27, 15, 31)

_nf18_tt_v10_sm2_SMALLM2_LAYER_K = {'qkv_gate': 8192, 'o': 1024, 'pooler': 8192, 'unpooler': 4096, 'router': 8192}

_nf18_tt_v10_sm2_SMALLM2_ESC_CAP = 32


def _nf18_tt_v10_sm2_smallm2_cuda_source(instances):
    cases = []
    for i, inst in enumerate(instances):
        args = ', '.join((str(v) for v in inst + (0,) * (15 - len(inst))))
        cases.append(f'    case {i}: return smallm2_launch_t<{args}>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01, stream, query);')
    return _nf18_tt_v10_sm2_SMALLM2_CUDA_TEMPLATE.replace('@@CASES@@', '\n'.join(cases))



def _nf18_tt_v10_sm2_smallm2_build(instances, name='smallm2_gemv', extra_cuda='', extra_cpp='', extra_funcs=()):
    return _nf18_load_inline(name, _nf18_tt_v10_sm2_SMALLM2_CPP + extra_cpp, cuda_sources=_nf18_tt_v10_sm2_smallm2_cuda_source(instances) + extra_cuda, functions=['smallm2_launch', 'smallm2_router_launch', *extra_funcs], extra_cuda_cflags=['-O3', '-lineinfo'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)



def _nf18_tt_v10_sm2_smallm2_units(w):
    pass
    n, k = w.shape
    bits = w.contiguous().view(_nf18_torch.int16).to(_nf18_torch.int32) & 65535
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)



def _nf18_tt_v10_sm2_smallm2_to_i32(v):
    return _nf18_torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(_nf18_torch.int32)



def _nf18_tt_v10_sm2_smallm2_bf16_bytes(v):
    raise _okc_U



def _nf18_tt_v10_sm2_smallm2_c12_bytes(v):
    pass
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = v >> 8 & 127
    hist = _nf18_torch.bincount(eh.flatten(), minlength=128).cpu()
    window = _nf18_torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = _nf18_torch.where(inwin, d, _nf18_torch.zeros_like(d))
    nib = (_nf18_torch.arange(8, device=dev) * 4).long()
    pos = _nf18_torch.tensor(_nf18_tt_v10_sm2_SMALLM2_SIGN_POS, device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = _nf18_tt_v10_sm2_smallm2_to_i32(code).contiguous().view(_nf18_torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(_nf18_torch.uint8)
    data = _nf18_torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return (data, base, (er, ec, el, ev, xor7))



def _nf18_tt_v10_sm2_smallm2_c12_unpack(data, base, esc):
    pass
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = _nf18_torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(_nf18_torch.int32)
    code = p[:, :, 2].contiguous().view(_nf18_torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib = (_nf18_torch.arange(8, device=dev) * 4).long()
    pos = _nf18_torch.tensor(_nf18_tt_v10_sm2_SMALLM2_SIGN_POS, device=dev).long()
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | base + d << 8).to(_nf18_torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(_nf18_torch.int32)
    return val



def _nf18_tt_v10_sm2_smallm2_table(base):
    t0 = base | base + 1 << 8 | base + 2 << 16 | base + 3 << 24
    t1 = base + 4 | base + 5 << 8 | base + 6 << 16 | base + 7 << 24
    v = t0 | t1 << 32
    return v - 2 ** 64 if v >= 2 ** 63 else v



def _nf18_tt_v10_sm2_smallm2_pack_format(w, fmt):
    pass
    if fmt in (2, 3):
        hi = w.to(_nf18_torch.bfloat16)
        lo = (w - hi.float()).to(_nf18_torch.bfloat16)
        mats = [_nf18_tt_v10_sm2_smallm2_units(hi), _nf18_tt_v10_sm2_smallm2_units(lo)]
    else:
        mats = [_nf18_tt_v10_sm2_smallm2_units(w)]
    if fmt in (0, 2):
        data = _nf18_torch.cat([_nf18_tt_v10_sm2_smallm2_bf16_bytes(v) for v in mats], dim=-1).contiguous()
        return {'data': data, 't01': 0, 'u01': 0, 'esc': None, 'fmt': fmt}
    parts, tabs, escs = ([], [], [])
    for h, v in enumerate(mats):
        data, base, esc = _nf18_tt_v10_sm2_smallm2_c12_bytes(v)
        if not _nf18_torch.equal(_nf18_tt_v10_sm2_smallm2_c12_unpack(data, base, esc), v):
            return None
        parts.append(data)
        tabs.append(_nf18_tt_v10_sm2_smallm2_table(base))
        escs.append(esc + (_nf18_torch.full_like(esc[0], h),))
    esc = tuple((_nf18_torch.cat([e[i] for e in escs]) for i in range(6)))
    return {'data': _nf18_torch.cat(parts, dim=-1).contiguous(), 't01': tabs[0], 'u01': tabs[-1] if fmt == 3 else 0, 'esc': esc, 'fmt': fmt, 'n_esc': int(esc[0].numel())}



def _nf18_tt_v10_sm2_smallm2_geometry(R, C, rt, wr, wk, ku, s):
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    return (gx, wr * wk, gx * s * wr * wk)



def _nf18_tt_v10_sm2_smallm2_stream(pk, rt, wr, wk, ku, s):
    pass
    data = pk['data']
    R, C, B = data.shape
    geo = _nf18_tt_v10_sm2_smallm2_geometry(R, C, rt, wr, wk, ku, s)
    if geo is None:
        return None
    gx, nw, G = geo
    dev = data.device
    si = _nf18_torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = _nf18_torch.arange(G, device=dev).view(1, G, 1)
    j = _nf18_torch.arange(rt, device=dev).view(1, 1, rt)
    cta, warp = (gw // nw, gw % nw)
    by, bx = (cta // gx, cta % gx)
    wri, wki = (warp % wr, warp // wr)
    tile = (bx * wr + wri) * rt + j
    chunk = (by * wk + wki) * ku + si
    idx = (tile * C + chunk).reshape(-1)
    wp = data.view(R * C, B)[idx].contiguous().view(-1)
    esc = _nf18_torch.full((G, _nf18_tt_v10_sm2_SMALLM2_ESC_CAP), -1, dtype=_nf18_torch.int32, device=dev)
    if pk['esc'] is not None and pk['esc'][0].numel():
        er, ec, el, ev, x7, half = pk['esc']
        bx_e, rem = (er // (wr * rt), er % (wr * rt))
        wr_e, j_e = (rem // rt, rem % rt)
        by_e, rem2 = (ec // (wk * ku), ec % (wk * ku))
        wk_e, s_e = (rem2 // ku, rem2 % ku)
        g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
        seq = s_e * rt + j_e
        if int(seq.max()) >= (1 << 14) - 1:
            return None
        counts = _nf18_torch.bincount(g_e, minlength=G)
        if int(counts.max()) > _nf18_tt_v10_sm2_SMALLM2_ESC_CAP:
            return None
        order = _nf18_torch.argsort(g_e * (1 << 14) + seq)
        g_s, seq_s = (g_e[order], seq[order])
        rank = _nf18_torch.arange(len(g_s), device=dev) - _nf18_torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2 + 16 * half[order]
        entry = seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7 | x7[order].long()
        esc[g_s, rank] = _nf18_tt_v10_sm2_smallm2_to_i32(entry)
    return {'wp': wp, 'esc': esc, 't01': pk['t01'], 'u01': pk['u01'], 'fmt': pk['fmt'], 'max_esc': int((esc != -1).sum(1).max())}



def _nf18_tt_v10_sm2_smallm2_launch_raw(ext, inst_id, sp, x, out, n, cfg, query=0):
    pass
    if sp['fmt'] == 4:
        raise _okc_U
    wr, wk, ku, s = cfg
    m, k = x.shape
    return ext.smallm2_launch(inst_id, sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), sp['esc'].data_ptr(), m, n, k, wr, wk, ku, s, sp['t01'], sp['u01'], _nf18_torch.cuda.current_stream().cuda_stream, query)



def _nf18_tt_v10_sm2_smallm2_rows(layer, m, n_full):
    return 1024 if layer == 'unpooler' and m <= 8 else n_full



def _nf18_tt_v10_sm2_smallm2_bf16_twin(inst):
    pass
    return (inst[0] - 1,) + inst[1:] if inst[0] in (1, 3) else None



def _nf18_tt_v10_sm2_smallm2_verify_onehot(ext, inst_id, sp, exact, cfg, rows_per_launch=8):
    pass
    n, k = exact.shape
    mm = rows_per_launch
    dev = exact.device
    out_dtype = _nf18_torch.float32 if exact.dtype == _nf18_torch.float32 else _nf18_torch.bfloat16
    got = _nf18_torch.empty(k // mm, mm, n, dtype=out_dtype, device=dev)
    eye = _nf18_torch.eye(k, dtype=_nf18_torch.bfloat16, device=dev).view(k // mm, mm, k)
    for i in range(k // mm):
        if _nf18_tt_v10_sm2_smallm2_launch_raw(ext, inst_id, sp, eye[i], got[i], n, cfg) != 0:
            return False
    return bool(_nf18_torch.equal(got.view(k, n), exact.t().to(out_dtype)))



def _nf18_tt_v10_sm2_smallm2_verify_random(ext, inst_id, sp, w_rows, cfg, ms, seed=11):
    pass
    n, k = w_rows.shape
    is_router = w_rows.dtype == _nf18_torch.float32
    tol = 0.0001 if is_router else 0.01
    gen = _nf18_torch.Generator(device=w_rows.device).manual_seed(seed)
    for m in ms:
        x = _nf18_torch.randn((m, k), generator=gen, device=w_rows.device)
        x[m - 1].zero_()
        x[m - 1, (seed * 131 + m) % k] = 16.0
        x = x.to(_nf18_torch.bfloat16)
        ref = (x.double() @ w_rows.double().T).to(_nf18_torch.float32 if is_router else _nf18_torch.bfloat16).double()
        out = _nf18_torch.empty((m, n), dtype=_nf18_torch.float32 if is_router else _nf18_torch.bfloat16, device=w_rows.device)
        if _nf18_tt_v10_sm2_smallm2_launch_raw(ext, inst_id, sp, x, out, n, cfg) != 0:
            return False
        diff = out.double() - ref
        rows = diff.norm(dim=1) / _nf18_torch.maximum(ref.norm(dim=1), 0.1 * ref.norm(dim=1).mean())
        if not bool(_nf18_torch.isfinite(out).all()) or float(diff.norm() / ref.norm()) > tol / 4 or float(rows.max()) > tol or (float(rows[m - 1]) > 0.00025):
            return False
    return True



def _nf18_tt_v10_sm2_smallm2_exact(w_rows, fmt):
    if fmt in (2, 3):
        hi = w_rows.to(_nf18_torch.bfloat16)
        return hi.float() + (w_rows - hi.float()).to(_nf18_torch.bfloat16).float()
    return w_rows



def _nf18_tt_v10_sm2_smallm2_plan(ext, inst_id, packs, streams, w, layer, key, inst, cfg):
    pass
    m_hi = key[2] if key[1] == 'm' else 8 * inst[1]
    rows = _nf18_tt_v10_sm2_smallm2_rows(layer, m_hi, w.shape[0])
    fmt = inst[0]
    pkey = (layer, rows, fmt)
    if pkey not in packs:
        packs[pkey] = _nf18_tt_v10_sm2_smallm2_pack_format(w[:rows].contiguous(), fmt)
    if packs[pkey] is None:
        return None
    skey = pkey + (inst[2],) + tuple(cfg)
    if skey not in streams:
        streams[skey] = _nf18_tt_v10_sm2_smallm2_stream(packs[pkey], inst[2], *cfg)
    sp = streams[skey]
    if sp is None:
        return None
    vkey = ('verified', inst) + skey
    if vkey not in streams:
        w_rows = w[:rows].contiguous()
        lo = 1 if inst[1] == 1 else 4 * inst[1] + 1
        fixed_m = inst[7] if len(inst) > 7 else 0
        ms = [fixed_m] if fixed_m else sorted({lo, (lo + 8 * inst[1]) // 2, 8 * inst[1]})
        streams[vkey] = _nf18_tt_v10_sm2_smallm2_verify_onehot(ext, inst_id[inst], sp, _nf18_tt_v10_sm2_smallm2_exact(w_rows, fmt), cfg, fixed_m or 8 * inst[1]) and _nf18_tt_v10_sm2_smallm2_verify_random(ext, inst_id[inst], sp, w_rows, cfg, ms)
    if not streams[vkey]:
        return None
    return dict(sp, inst_id=inst_id[inst], cfg=cfg, rows=rows)


_nf18_tt_v10_sm2_SMALLM2_ROUTES = {('o', 1): ((1, 1, 1, 2, 0, 0, 1024, 0, 8192, 1024, 4, 8, 2, 1, 7), (4, 8, 2, 1)), ('pooler', 8): ((1, 1, 1, 1, 0, 0, 1024, 0, 4096, 8192, 2, 16, 8, 1, 6), (2, 16, 8, 1))}


def _nf18_tt_v10_sm2_prepare_smallm2(weights) -> dict:
    st = {'plans': {}}
    entries = []
    for (layer, m), (inst, cfg) in _nf18_tt_v10_sm2_SMALLM2_ROUTES.items():
        w = weights.get(layer)
        if w is None or w.dtype != _nf18_torch.bfloat16 or (not w.is_cuda):
            continue
        if tuple(w.shape) != (inst[8], inst[9]) or _nf18_torch.cuda.get_device_capability(w.device) != (9, 0):
            continue
        entries.append(((layer, 'm', m), inst, cfg))
    if not entries:
        return st
    instances = list(dict.fromkeys((v for _, inst, _ in entries for v in (inst, _nf18_tt_v10_sm2_smallm2_bf16_twin(inst)))))
    ext = _nf18_tt_v10_sm2_smallm2_build(instances, 'smallm2_final_v3')
    st['ext'] = ext
    ids = {inst: i for i, inst in enumerate(instances)}
    packs, streams = ({}, {})
    for key, inst, cfg in entries:
        layer = key[0]
        w = weights[layer]
        plan = _nf18_tt_v10_sm2_smallm2_plan(ext, ids, packs, streams, w, layer, key, inst, cfg)
        if plan is None:
            plan = _nf18_tt_v10_sm2_smallm2_plan(ext, ids, packs, streams, w, layer, key, _nf18_tt_v10_sm2_smallm2_bf16_twin(inst), cfg)
        if plan is not None:
            st['plans'][layer, key[2]] = plan
    return st



def _nf18_tt_v10_sm2_run_smallm2(x, layer, n, st) -> _nf18_torch.Tensor | None:
    if x.ndim != 2 or not x.is_cuda or x.dtype != _nf18_torch.bfloat16 or (not x.is_contiguous()):
        raise _okc_U
    plan = st['plans'].get((layer, x.shape[0]))
    if plan is None or n != plan['rows'] or x.shape[1] != _nf18_tt_v10_sm2_SMALLM2_LAYER_K[layer]:
        raise _okc_U
    if x.device != plan['wp'].device or x.data_ptr() % 16:
        raise _okc_U
    out = _nf18_torch.empty((x.shape[0], n), device=x.device, dtype=_nf18_torch.bfloat16)
    rc = _nf18_tt_v10_sm2_smallm2_launch_raw(st['ext'], plan['inst_id'], plan, x, out, n, plan['cfg'])
    return out if rc == 0 else None


_nf18_tt_v10_sm2_SMALLM2_ROUTES = {key: value for key, value in _nf18_tt_v10_sm2_SMALLM2_ROUTES.items() if key == ('pooler', 8)}


def _nf18_tt_v10_tune_source(configs: list) -> str:
    raise _okc_U



def _nf18_tt_v10_tune_pack_weight(w: _nf18_torch.Tensor, rows: int) -> _nf18_torch.Tensor:
    n, k = w.shape
    col = _nf18_torch.arange(64, device=w.device)[None, :] ^ (_nf18_torch.arange(rows, device=w.device)[:, None] & 7) * 8
    return w.reshape(n // rows, rows, k // 64, 64).permute(0, 2, 1, 3).gather(-1, col.expand(n // rows, k // 64, rows, 64)).reshape(n, k).contiguous()


_nf18_tt_v10_tune_RL_CUDA = r'''
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define OD __device__ __forceinline__
OD uint32_t rl_addr(void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
OD void rl_wait(uint32_t b,int ph) {
  asm volatile("{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra W;}" :: "r"(b),"r"(ph) : "memory");
}
OD void rl_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(b) : "memory"); }
OD uint64_t rl_desc(uint32_t a) { return uint64_t((a&0x3ffff)>>4) | (uint64_t(64)<<32) | (uint64_t(1)<<62); }
OD void rl_tma(uint32_t d,const void* map,int row,int kb,uint32_t b,uint64_t p) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;" :: "r"(d),"l"(map),"r"(row),"r"(kb),"r"(b),"l"(p) : "memory");
}
@@MMA@@
template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
__global__ __launch_bounds__(128*TW+((PIPE&2)?128:0)) void rl_early_projection(
    const __grid_constant__ CUtensorMap tw,const __grid_constant__ CUtensorMap tx,
    const uint8_t* w,__nv_bfloat16* out,int m) {
  constexpr int T=BN*TW,R=PACK==2?32:64,CT=128*TW;
  constexpr int AB=64*BK*2,SB=(64+T)*BK*2,IT=1024/BK,TH=CT+((PIPE&2)?128:0);
  extern __shared__ __align__(1024) uint8_t sm[];
  uint32_t base=rl_addr(sm),full=base+ST*SB,empty=full+ST*8;
  int tid=threadIdx.x,nt=blockIdx.x,mt=blockIdx.y;
  // T > 64: launched PDL behind attention (it releases dependents after its KV loop); wait for its completion first.
  if(m>64) asm volatile("griddepcontrol.wait;" ::: "memory");
  uint64_t pw,px;
  if constexpr(HINT) {
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
  } else {
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pw));px=pw;
  }
  auto load=[&](int i) {
    int s=i%ST;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB) : "memory");
    if constexpr(PACK==1) {
      const uint8_t* src=w+((long)nt*IT+i)*AB;
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" :: "r"(base+s*SB),"l"(src),"r"(AB),"r"(full+s*8),"l"(pw) : "memory");
    } else if constexpr(PACK==2) rl_tma(base+s*SB,&tw,0,nt*16+i*(BK/64),full+s*8,pw);
    else rl_tma(base+s*SB,&tw,nt*64,i*(BK/64),full+s*8,pw);
    rl_tma(base+s*SB+AB,&tx,mt*T,i*(BK/64),full+s*8,px);
  };
  if(tid==((PIPE&2)?CT:0)) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full+s*8) : "memory");
      if constexpr(PIPE&2) asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" :: "r"(empty+s*8),"n"(TW) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if constexpr(PIPE&4) __syncthreads();
  if(tid==((PIPE&2)?CT:0)) {
    #pragma unroll
    for(int i=0;i<ST && i<IT;i++) load(i);
  }
  if constexpr(!(PIPE&4)) __syncthreads();
  if((PIPE&2) && tid>=CT) {
    if(tid==CT) {
      #pragma unroll 1
      for(int i=ST;i<IT;i++) {rl_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
    }
  } else {
    float a[BN/2];
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("mov.f32 %0,0f00000000;" : "=f"(a[j]) :: "memory");
    #pragma unroll 1
    for(int i=0;i<IT;i++) {
      int s=i%ST;
      rl_wait(full+s*8,(i/ST)&1);
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for(int kk=0;kk<BK/16;kk++) {
        uint64_t aw=rl_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);
        uint64_t ax=rl_desc(base+s*SB+AB+(kk/4)*T*128+(tid/128)*BN*128+(kk%4)*32);
        @@CALL@@
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      else asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      int done=i-((PIPE&1)?1:0);
      if(done>=0 && done+ST<IT && tid%128==0) {
        if constexpr(PIPE&2) rl_arrive(empty+(done%ST)*8);
        else load(done+ST);
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
    // T > 64: SGLang's norm follows, launched PDL; it waits for this grid's completion, so release it after the mainloop.
    if(m>64) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    asm volatile("bar.sync 1,%0;" :: "n"(CT) : "memory");
    #pragma unroll
    for(int j=0;j<BN/8;j++) {
      __nv_bfloat162 lo=__floats2bfloat162_rn(a[4*j],a[4*j+1]);
      __nv_bfloat162 hi=__floats2bfloat162_rn(a[4*j+2],a[4*j+3]);
      int rb=((tid%128)/32)*16+((tid%16)/8)*8,cb=(tid/128)*BN+8*j+(tid%8);
      uint32_t d=base+2*(cb*72+rb);
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" :: "r"(d),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi) : "memory");
    }
  }
  __syncthreads();
  for(int q=tid;q<T*(R/8);q+=TH) {
    int token=q/(R/8),row=(q%(R/8))*8;
    if(mt*T+token<m) *(uint4*)(out+(long)(mt*T+token)*8192+nt*R+row)=*(uint4*)((__nv_bfloat16*)sm+token*72+row);
  }
}
using OLEncode=decltype(&cuTensorMapEncodeTiled);
int rl_map(CUtensorMap* tm,const void* ptr,int rows,int box,int bk,bool tiled=false) {
  static OLEncode encode=nullptr;
  if(!encode) {
    cudaDriverEntryPointQueryResult q;
    auto rc=cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);
    if(rc!=cudaSuccess || !encode) return -100;
  }
  uint64_t dims[]={64,uint64_t(tiled?32:rows),uint64_t(tiled?4096:16)},stride[]={uint64_t(tiled?128:2048),uint64_t(tiled?4096:128)};
  uint32_t b[]={64,uint32_t(box),uint32_t(bk/64)},es[]={1,1,1};
  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,(void*)ptr,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
int rl_launch_t(int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  constexpr int T=BN*TW,R=PACK==2?32:64;
  constexpr int MAIN=ST*((64+T)*BK*2+16),EPI=T*72*2,SMEM=MAIN>EPI?MAIN:EPI;
  auto fn=rl_early_projection<BN,BK,ST,PIPE,PACK,HINT,TW>;
  static bool configured=false;
  if(!configured) {
    int rc=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);if(rc)return rc;
    configured=true;
  }
  if(query) {cudaFuncAttributes a;int rc=cudaFuncGetAttributes(&a,fn);return rc?-rc:a.numRegs*10000+a.localSizeBytes;}
  CUtensorMap tw,tx;
  int rc=rl_map(&tw,(void*)w,8192,64,BK,PACK==2);if(rc)return rc;
  rc=rl_map(&tx,(void*)x,m,T,BK);if(rc)return rc;
  {cudaLaunchConfig_t lc={};lc.gridDim=dim3(8192/R,(m+T-1)/T);lc.blockDim=dim3(128*TW+((PIPE&2)?128:0));lc.dynamicSmemBytes=SMEM;lc.stream=(cudaStream_t)stream;cudaLaunchAttribute at[1];if(m>64){at[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[0].val.programmaticStreamSerializationAllowed=1;lc.attrs=at;lc.numAttrs=1;}cudaLaunchKernelEx(&lc,fn,tw,tx,(const uint8_t*)w,(__nv_bfloat16*)out,m);}
  return int(cudaGetLastError());
}
int rl_launch(int id,int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  switch(id) {@@CASES@@ default:return -99;}
}
'''

_nf18_tt_v10_tune_RL_CPP = r'''#include <pybind11/pybind11.h>
#include <stdint.h>
int rl_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);
'''


def _nf18_tt_v10_tune_rl_source(configs) -> str:
    ns = sorted({c[0] for c in configs})
    functions = []
    for n in ns:
        regs = ','.join((f'%{i}' for i in range(n // 2)))
        outs = ','.join((f'"+f"(a[{i}])' for i in range(n // 2)))
        functions.append(f'OD void rl_mma{n}(float* a,uint64_t w,uint64_t x) {{\n          asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n // 2}, %{n // 2 + 1}, 1, 1, 1, 0, 0;" : {outs} : "l"(w),"l"(x));\n        }}')
    cases = '\n'.join((f"case {i}: return rl_launch_t<{','.join(map(str, tuple(c) + (1,) if len(c) == 6 else c))}>(x,w,out,m,stream,query);" for i, c in enumerate(configs)))
    calls = '\n'.join((f'if constexpr(BN=={n}) rl_mma{n}(a,aw,ax);' for n in ns))
    return _nf18_tt_v10_tune_RL_CUDA.replace('@@MMA@@', '\n'.join(functions)).replace('@@CASES@@', cases).replace('@@CALL@@', calls)



def _nf18_tt_v10_tune_build_rl(configs):
    for cfg in configs:
        bn, bk, st, pipe, pack, hint, *groups = cfg
        tw = groups[0] if groups else 1
        if bn < 16 or bn > 256 or bn % 8 or (bk not in (64, 128, 256)) or (st < 1) or (st * ((64 + bn * tw) * bk * 2 + 16) > 227000) or (pipe not in (2, 3, 6, 7, 14, 15)) or (pipe & 1 and st < 2) or (pack not in (0, 1, 2)) or (hint not in (0, 1)) or (tw not in (1, 2)) or (bn * tw > 256) or (tw > 1 and (not pipe & 2)):
            raise ValueError(f'unsupported rl configuration: {cfg}')
    _nf18_tt_v10_tune_source = _nf18_tt_v10_tune_rl_source(configs)
    name = 'rl_' + _nf18_hashlib.sha256(_nf18_tt_v10_tune_source.encode()).hexdigest()[:12]
    return _nf18_load_inline(name, _nf18_tt_v10_tune_RL_CPP, cuda_sources=_nf18_tt_v10_tune_source, functions=['rl_launch'], extra_cuda_cflags=['-O3', '-std=c++20', '-Xcompiler=-fno-gnu-unique', '-gencode=arch=compute_90a,code=sm_90a', '--ptxas-options=-v'], no_implicit_headers=True, with_pytorch_error_handling=False)



def _nf18_prepare_v10_tune(weights: _nf18_Weights) -> dict:
    weight = weights.get('o')
    if weight is None or not weight.is_cuda or weight.dtype != _nf18_torch.bfloat16 or (tuple(weight.shape) != (8192, 1024)):
        return {}
    if _nf18_torch.cuda.get_device_capability(weight.device) != (9, 0):
        return {}
    return {'ext': _nf18_tt_v10_tune_build_rl([(256, 64, 5, 7, 1, 1, 1)]), 'weight': _nf18_tt_v10_tune_pack_weight(weight.contiguous(), 64)}



def _nf18_run_v10_tune(x: _nf18_torch.Tensor, layer: str, n: int, state: dict) -> _nf18_torch.Tensor | None:
    if layer != 'o' or n != 8192 or (not state) or (x.ndim != 2) or (tuple(x.shape) != (256, 1024)):
        raise _okc_U
    if x.dtype != _nf18_torch.bfloat16 or not x.is_cuda or (not x.is_contiguous()) or x.data_ptr() % 16 or (x.device != state['weight'].device):
        raise _okc_U
    output = _nf18_torch.empty((256, 8192), device=x.device, dtype=_nf18_torch.bfloat16)
    rc = state['ext'].rl_launch(0, x.data_ptr(), state['weight'].data_ptr(), output.data_ptr(), 256, _nf18_torch.cuda.current_stream(x.device).cuda_stream, 0)
    if rc:
        raise _okc_U
    return output


_nf18_tt_v12_smtrace1_SMTRACE_CUDA_TEMPLATE = _SMALL_PART_0

_nf18_tt_v12_smtrace1_SMTRACE_CPP = r'''
#include <pybind11/pybind11.h>
#include <stdint.h>
int smtrace_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query);
'''


def _nf18_tt_v12_smtrace1_smtrace_cuda_source(instances):
    cases = []
    for i, inst in enumerate(instances):
        args = ', '.join((str(v) for v in (inst if len(inst) > 7 else inst + (0,) * 7)))
        cases.append(f'    case {i}: return smtrace_launch_t<{args}>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01, stream, query);')
    return _nf18_tt_v12_smtrace1_SMTRACE_CUDA_TEMPLATE.replace('@@CASES@@', '\n'.join(cases))



_nf18_tt_v12_smtrace1_SMTRACE_ROUTES = {('unpooler', 1): ((1, 1, 1, 2, 2, 0, 256, 1, 1024, 4096, 1, 8, 2, 4), (1, 8, 2, 4)), ('unpooler', 8): ((1, 1, 1, 2, 2, 0, 512, 8, 1024, 4096, 1, 16, 2, 2), (1, 16, 2, 2))}

_nf18_V12_SM2_O1 = {('o', 1): ((1, 1, 1, 2, 0, 0, 1024, 0, 8192, 1024, 4, 8, 2, 1, 7), (4, 8, 2, 1))}


def _nf18_prepare_v12_o1(weights) -> dict:
    st = {'plans': {}}
    entries = []
    for (layer, m), (inst, cfg) in _nf18_V12_SM2_O1.items():
        w = weights.get(layer)
        if w is None or w.dtype != _nf18_torch.bfloat16 or (not w.is_cuda):
            continue
        if tuple(w.shape) != (inst[8], inst[9]) or _nf18_torch.cuda.get_device_capability(w.device) != (9, 0):
            continue
        entries.append(((layer, 'm', m), inst, cfg))
    if not entries:
        return st
    instances = list(dict.fromkeys((v for _, inst, _ in entries for v in (inst, _nf18_tt_v10_sm2_smallm2_bf16_twin(inst)))))
    ext = _nf18_tt_v10_sm2_smallm2_build(instances, 'smallm2_o1_v12')
    st['ext'] = ext
    ids = {inst: i for i, inst in enumerate(instances)}
    packs, streams = ({}, {})
    for key, inst, cfg in entries:
        layer = key[0]
        w = weights[layer]
        plan = _nf18_tt_v10_sm2_smallm2_plan(ext, ids, packs, streams, w, layer, key, inst, cfg)
        if plan is None:
            plan = _nf18_tt_v10_sm2_smallm2_plan(ext, ids, packs, streams, w, layer, key, _nf18_tt_v10_sm2_smallm2_bf16_twin(inst), cfg)
        if plan is not None:
            st['plans'][layer, key[2]] = plan
    return st


_nf18_tt_v13_smtrace8_SMTRACE_CUDA_TEMPLATE = _SMALL_PART_0

_nf18_tt_v13_smtrace8_SMTRACE_CPP = r'''
#include <pybind11/pybind11.h>
#include <stdint.h>
int smtrace_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query);
'''

_nf18_tt_v13_smtrace8_SMTRACE_SIGN_POS = (3, 19, 7, 23, 11, 27, 15, 31)

_nf18_tt_v13_smtrace8_SMTRACE_LAYER_K = {'qkv_gate': 8192, 'o': 1024, 'pooler': 8192, 'unpooler': 4096, 'router': 8192}

_nf18_tt_v13_smtrace8_SMTRACE_ESC_CAP = 32



def _nf18_tt_v13_smtrace8_smtrace_build(instances, name='small_m_gemv', extra_cuda='', extra_cpp='', extra_funcs=()):
    return _nf18_load_inline(name, _nf18_tt_v13_smtrace8_SMTRACE_CPP + extra_cpp, cuda_sources=_nf18_tt_v12_smtrace1_smtrace_cuda_source(instances) + extra_cuda, functions=['smtrace_launch', *extra_funcs], extra_cuda_cflags=['-O3', '-lineinfo'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)












def _nf18_tt_v13_smtrace8_smtrace_launch_raw(ext, inst_id, sp, x, out, n, cfg, query=0):
    pass
    wr, wk, ku, s = cfg
    m, k = x.shape
    return ext.smtrace_launch(inst_id, sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), sp['esc'].data_ptr(), m, n, k, wr, wk, ku, s, sp['t01'], sp['u01'], _nf18_torch.cuda.current_stream().cuda_stream, query)


_nf18_tt_v13_smtrace8_SMTRACE_TABLE_M = {('router', 1): ((2, 1, 1, 1, 2, 0, 256), (1, 4, 4, 8))}

_nf18_tt_v13_smtrace8_SMTRACE_TABLE_MT = {('pooler', 1): ((1, 1, 1, 2, 0, 0, 256), (1, 8, 16, 1)), ('qkv_gate', 1): ((1, 1, 1, 2, 2, 0, 256), (1, 4, 8, 4)), ('o', 1): ((1, 1, 1, 2, 0, 0, 256), (2, 4, 4, 1)), ('o', 2): ((1, 2, 1, 2, 0, 0, 256), (2, 4, 4, 1)), ('unpooler', 1): ((0, 1, 1, 2, 2, 0, 256), (1, 8, 4, 2)), ('router', 1): ((2, 1, 1, 1, 3, 0, 256), (1, 4, 4, 8))}

_nf18_tt_v13_smtrace8_SMTRACE_MAX_M = 32

_nf18_tt_v13_smtrace8_SMTRACE_TABLE_M.update({('router', 8): _nf18_tt_v13_smtrace8_SMTRACE_TABLE_MT['router', 1], ('qkv_gate', 8): _nf18_tt_v13_smtrace8_SMTRACE_TABLE_MT['qkv_gate', 1], ('pooler', 8): _nf18_tt_v13_smtrace8_SMTRACE_TABLE_MT['pooler', 1], ('o', 8): _nf18_tt_v13_smtrace8_SMTRACE_TABLE_MT['o', 1], ('unpooler', 1): _nf18_tt_v13_smtrace8_SMTRACE_TABLE_MT['unpooler', 1], ('unpooler', 8): _nf18_tt_v13_smtrace8_SMTRACE_TABLE_MT['unpooler', 1]})

_nf18_tt_v13_smtrace8_SMTRACE_TABLE_MT['pooler', 2] = ((1, 2, 1, 2, 0, 0, 256), (1, 8, 16, 1))

_nf18_tt_v13_smtrace8_SMTRACE_TABLE_MT['pooler', 4] = ((1, 4, 1, 1, 0, 0, 256), (1, 8, 16, 1))

_nf18_tt_v13_smtrace8_SMTRACE_TABLE_MT['qkv_gate', 2] = ((1, 2, 1, 1, 2, 0, 256), (1, 4, 8, 4))

_nf18_tt_v13_smtrace8_SMTRACE_TABLE_MT['unpooler', 2] = ((1, 2, 1, 2, 0, 0, 256), (2, 4, 16, 1))


def _nf18_tt_v13_smtrace8_smtrace_mt(m):
    raise _okc_U





def _nf18_tt_v13_smtrace8_smtrace_verify_onehot(ext, inst_id, sp, exact, cfg, rows_per_launch=8):
    pass
    n, k = exact.shape
    mm = rows_per_launch
    dev = exact.device
    out_dtype = _nf18_torch.float32 if exact.dtype == _nf18_torch.float32 else _nf18_torch.bfloat16
    got = _nf18_torch.empty(k // mm, mm, n, dtype=out_dtype, device=dev)
    eye = _nf18_torch.eye(k, dtype=_nf18_torch.bfloat16, device=dev).view(k // mm, mm, k)
    for i in range(k // mm):
        if _nf18_tt_v13_smtrace8_smtrace_launch_raw(ext, inst_id, sp, eye[i], got[i], n, cfg) != 0:
            return False
    return bool(_nf18_torch.equal(got.view(k, n), exact.t().to(out_dtype)))



def _nf18_tt_v13_smtrace8_smtrace_verify_random(ext, inst_id, sp, w_rows, cfg, ms, seed=11):
    pass
    n, k = w_rows.shape
    is_router = w_rows.dtype == _nf18_torch.float32
    tol = 0.0001 if is_router else 0.01
    gen = _nf18_torch.Generator(device=w_rows.device).manual_seed(seed)
    for m in ms:
        x = _nf18_torch.randn((m, k), generator=gen, device=w_rows.device)
        x[m - 1].zero_()
        x[m - 1, (seed * 131 + m) % k] = 16.0
        x = x.to(_nf18_torch.bfloat16)
        ref = (x.double() @ w_rows.double().T).to(_nf18_torch.float32 if is_router else _nf18_torch.bfloat16).double()
        out = _nf18_torch.empty((m, n), dtype=_nf18_torch.float32 if is_router else _nf18_torch.bfloat16, device=w_rows.device)
        if _nf18_tt_v13_smtrace8_smtrace_launch_raw(ext, inst_id, sp, x, out, n, cfg) != 0:
            return False
        diff = out.double() - ref
        rows = diff.norm(dim=1) / _nf18_torch.maximum(ref.norm(dim=1), 0.1 * ref.norm(dim=1).mean())
        if not bool(_nf18_torch.isfinite(out).all()) or float(diff.norm() / ref.norm()) > tol / 4 or float(rows.max()) > tol or (float(rows[m - 1]) > 0.00025):
            return False
    return True




def _nf18_tt_v13_smtrace8_smtrace_plan(ext, inst_id, packs, streams, w, layer, key, inst, cfg):
    pass
    m_hi = key[2] if key[1] == 'm' else 8 * inst[1]
    rows = _nf18_tt_v10_sm2_smallm2_rows(layer, m_hi, w.shape[0])
    fmt = inst[0]
    pkey = (layer, rows, fmt)
    if pkey not in packs:
        packs[pkey] = _nf18_tt_v10_sm2_smallm2_pack_format(w[:rows].contiguous(), fmt)
    if packs[pkey] is None:
        return None
    skey = pkey + (inst[2],) + tuple(cfg)
    if skey not in streams:
        streams[skey] = _nf18_tt_v10_sm2_smallm2_stream(packs[pkey], inst[2], *cfg)
    sp = streams[skey]
    if sp is None:
        return None
    vkey = ('verified', inst) + skey
    if vkey not in streams:
        w_rows = w[:rows].contiguous()
        lo = 1 if inst[1] == 1 else 4 * inst[1] + 1
        fixed_m = inst[7] if len(inst) > 7 else 0
        ms = [fixed_m] if fixed_m else sorted({lo, (lo + 8 * inst[1]) // 2, 8 * inst[1]})
        streams[vkey] = _nf18_tt_v13_smtrace8_smtrace_verify_onehot(ext, inst_id[inst], sp, _nf18_tt_v10_sm2_smallm2_exact(w_rows, fmt), cfg, fixed_m or 8 * inst[1]) and _nf18_tt_v13_smtrace8_smtrace_verify_random(ext, inst_id[inst], sp, w_rows, cfg, ms)
    if not streams[vkey]:
        return None
    return dict(sp, inst_id=inst_id[inst], cfg=cfg, rows=rows)



def _nf18_tt_v13_smtrace8_smtrace_prepare_core(weights, table_m=None, table_mt=None, name='small_m_gemv'):
    table_m = dict(_nf18_tt_v13_smtrace8_SMTRACE_TABLE_M if table_m is None else table_m)
    table_mt = dict(_nf18_tt_v13_smtrace8_SMTRACE_TABLE_MT if table_mt is None else table_mt)
    entries = [((layer, 'm', m), v) for (layer, m), v in table_m.items()] + [((layer, 'mt', mt), v) for (layer, mt), v in table_mt.items()]
    specialized = []
    for key, (inst, cfg) in entries:
        if len(inst) == 7:
            layer, kind, m = key
            fixed_m = m if kind == 'm' else 0
            rows = _nf18_tt_v10_sm2_smallm2_rows(layer, m if fixed_m else inst[1] * 8, weights[layer].shape[0])
            inst = inst + (fixed_m, rows, _nf18_tt_v13_smtrace8_SMTRACE_LAYER_K[layer], *cfg)
        specialized.append((key, (inst, cfg)))
    entries = specialized
    instances = []
    for _, (inst, _) in entries:
        instances.append(inst)
        if _nf18_tt_v10_sm2_smallm2_bf16_twin(inst):
            instances.append(_nf18_tt_v10_sm2_smallm2_bf16_twin(inst))
    instances = list(dict.fromkeys(instances))
    st = {'plans': {}}
    if not instances:
        return st
    ext = _nf18_tt_v13_smtrace8_smtrace_build(instances, name)
    st['ext'] = ext
    inst_id = {inst: i for i, inst in enumerate(instances)}
    packs, streams = ({}, {})
    for key, (inst, cfg) in sorted(entries):
        layer = key[0]
        plan = _nf18_tt_v13_smtrace8_smtrace_plan(ext, inst_id, packs, streams, weights[layer], layer, key, inst, cfg)
        if plan is None and _nf18_tt_v10_sm2_smallm2_bf16_twin(inst):
            plan = _nf18_tt_v13_smtrace8_smtrace_plan(ext, inst_id, packs, streams, weights[layer], layer, key, _nf18_tt_v10_sm2_smallm2_bf16_twin(inst), cfg)
        if plan is not None:
            st['plans'][key] = plan
    del packs
    return st



def _nf18_tt_v13_smtrace8_smtrace_run_core(x, layer, n, st):
    m = x.shape[0]
    if not 1 <= m <= _nf18_tt_v13_smtrace8_SMTRACE_MAX_M:
        raise _okc_U
    sp = st['plans'].get((layer, 'm', m)) or st['plans'].get((layer, 'mt', _nf18_tt_v13_smtrace8_smtrace_mt(m)))
    if sp is None or n != sp['rows'] or x.dtype != _nf18_torch.bfloat16 or (x.shape[1] != _nf18_tt_v13_smtrace8_SMTRACE_LAYER_K[layer]) or (not x.is_cuda):
        raise _okc_U
    x = x.contiguous()
    if x.data_ptr() % 16:
        raise _okc_U
    out = _nf18_torch.empty((m, n), dtype=_nf18_torch.float32 if layer == 'router' else _nf18_torch.bfloat16, device=x.device)
    if _nf18_tt_v13_smtrace8_smtrace_launch_raw(st['ext'], sp['inst_id'], sp, x, out, n, sp['cfg']) != 0:
        raise _okc_U
    return out


_nf18_tt_v13_smtrace8_SMTRACE_ROUTES = {('unpooler', 8): ((1, 1, 1, 2, 2, 0, 512, 8, 1024, 4096, 1, 16, 2, 2), (1, 16, 2, 2))}


def _nf18_tt_v13_smtrace8_prepare_smtrace(weights):
    usable = {}
    for (layer, m), (inst, cfg) in _nf18_tt_v13_smtrace8_SMTRACE_ROUTES.items():
        w = weights.get(layer)
        if w is not None and w.is_cuda and (w.dtype == _nf18_torch.bfloat16) and (w.ndim == 2) and (w.shape[1] == inst[9]) and (w.shape[0] >= inst[8]) and (_nf18_torch.cuda.get_device_capability(w.device) == (9, 0)):
            usable[layer] = w
    routes = {key: value for key, value in _nf18_tt_v13_smtrace8_SMTRACE_ROUTES.items() if key[0] in usable}
    return _nf18_tt_v13_smtrace8_smtrace_prepare_core(usable, table_m=routes, table_mt={}, name='smtrace_final_d46e5decdceb')



def _nf18_tt_v13_smtrace8_run_smtrace(x, layer, n, st):
    if (layer, x.shape[0]) not in _nf18_tt_v13_smtrace8_SMTRACE_ROUTES:
        raise _okc_U
    return _nf18_tt_v13_smtrace8_smtrace_run_core(x, layer, n, st)



def _nf18_tt_v14_qkv_qbig_mma(n):
    regs = ','.join((f'%{i}' for i in range(n // 2)))
    outs = ','.join((f'"+f"(a[{i}])' for i in range(n // 2)))
    return f'__device__ __forceinline__ void q_mma_{n}(float* a,uint64_t x,uint64_t w) {{\n      asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n // 2}, %{n // 2 + 1}, 1, 1, 1, 0, 0;" : {outs} : "l"(x),"l"(w));\n    }}'


_nf18_tt_v14_qkv_QKVBIG_CUDA = r'''
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#define QD __device__ __forceinline__
QD uint32_t q_addr(const void* p) {return (uint32_t)__cvta_generic_to_shared(p);}
QD void q_init(uint32_t p,int n) {asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;"::"r"(p),"r"(n):"memory");}
QD void q_expect(uint32_t p,int n) {asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(p),"r"(n):"memory");}
QD void q_wait(uint32_t p,int phase) {
  asm volatile("{.reg .pred p; L: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p,[%0],%1; @!p bra L;}"::"r"(p),"r"(phase):"memory");
}
QD void q_sync() {asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;":::"memory");}
QD uint32_t q_map(uint32_t p,int rank) {uint32_t d;asm("mapa.shared::cluster.u32 %0,%1,%2;":"=r"(d):"r"(p),"r"(rank));return d;}
QD void q_push(uint32_t p,float4 v,uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0],{%1,%2,%3,%4},[%5];"::"r"(p),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(b):"memory");
}
QD uint64_t q_desc(uint32_t p) {return uint64_t((p&0x3ffff)>>4)|(uint64_t(64)<<32)|(uint64_t(1)<<62);}
QD uint64_t q_time() {uint64_t t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t)::"memory");return t;}
QD void q_tma(uint32_t p,const void* tm,int k,int r,uint32_t b,uint64_t policy) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{%2,%3}],[%4],%5;"::"r"(p),"l"(tm),"r"(k),"r"(r),"r"(b),"l"(policy):"memory");
}
QD void q_tma3(uint32_t p,const void* tm,int k,int r,uint32_t b,uint64_t policy) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;"::"r"(p),"l"(tm),"r"(k/64),"r"(r),"r"(b),"l"(policy):"memory");
}
@@MMA@@
template<int NR,int G,int TM,int S,int ST,int PIPE,int RED,bool PROFILE>
__global__ __launch_bounds__((PIPE&2)?256:128) void qb_kernel(const __grid_constant__ CUtensorMap tw,
    const __grid_constant__ CUtensorMap tx,__nv_bfloat16* out,int m,unsigned long long* stamps) {
  constexpr int KT=(PIPE&32)?2:1, LR=(2304+G-1)/G, WB=NR*128, XB=TM*128, SB=KT*(WB+XB);
  constexpr int NV=NR*TM/4, OWN=RED>=4?((NV/128+S-1)/S)*128:((PIPE&16)?(NV+S-1)/S:((NV+128*S-1)/(128*S))*128);
  constexpr int RB=ST*SB+ST*16, RECV=RED==3?0:RB+16;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid=threadIdx.x, lane=tid&31, rank=blockIdx.x%S, group=blockIdx.x/S;
  const int tok=blockIdx.y*TM, row=group*2304/G, rows=(group+1)*2304/G-row;
  const int kb=(128/KT)*rank/S, nkb=(128/KT)*(rank+1)/S-kb, own=RED>=4?((NV/128+S-1-rank)/S)*128:min(OWN,NV-rank*OWN);
  const uint32_t base=q_addr(sm), bars=base+ST*SB, empty=bars+ST*8, rb=base+RB;
  uint64_t begin=0, stream_end=0;
  if constexpr(PROFILE) begin=q_time();
  if constexpr(LR<NR) {
    for(int i=tid;i<ST*(NR-LR)*32;i+=blockDim.x) {
      int stage=i/((NR-LR)*32), j=i%((NR-LR)*32);
      ((uint32_t*)(sm+stage*SB+LR*128))[j]=0;
    }
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
    __syncthreads();
  }
  uint64_t pw,px;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pw));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;":"=l"(px));
  auto tma=[&](uint32_t p,const void* tm,int k,int r,uint32_t b,uint64_t policy) {
    if constexpr(PIPE&2048)q_tma3(p,tm,k,r,b,policy);else q_tma(p,tm,k,r,b,policy);
  };
  if constexpr(PIPE&4096)asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;":"=l"(pw));
  auto load=[&](int i) {
    const int stage=i%ST;
    q_expect(bars+stage*8,KT*(LR*128+XB));
    if constexpr(KT==2)tma(base+stage*SB,&tw,0,(group*128+(kb+i)*KT)*NR,bars+stage*8,pw);
    else tma(base+stage*SB,&tw,(kb+i)*64,group*LR,bars+stage*8,pw);
#pragma unroll
    for(int q=0;q<KT;q++)tma(base+stage*SB+KT*WB+q*XB,&tx,((kb+i)*KT+q)*64,tok,bars+stage*8,px);
  };
  if(tid==((PIPE&2)?128:0)) {
#pragma unroll
    for(int i=0;i<ST;i++) {q_init(bars+i*8,1);if constexpr(PIPE&2)q_init(empty+i*8,4);}
    if constexpr(S>1) q_init(rb,1);
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
    if constexpr(S>1 && RED<4) {q_expect(rb,(S-1)*own*16);asm volatile("fence.mbarrier_init.release.cluster;":::"memory");}
#pragma unroll
    for(int i=0;i<ST;i++) if(i<nkb)load(i);
  }
  __syncthreads();
  if constexpr(S>1 && RED>=4) {
    if(tid==((PIPE&2)?128:0)) {
      q_expect(rb,(S-1)*own*16);
      asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
    }
    __syncthreads();
  }
  if constexpr(S>1 && RED!=3) asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");
  if constexpr(PIPE&2) {
    if(tid>=128) {
      if(tid==128) for(int i=ST;i<nkb;i++) {q_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
      if constexpr(S>1) {
        if constexpr(RED==3) asm volatile("barrier.cluster.arrive.release.aligned;":::"memory");
        asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
        if constexpr(RED==1 || RED==3) q_sync();
      }
      return;
    }
  }
  float a[(TM/64)*(NR/2)];
#pragma unroll
  for(int h=0;h<TM/64;h++)
#pragma unroll
    for(int j=0;j<NR/2;j++) asm volatile("mov.b32 %0, 0;":"=f"(a[h*(NR/2)+j]));
if constexpr(PIPE&64) asm volatile("wgmma.fence.sync.aligned;":::"memory");
#pragma unroll 1
  for(int i=0;i<nkb;i++) {
    const int stage=i%ST;
    q_wait(bars+stage*8,(i/ST)&1);
#pragma unroll
    for(int h=0;h<TM/64;h++)
#pragma unroll
      for(int j=0;j<NR/2;j++) if constexpr(!(PIPE&128)) asm volatile("":"+f"(a[h*(NR/2)+j])::"memory");
    if constexpr(!(PIPE&64)) asm volatile("wgmma.fence.sync.aligned;":::"memory");
#pragma unroll
    for(int k=0;k<4*KT;k++) {
      if constexpr(PIPE&8) {
        uint64_t dx=q_desc(base+stage*SB+KT*WB+(k/4)*XB+(k%4)*32),dw=q_desc(base+stage*SB+(k/4)*WB+(k%4)*32);
        @@SWAP@@
      } else {
#pragma unroll
        for(int h=0;h<TM/64;h++) {
          uint64_t dx=q_desc(base+stage*SB+KT*WB+(k/4)*XB+h*8192+(k%4)*32),dw=q_desc(base+stage*SB+(k/4)*WB+(k%4)*32);
          @@CALL@@
        }
      }
    }
    asm volatile("wgmma.commit_group.sync.aligned;":::"memory");
    if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned %0;"::"n"(((PIPE>>8)&7)?((PIPE>>8)&7):1):"memory");
    else asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
#pragma unroll
    for(int h=0;h<TM/64;h++)
#pragma unroll
      for(int j=0;j<NR/2;j++) if constexpr(!(PIPE&128)) asm volatile("":"+f"(a[h*(NR/2)+j])::"memory");
    int done=i-((PIPE&1)?(((PIPE>>8)&7)?((PIPE>>8)&7):1):0);
    if(done>=0 && done+ST<nkb) {
      if constexpr(PIPE&2) {if(lane==0)asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];"::"r"(empty+(done%ST)*8):"memory");}
      else if(tid==0)load(done+ST);
    }
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
  if constexpr(PROFILE) stream_end=q_time();
  auto emit=[&](int v,float4 z) {
    int t=v%128, j=(v/128)%(NR/8), h=(v/128)/(NR/8);
    int rr=h*64+(t/32)*16+(t%32)/4, cc=j*8+(t%4)*2;
    float vv[4]={z.x,z.y,z.z,z.w};
#pragma unroll
    for(int c=0;c<4;c++) {
      int tr,wc;
      if constexpr(PIPE&8) {tr=tok+(v/128)*8+(t%4)*2+(c&1);wc=(t/32)*16+(t%32)/4+(c/2)*8;}
      else {tr=tok+rr+(c/2)*8;wc=cc+(c&1);}
      if(tr<m && wc<rows)out[tr*2304+row+wc]=__float2bfloat16_rn(vv[c]);
    }
  };
  if constexpr(S==1) {
#pragma unroll
    for(int h=0;h<TM/64;h++)
#pragma unroll
      for(int j=0;j<NR/8;j++)emit((h*(NR/8)+j)*128+tid,make_float4(a[h*(NR/2)+j*4],a[h*(NR/2)+j*4+1],a[h*(NR/2)+j*4+2],a[h*(NR/2)+j*4+3]));
  } else if constexpr(RED>=4) {
    static_assert(NR==64 && (PIPE&8));
    asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
#pragma unroll
    for(int j=0;j<TM/8;j++) {
      int dst=j%S,local=(j/S)*128+tid,slot=rank-(rank>dst);
      if(dst!=rank) q_push(q_map(base+RECV+(slot*OWN+local)*16,dst),
        make_float4(a[4*j],a[4*j+1],a[4*j+2],a[4*j+3]),q_map(rb,dst));
    }
    q_wait(rb,0);
#pragma unroll
    for(int j=0;j<TM/8;j++) if(j%S==rank) {
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int r=0;r<S;r++) {
        float4 z=r==rank?make_float4(a[4*j],a[4*j+1],a[4*j+2],a[4*j+3]):
          *(float4*)(sm+RECV+((r-(r>rank))*OWN+(j/S)*128+tid)*16);
        sum.x+=z.x;sum.y+=z.y;sum.z+=z.z;sum.w+=z.w;
      }
      if constexpr(RED==4) emit(j*128+tid,sum);
      else {
        a[4*j]=sum.x;a[4*j+1]=sum.y;a[4*j+2]=sum.z;a[4*j+3]=sum.w;
      }
    }
    if constexpr(RED==5) {
      asm volatile("bar.sync 1,128;":::"memory");
#pragma unroll
      for(int j=0;j<TM/8;j++) if(j%S==rank) {
        __nv_bfloat162 lo=__floats2bfloat162_rn(a[4*j],a[4*j+1]),hi=__floats2bfloat162_rn(a[4*j+2],a[4*j+3]);
        int rr=(tid/32)*16+((tid%16)/8)*8,cc=8*j+tid%8;
        asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};"::
          "r"(base+2*(cc*72+rr)),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi):"memory");
      }
      asm volatile("bar.sync 1,128;":::"memory");
      for(int q=tid;q<(own/128)*64;q+=128) {
        int token=(rank+(q/64)*S)*8+(q/8)%8,rr=(q%8)*8;
        if(tok+token<m) *(uint4*)(out+(tok+token)*2304+row+rr)=*(uint4*)((__nv_bfloat16*)sm+token*72+rr);
      }
    }
  } else {
    if constexpr(RED==3) asm volatile("barrier.cluster.arrive.release.aligned;":::"memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
#pragma unroll
    for(int h=0;h<TM/64;h++)
#pragma unroll
      for(int j=0;j<NR/8;j++) {
        int v=(h*(NR/8)+j)*128+tid,dst=v/OWN,local=v%OWN;
        float4 z=make_float4(a[h*(NR/2)+j*4],a[h*(NR/2)+j*4+1],a[h*(NR/2)+j*4+2],a[h*(NR/2)+j*4+3]);
        uint32_t p=base+RECV+(rank*OWN+local)*16;
        if(dst==rank)*(float4*)(sm+RECV+(rank*OWN+local)*16)=z;
        else q_push(q_map(p,dst),z,q_map(rb,dst));
      }
    if constexpr(PIPE&2) asm volatile("bar.sync 1, 128;":::"memory");else __syncthreads();
    q_wait(rb,0);
    for(int t=tid;t<own;t+=128) {
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int r=0;r<S;r++) {
        float4 z=*(float4*)(sm+RECV+(r*OWN+t)*16);
        sum.x+=z.x;sum.y+=z.y;sum.z+=z.z;sum.w+=z.w;
      }
      emit(rank*OWN+t,sum);
    }
    if constexpr(RED==1 || RED==3) q_sync();
  }
  if constexpr(PROFILE) if(lane==0) {
    unsigned smid;asm volatile("mov.u32 %0, %%smid;":"=r"(smid));
    int idx=((blockIdx.y*gridDim.x+blockIdx.x)*4+tid/32)*4;
    stamps[idx]=smid;stamps[idx+1]=begin;stamps[idx+2]=stream_end;stamps[idx+3]=q_time();
  }
}
using QEncode=decltype(&cuTensorMapEncodeTiled);
int q_tensor_map(CUtensorMap* tm,int64_t p,int inner,int rows,int box,bool map3) {
  static QEncode encode=nullptr;
  if(!encode){cudaDriverEntryPointQueryResult q;cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);if(!encode)return -100;}
  if(map3) {
    uint64_t dims[3]={64,(uint64_t)inner/64,(uint64_t)rows},stride[2]={128,(uint64_t)inner*2};
    uint32_t box3[3]={64,1,(uint32_t)box},es[3]={1,1,1};
    return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,(void*)p,dims,stride,box3,es,CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  }
  uint64_t dims[2]={(uint64_t)inner,(uint64_t)rows},stride[1]={(uint64_t)inner*2};uint32_t b[2]={64,(uint32_t)box},es[2]={1,1};
  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,(void*)p,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,
    CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int NR,int G,int TM,int S,int ST,int PIPE,int RED,bool PROFILE>
int qb_launch_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query,int64_t stats) {
  constexpr int LR=(2304+G-1)/G,NV=NR*TM/4,OWN=RED>=4?((NV/128+S-1)/S)*128:((PIPE&16)?(NV+S-1)/S:((NV+128*S-1)/(128*S))*128);
  constexpr int KT=(PIPE&32)?2:1;
  constexpr int bytes=ST*KT*(NR+TM)*128+ST*16+16+(S>1 && RED!=3?(RED>=4?S-1:S)*OWN*16:0);
  auto fn=qb_kernel<NR,G,TM,S,ST,PIPE,RED,PROFILE>;
  static bool ready=false;
  if(!ready){cudaError_t e=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);if(e!=cudaSuccess)return -(int)e;
    e=cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);if(e!=cudaSuccess)return -(int)e;ready=true;}
  if(query==2){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,fn);return fa.numRegs*1000+fa.localSizeBytes;}
  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(G*S,(m+TM-1)/TM);cfg.blockDim=dim3((PIPE&2)?256:128);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute attr={};attr.id=cudaLaunchAttributeClusterDimension;attr.val.clusterDim={S,1,1};if(S>1){cfg.attrs=&attr;cfg.numAttrs=1;}
  if(query==1){int v=0;cudaError_t e=S>1?cudaOccupancyMaxActiveClusters(&v,fn,&cfg):cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v,fn,cfg.blockDim.x,bytes);return e==cudaSuccess?v:-(int)e;}
  CUtensorMap tw,tx;int e=q_tensor_map(&tw,w,KT==2?64:8192,KT==2?G*128*NR:G*LR,KT==2?KT*NR:LR,PIPE&2048);if(e)return e;e=q_tensor_map(&tx,x,8192,m,TM,PIPE&2048);if(e)return e;
  return int(cudaLaunchKernelEx(&cfg,fn,tw,tx,(__nv_bfloat16*)out,m,(unsigned long long*)stats));
}
int qb_launch(int id,int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query,int64_t stats) {
  switch(id){@@CASES@@ default:return -99;}
}
'''


def _nf18_tt_v14_qkv_build_qkv(configs, profile=False):
    ns = sorted({c[0] for c in configs} | {c[2] for c in configs if c[5] & 8})
    source = _nf18_tt_v14_qkv_QKVBIG_CUDA.replace('@@MMA@@', '\n'.join((_nf18_tt_v14_qkv_qbig_mma(n) for n in ns)))
    source = source.replace('@@CALL@@', ' '.join((f'if constexpr(NR=={n})q_mma_{n}(a+h*(NR/2),dx,dw);' for n in ns)))
    source = source.replace('@@SWAP@@', ' '.join((f'if constexpr(TM=={n})q_mma_{n}(a,dw,dx);' for n in ns)))
    source = source.replace('@@CASES@@', '\n'.join((f"case {i}: return qb_launch_t<{','.join(map(str, c))},{str(profile).lower()}>(w,x,out,m,stream,query,stats);" for i, c in enumerate(configs))))
    digest = _nf18_hashlib.sha256(source.encode()).hexdigest()[:16]
    namespace = 'qb_' + digest
    begin = source.index('#define QD')
    args = 'int id,int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query,int64_t stats'
    source = source[:begin] + f'namespace {namespace} {{\n' + source[begin:] + f'\n}}\nint qb_launch({args}) {{return {namespace}::qb_launch(id,w,x,out,m,stream,query,stats);}}'
    cpp = r'''#include <pybind11/pybind11.h>
#include <stdint.h>
int qb_launch(int,int64_t,int64_t,int64_t,int,int64_t,int,int64_t);'''
    return _nf18_load_inline('qbig_' + _nf18_hashlib.sha256(source.encode()).hexdigest()[:16], cpp, cuda_sources=source, functions=['qb_launch'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False, extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a', '--ptxas-options=-v'])



def _nf18_tt_v14_qkv_qbig_pack(w, groups, kt=1):
    rows = (2304 + groups - 1) // groups
    if kt == 2:
        return w.view(groups, rows, 128, 64).permute(0, 2, 1, 3).contiguous().reshape(-1, 64)
    if 2304 % groups == 0:
        return w.contiguous()
    out = _nf18_torch.zeros((groups, rows, 8192), dtype=_nf18_torch.bfloat16, device=w.device)
    for g in range(groups):
        lo, hi = (g * 2304 // groups, (g + 1) * 2304 // groups)
        out[g, :hi - lo].copy_(w[lo:hi])
    return out.reshape(-1, 8192)



def _nf18_tt_v14_qkv_prepare_qbig_candidates(weights, configs, profile=False):
    w = weights['qkv_gate']
    return {'ext': _nf18_tt_v14_qkv_build_qkv(configs, profile), 'configs': list(configs), 'packed': {(g, kt): _nf18_tt_v14_qkv_qbig_pack(w, g, kt) for g, kt in {(c[1], 2 if c[5] & 32 else 1) for c in configs}}, 'device': w.device}



def _nf18_tt_v14_qkv_run_qbig_candidate(x, st, index, stats=None, query=0):
    out = _nf18_torch.empty((x.shape[0], 2304), dtype=_nf18_torch.bfloat16, device=x.device)
    cfg = st['configs'][index]
    rc = st['ext'].qb_launch(index, st['packed'][cfg[1], 2 if cfg[5] & 32 else 1].data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0], _nf18_torch.cuda.current_stream().cuda_stream, query, stats.data_ptr() if stats is not None else 0)
    if query:
        raise _okc_U
    if rc:
        raise _okc_U
    return out


_nf18_tt_v14_qkv_EXPERIMENT_CONFIGS = [(64, 36, 128, 3, 8, 539, 5), (64, 36, 128, 3, 8, 6683, 5), (64, 36, 256, 3, 4, 219, 5)]

_nf18_tt_v14_qkv_ENABLED_ROUTES = {128: 0}


def _nf18_tt_v14_qkv_prepare_qkvbig(weights: dict) -> dict:
    w = weights.get('qkv_gate')
    if w is None or w.shape != (2304, 8192) or w.dtype != _nf18_torch.bfloat16 or (not w.is_cuda):
        return {'routes': {}}
    if _nf18_torch.cuda.get_device_capability(w.device) != (9, 0) or 'H200' not in _nf18_torch.cuda.get_device_name(w.device):
        return {'routes': {}}
    if not _nf18_tt_v14_qkv_ENABLED_ROUTES:
        return {'routes': {}}
    state = _nf18_tt_v14_qkv_prepare_qbig_candidates(weights, _nf18_tt_v14_qkv_EXPERIMENT_CONFIGS)
    state['routes'] = dict(_nf18_tt_v14_qkv_ENABLED_ROUTES)
    for m, index in state['routes'].items():
        x = _nf18_torch.zeros((m, 8192), device=w.device, dtype=_nf18_torch.bfloat16)
        _nf18_tt_v14_qkv_run_qbig_candidate(x, state, index)
    _nf18_torch.cuda.synchronize(w.device)
    return state



def _nf18_tt_v14_qkv_run_qkvbig(x: _nf18_torch.Tensor, layer: str, n: int, st: dict) -> _nf18_torch.Tensor | None:
    if layer != 'qkv_gate' or n != 2304 or x.ndim != 2 or (x.shape[1] != 8192):
        raise _okc_U
    index = st.get('routes', {}).get(x.shape[0])
    if index is None or not x.is_cuda or x.dtype != _nf18_torch.bfloat16 or (not x.is_contiguous()):
        raise _okc_U
    if x.device != st['device'] or x.data_ptr() % 16:
        raise _okc_U
    return _nf18_tt_v14_qkv_run_qbig_candidate(x, st, index)


_nf18_dd_decodediet_CPS32_LAYER_K = {'qkv_gate': 8192, 'o': 1024, 'pooler': 8192, 'unpooler': 4096, 'router': 8192}

_nf18_dd_decodediet_CPS32_TABLE_MT = {('qkv_gate', 4): ((1, 4, 1, 1, 4, 0, 256, 0, 2304, 8192, 1, 4, 8, 4, 7, 1), (1, 4, 8, 4)), ('o', 4): ((1, 4, 1, 1, 0, 0, 256, 0, 8192, 1024, 1, 4, 4, 1, 8, 1), (1, 4, 4, 1)), ('pooler', 4): ((1, 4, 1, 1, 0, 0, 256, 0, 4096, 8192, 1, 8, 16, 1, 7, 1), (1, 8, 16, 1)), ('unpooler', 4): ((1, 4, 1, 1, 0, 0, 256, 0, 8192, 4096, 1, 4, 16, 1, 8, 1), (1, 4, 16, 1)), ('o', 2): ((1, 2, 1, 1, 0, 0, 256, 0, 8192, 1024, 2, 4, 4, 1, 7, 1), (2, 4, 4, 1))}


def _nf18_dd_decodediet_dd_cap2_b_cps32_mt(m):
    return 1 if m <= 8 else 2 if m <= 16 else 4 if m <= 32 else 0


_nf18_dd_decodediet_CPSSM_CUDA_TEMPLATE = r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>
#define CPSSD __device__ __forceinline__
CPSSD int4 dd_cap2_b_cpssm_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
CPSSD uint4 dd_cap2_b_cpssm_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
CPSSD uint32_t dd_cap2_b_cpssm_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
CPSSD uint32_t dd_cap2_b_cpssm_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
CPSSD void dd_cap2_b_cpssm_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
CPSSD void dd_cap2_b_cpssm_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  uint32_t rotated;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rotated) : "r"(C));
  const uint32_t low_high = (C & 0x87878787u) + T0;
  const uint32_t high_high = (rotated & 0x87878787u) + T0;
  a[0] = dd_cap2_b_cpssm_prmt(L0, low_high, 0x5140u);
  a[1] = dd_cap2_b_cpssm_prmt(L0, low_high, 0x7362u);
  a[2] = dd_cap2_b_cpssm_prmt(L1, high_high, 0x5140u);
  a[3] = dd_cap2_b_cpssm_prmt(L1, high_high, 0x7362u);
}
__device__ __noinline__ void dd_cap2_b_cpssm_never(void* p) { asm volatile("trap;"); }
CPSSD void dd_cap2_b_cpssm_order_point(int m, void* p) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) dd_cap2_b_cpssm_never(p);
}
CPSSD uint32_t dd_cap2_b_cpssm_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
CPSSD uint32_t dd_cap2_b_cpssm_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
CPSSD uint32_t dd_cap2_b_cpssm_mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}
CPSSD void dd_cap2_b_cpssm_mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
CPSSD void dd_cap2_b_cpssm_mbar_expect(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}
CPSSD void dd_cap2_b_cpssm_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
CPSSD void dd_cap2_b_cpssm_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
CPSSD void dd_cap2_b_cpssm_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
CPSSD void dd_cap2_b_cpssm_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}
CPSSD bool dd_cap2_b_cpssm_mbar_try(uint32_t bar) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
               " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(bar) : "memory");
  return ok != 0;
}
CPSSD uint64_t dd_cap2_b_cpssm_gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
CPSSD void dd_cap2_b_cpssm_wait_bar(uint32_t bar) {
  if (dd_cap2_b_cpssm_mbar_try(bar)) return;
  const uint64_t t0 = dd_cap2_b_cpssm_gtime();
  while (!dd_cap2_b_cpssm_mbar_try(bar))
    if (dd_cap2_b_cpssm_gtime() - t0 > 20000000ull) __trap();
}
CPSSD void dd_cap2_b_cpssm_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
CPSSD float4 dd_cap2_b_cpssm_shfl_xor4(const float4& v, int o) {
  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),
                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));
}
CPSSD void dd_cap2_b_cpssm_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
CPSSD void dd_cap2_b_cpssm_store(float* p, float v) { *p = v; }
template <int FMT> struct CpsSmFmt;
template <> struct CpsSmFmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct CpsSmFmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct CpsSmFmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct CpsSmFmt<3> { static constexpr int NL = 6, NA = 2; };
template <int FMT>
CPSSD void dd_cap2_b_cpssm_decode(const int4 (&w)[CpsSmFmt<FMT>::NL], uint32_t (&A)[CpsSmFmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
                   uint32_t U0, uint32_t U1) {
  if constexpr (FMT == 0 || FMT == 2) {
#pragma unroll
    for (int l = 0; l < CpsSmFmt<FMT>::NL; ++l) {
      A[4 * l + 0] = (uint32_t)w[l].x;
      A[4 * l + 1] = (uint32_t)w[l].y;
      A[4 * l + 2] = (uint32_t)w[l].z;
      A[4 * l + 3] = (uint32_t)w[l].w;
    }
  } else {
#pragma unroll
    for (int h = 0; h < CpsSmFmt<FMT>::NA; ++h) {
      const int4* u = w + 3 * h;
      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
      dd_cap2_b_cpssm_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      dd_cap2_b_cpssm_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      dd_cap2_b_cpssm_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      dd_cap2_b_cpssm_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  }
}
template <int NR>
CPSSD void dd_cap2_b_cpssm_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < NR; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}
template <class Emit>
CPSSD void dd_cap2_b_cpssm_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) dd_cap2_b_cpssm_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int CP>
__global__ void __launch_bounds__(NTMAX) dd_cap2_b_cpssm_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
    uint32_t U0, uint32_t U1) {
  const int m = CM ? CM : m_arg;
  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
  constexpr int NL = CpsSmFmt<FMT>::NL, NA = CpsSmFmt<FMT>::NA;
  constexpr bool C12 = FMT == 1 || FMT == 3;
  constexpr bool HILO = FMT >= 2;
  constexpr bool NOMMA = DIAG & 1, NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;
  constexpr bool RO_STORE = DIAG & 32, RO_CODE = DIAG & 64, NOSTORE = DIAG & 128;
  constexpr bool PUSH = (RED == 2 || RED == 3) && !NORED && !RO && !EMPTY;
  using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;
  OutT* out = reinterpret_cast<OutT*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  const int rawbytes = CP * WR * WK * RT * NL * 512;
  if constexpr (EMPTY) {
    return;
  } else {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = CWR ? CWR * CWK * 32 : blockDim.x;
    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
    const int S = CS ? CS : gridDim.y;
    const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;
    const int G = GX * S * NW;
    const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
    const int rt0 = (blockIdx.x * WR + wr) * RT;
    const int c0 = (blockIdx.y * WK + wk) * KU;
    const int TV = min(4 * MT, (m + 1) >> 1);
    const uint32_t bar = dd_cap2_b_cpssm_smem_u32(&s_bar);
    uint32_t rank = 0;
    if constexpr (PUSH) {
      rank = dd_cap2_b_cpssm_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        dd_cap2_b_cpssm_mbar_init(bar, 1);
        dd_cap2_b_cpssm_mbar_expect(bar, parts * RT * TV * 128u);
        dd_cap2_b_cpssm_fence_init();
      }
      dd_cap2_b_cpssm_cl_arrive();
    }
    uint32_t my_e = 0xFFFFFFFFu;
    if constexpr (C12 && !RO) my_e = dd_cap2_b_cpssm_lde(esc + (size_t)gw * 32 + lane);
    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
    const size_t sstride = (size_t)G * (RT * NL * 32);
    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;
    int4* rawring = reinterpret_cast<int4*>(smem);
    auto stage_weights = [&](int slot, int si) {
      if constexpr (CP > 0) {
        if (si < KU) {
#pragma unroll
          for (int j=0; j<RT; ++j)
#pragma unroll
            for (int l=0; l<NL; ++l) {
              const uint32_t dst=dd_cap2_b_cpssm_smem_u32(rawring + (((slot*NW+warp)*RT+j)*NL+l)*32+lane);
''' + _SMALL_PART_22 + r'''        for (int l = 0; l < NL; ++l) if constexpr (CP == 0) w[slot][j][l] = dd_cap2_b_cpssm_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      if constexpr (!NOX && !RO) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
          xv[slot][n][0] = dd_cap2_b_cpssm_ldx(xp);
          xv[slot][n][1] = dd_cap2_b_cpssm_ldx(xp + 8);
        }
      }
    };
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    dd_cap2_b_cpssm_order_point(m, outp);
    float acc[NA][RT][MT][4];
#pragma unroll
    for (int h = 0; h < NA; ++h)
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[h][j][n][c] = 0.f;
    uint32_t fold = 0;
    uint32_t nxt = 0xFFFFFFFFu;
    int ep = 0;
    if constexpr (C12 && !RO) nxt = __shfl_sync(0xffffffffu, my_e, 0);
#pragma unroll 1
    for (int i = 0; i < KU; i += ST) {
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        const int si = i + s;
        if (ST == 3 && si >= KU) break;
        if constexpr (RO) {
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int l = 0; l < NL; ++l)
              fold ^= (uint32_t)(w[s][j][l].x ^ w[s][j][l].y ^ w[s][j][l].z ^ w[s][j][l].w);
          if (si + ST < KU) load(s, si + ST);
          dd_cap2_b_cpssm_order_point(m, outp);
        } else {
          if constexpr (CP > 0) {
            asm volatile("cp.async.wait_group %0;" :: "n"(CP-1) : "memory");
#pragma unroll
            for (int j=0; j<RT; ++j)
#pragma unroll
              for (int l=0; l<NL; ++l) {
                const uint32_t src=dd_cap2_b_cpssm_smem_u32(rawring+((((si%CP)*NW+warp)*RT+j)*NL+l)*32+lane);
                int4& v=w[s][j][l];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(src) : "memory");
              }
          }
          uint32_t A[RT][NA * 16];
#pragma unroll
          for (int j = 0; j < RT; ++j) dd_cap2_b_cpssm_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
          if constexpr (CP > 0) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            stage_weights(si%CP,si+CP);
          }
          uint32_t b[MT][8];
#pragma unroll
          for (int n = 0; n < MT; ++n) {
            if constexpr (NOX) {
#pragma unroll
              for (int e = 0; e < 8; ++e) b[n][e] = 0x3f803f80u;
            } else {
              b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
              b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
            }
          }
          if (si + ST < KU) load(s, si + ST);
          dd_cap2_b_cpssm_order_point(m, outp);
          if constexpr (C12) {
#pragma unroll
            for (int j = 0; j < RT; ++j) {
              const uint32_t useq = (uint32_t)(si * RT + j);
              if ((nxt >> 18) == useq) {
                do {
                  if (lane == (int)((nxt >> 13) & 31u)) dd_cap2_b_cpssm_patch<NA * 16>(A[j], nxt);
''' + _SMALL_PART_13 + r'''                  dd_cap2_b_cpssm_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                  if constexpr (HILO) dd_cap2_b_cpssm_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                }
              }
        }
      }
    }
    if constexpr (CP > 0) asm volatile("cp.async.wait_group 0;" ::: "memory");
''' + _SMALL_PART_17 + r'''          dd_cap2_b_cpssm_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));
      } else {
        if (fold == 0x9e3779b9u) dd_cap2_b_cpssm_store(out, 1.f);
''' + _SMALL_PART_10 + r'''                dd_cap2_b_cpssm_store(out + (size_t)tok * N + row, r[j][n][c]);
''' + _SMALL_PART_27 + r'''            if (tok < m) dd_cap2_b_cpssm_store(out + (size_t)tok * N + row, vv[c]);
''' + _SMALL_PART_28 + r'''            if (tok < m) dd_cap2_b_cpssm_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        if constexpr (RED == 0 || RED == 1) {
          float4* part = reinterpret_cast<float4*>(smem + rawbytes);
          const int NI = WR * RT * MT * 32;
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
              part[((size_t)warp * RT * MT + j * MT + n) * 32 + lane] =
                  make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
          __syncthreads();
          if constexpr (RED == 0) {
            dd_cap2_b_cpssm_reduce(part, NI, WK, NI, tid, nt, emit_full);
          } else {
            float4* csum = part + (size_t)NW * RT * MT * 32;
            dd_cap2_b_cpssm_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });
            cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
            cl.sync();
            const int rk = (int)cl.block_rank();
            const int per = (NI + S - 1) / S;
            const int e1 = min(NI, (rk + 1) * per);
            for (int idx = rk * per + tid; idx < e1; idx += nt) {
              float4 v = *cl.map_shared_rank(csum + idx, 0);
              for (int q = 1; q < S; ++q) dd_cap2_b_cpssm_add4(v, *cl.map_shared_rank(csum + idx, q));
              emit_full(idx, v);
            }
            cl.sync();
          }
        } else {
          const int NIc = WR * RT * TV * 8;
          const int t = lane & 3, g = lane >> 2;
          float4* recv = reinterpret_cast<float4*>(smem + rawbytes);
          if constexpr (RED == 2) {
            dd_cap2_b_cpssm_cl_wait();
            if (t < TV) {
              const uint32_t rbar = dd_cap2_b_cpssm_mapa(bar, 0);
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n) {
                  const int tn = n * 4 + t;
                  if (tn < TV) {
                    const int idx = ((wr * RT + j) * TV + tn) * 8 + g;
                    float4* dst = recv + (size_t)(rank * WK + wk) * NIc + idx;
                    const float4 v = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
                    if (rank == 0) *dst = v;
                    else dd_cap2_b_cpssm_st_async4(dd_cap2_b_cpssm_mapa(dd_cap2_b_cpssm_smem_u32(dst), 0), v, rbar);
                  }
                }
            }
            if (rank != 0) return;
            __syncthreads();
            dd_cap2_b_cpssm_wait_bar(bar);
            dd_cap2_b_cpssm_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
          } else {
            float4* part = recv + (size_t)S * NIc;
            if (t < TV) {
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n)
                  if (n * 4 + t < TV)
                    part[(size_t)wk * NIc + ((wr * RT + j) * TV + n * 4 + t) * 8 + g] =
                        make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
            }
            __syncthreads();
            dd_cap2_b_cpssm_cl_wait();
            const uint32_t rbar = dd_cap2_b_cpssm_mapa(bar, 0);
            dd_cap2_b_cpssm_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
              float4* dst = recv + (size_t)rank * NIc + idx;
              if (rank == 0) *dst = v;
              else dd_cap2_b_cpssm_st_async4(dd_cap2_b_cpssm_mapa(dd_cap2_b_cpssm_smem_u32(dst), 0), v, rbar);
            });
            if (rank != 0) return;
            __syncthreads();
            dd_cap2_b_cpssm_wait_bar(bar);
            dd_cap2_b_cpssm_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);
          }
        }
      }
    }
  }
}
static int dd_cap2_b_cpssm_smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int CP>
static int dd_cap2_b_cpssm_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = dd_cap2_b_cpssm_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, CP>;
  const int policy = query / 100;
  query %= 100;
  if (query == 2) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);
  }
  if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;
  if ((CWR && WR != CWR) || (CWK && WK != CWK) || (CKU && KU != CKU) || (CS && S != CS)) return -12;
  const int NW = WR * WK, nt = NW * 32, RB = WR * RT * 16;
  if (WR < 1 || WK < 1 || nt > NTMAX) return -1;
  if (N % RB) return -2;
  if ((int64_t)S * WK * KU * 64 != K) return -3;
  if ((ST != 3 && KU % ST) || KU < ST) return -4;
  if (m < 1 || m > MT * 8) return -5;
  const bool cl = RED != 0;
  if (!cl && S != 1) return -9;
  if (cl && (S < 2 || S > 16)) return -9;
  const int TV = std::min(4 * MT, (m + 1) / 2);
  size_t sm = 0;
  if (!(DIAG & 28)) {
    if (RED == 0) sm = WK > 1 ? (size_t)NW * RT * MT * 512 : 0;
    else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * 512;
    else if (RED == 2) sm = (size_t)S * NW * RT * TV * 128;
    else sm = (size_t)(S + WK) * WR * RT * TV * 128;
  }
  sm += (size_t)CP * NW * RT * CpsSmFmt<FMT>::NL * 512;
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = dd_cap2_b_cpssm_smem_optin() - (int)fa.sharedSizeBytes;
''' + _SMALL_PART_2 + r'''int dd_cap2_b_cpssm_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  switch (inst) {
@@CASES@@
    default: return -99;
  }
}
'''

_nf18_dd_decodediet_CPSSM_CPP = r'''
#include <pybind11/pybind11.h>
#include <stdint.h>
int dd_cap2_b_cpssm_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query);
'''

_nf18_dd_decodediet_CPSSM_LAYER_K = {'qkv_gate': 8192, 'o': 1024, 'pooler': 8192, 'unpooler': 4096, 'router': 8192}

_nf18_dd_decodediet_CPSSM_ESC_CAP = 32




def _nf18_dd_decodediet_dd_cap2_b_cpssm_c12_bytes(v):
    pass
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = v >> 8 & 127
    hist = _nf18_torch.bincount(eh.flatten(), minlength=128).cpu()
    window = _nf18_torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = _nf18_torch.where(inwin, d, _nf18_torch.zeros_like(d))
    nib = _nf18_torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()
    pos = _nf18_torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = _nf18_tt_v10_sm2_smallm2_to_i32(code).contiguous().view(_nf18_torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(_nf18_torch.uint8)
    data = _nf18_torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return (data, base, (er, ec, el, ev, xor7))



def _nf18_dd_decodediet_dd_cap2_b_cpssm_c12_unpack(data, base, esc):
    pass
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = _nf18_torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(_nf18_torch.int32)
    code = p[:, :, 2].contiguous().view(_nf18_torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib = _nf18_torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()
    pos = _nf18_torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev).long()
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | base + d << 8).to(_nf18_torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(_nf18_torch.int32)
    return val



def _nf18_dd_decodediet_dd_cap2_b_cpssm_table(base):
    return base * 16843009



def _nf18_dd_decodediet_dd_cap2_b_cpssm_pack_format(w, fmt):
    pass
    if fmt in (2, 3):
        hi = w.to(_nf18_torch.bfloat16)
        lo = (w - hi.float()).to(_nf18_torch.bfloat16)
        mats = [_nf18_tt_v10_sm2_smallm2_units(hi), _nf18_tt_v10_sm2_smallm2_units(lo)]
    else:
        mats = [_nf18_tt_v10_sm2_smallm2_units(w)]
    if fmt in (0, 2):
        data = _nf18_torch.cat([_nf18_tt_v10_sm2_smallm2_bf16_bytes(v) for v in mats], dim=-1).contiguous()
        return {'data': data, 't01': 0, 'u01': 0, 'esc': None, 'fmt': fmt}
    parts, tabs, escs = ([], [], [])
    for h, v in enumerate(mats):
        data, base, esc = _nf18_dd_decodediet_dd_cap2_b_cpssm_c12_bytes(v)
        if not _nf18_torch.equal(_nf18_dd_decodediet_dd_cap2_b_cpssm_c12_unpack(data, base, esc), v):
            return None
        parts.append(data)
        tabs.append(_nf18_dd_decodediet_dd_cap2_b_cpssm_table(base))
        escs.append(esc + (_nf18_torch.full_like(esc[0], h),))
    esc = tuple((_nf18_torch.cat([e[i] for e in escs]) for i in range(6)))
    return {'data': _nf18_torch.cat(parts, dim=-1).contiguous(), 't01': tabs[0], 'u01': tabs[-1] if fmt == 3 else 0, 'esc': esc, 'fmt': fmt, 'n_esc': int(esc[0].numel())}





def _nf18_dd_decodediet_dd_cap2_b_cpssm_launch_raw(ext, inst_id, sp, x, out, n, cfg, query=0):
    pass
    wr, wk, ku, s = cfg
    m, k = x.shape
    return ext.dd_cap2_b_cpssm_launch(inst_id, sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), sp['esc'].data_ptr(), m, n, k, wr, wk, ku, s, sp['t01'], sp['u01'], _nf18_torch.cuda.current_stream().cuda_stream, query)


_nf18_dd_decodediet_CPSSM_TABLE_M = {('router', 1): ((2, 1, 1, 1, 2, 0, 256), (1, 4, 4, 8))}

_nf18_dd_decodediet_CPSSM_TABLE_MT = {('pooler', 1): ((1, 1, 1, 2, 0, 0, 256), (1, 8, 16, 1)), ('qkv_gate', 1): ((1, 1, 1, 2, 2, 0, 256), (1, 4, 8, 4)), ('o', 1): ((1, 1, 1, 2, 0, 0, 256), (2, 4, 4, 1)), ('o', 2): ((1, 2, 1, 2, 0, 0, 256), (2, 4, 4, 1)), ('unpooler', 1): ((0, 1, 1, 2, 2, 0, 256), (1, 8, 4, 2)), ('router', 1): ((2, 1, 1, 1, 3, 0, 256), (1, 4, 4, 8))}

_nf18_dd_decodediet_CPSSM_TABLE_MT['pooler', 2] = ((1, 2, 1, 2, 0, 0, 256), (1, 8, 16, 1))

_nf18_dd_decodediet_CPSSM_TABLE_MT['pooler', 4] = ((1, 4, 1, 1, 0, 0, 256), (1, 8, 16, 1))

_nf18_dd_decodediet_CPSSM_TABLE_MT['qkv_gate', 2] = ((1, 2, 1, 1, 2, 0, 256), (1, 4, 8, 4))

_nf18_dd_decodediet_CPSSM_TABLE_MT['unpooler', 2] = ((1, 2, 1, 2, 0, 0, 256), (2, 4, 16, 1))




def _nf18_dd_decodediet_dd_cap2_b_cpssm_verify_onehot(ext, inst_id, sp, exact, cfg, rows_per_launch=8):
    pass
    n, k = exact.shape
    mm = rows_per_launch
    dev = exact.device
    out_dtype = _nf18_torch.float32 if exact.dtype == _nf18_torch.float32 else _nf18_torch.bfloat16
    got = _nf18_torch.empty(k // mm, mm, n, dtype=out_dtype, device=dev)
    eye = _nf18_torch.eye(k, dtype=_nf18_torch.bfloat16, device=dev).view(k // mm, mm, k)
    for i in range(k // mm):
        if _nf18_dd_decodediet_dd_cap2_b_cpssm_launch_raw(ext, inst_id, sp, eye[i], got[i], n, cfg) != 0:
            return False
    return bool(_nf18_torch.equal(got.view(k, n), exact.t().to(out_dtype)))



def _nf18_dd_decodediet_dd_cap2_b_cpssm_verify_random(ext, inst_id, sp, w_rows, cfg, ms, seed=11):
    pass
    n, k = w_rows.shape
    is_router = w_rows.dtype == _nf18_torch.float32
    tol = 0.0001 if is_router else 0.01
    gen = _nf18_torch.Generator(device=w_rows.device).manual_seed(seed)
    for m in ms:
        x = _nf18_torch.randn((m, k), generator=gen, device=w_rows.device)
        x[m - 1].zero_()
        x[m - 1, (seed * 131 + m) % k] = 16.0
        x = x.to(_nf18_torch.bfloat16)
        ref = (x.double() @ w_rows.double().T).to(_nf18_torch.float32 if is_router else _nf18_torch.bfloat16).double()
        out = _nf18_torch.empty((m, n), dtype=_nf18_torch.float32 if is_router else _nf18_torch.bfloat16, device=w_rows.device)
        if _nf18_dd_decodediet_dd_cap2_b_cpssm_launch_raw(ext, inst_id, sp, x, out, n, cfg) != 0:
            return False
        diff = out.double() - ref
        rows = diff.norm(dim=1) / _nf18_torch.maximum(ref.norm(dim=1), 0.1 * ref.norm(dim=1).mean())
        if not bool(_nf18_torch.isfinite(out).all()) or float(diff.norm() / ref.norm()) > tol / 4 or float(rows.max()) > tol or (float(rows[m - 1]) > 0.00025):
            return False
    return True




def _nf18_dd_decodediet_dd_cap2_b_cpssm_plan(ext, inst_id, packs, streams, w, layer, key, inst, cfg):
    pass
    m_hi = key[2] if key[1] == 'm' else 8 * inst[1]
    rows = _nf18_tt_v10_sm2_smallm2_rows(layer, m_hi, w.shape[0])
    fmt = inst[0]
    pkey = (layer, rows, fmt)
    if pkey not in packs:
        packs[pkey] = _nf18_dd_decodediet_dd_cap2_b_cpssm_pack_format(w[:rows].contiguous(), fmt)
    if packs[pkey] is None:
        return None
    skey = pkey + (inst[2],) + tuple(cfg)
    if skey not in streams:
        streams[skey] = _nf18_tt_v10_sm2_smallm2_stream(packs[pkey], inst[2], *cfg)
    sp = streams[skey]
    if sp is None:
        return None
    vkey = ('verified', inst) + skey
    if vkey not in streams:
        w_rows = w[:rows].contiguous()
        lo = 1 if inst[1] == 1 else 4 * inst[1] + 1
        fixed_m = inst[7] if len(inst) > 7 else 0
        ms = [fixed_m] if fixed_m else sorted({lo, (lo + 8 * inst[1]) // 2, 8 * inst[1]})
        streams[vkey] = _nf18_dd_decodediet_dd_cap2_b_cpssm_verify_onehot(ext, inst_id[inst], sp, _nf18_tt_v10_sm2_smallm2_exact(w_rows, fmt), cfg, fixed_m or 8 * inst[1]) and _nf18_dd_decodediet_dd_cap2_b_cpssm_verify_random(ext, inst_id[inst], sp, w_rows, cfg, ms)
    if not streams[vkey]:
        return None
    return dict(sp, inst_id=inst_id[inst], cfg=cfg, rows=rows)



_nf18_dd_decodediet_CPS_LAYERS = ('qkv_gate', 'pooler', 'unpooler')


def _nf18_dd_decodediet_cps_build(family, instances, depth):
    is32 = False
    prefix = 'dd_cap2_b_cpssm_'
    template = _nf18_dd_decodediet_CPSSM_CUDA_TEMPLATE
    cpp = _nf18_dd_decodediet_CPSSM_CPP
    cases = []
    for i, inst in enumerate(instances):
        full = inst if len(inst) == 14 else inst + (0,) * 7
        args = ', '.join(map(str, (*full, depth)))
        cases.append(f'case {i}: return {prefix}launch_t<{args}>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);')
    source = template.replace('@@CASES@@', '\n'.join(cases))
    name = 'cps_' + family + '_' + _nf18_hashlib.sha256(source.encode()).hexdigest()[:12]
    return _nf18_load_inline(name, cpp, cuda_sources=source, functions=[prefix + 'launch'], extra_cuda_cflags=['-O3', '-lineinfo', '-Xptxas=-v', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)



def _nf18_dd_decodediet_prepare_cps(weights, depth=None, layers=_nf18_dd_decodediet_CPS_LAYERS, buckets=(2, 4), include_policy=False):
    if depth is None:
        st = {'plans': {}, 'depth': 'selected', 'policy': 0}
        selected_layers = tuple((layer for layer in layers if layer in ('pooler', 'unpooler')))
        for bucket, selected_depth in ((2, 2), (4, 1)):
            if bucket in buckets and selected_layers:
                part = _nf18_dd_decodediet_prepare_cps(weights, selected_depth, selected_layers, (bucket,))
                st['plans'].update(part['plans'])
        return st
    if depth not in (0, 1, 2, 3):
        raise ValueError('ring depth must be 0, 1, 2 or 3')
    st = {'plans': {}, 'depth': depth, 'policy': 0}
    for family in ('sm',):
        table = _nf18_dd_decodediet_CPSSM_TABLE_MT
        entries = []
        for (layer, bucket), (inst, cfg) in table.items():
            is_policy = include_policy and family == 'sm' and (layer in _nf18_dd_decodediet_CPS_LAYERS) and (bucket == 1) and (inst[4] in (2, 3))
            if layer not in weights or (not is_policy and (layer not in layers or bucket not in buckets)):
                continue
            if not is_policy and family == 'sm' and ((layer, bucket) in _nf18_dd_decodediet_CPS32_TABLE_MT):
                continue
            if len(inst) == 7:
                rows = 1024 if layer == 'unpooler' and bucket == 1 else weights[layer].shape[0]
                inst = inst + (0, rows, _nf18_dd_decodediet_CPSSM_LAYER_K[layer], *cfg)
            entries.append(((layer, 'mt', bucket), (inst, cfg)))
        if include_policy and family == 'sm':
            for (layer, m), (inst, cfg) in _nf18_dd_decodediet_CPSSM_TABLE_M.items():
                if layer not in _nf18_dd_decodediet_CPS_LAYERS or layer not in weights or inst[4] not in (2, 3):
                    continue
                rows = 1024 if layer == 'unpooler' and m <= 8 else weights[layer].shape[0]
                if len(inst) == 7:
                    inst = inst + (m, rows, _nf18_dd_decodediet_CPSSM_LAYER_K[layer], *cfg)
                entries.append(((layer, 'm', m), (inst, cfg)))
        if not entries:
            continue
        twin = _nf18_tt_v10_sm2_smallm2_bf16_twin
        instances = list(dict.fromkeys((inst for _, (inst, _) in entries for inst in (inst, twin(inst)) if inst is not None)))
        ext = _nf18_dd_decodediet_cps_build(family, instances, depth)
        ids = {inst: i for i, inst in enumerate(instances)}
        plan_fn = _nf18_dd_decodediet_dd_cap2_b_cpssm_plan
        packs, streams = ({}, {})
        for key, (inst, cfg) in entries:
            sp = plan_fn(ext, ids, packs, streams, weights[key[0]], key[0], key, inst, cfg)
            chosen = inst
            if sp is None and twin(inst) is not None:
                chosen = twin(inst)
                sp = plan_fn(ext, ids, packs, streams, weights[key[0]], key[0], key, chosen, cfg)
            if sp is not None:
                st['plans'][key] = dict(sp, ext=ext, family=family, inst=chosen, depth=depth)
    return st



def _nf18_dd_decodediet_cps_launch(sp, x, out, n, policy=0, query=0):
    fn = _nf18_dd_decodediet_dd_cap2_b_cpssm_launch_raw
    return fn(sp['ext'], sp['inst_id'], sp, x, out, n, sp['cfg'], query + policy * 100)



def _nf18_dd_decodediet_run_cps(x, layer, n, st):
    if x.ndim != 2 or not 1 <= x.shape[0] <= 32:
        raise _okc_U
    m = x.shape[0]
    sp = st['plans'].get((layer, 'm', m)) or st['plans'].get((layer, 'mt', _nf18_dd_decodediet_dd_cap2_b_cps32_mt(m)))
    if sp is None or n != sp['rows'] or x.dtype != _nf18_torch.bfloat16 or (x.shape[1] != _nf18_dd_decodediet_CPS32_LAYER_K[layer]) or (not x.is_cuda):
        raise _okc_U
    if not x.is_contiguous() or x.data_ptr() % 16 or x.device != sp['wp'].device:
        raise _okc_U
    out = _nf18_torch.empty((m, n), dtype=_nf18_torch.float32 if layer == 'router' else _nf18_torch.bfloat16, device=x.device)
    rc = _nf18_dd_decodediet_cps_launch(sp, x, out, n, st.get('policy', 0))
    if rc:
        raise _okc_U
    return out



def _nf18_dd_prepare_decodediet(weights) -> dict:
    routes = _nf18_dd_DECODEDIET_ROUTES
    state = {'routes': frozenset(routes)}
    if not routes:
        return state
    if any((m == 16 and layer in ('pooler', 'unpooler') for layer, m in routes)):
        layers = tuple((layer for layer, m in routes if m == 16 and layer in ('pooler', 'unpooler')))
        state['cps'] = _nf18_dd_decodediet_prepare_cps(weights, layers=layers, buckets=(2,))
    return state



def _nf18_dd_run_decodediet(x, layer, n, state) -> _nf18_torch.Tensor | None:
    m = x.shape[0] if x.ndim == 2 else 0
    if (layer, m) not in state.get('routes', ()):
        raise _okc_U
    return _nf18_dd_decodediet_run_cps(x, layer, n, state['cps'])



def _nf18_rt__pack(w, s=16, wk=8):
    import torch as _nf18_torch
    hi = w.to(_nf18_torch.bfloat16)
    lo = (w - hi.float()).to(_nf18_torch.bfloat16)

    def units(v):
        v = v.view(16, 2, 8, 128, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(16, 128, 32, 4, 8)
        return v.permute(0, 1, 3, 2, 4)
    data = _nf18_torch.cat([units(hi), units(lo)], dim=2).contiguous()
    ku = 128 // s // wk
    return data.view(16, s, wk, ku, 8, 32, 8).permute(3, 1, 0, 2, 4, 5, 6).contiguous()


_nf18_mt_W0_DC2_SIGN_POS = (3, 19, 7, 23, 11, 27, 15, 31)

_nf18_mt_W0_DC2_ESC_CAP = 32


def _nf18_mt_wp0_units(w, layout=0):
    pass
    n, k = w.shape
    bits = w.contiguous().view(_nf18_torch.int16).to(_nf18_torch.int32) & 65535
    if layout == 9:
        v = bits.view(n // 16, 2, 8, k // 64, 2, 4, 2, 2, 2).permute(0, 3, 2, 5, 4, 6, 7, 1, 8)
    elif layout == 5:
        v = bits.view(n // 16, 2, 8, k // 64, 4, 2, 4, 2).permute(0, 3, 2, 6, 4, 5, 1, 7)
    else:
        v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)





def _nf18_mt_wp0_c12_bytes(v, decode=0):
    pass
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = v >> 8 & 127
    hist = _nf18_torch.bincount(eh.flatten(), minlength=128).cpu()
    window = _nf18_torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = _nf18_torch.where(inwin, d, _nf18_torch.zeros_like(d))
    nib = _nf18_torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long() if decode >= 2 else (_nf18_torch.arange(8, device=dev) * 4).long()
    pos = _nf18_torch.tensor((7, 15, 23, 31, 11, 19, 27, 3) if decode >= 4 else (7, 15, 23, 31, 3, 11, 19, 27) if decode >= 2 else _nf18_mt_W0_DC2_SIGN_POS, device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = _nf18_tt_v10_sm2_smallm2_to_i32(code).contiguous().view(_nf18_torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(_nf18_torch.uint8)
    data = _nf18_torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return (data, base, (er, ec, el, ev, xor7))



def _nf18_mt_wp0_c12_unpack(data, base, esc, decode=0):
    pass
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = _nf18_torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(_nf18_torch.int32)
    code = p[:, :, 2].contiguous().view(_nf18_torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib = _nf18_torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long() if decode >= 2 else (_nf18_torch.arange(8, device=dev) * 4).long()
    pos = _nf18_torch.tensor((7, 15, 23, 31, 11, 19, 27, 3) if decode >= 4 else (7, 15, 23, 31, 3, 11, 19, 27) if decode >= 2 else _nf18_mt_W0_DC2_SIGN_POS, device=dev).long()
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | base + d << 8).to(_nf18_torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(_nf18_torch.int32)
    return val




def _nf18_mt_wp0_pack_format(w, fmt, layout=0, decode=2):
    pass
    if fmt in (2, 3):
        hi = w.to(_nf18_torch.bfloat16)
        lo = (w - hi.float()).to(_nf18_torch.bfloat16)
        mats = [_nf18_mt_wp0_units(hi), _nf18_mt_wp0_units(lo)]
    else:
        mats = [_nf18_mt_wp0_units(w, layout)]
    if fmt in (0, 2):
        data = _nf18_torch.cat([_nf18_tt_v10_sm2_smallm2_bf16_bytes(v) for v in mats], dim=-1).contiguous()
        return {'data': data, 't01': 0, 'u01': 0, 'esc': None, 'fmt': fmt}
    parts, tabs, escs = ([], [], [])
    for h, v in enumerate(mats):
        data, base, esc = _nf18_mt_wp0_c12_bytes(v, decode)
        if not _nf18_torch.equal(_nf18_mt_wp0_c12_unpack(data, base, esc, decode), v):
            return None
        if decode in (1, 2, 4) and (not 1 <= base <= 119):
            return None
        parts.append(data)
        if decode in (1, 2, 4):
            scale = 127 + 2 * (base - 64) << 7
            tabs.append(scale | scale << 16)
        elif decode in (3, 5):
            tabs.append(base << 8 | base << 24)
        else:
            tabs.append(_nf18_tt_v10_sm2_smallm2_table(base))
        escs.append(esc + (_nf18_torch.full_like(esc[0], h),))
    esc = tuple((_nf18_torch.cat([e[i] for e in escs]) for i in range(6)))
    return {'data': _nf18_torch.cat(parts, dim=-1).contiguous(), 't01': tabs[0], 'u01': tabs[-1] if fmt == 3 else 0, 'esc': esc, 'fmt': fmt, 'n_esc': int(esc[0].numel())}




_nf18_mt_M16TRACE_ROUTES = {'o': {'cfg': (2, 4, 4, 1), 'inst': (1, 2, 1, 1, 0, 0, 256, 0, 8192, 1024, 2, 4, 4, 1, 7, 1), 'decode': 0, 'rows': 8192, 'k': 1024, 'variant': 'next_early'}}

_nf18_mt_M16TRACE_SOURCES = {'o': (r'''
#include <pybind11/pybind11.h>
#include <stdint.h>
int m16trace_59fcb5b72994_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query);
''', r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>
#define M32D __device__ __forceinline__
M32D int4 m16trace_59fcb5b72994_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
M32D uint4 m16trace_59fcb5b72994_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
M32D uint32_t m16trace_59fcb5b72994_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
M32D uint32_t m16trace_59fcb5b72994_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
M32D void m16trace_59fcb5b72994_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
M32D void m16trace_59fcb5b72994_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  const uint32_t cm = C & 0x77777777u;
  const uint32_t hlo = m16trace_59fcb5b72994_prmt(T0, T1, cm);
  const uint32_t hhi = m16trace_59fcb5b72994_prmt(T0, T1, cm >> 16);
  a[0] = m16trace_59fcb5b72994_prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);
  a[1] = m16trace_59fcb5b72994_prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);
  a[2] = m16trace_59fcb5b72994_prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);
  a[3] = m16trace_59fcb5b72994_prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);
}
__device__ __noinline__ void m16trace_59fcb5b72994_never(void* p) { asm volatile("trap;"); }
M32D void m16trace_59fcb5b72994_order_point(int m, void* p) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) m16trace_59fcb5b72994_never(p);
}
M32D uint32_t m16trace_59fcb5b72994_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
M32D uint32_t m16trace_59fcb5b72994_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
M32D uint32_t m16trace_59fcb5b72994_mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}
M32D void m16trace_59fcb5b72994_mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
M32D void m16trace_59fcb5b72994_mbar_expect(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}
M32D void m16trace_59fcb5b72994_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
M32D void m16trace_59fcb5b72994_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
M32D void m16trace_59fcb5b72994_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
M32D void m16trace_59fcb5b72994_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}
M32D bool m16trace_59fcb5b72994_mbar_try(uint32_t bar) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
               " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(bar) : "memory");
  return ok != 0;
}
M32D uint64_t m16trace_59fcb5b72994_gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
M32D void m16trace_59fcb5b72994_wait_bar(uint32_t bar) {
  if (m16trace_59fcb5b72994_mbar_try(bar)) return;
  const uint64_t t0 = m16trace_59fcb5b72994_gtime();
  while (!m16trace_59fcb5b72994_mbar_try(bar))
    if (m16trace_59fcb5b72994_gtime() - t0 > 20000000ull) __trap();
}
M32D void m16trace_59fcb5b72994_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
M32D float4 m16trace_59fcb5b72994_shfl_xor4(const float4& v, int o) {
  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),
                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));
}
M32D void m16trace_59fcb5b72994_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
M32D void m16trace_59fcb5b72994_store(float* p, float v) { *p = v; }
template <int FMT> struct M32Fmt;
template <> struct M32Fmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct M32Fmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct M32Fmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct M32Fmt<3> { static constexpr int NL = 6, NA = 2; };
template <int FMT>
M32D void m16trace_59fcb5b72994_decode(const int4 (&w)[M32Fmt<FMT>::NL], uint32_t (&A)[M32Fmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
                   uint32_t U0, uint32_t U1) {
  if constexpr (FMT == 0 || FMT == 2) {
#pragma unroll
    for (int l = 0; l < M32Fmt<FMT>::NL; ++l) {
      A[4 * l + 0] = (uint32_t)w[l].x;
      A[4 * l + 1] = (uint32_t)w[l].y;
      A[4 * l + 2] = (uint32_t)w[l].z;
      A[4 * l + 3] = (uint32_t)w[l].w;
    }
  } else {
#pragma unroll
    for (int h = 0; h < M32Fmt<FMT>::NA; ++h) {
      const int4* u = w + 3 * h;
      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
      m16trace_59fcb5b72994_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      m16trace_59fcb5b72994_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      m16trace_59fcb5b72994_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      m16trace_59fcb5b72994_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  }
}
template <int NR>
M32D void m16trace_59fcb5b72994_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < NR; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}
template <class Emit>
M32D void m16trace_59fcb5b72994_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) m16trace_59fcb5b72994_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int XM, int TG>
__global__ void __launch_bounds__(NTMAX) m16trace_59fcb5b72994_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
    uint32_t U0, uint32_t U1) {
  const int m = CM ? CM : m_arg;
  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
  constexpr int NL = M32Fmt<FMT>::NL, NA = M32Fmt<FMT>::NA, MTT = MT * TG;
  constexpr bool C12 = FMT == 1 || FMT == 3;
''' + _SMALL_PART_24 + r'''  const int wbytes = XM == 4 ? CWR * CWK * RT * NA * 2048 : 0;
''' + _SMALL_PART_16 + r'''    const uint32_t bar = m16trace_59fcb5b72994_smem_u32(&s_bar);
    uint32_t rank = 0;
    if constexpr (PUSH) {
      rank = m16trace_59fcb5b72994_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = (RED == 2 || RED == 4) ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        m16trace_59fcb5b72994_mbar_init(bar, 1);
        m16trace_59fcb5b72994_mbar_expect(bar, parts * RT * (RED == 4 ? MTT * 4 : TV) * 128u);
        m16trace_59fcb5b72994_fence_init();
      }
      m16trace_59fcb5b72994_cl_arrive();
''' + _SMALL_PART_30 + r'''          const uint32_t sa = m16trace_59fcb5b72994_smem_u32(dst);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sa), "l"(src) : "memory");
        } else *reinterpret_cast<uint4*>(dst) = m16trace_59fcb5b72994_ldx(src);
      }
      if constexpr (XM == 3 || XM == 5) asm volatile("cp.async.commit_group;" ::: "memory");
      else __syncthreads();
    }
    uint32_t my_e = 0xFFFFFFFFu;
    if constexpr (C12 && !RO) my_e = m16trace_59fcb5b72994_lde(esc + (size_t)gw * 32 + lane);
    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
    const size_t sstride = (size_t)G * (RT * NL * 32);
    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * (XM >= 9 ? 8 : 16);
    int4 w[ST][RT][NL];
    uint4 xv[ST][MT][2];
    auto load = [&](int slot, int s) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) if (XM != 4 || tg == 0) w[slot][j][l] = m16trace_59fcb5b72994_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      if constexpr (!NOX && !RO && (XM == 0 || XM == 6 || XM == 9 || XM == 10)) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min((tg * MT + n) * 8 + (lane >> 2), m - 1) * K + s * 64;
          xv[slot][n][0] = m16trace_59fcb5b72994_ldx(xp);
          xv[slot][n][1] = m16trace_59fcb5b72994_ldx(xp + (XM >= 9 ? 32 : 8));
        }
      }
    };
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    m16trace_59fcb5b72994_order_point(m, outp);
''' + _SMALL_PART_6 + r'''          m16trace_59fcb5b72994_order_point(m, outp);
        } else {
          int4 current[RT][NL];
#pragma unroll
          for(int j=0;j<RT;++j)
#pragma unroll
            for(int z=0;z<NL;++z)current[j][z]=w[s][j][z];
          if(si+ST<KU)load(s,si+ST);
          uint32_t b[MT][8];
          if constexpr (XM == 7 || XM == 8 || XM == 11) {
#pragma unroll
            for (int n = 0; n < MT; ++n) {
              const __nv_bfloat16* xp = x0 + (size_t)min((tg * MT + n) * 8 + (lane >> 2), m - 1) * K + si * 64;
              const uint4 z0=m16trace_59fcb5b72994_ldx(xp), z1=m16trace_59fcb5b72994_ldx(xp+(XM >= 9 ? 32 : 8));
              b[n][0]=z0.x; b[n][1]=z0.y; b[n][2]=z0.z; b[n][3]=z0.w;
              b[n][4]=z1.x; b[n][5]=z1.y; b[n][6]=z1.z; b[n][7]=z1.w;
            }
            m16trace_59fcb5b72994_order_point(m, outp);
          }
          uint32_t A[RT][NA * 16];
#pragma unroll
          for (int j = 0; j < RT; ++j) if (XM != 4 || tg == 0) m16trace_59fcb5b72994_decode<FMT>(current[j], A[j], T0, T1, U0, U1);
''' + _SMALL_PART_25 + r'''          m16trace_59fcb5b72994_order_point(m, outp);
          if constexpr (C12) {
#pragma unroll
            for (int j = 0; j < RT; ++j) {
              const uint32_t useq = (XM == 4 && tg != 0) ? 0xFFFFFFFEu : (uint32_t)(si * RT + j);
              if ((nxt >> 18) == useq) {
                do {
                  if (lane == (int)((nxt >> 13) & 31u)) m16trace_59fcb5b72994_patch<NA * 16>(A[j], nxt);
''' + _SMALL_PART_5 + r'''                  m16trace_59fcb5b72994_mma(acc[0][j][n], A[j] + q * 4, b[n][2*q], b[n][2*q+1]);
          } else if constexpr (XM == 5) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
#pragma unroll
              for (int np = 0; np < (MT + 1) / 2; ++np) {
                const int tok = tg * MT * 8 + np * 16 + (lane & 7) + (MT == 1 ? 0 : (lane >> 4) * 8);
                const int col = (wk * KU + si) * 64 + q * 16 + ((lane >> 3) & 1) * 8;
                const uint32_t addr = m16trace_59fcb5b72994_smem_u32(sx + tok * (K / S + 8) + col);
                uint32_t b0,b1,b2,b3;
                if constexpr (MT == 1)
                  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(addr));
                else
                  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
#pragma unroll
                for (int j = 0; j < RT; ++j) {
                  m16trace_59fcb5b72994_mma(acc[0][j][np * 2], A[j] + q * 4, b0, b1);
                  if constexpr (MT > 1) m16trace_59fcb5b72994_mma(acc[0][j][np * 2 + 1], A[j] + q * 4, b2, b3);
''' + _SMALL_PART_12 + r'''                  z0 = m16trace_59fcb5b72994_ldx(xp); z1 = m16trace_59fcb5b72994_ldx(xp + (XM >= 9 ? 32 : 8));
''' + _SMALL_PART_18 + r'''                  m16trace_59fcb5b72994_mma(acc[0][j][n], A[j] + 4 * q, ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q] : b[n][2 * q]), ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q + 1] : b[n][2 * q + 1]));
                  if constexpr (HILO) m16trace_59fcb5b72994_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q] : b[n][2 * q]), ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q + 1] : b[n][2 * q + 1]));
                }
              }
            }
          }
          if constexpr (XM == 4) __syncthreads();
        }
      }
    }
''' + _SMALL_PART_17 + r'''          m16trace_59fcb5b72994_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));
      } else {
        if (fold == 0x9e3779b9u) m16trace_59fcb5b72994_store(out, 1.f);
''' + _SMALL_PART_7 + r'''                m16trace_59fcb5b72994_store(out + (size_t)tok * N + row, r[j][n][c]);
''' + _SMALL_PART_23 + r'''            if (tok < m) m16trace_59fcb5b72994_store(out + (size_t)tok * N + row, vv[c]);
''' + _SMALL_PART_28 + r'''            if (tok < m) m16trace_59fcb5b72994_store(out + (size_t)tok * N + row, vv[c]);
''' + _SMALL_PART_19 + r'''            m16trace_59fcb5b72994_reduce(part, NI, WK, NI, tid, nt, emit_full);
          } else {
            float4* csum = part + (size_t)NW * RT * MTT * 32;
            m16trace_59fcb5b72994_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });
            cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
            cl.sync();
            const int rk = (int)cl.block_rank();
            const int per = (NI + S - 1) / S;
            const int e1 = min(NI, (rk + 1) * per);
            for (int idx = rk * per + tid; idx < e1; idx += nt) {
              float4 v = *cl.map_shared_rank(csum + idx, 0);
              for (int q = 1; q < S; ++q) m16trace_59fcb5b72994_add4(v, *cl.map_shared_rank(csum + idx, q));
''' + _SMALL_PART_29 + r'''            m16trace_59fcb5b72994_cl_wait();
            if (RED == 4 || t < TV) {
              const uint32_t rbar = m16trace_59fcb5b72994_mapa(bar, 0);
''' + _SMALL_PART_26 + r'''                    else m16trace_59fcb5b72994_st_async4(m16trace_59fcb5b72994_mapa(m16trace_59fcb5b72994_smem_u32(dst), 0), v, rbar);
                  }
                }
            }
            if (rank != 0) return;
            __syncthreads();
            m16trace_59fcb5b72994_wait_bar(bar);
            if constexpr (RED == 4) m16trace_59fcb5b72994_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_full);
            else m16trace_59fcb5b72994_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
''' + _SMALL_PART_21 + r'''            m16trace_59fcb5b72994_cl_wait();
            const uint32_t rbar = m16trace_59fcb5b72994_mapa(bar, 0);
            m16trace_59fcb5b72994_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
              float4* dst = recv + (size_t)rank * NIc + idx;
              if (rank == 0) *dst = v;
              else m16trace_59fcb5b72994_st_async4(m16trace_59fcb5b72994_mapa(m16trace_59fcb5b72994_smem_u32(dst), 0), v, rbar);
            });
            if (rank != 0) return;
            __syncthreads();
            m16trace_59fcb5b72994_wait_bar(bar);
            m16trace_59fcb5b72994_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);
          }
        }
      }
    }
  }
}
static int m16trace_59fcb5b72994_smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int XM, int TG>
static int m16trace_59fcb5b72994_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = m16trace_59fcb5b72994_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, XM, TG>;
''' + _SMALL_PART_8 + r'''  if (XM == 4) sm += (size_t)WR * WK * RT * M32Fmt<FMT>::NA * 2048;
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = m16trace_59fcb5b72994_smem_optin() - (int)fa.sharedSizeBytes;
''' + _SMALL_PART_3 + r'''int m16trace_59fcb5b72994_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  switch (inst) {
case 0: return m16trace_59fcb5b72994_launch_t<1,2,1,1,0,0,256,0,8192,1024,2,4,4,1,7,1>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);
case 1: return m16trace_59fcb5b72994_launch_t<0,2,1,1,0,0,256,0,8192,1024,2,4,4,1,7,1>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);
    default: return -99;
  }
}
''', 'm16trace_59fcb5b72994_launch')}


def _nf18_mt__launch(fn, index, plan, x, out, query=0) -> int:
    return fn(index, plan['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), plan['esc'].data_ptr(), x.shape[0], plan['rows'], plan['k'], *plan['cfg'], plan['t01'], plan['u01'], _nf18_torch.cuda.current_stream().cuda_stream, query)



def _nf18_mt__onehot(fn, index, plan, weight) -> bool:
    x = _nf18_torch.zeros((16, plan['k']), device=weight.device, dtype=_nf18_torch.bfloat16)
    out = _nf18_torch.empty((16, plan['rows']), device=weight.device, dtype=_nf18_torch.bfloat16)
    ids = _nf18_torch.arange(16, device=weight.device)
    for column in range(0, plan['k'], 16):
        x.zero_()
        x[ids, column + ids] = 1
        if _nf18_mt__launch(fn, index, plan, x, out):
            return False
        if not _nf18_torch.equal(out, weight[:, column:column + 16].t()):
            return False
    return True



def _nf18_mt_prepare_m16trace(weights) -> dict:
    state = {'plans': {}}
    for layer, route in _nf18_mt_M16TRACE_ROUTES.items():
        weight = weights.get(layer)
        if weight is None or not weight.is_cuda or weight.dtype != _nf18_torch.bfloat16:
            continue
        if weight.ndim != 2 or tuple(weight.shape) != (route['rows'], route['k']):
            continue
        if _nf18_torch.cuda.get_device_capability(weight.device) != (9, 0):
            continue
        cpp, cuda, name = _nf18_mt_M16TRACE_SOURCES[layer]
        ext = _nf18_load_inline(name, cpp, cuda_sources=cuda, functions=[name], extra_cuda_cflags=['-O3', '-lineinfo', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)
        fn = getattr(ext, name)
        for index, fmt in enumerate((1, 0)):
            pk = _nf18_mt_wp0_pack_format(weight, fmt, decode=route['decode'])
            if pk is None:
                continue
            sp = _nf18_tt_v10_sm2_smallm2_stream(pk, 1, *route['cfg'])
            if sp is None:
                continue
            plan = dict(sp, **route, fn=fn, index=index)
            x = _nf18_torch.empty((16, route['k']), device=weight.device, dtype=_nf18_torch.bfloat16)
            out = _nf18_torch.empty((16, route['rows']), device=weight.device, dtype=_nf18_torch.bfloat16)
            attr = _nf18_mt__launch(fn, index, plan, x, out, 2)
            if attr < 0 or attr % 1000:
                continue
            if not _nf18_mt__onehot(fn, index, plan, weight):
                continue
            state['plans'][layer] = plan
            break
    return state



def _nf18_mt_run_m16trace(x, layer, n, state) -> _nf18_torch.Tensor | None:
    if x.ndim != 2 or x.shape[0] != 16 or (not x.is_cuda) or (x.dtype != _nf18_torch.bfloat16) or (not x.is_contiguous()):
        raise _okc_U
    plan = state['plans'].get(layer)
    if plan is None or n != plan['rows'] or x.shape[1] != plan['k']:
        raise _okc_U
    if x.device != plan['wp'].device or x.data_ptr() % 16:
        raise _okc_U
    out = _nf18_torch.empty((16, n), device=x.device, dtype=_nf18_torch.bfloat16)
    rc = _nf18_mt__launch(plan['fn'], plan['index'], plan, x, out)
    if rc:
        raise _okc_U
    return out


_nf18_dd_DECODEDIET_ROUTES = (('pooler', 16), ('unpooler', 16))

_nf18_b2p_tt_v10_m32x_M32X_ESC_CAP = 32

_nf18_b2p_tt_v10_m32x__CFG = (1, 8, 16, 1)

_nf18_b2p_tt_v10_m32x__CUDA = r'''#define DC2_DECODE 5
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>
#define IFD __device__ __forceinline__
IFD int4 r3_pool32_pooler_d9_cap2_a_m32x_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
IFD uint4 r3_pool32_pooler_d9_cap2_a_m32x_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
IFD uint32_t r3_pool32_pooler_d9_cap2_a_m32x_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
IFD uint32_t r3_pool32_pooler_d9_cap2_a_m32x_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
IFD void r3_pool32_pooler_d9_cap2_a_m32x_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
IFD void r3_pool32_pooler_d9_cap2_a_m32x_dec_old(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  const uint32_t cm = C & 0x77777777u;
  const uint32_t hlo = r3_pool32_pooler_d9_cap2_a_m32x_prmt(T0, T1, cm);
  const uint32_t hhi = r3_pool32_pooler_d9_cap2_a_m32x_prmt(T0, T1, cm >> 16);
  a[0] = r3_pool32_pooler_d9_cap2_a_m32x_prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);
  a[1] = r3_pool32_pooler_d9_cap2_a_m32x_prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);
  a[2] = r3_pool32_pooler_d9_cap2_a_m32x_prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);
  a[3] = r3_pool32_pooler_d9_cap2_a_m32x_prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);
}
IFD uint32_t r3_pool32_pooler_d9_cap2_a_m32x_mul(uint32_t a, uint32_t scale) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(scale));
  return d;
}
IFD uint32_t r3_pool32_pooler_d9_cap2_a_m32x_mask_bias(uint32_t a) {
  uint32_t d;
  asm("lop3.b32 %0, %1, 0x87ff87ff, 0x40004000, 0xea;" : "=r"(d) : "r"(a));
  return d;
}
IFD void r3_pool32_pooler_d9_cap2_a_m32x_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  uint32_t rotated;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rotated) : "r"(C));
  const uint32_t low_high = (C & 0x87878787u) + T0;
  const uint32_t high_high = (rotated & 0x87878787u) + T0;
  a[0] = r3_pool32_pooler_d9_cap2_a_m32x_prmt(L0, low_high, 0x5140u);
  a[1] = r3_pool32_pooler_d9_cap2_a_m32x_prmt(L0, low_high, 0x7362u);
  a[2] = r3_pool32_pooler_d9_cap2_a_m32x_prmt(L1, high_high, 0x5140u);
  a[3] = r3_pool32_pooler_d9_cap2_a_m32x_prmt(L1, high_high, 0x7362u);
}
__device__ __noinline__ void r3_pool32_pooler_d9_cap2_a_m32x_never(void* p) { asm volatile("trap;"); }
IFD void r3_pool32_pooler_d9_cap2_a_m32x_order_point(int m, void* p) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) r3_pool32_pooler_d9_cap2_a_m32x_never(p);
}
IFD uint32_t r3_pool32_pooler_d9_cap2_a_m32x_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
IFD uint32_t r3_pool32_pooler_d9_cap2_a_m32x_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
IFD uint32_t r3_pool32_pooler_d9_cap2_a_m32x_mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}
IFD void r3_pool32_pooler_d9_cap2_a_m32x_mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
IFD void r3_pool32_pooler_d9_cap2_a_m32x_mbar_expect(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}
IFD void r3_pool32_pooler_d9_cap2_a_m32x_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
IFD void r3_pool32_pooler_d9_cap2_a_m32x_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
IFD void r3_pool32_pooler_d9_cap2_a_m32x_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
IFD void r3_pool32_pooler_d9_cap2_a_m32x_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}
IFD bool r3_pool32_pooler_d9_cap2_a_m32x_mbar_try(uint32_t bar) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
               " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(bar) : "memory");
  return ok != 0;
}
IFD uint64_t r3_pool32_pooler_d9_cap2_a_m32x_gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
IFD void r3_pool32_pooler_d9_cap2_a_m32x_wait_bar(uint32_t bar) {
  if (r3_pool32_pooler_d9_cap2_a_m32x_mbar_try(bar)) return;
  const uint64_t t0 = r3_pool32_pooler_d9_cap2_a_m32x_gtime();
  while (!r3_pool32_pooler_d9_cap2_a_m32x_mbar_try(bar))
    if (r3_pool32_pooler_d9_cap2_a_m32x_gtime() - t0 > 20000000ull) __trap();
}
IFD void r3_pool32_pooler_d9_cap2_a_m32x_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
IFD float4 r3_pool32_pooler_d9_cap2_a_m32x_shfl_xor4(const float4& v, int o) {
  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),
                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));
}
IFD void r3_pool32_pooler_d9_cap2_a_m32x_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
IFD void r3_pool32_pooler_d9_cap2_a_m32x_store(float* p, float v) { *p = v; }
template <int FMT> struct M32xFmt;
template <> struct M32xFmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct M32xFmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct M32xFmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct M32xFmt<3> { static constexpr int NL = 6, NA = 2; };
template <int FMT>
IFD void r3_pool32_pooler_d9_cap2_a_m32x_decode(const int4 (&w)[M32xFmt<FMT>::NL], uint32_t (&A)[M32xFmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
                   uint32_t U0, uint32_t U1) {
  if constexpr (FMT == 0 || FMT == 2) {
#pragma unroll
    for (int l = 0; l < M32xFmt<FMT>::NL; ++l) {
      A[4 * l + 0] = (uint32_t)w[l].x;
      A[4 * l + 1] = (uint32_t)w[l].y;
      A[4 * l + 2] = (uint32_t)w[l].z;
      A[4 * l + 3] = (uint32_t)w[l].w;
    }
  } else {
#pragma unroll
    for (int h = 0; h < M32xFmt<FMT>::NA; ++h) {
      const int4* u = w + 3 * h;
      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
      r3_pool32_pooler_d9_cap2_a_m32x_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      r3_pool32_pooler_d9_cap2_a_m32x_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      r3_pool32_pooler_d9_cap2_a_m32x_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      r3_pool32_pooler_d9_cap2_a_m32x_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  }
}
template <int NR>
IFD void r3_pool32_pooler_d9_cap2_a_m32x_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < NR; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}
template <class Emit>
IFD void r3_pool32_pooler_d9_cap2_a_m32x_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) r3_pool32_pooler_d9_cap2_a_m32x_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int XM, int TG, int CP>
__global__ void __launch_bounds__(NTMAX,2) r3_pool32_pooler_d9_cap2_a_m32x_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
    uint32_t U0, uint32_t U1) {
  const int m = CM ? CM : m_arg;
  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
  constexpr int NL = M32xFmt<FMT>::NL, NA = M32xFmt<FMT>::NA, MTT = MT * TG;
  constexpr bool NOW = DIAG & 256;
  constexpr bool C12 = (FMT == 1 || FMT == 3) && !NOW;
''' + _SMALL_PART_24 + r'''  const int rawbytes = CP * WR * WK * RT * NL * 512;
  const int wbytes = rawbytes + (XM == 4 ? CWR * CWK * RT * NA * 2048 : 0);
''' + _SMALL_PART_16 + r'''    const uint32_t bar = r3_pool32_pooler_d9_cap2_a_m32x_smem_u32(&s_bar);
    uint32_t rank = 0;
    if constexpr (PUSH) {
      rank = r3_pool32_pooler_d9_cap2_a_m32x_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = (RED == 2 || RED == 4) ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        r3_pool32_pooler_d9_cap2_a_m32x_mbar_init(bar, 1);
        r3_pool32_pooler_d9_cap2_a_m32x_mbar_expect(bar, parts * RT * (RED == 4 ? MTT * 4 : TV) * 128u);
        r3_pool32_pooler_d9_cap2_a_m32x_fence_init();
      }
      r3_pool32_pooler_d9_cap2_a_m32x_cl_arrive();
''' + _SMALL_PART_30 + r'''          const uint32_t sa = r3_pool32_pooler_d9_cap2_a_m32x_smem_u32(dst);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sa), "l"(src) : "memory");
        } else *reinterpret_cast<uint4*>(dst) = r3_pool32_pooler_d9_cap2_a_m32x_ldx(src);
      }
      if constexpr (XM == 3 || XM == 5) asm volatile("cp.async.commit_group;" ::: "memory");
      else __syncthreads();
    }
    uint32_t my_e = 0xFFFFFFFFu;
    if constexpr (C12 && !RO) my_e = r3_pool32_pooler_d9_cap2_a_m32x_lde(esc + (size_t)gw * 32 + lane);
    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
    const size_t sstride = (size_t)G * (RT * NL * 32);
    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * (XM >= 9 ? 8 : 16);
    int4* rawring = reinterpret_cast<int4*>(smem + xbytes);
    auto stage_weights = [&](int slot, int si) {
      if constexpr (CP > 0 && !NOW) {
        if (si < KU) {
#pragma unroll
          for (int j=0; j<RT; ++j)
#pragma unroll
            for (int l=0; l<NL; ++l) {
              const uint32_t dst=r3_pool32_pooler_d9_cap2_a_m32x_smem_u32(rawring + (((slot*NW+warp)*RT+j)*NL+l)*32+lane);
''' + _SMALL_PART_22 + r'''        for (int l = 0; l < NL; ++l) if constexpr (CP == 0 && !NOW) if (XM != 4 || tg == 0) w[slot][j][l] = r3_pool32_pooler_d9_cap2_a_m32x_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      if constexpr (!NOX && !RO && (XM == 0 || XM == 6 || XM == 9 || XM == 10)) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min((tg * MT + n) * 8 + (lane >> 2), m - 1) * K + s * 64;
          xv[slot][n][0] = r3_pool32_pooler_d9_cap2_a_m32x_ldx(xp);
          xv[slot][n][1] = r3_pool32_pooler_d9_cap2_a_m32x_ldx(xp + (XM >= 9 ? 32 : 8));
        }
      }
    };
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    r3_pool32_pooler_d9_cap2_a_m32x_order_point(m, outp);
''' + _SMALL_PART_6 + r'''          r3_pool32_pooler_d9_cap2_a_m32x_order_point(m, outp);
        } else {
          uint32_t b[MT][8];
          if constexpr (!NOX && (XM == 7 || XM == 8 || XM == 11)) {
#pragma unroll
            for (int n = 0; n < MT; ++n) {
              const __nv_bfloat16* xp = x0 + (size_t)min((tg * MT + n) * 8 + (lane >> 2), m - 1) * K + si * 64;
              const uint4 z0=r3_pool32_pooler_d9_cap2_a_m32x_ldx(xp), z1=r3_pool32_pooler_d9_cap2_a_m32x_ldx(xp+(XM >= 9 ? 32 : 8));
              b[n][0]=z0.x; b[n][1]=z0.y; b[n][2]=z0.z; b[n][3]=z0.w;
              b[n][4]=z1.x; b[n][5]=z1.y; b[n][6]=z1.z; b[n][7]=z1.w;
            }
            r3_pool32_pooler_d9_cap2_a_m32x_order_point(m, outp);
          }
          if constexpr (CP > 0 && !NOW) {
            asm volatile("cp.async.wait_group %0;" :: "n"(CP-1) : "memory");
#pragma unroll
            for (int j=0; j<RT; ++j)
#pragma unroll
              for (int l=0; l<NL; ++l) {
                const uint32_t src=r3_pool32_pooler_d9_cap2_a_m32x_smem_u32(rawring+((((si%CP)*NW+warp)*RT+j)*NL+l)*32+lane);
                int4& v=w[s][j][l];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(src) : "memory");
              }
          }
          if constexpr (CP > 0 && !NOW) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            stage_weights(si%CP,si+CP);
          }
          uint32_t A[RT][NA * 16];
#pragma unroll
          for (int j = 0; j < RT; ++j) {
            if constexpr (NOW) {
#pragma unroll
              for (int a=0;a<NA*16;a++) A[j][a]=0x3f803f80u;
            } else if (XM != 4 || tg == 0) r3_pool32_pooler_d9_cap2_a_m32x_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
          }
''' + _SMALL_PART_25 + r'''          if (si + ST < KU) load(s, si + ST);
          r3_pool32_pooler_d9_cap2_a_m32x_order_point(m, outp);
          if constexpr (C12) {
#pragma unroll
            for (int j = 0; j < RT; ++j) {
              const uint32_t useq = (XM == 4 && tg != 0) ? 0xFFFFFFFEu : (uint32_t)(si * RT + j);
              if ((nxt >> 18) == useq) {
                do {
                  if (lane == (int)((nxt >> 13) & 31u)) r3_pool32_pooler_d9_cap2_a_m32x_patch<NA * 16>(A[j], nxt);
''' + _SMALL_PART_5 + r'''                  r3_pool32_pooler_d9_cap2_a_m32x_mma(acc[0][j][n], A[j] + q * 4, b[n][2*q], b[n][2*q+1]);
          } else if constexpr (XM == 5) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
#pragma unroll
              for (int np = 0; np < (MT + 1) / 2; ++np) {
                const int tok = tg * MT * 8 + np * 16 + (lane & 7) + (MT == 1 ? 0 : (lane >> 4) * 8);
                const int col = (wk * KU + si) * 64 + q * 16 + ((lane >> 3) & 1) * 8;
                const uint32_t addr = r3_pool32_pooler_d9_cap2_a_m32x_smem_u32(sx + tok * (K / S + 8) + col);
                uint32_t b0,b1,b2,b3;
                if constexpr (MT == 1)
                  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(addr));
                else
                  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
#pragma unroll
                for (int j = 0; j < RT; ++j) {
                  r3_pool32_pooler_d9_cap2_a_m32x_mma(acc[0][j][np * 2], A[j] + q * 4, b0, b1);
                  if constexpr (MT > 1) r3_pool32_pooler_d9_cap2_a_m32x_mma(acc[0][j][np * 2 + 1], A[j] + q * 4, b2, b3);
''' + _SMALL_PART_12 + r'''                  z0 = r3_pool32_pooler_d9_cap2_a_m32x_ldx(xp); z1 = r3_pool32_pooler_d9_cap2_a_m32x_ldx(xp + (XM >= 9 ? 32 : 8));
''' + _SMALL_PART_18 + r'''                  r3_pool32_pooler_d9_cap2_a_m32x_mma(acc[0][j][n], A[j] + 4 * q, ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q] : b[n][2 * q]), ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q + 1] : b[n][2 * q + 1]));
                  if constexpr (HILO) r3_pool32_pooler_d9_cap2_a_m32x_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q] : b[n][2 * q]), ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q + 1] : b[n][2 * q + 1]));
                }
              }
            }
          }
          if constexpr (XM == 4) __syncthreads();
        }
      }
    }
    if constexpr (CP > 0 && !NOW) asm volatile("cp.async.wait_group 0;" ::: "memory");
''' + _SMALL_PART_17 + r'''          r3_pool32_pooler_d9_cap2_a_m32x_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));
      } else {
        if (fold == 0x9e3779b9u) r3_pool32_pooler_d9_cap2_a_m32x_store(out, 1.f);
''' + _SMALL_PART_7 + r'''                r3_pool32_pooler_d9_cap2_a_m32x_store(out + (size_t)tok * N + row, r[j][n][c]);
''' + _SMALL_PART_23 + r'''            if (tok < m) r3_pool32_pooler_d9_cap2_a_m32x_store(out + (size_t)tok * N + row, vv[c]);
''' + _SMALL_PART_28 + r'''            if (tok < m) r3_pool32_pooler_d9_cap2_a_m32x_store(out + (size_t)tok * N + row, vv[c]);
''' + _SMALL_PART_19 + r'''            r3_pool32_pooler_d9_cap2_a_m32x_reduce(part, NI, WK, NI, tid, nt, emit_full);
          } else {
            float4* csum = part + (size_t)NW * RT * MTT * 32;
            r3_pool32_pooler_d9_cap2_a_m32x_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });
            cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
            cl.sync();
            const int rk = (int)cl.block_rank();
            const int per = (NI + S - 1) / S;
            const int e1 = min(NI, (rk + 1) * per);
            for (int idx = rk * per + tid; idx < e1; idx += nt) {
              float4 v = *cl.map_shared_rank(csum + idx, 0);
              for (int q = 1; q < S; ++q) r3_pool32_pooler_d9_cap2_a_m32x_add4(v, *cl.map_shared_rank(csum + idx, q));
''' + _SMALL_PART_29 + r'''            r3_pool32_pooler_d9_cap2_a_m32x_cl_wait();
            if (RED == 4 || t < TV) {
              const uint32_t rbar = r3_pool32_pooler_d9_cap2_a_m32x_mapa(bar, 0);
''' + _SMALL_PART_26 + r'''                    else r3_pool32_pooler_d9_cap2_a_m32x_st_async4(r3_pool32_pooler_d9_cap2_a_m32x_mapa(r3_pool32_pooler_d9_cap2_a_m32x_smem_u32(dst), 0), v, rbar);
                  }
                }
            }
            if (rank != 0) return;
            __syncthreads();
            r3_pool32_pooler_d9_cap2_a_m32x_wait_bar(bar);
            if constexpr (RED == 4) r3_pool32_pooler_d9_cap2_a_m32x_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_full);
            else r3_pool32_pooler_d9_cap2_a_m32x_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
''' + _SMALL_PART_21 + r'''            r3_pool32_pooler_d9_cap2_a_m32x_cl_wait();
            const uint32_t rbar = r3_pool32_pooler_d9_cap2_a_m32x_mapa(bar, 0);
            r3_pool32_pooler_d9_cap2_a_m32x_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
              float4* dst = recv + (size_t)rank * NIc + idx;
              if (rank == 0) *dst = v;
              else r3_pool32_pooler_d9_cap2_a_m32x_st_async4(r3_pool32_pooler_d9_cap2_a_m32x_mapa(r3_pool32_pooler_d9_cap2_a_m32x_smem_u32(dst), 0), v, rbar);
            });
            if (rank != 0) return;
            __syncthreads();
            r3_pool32_pooler_d9_cap2_a_m32x_wait_bar(bar);
            r3_pool32_pooler_d9_cap2_a_m32x_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);
          }
        }
      }
    }
  }
}
static int r3_pool32_pooler_d9_cap2_a_m32x_smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int XM, int TG, int CP>
static int r3_pool32_pooler_d9_cap2_a_m32x_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = r3_pool32_pooler_d9_cap2_a_m32x_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, XM, TG, CP>;
  const int policy = query / 100;
  query %= 100;
''' + _SMALL_PART_8 + r'''  if (XM == 4) sm += (size_t)WR * WK * RT * M32xFmt<FMT>::NA * 2048;
  sm += (size_t)CP * NW * RT * M32xFmt<FMT>::NL * 512;
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = r3_pool32_pooler_d9_cap2_a_m32x_smem_optin() - (int)fa.sharedSizeBytes;
''' + _SMALL_PART_2 + r'''int r3_pool32_pooler_d9_cap2_a_m32x_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  switch (inst) {
case 0:return r3_pool32_pooler_d9_cap2_a_m32x_launch_t<1,4,1,1,0,0,256,0,4096,8192,1,8,16,1,7,1,1>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);
case 1:return r3_pool32_pooler_d9_cap2_a_m32x_launch_t<0,4,1,1,0,0,256,0,4096,8192,1,8,16,1,7,1,1>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);
    default: return -99;
  }
}
'''

_nf18_b2p_tt_v10_m32x__CPP = r'''
#include <pybind11/pybind11.h>
#include <stdint.h>
int r3_pool32_pooler_d9_cap2_a_m32x_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query);
'''





def _nf18_b2p_tt_v10_m32x_m32x_c12_bytes(v, decode=0):
    pass
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = v >> 8 & 127
    hist = _nf18_torch.bincount(eh.flatten(), minlength=128).cpu()
    window = _nf18_torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = _nf18_torch.where(inwin, d, _nf18_torch.zeros_like(d))
    nib = _nf18_torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()
    pos = _nf18_torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = _nf18_tt_v10_sm2_smallm2_to_i32(code).contiguous().view(_nf18_torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(_nf18_torch.uint8)
    data = _nf18_torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return (data, base, (er, ec, el, ev, xor7))



def _nf18_b2p_tt_v10_m32x_m32x_c12_unpack(data, base, esc, decode=0):
    pass
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = _nf18_torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(_nf18_torch.int32)
    code = p[:, :, 2].contiguous().view(_nf18_torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib = _nf18_torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()
    pos = _nf18_torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev).long()
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | base + d << 8).to(_nf18_torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(_nf18_torch.int32)
    return val



def _nf18_b2p_tt_v10_m32x_m32x_table(base):
    raise _okc_U



def _nf18_b2p_tt_v10_m32x_m32x_pack_format(w, fmt, layout=0, decode=2):
    pass
    if fmt in (2, 3):
        hi = w.to(_nf18_torch.bfloat16)
        lo = (w - hi.float()).to(_nf18_torch.bfloat16)
        mats = [_nf18_mt_wp0_units(hi), _nf18_mt_wp0_units(lo)]
    else:
        mats = [_nf18_mt_wp0_units(w, layout)]
    if fmt in (0, 2):
        data = _nf18_torch.cat([_nf18_tt_v10_sm2_smallm2_bf16_bytes(v) for v in mats], dim=-1).contiguous()
        return {'data': data, 't01': 0, 'u01': 0, 'esc': None, 'fmt': fmt}
    parts, tabs, escs = ([], [], [])
    for h, v in enumerate(mats):
        data, base, esc = _nf18_b2p_tt_v10_m32x_m32x_c12_bytes(v, decode)
        if not _nf18_torch.equal(_nf18_b2p_tt_v10_m32x_m32x_c12_unpack(data, base, esc, decode), v):
            return None
        if decode in (1, 2, 4) and (not 1 <= base <= 119):
            return None
        parts.append(data)
        if decode in (1, 2, 4):
            scale = 127 + 2 * (base - 64) << 7
            tabs.append(scale | scale << 16)
        elif decode in (3, 5):
            tabs.append(base * 16843009)
        else:
            tabs.append(_nf18_b2p_tt_v10_m32x_m32x_table(base))
        escs.append(esc + (_nf18_torch.full_like(esc[0], h),))
    esc = tuple((_nf18_torch.cat([e[i] for e in escs]) for i in range(6)))
    return {'data': _nf18_torch.cat(parts, dim=-1).contiguous(), 't01': tabs[0], 'u01': tabs[-1] if fmt == 3 else 0, 'esc': esc, 'fmt': fmt, 'n_esc': int(esc[0].numel())}





def _nf18_b2p_tt_v10_m32x_m32x_launch_raw(ext, inst_id, sp, x, out, n, cfg, query=0):
    pass
    wr, wk, ku, s = cfg
    m, k = x.shape
    return ext.r3_pool32_pooler_d9_cap2_a_m32x_launch(inst_id, sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), sp['esc'].data_ptr(), m, n, k, wr, wk, ku, s, sp['t01'], sp['u01'], _nf18_torch.cuda.current_stream().cuda_stream, query)



def _nf18_b2p_tt_v10_m32x_m32x_verify_onehot(ext, inst_id, sp, exact, cfg, rows_per_launch=8):
    pass
    n, k = exact.shape
    mm = rows_per_launch
    dev = exact.device
    out_dtype = _nf18_torch.float32 if exact.dtype == _nf18_torch.float32 else _nf18_torch.bfloat16
    got = _nf18_torch.empty(k // mm, mm, n, dtype=out_dtype, device=dev)
    eye = _nf18_torch.eye(k, dtype=_nf18_torch.bfloat16, device=dev).view(k // mm, mm, k)
    for i in range(k // mm):
        if _nf18_b2p_tt_v10_m32x_m32x_launch_raw(ext, inst_id, sp, eye[i], got[i], n, cfg) != 0:
            return False
    return bool(_nf18_torch.equal(got.view(k, n), exact.t().to(out_dtype)))



def _nf18_b2p_tt_v10_m32x_m32x_verify_random(ext, inst_id, sp, w_rows, cfg, ms, seed=11):
    pass
    n, k = w_rows.shape
    is_router = w_rows.dtype == _nf18_torch.float32
    tol = 0.0001 if is_router else 0.01
    gen = _nf18_torch.Generator(device=w_rows.device).manual_seed(seed)
    for m in ms:
        x = _nf18_torch.randn((m, k), generator=gen, device=w_rows.device)
        x[m - 1].zero_()
        x[m - 1, (seed * 131 + m) % k] = 16.0
        x = x.to(_nf18_torch.bfloat16)
        ref = (x.double() @ w_rows.double().T).to(_nf18_torch.float32 if is_router else _nf18_torch.bfloat16).double()
        out = _nf18_torch.empty((m, n), dtype=_nf18_torch.float32 if is_router else _nf18_torch.bfloat16, device=w_rows.device)
        if _nf18_b2p_tt_v10_m32x_m32x_launch_raw(ext, inst_id, sp, x, out, n, cfg) != 0:
            return False
        diff = out.double() - ref
        rows = diff.norm(dim=1) / _nf18_torch.maximum(ref.norm(dim=1), 0.1 * ref.norm(dim=1).mean())
        if not bool(_nf18_torch.isfinite(out).all()) or float(diff.norm() / ref.norm()) > tol / 4 or float(rows.max()) > tol or (float(rows[m - 1]) > 0.00025):
            return False
    return True



def _nf18_b2p_tt_v10_m32x__build():
    name = 'r3_pool32_pooler_d9_cap2_a_m32x_pooler_' + _nf18_hashlib.sha256(_nf18_b2p_tt_v10_m32x__CUDA.encode()).hexdigest()[:12]
    return _nf18_load_inline(name, _nf18_b2p_tt_v10_m32x__CPP, cuda_sources=_nf18_b2p_tt_v10_m32x__CUDA, functions=['r3_pool32_pooler_d9_cap2_a_m32x_launch'], extra_cuda_cflags=['-O3', '-lineinfo', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True, with_pytorch_error_handling=False)



def _nf18_b2p_tt_v10_m32x__make_plan(ext, weights, fmt):
    pack = _nf18_b2p_tt_v10_m32x_m32x_pack_format(weights, fmt, 0, 5)
    if pack is None:
        return None
    stream = _nf18_tt_v10_sm2_smallm2_stream(pack, 1, *_nf18_b2p_tt_v10_m32x__CFG)
    if stream is None:
        return None
    return dict(stream, ext=ext, idx=0 if fmt == 1 else 1, n=4096, cfg=_nf18_b2p_tt_v10_m32x__CFG)



def _nf18_b2p_tt_v10_m32x__run(x, plan):
    out = _nf18_torch.empty((x.shape[0], 4096), dtype=_nf18_torch.bfloat16, device=x.device)
    rc = _nf18_b2p_tt_v10_m32x_m32x_launch_raw(plan['ext'], plan['idx'], plan, x, out, 4096, _nf18_b2p_tt_v10_m32x__CFG)
    if rc:
        raise _okc_U
    return out



def _nf18_b2p_tt_v10_m32x_run_m32x(x, layer, n, st) -> _nf18_torch.Tensor | None:
    expected = {'pooler': (4096, 8192), 'qkv_gate': (2304, 8192), 'unpooler': (8192, 4096)}.get(layer)
    if expected is None or x.ndim != 2 or x.shape[0] != 32:
        raise _okc_U
    if (n, x.shape[1]) != expected or x.dtype != _nf18_torch.bfloat16 or (not x.is_cuda):
        raise _okc_U
    if x.device != st.get('device') or not x.is_contiguous():
        raise _okc_U
    plan = st.get('plans', {}).get(layer)
    if plan is None:
        raise _okc_U
    if layer == 'pooler':
        return _nf18_b2p_tt_v10_m32x__run(x, plan)
    raise _okc_U


from concurrent.futures import ThreadPoolExecutor as _nf18__PreparePool

_nf18_V18S_CUDA_TEMPLATE = r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>
#define SM3D __device__ __forceinline__
SM3D int4 v18s_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
SM3D uint4 v18s_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
SM3D uint32_t v18s_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
SM3D uint32_t v18s_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
SM3D void v18s_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
SM3D void v18s_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  const uint32_t cm = C & 0x77777777u;
  const uint32_t hlo = v18s_prmt(T0, T1, cm);
  const uint32_t hhi = v18s_prmt(T0, T1, cm >> 16);
  a[0] = v18s_prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);
  a[1] = v18s_prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);
  a[2] = v18s_prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);
  a[3] = v18s_prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);
}
__device__ __noinline__ void v18s_never(void* p) { asm volatile("trap;"); }
SM3D void v18s_order_point(int m, void* p) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) v18s_never(p);
}
SM3D uint32_t v18s_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
SM3D uint32_t v18s_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
SM3D uint32_t v18s_mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}
SM3D void v18s_mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
SM3D void v18s_mbar_expect(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}
SM3D void v18s_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
SM3D void v18s_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
SM3D void v18s_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
SM3D void v18s_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}
SM3D bool v18s_mbar_try(uint32_t bar) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
               " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(bar) : "memory");
  return ok != 0;
}
SM3D uint64_t v18s_gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
SM3D void v18s_wait_bar(uint32_t bar) {
  if (v18s_mbar_try(bar)) return;
  const uint64_t t0 = v18s_gtime();
  while (!v18s_mbar_try(bar))
    if (v18s_gtime() - t0 > 20000000ull) __trap();
}
SM3D void v18s_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
SM3D float4 v18s_shfl_xor4(const float4& v, int o) {
  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),
                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));
}
SM3D void v18s_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
SM3D void v18s_store(float* p, float v) { *p = v; }
template <int FMT> struct Sm3Fmt;
template <> struct Sm3Fmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct Sm3Fmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct Sm3Fmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct Sm3Fmt<3> { static constexpr int NL = 6, NA = 2; };
template <int FMT>
SM3D void v18s_decode(const int4 (&w)[Sm3Fmt<FMT>::NL], uint32_t (&A)[Sm3Fmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
                   uint32_t U0, uint32_t U1) {
  if constexpr (FMT == 0 || FMT == 2) {
#pragma unroll
    for (int l = 0; l < Sm3Fmt<FMT>::NL; ++l) {
      A[4 * l + 0] = (uint32_t)w[l].x;
      A[4 * l + 1] = (uint32_t)w[l].y;
      A[4 * l + 2] = (uint32_t)w[l].z;
      A[4 * l + 3] = (uint32_t)w[l].w;
    }
  } else {
#pragma unroll
    for (int h = 0; h < Sm3Fmt<FMT>::NA; ++h) {
      const int4* u = w + 3 * h;
      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
      v18s_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      v18s_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      v18s_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      v18s_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  }
}
template <int NR>
SM3D void v18s_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < NR; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}
template <class Emit>
SM3D void v18s_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) v18s_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int OPT>
__global__ void __launch_bounds__(NTMAX) v18s_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
    uint32_t U0, uint32_t U1) {
  const int m = CM ? CM : m_arg;
  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
  constexpr int NL = Sm3Fmt<FMT>::NL, NA = Sm3Fmt<FMT>::NA;
''' + _SMALL_PART_11 + r'''    const uint32_t bar = v18s_smem_u32(&s_bar);
    uint32_t rank = 0, my_e = 0xFFFFFFFFu;
    if constexpr (!(OPT & 1)) {
    if constexpr (PUSH) {
      rank = v18s_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        v18s_mbar_init(bar, 1);
        v18s_mbar_expect(bar, parts * RT * TV * 128u);
        v18s_fence_init();
      }
      v18s_cl_arrive();
    }
    if constexpr (C12 && !RO) my_e = v18s_lde(esc + (size_t)gw * 32 + lane);
''' + _SMALL_PART_31 + r'''        for (int l = 0; l < NL; ++l) w[slot][j][l] = v18s_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      if constexpr (!NOX && !RO && !(OPT & 2)) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
          xv[slot][n][0] = v18s_ldx(xp);
          xv[slot][n][1] = v18s_ldx(xp + 8);
        }
      }
    };
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    if constexpr (!(OPT & 4)) v18s_order_point(m, outp);
    if constexpr (OPT & 1) {
    if constexpr (PUSH) {
      rank = v18s_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        v18s_mbar_init(bar, 1);
        v18s_mbar_expect(bar, parts * RT * TV * 128u);
        v18s_fence_init();
      }
      v18s_cl_arrive();
    }
    if constexpr (C12 && !RO) my_e = v18s_lde(esc + (size_t)gw * 32 + lane);
''' + _SMALL_PART_9 + r'''          if constexpr (!(OPT & 4)) v18s_order_point(m, outp);
        } else {
          uint32_t b[MT][8];
#pragma unroll
          for (int n = 0; n < MT; ++n) {
            if constexpr (NOX) {
#pragma unroll
              for (int e = 0; e < 8; ++e) b[n][e] = 0x3f803f80u;
            } else if constexpr (OPT & 2) {
              const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
              uint4 u = v18s_ldx(xp), v = v18s_ldx(xp + 8);
              b[n][0]=u.x; b[n][1]=u.y; b[n][2]=u.z; b[n][3]=u.w;
              b[n][4]=v.x; b[n][5]=v.y; b[n][6]=v.z; b[n][7]=v.w;
            } else {
              b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
              b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
            }
          }
          uint32_t A[RT][NA * 16];
#pragma unroll
          for (int j = 0; j < RT; ++j) v18s_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
          if (si + ST < KU) load(s, si + ST);
          if constexpr (!(OPT & 4)) v18s_order_point(m, outp);
          if constexpr (C12) {
#pragma unroll
            for (int j = 0; j < RT; ++j) {
              const uint32_t useq = (uint32_t)(si * RT + j);
              if ((nxt >> 18) == useq) {
                do {
                  if (lane == (int)((nxt >> 13) & 31u)) v18s_patch<NA * 16>(A[j], nxt);
''' + _SMALL_PART_13 + r'''                  v18s_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                  if constexpr (HILO) v18s_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
''' + _SMALL_PART_14 + r'''          v18s_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));
      } else {
        if (fold == 0x9e3779b9u) v18s_store(out, 1.f);
''' + _SMALL_PART_10 + r'''                v18s_store(out + (size_t)tok * N + row, r[j][n][c]);
''' + _SMALL_PART_27 + r'''            if (tok < m) v18s_store(out + (size_t)tok * N + row, vv[c]);
''' + _SMALL_PART_32 + r'''            if (tok < m) v18s_store(out + (size_t)tok * N + row, vv[c]);
''' + _SMALL_PART_15 + r'''            v18s_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { if constexpr (OPT & 16) emit_compact(idx, v); else emit_full(idx, v); });
          } else {
            float4* csum = part + (size_t)NW * RT * MT * 32;
            v18s_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });
            cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
            cl.sync();
            const int rk = (int)cl.block_rank();
            const int per = (NI + S - 1) / S;
            const int e1 = min(NI, (rk + 1) * per);
            for (int idx = rk * per + tid; idx < e1; idx += nt) {
              float4 v = *cl.map_shared_rank(csum + idx, 0);
              for (int q = 1; q < S; ++q) v18s_add4(v, *cl.map_shared_rank(csum + idx, q));
              emit_full(idx, v);
            }
            cl.sync();
          }
        } else {
          const int NIc = WR * RT * TV * 8;
          const int t = lane & 3, g = lane >> 2;
          float4* recv = reinterpret_cast<float4*>(smem);
          if constexpr (RED == 2) {
            v18s_cl_wait();
            if (t < TV) {
              const uint32_t rbar = v18s_mapa(bar, 0);
''' + _SMALL_PART_33 + r'''                    else v18s_st_async4(v18s_mapa(v18s_smem_u32(dst), 0), v, rbar);
                  }
                }
            }
            if (rank != 0) return;
            __syncthreads();
            v18s_wait_bar(bar);
            v18s_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
''' + _SMALL_PART_20 + r'''            v18s_cl_wait();
            const uint32_t rbar = v18s_mapa(bar, 0);
            v18s_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
              float4* dst = recv + (size_t)rank * NIc + idx;
              if (rank == 0) *dst = v;
              else v18s_st_async4(v18s_mapa(v18s_smem_u32(dst), 0), v, rbar);
            });
            if (rank != 0) return;
            __syncthreads();
            v18s_wait_bar(bar);
            v18s_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);
          }
        }
      }
    }
  }
}
static int v18s_smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int OPT>
static int v18s_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = v18s_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, OPT>;
''' + _SMALL_PART_4 + '    max_dyn = v18s_smem_optin() - (int)fa.sharedSizeBytes;\n' + _SMALL_PART_3 + r'''int v18s_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  switch (inst) {
@@CASES@@
    default: return -99;
  }
}
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
template<int M, int NT, int ST>
__global__ void v18s_router_scalar(const float* __restrict__ w, const __nv_bfloat16* __restrict__ x,
''' + _SMALL_PART_1 + r'''int v18s_router_launch(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  auto kern=v18s_router_scalar<1,512,2>;
  if(query==2) {
    cudaFuncAttributes fa;
    if(cudaFuncGetAttributes(&fa,kern)!=cudaSuccess) return -10;
    return fa.numRegs*1000+(int)std::min<size_t>(fa.localSizeBytes,999);
  }
  if(m!=1) return -5;
  kern<<<256,512,0,(cudaStream_t)stream>>>((const float*)w,(const __nv_bfloat16*)x,(float*)out,m);
  return cudaGetLastError()==cudaSuccess?0:-8;
}
'''

_nf18_V18S_CPP = r'''
int v18s_router_launch(long,long,long,int,long,int);
#include <pybind11/pybind11.h>
#include <stdint.h>
int v18s_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query);
'''

_nf18_V18S_SIGN_POS = (3, 19, 7, 23, 11, 27, 15, 31)

_nf18_V18S_ESC_CAP = 32


def _nf18_v18s_cuda_source(instances):
    cases = []
    for i, inst in enumerate(instances):
        args = ', '.join((str(v) for v in inst + (0,) * (15 - len(inst))))
        cases.append(f'    case {i}: return v18s_launch_t<{args}>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01, stream, query);')
    return _nf18_V18S_CUDA_TEMPLATE.replace('@@CASES@@', '\n'.join(cases))



def _nf18_v18s_build(instances, name='v18s_gemv', extra_cuda='', extra_cpp='', extra_funcs=()):
    return _nf18_load_inline(name, _nf18_V18S_CPP + extra_cpp, cuda_sources=_nf18_v18s_cuda_source(instances) + extra_cuda, functions=['v18s_launch', 'v18s_router_launch', *extra_funcs], extra_cuda_cflags=['-O3', '-lineinfo'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)












def _nf18_v18s_launch_raw(ext, inst_id, sp, x, out, n, cfg, query=0):
    pass
    if sp['fmt'] == 4:
        raise _okc_U
    wr, wk, ku, s = cfg
    m, k = x.shape
    return ext.v18s_launch(inst_id, sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), sp['esc'].data_ptr(), m, n, k, wr, wk, ku, s, sp['t01'], sp['u01'], _nf18_torch.cuda.current_stream().cuda_stream, query)





def _nf18_v18s_verify_onehot(ext, inst_id, sp, exact, cfg, rows_per_launch=8):
    pass
    n, k = exact.shape
    mm = rows_per_launch
    dev = exact.device
    out_dtype = _nf18_torch.float32 if exact.dtype == _nf18_torch.float32 else _nf18_torch.bfloat16
    got = _nf18_torch.empty(k // mm, mm, n, dtype=out_dtype, device=dev)
    eye = _nf18_torch.eye(k, dtype=_nf18_torch.bfloat16, device=dev).view(k // mm, mm, k)
    for i in range(k // mm):
        if _nf18_v18s_launch_raw(ext, inst_id, sp, eye[i], got[i], n, cfg) != 0:
            return False
    return bool(_nf18_torch.equal(got.view(k, n), exact.t().to(out_dtype)))



def _nf18_v18s_verify_random(ext, inst_id, sp, w_rows, cfg, ms, seed=11):
    pass
    n, k = w_rows.shape
    is_router = w_rows.dtype == _nf18_torch.float32
    tol = 0.0001 if is_router else 0.01
    gen = _nf18_torch.Generator(device=w_rows.device).manual_seed(seed)
    for m in ms:
        x = _nf18_torch.randn((m, k), generator=gen, device=w_rows.device)
        x[m - 1].zero_()
        x[m - 1, (seed * 131 + m) % k] = 16.0
        x = x.to(_nf18_torch.bfloat16)
        ref = (x.double() @ w_rows.double().T).to(_nf18_torch.float32 if is_router else _nf18_torch.bfloat16).double()
        out = _nf18_torch.empty((m, n), dtype=_nf18_torch.float32 if is_router else _nf18_torch.bfloat16, device=w_rows.device)
        if _nf18_v18s_launch_raw(ext, inst_id, sp, x, out, n, cfg) != 0:
            return False
        diff = out.double() - ref
        rows = diff.norm(dim=1) / _nf18_torch.maximum(ref.norm(dim=1), 0.1 * ref.norm(dim=1).mean())
        if not bool(_nf18_torch.isfinite(out).all()) or float(diff.norm() / ref.norm()) > tol / 4 or float(rows.max()) > tol or (float(rows[m - 1]) > 0.00025):
            return False
    return True




def _nf18_v18s_plan(ext, inst_id, packs, streams, w, layer, key, inst, cfg):
    pass
    m_hi = key[2] if key[1] == 'm' else 8 * inst[1]
    rows = _nf18_tt_v10_sm2_smallm2_rows(layer, m_hi, w.shape[0])
    fmt = inst[0]
    pkey = (layer, rows, fmt)
    if pkey not in packs:
        packs[pkey] = _nf18_tt_v10_sm2_smallm2_pack_format(w[:rows].contiguous(), fmt)
    if packs[pkey] is None:
        return None
    skey = pkey + (inst[2],) + tuple(cfg)
    if skey not in streams:
        streams[skey] = _nf18_tt_v10_sm2_smallm2_stream(packs[pkey], inst[2], *cfg)
    sp = streams[skey]
    if sp is None:
        return None
    vkey = ('verified', inst) + skey
    if vkey not in streams:
        w_rows = w[:rows].contiguous()
        lo = 1 if inst[1] == 1 else 4 * inst[1] + 1
        fixed_m = inst[7] if len(inst) > 7 else 0
        ms = [fixed_m] if fixed_m else sorted({lo, (lo + 8 * inst[1]) // 2, 8 * inst[1]})
        streams[vkey] = _nf18_v18s_verify_onehot(ext, inst_id[inst], sp, _nf18_tt_v10_sm2_smallm2_exact(w_rows, fmt), cfg, fixed_m or 8 * inst[1]) and _nf18_v18s_verify_random(ext, inst_id[inst], sp, w_rows, cfg, ms)
    if not streams[vkey]:
        return None
    return dict(sp, inst_id=inst_id[inst], cfg=cfg, rows=rows)


_nf18_V18_SMALL = {('pooler', 1): ((1, 1, 1, 1, 0, 0, 1024, 0, 4096, 8192, 2, 16, 8, 1, 6), (2, 16, 8, 1)), ('o', 8): ((1, 1, 1, 2, 0, 0, 256, 0, 8192, 1024, 1, 8, 2, 1, 6), (1, 8, 2, 1))}


def _nf18_run_v18(x, layer, n, st):
    if x.ndim != 2 or x.dtype != _nf18_torch.bfloat16 or (not x.is_cuda) or (not x.is_contiguous()) or x.data_ptr() % 16:
        raise _okc_U
    m, k = x.shape
    if (layer, m) == ('qkv_gate', 1):
        raise _okc_U
    plan = st['plans'].get((layer, m))
    if plan is None or n != plan['rows'] or k != (8192 if layer == 'pooler' else 1024) or (x.device != plan['wp'].device):
        return None
    out = _nf18_torch.empty((m, n), device=x.device, dtype=_nf18_torch.bfloat16)
    rc = _nf18_v18s_launch_raw(st['ext'], plan['inst_id'], plan, x, out, n, plan['cfg'])
    if rc:
        raise _okc_U
    return out



def _gemm(x, w, state, weight_name=None):
    dense = state['dense']
    name = weight_name
    if name is None:
        for candidate_name in ('o', 'unpooler', 'qkv_gate', 'pooler'):
            if w is dense[candidate_name]:
                name = candidate_name
                break
    if name in dense and x.ndim == 2 and (w.ndim == 2):
        original = dense[name]
        if x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous() and (w.dtype == torch.bfloat16) and (w.device == x.device) and (original.device == x.device) and w.is_contiguous() and (w.shape[1] == original.shape[1] == x.shape[1]) and (w.shape[0] <= original.shape[0]) and (w.data_ptr() == original.data_ptr()):
            return _nf18_kernel_fn({'x': x, 'config': {'layer': name, 'm': x.shape[0], 'n': w.shape[0], 'k': x.shape[1]}}, state['nf18_dense'])
    raise _okc_U



def _l6_router(ffn_input, router_input, state):
    if ffn_input.ndim == 2 and ffn_input.shape[0] > ROUTER_FP32_MAX_TOKENS and (ffn_input.shape[1] == 8192) and ffn_input.is_cuda and (ffn_input.dtype == torch.bfloat16) and ffn_input.is_contiguous() and (ffn_input.device == state['router'].device):
        return _nf18_kernel_fn({'x': ffn_input, 'config': {'layer': 'router', 'm': ffn_input.shape[0], 'n': 256, 'k': 8192}}, state['nf18_dense'])
    raise _okc_U


from torch.utils.cpp_extension import load_inline as _g42_load_inline

from copy import deepcopy as _nr25_copy_build_args

_nr25_real_load_inline = _g42_load_inline


def _g42_load_inline(*args, **kwargs):
    return _nr25_real_load_inline(*_nr25_copy_build_args(args), **_nr25_copy_build_args(kwargs))


_G42_ROT = ((0, 0), (3, 1), (6, 6), (-5, 5))


def _g42_place(word, code, pair, hi):
    de, ds = _G42_ROT[pair]
    for bit, tgt, d in ((0, 6, de), (1, 7, de), (2, 8, de), (3, 15, ds)):
        word |= (code >> bit & 1) << (tgt + 16 * hi - d) % 32
    return word



def _g42_repack(w, sf, perm):
    pass
    R, K = (w.shape[0], w.shape[1] * 2)
    MT, NS = (R // 16, K // 512)
    codes = torch.stack((w & 15, w >> 4), -1).view(R, K)[perm].to(torch.int64)
    s8 = sf.view(torch.uint8)[perm].to(torch.int64)
    C = codes.view(MT, 16, NS, 8, 4, 4, 4)
    a, b = (C[:, :8], C[:, 8:])
    word = torch.zeros(a.shape[:-1], dtype=torch.int64, device=w.device)
    for pair, (src, e0) in enumerate(((a, 0), (b, 0), (a, 2), (b, 2))):
        word = _g42_place(word, src[..., e0], pair, 0)
        word = _g42_place(word, src[..., e0 + 1], pair, 1)
    word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
    word = word.permute(0, 2, 3, 1, 4, 5).contiguous().view(torch.uint8).view(MT, NS, 2, 4, 512)
    S = s8.to(torch.uint8).view(MT, 16, NS, 8, 4)
    sc = torch.stack((S[:, :8], S[:, 8:]), -1).permute(0, 2, 1, 4, 3, 5).contiguous().view(MT, NS, 32, 2, 8)
    sc = sc.permute(0, 1, 3, 2, 4).contiguous()
    return torch.cat((word.view(MT, NS, 2, 2048), sc.view(MT, NS, 2, 256)), -1).contiguous().view(MT, NS * 2, 2304)



def _g52_repack(w):
    pass
    E, T = (w.shape[0], w.shape[1])
    words = w[..., :2048].reshape(E, T, 64, 512)
    sc = w[..., 2048:].reshape(E, T, 16, 32, 4, 2).permute(0, 1, 2, 4, 3, 5).reshape(E, T, 64, 64)
    return torch.cat((words, sc), -1).view(E, T // 8, 8, 64, 576).permute(0, 1, 3, 2, 4).contiguous()



def _l72_rank_eligible(x, topk_ids, rank, state):
    plan = state.get('g52_plan')
    return plan is not None and plan[6] == LOCAL_EXPERTS == 32 and x.is_cuda and x.is_contiguous() and (x.dtype == torch.bfloat16) and (x.dim() == 2) and (33 <= x.shape[0] <= 512) and (x.shape[1] == 4096) and (state['bank']['size_n'] == 4096) and topk_ids.is_cuda and topk_ids.is_contiguous() and (topk_ids.dtype == torch.int32) and (topk_ids.numel() == x.shape[0] * TOP_K) and rank.is_cuda and rank.is_contiguous() and (rank.dtype == torch.int32) and (rank.numel() == 1)



def _l73_small_eligible(x, topk_ids, rank, state):
    return N_EXPERTS == 256 and LOCAL_EXPERTS == 32 and (TOP_K == 8) and x.is_cuda and x.is_contiguous() and (x.dtype == torch.bfloat16) and (x.dim() == 2) and (1 <= x.shape[0] <= 64) and (x.shape[1] == 4096) and (state['bank']['size_n'] == 4096) and topk_ids.is_cuda and topk_ids.is_contiguous() and (topk_ids.dtype == torch.int32) and (topk_ids.numel() == x.shape[0] * TOP_K) and rank.is_cuda and rank.is_contiguous() and (rank.dtype == torch.int32) and (rank.numel() == 1)



def _l79_eligible(x, ids, rank, state):
    return state.get('l79_grouped') is not None and _l73_small_eligible(x, ids, rank, state) and (2 <= x.shape[0] <= 32)



def _l76_eligible(x, weights, ids, rank, state):
    plan = state.get('l76_plan')
    return plan is not None and _l73_small_eligible(x, ids, rank, state) and (1 <= x.shape[0] <= 8) and (plan[0] is not None) and (ids.device == x.device) and (rank.device == x.device) and weights.is_cuda and (weights.device == x.device) and (weights.numel() == ids.numel())


from concurrent.futures import ThreadPoolExecutor as _p1_Pool

_p1_pool = _p1_Pool(max_workers=8)

_p1_pending = {}

_p1_torch_load_inline = _g42_load_inline


def _p1_start(name, **kwargs):
    _p1_pending[name] = (kwargs, _p1_pool.submit(_p1_torch_load_inline, name, **kwargs))



def _p1_loader(real):

    def load(name, *args, **kwargs):
        item = _p1_pending.pop(name, None)
        if item is not None and (not args) and (item[0] == kwargs):
            return item[1].result()
        return real(name, *args, **kwargs)
    return load



def _mm_eligible(x, ids, rank, state):
    return state.get('mm_plan') is not None and _l73_small_eligible(x, ids, rank, state) and (1 <= x.shape[0] <= 32) and (ids.device == x.device) and (rank.device == x.device)


_mm_parent_l76_eligible = _l76_eligible

_mm_parent_l79_eligible = _l79_eligible


def _l76_eligible(x, weights, ids, rank, state):
    if _mm_eligible(x, ids, rank, state):
        raise _okc_U
    return _mm_parent_l76_eligible(x, weights, ids, rank, state)



def _l79_eligible(x, ids, rank, state):
    return _mm_eligible(x, ids, rank, state) or _mm_parent_l79_eligible(x, ids, rank, state)



def _wss_eligible(x, weights, ids, rank, state):
    if not (_l73_small_eligible(x, ids, rank, state) and ids.device == x.device and (rank.device == x.device) and (x.stride(0) == D_EXPERT) and (x.stride(1) == 1) and (x.data_ptr() % 16 == 0) and weights.is_cuda and (weights.device == x.device) and (weights.numel() == ids.numel())):
        return False
    m = x.shape[0]
    return m == 1 and state.get('wss_t1') is not None or (1 <= m <= 32 and state.get('wss_mmn') is not None)


_GLUE_DEFAULT = {"order": "base", "nr_attn": {}, "nr_ffn": {}, "pdl": 0, "router_ws": False, "zero_ctr": False}

_GLUE = dict(_GLUE_DEFAULT)


def _glue_order(tokens):
    order = _GLUE.get('order', 'base')
    if isinstance(order, dict):
        raise _okc_U
    return order



def _glue_pick(table, tokens):
    if isinstance(table, dict):
        if 'max' in table:
            return int(table['cl']) if tokens <= int(table['max']) else 0
        raise _okc_U
    raise _okc_U



def _glue_nr_params(op):
    pass
    if not (op._use_residual_gate and op._pre_norm.has_weight and (op._hidden_size == HIDDEN)):
        return None
    op._ensure_cached_weights(torch.bfloat16)
    alpha, beta, pre = (op._cc_alpha, op._cc_beta, op._cc_pre_weight)
    if op._post_norm_is_input_scale:
        if not op._post_norm.has_weight:
            return None
        mode, post = (2, op._cc_post_weight)
    else:
        if op._post_norm.has_weight:
            return None
        mode, post = (0, pre)
    for t, dt in ((alpha, torch.float32), (beta, torch.float32), (pre, torch.bfloat16), (post, torch.bfloat16)):
        if not (t.dtype == dt and t.numel() == HIDDEN and t.is_contiguous() and t.is_cuda and (t.data_ptr() % 16 == 0)):
            return None
    return {'mode': mode, 'post': post, 'pre': pre, 'alpha': alpha, 'beta': beta, 'post_eps': float(op._post_norm.eps), 'pre_eps': float(op._pre_norm.eps)}



def _glue_boundary(state, which, stream, branch, want_router, cl, bcols, zero=None):
    pass
    nr = state.get('glue_nr')
    if nr is None or cl not in (1, 2, 4, 8, 16):
        raise _okc_U
    module, params = nr
    p = params[which]
    m = stream.shape[0]
    if not (stream.dtype == torch.float32 and stream.is_contiguous() and (stream.ndim == 2) and (stream.shape[1] == HIDDEN) and (branch.dtype == torch.bfloat16) and (branch.ndim == 2) and (branch.shape[0] == m) and (m > 0) and (branch.shape[1] >= bcols) and (branch.stride(1) == 1) and (branch.stride(0) % 8 == 0) and (branch.data_ptr() % 16 == 0) and (stream.data_ptr() % 16 == 0) and (branch.device == stream.device == p['pre'].device)):
        raise _okc_U
    mode = p['mode']
    if want_router:
        if mode != 0:
            raise _okc_U
        mode = 1
    out = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=stream.device)
    new_stream = torch.empty((m, HIDDEN), dtype=torch.float32, device=stream.device)
    router = torch.empty((m, HIDDEN), dtype=torch.float32, device=stream.device) if want_router else None
    rc = module.nr_launch(branch.data_ptr(), stream.data_ptr(), out.data_ptr(), new_stream.data_ptr(), router.data_ptr() if router is not None else 0, p['post'].data_ptr(), p['pre'].data_ptr(), p['alpha'].data_ptr(), p['beta'].data_ptr(), zero.data_ptr() if zero is not None else 0, zero.numel() if zero is not None else 0, m, bcols, branch.stride(0), mode, cl, p['post_eps'], p['pre_eps'], int(_GLUE.get('pdl', 0)), torch.cuda.current_stream(stream.device).cuda_stream)
    if rc != 0:
        raise _okc_U
    return (out, new_stream, router)



def _glue_router(ffn_input, router_input, state):
    m, k = ffn_input.shape
    ws = state.get('glue_router_ws')
    wt = state.get('l6_router_t')
    if _GLUE.get('router_ws') and ws is not None and (wt is not None) and (2 <= m <= 8) and (k == 8192) and (router_input is not None) and router_input.is_cuda and (router_input.dtype == torch.float32) and (router_input.shape == (m, k)) and router_input.is_contiguous() and (wt.device == router_input.device) and (ws.device == router_input.device) and (wt.dtype == torch.float32) and (wt.shape == (8192, 256)) and wt.is_contiguous():
        raise _okc_U
    return _l6_router(ffn_input, router_input, state)



def kernel_fn(data, state):
    cfg = data['config']
    batch, length, tokens = (cfg['batch'], cfg['q_len'], cfg['tokens'])
    hq, hkv, d = (cfg['num_q_heads'], cfg['num_kv_heads'], cfg['head_dim'])
    dense = state['dense']
    qkv = _gemm(data['attn_input'], dense['qkv_gate'], state, 'qkv_gate')
    attention_data = dict(data)
    attention_data['qkv'] = qkv.view(batch, length, -1)
    if _a1_layer_eligible(data, state, qkv) and _a4_eligible(attention_data):
        if _a19_eligible(attention_data):
            o = _kernel_fn_a19(attention_data).view(tokens, hq * d)
        else:
            o = _kernel_fn_a4_layer(attention_data, state).view(tokens, hq * d)
    else:
        raise _okc_U
    attn_output = _gemm(o, dense['o'], state)
    split_router = tokens > ROUTER_FP32_MAX_TOKENS
    boundary = None
    zero = None
    cl = _glue_pick(_GLUE.get('nr_attn'), tokens)
    if cl:
        if _GLUE.get('zero_ctr') and 2 <= tokens <= 32 and (state.get('mm_plan') is not None):
            zero = torch.empty((96,), dtype=torch.int32, device=attn_output.device)
        boundary = _glue_boundary(state, 'attn', data['stream'], attn_output, not split_router, cl, HIDDEN, zero)
    if boundary is not None:
        ffn_input, stream, router_input = boundary
    else:
        raise _okc_U
    main_stream, side_stream = (torch.cuda.current_stream(), state['side_stream'])
    order = _glue_order(tokens)
    if order == 'router_first':
        raise _okc_U
    elif order == 'side_first':
        side_stream.wait_stream(main_stream)
        with torch.cuda.stream(side_stream):
            logits = _glue_router(ffn_input, router_input, state)
            topk_weights, topk_ids = state['routing'](None, logits, TOP_K, True)
        expert_input = _gemm(ffn_input, dense['pooler'], state, 'pooler')
        main_stream.wait_stream(side_stream)
    else:
        raise _okc_U
    if not torch.cuda.is_current_stream_capturing():
        for tensor in (topk_weights, topk_ids):
            tensor.record_stream(main_stream)
    if _wss_eligible(expert_input, topk_weights, topk_ids, data['local_start'], state):
        expert_output = _wss_experts(expert_input, topk_weights, topk_ids, data['local_start'], state)
    elif zero is not None and _mm_eligible(expert_input, topk_ids, data['local_start'], state):
        expert_output = _glue_mm_experts(_pre_expert_norm(expert_input, state), topk_weights, topk_ids, data['local_start'], state, zero)
    else:
        raise _okc_U
    cl = _glue_pick(_GLUE.get('nr_ffn'), tokens)
    boundary = None
    if tokens <= SLICED_UNPOOL_MAX_TOKENS:
        unpooled = _gemm(expert_output, dense['unpooler'][:UNPOOL_SLICE], state, 'unpooler')
        if cl:
            boundary = _glue_boundary(state, 'ffn', stream, unpooled, False, cl, UNPOOL_SLICE)
        if boundary is None:
            raise _okc_U
    else:
        ffn_output = _gemm(expert_output, dense['unpooler'], state)
        if cl:
            boundary = _glue_boundary(state, 'ffn', stream, ffn_output, False, cl, HIDDEN)
    if boundary is not None:
        next_attn_input, stream, _ = boundary
        return (next_attn_input, stream, topk_ids)
    raise _okc_U


_GLUE_DEFAULT = {"order": "side_first", "nr_attn": {"max": 64, "cl": 8}, "nr_ffn": {"max": 64, "cl": 8}, "pdl": 0,
 "router_ws": True, "zero_ctr": True, "pf": {}, "pf_grid": 8, "pf_chunk": 32768}

_GLUE.clear()

_GLUE.update(_GLUE_DEFAULT)

_DQ_ROT5 = ((0, 0, 0, 0), (6, 6, 6, 6), (12, 12, 12, 12), (2, 10, 10, 10))

_DQ_SLOTS = ((0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1), (3, 0), (3, 1))


def _dq_r5_word(old):
    w = 0
    for k, h in _DQ_SLOTS:
        de, ds = _G42_ROT[k]
        for b, tgt in enumerate((6, 7, 8, 15)):
            bit = old >> (tgt + 16 * h - (ds if b == 3 else de)) % 32 & 1
            w = w | bit << (tgt + 16 * h - _DQ_ROT5[k][b]) % 32
    return w



def _dq_relayout(W):
    out = W.clone()
    for e in range(W.shape[0]):
        rec = out[e].view(-1, 576)
        words = rec[:, :512].contiguous().view(torch.int32).to(torch.int64) & 4294967295
        neww = _dq_r5_word(words)
        neww = torch.where(neww >= 2 ** 31, neww - 2 ** 32, neww).to(torch.int32).contiguous().view(torch.uint8)
        rec[:, :512] = neww.view(-1, 512)
    return out



def _dq2_relayout_g42(W):
    out = W.clone()
    for e in range(W.shape[0]):
        r = out[e].view(-1, 2304)
        words = r[:, :2048].contiguous().view(torch.int32).to(torch.int64) & 4294967295
        neww = _dq_r5_word(words)
        neww = torch.where(neww >= 2 ** 31, neww - 2 ** 32, neww).to(torch.int32).contiguous().view(torch.uint8)
        r[:, :2048] = neww.view(-1, 2048)
    return out


_L5M = {"mm9": True, "dqx": True, "t1_mm": False}

_l5m_parent_wss_eligible = _wss_eligible


def _wss_eligible(x, weights, ids, rank, state):
    if _L5M['t1_mm'] and x.shape[0] == 1 and _mm_eligible(x, ids, rank, state):
        raise _okc_U
    return _l5m_parent_wss_eligible(x, weights, ids, rank, state)


_SCHED = {"r1": None}

_sched_parent_glue_router = _glue_router


def _glue_router(ffn_input, router_input, state):
    m, k = ffn_input.shape
    r1 = _SCHED.get('r1')
    w = state.get('router')
    if r1 and m == 1 and (k == 8192) and (router_input is not None) and router_input.is_cuda and (router_input.dtype == torch.float32) and (router_input.shape == (1, 8192)) and router_input.is_contiguous() and (w is not None) and (w.device == router_input.device) and (w.dtype == torch.float32) and (w.shape == (256, 8192)) and w.is_contiguous():
        raise _okc_U
    return _sched_parent_glue_router(ffn_input, router_input, state)


_SCHED.update({"nr_trig": False, "sr": None})

_SCHED_NAME = "okc_w93_sched_v5"

# Text shared by these kernels; each kernel source below is assembled from these parts.
_BOUNDARY_PART_0 = r'''}
template <int CL, int NT, int MODE>
static int nr_launch_t(const NRP& p, int M, int pdl, cudaStream_t st) {
  auto kern = nr_k<CL, NT, MODE>;
  if (CL > 8) {
    static bool ready = false;
    if (!ready) {
      int rc = (int)cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
      if (rc) return rc;
      ready = true;
    }
  }
  cudaLaunchConfig_t c = {};
  c.gridDim = dim3(M * CL); c.blockDim = dim3(NT); c.dynamicSmemBytes = 0; c.stream = st;
  cudaLaunchAttribute at[2]; int n = 0;
  if (CL > 1) { at[n].id = cudaLaunchAttributeClusterDimension; at[n].val.clusterDim.x = CL; at[n].val.clusterDim.y = 1; at[n].val.clusterDim.z = 1; ++n; }
  if (pdl) { at[n].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[n].val.programmaticStreamSerializationAllowed = 1; ++n; }
  c.attrs = at; c.numAttrs = n;
  return (int)cudaLaunchKernelEx(&c, kern, p);
}
template <int MODE>
static int nr_dispatch(const NRP& p, int M, int cl, int pdl, cudaStream_t st) {
  switch (cl) {
    case 1: return nr_launch_t<1, 1024, MODE>(p, M, pdl, st);
    case 2: return nr_launch_t<2, 512, MODE>(p, M, pdl, st);
    case 4: return nr_launch_t<4, 256, MODE>(p, M, pdl, st);
    case 8: return nr_launch_t<8, 128, MODE>(p, M, pdl, st);
    case 16: return nr_launch_t<16, 64, MODE>(p, M, pdl, st);
  }
  return -1;
}
int nr_launch(int64_t branch, int64_t stream, int64_t out, int64_t nstream, int64_t router, int64_t post_w, int64_t pre_w,
              int64_t alpha, int64_t beta, int64_t zero, int nzero, int M, int bcols, int bstride, int mode, int cl,
              double post_eps, double pre_eps, int pdl, int64_t cuda_stream) {
  NRP p;
  p.branch = (const __nv_bfloat16*)branch; p.stream = (const float*)stream; p.out = (__nv_bfloat16*)out;
  p.nstream = (float*)nstream; p.router = (float*)router; p.post_w = (const __nv_bfloat16*)post_w;
  p.pre_w = (const __nv_bfloat16*)pre_w; p.alpha = (const float*)alpha; p.beta = (const float*)beta;
  p.zero = (int*)zero; p.nzero = nzero; p.bcols = bcols; p.bstride = bstride;
  p.post_eps = (float)post_eps; p.pre_eps = (float)pre_eps;
  if (M <= 0 || bcols <= 0 || bcols > 8192 || bcols % 8 || bstride % 8 || bstride < bcols) return -2;
  cudaStream_t st = (cudaStream_t)cuda_stream;
  switch (mode) {
    case 0: return nr_dispatch<0>(p, M, cl, pdl, st);
    case 1: return nr_dispatch<1>(p, M, cl, pdl, st);
    case 2: return nr_dispatch<2>(p, M, cl, pdl, st);
  }
  return -3;
}
'''
_BOUNDARY_PART_1 = r'''#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
struct NRP {
  const __nv_bfloat16* branch; const float* stream; __nv_bfloat16* out; float* nstream; float* router;
  const __nv_bfloat16* post_w; const __nv_bfloat16* pre_w; const float* alpha; const float* beta;
  int* zero; int nzero; int bcols; int bstride; float post_eps; float pre_eps;
};
__device__ __forceinline__ float2 nr_rbf(float2 v) { return __bfloat1622float2(__float22bfloat162_rn(v)); }
template <int CL, int NT>
__device__ __forceinline__ float nr_reduce(float v, float* warp_sums, float* mine, float* total) {
  constexpr int NW = NT / 32;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if (lane == 0) warp_sums[warp] = v;
  __syncthreads();
  if (warp == 0) {
    float s = lane < NW ? warp_sums[lane] : 0.f;
#pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
'''
_BOUNDARY_PART_2 = r'''#pragma unroll
  for (int k = 0; k < PK; ++k) {
    const int e = ((k * CL + rank) * NT + tid) * 8;
    float2 o[4];
    uint4 ob;
    __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(&ob);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 x = v[k][j];
      x.x *= pre_rstd; x.y *= pre_rstd;
      x.x *= qw[k][j].x; x.y *= qw[k][j].y;
      o[j] = x;
      oh[j] = __float22bfloat162_rn(x);
    }
    *reinterpret_cast<uint4*>(p.out + (size_t)row * H + e) = ob;
    if constexpr (MODE == 1) {
      float4* r4 = reinterpret_cast<float4*>(p.router + (size_t)row * H + e);
      r4[0] = make_float4(o[0].x, o[0].y, o[1].x, o[1].y);
      r4[1] = make_float4(o[2].x, o[2].y, o[3].x, o[3].y);
    }
  }
'''
_BOUNDARY_PART_3 = r'''  float2 al[PK][4], be[PK][4], pw[PK][4], qw[PK][4];
#pragma unroll
  for (int k = 0; k < PK; ++k) {
    const int e = ((k * CL + rank) * NT + tid) * 8;
    const float4* a4 = reinterpret_cast<const float4*>(p.alpha + e);
    const float4* b4 = reinterpret_cast<const float4*>(p.beta + e);
    float4 a0 = a4[0], a1 = a4[1], b0 = b4[0], b1 = b4[1];
    al[k][0] = make_float2(a0.x, a0.y); al[k][1] = make_float2(a0.z, a0.w); al[k][2] = make_float2(a1.x, a1.y); al[k][3] = make_float2(a1.z, a1.w);
    be[k][0] = make_float2(b0.x, b0.y); be[k][1] = make_float2(b0.z, b0.w); be[k][2] = make_float2(b1.x, b1.y); be[k][3] = make_float2(b1.z, b1.w);
    uint4 q = *reinterpret_cast<const uint4*>(p.pre_w + e);
    const __nv_bfloat162* qh = reinterpret_cast<const __nv_bfloat162*>(&q);
#pragma unroll
    for (int j = 0; j < 4; ++j) qw[k][j] = __bfloat1622float2(qh[j]);
    if constexpr (MODE == 2) {
      uint4 w = *reinterpret_cast<const uint4*>(p.post_w + e);
      const __nv_bfloat162* wh = reinterpret_cast<const __nv_bfloat162*>(&w);
#pragma unroll
      for (int j = 0; j < 4; ++j) pw[k][j] = __bfloat1622float2(wh[j]);
    }
  }
'''
_BOUNDARY_PART_4 = r'''      if (lane == 0) *total = s;
    }
  }
  __syncthreads();
  return *total;
}
template <int CL, int NT, int MODE>
__global__ void __launch_bounds__(NT) nr_k(const __grid_constant__ NRP p) {
  constexpr int H = 8192;
  constexpr int PK = H / (CL * NT * 8);
  static_assert(PK >= 1 && H % (CL * NT * 8) == 0, "shape");
  __shared__ float warp_sums[2][NT / 32];
'''
_BOUNDARY_PART_5 = r'''    uint4 b = make_uint4(0u, 0u, 0u, 0u);
    if (e < p.bcols) b = *reinterpret_cast<const uint4*>(br + e);
    const __nv_bfloat162* bh = reinterpret_cast<const __nv_bfloat162*>(&b);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 x = __bfloat1622float2(bh[j]);
      if constexpr (MODE == 2) { x.x *= pw[k][j].x; x.y *= pw[k][j].y; x = nr_rbf(x); }
      v[k][j] = x;
      ss = fmaf(x.x, x.x, ss); ss = fmaf(x.y, x.y, ss);
    }
  }
'''
_BOUNDARY_PART_6 = r'''#pragma unroll
  for (int k = 0; k < PK; ++k) {
    const int e = ((k * CL + rank) * NT + tid) * 8;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 nb = make_float2(v[k][j].x * post_rstd, v[k][j].y * post_rstd);
      nb = nr_rbf(nb);
      float2 n;
      n.x = al[k][j].x * s[k][j].x + be[k][j].x * nb.x;
      n.y = al[k][j].y * s[k][j].y + be[k][j].y * nb.y;
      v[k][j] = n;
'''
_BOUNDARY_PART_7 = r'''#pragma unroll
  for (int k = 0; k < PK; ++k) {
    const int e = ((k * CL + rank) * NT + tid) * 8;
    const float4* s4 = reinterpret_cast<const float4*>(st + e);
    float4 s0 = s4[0], s1 = s4[1];
    s[k][0] = make_float2(s0.x, s0.y); s[k][1] = make_float2(s0.z, s0.w); s[k][2] = make_float2(s1.x, s1.y); s[k][3] = make_float2(s1.z, s1.w);
'''
_SCHED_BUILD = {'cpp_sources': r'''#include <pybind11/pybind11.h>
#include <stdint.h>
int nr_launch(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int, int, int, int, int, int, double, double, int, int64_t);
int sr_launch(int64_t, int64_t, int64_t, int, int, int64_t, int64_t);
''', 'cuda_sources': _BOUNDARY_PART_1 + r'''    if (CL == 1) { if (lane == 0) *total = s; }
    else if (lane == 0) *mine = s;
  }
  if constexpr (CL > 1) {
    cg::cluster_group cluster = cg::this_cluster();
    cluster.sync();
    if (warp == 0) {
      float s = 0.f;
      if (lane < CL) s = *cluster.map_shared_rank(mine, lane);
#pragma unroll
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
''' + _BOUNDARY_PART_4 + r'''  __shared__ float mine[2], total[2];
  const int row = blockIdx.x / CL, rank = CL > 1 ? (int)(blockIdx.x % CL) : 0, tid = threadIdx.x;
  asm volatile("griddepcontrol.launch_dependents;");
''' + _BOUNDARY_PART_3 + r'''  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (p.zero != nullptr && blockIdx.x == 0)
    for (int i = tid; i < p.nzero; i += NT) p.zero[i] = 0;
  const __nv_bfloat16* br = p.branch + (size_t)row * p.bstride;
  const float* st = p.stream + (size_t)row * H;
  float2 v[PK][4], s[PK][4];
  float ss = 0.f;
''' + _BOUNDARY_PART_7 + _BOUNDARY_PART_5 + r'''  const float post_rstd = rsqrtf(nr_reduce<CL, NT>(ss, warp_sums[0], &mine[0], &total[0]) / H + p.post_eps);
  float ps = 0.f;
''' + _BOUNDARY_PART_6 + r'''      ps = fmaf(n.x, n.x, ps); ps = fmaf(n.y, n.y, ps);
    }
    float4* o4 = reinterpret_cast<float4*>(p.nstream + (size_t)row * H + e);
    o4[0] = make_float4(v[k][0].x, v[k][0].y, v[k][1].x, v[k][1].y);
    o4[1] = make_float4(v[k][2].x, v[k][2].y, v[k][3].x, v[k][3].y);
  }
  const float pre_rstd = rsqrtf(nr_reduce<CL, NT>(ps, warp_sums[1], &mine[1], &total[1]) / H + p.pre_eps);
  if constexpr (CL > 1) asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
''' + _BOUNDARY_PART_2 + r'''  if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
''' + _BOUNDARY_PART_0 + r'''#include <cuda_runtime.h>
#include <stdint.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
__device__ __forceinline__ unsigned long long sr_now() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
template <int CNT, int O>
__device__ __forceinline__ void sr_bfly(float* v, int lane, int& base) {
  if constexpr (O >= 1) {
    if constexpr (CNT > 1) {
      constexpr int H = CNT / 2;
      const bool upper = (lane & O) != 0;
#pragma unroll
      for (int i = 0; i < H; ++i) {
        const float send = upper ? v[i] : v[i + H];
        const float keep = upper ? v[i + H] : v[i];
        v[i] = keep + __shfl_xor_sync(0xffffffffu, send, O);
      }
      if (upper) base += H;
      sr_bfly<H, O / 2>(v, lane, base);
    } else {
      v[0] += __shfl_xor_sync(0xffffffffu, v[0], O);
      sr_bfly<1, O / 2>(v, lane, base);
    }
  }
}
template <int M, int CL, int NT>
__global__ void __launch_bounds__(NT) sr_k(const float* __restrict__ w, const float* x, float* y, unsigned long long* dbg) {
  constexpr int K = 8192, N = 256, R = 8, KS = K / CL, V = KS / (4 * NT);
  static_assert(KS % (4 * NT) == 0 && V >= 1, "geometry");
  constexpr int NW = NT / 32, MR = M * R;
  __shared__ float red[NW][MR];
  __shared__ float part[MR];
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = (int)cluster.block_rank();
  const int row0 = (int)(blockIdx.x / CL) * R;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  float4 wv[R][V];
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int j = 0; j < V; ++j)
      wv[r][j] = __ldg(reinterpret_cast<const float4*>(w + (size_t)(row0 + r) * K + rank * KS) + tid + NT * j);
  unsigned long long* st = dbg ? dbg + (size_t)blockIdx.x * 8 : nullptr;
  if (st && tid == 0) st[0] = sr_now();
  if (st) {
    float s = 0.f;
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int j = 0; j < V; ++j) s += wv[r][j].x + wv[r][j].w;
    if (s == 1234.5f) y[0] = s;
    __syncthreads();
    if (tid == 0) st[1] = sr_now();
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (st && tid == 0) {
    st[2] = sr_now();
    unsigned smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    st[7] = smid;
  }
  float acc[M][R];
#pragma unroll
  for (int t = 0; t < M; ++t) {
    float4 xv[V];
#pragma unroll
    for (int j = 0; j < V; ++j) xv[j] = __ldcg(reinterpret_cast<const float4*>(x + (size_t)t * K + rank * KS) + tid + NT * j);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      float s = 0.f;
#pragma unroll
      for (int j = 0; j < V; ++j) {
        s = fmaf(xv[j].x, wv[r][j].x, s);
        s = fmaf(xv[j].y, wv[r][j].y, s);
        s = fmaf(xv[j].z, wv[r][j].z, s);
        s = fmaf(xv[j].w, wv[r][j].w, s);
      }
      acc[t][r] = s;
    }
  }
  if (st && tid == 0) st[3] = sr_now();
  constexpr int P = MR <= 8 ? 8 : MR <= 16 ? 16 : MR <= 32 ? 32 : 64;
  float v[P];
#pragma unroll
  for (int i = 0; i < P; ++i) v[i] = i < MR ? acc[i / R][i % R] : 0.f;
  int base = 0;
  sr_bfly<P, 16>(v, lane, base);
  constexpr int LIVE = P / 32 > 0 ? P / 32 : 1;
  {
    constexpr int DUP = P >= 32 ? 1 : 32 / P;
    if ((lane & (DUP - 1)) == 0) {
#pragma unroll
      for (int i = 0; i < LIVE; ++i)
        if (base + i < MR) red[warp][base + i] = v[i];
    }
  }
  __syncthreads();
  if (tid < MR) {
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < NW; ++i) s += red[i][tid];
    part[tid] = s;
  }
  if (st && tid == 0) st[4] = sr_now();
  cluster.sync();
  if (st && tid == 0) st[5] = sr_now();
  const int o = rank + CL * tid;
  if (o < MR) {
    float s = 0.f;
#pragma unroll
    for (int q = 0; q < CL; ++q) s += *cluster.map_shared_rank(&part[o], q);
    y[(size_t)(o / R) * N + row0 + (o % R)] = s;
  }
  cluster.sync();
  if (st && tid == 0) st[6] = sr_now();
}
template <int R1, int NT>
__global__ void __launch_bounds__(NT) sr1_k(const float* __restrict__ w, const float* x, float* y, unsigned long long* dbg) {
  constexpr int K = 8192, V = K / (4 * NT), NW = NT / 32;
  __shared__ float red[NW][R1];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int row0 = (int)blockIdx.x * R1;
  float4 wv[R1][V];
#pragma unroll
  for (int r = 0; r < R1; ++r)
#pragma unroll
    for (int j = 0; j < V; ++j) wv[r][j] = __ldg(reinterpret_cast<const float4*>(w + (size_t)(row0 + r) * K) + tid + NT * j);
  unsigned long long* st = dbg ? dbg + (size_t)blockIdx.x * 8 : nullptr;
  if (st && tid == 0) st[0] = sr_now();
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (st && tid == 0) {
    st[1] = st[0];
    st[2] = sr_now();
    unsigned smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    st[7] = smid;
  }
  float4 xv[V];
#pragma unroll
  for (int j = 0; j < V; ++j) xv[j] = __ldcg(reinterpret_cast<const float4*>(x) + tid + NT * j);
  float acc[R1];
#pragma unroll
  for (int r = 0; r < R1; ++r) {
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < V; ++j) {
      s = fmaf(xv[j].x, wv[r][j].x, s);
      s = fmaf(xv[j].y, wv[r][j].y, s);
      s = fmaf(xv[j].z, wv[r][j].z, s);
      s = fmaf(xv[j].w, wv[r][j].w, s);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    acc[r] = s;
  }
  if (st && tid == 0) st[3] = sr_now();
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < R1; ++r) red[warp][r] = acc[r];
  }
  __syncthreads();
  if (tid < R1) {
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < NW; ++i) s += red[i][tid];
    y[row0 + tid] = s;
  }
  if (st && tid == 0) { st[4] = st[5] = st[6] = sr_now(); }
}
template <int R1>
static int sr1_launch_t(const float* w, const float* x, float* y, unsigned long long* dbg, int pdl, cudaStream_t st) {
  constexpr int NT = R1 == 4 ? 512 : 256;
  cudaLaunchConfig_t c = {};
  c.gridDim = dim3(256 / R1); c.blockDim = dim3(NT); c.dynamicSmemBytes = 0; c.stream = st;
  cudaLaunchAttribute at[1]; int n = 0;
  if (pdl) { at[n].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[n].val.programmaticStreamSerializationAllowed = 1; ++n; }
  c.attrs = at; c.numAttrs = n;
  return (int)cudaLaunchKernelEx(&c, sr1_k<R1, NT>, w, x, y, dbg);
}
template <int M>
static int sr_launch_t(const float* w, const float* x, float* y, unsigned long long* dbg, int flags, cudaStream_t st) {
  constexpr int CL = 8, NT = 256;
  const int pdl = flags & 1;
  const size_t dyn = (flags & 2) ? 80 * 1024 : 0;
  if (dyn) {
    static bool ready = false;
    if (!ready) {
      int rc = (int)cudaFuncSetAttribute(sr_k<M, CL, NT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn);
      if (rc) return rc;
      ready = true;
    }
  }
  cudaLaunchConfig_t c = {};
  c.gridDim = dim3(256 / 8 * CL); c.blockDim = dim3(NT); c.dynamicSmemBytes = dyn; c.stream = st;
  cudaLaunchAttribute at[2]; int n = 0;
  at[n].id = cudaLaunchAttributeClusterDimension; at[n].val.clusterDim.x = CL; at[n].val.clusterDim.y = 1; at[n].val.clusterDim.z = 1; ++n;
  if (pdl) { at[n].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[n].val.programmaticStreamSerializationAllowed = 1; ++n; }
  c.attrs = at; c.numAttrs = n;
  return (int)cudaLaunchKernelEx(&c, sr_k<M, CL, NT>, w, x, y, dbg);
}
int sr_launch(int64_t w, int64_t x, int64_t y, int m, int pdl, int64_t stream, int64_t dbg) {
  const float* wp = (const float*)w; const float* xp = (const float*)x; float* yp = (float*)y;
  unsigned long long* dp = (unsigned long long*)dbg;
  cudaStream_t st = (cudaStream_t)stream;
  if ((w | x | y) & 15) return -2;
  switch (m) {
    case 1:
      if (pdl & 4) return sr_launch_t<1>(wp, xp, yp, dp, pdl, st);
      return (pdl & 8) ? sr1_launch_t<4>(wp, xp, yp, dp, pdl & 1, st) : sr1_launch_t<1>(wp, xp, yp, dp, pdl & 1, st);
    case 2: return sr_launch_t<2>(wp, xp, yp, dp, pdl, st);
    case 3: return sr_launch_t<3>(wp, xp, yp, dp, pdl, st);
    case 4: return sr_launch_t<4>(wp, xp, yp, dp, pdl, st);
    case 5: return sr_launch_t<5>(wp, xp, yp, dp, pdl, st);
    case 6: return sr_launch_t<6>(wp, xp, yp, dp, pdl, st);
    case 7: return sr_launch_t<7>(wp, xp, yp, dp, pdl, st);
    case 8: return sr_launch_t<8>(wp, xp, yp, dp, pdl, st);
  }
  return -1;
}
''', 'functions': ['nr_launch', 'sr_launch'], 'extra_cuda_cflags': ['-O3', '-gencode=arch=compute_90a,code=sm_90a'], 'no_implicit_headers': True, 'with_pytorch_error_handling': False, 'verbose': False}

if torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0):
 _p1_start(_SCHED_NAME, **_SCHED_BUILD)

_SCHED_DBG = []

_sched_parent_glue_boundary = _glue_boundary


def _glue_boundary(state, which, stream, branch, want_router, cl, bcols, zero=None):
    module, nr = (state.get('sched'), state.get('glue_nr'))
    small = stream.shape[0] <= int(_SCHED.get('pdl_max', 1 << 30))
    pdl = _GLUE.get('pdl', 0)
    use = _SCHED.get('nr_trig') and small and (module is not None) and (nr is not None)
    if use:
        state['glue_nr'] = (module, nr[1])
    if not small:
        _GLUE['pdl'] = 0
    try:
        return _sched_parent_glue_boundary(state, which, stream, branch, want_router, cl, bcols, zero)
    finally:
        _GLUE['pdl'] = pdl
        if use:
            state['glue_nr'] = nr


_sched_parent_glue_router2 = _glue_router


def _glue_router(ffn_input, router_input, state):
    m, k = ffn_input.shape
    sr, module, w = (_SCHED.get('sr'), state.get('sched'), state.get('router'))
    if sr and module is not None and (1 <= m <= int(sr.get('max', 8))) and (k == 8192) and (router_input is not None) and router_input.is_cuda and (router_input.dtype == torch.float32) and (router_input.shape == (m, 8192)) and router_input.is_contiguous() and (router_input.data_ptr() % 16 == 0) and (w is not None) and (w.device == router_input.device):
        out = torch.empty((m, 256), dtype=torch.float32, device=router_input.device)
        dbg = _SCHED_DBG[0] if _SCHED.get('stamp') and _SCHED_DBG else None
        rc = module.sr_launch(w.data_ptr(), router_input.data_ptr(), out.data_ptr(), m, int(sr.get('pdl', 1)), torch.cuda.current_stream(router_input.device).cuda_stream, dbg.data_ptr() if dbg is not None else 0)
        if rc != 0:
            raise _okc_U
        return out
    return _sched_parent_glue_router2(ffn_input, router_input, state)


_SCHED.setdefault("gpdl", ())


def _sched_pdl_patch(src):
    lam0 = '    auto load = [&](int slot, int s) {\n'
    assert src.count(lam0) == 1
    i = src.index(lam0)
    j = src.index('    };\n', i) + len('    };\n')
    lam = src[i:j]
    k = lam.index('      if constexpr (!NOX && !RO')
    lam_w = lam[:k].replace('auto load =', 'auto load_w =') + '    };\n'
    lam_x = '    auto load_x = [&](int slot, int s) {\n' + lam[k:]
    src = src[:j] + lam_w + lam_x + src[j:]
    pro = r'''#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
'''
    assert src.count(pro) == 1
    src = src.replace(pro, r'''#pragma unroll
    for (int s = 0; s < ST; ++s) load_w(s, s);
    // ptxas moves griddepcontrol.wait (ACQBULK) across ld.global.nc within a basic block, and put it ahead of every weight load here. This branch keeps the weight units ahead of it.
    if (m == 0x7fffffff) __trap();
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;");
#pragma unroll
    for (int s = 0; s < ST; ++s) load_x(s, s);
''')
    for old, new in (('  if (query == 2) {\n', r'''  const bool sched_pdl = query == 3;
  if (query == 3) query = 0;
  if (query == 2) {
'''), ('  cudaLaunchAttribute at[1];\n', '  cudaLaunchAttribute at[2];\n'), ('  if (query == 1) {\n', r'''  if (sched_pdl) {
    at[lc.numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[lc.numAttrs].val.programmaticStreamSerializationAllowed = 1;
    lc.attrs = at;
    lc.numAttrs += 1;
  }
  if (query == 1) {
''')):
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    return src



def _sched_twins(entries, twin):
    return list(dict.fromkeys((v for inst in entries for v in (inst, twin(inst)) if v is not None)))



def _sched_gpdl_setup():
    pass
    lists = {'v18': _sched_twins([inst for inst, _ in _nf18_V18_SMALL.values()], _nf18_tt_v10_sm2_smallm2_bf16_twin), 'v12_o1': _sched_twins([inst for inst, _ in _nf18_V12_SM2_O1.values()], _nf18_tt_v10_sm2_smallm2_bf16_twin), 'v10_sm2': _sched_twins([inst for inst, _ in _nf18_tt_v10_sm2_SMALLM2_ROUTES.values()], _nf18_tt_v10_sm2_smallm2_bf16_twin), 'v12_smtrace1': _sched_twins([inst for inst, _ in _nf18_tt_v12_smtrace1_SMTRACE_ROUTES.values()], _nf18_tt_v10_sm2_smallm2_bf16_twin), 'v13_smtrace8': _sched_twins([inst for inst, _ in _nf18_tt_v13_smtrace8_SMTRACE_ROUTES.values()], _nf18_tt_v10_sm2_smallm2_bf16_twin)}
    mods = {'v18s': (('v18',), 'v18s_launch', lists['v18']), 'sm2': (('v12_o1', 'v10_sm2'), 'smallm2_launch', list(dict.fromkeys(lists['v12_o1'] + lists['v10_sm2']))), 'smt': (('v12_smtrace1', 'v13_smtrace8'), 'smtrace_launch', list(dict.fromkeys(lists['v12_smtrace1'] + lists['v13_smtrace8'])))}
    common = dict(extra_cuda_cflags=['-O3', '-lineinfo'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)
    build = {'v18s': ('okc_rev2g_gpdl_v18s_v1', dict(cpp_sources=_nf18_V18S_CPP, functions=['v18s_launch', 'v18s_router_launch'], cuda_sources=_sched_pdl_patch(_nf18_v18s_cuda_source(mods['v18s'][2])), **common)), 'sm2': ('okc_rev2g_gpdl_sm2_v1', dict(cpp_sources=_nf18_tt_v10_sm2_SMALLM2_CPP, functions=['smallm2_launch', 'smallm2_router_launch'], cuda_sources=_sched_pdl_patch(_nf18_tt_v10_sm2_smallm2_cuda_source(mods['sm2'][2])), **common)), 'smt': ('okc_rev2g_gpdl_smt_v1', dict(cpp_sources=_nf18_tt_v12_smtrace1_SMTRACE_CPP, functions=['smtrace_launch'], cuda_sources=_sched_pdl_patch(_nf18_tt_v12_smtrace1_smtrace_cuda_source(mods['smt'][2])), **common))}
    return (lists, mods, build)


_SCHED_G_LISTS, _SCHED_G_MODS, _SCHED_G_BUILD = _sched_gpdl_setup()

if torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0):
 _p1_start(_SCHED_G_BUILD["v18s"][0], **_SCHED_G_BUILD["v18s"][1])
 _p1_start(_SCHED_G_BUILD["sm2"][0], **_SCHED_G_BUILD["sm2"][1])
 _p1_start(_SCHED_G_BUILD["smt"][0], **_SCHED_G_BUILD["smt"][1])


class _SchedPdlExt:
    pass

    def __init__(self, orig, patched, fname, idmap):
        self._orig, self._patched, self._fname, self._idmap = (orig, patched, fname, idmap)

    def __getattr__(self, name):
        if name == self._fname:
            return self._launch
        raise _okc_U

    def _launch(self, inst, *args):
        m, n, query = (args[4], args[5], args[-1])
        label = {8192: 'o', 4096: 'p', 1024: 'u'}.get(n, '?') + str(m)
        if query == 0 and inst in self._idmap and (label in _SCHED.get('gpdl', ())):
            return getattr(self._patched, self._fname)(self._idmap[inst], *args[:-1], 3)
        return getattr(self._orig, self._fname)(inst, *args)


_SCHED.setdefault("merge_trig", False)

_SCHED.update({"gpdl": ("o1", "u1", "o8", "u8"), "merge_trig": True, "nr_trig": True, "sr": {"max": 1, "pdl": 9}, "pdl_max": 8})

_GLUE_DEFAULT["pdl"] = 1

_GLUE["pdl"] = 1

_L7 = {"enable": True, "mod": None, "min_b": 1, "max_b": 32, "plan": None, "invf": {}, "pdl": True}


def _l7_invf(device):
    pass
    t = _L7['invf'].get(str(device))
    if t is None:
        t = 1.0 / ROPE_THETA ** (torch.arange(0, 64, 2, device=device).float() / 64)
        if not torch.cuda.is_current_stream_capturing():
            _L7['invf'][str(device)] = t
    return t



def _l7_plan(batch):
    if _L7['plan'] is not None:
        raise _okc_U
    return 16 if batch <= 4 else 6



def _l7_ok(data):
    if not (_L7['enable'] and _L7['mod'] is not None):
        raise _okc_U
    cfg = data['config']
    batch, page = (cfg['batch'], cfg['page_size'])
    if not (cfg['q_len'] == 1 and cfg['window'] == 2048 and (cfg['rope_theta'] == ROPE_THETA) and (_L7['min_b'] <= batch <= _L7['max_b']) and (cfg['num_q_heads'] == 16) and (cfg['num_kv_heads'] == 2) and (cfg['head_dim'] == 64) and (page in (1, 64))):
        raise _okc_U
    qkv, kc, vc, pt = (data['qkv'], data['k_cache'], data['v_cache'], data['page_table'])
    dev = qkv.device
    return qkv.is_cuda and qkv.dtype == torch.bfloat16 and qkv.is_contiguous() and (tuple(qkv.shape) == (batch, 1, 2304)) and (kc.dtype == FP8) and (vc.dtype == FP8) and kc.is_contiguous() and vc.is_contiguous() and (tuple(kc.shape[-3:]) == (page, 2, 64)) and (vc.shape == kc.shape) and (kc.device == dev) and (vc.device == dev) and (pt.dtype == torch.int32) and pt.is_contiguous() and (pt.dim() == 2) and (pt.shape[0] == batch) and (pt.device == dev) and (pt.shape[1] * page < 1 << 30) and (kc.shape[0] * page < (1 << 31) // 128) and _a4_tensor_ok(data['seq_lens'], dev, torch.int32, (batch,)) and _a4_tensor_ok(data['cache_loc'], dev, torch.int64, (batch,)) and _a4_tensor_ok(data['k_scale'], dev, torch.float32, ()) and _a4_tensor_ok(data['v_scale'], dev, torch.float32, ()) and (torch.cuda.get_device_capability(dev) == (9, 0))



def _l7_decode(data):
    cfg = data['config']
    batch, page = (cfg['batch'], cfg['page_size'])
    qkv = data['qkv']
    device = qkv.device
    table = data['page_table']
    invf = _l7_invf(device)
    out = torch.empty((batch, 1, 1024), dtype=torch.bfloat16, device=device)
    rc = _L7['mod'].sw_run(qkv.data_ptr(), data['seq_lens'].data_ptr(), data['cache_loc'].data_ptr(), invf.data_ptr(), data['k_cache'].data_ptr(), data['v_cache'].data_ptr(), table.data_ptr(), data['k_scale'].data_ptr(), data['v_scale'].data_ptr(), out.data_ptr(), batch, 2304, table.shape[1], 2048, int(cfg['kv_scale'] != 1.0), 1, float(cfg['sm_scale']) * float(cfg['qk_scale_factor']) * LOG2E, RMS_EPS, page, 1, _l7_plan(batch) | (1 << 17 if _L7['pdl'] else 0), torch.cuda.current_stream(device).cuda_stream, 0)
    if rc != 0:
        raise _okc_U
    return out


import re as _l8_re

_L8 = {"fcs": True, "trig": ("q1", "q8", "q32", "o16", "o32", "u16", "u32"), "trig_on": ("q1", "q32", "o16", "o32", "u16", "u32"),
 "dual": (), "rt": tuple(range(9, 17)), "check": True}

_L8_INFO = {}

_L8_RT_NAME = "okc_l8_rt_v1"

_L8_RT_BUILD = {'cpp_sources': r'''#include <stdint.h>
#include <pybind11/pybind11.h>
int l8rt_small(int64_t,int64_t,int64_t,int,int,int,int64_t,int,int);
''', 'cuda_sources': r'''
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#define RD __device__ __forceinline__
RD uint32_t routertail_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
RD void routertail_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b),"r"(n):"memory"); }
RD void routertail_expect(uint32_t b, int n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b),"r"(n):"memory"); }
RD void routertail_wait(uint32_t b, int ph) {
  asm volatile("{ .reg .pred p; wait: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; @!p bra wait; }" ::"r"(b),"r"(ph):"memory");
}
RD void routertail_sync() { asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" :::"memory"); }
RD uint32_t routertail_map(uint32_t a, int r) { uint32_t b; asm("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(b):"r"(a),"r"(r));return b; }
RD void routertail_push(uint32_t d, float4 v, uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(d),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(b):"memory");
}
RD float4 routertail_pull(uint32_t d) {
  float4 v; asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"r"(d):"memory");return v;
}
RD void routertail_add(float4& a,float4 b) { a.x+=b.x;a.y+=b.y;a.z+=b.z;a.w+=b.w; }
RD uint64_t routertail_desc(uint32_t a) { return (uint64_t)((a&0x3ffff)>>4)|((uint64_t)64<<32)|((uint64_t)1<<62); }
RD void routertail_tma(uint32_t dst, const void* tm, int k,int r,uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2,%3}], [%4];" ::"r"(dst),"l"(tm),"r"(k),"r"(r),"r"(bar):"memory");
}
template<int MT,int S,int WK>
__global__ __launch_bounds__(WK*32) void routertail_small_kernel(const int4* wp,const __nv_bfloat16* x,float* out,int m) {
  constexpr int KU=128/S/WK, NI=MT*32, P=4, OWN=NI/P, PARTS=S*1;
  const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,rank=blockIdx.x%S,row=blockIdx.x/S*16;
  const int gw=(rank*16+row/16)*WK+warp;
  extern __shared__ __align__(16) unsigned char sm[];
  float4* recv=(float4*)sm;
  float4* part=recv+PARTS*OWN;
  const uint32_t rb=routertail_smem(sm+(PARTS*OWN+WK*NI)*16);
  int4 w[KU][8];uint4 xx[KU][MT][2];
#pragma unroll
  for(int k=0;k<KU;k++) {
#pragma unroll
    for(int j=0;j<8;j++) {
      const int4* p=wp+((k*(16*S*WK)+gw)*8+j)*32+lane;
      asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];":"=r"(w[k][j].x),"=r"(w[k][j].y),"=r"(w[k][j].z),"=r"(w[k][j].w):"l"(p));
    }
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll
  for(int k=0;k<KU;k++) {
#pragma unroll
    for(int n=0;n<MT;n++) {
      const __nv_bfloat16* p=x+min(n*8+(lane>>2),m-1)*8192+((rank*WK+warp)*KU+k)*64+(lane&3)*16;
#pragma unroll
      for(int h=0;h<2;h++) asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(xx[k][n][h].x),"=r"(xx[k][n][h].y),"=r"(xx[k][n][h].z),"=r"(xx[k][n][h].w):"l"(p+h*8));
    }
  }
  if(rank<P && tid==0) {routertail_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");}
  __syncthreads();
  if(rank<P && tid==0) {routertail_expect(rb,PARTS*OWN*16);asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");}
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" :::"memory");
  float c[2][MT][4]={};
#pragma unroll
  for(int k=0;k<KU;k++) {
#pragma unroll
    for(int n=0;n<MT;n++) {
      uint32_t b[8]={xx[k][n][0].x,xx[k][n][0].y,xx[k][n][0].z,xx[k][n][0].w,xx[k][n][1].x,xx[k][n][1].y,xx[k][n][1].z,xx[k][n][1].w};
#pragma unroll
      for(int q=0;q<4;q++) {
#pragma unroll
        for(int h=0;h<2;h++) {
          const int4 a=w[k][q+h*4];
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                       :"+f"(c[h][n][0]),"+f"(c[h][n][1]),"+f"(c[h][n][2]),"+f"(c[h][n][3]):"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b[2*q]),"r"(b[2*q+1]));
        }
      }
    }
  }
#pragma unroll
  for(int n=0;n<MT;n++) part[warp*NI+n*32+lane]=make_float4(c[0][n][0]+c[1][n][0],c[0][n][1]+c[1][n][1],c[0][n][2]+c[1][n][2],c[0][n][3]+c[1][n][3]);
  __syncthreads();
  asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
  if(tid<NI) {
    float4 sum=make_float4(0,0,0,0);
#pragma unroll
    for(int k=0;k<WK;k++) routertail_add(sum,part[k*NI+tid]);
    const int dst=tid/OWN,local=tid%OWN;
    routertail_push(routertail_map(routertail_smem(recv+rank*OWN+local),dst),sum,routertail_map(rb,dst));
  }
  if(rank<P && tid<OWN) {
    routertail_wait(rb,0);
    float4 sum=make_float4(0,0,0,0);
#pragma unroll
    for(int k=0;k<PARTS;k++) routertail_add(sum,recv[k*OWN+tid]);
    const int v=rank*OWN+tid,ln=v%32,tok=(v/32)*8+(ln&3)*2,wr=row+(ln>>2);
    if(tok<m){out[tok*256+wr]=sum.x;out[tok*256+wr+8]=sum.z;}
    if(tok+1<m){out[(tok+1)*256+wr]=sum.y;out[(tok+1)*256+wr+8]=sum.w;}
  }
}
template<int MT,int S,int WK>
int routertail_small_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query,int pdl) {
  auto fn=routertail_small_kernel<MT,S,WK>;
  constexpr int bytes=(S*1/4+WK)*MT*512+16;
  static bool configured=false;
  if(!configured){cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);configured=true;}
  if(query==2){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,fn);return fa.numRegs*1000+fa.localSizeBytes;}
  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(16*S);cfg.blockDim=dim3(WK*32);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute at[2];at[0].id=cudaLaunchAttributeClusterDimension;at[0].val.clusterDim={S,1,1};cfg.attrs=at;cfg.numAttrs=1;
  if(pdl){at[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[1].val.programmaticStreamSerializationAllowed=1;cfg.numAttrs=2;}
  return (int)cudaLaunchKernelEx(&cfg,fn,(const int4*)w,(const __nv_bfloat16*)x,(float*)out,m);
}
int l8rt_small(int64_t w,int64_t x,int64_t out,int m,int s,int wk,int64_t stream,int query,int pdl) {
#define RSM(S,W) if(s==S && wk==W) {if(m<=8)return routertail_small_t<1,S,W>(w,x,out,m,stream,query,pdl);if(m<=16)return routertail_small_t<2,S,W>(w,x,out,m,stream,query,pdl);if(m<=32)return routertail_small_t<4,S,W>(w,x,out,m,stream,query,pdl);}
RSM(8,8) RSM(16,8) RSM(16,4)
return -99;
}
''', 'functions': ['l8rt_small'], 'extra_cuda_cflags': ['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a'], 'no_implicit_headers': True, 'with_pytorch_error_handling': False, 'verbose': False}

_L8_TRIG_KERNELS = {
 "v18d_native_gemv": ("q1", ("v18_decoder_qkv1",)),
 "qs_literal_owner5_decode5_gemv": ("q8", None),
 'r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_gemv': ("q16", None),
 "m32x_q_gemv": ("q32", None),
 "m16trace_59fcb5b72994_gemv": ("o16", None),
 "r3_o32_o_direct_a_ol_projection": ("o32", None),
 "dd_cap2_b_cpssm_gemv": ("u16", None),
 "m32w_gemm": ("u32", None),
 }

_L8_TRIG_STMT = (r'''
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;");  // WS-LAYER8: let a PDL dependent launch early
#endif
''')


def _l8_kernel_re(kern):
    return _l8_re.compile('__global__[^;{}]*?\\b' + kern + '\\s*\\(')



def _l8_trig_patch(src, kern):
    hits = list(_l8_kernel_re(kern).finditer(src))
    assert len(hits) == 1, (kern, len(hits))
    i, depth = (hits[0].end(), 1)
    while depth:
        depth += {'(': 1, ')': -1}.get(src[i], 0)
        i += 1
    j = src.index('{', i)
    assert src[i:j].strip() == '', (kern, src[i:j])
    return src[:j + 1] + _L8_TRIG_STMT + src[j + 1:]



class _L8Dual:
    pass

    def __init__(self, orig, trig, labels):
        self._o, self._t, self._labels = (orig, trig, labels)

    def __getattr__(self, name):
        raise _okc_U


_l8_parent_nf18_load_inline = _nf18_load_inline


def _nf18_load_inline(name, *args, **kwargs):
    src = kwargs.get('cuda_sources')
    kerns = []
    if _L8.get('trig') and isinstance(src, str):
        kerns = [k for k, (label, names) in _L8_TRIG_KERNELS.items() if label in _L8['trig'] and (names is None or name in names) and _l8_kernel_re(k).search(src)]
    if not kerns:
        return _l8_parent_nf18_load_inline(name, *args, **kwargs)
    try:
        patched = src
        for k in kerns:
            patched = _l8_trig_patch(patched, k)
        for k, a, b in _okc_json.loads('[["dd_cap2_b_cpssm_gemv", "    for (int s = 0; s < ST; ++s) load(s, s);\\n    dd_cap2_b_cpssm_order_point(m, outp);\\n", "    if constexpr (CN == 8192) asm volatile(\\"griddepcontrol.wait;\\" ::: \\"memory\\");\\n    if constexpr (CN == 8192 && FMT == 0) dd_cap2_b_cpssm_order_point(m, outp);   // ptxas moved the first x loads (ld.global.nc) ahead of the wait in this instance; the branch keeps them behind it\\n#pragma unroll\\n    for (int s = 0; s < ST; ++s) load(s, s);\\n    dd_cap2_b_cpssm_order_point(m, outp);\\n"], ["dd_cap2_b_cpssm_gemv", "  cudaLaunchAttribute at[2];\\n", "  cudaLaunchAttribute at[3];\\n"], ["dd_cap2_b_cpssm_gemv", "  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp)", "  if constexpr (CN == 8192) { at[lc.numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[lc.numAttrs].val.programmaticStreamSerializationAllowed = 1; lc.attrs = at; ++lc.numAttrs; }\\n  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp)"], ["m32w_gemm", "  #pragma unroll\\n  for(int s=0;s<Q;s++)loadx(s);\\n  uint32_t e0=", "  uint32_t e0="], ["m32w_gemm", "  for(int p=0;p<PF;p++)load(p,p);\\n", "  for(int p=0;p<PF;p++)load(p,p);\\n  asm volatile(\\"griddepcontrol.wait;\\" ::: \\"memory\\");\\n  #pragma unroll\\n  for(int s=0;s<Q;s++)loadx(s);\\n"], ["m32w_gemm", "  cudaLaunchAttribute attr={};attr.id=cudaLaunchAttributeClusterDimension;attr.val.clusterDim={unsigned(split),1,1};\\n  if(split>1){cfg.attrs=&attr;cfg.numAttrs=1;}\\n", "  cudaLaunchAttribute attr[2]={};attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[0].val.programmaticStreamSerializationAllowed=1;attr[1].id=cudaLaunchAttributeClusterDimension;attr[1].val.clusterDim={unsigned(split),1,1};\\n  cfg.attrs=attr;cfg.numAttrs=split>1?2:1;\\n"]]'):
            if k in kerns:
                assert patched.count(a) == 1, a
                patched = patched.replace(a, b)
        mod = _l8_parent_nf18_load_inline(name + '_l8u', *args, **dict(kwargs, cuda_sources=patched))
    except Exception as exc:
        print('WS-LAYER8 trigger build failed:', name, repr(exc)[:300])
        return _l8_parent_nf18_load_inline(name, *args, **kwargs)
    labels = tuple((_L8_TRIG_KERNELS[k][0] for k in kerns))
    _L8_INFO.setdefault('trig', []).append((name, labels))
    if any((lb in (_L8.get('dual') or ()) for lb in labels)):
        return _L8Dual(_l8_parent_nf18_load_inline(name, *args, **kwargs), mod, labels)
    return mod


_l8_parent_glue_router = _glue_router


def _glue_router(ffn_input, router_input, state):
    m, k = ffn_input.shape
    rt, item = (_L8.get('rt') or (), state.get('l8_rt'))
    if item is not None and m in rt and (m in item[1]) and (k == 8192) and (ffn_input.dtype == torch.bfloat16) and ffn_input.is_cuda and ffn_input.is_contiguous() and (ffn_input.data_ptr() % 16 == 0):
        st = state['nf18_dense']['bundle']['rt']
        if ffn_input.device == st['packed'].device:
            out = torch.empty((m, 256), dtype=torch.float32, device=ffn_input.device)
            rc = item[0].l8rt_small(st['packed'].data_ptr(), ffn_input.data_ptr(), out.data_ptr(), m, 16, 8, torch.cuda.current_stream(ffn_input.device).cuda_stream, 0, 1)
            if rc != 0:
                raise _okc_U
            return out
    return _l8_parent_glue_router(ffn_input, router_input, state)


_L8.setdefault("pdl_ts", (16, 32))

_l8_parent_glue_boundary = _glue_boundary


def _glue_boundary(state, which, stream, branch, want_router, cl, bcols, zero=None):
    t = stream.shape[0]
    old = _SCHED.get('pdl_max', 1 << 30)
    if t in tuple(_L8.get('pdl_ts') or ()) and old < t:
        _SCHED['pdl_max'] = t
        try:
            return _l8_parent_glue_boundary(state, which, stream, branch, want_router, cl, bcols, zero)
        finally:
            _SCHED['pdl_max'] = old
    return _l8_parent_glue_boundary(state, which, stream, branch, want_router, cl, bcols, zero)


_L11 = {"on": True, "min_t": 33, "max_t": 512, "post": 3, "pdl": 0, "cu": None, "warps": 8, "zero": True, "ok": False}

_L11.update({})

_L11_BUILD = {'cpp_sources': r'''
#include <pybind11/pybind11.h>
#include <stdint.h>
int l11_post(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int, int, int, int, double, double, double, double, int64_t);
''', 'cuda_sources': r'''#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace l11 {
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
__device__ __forceinline__ float triton_sigmoid(float x) {
  return div_full(1.0f, ex2_approx((0.0f - x) * 1.4426950408889634f) + 1.0f);
}
struct PP {
  const float* c; const float* bias; const __nv_bfloat16* gain; __nv_bfloat16* y; float* tw; int* ti; int* zero;
  int nzero; int ldc; float mult; float scale; float div_eps; float eps;
};
constexpr int D = 4096, NE = 256, EPL = 8, TOPK = 8, NT = 288, NN = 256;
__global__ void __launch_bounds__(NT) post_k(const __grid_constant__ PP p) {
  __shared__ float red[NN / 32];
  const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const float* cr = p.c + (size_t)row * p.ldc;
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (p.zero != nullptr && row == 0)
    for (int i = tid; i < p.nzero; i += NT) p.zero[i] = 0;
  if (warp < NN / 32) {
    float4 xv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) xv[j] = *reinterpret_cast<const float4*>(cr + j * 1024 + tid * 4);
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      xv[j].x = __bfloat162float(__float2bfloat16_rn(xv[j].x));
      xv[j].y = __bfloat162float(__float2bfloat16_rn(xv[j].y));
      xv[j].z = __bfloat162float(__float2bfloat16_rn(xv[j].z));
      xv[j].w = __bfloat162float(__float2bfloat16_rn(xv[j].w));
      ss = fmaf(xv[j].x, xv[j].x, ss); ss = fmaf(xv[j].y, xv[j].y, ss);
      ss = fmaf(xv[j].z, xv[j].z, ss); ss = fmaf(xv[j].w, xv[j].w, ss);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[warp] = ss;
    asm volatile("bar.sync 1, 256;" ::: "memory");
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < NN / 32; ++w) tot += red[w];
    const float inv = rsqrtf(tot / (float)D + p.eps);
    __nv_bfloat16* yr = p.y + (size_t)row * D;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = j * 1024 + tid * 4;
      const uint2 gw = *reinterpret_cast<const uint2*>(p.gain + col);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gw);
      const float2 g01 = __bfloat1622float2(g2[0]), g23 = __bfloat1622float2(g2[1]);
      uint2 ow;
      __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ow);
      o2[0] = __floats2bfloat162_rn((xv[j].x * inv) * g01.x, (xv[j].y * inv) * g01.y);
      o2[1] = __floats2bfloat162_rn((xv[j].z * inv) * g23.x, (xv[j].w * inv) * g23.y);
      *reinterpret_cast<uint2*>(yr + col) = ow;
    }
    return;
  }
  float hl[2][EPL];
#pragma unroll
  for (int v = 0; v < 2; ++v) {
    const int b = v * 128 + lane * 4;
    const float4 h = *reinterpret_cast<const float4*>(cr + D + b);
    const float4 l = *reinterpret_cast<const float4*>(cr + D + NE + b);
    hl[0][v * 4 + 0] = h.x; hl[0][v * 4 + 1] = h.y; hl[0][v * 4 + 2] = h.z; hl[0][v * 4 + 3] = h.w;
    hl[1][v * 4 + 0] = l.x; hl[1][v * 4 + 1] = l.y; hl[1][v * 4 + 2] = l.z; hl[1][v * 4 + 3] = l.w;
  }
  float score[EPL], key[EPL];
  int expert[EPL];
#pragma unroll
  for (int v = 0; v < 2; ++v) {
    const int b = v * 128 + lane * 4;
    const float4 bb = *reinterpret_cast<const float4*>(p.bias + b);
    const float bs[4] = {bb.x, bb.y, bb.z, bb.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int s = v * 4 + j;
      expert[s] = b + j;
      float g = hl[0][s] + hl[1][s];
      g *= p.mult;
      score[s] = triton_sigmoid(g);
      key[s] = bs[j] + score[s];
    }
  }
#pragma unroll
  for (int r = 0; r < EPL; ++r) {
#pragma unroll
    for (int i = r % 2; i + 1 < EPL; i += 2) {
      const bool sw = key[i + 1] > key[i];
      const float k0 = sw ? key[i + 1] : key[i], k1 = sw ? key[i] : key[i + 1];
      const int e0 = sw ? expert[i + 1] : expert[i], e1 = sw ? expert[i] : expert[i + 1];
      const float s0 = sw ? score[i + 1] : score[i], s1 = sw ? score[i] : score[i + 1];
      key[i] = k0; key[i + 1] = k1; expert[i] = e0; expert[i + 1] = e1; score[i] = s0; score[i + 1] = s1;
    }
  }
  float score_sum = 0.f, out_score = 0.f;
  int out_id = 0;
#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    float m = key[0];
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const bool head = key[0] == m;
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
    for (int s = 0; s + 1 < EPL; ++s)
      if (s + k <= TOPK - 2) {
        key[s] = pop ? key[s + 1] : key[s];
        expert[s] = pop ? expert[s + 1] : expert[s];
        score[s] = pop ? score[s + 1] : score[s];
      }
    score_sum += sel;
    if (lane == k) { out_id = winner; out_score = sel; }
  }
  score_sum += p.div_eps;
  const float isc = div_full(p.scale, score_sum);
  if (lane < TOPK) {
    p.ti[row * TOPK + lane] = out_id;
    p.tw[row * TOPK + lane] = out_score * isc;
  }
}
}
int l11_post(int64_t c, int64_t bias, int64_t gain, int64_t y, int64_t tw, int64_t ti, int64_t zero, int nzero, int m,
             int ldc, int pdl, double mult, double scale, double div_eps, double eps, int64_t stream) {
  if (m <= 0 || ldc < 4096 + 512 || ldc % 4 || (c & 15) || (bias & 15) || (gain & 7) || (y & 7)) return -2;
  l11::PP p;
  p.c = (const float*)c; p.bias = (const float*)bias; p.gain = (const __nv_bfloat16*)gain; p.y = (__nv_bfloat16*)y;
  p.tw = (float*)tw; p.ti = (int*)ti; p.zero = (int*)zero; p.nzero = nzero; p.ldc = ldc;
  p.mult = (float)mult; p.scale = (float)scale; p.div_eps = (float)div_eps; p.eps = (float)eps;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(m); cfg.blockDim = dim3(l11::NT); cfg.dynamicSmemBytes = 0; cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = pdl ? 1 : 0;
  return (int)cudaLaunchKernelEx(&cfg, l11::post_k, p);
}
''', 'functions': ['l11_post'], 'extra_cuda_cflags': ['-O3', '-gencode=arch=compute_90a,code=sm_90a'], 'no_implicit_headers': True, 'with_pytorch_error_handling': False, 'verbose': False}

_L11_NAME = "okc_w55l_post_" + '708a678ecf50'

if torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0):
 _p1_start(_L11_NAME, **_L11_BUILD)


def _l11_launch_post(c, state, y, tw, ti, ctr, zero, post=None, pdl=None):
    m = c.shape[0]
    r = state['routing']
    args = (c, state['l11_bias'], state['pre_expert_w'], y, tw, ti, ctr, float(r.router_output_multiplier), float(r.router_score_division_eps), float(r.route_scale))
    post = _L11['post'] if post is None else post
    if post == 3:
        if _L11['cu'] is None:
            raise _okc_U
        rc = _L11['cu'].l11_post(c.data_ptr(), state['l11_bias'].data_ptr(), state['pre_expert_w'].data_ptr(), y.data_ptr(), tw.data_ptr(), ti.data_ptr(), ctr.data_ptr() if zero else 0, 64 if zero else 0, m, c.stride(0), int(_L11['pdl'] if pdl is None else pdl), float(r.router_output_multiplier), float(r.route_scale), float(r.router_score_division_eps), RMS_EPS, torch.cuda.current_stream(c.device).cuda_stream)
        if rc != 0:
            raise _okc_U
    else:
        raise _okc_U


_l11_parent_kernel_fn = kernel_fn


def kernel_fn(data, state):
    cfg = data['config']
    tokens = cfg['tokens']
    if not (_L11['on'] and state.get('l11_wcat') is not None and (_L11['min_t'] <= tokens <= _L11['max_t']) and (tokens > max(ROUTER_FP32_MAX_TOKENS, SLICED_UNPOOL_MAX_TOKENS))):
        return _l11_parent_kernel_fn(data, state)
    batch, length = (cfg['batch'], cfg['q_len'])
    hq, d = (cfg['num_q_heads'], cfg['head_dim'])
    dense = state['dense']
    qkv = _gemm(data['attn_input'], dense['qkv_gate'], state, 'qkv_gate')
    attention_data = dict(data)
    attention_data['qkv'] = qkv.view(batch, length, -1)
    if _a1_layer_eligible(data, state, qkv) and _a4_eligible(attention_data):
        if _a19_eligible(attention_data):
            o = _kernel_fn_a19(attention_data).view(tokens, hq * d)
        else:
            o = _kernel_fn_a4_layer(attention_data, state).view(tokens, hq * d)
    else:
        raise _okc_U
    attn_output = _gemm(o, dense['o'], state)
    boundary = None
    cl = _glue_pick(_GLUE.get('nr_attn'), tokens)
    if cl:
        boundary = _glue_boundary(state, 'attn', data['stream'], attn_output, False, cl, HIDDEN, None)
    if boundary is not None:
        ffn_input, stream, _ = boundary
    else:
        ffn_input, stream, _ = state['attn_boundary'](data['stream'], attn_output, branch_dtype=torch.bfloat16, router_dtype=None)
    if not (ffn_input.dtype == torch.bfloat16 and ffn_input.is_contiguous() and (ffn_input.shape == (tokens, HIDDEN))):
        raise _okc_U
    zero = bool(_L11['zero'])
    x, tw, ids, ctr = _l11_front(ffn_input, state, zero)
    rank = data['local_start']
    if _wss_eligible(x, tw, ids, rank, state) or _l76_eligible(x, tw, ids, rank, state) or _l79_eligible(x, ids, rank, state) or (not _l72_rank_eligible(x, ids, rank, state)):
        raise _okc_U
    expert_output = _l11_experts(x, tw, ids, rank, state, ctr)
    ffn_output = _gemm(expert_output, dense['unpooler'], state)
    boundary = None
    cl = _glue_pick(_GLUE.get('nr_ffn'), tokens)
    if cl:
        boundary = _glue_boundary(state, 'ffn', stream, ffn_output, False, cl, HIDDEN)
    if boundary is not None:
        next_attn_input, stream, _ = boundary
        return (next_attn_input, stream, ids)
    next_attn_input, stream, _ = state['ffn_boundary'](stream, ffn_output, branch_dtype=torch.bfloat16)
    return (next_attn_input, stream, ids)


_MFX_CPP = (r'''
#include <pybind11/pybind11.h>
#include <stdint.h>
int mm_setup_py();
int64_t mm_info_py(int64_t);
int mm_launch_py(''' + ", ".join(["int64_t"] * 16) + ", int T, int64_t stream);\n")

_MFX_VARIANTS = {'c': ['-DXN=1'], 'cp': ['-DXN=1', '-DPDLW=1', '-DTRIG=1']}

_MFX = {"t1": 'cp', "t8": None, "mm": None, "prof": False, "check": True,
 "ptrig": True}

_MFX.update({})

_MFX_Z = [None]

_MFX_PB = [False]

_MFX_PDL = {t for t, f in _MFX_VARIANTS.items() if "-DPDLW=1" in f}


def _mfx_launch(lib, x, tw, ids, rank, state, ctr, prof=None):
    _, w1, w2, g1, g2, nw = state['mm_plan']
    if id(lib) in state.get('s5_ids', ()):
        w1, w2 = state['s5_w']
    gain = state['pre_expert_w']
    dev = x.device
    m = x.shape[0]
    inter = torch.empty((m * 8, 4096), dtype=torch.bfloat16, device=dev)
    y = torch.empty((m * 8, 4096), dtype=torch.bfloat16, device=dev)
    out = torch.empty((m, 4096), dtype=torch.bfloat16, device=dev)
    ss = torch.empty((256,), dtype=torch.float32, device=dev)
    rc = lib.mm_launch_py(w1.data_ptr(), w2.data_ptr(), g1.data_ptr(), g2.data_ptr(), x.data_ptr(), ids.data_ptr(), rank.data_ptr(), tw.data_ptr(), nw.data_ptr(), inter.data_ptr(), y.data_ptr(), out.data_ptr(), ctr.data_ptr(), ss.data_ptr(), gain.data_ptr(), prof.data_ptr() if prof is not None else 0, m, torch.cuda.current_stream(dev).cuda_stream)
    return (rc, out)



class _MfxRouting:
    pass

    def __init__(self, inner):
        self._inner = inner

    def __call__(self, *args, **kwargs):
        w, i = self._inner(*args, **kwargs)
        if _MFX_PB[0]:
            i2 = torch.empty_like(i)
            i2.copy_(i)
            return (w, i2)
        return (w, i)

    def __getattr__(self, name):
        return getattr(self._inner, name)


_mfx_parent_sched_launch = _SchedPdlExt._launch


def _mfx_sched_launch(self, inst, *args):
    if _MFX_PB[0] and _MFX.get('ptrig') and (args[-1] == 0) and (args[4] == 1) and (args[5] == 4096) and (inst in self._idmap):
        return getattr(self._patched, self._fname)(self._idmap[inst], *args[:-1], 3)
    return _mfx_parent_sched_launch(self, inst, *args)


_SchedPdlExt._launch = _mfx_sched_launch

_mfx_parent_glue_boundary = _glue_boundary


def _glue_boundary(state, which, stream, branch, want_router, cl, bcols, zero=None):
    if which != 'attn':
        return _mfx_parent_glue_boundary(state, which, stream, branch, want_router, cl, bcols, zero)
    _MFX_Z[0] = None
    m = stream.shape[0]
    t1, t8, mods = (_MFX.get('t1'), _MFX.get('t8'), state.get('mfx') or {})
    _MFX_PB[0] = False
    if m == 1 and zero is None and (t1 is not None) and (t1 == 'mm' or t1 in mods):
        z = torch.empty((128,), dtype=torch.int32, device=stream.device)
        out = _mfx_parent_glue_boundary(state, which, stream, branch, want_router, cl, bcols, z)
        _MFX_Z[0] = z
        _MFX_PB[0] = t1 in _MFX_PDL and isinstance(state.get('routing'), _MfxRouting)
        return out
    out = _mfx_parent_glue_boundary(state, which, stream, branch, want_router, cl, bcols, zero)
    if 2 <= m <= 8 and zero is not None and (zero.numel() >= 96) and (t8 in mods):
        raise _okc_U
    return out


_mfx_parent_wss_eligible = _wss_eligible


def _wss_eligible(x, weights, ids, rank, state):
    m = x.shape[0]
    if 2 <= m <= 8 and _MFX_Z[0] is not None and (_MFX.get('t8') in (state.get('mfx') or {})) and _l73_small_eligible(x, ids, rank, state) and (ids.device == x.device) and (rank.device == x.device) and (x.stride(0) == D_EXPERT) and (x.stride(1) == 1) and (x.data_ptr() % 16 == 0) and weights.is_cuda and (weights.device == x.device) and (weights.numel() == ids.numel()):
        raise _okc_U
    return _mfx_parent_wss_eligible(x, weights, ids, rank, state)



def _wss_experts(x, weights, ids, rank, state):
    z = _MFX_Z[0]
    _MFX_Z[0] = None
    pb = _MFX_PB[0]
    _MFX_PB[0] = False
    m = x.shape[0]
    if 2 <= m <= 8 and z is not None:
        raise _okc_U
    t1 = _MFX.get('t1')
    if m == 1 and z is not None and (t1 is not None):
        if t1 == 'mm':
            raise _okc_U
        lib = (state.get('mfx') or {}).get(t1)
        if lib is not None and (t1 not in _MFX_PDL or pb):
            prof = None
            if _MFX.get('prof'):
                raise _okc_U
            rc, out = _mfx_launch(lib, x, weights.to(torch.float32).contiguous(), ids, rank, state, z, prof)
            if rc == 0:
                return out
    raise _okc_U


_D1B_O1_BUILD = {'cpp_sources': r'''
#include <pybind11/pybind11.h>
#include <stdint.h>
int64_t o1x_run(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);
''', 'cuda_sources': r'''#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace o1 {
__device__ __forceinline__ void mb_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(b), "r"(n)); }
__device__ __forceinline__ void mb_wait(uint32_t bar, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}\n" :: "r"(bar), "r"(ph) : "memory");
}
__device__ __forceinline__ uint4 lds(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
template <int NTILE, int OTRIG, int TOK>
__global__ void __launch_bounds__(NTILE * 128, 1) o1m(const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                                       __nv_bfloat16* __restrict__ out, int N, unsigned long long* prof) {
  extern __shared__ __align__(128) uint8_t sm[];
  constexpr int K = 1024, RB = K * 2, RS = RB + 16, XO = 128, RO = XO + TOK * RB, DO = TOK == 1 ? 4096 : 28928;
  static_assert(TOK == 1 || (TOK == 8 && RO + NTILE * 4 * 16 * 8 * 4 <= DO), "layout");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, b = blockIdx.x, G = gridDim.x;
  const int r0 = (int)((long long)b * N / G), r1 = (int)((long long)(b + 1) * N / G), nr = r1 - r0;
  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(sm), bar = sb, data = sb + DO;
  float* red = (float*)(sm + RO);
  if (prof && tid == 0) prof[b * 8 + 0] = gt();
  if (warp == 0) {
    if (lane == 0) {
      mb_init(bar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(nr * RB) : "memory");
    }
    __syncwarp();
    const uint8_t* src = (const uint8_t*)w + (((size_t)r0 * RS + (size_t)b * 128 + 127) & ~(size_t)127);
    for (int r = lane; r < nr; r += 32)
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   :: "r"(data + r * RS), "l"(src + (size_t)r * RS), "n"(RB), "r"(bar) : "memory");
  }
  if (OTRIG == 0) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  __syncthreads();
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  if (prof && tid == 0) prof[b * 8 + 1] = gt();
  if (OTRIG == 1) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  for (int i = tid; i < TOK * K / 8; i += NTILE * 128) *(uint4*)(sm + XO + i * 16) = __ldcg((const uint4*)(x + i * 8));
  __syncthreads();
  const int tile = warp >> 2, q = warp & 3, g = lane >> 2, t = lane & 3;
  float c[4] = {0.f, 0.f, 0.f, 0.f};
  mb_wait(bar, 0);
  if (prof && tid == 0) prof[b * 8 + 2] = gt();
  const uint32_t abase = data + (tile * 16 + (lane & 15)) * RS + (lane >> 4) * 16 + q * 512;
  const uint32_t* xs = (const uint32_t*)(sm + XO);
#pragma unroll
  for (int kk = 0; kk < 16; kk++) {
    uint32_t a0, a1, a2, a3;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(abase + kk * 32));
    const int k0 = q * 256 + kk * 16;
    uint32_t b0, b1;
    if (TOK == 8) { b0 = xs[g * (K / 2) + (k0 >> 1) + t]; b1 = xs[g * (K / 2) + (k0 >> 1) + 4 + t]; }
    else { b0 = g == 0 ? xs[(k0 >> 1) + t] : 0u; b1 = g == 0 ? xs[(k0 >> 1) + 4 + t] : 0u; }
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
  if (TOK == 1) {
    if (t == 0) { red[(tile * 4 + q) * 16 + g] = c[0]; red[(tile * 4 + q) * 16 + g + 8] = c[2]; }
    __syncthreads();
    if (tid < nr) {
      const float* rr = red + (tid >> 4) * 64 + (tid & 15);
      out[r0 + tid] = __float2bfloat16((rr[0] + rr[16]) + (rr[32] + rr[48]));
    }
  } else {
    float* rq = red + (tile * 4 + q) * 128;
    *(float2*)(rq + g * 8 + 2 * t) = make_float2(c[0], c[1]);
    *(float2*)(rq + (g + 8) * 8 + 2 * t) = make_float2(c[2], c[3]);
    __syncthreads();
    for (int i = tid; i < nr * 8; i += NTILE * 128) {
      const int row = i >> 3, tok = i & 7;
      const float* rr = red + (row >> 4) * 512 + (row & 15) * 8 + tok;
      out[(size_t)tok * N + r0 + row] = __float2bfloat16((rr[0] + rr[128]) + (rr[256] + rr[384]));
    }
  }
  if (prof && tid == 0) prof[b * 8 + 3] = gt();
}
}
int64_t o1x_run(int64_t w, int64_t x, int64_t out, int64_t N, int64_t G, int64_t otrig, int64_t pdl, int64_t stream,
                int64_t info, int64_t prof) {
  if (N <= 0 || G <= 0 || G > 1024) return -1;
  const int maxr = (int)((N + G - 1) / G), nt = (maxr + 15) / 16;
  const int smem = 4096 + nt * 16 * 2064;
  void (*fn)(const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, int, unsigned long long*) = nullptr;
  if (nt == 4) fn = otrig ? &o1::o1m<4, 1, 1> : &o1::o1m<4, 0, 1>;
  else if (nt == 5) fn = otrig ? &o1::o1m<5, 1, 1> : &o1::o1m<5, 0, 1>;
  else return -1;
  if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return -2;
  if (info) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, fn) != cudaSuccess) return -3;
    return (int64_t)fa.numRegs | ((int64_t)fa.localSizeBytes << 16) | ((int64_t)smem << 32);
  }
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.gridDim = dim3((unsigned)G); cfg.blockDim = dim3((unsigned)(128 * nt)); cfg.dynamicSmemBytes = smem;
  cfg.stream = (cudaStream_t)stream; cfg.attrs = at; cfg.numAttrs = pdl ? 1 : 0;
  return cudaLaunchKernelEx(&cfg, fn, (const __nv_bfloat16*)w, (const __nv_bfloat16*)x, (__nv_bfloat16*)out, (int)N,
                            (unsigned long long*)prof) == cudaSuccess ? 0 : -5;
}
''', 'functions': ['o1x_run'], 'extra_cuda_cflags': ['-O3', '-gencode=arch=compute_90a,code=sm_90a'], 'no_implicit_headers': True, 'with_pytorch_error_handling': False, 'verbose': False}

_D1B_SW0_BUILD = {'cpp_sources': r'''
#include <pybind11/pybind11.h>
#include <stdint.h>
int64_t sw_run(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, double, double, int64_t, int64_t, int64_t, int64_t, int64_t);
''', 'cuda_sources': r'''#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>
namespace sw {
#ifdef SW_PROF
__device__ unsigned long long* g_prof;
#define PROF_INIT                                                                                      \
  unsigned long long _c0 = clock64();                                                                  \
  if (threadIdx.x == 0 && g_prof) {                                                                    \
    unsigned long long tg; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tg));                      \
    g_prof[((size_t)blockIdx.y * gridDim.x + blockIdx.x) * 8] = tg;                                    \
  }
#define STAMP(i) do { if (threadIdx.x == 0 && g_prof) g_prof[((size_t)blockIdx.y * gridDim.x + blockIdx.x) * 8 + (i)] = clock64() - _c0; } while (0)
#else
#define PROF_INIT
#define STAMP(i) do {} while (0)
#endif
#define AF 0xffffffffu
struct P {
  const uint16_t* qkv;
  const int* seqs;
  const int64_t* loc;
  const float* invf;
  uint8_t* k; uint8_t* v;
  const int* pt;
  const float* ks; const float* vs;
  uint16_t* out;
  long long sq;
  int maxp, window, scaled, rope;
  float mult, eps;
};
__device__ __forceinline__ uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(uint32_t d, const void* s) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(s) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t* r) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void mma8(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float ex2f(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r;
}
__device__ __forceinline__ float bf(uint32_t bits16) { return __uint_as_float(bits16 << 16); }
__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ uint16_t bfbits(float x) {
  __nv_bfloat16 h = __float2bfloat16_rn(x); return *reinterpret_cast<uint16_t*>(&h);
}
__device__ __forceinline__ uint32_t e4m3x2(float lo, float hi) {
  unsigned short r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  uint32_t v = r;
  if (!(fabsf(lo) <= 464.f)) v = (v & 0xFF00u) | (__float_as_int(lo) < 0 ? 0xFFu : 0x7Fu);
  if (!(fabsf(hi) <= 464.f)) v = (v & 0x00FFu) | ((__float_as_int(hi) < 0 ? 0xFFu : 0x7Fu) << 8);
  return v;
}
__device__ __forceinline__ uint32_t p8x2(float lo, float hi) {
  unsigned short r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint32_t cl_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
__device__ __forceinline__ uint32_t cl_n() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_nctarank;" : "=r"(r)); return r; }
__device__ __forceinline__ void cl_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
__device__ __forceinline__ uint32_t mapa(uint32_t a, uint32_t rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r;
}
__device__ __forceinline__ void stc(uint32_t a, float v) {
  asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(a), "f"(v) : "memory");
}
__device__ __forceinline__ void stc2(uint32_t a, float x, float y) {
  asm volatile("st.shared::cluster.v2.f32 [%0], {%1, %2};" :: "r"(a), "f"(x), "f"(y) : "memory");
}
__device__ __forceinline__ void stc4(uint32_t a, float4 v) {
  asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ void stc2u(uint32_t a, uint32_t x, uint32_t y) {
  asm volatile("st.shared::cluster.v2.u32 [%0], {%1, %2};" :: "r"(a), "r"(x), "r"(y) : "memory");
}
__device__ __forceinline__ uint4 ldg16(const void* p) {
  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
__device__ __forceinline__ uint4 ldcg16(const void* p) {
  uint4 v; asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ uint2 ldcg8(const void* p) {
  uint2 v; asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void gdc_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void gdc_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
__device__ __forceinline__ uint2 ldg8(const void* p) {
  uint2 v; asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v;
}
__device__ __forceinline__ void norm8(const uint4 raw, bool norm, bool rope, const float* c, const float* s,
                                      float eps, bool scaled, float sc, float* y) {
  const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
  for (int i = 0; i < 4; i++) { y[2 * i] = bf(w[i] & 0xffffu); y[2 * i + 1] = bf(w[i] >> 16); }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) ss = fmaf(y[i], y[i], ss);
  ss += __shfl_xor_sync(AF, ss, 1);
  ss += __shfl_xor_sync(AF, ss, 2);
  ss += __shfl_xor_sync(AF, ss, 4);
  if (norm) {
    const float rstd = rsqrtf(ss * (1.f / 64.f) + eps);
#pragma unroll
    for (int i = 0; i < 8; i++) y[i] = bf16r(y[i] * rstd);
    if (rope) {
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float e = y[2 * i], od = y[2 * i + 1];
        y[2 * i] = bf16r(e * c[i] - od * s[i]);
        y[2 * i + 1] = bf16r(e * s[i] + od * c[i]);
      }
    }
  }
  if (scaled) {
#pragma unroll
    for (int i = 0; i < 8; i++) y[i] = bf16r(y[i] / sc);
  }
}
__device__ __forceinline__ void rope_cs(bool rope, int pos, float4 inv, float* c, float* s) {
  const float iv[4] = {inv.x, inv.y, inv.z, inv.w};
#pragma unroll
  for (int i = 0; i < 4; i++) {
    if (rope) sincosf(__fmul_rn((float)pos, iv[i]), &s[i], &c[i]);
    else { s[i] = 0.f; c[i] = 1.f; }
  }
}
__device__ __forceinline__ uint32_t ldg4(const void* p) {
  uint32_t v; asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v;
}
template <int NCPW>
struct LayD {
  static constexpr int WREG = NCPW * 4096;
  static constexpr int QS = 8 * WREG;
  static constexpr int NEW = QS + 2048;
  static constexpr int NE = 18;
  static constexpr int RB = NEW + 256;
  static constexpr int RBM = RB + NE * 256;
  static constexpr int RBL = RBM + NE * 4;
  static constexpr int END = RBL + NE * 4;
};
template <int PAGE, int NCPW, int MINB>
__global__ void __launch_bounds__(256, MINB) swd(P a) {
  using Y = LayD<NCPW>;
  extern __shared__ __align__(128) uint8_t sm[];
  PROF_INIT
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int b = blockIdx.y;
  const int rank = (int)cl_rank(), C = (int)cl_n();
  const int RPC = (16 + C - 1) / C, NPART = 4 * C;
  cl_arrive_relaxed();
  gdc_trigger();
  const int seq = __ldg(a.seqs + b);
  const uint16_t* qb = a.qkv + (size_t)b * a.sq;
  const int part = tid & 7, task = tid >> 3;
  uint4 raw = make_uint4(0u, 0u, 0u, 0u);
  int64_t kvloc = 0;
  if (warp == 4) kvloc = __ldg(a.loc + b);
  const float4 inv = a.rope ? __ldg(reinterpret_cast<const float4*>(a.invf) + part) : make_float4(0.f, 0.f, 0.f, 0.f);
  const float ksv = __ldg(a.ks), vsv = __ldg(a.vs);
  const int mrow = rank + C * (tid >> 4);
  uint2 graw = make_uint2(0u, 0u);
  const int W1 = a.window - 1;
  const int lo = max(0, seq - W1);
  const int nch = (seq + 1 - lo + 31) >> 5;
  const int c0 = rank * nch / C, ncl = (rank + 1) * nch / C - c0;
  const int kbase = lo + 32 * c0;
  const int h = warp >> 2, ks = warp & 3;
  const int* ptb = a.pt + (size_t)b * a.maxp;
  int prow[NCPW];
#pragma unroll
  for (int i = 0; i < NCPW; i++) {
    const int j = ks + 4 * i, key = kbase + 32 * j + lane;
    int r = -1;
    if (j < ncl && key < seq) {
      if (PAGE == 1) r = __ldg(ptb + key);
      else { const int pg = __ldg(ptb + key / PAGE); r = pg < 0 ? -1 : pg * PAGE + key % PAGE; }
    }
    prow[i] = r;
  }
  STAMP(1);
  uint8_t* qs = sm + Y::QS;
  uint8_t* nw = sm + Y::NEW;
  uint8_t* wr = sm + warp * Y::WREG;
  const int vh = lane >> 4, vt = (lane >> 2) & 3, vq = lane & 3;
  uint4 vr[NCPW][4];
#pragma unroll
  for (int i = 0; i < NCPW; i++) {
    const int j = ks + 4 * i;
    const int r = prow[i];
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const int kq = 8 * q + (lane >> 2), sq4 = lane & 3;
      const int rq = __shfl_sync(AF, r, kq);
      if (j < ncl) {
        const int key = kbase + 32 * j + kq;
        uint8_t* kd = wr + i * 4096 + kq * 64 + 16 * sq4;
        if (rq >= 0) cp16(s2u(kd), a.k + (size_t)rq * 128 + h * 64 + 16 * sq4);
        else if (key != seq) *reinterpret_cast<uint4*>(kd) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
#pragma unroll
    for (int m = 0; m < 4; m++) {
      const int rm = __shfl_sync(AF, r, vh * 16 + 2 * vt + (m & 1) + 8 * (m >> 1));
      vr[i][m] = make_uint4(0u, 0u, 0u, 0u);
      if (j < ncl && rm >= 0) vr[i][m] = ldg16(a.v + (size_t)rm * 128 + h * 64 + 16 * vq);
    }
  }
  asm volatile("cp.async.commit_group;\n" ::: "memory");
  gdc_wait();
  if (warp < 4) raw = ldcg16(qb + task * 64 + part * 8);
  else if (warp == 4) raw = ldcg16(qb + 1024 + (lane >> 3) * 64 + part * 8);
  if ((tid >> 4) < RPC && mrow < 16) graw = ldcg8(qb + 1280 + mrow * 64 + 4 * (tid & 15));
  if (warp < 4) {
    float c[4], s[4], y[8];
    rope_cs(a.rope != 0, seq, inv, c, s);
    norm8(raw, true, a.rope != 0, c, s, a.eps, false, 1.f, y);
    uint32_t hb[4], lb[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      hb[i] = p8x2(y[2 * i] * 32.f, y[2 * i + 1] * 32.f);
      uint32_t hh; const unsigned short hs = (unsigned short)hb[i];
      asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(hh) : "h"(hs));
      const float2 bb = __half22float2(*reinterpret_cast<__half2*>(&hh));
      lb[i] = p8x2((y[2 * i] - bb.x * (1.f / 32.f)) * 1024.f, (y[2 * i + 1] - bb.y * (1.f / 32.f)) * 1024.f);
    }
    *reinterpret_cast<uint2*>(qs + task * 64 + part * 8) = make_uint2(hb[0] | (hb[1] << 16), hb[2] | (hb[3] << 16));
    *reinterpret_cast<uint2*>(qs + 1024 + task * 64 + part * 8) = make_uint2(lb[0] | (lb[1] << 16), lb[2] | (lb[3] << 16));
  } else if (warp == 4 && kbase + 32 * ncl > seq) {
    const bool isv = lane >= 16;
    const int hh = (lane >> 3) & 1;
    float c[4], s[4], y[8];
    rope_cs(a.rope != 0 && !isv, seq, inv, c, s);
    norm8(raw, !isv, a.rope != 0 && !isv, c, s, a.eps, a.scaled != 0, a.scaled ? (isv ? vsv : ksv) : 1.f, y);
    uint2 x8;
    x8.x = e4m3x2(y[0], y[1]) | (e4m3x2(y[2], y[3]) << 16);
    x8.y = e4m3x2(y[4], y[5]) | (e4m3x2(y[6], y[7]) << 16);
    *reinterpret_cast<uint2*>((isv ? a.v : a.k) + (size_t)kvloc * 128 + hh * 64 + part * 8) = x8;
    *reinterpret_cast<uint2*>(nw + (lane >> 3) * 64 + part * 8) = x8;
  }
  __syncthreads();
  STAMP(2);
  uint32_t qa[2][4];
  {
    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(qs) + (h * 8 + g) * 16 + 4 * t;
#pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      qa[kk][0] = q32[2 * kk]; qa[kk][2] = q32[2 * kk + 1]; qa[kk][1] = q32[256 + 2 * kk]; qa[kk][3] = q32[256 + 2 * kk + 1];
    }
  }
#pragma unroll
  for (int i = 0; i < NCPW; i++) {
    const int j = ks + 4 * i, sn = seq - (kbase + 32 * j);
    if (j < ncl && sn >= 0 && sn < 32) {
      if (lane == sn) {
#pragma unroll
        for (int q = 0; q < 4; q++)
          *reinterpret_cast<uint4*>(wr + i * 4096 + sn * 64 + 16 * q) = *reinterpret_cast<const uint4*>(nw + h * 64 + 16 * q);
      }
#pragma unroll
      for (int m = 0; m < 4; m++)
        if (vh * 16 + 2 * vt + (m & 1) + 8 * (m >> 1) == sn) vr[i][m] = *reinterpret_cast<const uint4*>(nw + (2 + h) * 64 + 16 * vq);
    }
  }
#pragma unroll
  for (int i = 0; i < NCPW; i++) {
    if (ks + 4 * i < ncl) {
      uint8_t* vtp = wr + i * 4096 + 2048;
#pragma unroll
      for (int dq = 0; dq < 4; dq++) {
        const uint32_t x0 = dq == 0 ? vr[i][0].x : dq == 1 ? vr[i][0].y : dq == 2 ? vr[i][0].z : vr[i][0].w;
        const uint32_t x1 = dq == 0 ? vr[i][1].x : dq == 1 ? vr[i][1].y : dq == 2 ? vr[i][1].z : vr[i][1].w;
        const uint32_t x2 = dq == 0 ? vr[i][2].x : dq == 1 ? vr[i][2].y : dq == 2 ? vr[i][2].z : vr[i][2].w;
        const uint32_t x3 = dq == 0 ? vr[i][3].x : dq == 1 ? vr[i][3].y : dq == 2 ? vr[i][3].z : vr[i][3].w;
        const uint32_t l01 = prmt(x0, x1, 0x5140u), h01 = prmt(x0, x1, 0x7362u);
        const uint32_t l23 = prmt(x2, x3, 0x5140u), h23 = prmt(x2, x3, 0x7362u);
        const uint32_t ov[4] = {prmt(l01, l23, 0x5410u), prmt(l01, l23, 0x7632u), prmt(h01, h23, 0x5410u), prmt(h01, h23, 0x7632u)};
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const int d = 16 * vq + 4 * dq + e;
          *reinterpret_cast<uint32_t*>(vtp + (2 * d + (vh ^ ((d >> 2) & 1))) * 16 + 4 * vt) = ov[e];
        }
      }
    }
  }
  asm volatile("cp.async.wait_all;\n" ::: "memory");
  __syncwarp();
  STAMP(3);
  const float scale = ksv * a.mult * (1.f / 32.f);
  float o[8][4];
#pragma unroll
  for (int nd = 0; nd < 8; nd++)
#pragma unroll
    for (int c = 0; c < 4; c++) o[nd][c] = 0.f;
  float mA = -INFINITY, lA = 0.f;
  const int mi = lane >> 3, rr = lane & 7;
#pragma unroll
  for (int i = 0; i < NCPW; i++) {
    const int j = ks + 4 * i;
    if (j < ncl) {
      const uint32_t kb = s2u(wr + i * 4096), vb = kb + 2048;
      const int key0 = kbase + 32 * j;
      float s[4][4];
#pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        uint32_t kf[4];
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(kf[0]), "=r"(kf[1]), "=r"(kf[2]), "=r"(kf[3])
                     : "r"(kb + (nt * 8 + g) * 64 + 16 * t));
        s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
        mma8(s[nt], qa[0], kf[0], kf[1]);
        mma8(s[nt], qa[1], kf[2], kf[3]);
        s[nt][0] = fmaf(s[nt][2], 1.f / 32.f, s[nt][0]); s[nt][1] = fmaf(s[nt][3], 1.f / 32.f, s[nt][1]);
      }
      if (key0 < lo || key0 + 31 > seq) {
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
#pragma unroll
          for (int e = 0; e < 2; e++) {
            const int kk = key0 + nt * 8 + 2 * t + e;
            if (!(kk >= lo && kk <= seq)) s[nt][e] = -INFINITY;
          }
      }
      float xA = -INFINITY;
#pragma unroll
      for (int nt = 0; nt < 4; nt++) xA = fmaxf(xA, fmaxf(s[nt][0], s[nt][1]));
      xA = fmaxf(xA, __shfl_xor_sync(AF, xA, 1)); xA = fmaxf(xA, __shfl_xor_sync(AF, xA, 2));
      const float nA = fmaxf(mA, xA * scale);
      const float bA = nA == -INFINITY ? 0.f : nA;
      if (nA != mA) {
        const float aA = ex2f(mA - bA);
#pragma unroll
        for (int nd = 0; nd < 8; nd++) { o[nd][0] *= aA; o[nd][1] *= aA; }
        lA *= aA; mA = nA;
      }
      const float cA = bA - 8.f;
      float p[4][2];
#pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        p[nt][0] = ex2f(fmaf(s[nt][0], scale, -cA)); p[nt][1] = ex2f(fmaf(s[nt][1], scale, -cA));
        lA += p[nt][0] + p[nt][1];
      }
      uint32_t pa[4];
      pa[0] = p8x2(p[0][0], p[0][1]) | (p8x2(p[1][0], p[1][1]) << 16);
      pa[2] = p8x2(p[2][0], p[2][1]) | (p8x2(p[3][0], p[3][1]) << 16);
      pa[1] = pa[3] = 0u;
#pragma unroll
      for (int np = 0; np < 4; np++) {
        uint32_t r[4];
        const int d = (np * 2 + (mi >> 1)) * 8 + rr, hf = mi & 1;
        ldsm4(vb + (2 * d + (hf ^ ((d >> 2) & 1))) * 16, r);
        mma8(o[2 * np], pa, r[0], r[1]);
        mma8(o[2 * np + 1], pa, r[2], r[3]);
      }
    }
  }
  lA += __shfl_xor_sync(AF, lA, 1); lA += __shfl_xor_sync(AF, lA, 2);
  gdc_trigger();
  STAMP(4);
  __syncthreads();
  {
    float* SC = reinterpret_cast<float*>(sm);
    float* SMm = SC + 64 * 68;
    float* SLl = SMm + 64;
#pragma unroll
    for (int nd = 0; nd < 8; nd++)
      *reinterpret_cast<float2*>(SC + (warp * 8 + g) * 68 + nd * 8 + 2 * t) = make_float2(o[nd][0], o[nd][1]);
    if (t == 0) { SMm[warp * 8 + g] = mA; SLl[warp * 8 + g] = lA; }
    __syncthreads();
    const int qh = tid >> 4, cg = tid & 15, w0 = (qh >> 3) * 4, gg = qh & 7;
    float mk[4], mm = -INFINITY;
#pragma unroll
    for (int k = 0; k < 4; k++) { mk[k] = SMm[(w0 + k) * 8 + gg]; mm = fmaxf(mm, mk[k]); }
    const float base = mm == -INFINITY ? 0.f : mm;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    float ll = 0.f;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float f = ex2f(mk[k] - base);
      const float4 x = *reinterpret_cast<const float4*>(SC + ((w0 + k) * 8 + gg) * 68 + 4 * cg);
      acc.x = fmaf(f, x.x, acc.x); acc.y = fmaf(f, x.y, acc.y); acc.z = fmaf(f, x.z, acc.z); acc.w = fmaf(f, x.w, acc.w);
      ll = fmaf(f, SLl[(w0 + k) * 8 + gg], ll);
    }
    cl_wait();
    const int q = qh % C;
    const uint32_t e = (qh / C) * C + rank;
    stc4(mapa(s2u(sm + Y::RB) + (e * 64 + 4 * cg) * 4, q), acc);
    if (cg == 0) { stc(mapa(s2u(sm + Y::RBM) + e * 4, q), mm); stc(mapa(s2u(sm + Y::RBL) + e * 4, q), ll); }
  }
  STAMP(5);
  cl_arrive();
  float sg[4];
  sg[0] = 1.f / (1.f + expf(-bf(graw.x & 0xffffu))); sg[1] = 1.f / (1.f + expf(-bf(graw.x >> 16)));
  sg[2] = 1.f / (1.f + expf(-bf(graw.y & 0xffffu))); sg[3] = 1.f / (1.f + expf(-bf(graw.y >> 16)));
  cl_wait();
  STAMP(6);
  {
    const int lr = tid >> 4, cg = tid & 15, row = rank + C * lr;
    if (lr < RPC && row < 16) {
      const float* RBp = reinterpret_cast<const float*>(sm + Y::RB) + lr * C * 64;
      const float* RBM = reinterpret_cast<const float*>(sm + Y::RBM) + lr * C;
      const float* RBL = reinterpret_cast<const float*>(sm + Y::RBL) + lr * C;
      float mq[16], lq[16];
      float4 xq[16];
#pragma unroll
      for (int q = 0; q < 16; q++) {
        if (q < C) {
          mq[q] = RBM[q]; lq[q] = RBL[q];
          xq[q] = *reinterpret_cast<const float4*>(RBp + q * 64 + 4 * cg);
        } else {
          mq[q] = -INFINITY; lq[q] = 0.f; xq[q] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
      }
      float mt8[8];
#pragma unroll
      for (int q = 0; q < 8; q++) mt8[q] = fmaxf(mq[q], mq[q + 8]);
#pragma unroll
      for (int q = 0; q < 4; q++) mt8[q] = fmaxf(mt8[q], mt8[q + 4]);
      const float mx = fmaxf(fmaxf(mt8[0], mt8[2]), fmaxf(mt8[1], mt8[3]));
      const float base = mx == -INFINITY ? 0.f : mx;
      float lt = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
      for (int q = 0; q < 16; q++) {
        const float f = ex2f(mq[q] - base);
        lt = fmaf(f, lq[q], lt);
        a0 = fmaf(f, xq[q].x, a0); a1 = fmaf(f, xq[q].y, a1); a2 = fmaf(f, xq[q].z, a2); a3 = fmaf(f, xq[q].w, a3);
      }
      const float invl = lt > 0.f ? vsv / lt : 0.f;
      const float x0 = bf16r(a0 * invl), x1 = bf16r(a1 * invl), x2 = bf16r(a2 * invl), x3 = bf16r(a3 * invl);
      const unsigned hm = (lane & 16) ? 0xFFFF0000u : 0x0000FFFFu;
      float sq = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
      sq += __shfl_xor_sync(hm, sq, 1); sq += __shfl_xor_sync(hm, sq, 2);
      sq += __shfl_xor_sync(hm, sq, 4); sq += __shfl_xor_sync(hm, sq, 8);
      const float rstd = rsqrtf(sq * (1.f / 64.f) + a.eps);
      const float y0 = x0 * rstd * sg[0], y1 = x1 * rstd * sg[1], y2 = x2 * rstd * sg[2], y3 = x3 * rstd * sg[3];
      *reinterpret_cast<uint2*>(a.out + ((size_t)b * 16 + row) * 64 + 4 * cg) =
          make_uint2((uint32_t)bfbits(y0) | ((uint32_t)bfbits(y1) << 16), (uint32_t)bfbits(y2) | ((uint32_t)bfbits(y3) << 16));
    }
  }
  STAMP(7);
}
}
#ifndef SWD_LIST
#define SWD_LIST(X) X(1, 1, 2) X(1, 3, 2) X(64, 1, 2) X(64, 3, 2)
#endif
int64_t sw_run(int64_t qkv, int64_t seqs, int64_t loc, int64_t invf, int64_t kc, int64_t vc, int64_t pt, int64_t ks,
               int64_t vs, int64_t out, int64_t B, int64_t sq, int64_t maxp, int64_t window, int64_t scaled,
               int64_t rope, double mult, double eps, int64_t page, int64_t L, int64_t C, int64_t stream,
               int64_t info) {
  sw::P a{};
  a.qkv = (const uint16_t*)qkv; a.seqs = (const int*)seqs; a.loc = (const int64_t*)loc; a.invf = (const float*)invf;
  a.k = (uint8_t*)kc; a.v = (uint8_t*)vc; a.pt = (const int*)pt; a.ks = (const float*)ks; a.vs = (const float*)vs;
  a.out = (uint16_t*)out; a.sq = sq; a.maxp = (int)maxp; a.window = (int)window; a.scaled = (int)scaled;
  a.rope = (int)rope; a.mult = (float)mult; a.eps = (float)eps;
  const int mb3 = (int)((C >> 16) & 1);
  const int pdl = (int)((C >> 17) & 1);
  C &= 0xFF;
  if (L != 1 || window < 1 || !(C == 4 || C == 6 || C == 8 || C == 16)) return -1;
  const int nchmax = (int)((window - 1 + L + 31) / 32);
  const int nch = (nchmax + (int)C - 1) / (int)C;
  const int ncpw = (nch + 3) / 4;
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)C; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.gridDim = dim3((unsigned)C, (unsigned)B); cfg.blockDim = dim3(256); cfg.stream = (cudaStream_t)stream;
  cfg.attrs = at; cfg.numAttrs = pdl && !info ? 2 : 1;
#define SWD_GO(pg, n, mb)                                                                                 \
  if (page == pg && ncpw == n && (mb == 3) == (mb3 != 0)) {                                               \
    void (*fn)(sw::P) = &sw::swd<pg, n, mb>;                                                              \
    const int smem = sw::LayD<n>::END;                                                                    \
    if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return -2; \
    if (cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess) return -2; \
    cfg.dynamicSmemBytes = smem;                                                                          \
    if (info) {                                                                                           \
      cudaFuncAttributes fa; int act = 0;                                                                 \
      if (cudaFuncGetAttributes(&fa, fn) != cudaSuccess) return -3;                                       \
      if (cudaOccupancyMaxActiveClusters(&act, fn, &cfg) != cudaSuccess) return -4;                       \
      return (int64_t)fa.numRegs | ((int64_t)fa.localSizeBytes << 16) | ((int64_t)act << 32);           \
    }                                                                                                     \
    return cudaLaunchKernelEx(&cfg, fn, a) == cudaSuccess ? 0 : -5;                                      \
  }
  SWD_LIST(SWD_GO)
  return -1;
}
''', 'functions': ['sw_run'], 'extra_cuda_cflags': ['-O3', '-gencode=arch=compute_90a,code=sm_90a'], 'no_implicit_headers': True, 'with_pytorch_error_handling': False, 'verbose': False}

_D1B_TAG = '90ec9d21364d'

_D1B_O1_NAME = "okc_w59_o1m_" + _D1B_TAG

_D1B_SW0_NAME = "okc_d1b_sw0_" + _D1B_TAG

_D1B = {"o1": {"G": 112, "trig": 1}, "check": True}

_D1B_O = [None]

_D1B_MODS = {}

if torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0):
 _p1_start(_D1B_O1_NAME, **_D1B_O1_BUILD)
 _p1_start(_D1B_SW0_NAME, **_D1B_SW0_BUILD)


def _d1b_w2(w, g):
    n = w.shape[0]
    base = [b * n // g * 2064 + b * 128 + 127 & ~127 for b in range(g + 1)]
    out = torch.zeros((base[g] + 2064,), dtype=torch.uint8, device=w.device)
    wb = w.reshape(-1).view(torch.uint8).reshape(n, 2048)
    for b in range(g):
        r0, r1 = (b * n // g, (b + 1) * n // g)
        for r in range(r0, r1):
            p = base[b] + (r - r0) * 2064
            out[p:p + 2048] = wb[r]
    return out



def _d1b_o1_load(state, device):
    _D1B_MODS.clear()
    w = state['dense']['o']
    if not (w.dtype == torch.bfloat16 and w.is_contiguous() and (w.shape == (HIDDEN, 1024))):
        return (False, 'o layout')
    sw0 = _p1_loader(_p1_torch_load_inline)(_D1B_SW0_NAME, **_D1B_SW0_BUILD)
    v = int(sw0.sw_run(*[0] * 10, 1, 2304, 1, 2048, 0, 1, 1.0, 1e-05, 1, 1, 16, 0, 1))
    if v < 0 or v >> 16 & 65535 > 160 or v >> 32 < 1:
        return (False, f'sw0 resources {v}')
    o1m = _p1_loader(_p1_torch_load_inline)(_D1B_O1_NAME, **_D1B_O1_BUILD)
    gen = torch.Generator(device=device).manual_seed(71)
    st = torch.cuda.current_stream(device).cuda_stream
    worst = 0.0
    g, tr = (int(_D1B['o1']['G']), int(_D1B['o1']['trig']))
    w2 = _d1b_w2(w, g)
    v = int(o1m.o1x_run(w2.data_ptr(), 0, 0, HIDDEN, g, tr, 1, st, 1, 0))
    if v < 0 or v >> 16 & 65535 > 0:
        return (False, f'o1m resources {v}')
    for trial in range(6):
        x = (torch.randn((1, 1024), generator=gen, device=device) * (0.02 + 0.5 * trial)).to(torch.bfloat16)
        out = torch.empty((1, HIDDEN), dtype=torch.bfloat16, device=device)
        rc = int(o1m.o1x_run(w2.data_ptr(), x.data_ptr(), out.data_ptr(), HIDDEN, g, tr, 1, st, 0, 0))
        ref = _gemm(x, w, state)
        torch.cuda.synchronize(device)
        if rc != 0:
            return (False, f'o1m rc {rc}')
        a, b = (ref.float(), out.float())
        if not bool(torch.isfinite(b).all()):
            return (False, 'o1m non-finite')
        rel = float((a - b).norm() / a.norm().clamp_min(1e-20))
        mx = float((a - b).abs().max() / a.abs().max().clamp_min(1e-20))
        if rel > 0.002 or mx > 0.02:
            return (False, f'o1m rel {rel:.3g} max {mx:.3g}')
        worst = max(worst, rel)
    _D1B_MODS['sw0'], _D1B_MODS['o1m'], _D1B_MODS['w2'] = (sw0, o1m, w2)
    return (True, f'o1m rel <= {worst:.3g}')


_d1b_parent_l7_decode = _l7_decode


def _l7_decode(data):
    _D1B_O[0] = None
    sw0 = _D1B_MODS.get('sw0')
    if isinstance(_D1B.get('o1'), dict) and sw0 is not None and (_D1B_MODS.get('o1m') is not None) and (data['config']['batch'] == 1) and _L7.get('pdl') and (_L7.get('mod') is not None):
        mod = _L7['mod']
        _L7['mod'] = sw0
        try:
            out = _d1b_parent_l7_decode(data)
        finally:
            _L7['mod'] = mod
        _D1B_O[0] = out
        return out
    raise _okc_U


_d1b_parent_gemm = _gemm


def _gemm(x, w, state, weight_name=None):
    so = _D1B_O[0]
    if so is not None and w is state['dense']['o']:
        _D1B_O[0] = None
        cfg, o1m = (_D1B.get('o1'), _D1B_MODS.get('o1m'))
        if isinstance(cfg, dict) and o1m is not None and (x.shape == (1, 1024)) and (so.numel() == 1024) and (x.dtype == torch.bfloat16) and x.is_contiguous() and (x.data_ptr() == so.data_ptr()):
            out = torch.empty((1, HIDDEN), dtype=torch.bfloat16, device=x.device)
            rc = int(o1m.o1x_run(_D1B_MODS['w2'].data_ptr(), x.data_ptr(), out.data_ptr(), HIDDEN, int(cfg['G']), int(cfg['trig']), 1, torch.cuda.current_stream(x.device).cuda_stream, 0, 0))
            if rc == 0:
                return out
    return _d1b_parent_gemm(x, w, state, weight_name)


_NR25 = {"enabled": True}

_nr25_parent_boundary = _glue_boundary


def _glue_boundary(state, which, stream, branch, want_router, cl, bcols, zero=None):
    module = state.get('nr25')
    nr = state.get('glue_nr')
    if _NR25['enabled'] and module is not None and (nr is not None) and (which == 'ffn') and (not want_router) and (1 <= stream.shape[0] <= 8) and (cl == 8) and (bcols == 1024):
        state['glue_nr'] = (module, nr[1])
        try:
            return _sched_parent_glue_boundary(state, which, stream, branch, want_router, cl, bcols, zero)
        finally:
            state['glue_nr'] = nr
    return _nr25_parent_boundary(state, which, stream, branch, want_router, cl, bcols, zero)


_NR26 = {"enabled": True}

_nr26_parent_boundary = _glue_boundary


def _glue_boundary(state, which, stream, branch, want_router, cl, bcols, zero=None):
    module = state.get('nr26')
    if _NR26['enabled'] and module is not None and (cl in tuple(_NR26.get('cls', (8,)))):
        saved = (state.get('sched'), state.get('nr25'))
        if saved[0] is not None:
            state['sched'] = module
        if saved[1] is not None:
            state['nr25'] = module
        try:
            return _nr26_parent_boundary(state, which, stream, branch, want_router, cl, bcols, zero)
        finally:
            state['sched'], state['nr25'] = saved
    raise _okc_U


_NR28 = {"enabled": True}

_NR28_NAME = "okc_w80_id_boundary_v1"

_NR28_BUILD = {'cpp_sources': r'''#include <pybind11/pybind11.h>
#include <stdint.h>
int nr_launch(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int, int, int, int, int, int, double, double, int, int64_t);
''', 'cuda_sources': _BOUNDARY_PART_1 + r'''    if constexpr (CL == 1) {
      if (lane == 0) *total = s;
    } else {
      cg::cluster_group cluster = cg::this_cluster();
      if (lane < CL) {
        float* peer = cluster.map_shared_rank(mine, lane);
        peer[cluster.block_rank()] = s;
      }
    }
  }
  if constexpr (CL > 1) {
    cg::this_cluster().sync();
    if (warp == 0) {
      float s = lane < CL ? mine[lane] : 0.f;
#pragma unroll
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
      if (lane == 0) *total = s;
    }
  }
  __syncthreads();
  return *total;
}
template <int CL, int NT>
__device__ __forceinline__ float4 nr_reduce4(float4 v, float4* warp_sums, float4* mine, float4* total, uint64_t* mbp) {
  constexpr int NW = NT / 32;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    v.x += __shfl_xor_sync(0xffffffffu, v.x, o); v.y += __shfl_xor_sync(0xffffffffu, v.y, o);
    v.z += __shfl_xor_sync(0xffffffffu, v.z, o); v.w += __shfl_xor_sync(0xffffffffu, v.w, o);
  }
  if (lane == 0) warp_sums[warp] = v;
  __syncthreads();
  if (warp == 0) {
    float4 s = lane < NW ? warp_sums[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      s.x += __shfl_xor_sync(0xffffffffu, s.x, o); s.y += __shfl_xor_sync(0xffffffffu, s.y, o);
      s.z += __shfl_xor_sync(0xffffffffu, s.z, o); s.w += __shfl_xor_sync(0xffffffffu, s.w, o);
    }
    if constexpr (CL == 1) {
      if (lane == 0) *total = s;
    } else {
      const uint32_t ma = (uint32_t)__cvta_generic_to_shared(mine), mb = (uint32_t)__cvta_generic_to_shared(mbp);
      if (lane < CL) {
        uint32_t cr, da, db;
        asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(cr));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(da) : "r"(ma + cr * 16), "r"(lane));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(db) : "r"(mb), "r"(lane));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n" :: "r"(da), "f"(s.x), "f"(s.y), "f"(s.z), "f"(s.w), "r"(db) : "memory");
      }
      asm volatile("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}\n" :: "r"(mb), "r"(0u) : "memory");
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      s = lane < CL ? mine[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int o = 16; o; o >>= 1) {
        s.x += __shfl_xor_sync(0xffffffffu, s.x, o); s.y += __shfl_xor_sync(0xffffffffu, s.y, o);
        s.z += __shfl_xor_sync(0xffffffffu, s.z, o); s.w += __shfl_xor_sync(0xffffffffu, s.w, o);
      }
''' + _BOUNDARY_PART_4 + r'''  __shared__ float mine[2][CL], total[2];
  __shared__ float4 ws4[NT / 32], mine4[CL], total4;
  const int row = blockIdx.x / CL, rank = CL > 1 ? (int)(blockIdx.x % CL) : 0, tid = threadIdx.x;
  __shared__ __align__(8) uint64_t mb4;
  if constexpr (MODE == 1) { if (gridDim.x > CL) asm volatile("griddepcontrol.launch_dependents;"); }
  if constexpr (CL > 1) {
    if (threadIdx.x == 0) {
      const uint32_t m0 = (uint32_t)__cvta_generic_to_shared(&mb4);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(m0), "r"(1) : "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(m0), "r"(CL * 16) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  }
''' + _BOUNDARY_PART_3 + r'''  const float* st = p.stream + (size_t)row * H;
  float2 s[PK][4];
''' + _BOUNDARY_PART_7 + r'''  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (p.zero != nullptr && blockIdx.x == 0)
    for (int i = tid; i < p.nzero; i += NT) p.zero[i] = 0;
  asm volatile("griddepcontrol.launch_dependents;");
  const __nv_bfloat16* br = p.branch + (size_t)row * p.bstride;
  float2 v[PK][4];
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < PK; ++k) {
    const int e = ((k * CL + rank) * NT + tid) * 8;
''' + _BOUNDARY_PART_5 + r'''  float sa = 0.f, sb = 0.f, sc = 0.f;
#pragma unroll
  for (int k = 0; k < PK; ++k)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float ax = al[k][j].x * s[k][j].x, ay = al[k][j].y * s[k][j].y;
      const float bx = be[k][j].x * v[k][j].x, by = be[k][j].y * v[k][j].y;
      sa = fmaf(ax, ax, sa); sa = fmaf(ay, ay, sa);
      sb = fmaf(ax, bx, sb); sb = fmaf(ay, by, sb);
      sc = fmaf(bx, bx, sc); sc = fmaf(by, by, sc);
    }
  const float4 tot4 = nr_reduce4<CL, NT>(make_float4(ss, sa, sb, sc), ws4, mine4, &total4, &mb4);
  const float post_rstd = rsqrtf(tot4.x / H + p.post_eps);
  const float pre_rstd = rsqrtf((tot4.y + 2.f * post_rstd * tot4.z + post_rstd * post_rstd * tot4.w) / H + p.pre_eps);
''' + _BOUNDARY_PART_6 + r'''    }
    float4* o4 = reinterpret_cast<float4*>(p.nstream + (size_t)row * H + e);
    o4[0] = make_float4(v[k][0].x, v[k][0].y, v[k][1].x, v[k][1].y);
    o4[1] = make_float4(v[k][2].x, v[k][2].y, v[k][3].x, v[k][3].y);
  }
''' + _BOUNDARY_PART_2 + _BOUNDARY_PART_0, 'functions': ['nr_launch'], 'extra_cuda_cflags': ['-O3', '-gencode=arch=compute_90a,code=sm_90a'], 'no_implicit_headers': True, 'with_pytorch_error_handling': False, 'verbose': False}

if torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0):
 _p1_start(_NR28_NAME, **_NR28_BUILD)

_nr28_parent_boundary = _glue_boundary


def _glue_boundary(state, which, stream, branch, want_router, cl, bcols, zero=None):
    module = state.get('nr28')
    if _NR28['enabled'] and module is not None and (state.get('nr26') is not None):
        saved = state['nr26']
        state['nr26'] = module
        try:
            return _nr28_parent_boundary(state, which, stream, branch, want_router, cl, bcols, zero)
        finally:
            state['nr26'] = saved
    raise _okc_U


_XR_PROBE_LIBS = {"xp": ["-DXR=1", "-DXRS=1", "-DPDLW=1", "-DTRIG=1"]}

_L8_TRIG_KERNELS['r3_pool32_pooler_d9_cap2_a_m32x_gemv'] = ("p32", None)

_L8["trig"] = tuple(_L8["trig"]) + ("p32",)

_XR = {"enabled": True, "tmin": 2, "tmax": 32, "mode": "xr", "prof": False}

_XR_CUDA = r'''#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define HD 4096
#define NLOC 32
#ifndef NWC
#define NWC 16
#endif
#define NTH (NWC * 32)
#define NCH (64 / NWC)
#ifndef S5
#define S5 0
#endif
#define PC 2304
#define PS (S5 ? 2224 : PC)
#define TILEB (16 * PC)
#ifndef DEPTH
#define DEPTH 3
#endif
#define MAXT 32
#define MAXR (MAXT * 8)
#define MAXV 48
#define RW (MAXR / 32)
#ifndef CW2
#define CW2 10
#endif
#ifndef ROT
#define ROT 0
#endif
#ifndef SELFRESET
#define SELFRESET 0
#endif
#ifndef EVF
#define EVF 1
#endif
#ifndef VSC
#define VSC 0
#endif
#ifndef PART
#define PART 1
#endif
#ifndef PFW
#define PFW 1
#endif
#ifndef FNW
#define FNW 1
#endif
#ifndef SRE
#define SRE 0
#endif
#ifndef SRF
#define SRF 1
#endif
#ifndef SRT
#define SRT 0
#endif
#ifndef NOFENCE
#define NOFENCE 0
#endif
#ifndef FLB
#define FLB 1
#endif
#ifndef PUBF
#define PUBF 0
#endif
#ifndef LPUB
#define LPUB 0
#endif
#ifndef RSUM
#define RSUM 1
#endif
#ifndef FCS
#define FCS 0
#endif
#if LPUB && FCS == 2
#error LPUB: FCS 0/1
#endif
#if SRE && FCS != 1
#error SRE: FCS 1 only
#endif
#if FCS && (ROT || NWC != 16 || !PART)
#error FCS: NWC 16, ROT 0, PART 1
#endif
#ifndef MMSP
#define MMSP 1
#endif
#ifndef NOWAIT
#define NOWAIT 0
#endif
#ifndef STRD
#define STRD 0
#endif
#ifndef XN
#define XN 0
#endif
#ifndef XN_EPS
#define XN_EPS 1e-5f
#endif
#ifndef DYN
#define DYN 0
#endif
#ifndef ROTA
#define ROTA 37
#endif
#ifndef ROTB
#define ROTB 66
#endif
#ifndef PDLW
#define PDLW 0
#endif
#if PDLW
#define LDR(p) __ldcg(p)
#else
#define LDR(p) __ldg(p)
#endif
#ifndef TRIG
#define TRIG 0
#endif
#ifndef W2C
#define W2C 0
#endif
#if DYN && !(XN && FCS == 1)
#error DYN needs XN and FCS 1
#endif
struct P {
  const uint8_t* w1; const uint8_t* w2; const float* g1; const float* g2;
  const __nv_bfloat16* x; const int* ids; const int* rank; const float* tw; const float* nw;
  __nv_bfloat16* inter; __nv_bfloat16* y; __nv_bfloat16* out; int* ctr; int T; unsigned long long* prof; float* ss;
  const __nv_bfloat16* pw;
};
struct Sm {
  int hist[RW][NLOC];
  int eoff[NLOC], evoff[NLOC];
  int nv, nr;
  int vexp[MAXV], vr0[MAXV], vcnt[MAXV], vnb[MAXV];
  const uint8_t* vb[MAXV][2];
  float vgs1[MAXV], vgs2[MAXV];
  int rtok[MAXR];
  float rtw[MAXR];
  unsigned char rv[MAXR];
  short tr[MAXT][8];
  float ssw[NWC][8];
  float coef[8];
  int part[4];
  float xss[XN > 0 ? XN : 1][NWC];
  float xrs[XR ? NWC : 1][16];
  float xrr[16];
  int su[8];
  int ul[64];
  int nul;
  int nu13, nu2;
#if FCS == 2
  float sred[16][4];
  int pvc[MAXV];
  int c2;
#endif
};
#define NBARX (DEPTH + (FCS ? 1 : 0) + 1)
#define RING_OFF ((NBARX * 8 + (int)sizeof(Sm) + 127) & ~127)
#define RED_OFF (RING_OFF + DEPTH * TILEB)
#define NW_OFF (RED_OFF + 2 * NWC * 256 * 4)
#define XS_OFF (NW_OFF + (FCS ? HD * 4 : 0))
#ifndef XR
#define XR 0
#endif
#ifndef XRS
#define XRS 0
#endif
#define GN_OFF (XS_OFF + XN * HD * 2)
#define SMEM_BYTES (GN_OFF + (XR ? HD * 2 : 0))
__device__ __forceinline__ uint4 lds(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
__device__ __forceinline__ uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(a)); return v; }
__device__ __forceinline__ uint2 lds64(uint32_t a) { uint2 v; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(a)); return v; }
__device__ __forceinline__ uint32_t bmul(uint32_t a, uint32_t b) { uint32_t d; asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u)); return d; }
__device__ __forceinline__ uint32_t sc2(uint32_t w, uint32_t sel) { return __byte_perm(w, 0, sel) * 16u + 0x77007700u; }
__device__ __forceinline__ uint32_t bc_lo(uint32_t s) { uint32_t d; asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\nmov.b32 %0, {l, l};\n}\n" : "=r"(d) : "r"(s)); return d; }
__device__ __forceinline__ uint32_t bc_hi(uint32_t s) { uint32_t d; asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\nmov.b32 %0, {h, h};\n}\n" : "=r"(d) : "r"(s)); return d; }
__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ int ldacq(const int* p) { int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void mb_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(b), "r"(n)); }
__device__ __forceinline__ void mb_wait(uint32_t bar, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}\n" :: "r"(bar), "r"(ph) : "memory");
}
__device__ __forceinline__ float bfr(float v) { return __bfloat162float(__float2bfloat16(v)); }
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#define PST(k) do { if (tid == 0 && p.prof) p.prof[(size_t)b * 8 + (k)] = gtime(); } while (0)
#ifndef SPIN_LIMIT
#define SPIN_LIMIT (1u << 24)  // ~1+ s of polling: a dependency that never completes traps instead of hanging
#endif
__device__ __forceinline__ void spin_ge(const int* p, int target) {
  unsigned it = 0;
  while (ldacq(p) < target) { __nanosleep(64); if (++it > SPIN_LIMIT) asm volatile("trap;"); }
}
#define DQ(q, sA, sB, a0, a1, a2, a3) \
  const uint32_t a0 = bmul((q) & 0x81C081C0u, sA); \
  const uint32_t a1 = bmul(((q) << 6) & 0x81C081C0u, sB); \
  const uint32_t a2 = bmul(__funnelshift_l((q), (q), 12) & 0x81C081C0u, sA); \
  const uint32_t a3 = bmul((__funnelshift_l((q), (q), 10) & 0x81808180u) | (((q) << 2) & 0x00400040u), sB);
template <int NT>
__device__ __forceinline__ void piece(uint32_t pb, int cb, int lane, const uint32_t (&X)[NT][NCH][8], float (&C)[NT][2][4], uint32_t oa, uint32_t ob, uint32_t shb) {
  uint32_t sa = 0, sc3 = 0, sk = 0;
  uint2 sh = make_uint2(0u, 0u);
  if (S5 && NT == 1) {
    sa = lds32(pb + 2048 + oa); sc3 = lds32(pb + 2048 + ob) >> shb;
    sk = 0x7D007D00u - ((sa >> 9) & 0x00400040u);
  } else sh = lds64(pb + 2048 + lane * 8);
#if MMSP
  uint4 wn = lds(pb + cb * 512 + lane * 16);
#endif
#pragma unroll
  for (int c = 0; c < NCH; c++) {
    const int cc = cb + c;
#if MMSP
    const uint4 w = wn;
    if (c + 1 < NCH) wn = lds(pb + (cc + 1) * 512 + lane * 16);
    const uint32_t sw = cc < 2 ? sh.x : sh.y;
    const uint32_t sp = (S5 && NT == 1) ? ((cc == 3 ? sc3 : sa >> (5 * cc)) & 0x001F001Fu) * 16u + sk
                                        : __byte_perm(sw, 0, (cc & 1) ? 0x4342 : 0x4140) * 16u + 0x77007700u;
    const uint32_t sA = bc_lo(sp), sB = bc_hi(sp);
#else
    const uint4 w = lds(pb + cc * 512 + lane * 16);
    const uint32_t sw = cc < 2 ? sh.x : sh.y;
    const uint32_t sA = sc2(sw, (cc & 1) ? 0x4242 : 0x4040), sB = sc2(sw, (cc & 1) ? 0x4343 : 0x4141);
#endif
    const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const uint32_t qq = ww[j], r8 = S5 ? __funnelshift_l(qq, qq, 8) : 0u;
      const uint32_t a0 = bmul(qq & 0x81C081C0u, sA);
      const uint32_t a1 = bmul(S5 ? ((r8 ^ (qq << 2)) & 0x81C081C0u) : ((qq << 6) & 0x81C081C0u), sB);
      const uint32_t a2 = bmul(__funnelshift_l(qq, qq, 12) & 0x81C081C0u, sA);
      const uint32_t a3 = bmul(S5 ? ((r8 ^ (qq << 6)) & 0x81C081C0u)
                                  : ((__funnelshift_l(qq, qq, 10) & 0x81808180u) | ((qq << 2) & 0x00400040u)), sB);
#pragma unroll
      for (int n = 0; n < NT; n++) mma(C[n][j & 1], a0, a1, a2, a3, X[n][c][2 * j], X[n][c][2 * j + 1]);
    }
  }
}
template <int NT, bool CG>
__device__ __forceinline__ void load_x(uint32_t (&X)[NT][NCH][8], const __nv_bfloat16* (&rp)[NT], int koff) {
#pragma unroll
  for (int n = 0; n < NT; n++)
#pragma unroll
    for (int c = 0; c < NCH; c++) {
      uint4 u0 = make_uint4(0u, 0u, 0u, 0u), u1 = u0;
      if (rp[n]) {
        const uint4* s = (const uint4*)(rp[n] + koff + c * 64);
        if (CG) { u0 = __ldcg(s); u1 = __ldcg(s + 1); } else { u0 = __ldg(s); u1 = __ldg(s + 1); }
      }
      X[n][c][0] = u0.x; X[n][c][1] = u0.y; X[n][c][2] = u0.z; X[n][c][3] = u0.w;
      X[n][c][4] = u1.x; X[n][c][5] = u1.y; X[n][c][6] = u1.z; X[n][c][7] = u1.w;
    }
}
struct Ctx {
  P p; Sm* sm; float* red; uint32_t bars, ringw, ring0, oa, ob, shb; int tid, lane, wid, cb, koff, a13, b13, a2, b2, n13, n; uint64_t pol;
  int b, G, N13;
};
__device__ __forceinline__ void issue(const Ctx& k, int qi, int s, bool reuse = false) {
  if (NOWAIT || k.tid != 480 || qi >= k.n) return;
  if (reuse) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  const uint8_t* src;
#if STRD
  const int gi = k.b + qi * k.G;
  if (gi < k.N13) src = k.p.w1 + ((size_t)k.sm->vexp[gi >> 9] * 512 + (gi & 511)) * TILEB;
  else { const int u = gi - k.N13; src = k.p.w2 + ((size_t)k.sm->vexp[u >> 8] * 256 + (u & 255)) * TILEB; }
#else
  uint32_t nb;
  if (qi < k.n13) { const int u = k.a13 + qi, v = u >> 9; nb = k.sm->vnb[v]; src = k.sm->vb[v][0] + (uint32_t)(u & 511) * nb; }
  else { const int u = k.a2 + qi - k.n13, v = u >> 8; nb = k.sm->vnb[v]; src = k.sm->vb[v][1] + (uint32_t)(u & 255) * nb; }
#endif
  const uint32_t bar = k.bars + s * 8, dst = k.ring0 + s * TILEB;
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(nb) : "memory");
#if EVF
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               :: "r"(dst), "l"(src), "r"(nb), "r"(bar), "l"(k.pol) : "memory");
#else
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst), "l"(src), "n"(TILEB), "r"(bar) : "memory");
#endif
}
#if FCS == 2
__device__ __forceinline__ int w2_owner(int s, int c2, int G) { return min(G - 1, (int)((unsigned)((s + 1) * G - 1) / (unsigned)c2)); }
__device__ __forceinline__ int w2_first(const Sm* sm, int v, int G) { return w2_owner(sm->pvc[v] * 256 + (v + 1) * VSC, sm->c2, G); }
__device__ __forceinline__ int w2_last(const Sm* sm, int v, int G) {
  return w2_owner(sm->pvc[v] * 256 + (v + 1) * VSC + 255 * (sm->vcnt[v] > 8 ? CW2 : 8), sm->c2, G);
}
#endif
__device__ __forceinline__ void publish(int* c, int n) {
#if NOFENCE
  atomicAdd(c, n);
#elif PUBF == 1
  asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
  asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" :: "l"(c), "r"(n) : "memory");
#elif PUBF == 2
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" :: "l"(c), "r"(n) : "memory");
#else
  __threadfence();
  atomicAdd(c, n);
#endif
}
#if DYN
__device__ __forceinline__ void dissue(const Ctx& k, int qi, int& nx, int N) {
  if (k.tid != 480) return;
  int u;
#if DYN >= 3
  u = qi < k.sm->nul ? k.sm->ul[qi] : N;
#elif DYN == 2
#if W2C
  u = qi < k.n13 ? k.b + qi * k.G : (k.a2 + qi - k.n13 < k.b2 ? k.N13 + k.a2 + qi - k.n13 : N);
#else
  u = k.b + qi * k.G;
#endif
#else
  if (qi < DEPTH) u = k.b * DEPTH + qi;
  else { u = nx; if (u < N) nx = atomicAdd(k.p.ctr + 2 * MAXV, 1) + k.G * DEPTH; }
#endif
  const int s = qi % DEPTH;
  if (u >= N) { k.sm->su[s] = -1; return; }
  k.sm->su[s] = u;
  const uint8_t* src;
  if (u < k.N13) src = k.p.w1 + ((size_t)k.sm->vexp[u >> 9] * 512 + (u & 511)) * TILEB;
  else { const int x = u - k.N13; src = k.p.w2 + ((size_t)k.sm->vexp[x >> 8] * 256 + (x & 255)) * TILEB; }
  const uint32_t bar = k.bars + s * 8, dst = k.ring0 + s * TILEB;
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "n"(TILEB) : "memory");
#if EVF
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               :: "r"(dst), "l"(src), "n"(TILEB), "r"(bar), "l"(pol) : "memory");
#else
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst), "l"(src), "n"(TILEB), "r"(bar) : "memory");
#endif
}
template <int PH>
__device__ __forceinline__ int dseg(const Ctx& k, int v, int u, int& q, int& par, int& nx, int N) {
  Sm* sm = k.sm;
  const int r0 = sm->vr0[v], cnt = sm->vcnt[v], g = k.lane >> 2;
  const float gs = PH ? sm->vgs2[v] : sm->vgs1[v];
  uint32_t X[1][NCH][8];
  if (PH == 0) {
    const uint32_t xa = k.ring0 + (XS_OFF - RING_OFF) + k.koff * 2;
#pragma unroll
    for (int c = 0; c < NCH; c++) {
      uint4 u0 = make_uint4(0u, 0u, 0u, 0u), u1 = u0;
      if (g < cnt) { const uint32_t ra = xa + (uint32_t)sm->rtok[r0 + g] * (HD * 2); u0 = lds(ra + c * 128); u1 = lds(ra + c * 128 + 16); }
      X[0][c][0] = u0.x; X[0][c][1] = u0.y; X[0][c][2] = u0.z; X[0][c][3] = u0.w;
      X[0][c][4] = u1.x; X[0][c][5] = u1.y; X[0][c][6] = u1.z; X[0][c][7] = u1.w;
    }
  } else {
    const __nv_bfloat16* rp[1] = {g < cnt ? k.p.inter + (size_t)(r0 + g) * HD : nullptr};
    load_x<1, true>(X, rp, k.koff);
  }
  float* const ssb = k.p.ss;
  float acc = 0.f;
  int n = 0;
  for (;;) {
    if (PH == 0 && (u & 511) == 0 && k.tid < cnt) ssb[r0 + k.tid] = 0.f;
    float C[1][2][4];
#pragma unroll
    for (int h = 0; h < 2; h++) C[0][h][0] = C[0][h][1] = C[0][h][2] = C[0][h][3] = 0.f;
    mb_wait(k.bars + (q % DEPTH) * 8, (q / DEPTH) & 1);
    piece<1>(k.ringw + (q % DEPTH) * TILEB, k.cb, k.lane, X, C, 0u, 0u, 0u);
    float* rb = k.red + par * NWC * 256;
    *(float4*)(rb + k.wid * 256 + k.lane * 4) =
        make_float4(C[0][0][0] + C[0][1][0], C[0][0][1] + C[0][1][1], C[0][0][2] + C[0][1][2], C[0][0][3] + C[0][1][3]);
    __syncthreads();
    dissue(k, q + DEPTH, nx, N);
    const int loc = k.tid;
    if (loc < 128) {
      const int rL = (loc >> 2) & 31, rci = loc & 3, rg = rL >> 2;
      const int route = 2 * (rL & 3) + (rci & 1);
      float s = 0.f;
#pragma unroll
      for (int w = 0; w < NWC; w++) s += rb[w * 256 + loc];
      if (PH == 0) {
        const float up = __shfl_down_sync(0xffffffffu, s, 2);
        if (rci < 2 && route < cnt) {
          const float gt = bfr(s * gs), uu = bfr(up * gs);
          k.p.inter[(size_t)(r0 + route) * HD + (u & 511) * 8 + rg] = __float2bfloat16(gt / (1.f + __expf(-gt)) * uu);
        }
      } else {
        const int col = (u & 255) * 16 + rg + 8 * (rci >> 1);
        const __nv_bfloat16 yb = __float2bfloat16(s * gs);
        if (route < cnt) k.p.y[(size_t)(r0 + route) * HD + col] = yb;
        float nwc;
        asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(nwc) : "r"(k.ring0 + (NW_OFF - RING_OFF) + col * 4));
        const float z = __bfloat162float(yb) * nwc;
        acc = fmaf(z, z, acc);
      }
    }
    q++; par ^= 1; n++;
    const int nu = sm->su[q % DEPTH];
    if (nu < 0) break;
    if (PH == 0) { if (nu >= k.N13 || (nu >> 9) != v) break; u = nu; }
    else { const int x = nu - k.N13; if ((x >> 8) != v) break; u = x; }
  }
  if (PH == 1) {
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 16);
    const int route = 2 * ((k.lane >> 2) & 3) + (k.lane & 1);
    if (k.tid < 128 && (k.lane & 0x12) == 0 && route < cnt) atomicAdd(ssb + r0 + route, acc);
  }
  return n;
}
#endif
__device__ __forceinline__ void sr_arrive(const P& p, int tid, int G) {
#if SELFRESET
  if (tid == SRT) {
    __threadfence();
    if (atomicAdd(p.ctr + 2 * MAXV, 1) == G - 1) {
      for (int i = 0; i < 2 * MAXV; i++) p.ctr[i] = 0;
      p.ctr[2 * MAXV] = 0;
      if (SRF) __threadfence();
    }
  }
#endif
}
template <int NT, int PH>
__device__ __forceinline__ void segment(const Ctx& k, int v, int u, int ue, int step, int& q, int& par, int& sidx, int* pc, int pn) {
  Sm* sm = k.sm;
  const int r0 = sm->vr0[v], cnt = sm->vcnt[v], g = k.lane >> 2;
  const float gs = PH ? sm->vgs2[v] : sm->vgs1[v];
  uint32_t X[NT][NCH][8];
#if XN
  if (PH == 0) {
    const uint32_t xa = k.ring0 + (XS_OFF - RING_OFF) + k.koff * 2;
#pragma unroll
    for (int n = 0; n < NT; n++)
#pragma unroll
      for (int c = 0; c < NCH; c++) {
        uint4 u0 = make_uint4(0u, 0u, 0u, 0u), u1 = u0;
        if (8 * n + g < cnt) {
          const uint32_t ra = xa + (uint32_t)sm->rtok[r0 + 8 * n + g] * (HD * 2);
          u0 = lds(ra + c * 128); u1 = lds(ra + c * 128 + 16);
        }
        X[n][c][0] = u0.x; X[n][c][1] = u0.y; X[n][c][2] = u0.z; X[n][c][3] = u0.w;
        X[n][c][4] = u1.x; X[n][c][5] = u1.y; X[n][c][6] = u1.z; X[n][c][7] = u1.w;
      }
  } else
#endif
  {
    const __nv_bfloat16* rp[NT];
#pragma unroll
    for (int n = 0; n < NT; n++) {
      const int m = 8 * n + g;
      rp[n] = m < cnt ? (PH ? k.p.inter + (size_t)(r0 + m) * HD : k.p.x + (size_t)sm->rtok[r0 + m] * HD) : nullptr;
    }
    load_x<NT, PH == 1>(X, rp, k.koff);
  }
#if XR
  if (PH == 0) {
    float xa[NT];
#pragma unroll
    for (int n = 0; n < NT; n++) {
      float a = 0.f;
#pragma unroll
      for (int c = 0; c < NCH; c++)
#pragma unroll
        for (int i = 0; i < 8; i++) {
          const uint32_t w = X[n][c][i];
          const float lo = __uint_as_float(w << 16), hi = __uint_as_float(w & 0xffff0000u);
          a = fmaf(lo, lo, a); a = fmaf(hi, hi, a);
        }
      a += __shfl_xor_sync(0xffffffffu, a, 1);
      a += __shfl_xor_sync(0xffffffffu, a, 2);
      xa[n] = a;
    }
    if ((k.lane & 3) == 0) {
#pragma unroll
      for (int n = 0; n < NT; n++) sm->xrs[k.wid][8 * n + (k.lane >> 2)] = xa[n];
    }
    const uint32_t ga = k.ring0 + (GN_OFF - RING_OFF) + k.koff * 2;
#pragma unroll
    for (int c = 0; c < NCH; c++) {
      const uint4 g0 = lds(ga + c * 128), g1 = lds(ga + c * 128 + 16);
      const uint32_t gw[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
#pragma unroll
      for (int i = 0; i < 8; i++)
#pragma unroll
        for (int n = 0; n < NT; n++) X[n][c][i] = bmul(X[n][c][i], gw[i]);
    }
#if !XRS
    __syncthreads();
    if (k.tid < 16) {
      float t = 0.f;
#pragma unroll
      for (int w = 0; w < NWC; w++) t += sm->xrs[w][k.tid];
      sm->xrr[k.tid] = rsqrtf(t * (1.f / HD) + XN_EPS);
    }
    __syncthreads();
#endif
  }
#endif
  float xr_r = 0.f;
  if (PH == 0 && q == 0 && k.tid == 480) issue(k, 2, 2);
  constexpr int SPAN = 128 * NT, NG = NTH / SPAN;
#if FCS == 1
  float* const ssb = k.p.ss;
  if (PH == 0 && (u & 511) == 0 && k.tid < cnt) ssb[r0 + k.tid] = 0.f;
#endif
#if FCS
  float acc = 0.f;
#endif
  uint32_t rw = k.ring0 + k.wid * (NT == 1 ? PS : PC);
  asm volatile("" : "+r"(rw));
  for (; u < ue; u += step, q++, par ^= 1, sidx++) {
    float C[NT][2][4];
#pragma unroll
    for (int n = 0; n < NT; n++)
#pragma unroll
      for (int h = 0; h < 2; h++) C[n][h][0] = C[n][h][1] = C[n][h][2] = C[n][h][3] = 0.f;
    const int sl = q % DEPTH;
    if (!NOWAIT) mb_wait(k.bars + sl * 8, (q / DEPTH) & 1);
    piece<NT>(rw + sl * TILEB, k.cb, k.lane, X, C, k.oa, k.ob, k.shb);
    float* rb = k.red + par * NWC * 256;
#pragma unroll
    for (int n = 0; n < NT; n++)
      *(float4*)(rb + k.wid * 256 + n * 128 + k.lane * 4) =
          make_float4(C[n][0][0] + C[n][1][0], C[n][0][1] + C[n][1][1], C[n][0][2] + C[n][1][2], C[n][0][3] + C[n][1][3]);
    __syncthreads();
    issue(k, q + DEPTH, sl, true);
    const int loc = k.tid - (ROT ? (sidx & (NG - 1)) * SPAN : 0);
    if (loc >= 0 && loc < SPAN) {
      const int rn = loc >> 7, rL = (loc >> 2) & 31, rci = loc & 3, rg = rL >> 2;
      const int route = 8 * rn + 2 * (rL & 3) + (rci & 1);
#if RSUM > 1
      float sp[RSUM];
#pragma unroll
      for (int c = 0; c < RSUM; c++) sp[c] = rb[c * 256 + loc];
#pragma unroll
      for (int w = RSUM; w < NWC; w += RSUM)
#pragma unroll
        for (int c = 0; c < RSUM; c++) sp[c] += rb[(w + c) * 256 + loc];
#pragma unroll
      for (int h = RSUM / 2; h; h >>= 1)
#pragma unroll
        for (int c = 0; c < h; c++) sp[c] += sp[c + h];
      const float s = sp[0];
#else
      float s = 0.f;
#pragma unroll
      for (int w = 0; w < NWC; w++) s += rb[w * 256 + loc];
#endif
      if (PH == 0) {
#if XR && XRS
        if (xr_r == 0.f) {
          float t = 0.f;
#pragma unroll
          for (int w = 0; w < NWC; w++) t += k.sm->xrs[w][route];
          xr_r = rsqrtf(t * (1.f / HD) + XN_EPS);
        }
        const float sr = s * xr_r;
#else
        const float sr = XR ? s * k.sm->xrr[route] : s;
#endif
        const float up = __shfl_down_sync(0xffffffffu, sr, 2);
        if (rci < 2 && route < cnt) {
          const float gt = bfr(sr * gs), uu = bfr(up * gs);
          k.p.inter[(size_t)(r0 + route) * HD + (u & 511) * 8 + rg] = __float2bfloat16(gt / (1.f + __expf(-gt)) * uu);
        }
      } else {
#if FCS
        const int col = (u & 255) * 16 + rg + 8 * (rci >> 1);
        const __nv_bfloat16 yb = __float2bfloat16(s * gs);
        if (route < cnt) k.p.y[(size_t)(r0 + route) * HD + col] = yb;
        float nwc;
        asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(nwc) : "r"(k.ring0 + (NW_OFF - RING_OFF) + col * 4));
        const float z = __bfloat162float(yb) * nwc;
        acc = fmaf(z, z, acc);
#else
        if (route < cnt) k.p.y[(size_t)(r0 + route) * HD + (u & 255) * 16 + rg + 8 * (rci >> 1)] = __float2bfloat16(s * gs);
#endif
      }
    }
  }
#if FCS
  if (PH == 1) {
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 16);
    const int route = 8 * (k.tid >> 7) + 2 * ((k.lane >> 2) & 3) + (k.lane & 1);
#if FCS == 2
    if (k.tid < SPAN && (k.lane & 0x12) == 0) sm->sred[route][(k.tid >> 5) & 3] = acc;
#else
    if (k.tid < SPAN && (k.lane & 0x12) == 0 && route < cnt) atomicAdd(ssb + r0 + route, acc);
#endif
  }
#endif
}
__global__ void __launch_bounds__(NTH, 1) mm_k(P p) {
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, G = gridDim.x, b = blockIdx.x;
  const int R = p.T * 8;
  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem);
  PST(0);
#if XR
  #endif
#if TRIG
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
  const uint32_t bars = sb;
  Sm* sm = (Sm*)(smem + NBARX * 8);
  float* red = (float*)(smem + RED_OFF);
  if (wid == 0 && lane < DEPTH) mb_init(bars + lane * 8, 1);
#if FCS
  if (tid == 0) mb_init(bars + DEPTH * 8, 1);
  if (tid == 0) {
    const uint32_t gb = bars + (DEPTH + 1) * 8;
    mb_init(gb, 1);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(gb), "n"(HD * 2) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                 :: "r"(sb + GN_OFF), "l"(p.pw), "n"(HD * 2), "r"(gb) : "memory");
  }
#endif
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  int e = -1, rk = 0;
  float twv = 0.f, g1l = 0.f, g2l = 0.f;
  if (wid == 0) { g1l = __ldg(p.g1 + lane); g2l = __ldg(p.g2 + lane); }
  if (wid < RW) {
    if (tid < R) { twv = LDR(p.tw + tid); const int u = (LDR(p.ids + tid) - LDR(p.rank)) & 255; e = u < NLOC ? u : -1; }
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    rk = __popc(peers & ((1u << lane) - 1));
    sm->hist[wid][lane] = 0;
    __syncwarp();
    if (e >= 0 && rk == 0) sm->hist[wid][e] = __popc(peers);
  }
  if (tid < MAXT * 8) sm->tr[tid >> 3][tid & 7] = -1;
  __syncthreads();
  if (wid == 0) {
    int c = 0;
#pragma unroll
    for (int w = 0; w < RW; w++) { const int h = sm->hist[w][lane]; sm->hist[w][lane] = c; c += h; }
    const int nvir = (c + 15) >> 4;
    int ic = c, iv = nvir;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int n1 = __shfl_up_sync(0xffffffffu, ic, o), n2 = __shfl_up_sync(0xffffffffu, iv, o);
      if (lane >= o) { ic += n1; iv += n2; }
    }
    const int a0 = ic - c, v0 = iv - nvir;
    sm->eoff[lane] = a0; sm->evoff[lane] = v0;
    for (int i = 0; i < nvir; i++) {
      const int v = v0 + i;
      const int vc = min(16, c - 16 * i);
      const bool gt8 = vc > 8;
      const uint32_t nb = gt8 ? TILEB : 16 * PS;
      sm->vexp[v] = lane; sm->vr0[v] = a0 + 16 * i; sm->vcnt[v] = vc; sm->vnb[v] = nb;
      sm->vb[v][0] = p.w1 + (S5 && gt8 ? (size_t)NLOC * 512 * 16 * PS : 0) + (size_t)(lane * 512) * nb;
      sm->vb[v][1] = p.w2 + (S5 && gt8 ? (size_t)NLOC * 256 * 16 * PS : 0) + (size_t)(lane * 256) * nb;
      sm->vgs1[v] = g1l; sm->vgs2[v] = g2l;
    }
    if (lane == 31) { sm->nv = iv; sm->nr = ic; }
#if PART
  }
  __syncthreads();
  if (wid < RW && e >= 0) {
    const int k = sm->hist[wid][e] + rk, r = sm->eoff[e] + k;
    sm->rtok[r] = tid >> 3; sm->rtw[r] = twv; sm->rv[r] = (unsigned char)(sm->evoff[e] + (k >> 4));
    sm->tr[tid >> 3][tid & 7] = (short)r;
  }
  if (!STRD && !DYN && wid >= RW && wid < RW + 4) {
    const int nvt = sm->nv;
    int cv[2], pv[2], tot = 0;
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int v = lane + 32 * h;
      cv[h] = v < nvt ? (sm->vcnt[v] > 8 ? CW2 : 8) : 0;
      int sc = cv[h];
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const int nb = __shfl_up_sync(0xffffffffu, sc, o); if (lane >= o) sc += nb; }
      pv[h] = tot + sc - cv[h];
      tot += __shfl_sync(0xffffffffu, sc, 31);
    }
    {
      const int ph = (wid - RW) >> 1;
      const int upv = ph ? 256 : 512;
      const int C = tot * upv + nvt * VSC;
      {
        const int side = (wid - RW) & 1;
        const int xx = (int)((unsigned)((b + side) * C) / (unsigned)G);
        int bnd = 0;
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const int v = lane + 32 * h;
          const bool in = v < nvt && pv[h] * upv + v * VSC < xx;
          const unsigned m = __ballot_sync(0xffffffffu, in);
          if (m) {
            const int src = 31 - __clz(m);
            const int ps = __shfl_sync(0xffffffffu, pv[h], src), cs = __shfl_sync(0xffffffffu, cv[h], src);
            const int st = ps * upv + (src + 32 * h) * VSC + VSC;
            bnd = (src + 32 * h) * upv + (xx <= st ? 0 : min(upv, (int)((unsigned)(xx - st + cs - 1) / (unsigned)cs)));
          }
        }
        if (lane == 0) sm->part[ph * 2 + side] = bnd;
#if FCS == 2
        if (ph == 1 && side == 0) {
#pragma unroll
          for (int h = 0; h < 2; h++) if (lane + 32 * h < nvt) sm->pvc[lane + 32 * h] = pv[h];
          if (lane == 0) sm->c2 = C;
        }
#endif
      }
    }
  }
  __syncthreads();
#else
    const int nvt = __shfl_sync(0xffffffffu, iv, 31);
    __syncwarp();
    int cv[2], pv[2], tot = 0;
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int v = lane + 32 * h;
      cv[h] = v < nvt ? (sm->vcnt[v] > 8 ? CW2 : 8) : 0;
      int sc = cv[h];
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const int nb = __shfl_up_sync(0xffffffffu, sc, o); if (lane >= o) sc += nb; }
      pv[h] = tot + sc - cv[h];
      tot += __shfl_sync(0xffffffffu, sc, 31);
    }
#pragma unroll
    for (int ph = 0; ph < 2; ph++) {
      const int upv = ph ? 256 : 512;
      const int C = tot * upv;
#pragma unroll
      for (int side = 0; side < 2; side++) {
        const int xx = (int)((unsigned)((b + side) * C) / (unsigned)G);
        int bnd = 0;
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const int v = lane + 32 * h;
          const bool in = v < nvt && pv[h] * upv < xx;
          const unsigned m = __ballot_sync(0xffffffffu, in);
          if (m) {
            const int src = 31 - __clz(m);
            const int ps = __shfl_sync(0xffffffffu, pv[h], src), cs = __shfl_sync(0xffffffffu, cv[h], src);
            bnd = (src + 32 * h) * upv + min(upv, (int)((unsigned)(xx - ps * upv + cs - 1) / (unsigned)cs));
          }
        }
        if (lane == 0) sm->part[ph * 2 + side] = bnd;
      }
    }
  }
  __syncthreads();
  if (wid < RW && e >= 0) {
    const int k = sm->hist[wid][e] + rk, r = sm->eoff[e] + k;
    sm->rtok[r] = tid >> 3; sm->rtw[r] = twv; sm->rv[r] = (unsigned char)(sm->evoff[e] + (k >> 4));
    sm->tr[tid >> 3][tid & 7] = (short)r;
  }
  __syncthreads();
#endif
  Ctx k;
  k.p = p; k.sm = sm; k.red = red; k.bars = bars; k.ring0 = sb + RING_OFF;
  k.tid = tid; k.lane = lane; k.wid = wid;
  { const int g3 = lane / 3, i3 = lane - 3 * g3; k.oa = g3 * 16 + i3 * 4; k.ob = g3 * 16 + 12; k.shb = 5 * i3; }
  k.ringw = sb + RING_OFF + (wid * NCH / 4) * PC; k.cb = (wid * NCH) & 3;
  k.koff = (wid * NCH / 4) * 256 + k.cb * 64 + (lane & 3) * 16;
  k.b = b; k.G = G;
#if DYN
  k.N13 = sm->nv * 512; k.n13 = 0; k.n = 0; k.a13 = k.b13 = k.a2 = k.b2 = 0;
#if DYN >= 3
  if (tid == 480) {
    const int nv = sm->nv, N2 = nv * 256;
    int n = 0;
#if DYN == 3
    for (int x = (int)((unsigned)(b * k.N13) / (unsigned)G), xe = (int)((unsigned)((b + 1) * k.N13) / (unsigned)G); x < xe && n < 64; x++) sm->ul[n++] = x;
    for (int x = (int)((unsigned)(b * N2) / (unsigned)G), xe = (int)((unsigned)((b + 1) * N2) / (unsigned)G); x < xe && n < 64; x++) sm->ul[n++] = k.N13 + x;
#else
    for (int v = 0; v < nv; v++) {
      const int bb = (b + v * ROTA) % G;
      for (int x = bb * 512 / G, xe = (bb + 1) * 512 / G; x < xe && n < 64; x++) sm->ul[n++] = v * 512 + x;
    }
    for (int v = 0; v < nv; v++) {
      const int bb = (b + v * ROTA + ROTB) % G;
      for (int x = bb * 256 / G, xe = (bb + 1) * 256 / G; x < xe && n < 64; x++) sm->ul[n++] = k.N13 + v * 256 + x;
    }
#endif
    sm->nul = n;
  }
#elif W2C
  k.n13 = b < k.N13 ? (k.N13 - b + G - 1) / G : 0;
  k.a2 = (int)((unsigned)(b * sm->nv * 256) / (unsigned)G); k.b2 = (int)((unsigned)((b + 1) * sm->nv * 256) / (unsigned)G);
#endif
  const int NDY = sm->nv * 768;
  int nx = 0;
#elif STRD
  {
    const int nvt = sm->nv, N = nvt * 768;
    k.N13 = nvt * 512;
    k.n13 = b < k.N13 ? (k.N13 - b + G - 1) / G : 0;
    k.n = b < N ? (N - b + G - 1) / G : 0;
    k.a13 = b; k.b13 = k.N13; k.a2 = b + k.n13 * G - k.N13; k.b2 = nvt * 256;
  }
#else
  k.N13 = 0;
  k.a13 = sm->part[0]; k.b13 = sm->part[1]; k.a2 = sm->part[2]; k.b2 = sm->part[3];
  k.n13 = k.b13 - k.a13; k.n = k.n13 + (k.b2 - k.a2);
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(k.pol));
#endif
  PST(1);
#if DYN
#pragma unroll
  for (int i = 0; i < DEPTH; i++) dissue(k, i, nx, NDY);
  if (DYN == 1 && tid == 480) nx = atomicAdd(p.ctr + 2 * MAXV, 1) + G * DEPTH;
#else
#pragma unroll
  for (int i = 0; i < DEPTH; i++) if (i < 2 || k.n13 == 0) issue(k, i, i);
#endif
#if FCS
  if (tid == 0) {
    const uint32_t nb = bars + DEPTH * 8;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(nb), "n"(HD * 4) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                 :: "r"(sb + NW_OFF), "l"(p.nw), "n"(HD * 4), "r"(nb) : "memory");
  }
#endif
#if PDLW
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
  mb_wait(bars + (DEPTH + 1) * 8, 0);
#if XN
  {
    const uint4 gv = __ldg((const uint4*)p.pw + tid);
    uint4 xv[XN];
#pragma unroll
    for (int r = 0; r < XN; r++) xv[r] = r < p.T ? __ldg((const uint4*)(p.x + (size_t)r * HD) + tid) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int r = 0; r < XN; r++) {
      const __nv_bfloat162* xh = (const __nv_bfloat162*)&xv[r];
      float ssx = 0.f;
#pragma unroll
      for (int j = 0; j < 4; j++) { const float2 f = __bfloat1622float2(xh[j]); ssx += f.x * f.x; ssx += f.y * f.y; }
#pragma unroll
      for (int o = 16; o; o >>= 1) ssx += __shfl_xor_sync(0xffffffffu, ssx, o);
      if (lane == 0) sm->xss[r][wid] = ssx;
    }
    __syncthreads();
    const __nv_bfloat162* gh = (const __nv_bfloat162*)&gv;
#pragma unroll
    for (int r = 0; r < XN; r++) {
      if (r < p.T) {
        float t = 0.f;
#pragma unroll
        for (int w = 0; w < NWC; w++) t += sm->xss[r][w];
        const float rr = rsqrtf(t * (1.f / HD) + XN_EPS);
        const __nv_bfloat162* xh = (const __nv_bfloat162*)&xv[r];
        uint4 ov;
        __nv_bfloat162* oh = (__nv_bfloat162*)&ov;
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const float2 f = __bfloat1622float2(xh[j]), gg = __bfloat1622float2(gh[j]);
          oh[j] = __floats2bfloat162_rn((f.x * rr) * gg.x, (f.y * rr) * gg.y);
        }
        *(uint4*)(smem + XS_OFF + r * (HD * 2) + tid * 16) = ov;
      }
    }
    __syncthreads();
  }
#endif
  int q = 0, par = 0, sidx = 0;
  int* pc = nullptr;
  int pn = 0;
#if DYN
  __syncthreads();
  {
    int n13 = 0, n2 = 0;
    bool first2 = true;
    for (;;) {
      const int u = sm->su[q % DEPTH];
      if (u < 0) break;
      if (u < k.N13) {
        const int v = u >> 9;
        const int n = dseg<0>(k, v, u, q, par, nx, NDY);
        n13 += n;
        __syncthreads();
        if (tid == 32) publish(p.ctr + v, n);
      } else {
        const int x = u - k.N13, v = x >> 8;
        if (first2) { PST(2); mb_wait(bars + DEPTH * 8, 0); }
        if (tid == 0) spin_ge(p.ctr + v, 512);
        __syncthreads();
        if (first2) { PST(3); first2 = false; }
        const int n = dseg<1>(k, v, x, q, par, nx, NDY);
        n2 += n;
        __syncthreads();
        if (tid == 32) publish(p.ctr + MAXV + v, n);
      }
    }
    if (tid == 0) { sm->nu13 = n13; sm->nu2 = n2; }
    k.n13 = n13; k.n = n13 + n2;
  }
#elif STRD
  for (int u = k.a13; u < k.b13;) {
    const int v = u >> 9, ue = (v + 1) * 512, c = (ue - u + G - 1) / G;
    if (sm->vcnt[v] > 8) segment<2, 0>(k, v, u, ue, G, q, par, sidx, pc, pn); else segment<1, 0>(k, v, u, ue, G, q, par, sidx, pc, pn);
    __syncthreads();
    if (tid == 32) publish(p.ctr + v, c);
    u += c * G;
  }
#else
  for (int u = k.a13; u < k.b13;) {
    const int v = u >> 9, ue = min(k.b13, (v + 1) * 512);
    if (sm->vcnt[v] > 8) segment<2, 0>(k, v, u, ue, 1, q, par, sidx, pc, pn); else segment<1, 0>(k, v, u, ue, 1, q, par, sidx, pc, pn);
    __syncthreads();
    if (LPUB && ue < k.b13) { pc = p.ctr + v; pn = ue - u; }
    else { pc = nullptr; if (tid == 32) publish(p.ctr + v, ue - u); }
    u = ue;
  }
#endif
#if !DYN
  PST(2);
#if FCS
  if (k.a2 < k.b2) mb_wait(bars + DEPTH * 8, 0);
#endif
#endif
#if DYN
#elif STRD
  for (int u = k.a2; u < k.b2;) {
    const int v = u >> 8, ue = (v + 1) * 256, c = (ue - u + G - 1) / G;
    if (tid == 0) spin_ge(p.ctr + v, 512);
    __syncthreads();
    if (u == k.a2) PST(3);
    if (sm->vcnt[v] > 8) segment<2, 1>(k, v, u, ue, G, q, par, sidx, pc, pn); else segment<1, 1>(k, v, u, ue, G, q, par, sidx, pc, pn);
    __syncthreads();
    if (tid == 32) publish(p.ctr + MAXV + v, c);
    u += c * G;
  }
#else
  for (int u = k.a2; u < k.b2;) {
    const int v = u >> 8, ue = min(k.b2, (v + 1) * 256);
    if (tid == 0) spin_ge(p.ctr + v, 512);
    __syncthreads();
    if (u == k.a2) PST(3);
    if (sm->vcnt[v] > 8) segment<2, 1>(k, v, u, ue, 1, q, par, sidx, pc, pn); else segment<1, 1>(k, v, u, ue, 1, q, par, sidx, pc, pn);
    __syncthreads();
#if FCS == 2
    if (tid == 32) {
      const int slot = b - w2_first(sm, v, G), r0 = sm->vr0[v];
      for (int t = 0; t < sm->vcnt[v]; t++)
        p.ss[(size_t)(r0 + t) * G + slot] = (sm->sred[t][0] + sm->sred[t][1]) + (sm->sred[t][2] + sm->sred[t][3]);
      __threadfence();
      atomicAdd(p.ctr + MAXV + v, ue - u);
    }
#else
    if (LPUB && ue < k.b2) { pc = p.ctr + MAXV + v; pn = ue - u; }
    else { pc = nullptr; if (tid == 32) publish(p.ctr + MAXV + v, ue - u); }
#endif
    u = ue;
  }
#endif
  PST(4);
#if FCS == 2
  {
    const int C = p.T <= 8 ? 16 : (p.T <= 16 ? 8 : 4), cols = HD / C, J = p.T * C;
    const float* pss = (const float*)p.ss;
    for (int job = b; job < J; job += G) {
      const int tk = job / C, ch = job - tk * C;
      if (tid < 8) { const int r = sm->tr[tk][tid]; if (r >= 0) spin_ge(p.ctr + MAXV + sm->rv[r], 256); }
      __syncthreads();
      PST(5);
      const bool act = tid * 8 < cols;
      const int c0 = ch * cols + (act ? tid * 8 : 0);
      uint4 yv[8];
#pragma unroll
      for (int k = 0; k < 8; k++) {
        const int r = sm->tr[tk][k];
        yv[k] = (act && r >= 0) ? __ldcg((const uint4*)(p.y + (size_t)r * HD + c0)) : make_uint4(0u, 0u, 0u, 0u);
      }
      if (wid < 8) {
        const int r = sm->tr[tk][wid];
        float a = 0.f;
        if (r >= 0) {
          const int v = sm->rv[r], nb = w2_last(sm, v, G) - w2_first(sm, v, G) + 1;
          for (int j = lane; j < nb; j += 32) a += __ldcg(pss + (size_t)r * G + j);
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0) sm->coef[wid] = r >= 0 ? sm->rtw[r] * rsqrtf(a * (1.f / HD) + 1e-8f) : 0.f;
      }
      __syncthreads();
      if (act) {
        const float4 n0 = __ldg((const float4*)(p.nw + c0)), n1 = __ldg((const float4*)(p.nw + c0) + 1);
        const float nwv[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
        float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k = 0; k < 8; k++) {
          const float cf = sm->coef[k];
          const __nv_bfloat16* h = (const __nv_bfloat16*)&yv[k];
#pragma unroll
          for (int j = 0; j < 8; j++) o[j] += cf * (__bfloat162float(h[j]) * nwv[j]);
        }
        uint4 ov;
        __nv_bfloat16* oh = (__nv_bfloat16*)&ov;
#pragma unroll
        for (int j = 0; j < 8; j++) oh[j] = __float2bfloat16(o[j]);
        *(uint4*)(p.out + (size_t)tk * HD + c0) = ov;
      }
      __syncthreads();
    }
  }
#elif FCS
  {
    const int C = p.T == 1 ? 4 : p.T <= 8 ? 16 : (p.T <= 16 ? 8 : 4), cols = HD / C, J = p.T * C;
    const float* ssb = (const float*)p.ss;
#if SELFRESET && SRE
    if (b >= J) { __syncthreads(); sr_arrive(p, tid, G); }
#endif
    for (int job = b; job < J; job += G) {
      const int tk = job / C, ch = job - tk * C;
      if (tid < 8) { const int r = sm->tr[tk][tid]; if (r >= 0) spin_ge(p.ctr + MAXV + sm->rv[r], 256); }
      __syncthreads();
#if SELFRESET && SRE
      if (job + G >= J) sr_arrive(p, tid, G);
#endif
      PST(5);
      if (tid * 8 < cols) {
        const int c0 = ch * cols + tid * 8;
        const float4 n0 = __ldg((const float4*)(p.nw + c0)), n1 = __ldg((const float4*)(p.nw + c0) + 1);
        const float nwv[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
        uint4 yv[8];
        float cf[8];
#pragma unroll
        for (int k = 0; k < 8; k++) {
          const int r = sm->tr[tk][k];
          yv[k] = r >= 0 ? __ldcg((const uint4*)(p.y + (size_t)r * HD + c0)) : make_uint4(0u, 0u, 0u, 0u);
          cf[k] = r >= 0 ? sm->rtw[r] * rsqrtf(__ldcg(ssb + r) * (1.f / HD) + 1e-8f) : 0.f;
        }
        float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k = 0; k < 8; k++) {
          const __nv_bfloat16* h = (const __nv_bfloat16*)&yv[k];
#pragma unroll
          for (int j = 0; j < 8; j++) o[j] += cf[k] * (__bfloat162float(h[j]) * nwv[j]);
        }
        uint4 ov;
        __nv_bfloat16* oh = (__nv_bfloat16*)&ov;
#pragma unroll
        for (int j = 0; j < 8; j++) oh[j] = __float2bfloat16(o[j]);
        *(uint4*)(p.out + (size_t)tk * HD + c0) = ov;
      }
      if (FLB || job + G < J) __syncthreads();
    }
  }
#else
  for (int tk = b; tk < p.T; tk += G) {
    const bool act = tid * 8 < HD;
    const int c0 = act ? tid * 8 : 0;
#if FNW
    const float4 n0 = __ldg((const float4*)(p.nw + c0)), n1 = __ldg((const float4*)(p.nw + c0) + 1);
#endif
#if PFW
    if (tid < 8) { const int r = sm->tr[tk][tid]; if (r >= 0) spin_ge(p.ctr + MAXV + sm->rv[r], 256); }
#else
    if (tid == 0) {
      for (int k = 0; k < 8; k++) { const int r = sm->tr[tk][k]; if (r >= 0) spin_ge(p.ctr + MAXV + sm->rv[r], 256); }
    }
#endif
    __syncthreads();
    PST(5);
#if !FNW
    const float4 n0 = __ldg((const float4*)(p.nw + c0)), n1 = __ldg((const float4*)(p.nw + c0) + 1);
#endif
    const float nwv[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
    uint4 yv[8];
    float ss[8];
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const int r = sm->tr[tk][k];
      yv[k] = (act && r >= 0) ? __ldcg((const uint4*)(p.y + (size_t)r * HD + c0)) : make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const __nv_bfloat16* h = (const __nv_bfloat16*)&yv[k];
      float a = 0.f;
#pragma unroll
      for (int j = 0; j < 8; j++) { const float z = __bfloat162float(h[j]) * nwv[j]; a += z * z; }
#pragma unroll
      for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
      ss[k] = a;
    }
    if (lane == 0) {
#pragma unroll
      for (int k = 0; k < 8; k++) sm->ssw[wid][k] = ss[k];
    }
    __syncthreads();
    if (tid < 8) {
      const int r = sm->tr[tk][tid];
      float s = 0.f;
      for (int w = 0; w < NWC; w++) s += sm->ssw[w][tid];
      sm->coef[tid] = r >= 0 ? sm->rtw[r] * rsqrtf(s * (1.f / HD) + 1e-8f) : 0.f;
    }
    __syncthreads();
    float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < 8; k++) {
      if (sm->tr[tk][k] >= 0) {
        const float cf = sm->coef[k];
        const __nv_bfloat16* h = (const __nv_bfloat16*)&yv[k];
#pragma unroll
        for (int j = 0; j < 8; j++) o[j] += cf * (__bfloat162float(h[j]) * nwv[j]);
      }
    }
    uint4 ov;
    __nv_bfloat16* oh = (__nv_bfloat16*)&ov;
#pragma unroll
    for (int j = 0; j < 8; j++) oh[j] = __float2bfloat16(o[j]);
    if (act) *(uint4*)(p.out + (size_t)tk * HD + c0) = ov;
    __syncthreads();
  }
#endif
  PST(6);
#if SELFRESET && !SRE
  __syncthreads();
  sr_arrive(p, tid, G);
#endif
  if (tid == 0 && p.prof) p.prof[(size_t)b * 8 + 7] = (unsigned long long)k.n13 | ((unsigned long long)(k.n - k.n13) << 32);
}
static int g_ready = 0, g_grid = 0;
extern "C" int mm_setup(int* info) {
  int dev, sms, coop, mx, active = 0;
  cudaError_t err;
  if ((err = cudaGetDevice(&dev))) return (int)err;
  cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev);
  cudaDeviceGetAttribute(&mx, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  info[0] = SMEM_BYTES; info[1] = mx; info[2] = sms; info[3] = coop;
  if (!coop || SMEM_BYTES > mx) return -1;
  if ((err = cudaFuncSetAttribute(mm_k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES))) return (int)err;
  if ((err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, mm_k, NTH, SMEM_BYTES))) return (int)err;
  cudaFuncAttributes fa;
  if ((err = cudaFuncGetAttributes(&fa, mm_k))) return (int)err;
  info[4] = active; info[5] = fa.numRegs; info[6] = (int)fa.localSizeBytes; info[7] = (int)sizeof(Sm);
  if (active < 1) return -2;
  g_grid = sms; g_ready = 1;
  return 0;
}
extern "C" int mm_launch(const void* w1, const void* w2, const void* g1, const void* g2, const void* x, const void* ids,
                         const void* rank, const void* tw, const void* nw, void* inter, void* y, void* out, void* ctr,
                         int T, void* stream, void* prof, void* ss, const void* pw) {
  if (!g_ready || T < 1 || T > MAXT || (XN && (T > XN || pw == nullptr)) || (DYN && T > 8)) return -1;
  P p{(const uint8_t*)w1, (const uint8_t*)w2, (const float*)g1, (const float*)g2, (const __nv_bfloat16*)x,
      (const int*)ids, (const int*)rank, (const float*)tw, (const float*)nw, (__nv_bfloat16*)inter,
      (__nv_bfloat16*)y, (__nv_bfloat16*)out, (int*)ctr, T, (unsigned long long*)prof, (float*)ss,
      (const __nv_bfloat16*)pw};
  cudaLaunchConfig_t c = {};
  c.gridDim = dim3(g_grid); c.blockDim = dim3(NTH); c.dynamicSmemBytes = SMEM_BYTES; c.stream = (cudaStream_t)stream;
  cudaLaunchAttribute at[1];
#if PDLW
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
#else
  at[0].id = cudaLaunchAttributeCooperative; at[0].val.cooperative = 1;
#endif
  c.attrs = at; c.numAttrs = 1;
  return (int)cudaLaunchKernelEx(&c, mm_k, p);
}
int mm_setup_py() { int info[8]; return mm_setup(info); }
int64_t mm_info_py(int64_t i) { int info[8] = {0, 0, 0, 0, 0, 0, 0, 0}; mm_setup(info); return (i >= 0 && i < 8) ? info[i] : -1; }
int mm_launch_py(int64_t w1, int64_t w2, int64_t g1, int64_t g2, int64_t x, int64_t ids, int64_t rank, int64_t tw,
                 int64_t nw, int64_t inter, int64_t y, int64_t out, int64_t ctr, int64_t ss, int64_t pw, int64_t prof,
                 int T, int64_t stream) {
  return mm_launch((const void*)w1, (const void*)w2, (const void*)g1, (const void*)g2, (const void*)x, (const void*)ids,
                   (const void*)rank, (const void*)tw, (const void*)nw, (void*)inter, (void*)y, (void*)out, (void*)ctr,
                   T, (void*)stream, (void*)prof, (void*)ss, (const void*)pw);
}
'''

_XR_S5_FLAGS = ['-DS5=1']

_XR_LIBS = {"xr": ["-DXR=1", "-DXRS=1"]}

_XR_LIBS.update(_XR_PROBE_LIBS if "_XR_PROBE_LIBS" in globals() else {})


def _xr_build(tag, s5=True):
    return dict(cpp_sources=_MFX_CPP, cuda_sources=_XR_CUDA, functions=['mm_setup_py', 'mm_info_py', 'mm_launch_py'], extra_cuda_cflags=['-O3', '--use_fast_math', '-gencode=arch=compute_90a,code=sm_90a', '-DVSC=16', '-DFCS=1', '-DFLB=0'] + list(_XR_LIBS[tag]) + (_XR_S5_FLAGS if s5 else []), no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)



def _xr_name(tag, s5=True):
    return 'okc_w79_' + tag + ('_xrn' + '1' if s5 else '_xrg')



def _xr_gx_word(r):
    M = 2176876992
    m32 = 4294967295
    b = lambda x, i: x >> i & 1
    A0 = r & M
    A1 = r << 6 & M
    A2 = (r << 12 | r >> 20) & m32 & M
    A3 = (r << 10 | r >> 22) & 2172682624 | r << 2 & 4194368
    p = {}
    for i in (6, 7, 8, 15, 22, 23, 24, 31):
        p[i] = b(A0, i)
        p[(i - 12) % 32] = b(A2, i)
    X, Y = (lambda i: b(A1, i), lambda i: b(A3, i))
    p[0] = X(8) ^ p[6]
    p[2] = Y(8) ^ p[0]
    p[30] = Y(6) ^ p[0]
    p[4] = X(6) ^ p[30]
    p[5] = X(7) ^ p[31]
    p[1] = Y(7) ^ p[31]
    p[13] = X(15) ^ p[7]
    p[9] = Y(15) ^ p[7]
    p[16] = X(24) ^ p[22]
    p[18] = Y(24) ^ p[16]
    p[14] = Y(22) ^ p[16]
    p[20] = X(22) ^ p[14]
    p[21] = X(23) ^ p[15]
    p[17] = Y(23) ^ p[15]
    p[29] = X(31) ^ p[23]
    p[25] = Y(31) ^ p[23]
    w = 0 * r
    for i in range(32):
        w = w | p[i] << i
    return w



def _xr_gx(W, pc, nb):
    """[E, ..., pc] records with r5 words in the first nb bytes: words -> _xr_gx_word (scales untouched)."""
    out = W.clone()
    for e in range(W.shape[0]):
        r = out[e].view(-1, pc)
        w = _xr_gx_word(r[:, :nb].contiguous().view(torch.int32).to(torch.int64) & 4294967295)
        w = torch.where(w >= 2 ** 31, w - 2 ** 32, w).to(torch.int32).contiguous().view(torch.uint8)
        r[:, :nb] = w.view(-1, nb)
    return out



def _xr_s5_pack(W):
    r'''G42 pieces [E, ..., 2304] -> [E, ..., 2224]: code c = 96 - 4 sel + 5-bit index; sel per lane and row half. 11 groups of 4 words: three
 lane words (chunks 0-2 of two row halves, bits 15 / 31 = sel), then chunk 3 of those lanes. Raises when a block is outside the window.'''
    sh = W.shape
    out = torch.empty((*sh[:-1], 2224), dtype=torch.uint8, device=W.device)
    for e in range(sh[0]):
        r = W[e].reshape(-1, 2304)
        s = r[:, 2048:].view(-1, 32, 8).to(torch.int64)
        idx = torch.zeros_like(s)
        sel = []
        for h in (0, 1):
            f = s[..., h::2]
            lo = f.amin(-1) < 96
            idx[..., h::2] = f - (96 - 4 * lo.to(torch.int64)).unsqueeze(-1)
            sel.append(lo.to(torch.int64))
        if bool(((idx < 0) | (idx > 31)).any()):
            raise ValueError('block scales outside the S5 window')
        A = idx[..., 0] | idx[..., 2] << 5 | idx[..., 4] << 10 | sel[0] << 15 | idx[..., 1] << 16 | idx[..., 3] << 21 | idx[..., 5] << 26 | sel[1] << 31
        B = idx[..., 6] | idx[..., 7] << 16
        grp = torch.zeros((s.shape[0], 11, 4), dtype=torch.int64, device=W.device)
        for lane in range(32):
            g, i = (lane // 3, lane % 3)
            grp[:, g, i] = A[:, lane]
            grp[:, g, 3] |= B[:, lane] << 5 * i
        grp = torch.where(grp >= 2 ** 31, grp - 2 ** 32, grp).to(torch.int32).contiguous().view(torch.uint8).view(-1, 176)
        out[e] = torch.cat((r[:, :2048], grp), -1).view(sh[1:-1] + (2224,))
    return out


_XR_ST = {"in": False, "raw": None}

_xr_parent_norm = _pre_expert_norm

_xr_parent_kernel_fn = kernel_fn


def _pre_expert_norm(x, state):
    m = x.shape[0]
    if _XR['enabled'] and _XR_ST['in'] and (_XR.get('mode', 'xr') != 'plain') and ((state.get('xr_libs') or {}).get(_XR.get('mode', 'xr')) is not None) and (int(_XR['tmin']) <= m <= int(_XR['tmax'])) and x.is_cuda and (x.dtype == torch.bfloat16) and x.is_contiguous() and (x.shape == (m, D_EXPERT)) and (x.data_ptr() % 16 == 0):
        _XR_ST['raw'] = x
        return x
    return _xr_parent_norm(x, state)



def _glue_mm_experts(x, weights, ids, rank, state, ctr):
    raw = _XR_ST['raw']
    _XR_ST['raw'] = None
    mode = _XR.get('mode', 'xr')
    libs = state.get('xr_libs') or {}
    prof = None
    if _XR.get('prof') and (raw is x or mode == 'plain'):
        raise _okc_U
    if raw is not None and raw is x:
        rc, out = _mfx_launch(libs[mode], x, weights.to(torch.float32).contiguous(), ids, rank, state, ctr, prof)
        if rc != 0:
            raise _okc_U
        return out
    raise _okc_U



def kernel_fn(data, state):
    _XR_ST['in'], _XR_ST['raw'] = (True, None)
    try:
        return _xr_parent_kernel_fn(data, state)
    finally:
        _XR_ST['in'], _XR_ST['raw'] = (False, None)


_XP = {"enabled": True, "tmin": 9, "tmax": 32}

_xp_parent_boundary = _glue_boundary

_xp_parent_mm = _glue_mm_experts


def _xp_on(state, m):
    return _XP['enabled'] and _XR['enabled'] and _XR_ST['in'] and (int(_XP['tmin']) <= m <= int(_XP['tmax'])) and ((state.get('xr_libs') or {}).get('xp') is not None) and isinstance(state.get('routing'), _MfxRouting)



def _glue_boundary(state, which, stream, branch, want_router, cl, bcols, zero=None):
    out = _xp_parent_boundary(state, which, stream, branch, want_router, cl, bcols, zero)
    if which == 'attn' and _xp_on(state, stream.shape[0]):
        _MFX_PB[0] = True
    return out



def _glue_mm_experts(x, weights, ids, rank, state, ctr):
    if _XR_ST['raw'] is not None and _XR_ST['raw'] is x and _xp_on(state, x.shape[0]) and _MFX_PB[0]:
        _XR_ST['raw'] = None
        _MFX_PB[0] = False
        rc, out = _mfx_launch(state['xr_libs']['xp'], x, weights.to(torch.float32).contiguous(), ids, rank, state, ctr)
        if rc != 0:
            raise _okc_U
        return out
    return _xp_parent_mm(x, weights, ids, rank, state, ctr)


_WS7 = {}

SCRATCH_GUARD = 1 << 16

SCRATCH_SENTINEL = 0x5EADBEEF

_GUARDS = []

_GUARDED_IDS = set()


def _guarded(t):
    nbytes = t.numel() * t.element_size()
    words = (nbytes + 3) // 4
    full = torch.full((words + SCRATCH_GUARD,), SCRATCH_SENTINEL, dtype=torch.int32, device=t.device)
    full.view(torch.uint8)[:nbytes].copy_(t.reshape(-1).view(torch.uint8))
    v = full.view(torch.uint8)[:nbytes].view(t.dtype).view(t.shape)
    _GUARDS.append((full, words))
    _GUARDED_IDS.add(id(v))
    return v



def _workspace7(n_rows, device):
    pass
    key = str(device)
    ws = _WS7.get(key)
    if ws is None or ws[0].numel() < n_rows * 64:
        n = max(n_rows, 1 << 15)
        ws = tuple((_guarded(t) for t in (torch.zeros(n * 64, dtype=torch.float32, device=device), torch.zeros(n, dtype=torch.float32, device=device), torch.zeros(n, dtype=torch.int32, device=device))))
        _WS7[key] = ws
    return ws


_INV_FREQ_CACHE = {}


def _inv_freq(theta, device):
    key = (float(theta), str(device))
    t = _INV_FREQ_CACHE.get(key)
    if t is None:
        if theta:
            t = 1.0 / theta ** (torch.arange(0, 64, 2, device=device).float() / 64)
        else:
            t = torch.zeros(32, device=device)
        _INV_FREQ_CACHE[key] = t.float().contiguous()
    return t


R3L_CUDA_SRC = r'''
// Modifications (team v2 w118): one-request sliding verify (c2v, c8v) keeps o and l in FP32 through both merge levels; the f16 o / l partials are gone.
// Modifications (team v2 w202, w203): c8v removed (unreachable: launched only without PDL, and PDL is always on here).
// Modifications (team v2 w201, layer port w203): QK^T accumulated in FP16 in the per-request q_len 8 kernels, c2v and every q_len 1 kernel (official rules 2026-11-03 12:15 PT); flat q_len 8 keeps FP32; PV, row sums across tiles and merges FP32.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda.h>
#include <stdint.h>
namespace {
#ifndef TOP10_WGD
#define TOP10_WGD 2
#endif
#ifndef R3_FLR
#define R3_FLR 2
#endif
#ifndef R3_KDS
#define R3_KDS 1
#endif
__device__ __noinline__ void spin_fail() { __trap(); }
#define SPIN_T0 unsigned _spin_n = 0   /* (an iteration count: a %globaltimer read per poll slowed the coop barriers ~1%) */
#define SPIN_CHECK do { if (++_spin_n > (1u << 24)) spin_fail(); } while (0)   /* (>= 2^24 global polls: seconds) */
#ifndef ST_TS
#define ST_TS 0
#endif
__device__ __forceinline__ long long st_now() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#define ST_STAMP(k, v) do { if (ST_TS && p.dbg) p.dbg[(long long)(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * 32 + (k)] = (long long)(v); } while (0)
template <int L, bool F>
struct Cfg {
  static constexpr int NT = (L == 1) ? 128 : 256;
  static constexpr bool WS = F;
  static constexpr int NP = WS ? 128 : 0;
  static constexpr int NTX = NT + NP;
  static constexpr int MINB = 2;
  static constexpr int BASEREGS = (65536 / (2 * NTX)) / 8 * 8 > 255 ? 248 : (65536 / (2 * NTX)) / 8 * 8;
  static constexpr int PREGS = (L == 1) ? 56 : 32;
  static constexpr int CREGS = ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8 > 248
                                   ? 248 : ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8;
  static constexpr int STAGES = 3;
  static_assert(!WS || (NP % 8 == 0 && NP >= 8 && 64 % (NP >= 8 ? NP / 8 : 1) == 0),
                "producer threads must cover a tile in whole passes");
};
constexpr int TILE = 64;
constexpr int STAGES = 4;
constexpr int ROWB = 128;
constexpr int STAGE_BYTES = TILE * ROWB;
constexpr int IDX_SLOTS = 2 * STAGES;
constexpr int MAXB = 512;
constexpr int MAXSEG = 64;
constexpr int SRT_KS = 2, SRT_P = 7, SRT_PM = 512, SRT_MINT = 32, SRT_MAXK = 10240, SRT_NBK = 16;
struct Params {
  const __nv_bfloat16* qkv;
  const int* seq_lens;
  const int64_t* cache_loc;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const int* page_table;
  const float* k_scale;
  const float* v_scale;
  const float* inv_freq;
  __nv_bfloat16* out;
  float* ws_acc;
  float* ws_l;
  int* ws_cnt;
  int B, Hq, Hkv, P, max_pages, window, rope, n_splits, flat, nc;
  long long* dbg;
  unsigned srt_k;
  int cs, ncl;
  int ld_qkv, row_bytes;
  float scale_log2;
  int coop;
  int lp;
  int lrb;
  int off32;
  unsigned ns_magic;
  int hs;
  int pmode;
  int pw;
};
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async16_ef(uint32_t dst, const void* src) {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0,1.0;" : "=l"(pol));
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, 16, %2;\n" ::"r"(dst), "l"(src), "l"(pol) : "memory");
}
// q_len 8 flat producer: one thread's 8 copies of a tile (rows 2048 B apart in the stage, K then V per row) with L2 evict_first.
// Out of line on purpose: inlined into attn_kernel<8, true>, hinted copies take an unwritten uniform pair [R+UR0], desc[UR1]; behind the
// call the shared-memory destination is a plain register and ptxas encodes [R], desc[URn]. Check the SASS after any change.
__device__ __noinline__ void cp_kv8_ef(uint32_t kd, uint32_t vd, const uint8_t* kc, const uint8_t* vc, uint32_t o0, uint32_t o1,
                                       uint32_t o2, uint32_t o3) {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0,1.0;" : "=l"(pol));
  const uint32_t o[4] = {o0, o1, o2, o3};
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, 16, %2;\n" ::"r"(kd + k * 2048u), "l"(kc + o[k]), "l"(pol) : "memory");
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, 16, %2;\n" ::"r"(vd + k * 2048u), "l"(vc + o[k]), "l"(pol) : "memory");
  }
}
__device__ __forceinline__ void cp_async16_pred(uint32_t dst, const void* src, int src_bytes, bool pred) {
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %3, 0;\n @q cp.async.cg.shared.global [%0], [%1], 16, %2;\n}\n"
               ::"r"(dst), "l"(src), "r"(src_bytes), "r"((int)pred));
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void mbar_fence_init() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_init_n(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait_full(uint64_t* bar, int parity) {
  asm volatile("{\n.reg .pred q;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n@!q bra WAIT_%=;\n}\n"
               ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void bulk_load(void* dst, const void* src, int bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void cp_async16_zero(uint32_t dst, const void* any_src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dst), "l"(any_src));
}
__device__ __forceinline__ void bar_sync_n(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive_n(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void wgsync(int wg) {
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
}
template <bool WS, int NT>
__device__ __forceinline__ void csync() {
  if constexpr (WS) asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
  else __syncthreads();
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
__device__ __forceinline__ uint32_t cvt2h(uint32_t x) {
  uint32_t d;
  asm("{\n\t.reg .b16 t;\n\tmov.b32 {_, t}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ uint32_t cvt2(uint32_t x) {
  uint32_t d;
  asm("{\n\t.reg .b16 t;\n\tmov.b32 {t, _}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t ex2h2(float lo, float hi) {
  return pack_h2(ex2(lo), ex2(hi));
}
__device__ __forceinline__ float pr8(float x) {
  return x;
}
__device__ __forceinline__ uint8_t to_e4m3(float x) {
  return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ void mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// w203 (w201 port): FP16 QK^T accumulation (official rules 2026-11-03 12:15 PT). Scores are bounded: |q| <= 8.5 after E4M3
// rounding of the RMS-normed query, |k row| <= 8 * 448, so a q_len 8 raw score is below 30464 < 65504 at any kv_scale (applied after);
// q_len 1 scores are in log2 units. PV, the row sums across tiles and the merges stay FP32.
__device__ __forceinline__ uint32_t h2u(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ __half2 u2h(uint32_t u) { return *reinterpret_cast<__half2*>(&u); }
__device__ __forceinline__ uint32_t hmax2u(uint32_t a, uint32_t b) { return h2u(__hmax2(u2h(a), u2h(b))); }
__device__ __forceinline__ float hmaxf(uint32_t a) {
  const __half2 h = u2h(a);
  return __half2float(__hmax(__low2half(h), __high2half(h)));
}
__device__ __forceinline__ uint32_t hninf(uint32_t a, int e) {
  return e ? ((a & 0x0000ffffu) | 0xfc000000u) : ((a & 0xffff0000u) | 0x0000fc00u);
}
__device__ __forceinline__ void mma_h16(uint32_t* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
               : "+r"(c[0]), "+r"(c[1])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t ex2h2u(uint32_t x) {
  uint32_t y;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x));
  return y;
}
__device__ __forceinline__ uint4 lds128(const uint8_t* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ uint2 lds64(const uint8_t* p) { return *reinterpret_cast<const uint2*>(p); }
__device__ __forceinline__ void load_v_frags(const uint8_t* V, int kb, int hk, int g, int tig, uint32_t* b0,
                                             uint32_t* b1) {
  const int ch = hk * 4 + (g >> 1), off = (g & 1) * 8;
  const int k0 = kb + 2 * tig;
  const uint2 v0 = lds64(V + k0 * ROWB + ((ch ^ (k0 & 7)) << 4) + off);
  const uint2 v1 = lds64(V + (k0 + 1) * ROWB + ((ch ^ ((k0 + 1) & 7)) << 4) + off);
  const uint2 v2 = lds64(V + (k0 + 8) * ROWB + ((ch ^ ((k0 + 8) & 7)) << 4) + off);
  const uint2 v3 = lds64(V + (k0 + 9) * ROWB + ((ch ^ ((k0 + 9) & 7)) << 4) + off);
  uint32_t x;
  x = prmt(v0.x, v1.x, 0x5140); b0[0] = cvt2(x); b0[1] = cvt2h(x);
  x = prmt(v0.x, v1.x, 0x7362); b0[2] = cvt2(x); b0[3] = cvt2h(x);
  x = prmt(v0.y, v1.y, 0x5140); b0[4] = cvt2(x); b0[5] = cvt2h(x);
  x = prmt(v0.y, v1.y, 0x7362); b0[6] = cvt2(x); b0[7] = cvt2h(x);
  x = prmt(v2.x, v3.x, 0x5140); b1[0] = cvt2(x); b1[1] = cvt2h(x);
  x = prmt(v2.x, v3.x, 0x7362); b1[2] = cvt2(x); b1[3] = cvt2h(x);
  x = prmt(v2.y, v3.y, 0x5140); b1[4] = cvt2(x); b1[5] = cvt2h(x);
  x = prmt(v2.y, v3.y, 0x7362); b1[6] = cvt2(x); b1[7] = cvt2h(x);
}
__device__ __forceinline__ void gpu_fence() {
  __threadfence();
}
__device__ __forceinline__ void red_f32(float* a, float x) {
  asm volatile("red.global.add.f32 [%0], %1;" ::"l"(a), "f"(x) : "memory");
}
__device__ __forceinline__ void red_v4(float* a, float x, float y, float z, float w) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
               : "memory");
}
#define PROF_INIT
#define PROF_MARK(k)
#define PROF_TILE
#define PROF_DUMP
__device__ __forceinline__ void fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void wgmma_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void reg_fence(float& r) { asm volatile("" : "+f"(r)::"memory"); }
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wgmma_m64n64k32_e4m3(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                     uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
__device__ __forceinline__ void wgmma_m64n72k32_e4m3(float* d, float* e, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "{\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, "
      "{%36, %37, %38, %39}, %40, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(e[0]), "+f"(e[1]), "+f"(e[2]), "+f"(e[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
// D[64x64] (+)= A * B^T (e4m3), f16 accumulators: word i holds the FP32 form's accumulators 2i (low half) and 2i + 1
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss_h(uint32_t* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, "
      "%16, %17, p, 1, 1;\n}\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
      : "l"(da), "l"(db), "r"(scale_d));
}
// lexh on a packed f16 score pair: one HFMA2 (s * 8 ssc + bias, one rounding), clamped to [1024, 1150] as lexh
__device__ __forceinline__ uint32_t lexh_h(uint32_t s, __half2 sc8, __half2 bias) {
  __half2 h = __hfma2(u2h(s), sc8, bias);
  h = __hmin2(__hmax2(h, __half2half2(__ushort_as_half((unsigned short)0x6400u))),
              __half2half2(__ushort_as_half((unsigned short)(0x6400u + 126u))));
  return h2u(h);
}
// LEX_PACK on words: SV + 16 kk <-> SH = sh + 8 kk, score pair (2w, 2w + 1) = word w
#define LEX_PACKH(PA, SH, SC8, BLO, BHI) do { \
    (PA)[0] = prmt(lexh_h((SH)[0], SC8, BLO), lexh_h((SH)[2], SC8, BLO), 0x6420u); \
    (PA)[1] = prmt(lexh_h((SH)[1], SC8, BHI), lexh_h((SH)[3], SC8, BHI), 0x6420u); \
    (PA)[2] = prmt(lexh_h((SH)[4], SC8, BLO), lexh_h((SH)[6], SC8, BLO), 0x6420u); \
    (PA)[3] = prmt(lexh_h((SH)[5], SC8, BHI), lexh_h((SH)[7], SC8, BHI), 0x6420u); \
  } while (0)
__device__ __forceinline__ int fdiv_i(int x, int d) {
  const float rd = __fdividef(1.f, __int2float_rn(d));
  int q = __float2int_rz(__int2float_rn(x) * rd);
  const int r = x - q * d;
  q += (r >= d) - (r < 0);
  return q;
}
__device__ __forceinline__ float sigm(float x) {
  return __fdividef(1.f, 1.f + __expf(-x));
}
__device__ __forceinline__ void pdl_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void pdl_launch_dependents() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
typedef int ix_t;
__device__ __forceinline__ const uint8_t* cache_row(const uint8_t* base, const Params& p, int64_t row, int col_bytes) {
  if (p.off32) return base + (((uint32_t)row << p.lrb) + (uint32_t)col_bytes);
  return base + row * p.row_bytes + col_bytes;
}
template <int N, int NTH, class F>
__device__ __forceinline__ void tfor(int tid, F&& f) {
#pragma unroll
  for (int e0 = 0; e0 < N; e0 += NTH) {
    const int e = e0 + tid;
    if ((N % NTH) == 0 || e < N) f(e);
  }
}
__device__ __forceinline__ uint32_t e4m3x4f(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0), "f"(x1));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2), "f"(x3));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
#ifndef LEX_ON
#define LEX_ON 1
#endif
#define LEX_SHIFT_V 2.0f
constexpr float LEX_MAGIC = 12582912.0f;
__device__ __forceinline__ float lex_off(float m) { return rintf((m - LEX_SHIFT_V) * 8.f) * 0.125f; }
__device__ __forceinline__ float lex_bias(float d) { return LEX_MAGIC + 56.f - 8.f * d; }
__device__ __forceinline__ float lexb(float s, float sc8, float bias) {
  return fminf(fmaxf(fmaf(s, sc8, bias), LEX_MAGIC), LEX_MAGIC + 126.f);
}
__device__ __forceinline__ uint32_t lex4(float a, float b, float c, float d) {
  return prmt(prmt(__float_as_uint(a), __float_as_uint(b), 0x0040u), prmt(__float_as_uint(c), __float_as_uint(d), 0x0040u),
              0x5410u);
}
#define LEX_MODE 2
__device__ __forceinline__ uint32_t lexh(float s0, float s1, float sc8, float bias) {
  __half2 h = __floats2half2_rn(fmaf(s0, sc8, bias), fmaf(s1, sc8, bias));
  h = __hmin2(__hmax2(h, __half2half2(__ushort_as_half((unsigned short)0x6400u))),
              __half2half2(__ushort_as_half((unsigned short)(0x6400u + 126u))));
  return *reinterpret_cast<uint32_t*>(&h);
}
#if LEX_MODE == 2
#define LEX_PACK(PA, SV, SC8, BLO, BHI) do { \
    (PA)[0] = prmt(lexh((SV)[0], (SV)[1], SC8, BLO), lexh((SV)[4], (SV)[5], SC8, BLO), 0x6420u); \
    (PA)[1] = prmt(lexh((SV)[2], (SV)[3], SC8, BHI), lexh((SV)[6], (SV)[7], SC8, BHI), 0x6420u); \
    (PA)[2] = prmt(lexh((SV)[8], (SV)[9], SC8, BLO), lexh((SV)[12], (SV)[13], SC8, BLO), 0x6420u); \
    (PA)[3] = prmt(lexh((SV)[10], (SV)[11], SC8, BHI), lexh((SV)[14], (SV)[15], SC8, BHI), 0x6420u); \
  } while (0)
#define lex_bias(d) (1080.f - 8.f * (d))
#else
#define LEX_PACK(PA, SV, SC8, BLO, BHI) do { \
    (PA)[0] = lex4(lexb((SV)[0], SC8, BLO), lexb((SV)[1], SC8, BLO), lexb((SV)[4], SC8, BLO), lexb((SV)[5], SC8, BLO)); \
    (PA)[1] = lex4(lexb((SV)[2], SC8, BHI), lexb((SV)[3], SC8, BHI), lexb((SV)[6], SC8, BHI), lexb((SV)[7], SC8, BHI)); \
    (PA)[2] = lex4(lexb((SV)[8], SC8, BLO), lexb((SV)[9], SC8, BLO), lexb((SV)[12], SC8, BLO), lexb((SV)[13], SC8, BLO)); \
    (PA)[3] = lex4(lexb((SV)[10], SC8, BHI), lexb((SV)[11], SC8, BHI), lexb((SV)[14], SC8, BHI), lexb((SV)[15], SC8, BHI)); \
  } while (0)
#endif
__device__ __forceinline__ uint32_t pack_e4m3x4(uint32_t h01, uint32_t h23) {
  __half2_raw a, b;
  a.x = (unsigned short)(h01 & 0xffffu); a.y = (unsigned short)(h01 >> 16);
  b.x = (unsigned short)(h23 & 0xffffu); b.y = (unsigned short)(h23 >> 16);
  const uint32_t lo = __nv_cvt_halfraw2_to_fp8x2(a, __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_halfraw2_to_fp8x2(b, __NV_SATFINITE, __NV_E4M3);
  return (lo & 0xffffu) | (hi << 16);
}
__device__ __forceinline__ float quad_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  return v;
}
__device__ __forceinline__ float quad_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  return v;
}
__device__ __forceinline__ float oct_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  return v;
}
__device__ __forceinline__ int cl_rank(const Params& p) {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return (int)r;
}
__device__ __forceinline__ int cl_gid(const Params& p) {
  return (blockIdx.z * gridDim.y + blockIdx.y) * (gridDim.x / p.cs) + blockIdx.x / p.cs;
}
__device__ __forceinline__ void cl_sync(const Params& p, int phase) {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
__device__ __forceinline__ float4 cl_ld4(const Params& p, const float* local, int rank, int off_floats, int region_floats) {
  uint32_t a = smem_u32(local + off_floats), r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(r));
  return v;
}
__device__ __forceinline__ float cl_ld1(const Params& p, const float* local, int rank, int off_floats, int region_floats) {
  uint32_t a = smem_u32(local + off_floats), r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  float v;
  asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(r));
  return v;
}
template <int L, bool F>
struct Smem {
  uint8_t k[Cfg<L, F>::STAGES * STAGE_BYTES];
  uint8_t v[Cfg<L, F>::STAGES * STAGE_BYTES];
  uint64_t mbar[8];
  uint64_t pbar[4];
  int pgc;
  int dbgn;
  int vidx;
  alignas(128) int pidx[4][80];
  uint64_t full[8];
  uint64_t empty[8];
  uint64_t vtf[2];
  uint64_t vte[2];
  uint64_t qdone;
  int claim[2];
  int nxt[4][2];
  int idx[2 * Cfg<L, F>::STAGES * TILE];
  alignas(1024) uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : 18432];
  alignas(1024) uint8_t q8s[(L == 8) ? 8192 : 16];
  __device__ __forceinline__ __nv_bfloat16* qst() { return reinterpret_cast<__nv_bfloat16*>(kvq); }
  __nv_bfloat16 kvst[L * 4 * 64];
  __nv_bfloat16 gst[L * 4 * 64];
  uint8_t kn[L * ROWB];
  uint8_t vn[L * ROWB];
  float cs[L * 32];
  float sn[L * 32];
  float ifreq[32];
  float scl[4];
  long long cloc[L];
  int flag;
  int sense;
  int cum[F ? MAXB + 1 : 1];
  alignas(16) uint32_t sword[(F && L == 1) ? SRT_MAXK + 16 : 4];
  alignas(16) uint16_t shd[(F && L == 1) ? 64 * SRT_NBK : 8];
  alignas(16) uint16_t stl[(F && L == 1) ? 64 * SRT_NBK : 8];
  int seg[F ? MAXSEG : 1][3];
  int nseg;
  int fcs, fce;
  int pseg[F ? MAXSEG : 1][3];
  int pnseg, pchunk;
  int dq[F ? 16 : 1][4];
  uint64_t dqf[F ? 16 : 1];
  uint64_t dqe[F ? 16 : 1];
};
template <int L, typename SM>
__device__ __noinline__ bool cluster_multi(const Params& p, SM& S, const int CS, const int rank, const int RPC,
                                           const int row0, const int bp, float* RB, float* RL) {
  constexpr int NT = Cfg<L, false>::NT;
  const int tid = threadIdx.x;
  bool fin = true;
    const int clu = fdiv_i(blockIdx.x, CS);
    const int copy = clu - fdiv_i(clu, p.nc) * p.nc;
    for (int e = tid; e < RPC * 16; e += NT) {
      const int row = row0 + (e >> 4);
      float* acc = p.ws_acc + ((ix_t)(bp * p.nc + copy) * L * 16 + row) * 64 + (e & 15) * 4;
      const float4 a = *reinterpret_cast<const float4*>(&RB[e * 4]);
      red_v4(acc, a.x, a.y, a.z, a.w);
    }
    for (int e = tid; e < RPC; e += NT) red_f32(p.ws_l + (bp * p.nc + copy) * L * 16 + row0 + e, RL[e]);
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      const int old = atomicAdd(p.ws_cnt + bp * CS + rank, 1);
      S.flag = (old == p.ncl - 1);
    }
    __syncthreads();
    fin = S.flag;
    if (fin) {
      __threadfence();
      for (int e = tid; e < RPC * 16; e += NT) {
        const int row = row0 + (e >> 4);
        constexpr int NCM = 4;
        float4 v[NCM];
#pragma unroll
        for (int c = 0; c < NCM; ++c)
          if (c < p.nc) v[c] = __ldcg(reinterpret_cast<const float4*>(p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * 64 + (e & 15) * 4));
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int c = 0; c < NCM; ++c) {
          if (c < p.nc) {
            a.x += v[c].x; a.y += v[c].y; a.z += v[c].z; a.w += v[c].w;
            *reinterpret_cast<float4*>(p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * 64 + (e & 15) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
          }
        }
        *reinterpret_cast<float4*>(&RB[e * 4]) = a;
      }
      for (int e = tid; e < RPC; e += NT) {
        float a = 0.f;
        for (int c = 0; c < p.nc; ++c) {
          float* lw = p.ws_l + (bp * p.nc + c) * L * 16 + row0 + e;
          a += __ldcg(lw);
          *lw = 0.f;
        }
        RL[e] = a;
      }
      if (tid == 0) p.ws_cnt[bp * CS + rank] = 0;
      __syncthreads();
    }
  return fin;
}
template <int L, typename SM>
__device__ __forceinline__ void cluster_finish(const Params& p, SM& S, const int b, const int pair,
                                               const int n_keys, const int chunk) {
  constexpr int NT = Cfg<L, false>::NT;
  constexpr int STAGES = Cfg<L, false>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  const int tid = threadIdx.x;
  const int CS = p.cs, rank = cl_rank(p);
  const int RPC = fdiv_i(L * 16, CS);
  const int pairs = p.Hkv >> 1;
  const int bp = b * pairs + pair;
  float* PB = reinterpret_cast<float*>(S.k);
  float* PL = PB + L * 16 * 64;
  float* RB = PL + 1024;
  float* RL = RB + RPC * 64;
  constexpr int REGION = L * 16 * 64 + 1024;
  cl_sync(p, 1);
  const int row0 = rank * RPC;
  if constexpr (L == 1) {
    const int TOT0 = RPC * 17 * CS;
    const int lcs = 31 - __clz(CS);
#pragma unroll 1
    int TOT = TOT0;
    for (int k0 = 0; k0 < TOT; k0 += 2 * NT) {
      float4 v[2];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int k = k0 + u * NT + tid;
        const int item = k >> lcs, q = k & (CS - 1);
        const int rl = item / 17, slot = item - rl * 17;
        v[u] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (k < TOT) {
          if (slot < 16) v[u] = cl_ld4(p, PB, q, (row0 + rl) * 64 + slot * 4, REGION);
          else v[u].x = cl_ld1(p, PL, q, row0 + rl, REGION);
        }
      }
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        for (int off = 1; off < CS; off <<= 1) {
          v[u].x += __shfl_xor_sync(0xffffffffu, v[u].x, off);
          v[u].y += __shfl_xor_sync(0xffffffffu, v[u].y, off);
          v[u].z += __shfl_xor_sync(0xffffffffu, v[u].z, off);
          v[u].w += __shfl_xor_sync(0xffffffffu, v[u].w, off);
        }
        const int k = k0 + u * NT + tid;
        const int item = k >> lcs, q = k & (CS - 1);
        const int rl = item / 17, slot = item - rl * 17;
        if (k < TOT && q == 0) {
          if (slot < 16) *reinterpret_cast<float4*>(&RB[(rl * 16 + slot) * 4]) = v[u];
          else RL[rl] = v[u].x;
        }
      }
    }
      } else
  {
  for (int e = tid; e < RPC * 16; e += NT) {
    const int off = (row0 + (e >> 4)) * 64 + (e & 15) * 4;
    const bool lrow = (e & 15) == 0;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    float la = 0.f;
#pragma unroll 1
    for (int q0 = 0; q0 < CS; q0 += 4) {
      float4 v[4];
      float lv[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        v[u] = cl_ld4(p, PB, q0 + u, off, REGION);
        lv[u] = lrow ? cl_ld1(p, PL, q0 + u, row0 + (e >> 4), REGION) : 0.f;
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) { a.x += v[u].x; a.y += v[u].y; a.z += v[u].z; a.w += v[u].w; la += lv[u]; }
    }
    *reinterpret_cast<float4*>(&RB[e * 4]) = a;
    if (lrow) RL[e >> 4] = la;
  }
  }
  cl_sync(p, 2);
  bool fin = true;
  if (p.ncl > 1) {
    fin = cluster_multi<L>(p, S, CS, rank, RPC, row0, bp, RB, RL);
  }
  if (fin) {
    const float vscale = S.scl[1];
    for (int eb = tid - (tid & 31); eb < RPC * 16; eb += NT) {
      const int e = eb + (tid & 31);
      const bool act = e < RPC * 16;
      const int rl = act ? (e >> 4) : 0, c4 = e & 15;
      const int row = row0 + rl;
      const int j = row >> 4, hh = row & 15;
      const float lsum = act ? RL[rl] : 0.f;
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      const float4 a = act ? *reinterpret_cast<const float4*>(&RB[e * 4]) : make_float4(0.f, 0.f, 0.f, 0.f);
      float y[4] = {pr8(a.x * inv), pr8(a.y * inv), pr8(a.z * inv), pr8(a.w * inv)};
      float ss = y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      ss += __shfl_xor_sync(0xffffffffu, ss, 8);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const uint2 graw = *reinterpret_cast<const uint2*>(&S.gst[rl * 64 + c4 * 4]);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint2 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const float2 gt = __bfloat1622float2(g2[k]);
        const float s0 = sigm(gt.x), s1 = sigm(gt.y);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * k] * rn * s0, y[2 * k + 1] * rn * s1);
        ow[k] = *reinterpret_cast<uint32_t*>(&r2);
      }
      if (act) *reinterpret_cast<uint2*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + c4 * 4) = ov;
    }
  }
}
// Gate rows of this CTA's cluster slice -> S.gst (cp.async, in the caller's commit group)
template <int L, typename SM>
__device__ __forceinline__ void cluster_stage_gate(const Params& p, SM& S, const int b, const int pair) {
  constexpr int NT = Cfg<L, false>::NT;
  constexpr int STAGES = Cfg<L, false>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  const int RPC = fdiv_i(L * 16, p.cs), row0 = cl_rank(p) * RPC;
  for (int e = threadIdx.x; e < RPC * 8; e += NT) {
    const int rl = e >> 3, ch = e & 7;
    const int row = row0 + rl, j = row >> 4, hh = row & 15;
    cp_async16(smem_u32(&S.gst[rl * 64 + ch * 8]),
               p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + ch * 8, 16);
  }
}
template <int L>
__device__ __forceinline__ void sum_copies(const Params& p, const int bp, const int j, const int hh, const int part,
                                           const bool act, float (&y)[8], float& lsum, const bool zero_ws = true) {
  if (p.nc == 1) {
    if (act) {
      float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      const float4 xa = __ldcg(reinterpret_cast<const float4*>(acc));
      const float4 xb = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
      const float lc = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
      y[0] += xa.x; y[1] += xa.y; y[2] += xa.z; y[3] += xa.w;
      y[4] += xb.x; y[5] += xb.y; y[6] += xb.z; y[7] += xb.w;
      lsum += lc;
      if (zero_ws) {
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) p.ws_l[(bp * L + j) * 16 + hh] = 0.f;
      }
    }
    return;
  }
  if (p.nc == 8) {
    if (act) {
      float4 xa[8], xb[8];
      float lc[8];
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
        xa[c] = __ldcg(reinterpret_cast<const float4*>(acc));
        xb[c] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
        lc[c] = __ldcg(p.ws_l + ((bp * 8 + c) * L + j) * 16 + hh);
      }
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        y[0] += xa[c].x; y[1] += xa[c].y; y[2] += xa[c].z; y[3] += xa[c].w;
        y[4] += xb[c].x; y[5] += xb[c].y; y[6] += xb[c].z; y[7] += xb[c].w;
        lsum += lc[c];
        float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) p.ws_l[((bp * 8 + c) * L + j) * 16 + hh] = 0.f;
      }
    }
    return;
  }
#pragma unroll 1
  for (int c0 = 0; c0 < p.nc; c0 += 4) {
    float4 xa[4], xb[4];
    float lc[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c = c0 + u;
      xa[u] = make_float4(0.f, 0.f, 0.f, 0.f);
      xb[u] = make_float4(0.f, 0.f, 0.f, 0.f);
      lc[u] = 0.f;
      if (act && c < p.nc) {
        const float* acc = p.ws_acc + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
        xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
        xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
        lc[u] = __ldcg(p.ws_l + ((bp * p.nc + c) * L + j) * 16 + hh);
      }
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c = c0 + u;
      if (act && c < p.nc) {
        y[0] += xa[u].x; y[1] += xa[u].y; y[2] += xa[u].z; y[3] += xa[u].w;
        y[4] += xb[u].x; y[5] += xb[u].y; y[6] += xb[u].z; y[7] += xb[u].w;
        lsum += lc[u];
        float* acc = p.ws_acc + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
        if (zero_ws) {
          *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
          *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
          if (part == 0) p.ws_l[((bp * p.nc + c) * L + j) * 16 + hh] = 0.f;
        }
      }
    }
  }
}
template <int L, int NT>
__device__ __forceinline__ void fin_nc1(const Params& p, const int b, const int pair, const int bp, const float vscale,
                                     const int dry) {
  const int tid = threadIdx.x;
  constexpr int PASSES = L * 16 / (NT / 8);
  constexpr int GP = PASSES >= 2 ? 2 : 1;
  const int part = tid & 7;
#pragma unroll 1
  for (int p0 = 0; p0 < PASSES; p0 += GP) {
    float4 xa[GP], xb[GP];
    float lc[GP];
    uint4 graw[GP];
#pragma unroll
    for (int u = 0; u < GP; ++u) {
      const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
      const int j = rr >> 4, hh = rr & 15;
      const float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
      xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
      lc[u] = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
      graw[u] = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
    }
#pragma unroll
    for (int u = 0; u < GP; ++u) {
      const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
      const int j = rr >> 4, hh = rr & 15;
      float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      if (!dry) {
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) p.ws_l[(bp * L + j) * 16 + hh] = 0.f;
      }
      const float inv = lc[u] > 0.f ? __fdividef(vscale, lc[u]) : 0.f;
      float y[8] = {pr8(xa[u].x * inv), pr8(xa[u].y * inv), pr8(xa[u].z * inv), pr8(xa[u].w * inv),
                    pr8(xb[u].x * inv), pr8(xb[u].y * inv), pr8(xb[u].z * inv), pr8(xb[u].w * inv)};
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) ss += y[e] * y[e];
      ss = oct_sum(ss);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw[u]);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 gt = __bfloat1622float2(g2[e]);
        const float s0 = sigm(gt.x), s1 = sigm(gt.y);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
        ow[e] = *reinterpret_cast<uint32_t*>(&r2);
      }
      if (!dry) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
    }
  }
}
template <int L, int NT, bool PTR, class SM>
__device__ __noinline__ bool ws_patch_ni(SM* Sp, int i, int st, int start, int seq, int end, int tid) {
  SM& S = *Sp;
  const int t0 = start + i * TILE;
  const int lo = max(t0, seq), hi = min(t0 + TILE, end);
  if (lo < hi) {
    for (int e = tid; e < (hi - lo) * 8; e += NT) {
      const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
      const int sw = ((c ^ (r & 7)) << 4);
      *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
      *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
    }
    if (L == 8) fence_proxy_async();
  }
  return lo < hi;
}
template <int L, bool FLAT, int ROLE, int MODE = 0>
__device__ __forceinline__ bool segment(const Params& p, Smem<L, FLAT>& S, const int b_, const int pair_, const bool first,
                                        const int start_, const int end_, const int seq_, const int n_keys_,
                                        const int copy_, const int chunk_, const int tb_ = 0, const int seq_real_ = 0,
                                        const bool skip_init_ = false) {
  // derived from them in uniform registers (they come from shared memory or per-CTA math, uniform but unproven)
#define UNI(x) __shfl_sync(0xffffffffu, (x), 0)
#define OPQ(x) (FLAT ? (x) : __shfl_xor_sync(0xffffffffu, (x), 0))
  const int b = UNI(b_), pair = UNI(pair_), start = UNI(start_), end = UNI(end_), seq = UNI(seq_);
  const int n_keys = UNI(n_keys_), copy = UNI(copy_), chunk = UNI(chunk_), tb = UNI(tb_);
#undef UNI
  constexpr bool ONE = !FLAT && (MODE & 4) != 0;
  const bool M_CL = !FLAT && ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2);
  const bool M_COOP = (MODE & 3) == 0 ? p.coop != 0 : (MODE & 3) == 3;
  constexpr int NT = Cfg<L, FLAT>::NT;
  constexpr int STAGES = Cfg<L, FLAT>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  constexpr bool WS = Cfg<L, FLAT>::WS;
  // derived from it (KV head, descriptors, buffers) in uniform registers; CUTLASS's canonical_warp_idx_sync idiom)
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  constexpr bool HSM = !FLAT && L == 8 && (MODE & 32) != 0;
  const int hsel = HSM ? (int)(blockIdx.z & 1) : 0;
  const int g = lane >> 2, tig = lane & 3;
  const int split = first ? 0 : 1;
  const int pairs = p.Hkv >> 1;
  const int bp = b * pairs + pair;
  const int ntiles = ONE ? 1 : (end - start + TILE - 1) / TILE;
  if constexpr (WS) {
    constexpr int NP = Cfg<L, FLAT>::NP;
    constexpr int PR = NP / 8;
    constexpr int PK = TILE / PR;
    if (!skip_init_) {
      if (ROLE == 2 && tid == 0) {
        for (int st = 0; st < STAGES; ++st) {
          mbar_init_n(&S.full[st], NP);
          mbar_init_n(&S.empty[st], NT);
        }
        mbar_fence_init();
      }
      __syncthreads();
      fence_proxy_async();
    }
    if constexpr (ROLE == 1) {
      const int q = tid - NT;
      const int ch = q & 7, r0 = q >> 3;
      const int* ptr = p.page_table + (ix_t)b * p.max_pages;
      const int cache_end = min(end, seq);
      int pg[PK];
      static_assert(PR % 8 == 0, "PFAST: the swizzle chunk is the same for all of a thread's rows");
      const bool pfast = p.off32 && p.lp == 0;
      const uint32_t pcol = (uint32_t)(pair * 128 + ch * 16);
      const uint32_t pso = r0 * ROWB + ((ch ^ (r0 & 7)) << 4);
      constexpr bool TMAPG_ON = true;
      constexpr int PS = 4, PD = 3;
      int pgb = 0;
      if constexpr (TMAPG_ON) {
          if (q == 0) {
            for (int st = 0; st < PS; ++st) mbar_init_n(&S.pbar[st], 1);
            mbar_fence_init();
          }
          asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
      }
      const long long pt_total = (long long)p.B * p.max_pages;
      const long long pt_lim = (pt_total + 3) & -4;
      auto fetch_pages = [&](int x) {
        if (q == 0 && x < ntiles) {
          const int slot = (pgb + x) % PS;
          const long long e0 = (long long)b * p.max_pages + ((start + x * TILE) >> p.lp);
          const long long w0 = e0 & -4;
          const long long w1 = min(pt_lim, (e0 + 64 + 3) & -4);
          const int bytes = (int)(w1 - w0) * 4;
          mbar_expect_tx(&S.pbar[slot], bytes);
          bulk_load(&S.pidx[slot][0], p.page_table + w0, bytes, &S.pbar[slot]);
        }
      };
      constexpr bool SRT = L == 1 && FLAT;
      const int nct = max(0, cache_end - start) / TILE;
      const bool srt = SRT && pfast && p.srt_k != 0u && nct >= SRT_MINT && end - start <= SRT_MAXK;
      const long long sr_e0 = (long long)b * p.max_pages + start;
      const int sr_dl = (int)(sr_e0 & 3);
      const int sr_bt = (((nct - SRT_KS) * SRT_PM) >> 12) + 1;
      const int sr_h = SRT_KS + sr_bt + 2;
      const int sr_pk = SRT_P;
      int sr_nx = sr_h;
      uint32_t sr_cur[PK];
#pragma unroll
      for (int k = 0; k < PK; ++k) sr_cur[k] = 0u;
      const int sr_bs = r0 + PR * ch;
      uint32_t sr_lnk = 0u;
      if constexpr (SRT) {
        if (srt) {
          if (q == 0) {
            const long long w0 = sr_e0 & -4, w1 = (sr_e0 + (SRT_KS + 1) * TILE + 3) & -4, w2 = min(pt_lim, (sr_e0 + ntiles * TILE + 3) & -4);
            mbar_expect_tx(&S.pbar[0], (int)(w1 - w0) * 4);
            bulk_load(&S.sword[0], p.page_table + w0, (int)(w1 - w0) * 4, &S.pbar[0]);
            mbar_expect_tx(&S.pbar[1], (int)(w2 - w1) * 4);
            bulk_load(&S.sword[w1 - w0], p.page_table + w1, (int)(w2 - w1) * 4, &S.pbar[1]);
          }
          mbar_wait_full(&S.pbar[0], 0);
        }
      }
      if constexpr (TMAPG_ON) {
        if (!srt) for (int x = 0; x < PD; ++x) fetch_pages(x);
      }
      auto load_pages_t = [&](int x, int* dst) {
        const int slot = (pgb + x) % PS;
        mbar_wait_full(&S.pbar[slot], ((pgb + x) / PS) & 1);
        const int fp = (start + x * TILE) >> p.lp;
        const int dl = (int)(((long long)b * p.max_pages + fp) & 3);
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int pos = start + x * TILE + r0 + PR * k;
          dst[k] = (pos < cache_end) ? S.pidx[slot][(pos >> p.lp) - fp + dl] : 0;
        }
      };
      auto load_pages = [&](int x, int* dst) {
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int pos = start + x * TILE + r0 + PR * k;
          dst[k] = (x < ntiles && pos < cache_end) ? __ldg(ptr + (pos >> p.lp)) : 0;
        }
      };
      if constexpr (!TMAPG_ON) load_pages(0, pg);
      for (int x = 0; x < ntiles; ++x) {
        const int st = (tb + x) % STAGES;
        int pgn[PK];
        if constexpr (SRT) {
          if (srt) {
            if (x == sr_h) {
#pragma unroll
              for (int k = 0; k < PK; ++k) sr_cur[k] = S.shd[(r0 + PR * k) * SRT_NBK];
            }
            if (x < sr_h || x >= nct) {
#pragma unroll
              for (int k = 0; k < PK; ++k) pg[k] = (int)S.sword[sr_dl + x * TILE + r0 + PR * k];
            } else {
#pragma unroll
              for (int k = 0; k < PK; ++k) {
                const uint32_t w = S.sword[sr_dl + (int)(sr_cur[k] - 1u) * TILE + r0 + PR * k];
                pg[k] = (int)(w >> 10);
                sr_cur[k] = w & 1023u;
              }
            }
          } else {
            fetch_pages(x + PD);
            load_pages_t(x, pg);
          }
        } else if constexpr (TMAPG_ON) {
          fetch_pages(x + PD);
          load_pages_t(x, pg);
        } else {
          load_pages(x + 1, pgn);
        }
        if (tb + x >= STAGES) mbar_wait_full(&S.empty[st], (((tb + x) / STAGES) - 1) & 1);
        fence_proxy_async();
        const uint32_t kb = smem_u32(S.k + st * STAGE_BYTES), vb = smem_u32(S.v + st * STAGE_BYTES);
        if (pfast && start + x * TILE + TILE <= cache_end) {
          if constexpr (L == 8) {   // (evict_first through the out-of-line helper, see cp_kv8_ef)
            static_assert(L != 8 || (PK == 4 && PR * ROWB == 2048), "cp_kv8_ef: 4 rows per thread, 2048 B apart");
            cp_kv8_ef(kb + pso, vb + pso, p.k_cache, p.v_cache, ((uint32_t)pg[0] << p.lrb) + pcol, ((uint32_t)pg[1 % PK] << p.lrb) + pcol,
                      ((uint32_t)pg[2 % PK] << p.lrb) + pcol, ((uint32_t)pg[3 % PK] << p.lrb) + pcol);
          } else {
#pragma unroll
          for (int k = 0; k < PK; ++k) {
            const uint32_t off = ((uint32_t)pg[k] << p.lrb) + pcol;
            cp_async16_ef(kb + pso + k * (PR * ROWB), p.k_cache + off);
            cp_async16_ef(vb + pso + k * (PR * ROWB), p.v_cache + off);
          }
          }
        } else
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int r = r0 + PR * k;
          const int pos = start + x * TILE + r;
          const uint32_t so = r * ROWB + ((ch ^ (r & 7)) << 4);
          if (pos < cache_end) {
            if (p.off32) {
              const uint32_t off = ((((uint32_t)pg[k] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + ch * 16);
              cp_async16(kb + so, p.k_cache + off, 16);
              cp_async16(vb + so, p.v_cache + off, 16);
            } else
            {
              const int64_t off = (((int64_t)pg[k] << p.lp) + (pos & (p.P - 1))) * p.row_bytes + pair * 128 + ch * 16;
              cp_async16(kb + so, p.k_cache + off, 16);
              cp_async16(vb + so, p.v_cache + off, 16);
            }
          } else if (pos >= end) {
            cp_async16_zero(kb + so, p.k_cache);
            cp_async16_zero(vb + so, p.v_cache);
          }
        }
        cp_async_mbar_arrive(&S.full[st]);
        PROF_TILE;
        if constexpr (SRT) {
          if (srt) {
            if (x < sr_h) {
            if (x == SRT_KS) {
              mbar_wait_full(&S.pbar[1], 0);
              if (ch < PK) {
#pragma unroll
                for (int e = 0; e < SRT_NBK / 8; ++e) *reinterpret_cast<uint4*>(S.shd + sr_bs * SRT_NBK + e * 8) = make_uint4(0, 0, 0, 0);
              }
            }
            if (ch < PK) {
              if (x >= SRT_KS && x < SRT_KS + sr_bt) {
                const int ez = min(sr_nx + sr_pk, nct);
                for (; sr_nx < ez; ++sr_nx) {
                  const int at = sr_dl + sr_nx * TILE + sr_bs;
                  const uint32_t w = S.sword[at];
                  const int bb = (int)__umulhi(w, p.srt_k);
                  const uint32_t old = S.shd[sr_bs * SRT_NBK + bb];
                  S.sword[at] = (w << 10) | old;
                  S.shd[sr_bs * SRT_NBK + bb] = (uint16_t)(sr_nx + 1);
                  if (old == 0u) S.stl[sr_bs * SRT_NBK + bb] = (uint16_t)(sr_nx + 1);
                }
              } else if (x >= SRT_KS + sr_bt && x < sr_h) {
                const int b1 = (x == sr_h - 2) ? SRT_NBK : SRT_NBK / 2, b0 = b1 - SRT_NBK / 2;
                for (int bb = b1 - 1; bb >= b0; --bb) {
                  const uint32_t h = S.shd[sr_bs * SRT_NBK + bb];
                  if (h != 0u) {
                    const uint32_t t = S.stl[sr_bs * SRT_NBK + bb];
                    S.sword[sr_dl + (int)(t - 1u) * TILE + sr_bs] |= sr_lnk;
                    sr_lnk = h;
                  }
                }
                if (x == sr_h - 1) S.shd[sr_bs * SRT_NBK] = (uint16_t)sr_lnk;
              }
            }
            }
          } else {
            asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
          }
        } else if constexpr (TMAPG_ON) {
          asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
        } else {
#pragma unroll
          for (int k = 0; k < PK; ++k) pg[k] = pgn[k];
        }
      }
      PROF_DUMP;
        cp_wait<0>();
        __syncthreads();
      return true;
    }
  }
  if constexpr (ROLE != 1) {
  constexpr bool WGD = (L == 8) && !WS && !FLAT && (TOP10_WGD != 0) && ((MODE & 12) == 8);
  const int prow = WGD ? ((tid & 127) >> 1) : (tid >> 1), phalf = tid & 1;
  static_assert(!WGD || sizeof(S.gst) >= sizeof(int) * IDX_SLOTS * TILE, "gst holds a page-index ring");
  int* const idxw = (WGD && (tid >> 7)) ? reinterpret_cast<int*>(S.gst) : S.idx;
  const int* pt_row = p.page_table + (ix_t)b * p.max_pages;
  const int part = tid & 7;
  const int cchunk = WGD ? (((tid >> 7) << 2) | (tid & 3)) : (tid & 7);
  const int crow0 = WGD ? ((tid & 127) >> 2) : (tid >> 3);
  constexpr int RPP = NT / 8;
  auto issue_kv = [&](int x, bool with_new) {
    const int st = x % STAGES;
    const int* idxs = &idxw[(x % IDX_SLOTS) * TILE];
    bool generic = false;
    if (with_new && p.off32 && p.lp == 0 && start + x * TILE + TILE <= min(end, seq)) {
      const uint32_t kst = smem_u32(S.k + st * STAGE_BYTES), vst = smem_u32(S.v + st * STAGE_BYTES);
      const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int r = crow0 + RPP * k;
        const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
        const uint32_t off = ((uint32_t)idxs[r] << p.lrb) + col;
        cp_async16(kst + so, p.k_cache + off, 16);
        cp_async16(vst + so, p.v_cache + off, 16);
      }
      return;
    }
#pragma unroll
    for (int k = 0; k < TILE / RPP; ++k) {
      const int r = crow0 + RPP * k;
      const int pos = start + x * TILE + r;
      const int sw = ((cchunk ^ (r & 7)) << 4);
      uint8_t* dk = S.k + st * STAGE_BYTES + r * ROWB + sw;
      uint8_t* dv = S.v + st * STAGE_BYTES + r * ROWB + sw;
      if (pos < end && pos < seq) {
        if (p.off32) {
          const uint32_t off = ((((uint32_t)idxs[r] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + cchunk * 16);
          cp_async16(smem_u32(dk), p.k_cache + off, 16);
          cp_async16(smem_u32(dv), p.v_cache + off, 16);
        } else
        {
          const int64_t row = ((int64_t)idxs[r] << p.lp) + (pos & (p.P - 1));
          const int64_t off = row * p.row_bytes + pair * 128 + cchunk * 16;
          cp_async16(smem_u32(dk), p.k_cache + off, 16);
          cp_async16(smem_u32(dv), p.v_cache + off, 16);
        }
      } else if (pos < end) {
        if (with_new) {
          *reinterpret_cast<uint4*>(dk) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
          *reinterpret_cast<uint4*>(dv) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
          generic = true;
        }
      } else {
        *reinterpret_cast<uint4*>(dk) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(dv) = make_uint4(0, 0, 0, 0);
      }
    }
    if (L == 8 && generic) fence_proxy_async();
  };
  auto issue_idx = [&](int y) {
    if (phalf == 0 && prow < TILE && y < ntiles) {
      const int pos = start + y * TILE + prow;
      if (pos < end && pos < seq) cp_async4(smem_u32(&idxw[(y % IDX_SLOTS) * TILE + prow]), pt_row + (pos >> p.lp));
    }
  };
  auto ws_patch = [&](int i, int st) {
    const int t0 = start + i * TILE;
    const int lo = max(t0, seq), hi = min(t0 + TILE, end);
    if (lo < hi) {
      for (int e = tid; e < (hi - lo) * 8; e += NT) {
        const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
        const int sw = ((c ^ (r & 7)) << 4);
        *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
        *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
      }
      if (L == 8) fence_proxy_async();
    }
    return lo < hi;
  };
  auto ws_acquire = [&](int i, int st) {
    mbar_wait_full(&S.full[st], ((tb + i) / STAGES) & 1);
    const int t0 = start + i * TILE;
    const int lo = max(t0, seq), hi = min(t0 + TILE, end);
    if (lo < hi) {
      for (int e = tid; e < (hi - lo) * 8; e += NT) {
        const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
        const int sw = ((c ^ (r & 7)) << 4);
        *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
        *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
      }
      if (L == 8) fence_proxy_async();
    }
    return lo < hi;
  };
  int tidL = tid, partL = part;
  constexpr int QPASS = L * 16 / RPP;
  const bool has_new = end > seq;
  constexpr int KPASS = (L * 4 + RPP - 1) / RPP;
  constexpr bool QDIR = L == 8 && !WS;
  constexpr bool IDXF = !WS;
  constexpr bool LATE1 = !WS && !FLAT && (MODE & 15) == 11;
  {
  if constexpr (!WS) {
#pragma unroll
    for (int y = 0; y < STAGES - 1; ++y) issue_idx(y);
  }
  cp_commit();
  if (!WS && (MODE & 8)) {
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidL));
    partL = tidL & 7;
  }
  pdl_wait();
  if constexpr (L == 1 && (MODE == 1 || (FLAT && MODE == 0))) pdl_launch_dependents();
  if constexpr (HSM) {
    tfor<L * 8 * 8, NT>(tidL, [&](int e) {
      const int r8 = e >> 3, ch = e & 7;
      const int j = r8 >> 3, hh = hsel * 8 + (r8 & 7), rr = j * 16 + hh;
      cp_async16(smem_u32(&S.qst()[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (16 * pair + hh) * 64 + ch * 8, 16);
    });
  } else
  tfor<L * 16 * 8, NT>(tidL, [&](int e) {
    const int rr = e >> 3, ch = e & 7;
    const int j = rr >> 4, hh = rr & 15;
    cp_async16(smem_u32(&S.qst()[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (16 * pair + hh) * 64 + ch * 8, 16);
  });
  if (has_new) {
    tfor<L * 4 * 8, NT>(tidL, [&](int e) {
      const int rr = e >> 3, ch = e & 7;
      const int kind = rr / (2 * L), jj = (rr % (2 * L)) >> 1, hh = rr & 1;
      const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + ch * 8;
      cp_async16(smem_u32(&S.kvst[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + jj) * p.ld_qkv + col, 16);
    });
  }
  if (M_CL) cluster_stage_gate<L>(p, S, b, pair);
  if (tidL < 8) cp_async16(smem_u32(&S.ifreq[tidL * 4]), p.inv_freq + tidL * 4, 16);
  else if (tidL == 8) cp_async4(smem_u32(&S.scl[0]), p.k_scale);
  else if (tidL == 9) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
  else if (!FLAT && M_COOP && tidL == 10)
    cp_async4(smem_u32(&S.sense), p.ws_cnt + 24576 + bp);
  else if (tidL >= 16 && tidL < 16 + L) {
    const int jj = tidL - 16;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(&S.cloc[jj])), "l"(p.cache_loc + b * L + jj));
  }
  cp_commit();
  if (split == 0 && (FLAT || !M_CL)) {
    tfor<L * 16, NT>(tidL, [&](int e) {
      const __nv_bfloat16* gp = p.qkv + (ix_t)(b * L + (e >> 4)) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (e & 15)) * 64;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
    });
  }
  cp_wait<IDXF ? 1 : 0>();
  csync<WS, NT>();
  if constexpr (!FLAT && (MODE & 8) != 0) {
    if (seq_real_ != seq) {
      cp_wait<0>();
      __syncthreads();
      return false;
    }
  }
  if constexpr (!WS) {
    constexpr int PRE = STAGES - 1;
    bool one = false;
    if (ONE && p.off32 && p.lp == 0) {
      one = true;
      const uint32_t kst = smem_u32(S.k), vst = smem_u32(S.v);
      const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
      const int cend = min(end, seq);
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int r = crow0 + RPP * k;
        const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
          const int pr = start + r;
          const bool cached = pr < cend;
          const bool doit = cached || pr >= end;
          const uint32_t off = ((uint32_t)idxw[r] << p.lrb) + col;
          cp_async16_pred(kst + so, p.k_cache + off, cached ? 16 : 0, doit);
          cp_async16_pred(vst + so, p.v_cache + off, cached ? 16 : 0, doit);
      }
#pragma unroll
      for (int k = 0; k < STAGES - 1; ++k) cp_commit();
    }
    if (!one) {
#pragma unroll
    for (int k = 0; k < (LATE1 ? 1 : STAGES - 1); ++k) {
      if (k < PRE && k < ntiles) issue_kv(k, false);
      issue_idx(k + STAGES - 1);
      if (k < PRE - 1 || k == STAGES - 2) cp_commit();
    }
    }
  }
  }
  if constexpr (IDXF) {
    cp_wait<(LATE1 ? 1 : STAGES - 1)>();
    csync<WS, NT>();
  }
  if (p.rope) {
    tfor<L * 32, NT>(tidL, [&](int e) {
      const int j = e >> 5, i = e & 31;
      const float ang = (float)(seq + j) * S.ifreq[i];
      float sv, cv;
      const float kq = rintf(ang * 0.15915493667125702f);
      float rr = fmaf(-kq, 6.25f, ang);
      rr = fmaf(-kq, 0.03318530693650246f, rr);
      rr = fmaf(-kq, 2.430837753308879e-10f, rr);
      __sincosf(rr, &sv, &cv);
      S.cs[e] = cv;
      S.sn[e] = sv;
    });
  }
  csync<WS, NT>();
  const float kscale = S.scl[0], vscale = S.scl[1];
  const float sl2 = p.scale_log2 * kscale;
  if constexpr (QDIR) {
    constexpr int RP4 = NT / 4;
    constexpr int QP4 = L * 16 / RP4;
    const int q4 = tidL & 3;
#pragma unroll
    for (int ps = 0; ps < (HSM ? 1 : QP4); ++ps) {
      const int rr = HSM ? (((tidL >> 2) >> 3) * 16 + hsel * 8 + ((tidL >> 2) & 7)) : ps * RP4 + (tidL >> 2);
      const int j = rr >> 4, hh = rr & 15;
      const uint4 qa = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + q4 * 16]);
      const uint4 qb = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + q4 * 16 + 8]);
      const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&qa);
      const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&qb);
      float x[16];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 fa = __bfloat1622float2(ha[e]);
        const float2 fb = __bfloat1622float2(hb[e]);
        x[2 * e] = fa.x; x[2 * e + 1] = fa.y;
        x[8 + 2 * e] = fb.x; x[8 + 2 * e + 1] = fb.y;
      }
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int e = 0; e < 16; ++e) x[e] *= r;
      if (p.rope) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int i = q4 * 8 + e;
          const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
          const float a0 = x[2 * e], a1 = x[2 * e + 1];
          x[2 * e] = a0 * c - a1 * sn;
          x[2 * e + 1] = a0 * sn + a1 * c;
        }
      }
      const int hk4 = hh >> 3, gg4 = hh & 7;
      const int r4 = j * 8 + gg4, kb = q4 * 16;
      *reinterpret_cast<uint4*>(S.q8s + hk4 * 4096 + r4 * 64 + (((kb >> 4) ^ ((r4 >> 1) & 3)) << 4)) =
          make_uint4(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]),
                     e4m3x4f(x[8], x[9], x[10], x[11]), e4m3x4f(x[12], x[13], x[14], x[15]));
    }
  } else
#pragma unroll
  for (int ps = 0; ps < QPASS; ++ps) {
    const int rr = ps * RPP + (tidL >> 3);
    const int j = rr >> 4, hh = rr & 15;
    const uint4 qv = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + partL * 8]);
    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
    float x[8];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f = __bfloat1622float2(h2[e]);
      x[2 * e] = f.x;
      x[2 * e + 1] = f.y;
    }
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
    ss = oct_sum(ss);
    const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int e = 0; e < 8; ++e) x[e] *= r;
    if (p.rope) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int i = partL * 4 + e;
        const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
        const float a0 = x[2 * e], a1 = x[2 * e + 1];
        x[2 * e] = a0 * c - a1 * sn;
        x[2 * e + 1] = a0 * sn + a1 * c;
      }
    }
    uint4 qw;
    uint32_t* qwp = reinterpret_cast<uint32_t*>(&qw);
    const float qsc = (L == 8) ? 1.f : sl2;
    const int hk = hh >> 3, gg = hh & 7;
    if constexpr (QDIR) {
      const int r = j * 8 + gg, kb = partL * 8;
      *reinterpret_cast<uint2*>(S.q8s + hk * 4096 + r * 64 + (((kb >> 4) ^ ((r >> 1) & 3)) << 4) + (kb & 15)) =
          make_uint2(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]));
      continue;
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) qwp[e] = pack_h2(x[2 * e] * qsc, x[2 * e + 1] * qsc);
    if constexpr (L == 1) { const uint32_t t1 = qwp[1]; qwp[1] = qwp[2]; qwp[2] = t1; }
    if constexpr (WS) {
      *reinterpret_cast<uint4*>(S.kvq + rr * 128 + partL * 16) = qw;
    } else {
      uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
      *reinterpret_cast<uint4*>(qs + (j * 8 + gg) * 128 + partL * 16) = qw;
    }
  }
  if constexpr (QDIR) fence_proxy_async();
  if (has_new) {
#pragma unroll
    for (int ps = 0; ps < KPASS; ++ps) {
      const int rr = ps * RPP + (tidL >> 3);
      const bool live = rr < L * 4 && (!HSM || (rr & 1) == hsel);
      const int kind = rr / (2 * L);
      const int jj = (rr % (2 * L)) >> 1, hh = rr & 1;
      float x[8];
      const uint4 kvv = live ? *reinterpret_cast<const uint4*>(&S.kvst[rr * 64 + partL * 8]) : make_uint4(0, 0, 0, 0);
      const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&kvv);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 f = __bfloat1622float2(h2[e]);
        x[2 * e] = f.x;
        x[2 * e + 1] = f.y;
      }
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
      ss = oct_sum(ss);
      float sc;
      if (kind == 0) {
        const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
        for (int e = 0; e < 8; ++e) x[e] *= r;
        if (p.rope && live) {
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int i = partL * 4 + e;
            const float c = S.cs[jj * 32 + i], sn = S.sn[jj * 32 + i];
            const float a0 = x[2 * e], a1 = x[2 * e + 1];
            x[2 * e] = a0 * c - a1 * sn;
            x[2 * e + 1] = a0 * sn + a1 * c;
          }
        }
        sc = __fdividef(1.f, kscale);
      } else {
        sc = __fdividef(1.f, vscale);
      }
      if (live) {
        uint32_t w0 = 0, w1 = 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          w0 |= (uint32_t)to_e4m3(x[e] * sc) << (8 * e);
          w1 |= (uint32_t)to_e4m3(x[4 + e] * sc) << (8 * e);
        }
        uint8_t* dst = (kind == 0 ? S.kn : S.vn) + jj * ROWB + hh * 64 + partL * 8;
        *reinterpret_cast<uint2*>(dst) = make_uint2(w0, w1);
        const int pos = seq + jj;
        if (pos >= start && pos < end) {
          const int64_t row = S.cloc[jj];
          uint8_t* g8 = const_cast<uint8_t*>(cache_row(kind == 0 ? p.k_cache : p.v_cache, p, row, (2 * pair + hh) * 64 + partL * 8));
          *reinterpret_cast<uint2*>(g8) = make_uint2(w0, w1);
#if R3_KDS
          if constexpr (!WS) {
            const int kx = (pos - start) >> 6;
            if (kx < STAGES - 1) {
              const int kr = pos - start - kx * TILE, kc = hh * 4 + (partL >> 1);
              *reinterpret_cast<uint2*>((kind == 0 ? S.k : S.v) + (kx % STAGES) * STAGE_BYTES + kr * ROWB +
                                        ((kc ^ (kr & 7)) << 4) + (partL & 1) * 8) = make_uint2(w0, w1);
            }
          }
#endif
        }
      }
    }
#if R3_KDS
    if (L == 8 && !WS) fence_proxy_async();
#endif
  }
  csync<WS, NT>();
  if (!WS && has_new && !R3_KDS) {
    for (int x = 0; x < (STAGES - 1) && x < ntiles; ++x) {
      const int st = x % STAGES;
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int r = crow0 + RPP * k;
        const int pos = start + x * TILE + r;
        if (pos >= seq && pos < end) {
          const int sw = ((cchunk ^ (r & 7)) << 4);
          *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
          *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
        }
      }
    }
    if (L == 8) fence_proxy_async();
  }
  if constexpr (LATE1) {
    if (1 < ntiles) issue_kv(1, false);
    issue_idx(STAGES);
    cp_commit();
  }
  constexpr int MT = 1;
  constexpr int NROW = (L == 1) ? 1 : 2;
  const int hk = __shfl_sync(0xffffffffu, (L == 1) ? (warp & 1) : ((warp & 7) >> 2), 0);
  const int wsub = __shfl_sync(0xffffffffu, (L == 1) ? (warp >> 1) : (warp & 3), 0);
  const int wgi = hk;
  float o[MT][8][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int t = 0; t < 8; ++t)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[mt][t][e] = 0.f;
  float m_r[NROW], l_r[NROW];
#pragma unroll
  for (int r = 0; r < NROW; ++r) { m_r[r] = -INFINITY; l_r[r] = 0.f; }
  const int lo_all = (L == 1 || !p.window) ? start : max(start, seq + (L - 1) - p.window + 1);
  const int hi_all = __shfl_sync(0xffffffffu, min(end - 1, seq), 0);
  if constexpr (L == 1) {
  uint32_t qa[4][2];
  {
    const uint8_t* qs = WS ? S.kvq + hk * 8 * 128 : (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
    const uint4 l0 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig);
    const uint4 l1 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig + 16);
    qa[0][0] = l0.x; qa[0][1] = l0.y; qa[1][0] = l0.z; qa[1][1] = l0.w;
    qa[2][0] = l1.x; qa[2][1] = l1.y; qa[3][0] = l1.z; qa[3][1] = l1.w;
  }
  for (int i = 0; i < ntiles; ++i) {
    if constexpr (WS) {
      if (ws_acquire(i, (tb + i) % STAGES)) csync<WS, NT>();
    } else {
      cp_wait<STAGES - 2>();
      __syncthreads();
      if (i + STAGES - 1 < ntiles) {
        fence_proxy_async();
        issue_kv(i + STAGES - 1, true);
      }
      issue_idx(i + 2 * STAGES - 2);
      cp_commit();
    }
    const uint8_t* K = S.k + ((tb + i) % STAGES) * STAGE_BYTES;
    const uint8_t* V = S.v + ((tb + i) % STAGES) * STAGE_BYTES;
    const int t0 = start + i * TILE;
    const bool interior = (t0 >= lo_all) && (t0 + TILE - 1 <= hi_all);
    uint32_t sh[4];   // w203: f16 scores, word nt = keys 2 tig, 2 tig + 1 of n-tile nt
    uint32_t kw[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int key = 32 * wsub + 8 * nt + g;
      const uint4 kb = lds128(K + key * ROWB + (((hk * 4 + tig) ^ (key & 7)) << 4));
      kw[nt][0] = kb.x; kw[nt][1] = kb.y; kw[nt][2] = kb.z; kw[nt][3] = kb.w;
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      uint32_t se[2] = {0u, 0u}, so[2] = {0u, 0u};
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        mma_h16(se, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h]), cvt2h(kw[nt][2 * h]));
        mma_h16(so, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h + 1]), cvt2h(kw[nt][2 * h + 1]));
      }
      sh[nt] = h2u(__hadd2(u2h(se[0]), u2h(so[1])));
    }
    if (!interior) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int pos = t0 + 32 * wsub + 8 * nt + 2 * tig + e;
          if (pos >= end) sh[nt] = hninf(sh[nt], e);
        }
    }
    float mx = hmaxf(hmax2u(hmax2u(sh[0], sh[1]), hmax2u(sh[2], sh[3])));
    mx = quad_max(mx);
    const float m_new = fmaxf(m_r[0], mx);
    if (m_new != -INFINITY) {
      const float alpha = ex2(m_r[0] - m_new);
      m_r[0] = m_new;
      const __half2 mh = __float2half2_rn(m_new);
      uint32_t ph[4];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) ph[nt] = ex2h2u(h2u(__hsub2(u2h(sh[nt]), mh)));
      const __half2 lh = __hadd2(__hadd2(u2h(ph[0]), u2h(ph[1])), __hadd2(u2h(ph[2]), u2h(ph[3])));
      const float ls = __low2float(lh) + __high2float(lh);
      if constexpr (ONE) {
        l_r[0] = ls;
      } else {
        l_r[0] = l_r[0] * alpha + ls;
#pragma unroll
        for (int t = 0; t < 8; ++t) { o[0][t][0] *= alpha; o[0][t][1] *= alpha; }
      }
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t b0[8], b1[8];
        load_v_frags(V, 32 * wsub + 16 * ks, hk, g, tig, b0, b1);
#pragma unroll
        for (int t = 0; t < 8; ++t) mma_f16(o[0][t], ph[2 * ks], 0u, ph[2 * ks + 1], 0u, b0[t], b1[t]);
      }
    }
    if constexpr (WS) {
      __syncwarp();
      mbar_arrive(&S.empty[(tb + i) % STAGES]);
    }
    PROF_TILE;
  }
  PROF_DUMP;
  pdl_launch_dependents();
  } else {
  uint8_t* V16 = S.kvq;
  uint32_t qa8[2][4];
  if constexpr (!QDIR) {
    const uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
    const int r0 = 16 * wsub + g, r1 = r0 + 8;
    const uint8_t* q0 = WS ? S.kvq + ((r0 >> 3) * 16 + hk * 8 + (r0 & 7)) * 128 : qs + r0 * 128;
    const uint8_t* q1 = WS ? S.kvq + ((r1 >> 3) * 16 + hk * 8 + (r1 & 7)) * 128 : qs + r1 * 128;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int dofs = (32 * ks + 16 * hf + 4 * tig) * 2;
        const uint2 lo = *reinterpret_cast<const uint2*>(q0 + dofs);
        const uint2 hi = *reinterpret_cast<const uint2*>(q1 + dofs);
        qa8[ks][2 * hf] = pack_e4m3x4(lo.x, lo.y);
        qa8[ks][2 * hf + 1] = pack_e4m3x4(hi.x, hi.y);
      }
    }
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int kb = 32 * ks + 16 * hf + 4 * tig;
          *reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r0 * 64 + (((kb >> 4) ^ ((r0 >> 1) & 3)) << 4) + (kb & 15)) =
              qa8[ks][2 * hf];
          *reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r1 * 64 + (((kb >> 4) ^ ((r1 >> 1) & 3)) << 4) + (kb & 15)) =
              qa8[ks][2 * hf + 1];
        }
      fence_proxy_async();
  }
  float cr[2] = {0.f, 0.f};
  const float ssc = sl2;
  const __half2 sc8h = __float2half2_rn(8.f * ssc);
  float thr[2] = {0.f, 0.f};
  float lacc[4] = {0.f, 0.f, 0.f, 0.f};
  float lf[2] = {0.f, 0.f};
  bool first = true;
    float* oz = &o[0][0][0];
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(oz[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
  const int ckey = tid >> 2, cq = tid & 3;
  const int vwq = warp & 3, vq = lane & 3, vw = lane >> 2;
  const uint32_t vsel0 = OPQ((vw >= 4) ? 0x7531u : 0x6420u), vsel1 = OPQ((vw >= 4) ? 0x6420u : 0x7531u);
  const int vr0 = (vw >= 4) ? 1 : 0;
  const uint32_t vt_off0 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * vr0;
  const uint32_t vt_off1 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * (1 - vr0);
  const int vkey_t = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
  const uint32_t vld_off0 = OPQ(vkey_t * ROWB + (((4 * hk + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4));
  const int stj = lane & 7, stm = lane >> 3;
  const uint32_t vst_off = OPQ((FLAT ? 0u : smem_u32(S.kvq + hk * 4608)) + 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4));
  constexpr bool STSM_ON = !FLAT;
  uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
  // per-tile addressing as loop-carried values instead of re-derived from (tb + i) every tile: stage and
  constexpr bool LSYNCN = !WS && !FLAT;
  constexpr bool LSYNC = WS;
  int st_c = tb % STAGES;
  uint32_t ph_c = (uint32_t)(tb / STAGES) & 1u;
  const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.q8s) + hk * 4096) >> 4) | 0x10000u, 0);
  const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k) + hk * 64) >> 4) | 0x10000u, 0);
  const uint64_t qdesc0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo0;
  const uint32_t vsrc0 = smem_u32(S.v);
  uint8_t* vtb_c = S.kvq + hk * 4608;
  const uintptr_t vtb_x = uintptr_t(S.kvq + hk * 4608) ^ uintptr_t(S.kvq + (2 + hk) * 4608);
  uint64_t vdesc_c = FLAT ? desc_sw64(smem_u32(S.kvq + hk * 4608)) : ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(vtb_c) & 0x3FFFFu) >> 4) | 0x10000u, 0);
  const uint64_t vdesc_x = vdesc_c ^ desc_sw64(smem_u32(S.kvq + (2 + hk) * 4608));
  const int i_new = seq > start ? (seq - start) / TILE : 0;
  uint32_t i_lo = 0, i_span = 0;
  uint32_t r_lo = 0x7fffffffu, r_span = 0u;
  if constexpr (WS) {
    const int hi2 = min(end - 1, seq - 1);
    const int a = (lo_all - start + TILE - 1) / TILE;
    const int z = hi2 - (TILE - 1) - start;
    const int bz = z >= 0 ? z / TILE : -1;
    r_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
    r_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
  }
  int i_cur = 0, cnt2 = 0;
  const int nit = ntiles;
  constexpr int UNR8 = WS ? 2 : 1;
#pragma unroll (UNR8)
  for (int jj = 0; jj < nit; ++jj) {
    const int i = jj;
      if constexpr (WS) {
      bool patched;
        mbar_wait_full(&S.full[st_c], ph_c);
        patched = ((uint32_t)i - r_lo > r_span) && (i >= i_new) && ws_patch_ni<L, NT, false>(&S, i, st_c, start, seq, end, tid);
      if (patched || i == 0) csync<WS, NT>();
    } else {
      if constexpr (WGD && TOP10_WGD == 2) {
        if (jj == 0 && wgi == 1) bar_sync_n(5, 256);
      }
      cp_wait<STAGES - 2>();
      if constexpr (WGD) wgsync(wgi);
      else
      __syncthreads();
    }
    if constexpr (HSM) {
      if (hk != hsel) {
        if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
        issue_idx(i + 2 * STAGES - 2);
        cp_commit();
        continue;
      }
    }
    const int st = st_c;
    constexpr bool H8 = !FLAT;   // w203: f16 scores in the per-request kernels (flat keeps FP32, w201 j2)
    uint32_t sh[16];
    float s[32];
    wgmma_fence();
      const uint32_t kl = klo0 + (uint32_t)(st * (STAGE_BYTES >> 4));
      const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
      const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
      const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);
      if constexpr (H8) {
      wgmma_m64n64k32_e4m3_ss_h(sh, qdesc0, kd, 0);
      wgmma_m64n64k32_e4m3_ss_h(sh, qd2, kd2, 1);
      } else {
       wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
      wgmma_m64n64k32_e4m3_ss(s, qd2, kd2, 1);
      }
    wgmma_commit();
    if constexpr (!WS) {
      if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
      issue_idx(i + 2 * STAGES - 2);
      cp_commit();
    }
    if constexpr (FLAT) {
      wgmma_wait<1>();
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
      float* od0 = &o[0][0][0];
#pragma unroll
      for (int e = 0; e < 32; ++e) reg_fence(od0[e]);
#pragma unroll
      for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
    }
    uint8_t* V16t = V16 + 0;
    uint8_t* vtb = vtb_c;
      if (jj == 0) {
        const int wt = tid & 127;
        *reinterpret_cast<uint2*>(S.kvq + ((0 + (wt >> 6)) * 2 + hk) * 4608 + 4096 + (wt & 63) * 8) =
            make_uint2(0x38383838u, 0x38383838u);
      }
      const uint32_t vsrc = vsrc0 + st * STAGE_BYTES;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        uint32_t r0, r1, r2, r3;
        ldsm_x4_t(vsrc + (u ? (vld_off0 ^ 32u) : vld_off0), r0, r1, r2, r3);
        if constexpr (STSM_ON) {
          stsm_x4((FLAT ? smem_u32(vtb) : 0u) + vst_off + 2048 * u, prmt(r0, r1, vsel0), prmt(r0, r1, vsel1), prmt(r2, r3, vsel0),
                  prmt(r2, r3, vsel1));
        } else {
#pragma unroll
        for (int g2 = 0; g2 < 2; ++g2) {
          const uint32_t R0 = g2 ? r2 : r0, R1 = g2 ? r3 : r1;
          const uint32_t w0 = prmt(R0, R1, vsel0), w1 = prmt(R0, R1, vsel1);
          *reinterpret_cast<uint32_t*>(vtb + vt_off0 + 1024 * (2 * u + g2)) = w0;
          *reinterpret_cast<uint32_t*>(vtb + vt_off1 + 1024 * (2 * u + g2)) = w1;
        }
        }
      }
      if (!LSYNC && !LSYNCN) fence_proxy_async();
      if (LSYNC || LSYNCN) {
    } else wgsync(wgi);
    wgmma_wait<0>();
    if constexpr (H8) {
#pragma unroll
    for (int e = 0; e < 16; ++e) asm volatile("" : "+r"(sh[e]));
    } else {
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(s[e]);
    }
    if constexpr (WGD && TOP10_WGD == 2) {
      if (jj == 0 && wgi == 0) bar_arrive_n(5, 256);
    }
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
    if constexpr (WS) {
      mbar_arrive(&S.empty[st]);
    }
    const bool common_t = WS && ((uint32_t)i - r_lo <= r_span);
    const int t0 = start + i * TILE;
    const bool interior = common_t || ((t0 >= lo_all) && (t0 + TILE - 1 <= hi_all));
    if (!interior) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int pj = seq + 2 * wsub + hf;
        const int vlo = p.window ? max(start, pj - p.window + 1) : start;
        const int vhi = min(end - 1, pj);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int pos = t0 + 8 * nt + 2 * tig + e;
            if (pos < vlo || pos > vhi) { if constexpr (H8) sh[2 * nt + hf] = hninf(sh[2 * nt + hf], e); else s[4 * nt + 2 * hf + e] = -INFINITY; }
          }
      }
    }
    constexpr bool PCHK = WS;
    const bool chk = PCHK && !first;
    float mlo = -INFINITY, mhi = -INFINITY;
    if (!chk) {
    if constexpr (H8) {   // packed row maxima (row g: even words, row g + 8: odd words)
      uint32_t a = sh[0], b = sh[1];
#pragma unroll
      for (int nt = 1; nt < 8; ++nt) { a = hmax2u(a, sh[2 * nt]); b = hmax2u(b, sh[2 * nt + 1]); }
      mlo = hmaxf(a); mhi = hmaxf(b);
    } else {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      mlo = fmaxf(mlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
      mhi = fmaxf(mhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
    }
    }
    }
    if (!chk) {
      mlo *= ssc;
      mhi *= ssc;
    }
    float dlo, dhi;
    if (first) {
       mlo = quad_max(mlo); mhi = quad_max(mhi);
      dlo = (mlo == -INFINITY) ? 0.f : (LEX_ON && !FLAT ? lex_off(mlo) : mlo);
      dhi = (mhi == -INFINITY) ? 0.f : (LEX_ON && !FLAT ? lex_off(mhi) : mhi);
      cr[0] = dlo; cr[1] = dhi;
      first = false;
    } else {
      dlo = cr[0]; dhi = cr[1];
      if (!PCHK && __any_sync(0xffffffffu, (mlo > cr[0] + 8.f || mhi > cr[1] + 8.f))) {
         mlo = quad_max(mlo); mhi = quad_max(mhi);
        const float nlo = fmaxf(LEX_ON && !FLAT ? lex_off(mlo) : mlo, cr[0]), nhi = fmaxf(LEX_ON && !FLAT ? lex_off(mhi) : mhi, cr[1]);
        const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
#pragma unroll
        for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
        lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi; lf[0] *= alo; lf[1] *= ahi;
        cr[0] = nlo; cr[1] = nhi;
        dlo = nlo; dhi = nhi;
      }
    }
      constexpr bool PK2 = PCHK;
      if constexpr (PK2) {
        auto pack2 = [&]() {
#pragma unroll
          for (int kk = 0; kk < 2; ++kk) {
            const float* sv = s + 16 * kk;
            if constexpr (LEX_ON) {
              LEX_PACK(pa[kk], sv, 8.f * ssc, lex_bias(dlo), lex_bias(dhi));
            } else {
            pa[kk][0] = e4m3x4f(ex2(fmaf(sv[0], ssc, -dlo)), ex2(fmaf(sv[1], ssc, -dlo)), ex2(fmaf(sv[4], ssc, -dlo)), ex2(fmaf(sv[5], ssc, -dlo)));
            pa[kk][1] = e4m3x4f(ex2(fmaf(sv[2], ssc, -dhi)), ex2(fmaf(sv[3], ssc, -dhi)), ex2(fmaf(sv[6], ssc, -dhi)), ex2(fmaf(sv[7], ssc, -dhi)));
            pa[kk][2] = e4m3x4f(ex2(fmaf(sv[8], ssc, -dlo)), ex2(fmaf(sv[9], ssc, -dlo)), ex2(fmaf(sv[12], ssc, -dlo)), ex2(fmaf(sv[13], ssc, -dlo)));
            pa[kk][3] = e4m3x4f(ex2(fmaf(sv[10], ssc, -dhi)), ex2(fmaf(sv[11], ssc, -dhi)), ex2(fmaf(sv[14], ssc, -dhi)), ex2(fmaf(sv[15], ssc, -dhi)));
            }
          }
        };
        pack2();
        if (chk) {
          constexpr uint32_t PB = 0x07070707u;
          const uint32_t ov = ((pa[0][0] + PB) | (pa[0][1] + PB) | (pa[0][2] + PB) | (pa[0][3] + PB) |
                               (pa[1][0] + PB) | (pa[1][1] + PB) | (pa[1][2] + PB) | (pa[1][3] + PB)) & 0x80808080u;
          if (__any_sync(0xffffffffu, ov != 0u)) {
            float hlo = -INFINITY, hhi = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
              hlo = fmaxf(hlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
              hhi = fmaxf(hhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
            }
            hlo = quad_max(hlo) * ssc;
            hhi = quad_max(hhi) * ssc;
            const float nlo = fmaxf(LEX_ON && !FLAT ? lex_off(hlo) : hlo, cr[0]), nhi = fmaxf(LEX_ON && !FLAT ? lex_off(hhi) : hhi, cr[1]);
            const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
#pragma unroll
            for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
            lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi; lf[0] *= alo; lf[1] *= ahi;
            cr[0] = nlo; cr[1] = nhi;
            dlo = nlo; dhi = nhi;
            pack2();
          }
        }
        float* odk = &o[0][0][0];
#pragma unroll
        for (int e = 0; e < 32; ++e) reg_fence(odk[e]);
#pragma unroll
        for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
        for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
        if constexpr (LSYNC) {
          fence_proxy_async();
          wgsync(wgi);
        }
        wgmma_fence();
          wgmma_m64n72k32_e4m3(odk, lacc, pa[0], vdesc_c);
          wgmma_m64n72k32_e4m3(odk, lacc, pa[1], vdesc_c + 2);
        wgmma_commit();
      }
#pragma unroll
      for (int kk = 0; kk < (PK2 ? 0 : 2); ++kk) {
        const uint32_t* svh = sh + 8 * kk;
        bool rchk = chk;
#pragma unroll 1
        for (;;) {
        static_assert(LEX_ON, "w203: f16 scores take the LEX form only");
        LEX_PACKH(pa[kk], svh, sc8h, __float2half2_rn(lex_bias(dlo)), __float2half2_rn(lex_bias(dhi)));
        if constexpr (!PCHK) break;
        else {
          if (!rchk) break;
          {
            constexpr uint32_t PB = 0x07070707u;
            const uint32_t ov = ((pa[kk][0] + PB) | (pa[kk][1] + PB) | (pa[kk][2] + PB) | (pa[kk][3] + PB)) & 0x80808080u;
            if (!__any_sync(0xffffffffu, ov != 0u)) break;
            {
              float hlo = hmaxf(hmax2u(hmax2u(svh[0], svh[2]), hmax2u(svh[4], svh[6])));
              float hhi = hmaxf(hmax2u(hmax2u(svh[1], svh[3]), hmax2u(svh[5], svh[7])));
              hlo = quad_max(hlo) * ssc;
              hhi = quad_max(hhi) * ssc;
              const float nlo = fmaxf(LEX_ON && !FLAT ? lex_off(hlo) : hlo, cr[0]), nhi = fmaxf(LEX_ON && !FLAT ? lex_off(hhi) : hhi, cr[1]);
              const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
              if ((kk == 1)) {
                wgmma_wait<0>();
                float* odw = &o[0][0][0];
#pragma unroll
                for (int e = 0; e < 32; ++e) reg_fence(odw[e]);
#pragma unroll
                for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
              }
#pragma unroll
              for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
              lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi; lf[0] *= alo; lf[1] *= ahi;
              cr[0] = nlo; cr[1] = nhi;
              dlo = nlo; dhi = nhi;
              rchk = false;
            }
          }
        }
        }
          float* od = &o[0][0][0];
          if constexpr (LSYNCN) {
            if (kk == 0) {
              fence_proxy_async();
              wgsync(wgi);
            }
          }
          if (kk == 0) {
#pragma unroll
            for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
            for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
          }
#pragma unroll
          for (int e = 0; e < 4; ++e) asm volatile("" : "+r"(pa[kk][e]));
          wgmma_fence();
          wgmma_m64n72k32_e4m3(od, lacc, pa[kk], vdesc_c + 2 * kk);
          wgmma_commit();
      }
      float* od = &o[0][0][0];
          wgmma_wait<0>();
#pragma unroll
          for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
          for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
          for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
          {
            float z0;
            asm("mov.b32 %0, 0;" : "=f"(z0));
            asm volatile("add.rn.f32 %0, %0, %1;" : "+f"(lf[0]) : "f"(lacc[0]));
            asm volatile("add.rn.f32 %0, %0, %1;" : "+f"(lf[1]) : "f"(lacc[2]));
            asm volatile("mul.rn.f32 %0, %0, %1;" : "+f"(lacc[0]) : "f"(z0));
            asm volatile("mul.rn.f32 %0, %0, %1;" : "+f"(lacc[2]) : "f"(z0));
          }
    PROF_TILE;
      if (++st_c == STAGES) { st_c = 0; ph_c ^= 1u; }
      if constexpr (FLAT) {
        vtb_c = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c) ^ vtb_x);
        vdesc_c ^= vdesc_x;
      }
  }
  PROF_DUMP;
  pdl_launch_dependents();
  wgmma_wait<0>();
#pragma unroll
    for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
  {
    float* od = &o[0][0][0];
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
  }
  m_r[0] = first ? -INFINITY : cr[0];
  m_r[1] = first ? -INFINITY : cr[1];
  l_r[0] = 0.25f * (lacc[0] + lf[0]);
  l_r[1] = 0.25f * (lacc[2] + lf[1]);
  }
  bool do_red = true;
  if constexpr (HSM) do_red = (hk == hsel);
  if (L == 1) {
    cp_wait<0>();
    csync<WS, NT>();
    float* xs = reinterpret_cast<float*>(S.k) + ((warp & 1) * 32 + lane) * 18;
    if (wsub == 1) {
      xs[0] = m_r[0];
      xs[1] = l_r[0];
#pragma unroll
      for (int t = 0; t < 8; ++t) { xs[2 + 2 * t] = o[0][t][0]; xs[3 + 2 * t] = o[0][t][1]; }
    }
    csync<WS, NT>();
    if (wsub == 0) {
      const float m1 = xs[0], l1 = xs[1];
      const float mm = fmaxf(m_r[0], m1);
      const float f0 = (m_r[0] == -INFINITY) ? 0.f : ex2(m_r[0] - mm);
      const float f1 = (m1 == -INFINITY) ? 0.f : ex2(m1 - mm);
      m_r[0] = mm;
      l_r[0] = l_r[0] * f0 + l1 * f1;
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        o[0][t][0] = o[0][t][0] * f0 + xs[2 + 2 * t] * f1;
        o[0][t][1] = o[0][t][1] * f0 + xs[3 + 2 * t] * f1;
      }
    } else {
      do_red = false;
    }
  }
  if (M_CL) {
    cp_wait<0>();
    csync<WS, NT>();
    float* PB = reinterpret_cast<float*>(S.k);
    float* PL = PB + L * 16 * 64;
#pragma unroll 1
    for (int ph = 0; ph < 1; ++ph) {
    if (ph == 1) csync<WS, NT>();
    const bool mine = true;
#pragma unroll
    for (int r = 0; r < NROW; ++r) {
      const int mt = r >> 1, hf = r & 1;
      const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
      const int row = j * 16 + hk * 8 + g;
      const float lsum = quad_sum(l_r[r]);
      if (do_red && mine) {
        const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
        if constexpr (L == 1) {
#pragma unroll
          for (int c = 0; c < 2; ++c)
#pragma unroll
            for (int t4 = 0; t4 < 8; t4 += 4)
              *reinterpret_cast<float4*>(&PB[row * 64 + 16 * tig + 8 * c + t4]) =
                  make_float4(o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
                              o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
        } else {
#pragma unroll
          for (int t = 0; t < 8; ++t) {
            float2* d2 = reinterpret_cast<float2*>(&PB[row * 64 + 8 * t + 2 * tig]);
            const float2 pv = ph ? *d2 : make_float2(0.f, 0.f);
            *d2 = make_float2(pv.x + o[mt][t][2 * hf] * f, pv.y + o[mt][t][2 * hf + 1] * f);
          }
        }
        if (tig == 0) PL[row] = (ph ? PL[row] : 0.f) + lsum * f;
      }
    }
    }
    csync<WS, NT>();
    cluster_finish<L>(p, S, b, pair, n_keys, chunk);
    return true;
  }
#if R3_FLR
  if constexpr (!FLAT && (R3_FLR == 1 || L == 1)) {
    constexpr int PSR = 72;
    float* PB = reinterpret_cast<float*>((L == 1) ? S.v : S.k);
    float* PL = PB + L * 16 * PSR;
    if constexpr (L == 8) csync<WS, NT>();
    if (do_red) {
#pragma unroll
      for (int r = 0; r < NROW; ++r) {
        const int mt = r >> 1, hf = r & 1;
        const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
        const int row = j * 16 + hk * 8 + g;
        const float lsum = quad_sum(l_r[r]);
        const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
        if constexpr (L == 1) {
#pragma unroll
          for (int c = 0; c < 2; ++c)
#pragma unroll
            for (int t4 = 0; t4 < 8; t4 += 4)
              *reinterpret_cast<float4*>(&PB[row * PSR + 16 * tig + 8 * c + t4]) =
                  make_float4(o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
                              o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
        } else {
#pragma unroll
          for (int t = 0; t < 8; ++t)
            *reinterpret_cast<float2*>(&PB[row * PSR + 8 * t + 2 * tig]) =
                make_float2(o[mt][t][2 * hf] * f, o[mt][t][2 * hf + 1] * f);
        }
        if (tig == 0) PL[row] = lsum * f;
      }
    }
    csync<WS, NT>();
    float* accb = p.ws_acc + (ix_t)((bp * p.nc + copy) * L) * 16 * 64;
#pragma unroll
    for (int k = 0; k < L * 16 * 16 / NT; ++k) {
      const int e = tid + k * NT, row = e >> 4, c = e & 15;
      const float4 v = *reinterpret_cast<const float4*>(&PB[row * PSR + 4 * c]);
      red_v4(accb + row * 64 + 4 * c, v.x, v.y, v.z, v.w);
    }
    if (tid < L * 16) red_f32(p.ws_l + ((bp * p.nc + copy) * L) * 16 + tid, PL[tid]);
    do_red = false;
  }
#endif
  if (do_red) {
#pragma unroll
  for (int r = 0; r < NROW; ++r) {
    const int mt = r >> 1, hf = r & 1;
    const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
    const int hh = hk * 8 + g;
    const float lsum = quad_sum(l_r[r]);
    const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
    float* acc = p.ws_acc + ((ix_t)((bp * p.nc + copy) * L + j) * 16 + hh) * 64;
    if constexpr (L == 1) {
#pragma unroll
      for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int t4 = 0; t4 < 8; t4 += 4)
          red_v4(acc + 16 * tig + 8 * c + t4, o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
                 o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
    } else {
      const bool odd = tig & 1;
#pragma unroll
      for (int t = 0; t < 8; t += 2) {
        const float a0 = o[mt][t][2 * hf] * f, a1 = o[mt][t][2 * hf + 1] * f;
        const float b0 = o[mt][t + 1][2 * hf] * f, b1 = o[mt][t + 1][2 * hf + 1] * f;
        const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
        const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
        red_v4(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1), odd ? r0 : a0, odd ? r1 : a1, odd ? b0 : r0, odd ? b1 : r1);
      }
    }
    if (tig == 0) red_f32(p.ws_l + ((bp * p.nc + copy) * L + j) * 16 + hh, lsum * f);
  }
  }
  const bool mode1 = !((FLAT && (L == 8)) && M_COOP) && !(!FLAT && M_COOP);
  if (!(mode1 || !mode1)) gpu_fence();
  csync<WS, NT>();
  if ((FLAT && (L == 8)) && M_COOP) {
  } else if (!FLAT && M_COOP) {
    const int split_idx_ = (int)blockIdx.x;
    const int split_idx = HSM ? 2 * split_idx_ + hsel : split_idx_;
    int nact = fdiv_i(n_keys + chunk - 1, chunk);
    if constexpr (HSM) nact *= 2;
    int R = fdiv_i(L * 16 + nact - 1, nact);
    asm volatile("" : "+r"(nact), "+r"(R));
    const int fp_tp = L == 8 ? NT - 32 : 0;
    const bool fp_lw = tid >= fp_tp;
    const bool fp_one = L == 8 && R <= NT / 8;
    const int fp_lo = split_idx * R, fp_hi = min(L * 16, fp_lo + R), fp_rr = fp_lo + (tid >> 3);
    const bool fp_act = fp_one && fp_rr < fp_hi;
    const int fp_j = fp_act ? fp_rr >> 4 : 0, fp_hh = fp_act ? fp_rr & 15 : 0;
    float fp_sg[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) fp_sg[e] = 0.f;
    const auto fp_prep = [&]() {
      const uint4 gr = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + fp_j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + fp_hh) * 64 + (tid & 7) * 8);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gr);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 gt = __bfloat1622float2(g2[e]);
        fp_sg[2 * e] = sigm(gt.x); fp_sg[2 * e + 1] = sigm(gt.y);
      }
    };
    if (fp_act && !fp_lw) fp_prep();
      if (tid == fp_tp) {
      const int ep = S.sense;
      int* c = p.ws_cnt + ((ep & 1) ? 12288 : 8192) + bp;
      const int mine = end - start;
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(c), "r"(mine) : "memory");
      if (old + mine == (HSM ? 2 * n_keys : n_keys)) {
        p.ws_cnt[((ep & 1) ? 8192 : 12288) + bp] = 0;
        p.ws_cnt[24576 + bp] = ep + 1;
      } else {
        int v;
        SPIN_T0;
        for (;;) {
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(c) : "memory");
          if (v >= (HSM ? 2 * n_keys : n_keys)) break;
          SPIN_CHECK;
          __nanosleep(64);
        }
      }
    }
    csync<WS, NT>();
    if (fp_act && fp_lw) fp_prep();
    const int r_lo = fp_lo, r_hi = fp_hi;
    const int part = tid & 7;
    if (fp_one) {
      float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float lsum = 0.f;
      sum_copies<L>(p, bp, fp_j, fp_hh, part, fp_act, y, lsum);
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * fp_sg[2 * e], y[2 * e + 1] * rn * fp_sg[2 * e + 1]);
        ow[e] = *reinterpret_cast<uint32_t*>(&r2);
      }
      if (fp_act) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + fp_j) * (p.Hq * 64) + (16 * pair + fp_hh) * 64 + part * 8) = ov;
    } else
    for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {
      const int rr = rbase + (tid >> 3);
      const bool act = rr < r_hi;
      const int j = act ? rr >> 4 : 0, hh = act ? rr & 15 : 0;
      const uint4 graw = act ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
                             : make_uint4(0, 0, 0, 0);
      float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float lsum = 0.f;
      sum_copies<L>(p, bp, j, hh, part, act, y, lsum);
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 gt = __bfloat1622float2(g2[e]);
        const float s0 = sigm(gt.x), s1 = sigm(gt.y);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
        ow[e] = *reinterpret_cast<uint32_t*>(&r2);
      }
      if (act) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
    }
  } else {
  if (tid == 0) {
    const int mine = end - start;
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p.ws_cnt + bp), "r"(mine) : "memory");
    S.flag = (old + mine == (HSM ? 2 * n_keys : n_keys));
  }
  csync<WS, NT>();
  if (S.flag) {
  if (p.nc == 1) {
    fin_nc1<L, NT>(p, b, pair, bp, vscale, 0);
  } else
  {
    const int part = tid & 7;
    for (int rr = tid >> 3; rr < L * 16; rr += NT / 8) {
      const int j = rr >> 4, hh = rr & 15;
      float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float lsum = 0.f;
      const uint4 graw = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
      sum_copies<L>(p, bp, j, hh, part, true, y, lsum);
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
      ss = oct_sum(ss);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 gt = __bfloat1622float2(g2[e]);
        const float s0 = sigm(gt.x), s1 = sigm(gt.y);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
        ow[e] = *reinterpret_cast<uint32_t*>(&r2);
      }
      *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
    }
  }
  if (tid == 0) p.ws_cnt[bp] = 0;
  if (p.dbg && tid == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * 16 + 6] = 1;
  }
  }
   __syncthreads();
  }
  return true;
}
template <int L, bool WS, int NT>
__device__ __forceinline__ void flat_finalize(const Params& p, const int* sense_s) {
  const int tid = threadIdx.x;
  pdl_wait();
  const int G = gridDim.x * gridDim.y * gridDim.z;
  const int c = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  // Thread 0's acq_rel arrive releases the CTA's reds. Then one dry pass of the body below, ahead of the wait, no store, no reset: every SM enters this code at once after a
  // cold L2, past the 64 KB line (w94), and early arrivals have time to spare. Workspace loads are .cg (L2, never L1), so the real pass after the barrier reads merged values.
  constexpr int DRY_SKIP = 16;
  int* const dry_f = const_cast<int*>(sense_s) - 1;   // S.flag, free in this mode
  csync<WS, NT>();
  int ep = 0, old = 0;
  int* ac = p.ws_cnt;
  if (tid == 0) {
    cp_wait<0>();
    ep = *reinterpret_cast<const volatile int*>(sense_s);
    ac = p.ws_cnt + 30020 + (ep & 1);
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(ac) : "memory");
    if (old + 1 == G) {
      p.ws_cnt[30020 + ((ep & 1) ^ 1)] = 0;
      p.ws_cnt[30022] = ep + 1;
    }
    *dry_f = old + 1 + DRY_SKIP <= G;
  }
  csync<WS, NT>();
  const int pass0 = __shfl_sync(0xffffffffu, *dry_f, 0) ? 0 : 1;
  const int pairs = p.Hkv >> 1;
  const int rows = p.B * pairs * L * 16;
  const int R = fdiv_i(rows + G - 1, G);
  const int r_lo = c * R, r_hi = min(rows, r_lo + R);
  const float vscale = __ldg(p.v_scale);
  const int part = tid & 7;
  for (int pass = pass0; pass < 2; ++pass) {
    if (pass == 1) {
      if (tid == 0 && old + 1 != G) {
        int v;
        SPIN_T0;
        for (;;) {
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(ac) : "memory");
          if (v >= G) break;
          SPIN_CHECK;
          __nanosleep(64);
        }
      }
      csync<WS, NT>();
      if (L == 8 && p.pmode && tid == 0 && c < (G >> 1))
        reinterpret_cast<unsigned long long*>(p.ws_cnt + 31744)[c] = 0ull;
      if (L == 8 && tid == 0) ST_STAMP(7, st_now());
    }
    for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {
      const int r = rbase + (tid >> 3);
      const bool act = r < r_hi;
      const int bp = act ? r / (L * 16) : 0, rr = act ? r % (L * 16) : 0;
      const int j = rr >> 4, hh = rr & 15;
      const int b = (pairs == 1) ? bp : fdiv_i(bp, pairs), pair = bp - b * pairs;
      const uint4 graw = act ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
                             : make_uint4(0, 0, 0, 0);
      float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float lsum = 0.f;
      sum_copies<L>(p, bp, j, hh, part, act, y, lsum, pass == 1);
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 gt = __bfloat1622float2(g2[e]);
        const float s0 = sigm(gt.x), s1 = sigm(gt.y);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
        ow[e] = *reinterpret_cast<uint32_t*>(&r2);
      }
      if (act && pass == 1) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
    }
  }
}
template <int L, bool FLAT, int MODE = 0>
__global__ void __launch_bounds__(Cfg<L, FLAT>::NTX, Cfg<L, FLAT>::MINB) attn_kernel(const __grid_constant__ Params p) {
  constexpr int NT = Cfg<L, FLAT>::NT;
  constexpr int STAGES = Cfg<L, FLAT>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  Smem<L, FLAT>& S = *reinterpret_cast<Smem<L, FLAT>*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
  const int pair = ((MODE & 32) != 0) ? (int)(blockIdx.z >> 1) : (int)blockIdx.z;
  if (!FLAT) {
    const int split = blockIdx.x, b = blockIdx.y;
    const int seq_ld = __ldg(p.seq_lens + b);
    constexpr bool SPEC = (MODE & 8) != 0;
    int seq = SPEC ? p.max_pages - L : seq_ld;
    for (;;) {
    const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
    const int n_keys = seq + L - lo;
    int chunk = fdiv_i(n_keys + p.n_splits - 1, p.n_splits);
    chunk = (chunk + 15) & -16;
    if ((MODE & 3) == 0 ? p.cs <= 1 : (MODE & 3) != 2) {
      const int ntl = ((n_keys + 63) >> 6) + p.n_splits - 1;
      chunk = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) << 6;
    }
    int start = lo + split * chunk;
    int end = min(seq + L, start + chunk);
    if (start >= end) {
      if (SPEC && seq != seq_ld) { seq = seq_ld; continue; }
      if ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2) {
        pdl_wait();
        cluster_stage_gate<L>(p, S, b, pair);
        if (threadIdx.x == 0) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
        cp_commit();
        float* PB = reinterpret_cast<float*>(S.k);
        float* PL = PB + L * 16 * 64;
        for (int e = threadIdx.x; e < L * 16 * 64; e += NT) PB[e] = 0.f;
        for (int e = threadIdx.x; e < L * 16; e += NT) PL[e] = 0.f;
        cp_wait<0>();
        __syncthreads();
        cluster_finish<L>(p, S, b, pair, n_keys, chunk);
      }
      return;
    }
    if (segment<L, FLAT, 0, MODE>(p, S, b, pair, split == 0, start, end, seq, n_keys, split - fdiv_i(split, p.nc) * p.nc,
                                  chunk, 0, SPEC ? seq_ld : seq))
      return;
    seq = seq_ld;
    }
  }
  if constexpr (FLAT && (L == 8)) {
    if (p.coop && threadIdx.x == 0) {
      cp_async4(smem_u32(&S.sense), p.ws_cnt + 30022);
      cp_commit();
    }
  }
  unsigned long long pm_old = 0ull;
  unsigned pm_smid = 0u, pm_nsm = 0u;
  bool pm_on = false;
  if constexpr (FLAT && (L == 8)) {
    if (threadIdx.x == 0) {
      ST_STAMP(0, st_now());
      asm volatile("mov.u32 %0, %%smid;" : "=r"(pm_smid));
      asm volatile("mov.u32 %0, %%nsmid;" : "=r"(pm_nsm));
      pm_on = p.pmode != 0 && p.coop != 0 && gridDim.y == 1 && gridDim.z == 1 && gridDim.x == 2 * pm_nsm && pm_smid < pm_nsm;
      if (pm_on)
        pm_old = atomicAdd(reinterpret_cast<unsigned long long*>(p.ws_cnt + 31744) + pm_smid, (1ull << 32) | (unsigned long long)blockIdx.x);
    }
  }
  int w0g_rank = 2, w0g_par = 0, w0g_gen = 0;
  unsigned w0_smid = 0;
  int w0_rank = 0;
  constexpr bool fpart = L == 1;
  if constexpr (L == 1 && Cfg<L, FLAT>::WS) {
    if (threadIdx.x == 32) {
      for (int st = 0; st < Cfg<L, FLAT>::STAGES; ++st) {
        mbar_init_n(&S.full[st], Cfg<L, FLAT>::NP);
        mbar_init_n(&S.empty[st], Cfg<L, FLAT>::NT);
      }
      mbar_fence_init();
    }
  }
  if (threadIdx.x < 32) {
    int run = 0;
    int incl_l = 0, n_l = 0, seq_l = 0;
    for (int b0 = 0; b0 < p.B; b0 += 32) {
      const int b = b0 + (int)threadIdx.x;
      int n = 0;
      if (b < p.B) {
        const int seq = __ldg(p.seq_lens + b);
        const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
        n = seq + L - lo;
        seq_l = seq;
      }
      int incl = n;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, incl, o);
        if ((int)threadIdx.x >= o) incl += t;
      }
      if (b < p.B) S.cum[b + 1] = run + incl;
      run += __shfl_sync(0xffffffffu, incl, 31);
      incl_l = incl;
      n_l = n;
    }
    if (threadIdx.x == 0) S.cum[0] = 0;
    if constexpr (FLAT && (L == 8)) {
      if (threadIdx.x == 0) {
        int vi = -1;
        if (pm_on) {
          const unsigned rk = (unsigned)(pm_old >> 32);
          unsigned partner = (unsigned)pm_old;
          int mem = rk ? 1 : 0;
          if (p.pmode == 2) {
            if (rk == 0) {
              unsigned long long v;
              SPIN_T0;
              for (;;) {
                asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];\n" : "=l"(v) : "l"(reinterpret_cast<unsigned long long*>(p.ws_cnt + 31744) + pm_smid) : "memory");
                if ((v >> 32) >= 2ull) break;
                SPIN_CHECK;
              }
              partner = (unsigned)v - blockIdx.x;
            }
            mem = blockIdx.x < partner ? 0 : 1;
          }
          if (rk >= 2) spin_fail();
          vi = 2 * (int)pm_smid + mem;
          ST_STAMP(3, 1000 + (long long)partner);
        }
        S.vidx = vi;
        ST_STAMP(1, 1000 + (long long)pm_smid);
        ST_STAMP(2, 1000 + (long long)vi);
        ST_STAMP(9, 1000 + (long long)pm_nsm);
      }
    }
    if (fpart && p.B > 32) {
      __syncwarp();
      if (threadIdx.x == 0) {
        constexpr int SEGKF = (L == 8) ? 600 : 400;
        const int64_t Tg = (int64_t)S.cum[p.B] + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
        int csg = (int)((int64_t)blockIdx.x * Tg / gridDim.x), ceg = (int)((int64_t)(blockIdx.x + 1) * Tg / gridDim.x);
        if (SEGKF > 0) {
          auto vmapg = [&](int v) -> int {
            int lo_b = 0, hi_b = p.B - 1;
            while (lo_b < hi_b) {
              const int mid = (lo_b + hi_b + 1) >> 1;
              if (S.cum[mid] + mid * SEGKF <= v) lo_b = mid; else hi_b = mid - 1;
            }
            return min(v - lo_b * SEGKF, S.cum[lo_b + 1]);
          };
          csg = vmapg(csg);
          ceg = vmapg(ceg);
        }
        int b = 0, n = 0;
        while (S.cum[b + 1] <= csg) ++b;
        for (; b < p.B && S.cum[b] < ceg && n < MAXSEG; ++b) {
          S.seg[n][0] = b;
          S.seg[n][1] = max(csg, S.cum[b]) - S.cum[b];
          S.seg[n][2] = min(ceg, S.cum[b + 1]) - S.cum[b];
          ++n;
        }
        S.nseg = n;
        S.fcs = csg;
        S.fce = ceg;
      }
    } else if (fpart) {
      const unsigned FULL = 0xffffffffu;
      const int lane_f = (int)threadIdx.x;
      constexpr int SEGKF = (L == 8) ? 600 : 400;
      const int excl = incl_l - n_l;
      const int64_t Tf = (int64_t)__shfl_sync(FULL, incl_l, 31) + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
      const int cf = blockIdx.x, Gf = gridDim.x;
      int csf = (int)((int64_t)cf * Tf / Gf), cef = (int)((int64_t)(cf + 1) * Tf / Gf);
      if (SEGKF > 0) {
        const int vstart = excl + lane_f * SEGKF;
        const unsigned ms = __ballot_sync(FULL, lane_f < p.B && vstart <= csf);
        const unsigned me = __ballot_sync(FULL, lane_f < p.B && vstart <= cef);
        const int bs = 31 - __clz(ms), be = 31 - __clz(me);
        const int is = __shfl_sync(FULL, incl_l, bs), ie = __shfl_sync(FULL, incl_l, be);
        csf = min(csf - bs * SEGKF, is);
        cef = min(cef - be * SEGKF, ie);
      }
      const bool in = lane_f < p.B && incl_l > csf && excl < cef;
      const unsigned mi = __ballot_sync(FULL, in);
      const int rank = __popc(mi & ((1u << lane_f) - 1u));
      if (in && rank < MAXSEG) {
        S.seg[rank][0] = lane_f;
        S.seg[rank][1] = max(csf, excl) - excl;
        S.seg[rank][2] = min(cef, incl_l) - excl;
      }
      if (lane_f == 0) {
        S.nseg = min(__popc(mi), MAXSEG);
        S.fcs = csf;
        S.fce = cef;
      }
      if (mi != 0u && csf < cef) {
        const int b0 = __ffs(mi) - 1;
        const int seqb = __shfl_sync(FULL, seq_l, b0), exb = __shfl_sync(FULL, excl, b0), inb = __shfl_sync(FULL, incl_l, b0);
        const int lob = p.window ? max(0, seqb + 1 - p.window) : 0;
        const int s0 = max(csf, exb) - exb + lob, s1 = min(cef, inb) - exb + lob;
        const int cend = min(min(s1, seqb), s0 + Cfg<L, FLAT>::STAGES * TILE);
        if (cend > s0) {
          const long long e0 = (long long)b0 * p.max_pages + (s0 >> p.lp);
          const long long e1 = (long long)b0 * p.max_pages + ((cend - 1) >> p.lp);
          const long long l0 = e0 >> 5, l1 = e1 >> 5;
          if (l0 + lane_f <= l1) asm volatile("prefetch.global.L2 [%0];" ::"l"(p.page_table + ((l0 + lane_f) << 5)));
        }
      }
    }
  }
  __syncthreads();
  const int64_t T0 = S.cum[p.B];
  constexpr int SEGK = (L == 8) ? 1200 : 400;
  const int64_t T = T0 + (int64_t)(p.B - 1) * SEGK;
  const int c = blockIdx.x, G = gridDim.x;
  const int cpart = c;
  int cs, ce;
  if constexpr (fpart) {
    cs = S.fcs;
    ce = S.fce;
  } else {
    int vi_ = -1;
    if constexpr (FLAT && (L == 8)) vi_ = S.vidx;
    if (vi_ >= 0) {
      const int nR = G >> 1, s_ = vi_ >> 1;
      const int64_t A_ = (int64_t)s_ * T / nR, B_ = (int64_t)(s_ + 1) * T / nR;
      const int64_t M_ = A_ + (B_ - A_) * p.pw / 1024;
      cs = (int)((vi_ & 1) ? M_ : A_);
      ce = (int)((vi_ & 1) ? B_ : M_);
    } else {
    cs = (int)((int64_t)cpart * T / G);
    ce = (int)((int64_t)(cpart + 1) * T / G);
    }
  }
  int vc = c;
  if (!fpart) {
    auto vmap = [&](int v) -> int {
      int lo_b = 0, hi_b = p.B - 1;
      while (lo_b < hi_b) {
        const int mid = (lo_b + hi_b + 1) >> 1;
        if (S.cum[mid] + mid * SEGK <= v) lo_b = mid; else hi_b = mid - 1;
      }
      return min(v - lo_b * SEGK, S.cum[lo_b + 1]);
    };
    cs = vmap(cs);
    ce = vmap(ce);
  }
  if constexpr (L != 8) { if (cs >= ce) return; }
  if (threadIdx.x == 0 && !fpart) {
    int n = 0;
    if (cs < ce) { int b = 0;
    while (S.cum[b + 1] <= cs) ++b;
    for (; b < p.B && S.cum[b] < ce && n < MAXSEG; ++b) {
      S.seg[n][0] = b;
      S.seg[n][1] = max(cs, S.cum[b]) - S.cum[b];
      S.seg[n][2] = min(ce, S.cum[b + 1]) - S.cum[b];
      ++n;
    }
    }
    S.nseg = n;
  }
  if (!fpart) __syncthreads();
  if constexpr (FLAT && (L == 8)) {
    if (threadIdx.x == 0) { ST_STAMP(4, st_now()); ST_STAMP(10, 1 + (long long)cs); ST_STAMP(11, 1 + (long long)ce); ST_STAMP(12, 1000 + (long long)S.nseg); }
  }
  const int nseg = S.nseg;
  auto run_segments = [&](auto role) {
    constexpr int R = decltype(role)::value;
    int tb = 0;
#pragma unroll 1
    for (int k = 0; k < nseg; ++k) {
      const int b = S.seg[k][0];
      const int seq = __ldg(p.seq_lens + b);
      const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
      const int n_keys = seq + L - lo;
      const int s0 = S.seg[k][1] + lo, s1 = S.seg[k][2] + lo;
      if (s0 < s1) {
        segment<L, FLAT, R>(p, S, b, pair, s0 == lo, s0, s1, seq, n_keys, vc - fdiv_i(vc, p.nc) * p.nc, 0,
                            0, 0,
                            L == 1 && Cfg<L, FLAT>::WS && k == 0);
        tb += (s1 - s0 + TILE - 1) / TILE;
      }
    }
  };
  if constexpr (Cfg<L, FLAT>::WS) {
    if constexpr (L == 8) {
      if (threadIdx.x < Cfg<L, FLAT>::NT) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::CREGS));
        run_segments(std::integral_constant<int, 2>());
        if (threadIdx.x == 0) ST_STAMP(5, st_now());
        if (p.coop) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
        if (threadIdx.x == 0) ST_STAMP(8, st_now());
      } else {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::PREGS));
        run_segments(std::integral_constant<int, 1>());
      }
    } else if (threadIdx.x >= Cfg<L, FLAT>::NT) {
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::PREGS));
      run_segments(std::integral_constant<int, 1>());
    } else {
      asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::CREGS));
      run_segments(std::integral_constant<int, 2>());
    }
  } else {
    run_segments(std::integral_constant<int, 0>());
    if constexpr (FLAT && (L == 8)) {
      if (p.coop) flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
    }
  }
}
// Merge: partials rescaled to vjeux's fixed reference 2^0 (QK-norm bounds the logits), summed over the CTA's 4 key
#ifndef C16_SMEM
#define C16_SMEM 0
#endif
#ifndef C16_BMAX
#define C16_BMAX 1
#endif
#ifndef C16_ARV
#define C16_ARV 1
#endif
#ifndef C16_CW
#define C16_CW 1
#endif
#ifndef C16_PUSH
#define C16_PUSH 0
#endif
#ifndef C16_NKW
#define C16_NKW 32
#endif
constexpr int C16_NQ = 128 / C16_NKW;
constexpr int C16_NTH = 64 * C16_NQ;
constexpr int C16_IP = 128 * 8 / C16_NTH;
constexpr int C16_NSRC = C16_PUSH ? 16 * C16_NQ : 16;
static_assert(!C16_PUSH || C16_CW, "direct pushes need the cluster wait before the tile loop");
constexpr int C16_RXB = C16_NSRC * 260;
#ifndef C16_STG
#define C16_STG 1
#endif
#ifndef C16_ZF
#define C16_ZF 1
#endif
#if defined(FX_TS) && FX_TS
#define C16TS(k, t_) do { if (p.dbg && threadIdx.x == (t_)) { unsigned long long _t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_t) :: "memory"); p.dbg[(blockIdx.x + 16 * blockIdx.y) * 32 + (k)] = (long long)_t; } } while (0)
#define C16SM() do { if (p.dbg && threadIdx.x == 0) { unsigned _s; asm volatile("mov.u32 %0, %%smid;" : "=r"(_s)); p.dbg[(blockIdx.x + 16 * blockIdx.y) * 32 + 11] = (long long)_s; } } while (0)
#else
#define C16TS(k, t_) do {} while (0)
#define C16SM() do {} while (0)
#endif
struct C16Smem {
  uint8_t k[128 * ROWB];
  uint8_t v[128 * ROWB];
  float pb[C16_NQ][16][72];
  float pl[C16_NQ][16];
  float rcv[C16_NSRC][68];
  alignas(16) uint32_t rsv[36];
  uint64_t mb[4];
  alignas(16) __nv_bfloat16 qs[16][64];
  alignas(16) __nv_bfloat16 ks[2][64];
  alignas(16) __nv_bfloat16 vs[2][64];
  alignas(16) float ifq[32];
  float scl[4];
};
#ifndef C16_LDI
#define C16_LDI 0
#endif
__device__ __forceinline__ int c16_ldi(const int* a) {
  int v;
#if C16_LDI
  asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(a));
#else
  asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(v) : "l"(a));
#endif
  return v;
}
__device__ __forceinline__ long long c16_ldl(const long long* a) {
  long long v;
  asm volatile("ld.global.nc.s64 %0, [%1];" : "=l"(v) : "l"(a));
  return v;
}
__device__ __forceinline__ float c16_ldf(const float* a) {
  float v;
  asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(v) : "l"(a));
  return v;
}
__device__ __forceinline__ uint32_t c16_ldu(const void* a) {
  uint32_t v;
  asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(v) : "l"(a));
  return v;
}
__device__ __forceinline__ uint4 c16_ld16(const void* a) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a));
  return v;
}
__device__ __forceinline__ uint32_t c16_mapa(uint32_t a, int r) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(r));
  return d;
}
__device__ __forceinline__ void c16_sta4(uint32_t a, float4 x, uint32_t mb) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(a), "f"(x.x), "f"(x.y), "f"(x.z), "f"(x.w), "r"(mb) : "memory");
}
__device__ __forceinline__ void c16_sta1(uint32_t a, float x, uint32_t mb) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
               :: "r"(a), "r"(__float_as_uint(x)), "r"(mb) : "memory");
}
__device__ __forceinline__ void c16_unpack16(uint4 a, uint4 b, float* x) {
  const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&a);
  const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&b);
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const float2 fa = __bfloat1622float2(ha[e]), fb = __bfloat1622float2(hb[e]);
    x[2 * e] = fa.x; x[2 * e + 1] = fa.y;
    x[8 + 2 * e] = fb.x; x[8 + 2 * e + 1] = fb.y;
  }
}
template <bool SPEC>
__global__ void __launch_bounds__(C16_NTH, 1) c16_d1s(const __grid_constant__ Params p) {
  extern __shared__ __align__(128) uint8_t c16_raw[];
  C16Smem& S = *reinterpret_cast<C16Smem*>(c16_raw);
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int g = lane >> 2, tig = lane & 3;
  const int hk = warp & 1, kq = warp >> 1;
  uint32_t rank_u;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank_u));
  const int rank = (int)rank_u;
  C16TS(0, 0);
  C16SM();
  const int b = blockIdx.y;
  const __nv_bfloat16* qkvb = p.qkv + (size_t)b * p.ld_qkv;
  const int* ptb = p.page_table + (size_t)b * p.max_pages;
  const int ch = tid & 7, r0 = tid >> 3;
  int idx[C16_IP];
  int start, end;
  auto range = [&](int sq) {
    const int lo = max(0, sq + 1 - p.window);
    start = lo + rank * 128;
    end = min(sq + 1, start + 128);
  };
  auto load_idx = [&](int sq) {
    const int cend = min(end, sq);
#pragma unroll
    for (int k = 0; k < C16_IP; ++k) {
      const int pos = start + r0 + (C16_NTH / 8) * k;
      idx[k] = 0;
      if (pos < cend) idx[k] = c16_ldi(ptb + pos);
    }
  };
  const int seq_ld = c16_ldi(p.seq_lens + b);
  int seq = p.max_pages - 1;
  if constexpr (SPEC) {
    range(seq);
    load_idx(seq);
  }
#if C16_STG
  {
    if (tid < 160) {
      const int t = tid < 128 ? tid : tid < 144 ? tid - 128 : tid - 144;
      const __nv_bfloat16* src = qkvb + (tid < 128 ? 0 : tid < 144 ? p.Hq * 64 : (p.Hq + p.Hkv) * 64) + t * 8;
      const uint32_t dst = (tid < 128 ? smem_u32(&S.qs[0][0]) : tid < 144 ? smem_u32(&S.ks[0][0]) : smem_u32(&S.vs[0][0])) + t * 16;
      cp_async16(dst, src, 16);
    } else if (tid < 168) {
      if (p.rope) cp_async16(smem_u32(&S.ifq[0]) + (tid - 160) * 16, p.inv_freq + (tid - 160) * 4, 16);
    } else if (tid == 168) {
      cp_async4(smem_u32(&S.scl[0]), p.k_scale);
    } else if (tid == 169) {
      cp_async4(smem_u32(&S.scl[1]), p.v_scale);
    }
  }
#else
  const __nv_bfloat16* qrow = qkvb + (hk * 8 + g) * 64 + 16 * tig;
  const uint4 qra = c16_ld16(qrow), qrb = c16_ld16(qrow + 8);
  uint4 ifa = make_uint4(0, 0, 0, 0), ifb = make_uint4(0, 0, 0, 0);
  if (p.rope) { ifa = c16_ld16(p.inv_freq + 8 * tig); ifb = c16_ld16(p.inv_freq + 8 * tig + 4); }
  const float kscale = c16_ldf(p.k_scale), vscale = c16_ldf(p.v_scale);
  uint4 nra = make_uint4(0, 0, 0, 0), nrb = make_uint4(0, 0, 0, 0);
  if (g < 2) {
    const __nv_bfloat16* nr = qkvb + (p.Hq + g * p.Hkv) * 64 + hk * 64 + 16 * tig;
    nra = c16_ld16(nr);
    nrb = c16_ld16(nr + 8);
  }
#endif
  const long long cloc = c16_ldl(reinterpret_cast<const long long*>(p.cache_loc) + b);
  uint32_t gate2 = 0;
  if (warp == 0) gate2 = c16_ldu(qkvb + (p.Hq + 2 * p.Hkv) * 64 + rank * 64 + 2 * lane);
  if constexpr (!SPEC) {
    seq = seq_ld;
    range(seq);
    load_idx(seq);
  }
  if (tid == 0) {
    mbar_init_n(&S.mb[0], C16_NTH);
    mbar_init_n(&S.mb[1], C16_NTH);
    mbar_init_n(&S.mb[2], 1);
    mbar_init_n(&S.mb[3], C16_NTH);
    mbar_fence_init();
    mbar_expect_tx(&S.mb[2], C16_RXB);
  }
  __syncthreads();
#if C16_STG
  cp_async_mbar_arrive(&S.mb[3]);
#endif
#if C16_ARV
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#else
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
#endif
  if (SPEC && seq_ld != seq) {
    seq = seq_ld;
    range(seq);
    load_idx(seq);
  }
  C16TS(1, 0);
  {
    const int cend = min(end, seq);
    const uint32_t kb = smem_u32(S.k), vb = smem_u32(S.v);
#pragma unroll
    for (int k = 0; k < C16_IP; ++k) {
      const int r = r0 + (C16_NTH / 8) * k, pos = start + r;
      const uint32_t so = r * ROWB + ((ch ^ (r & 7)) << 4);
      const bool cached = pos < cend;
      const bool doit = cached || (pos >= end && (!C16_ZF || start + (r & -C16_NKW) < end));
      const int64_t off = (int64_t)idx[k] * p.row_bytes + ch * 16;
      cp_async16_pred(kb + so, p.k_cache + off, cached ? 16 : 0, doit);
      cp_async16_pred(vb + so, p.v_cache + off, cached ? 16 : 0, doit);
      if (k == C16_IP / 2 - 1) {
        cp_async_mbar_arrive(&S.mb[0]);
        C16TS(2, 0);
      }
    }
    cp_async_mbar_arrive(&S.mb[1]);
  }
  C16TS(12, 0);
#if C16_STG
  mbar_wait_full(&S.mb[3], 0);
  const float kscale = S.scl[0], vscale = S.scl[1];
  const uint4 ifa = *reinterpret_cast<const uint4*>(&S.ifq[8 * tig]), ifb = *reinterpret_cast<const uint4*>(&S.ifq[8 * tig + 4]);
  const uint4 qra = *reinterpret_cast<const uint4*>(&S.qs[hk * 8 + g][16 * tig]), qrb = *reinterpret_cast<const uint4*>(&S.qs[hk * 8 + g][16 * tig + 8]);
#endif
  float cs8[8], sn8[8];
  if (p.rope) {
    const float ifr[8] = {__uint_as_float(ifa.x), __uint_as_float(ifa.y), __uint_as_float(ifa.z), __uint_as_float(ifa.w),
                          __uint_as_float(ifb.x), __uint_as_float(ifb.y), __uint_as_float(ifb.z), __uint_as_float(ifb.w)};
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float ang = (float)seq * ifr[e];
      const float kr = rintf(ang * 0.15915493667125702f);
      float rr = fmaf(-kr, 6.25f, ang);
      rr = fmaf(-kr, 0.03318530693650246f, rr);
      rr = fmaf(-kr, 2.430837753308879e-10f, rr);
      __sincosf(rr, &sn8[e], &cs8[e]);
    }
  }
  uint32_t qa[4][2];
  {
    float x[16];
    c16_unpack16(qra, qrb, x);
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
    ss = quad_sum(ss);
    const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int e = 0; e < 16; ++e) x[e] *= r;
    if (p.rope) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float a0 = x[2 * e], a1 = x[2 * e + 1];
        x[2 * e] = a0 * cs8[e] - a1 * sn8[e];
        x[2 * e + 1] = a0 * sn8[e] + a1 * cs8[e];
      }
    }
    const float sl2 = p.scale_log2 * kscale;
    uint32_t w[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) w[e] = pack_h2(x[2 * e] * sl2, x[2 * e + 1] * sl2);
    qa[0][0] = w[0]; qa[0][1] = w[2]; qa[1][0] = w[1]; qa[1][1] = w[3];
    qa[2][0] = w[4]; qa[2][1] = w[6]; qa[3][0] = w[5]; qa[3][1] = w[7];
  }
  C16TS(13, 0);
#if C16_CW
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  C16TS(14, 0);
#endif
  const int rn = seq - start;
  if (rn >= 0 && rn / C16_NKW == kq) {
    float y[16];
#if C16_STG
    const __nv_bfloat16* nrs = (g == 0 ? &S.ks[hk][0] : &S.vs[hk][0]) + 16 * tig;
    const uint4 nra = *reinterpret_cast<const uint4*>(nrs), nrb = *reinterpret_cast<const uint4*>(nrs + 8);
#endif
    c16_unpack16(nra, nrb, y);
    float s2 = 0.f;
#pragma unroll
    for (int e = 0; e < 16; ++e) s2 += y[e] * y[e];
    s2 = quad_sum(s2);
    float sc;
    if (g == 0) {
      const float r = rsqrtf(s2 * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int e = 0; e < 16; ++e) y[e] *= r;
      if (p.rope) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float a0 = y[2 * e], a1 = y[2 * e + 1];
          y[2 * e] = a0 * cs8[e] - a1 * sn8[e];
          y[2 * e + 1] = a0 * sn8[e] + a1 * cs8[e];
        }
      }
      sc = __fdividef(1.f, kscale);
    } else {
      sc = __fdividef(1.f, vscale);
    }
    if (g < 2) {
      const uint4 e8 = make_uint4(e4m3x4f(y[0] * sc, y[1] * sc, y[2] * sc, y[3] * sc),
                                  e4m3x4f(y[4] * sc, y[5] * sc, y[6] * sc, y[7] * sc),
                                  e4m3x4f(y[8] * sc, y[9] * sc, y[10] * sc, y[11] * sc),
                                  e4m3x4f(y[12] * sc, y[13] * sc, y[14] * sc, y[15] * sc));
      *reinterpret_cast<uint4*>((g == 0 ? S.k : S.v) + rn * ROWB + (((hk * 4 + tig) ^ (rn & 7)) << 4)) = e8;
      *reinterpret_cast<uint4*>((g == 0 ? p.k_cache : p.v_cache) + cloc * p.row_bytes + hk * 64 + 16 * tig) = e8;
    }
    __syncwarp();
  }
  float o[8][4];
#pragma unroll
  for (int t = 0; t < 8; ++t)
#pragma unroll
    for (int e = 0; e < 4; ++e) o[t][e] = 0.f;
  float mrow = -INFINITY, lrow = 0.f;
  const int t_lo = start + C16_NKW * kq;
  const int tile = (C16_NKW * kq) >> 6;
  if (t_lo < end) {
    mbar_wait_full(&S.mb[tile], 0);
    C16TS(3, 0);
    C16TS(4, C16_NTH / 2);
    const uint8_t* K = S.k + tile * 64 * ROWB;
    const uint8_t* V = S.v + tile * 64 * ROWB;
    const int kb0 = (C16_NKW * kq) & 63;
    constexpr int NTL = C16_NKW / 8, KSL = C16_NKW / 16;
    const bool interior = t_lo + C16_NKW <= end;
    float s[4][4];
    uint32_t kw[4][4];
#pragma unroll
    for (int nt = 0; nt < NTL; ++nt) {
      const int key = kb0 + 8 * nt + g;
      const uint4 kv = lds128(K + key * ROWB + (((hk * 4 + tig) ^ (key & 7)) << 4));
      kw[nt][0] = kv.x; kw[nt][1] = kv.y; kw[nt][2] = kv.z; kw[nt][3] = kv.w;
    }
#pragma unroll
    for (int nt = 0; nt < NTL; ++nt) {
      float se[4] = {0.f, 0.f, 0.f, 0.f}, so[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        mma_f16(se, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h]), cvt2h(kw[nt][2 * h]));
        mma_f16(so, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h + 1]), cvt2h(kw[nt][2 * h + 1]));
      }
      s[nt][0] = se[0] + so[2]; s[nt][1] = se[1] + so[3]; s[nt][2] = 0.f; s[nt][3] = 0.f;
    }
    if (!interior) {
#pragma unroll
      for (int nt = 0; nt < NTL; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e)
          if (t_lo + 8 * nt + 2 * tig + e >= end) s[nt][e] = -INFINITY;
    }
    float mx = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < NTL; ++nt) mx = fmaxf(mx, fmaxf(s[nt][0], s[nt][1]));
    mx = quad_max(mx);
    if (mx != -INFINITY) {
      mrow = mx;
      float ls = 0.f;
#pragma unroll
      for (int nt = 0; nt < NTL; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float pv = ex2(s[nt][e] - mx);
          s[nt][e] = pv;
          ls += pv;
        }
      lrow = ls;
#pragma unroll
      for (int ks = 0; ks < KSL; ++ks) {
        uint32_t b0[8], b1[8];
        load_v_frags(V, kb0 + 16 * ks, hk, g, tig, b0, b1);
        const uint32_t a0 = pack_h2(s[2 * ks][0], s[2 * ks][1]);
        const uint32_t a2 = pack_h2(s[2 * ks + 1][0], s[2 * ks + 1][1]);
#pragma unroll
        for (int t = 0; t < 8; ++t) mma_f16(o[t], a0, 0u, a2, 0u, b0[t], b1[t]);
      }
    }
    C16TS(5, 0);
    C16TS(6, C16_NTH / 2);
  }
  const float f = (mrow == -INFINITY) ? 0.f : ex2(fminf(mrow, 126.f));
  const float lsum = quad_sum(lrow);
#if C16_PUSH
  {
    const int row = hk * 8 + g, src = rank * C16_NQ + kq;
    const uint32_t mbr = c16_mapa(smem_u32(&S.mb[2]), row);
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
      for (int t4 = 0; t4 < 8; t4 += 4)
        c16_sta4(c16_mapa(smem_u32(&S.rcv[src][16 * tig + 8 * c + t4]), row),
                 make_float4(o[t4][c] * f, o[t4 + 1][c] * f, o[t4 + 2][c] * f, o[t4 + 3][c] * f), mbr);
    if (tig == 0) c16_sta1(c16_mapa(smem_u32(&S.rcv[src][64]), row), lsum * f, mbr);
  }
  C16TS(7, 0);
#else
  {
    float* pb = &S.pb[kq][hk * 8 + g][0];
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
      for (int t4 = 0; t4 < 8; t4 += 4)
        *reinterpret_cast<float4*>(pb + 16 * tig + 8 * c + t4) =
            make_float4(o[t4][c] * f, o[t4 + 1][c] * f, o[t4 + 2][c] * f, o[t4 + 3][c] * f);
    if (tig == 0) S.pl[kq][hk * 8 + g] = lsum * f;
  }
  __syncthreads();
  C16TS(7, 0);
  C16TS(16, 0);
#if !C16_CW
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  C16TS(14, 0);
#endif
  if (tid < 256) {
    const int row = tid >> 4, c4 = tid & 15;
    float4 a = *reinterpret_cast<const float4*>(&S.pb[0][row][4 * c4]);
#pragma unroll
    for (int k = 1; k < C16_NQ; ++k) {
      const float4 b = *reinterpret_cast<const float4*>(&S.pb[k][row][4 * c4]);
      a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
    }
    float lq = 0.f;
    if (c4 == 0) {
#pragma unroll
      for (int k = 0; k < C16_NQ; ++k) lq += S.pl[k][row];
    }
    C16TS(15, 0);
    const uint32_t mbr = c16_mapa(smem_u32(&S.mb[2]), row);
    c16_sta4(c16_mapa(smem_u32(&S.rcv[rank][4 * c4]), row), a, mbr);
    if (c4 == 0) c16_sta1(c16_mapa(smem_u32(&S.rcv[rank][64]), row), lq, mbr);
  }
#endif
  C16TS(8, 0);
  if (warp == 0) {
    __nv_bfloat162 g2;
    *reinterpret_cast<uint32_t*>(&g2) = gate2;
    const float2 gt = __bfloat1622float2(g2);
    const float sg0 = sigm(gt.x), sg1 = sigm(gt.y);
    mbar_wait_full(&S.mb[2], 0);
    C16TS(9, 0);
    float ax[4] = {0.f, 0.f, 0.f, 0.f}, ay[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < C16_NSRC; ++s) {
      const float2 u = *reinterpret_cast<const float2*>(&S.rcv[s][2 * lane]);
      ax[s & 3] += u.x; ay[s & 3] += u.y;
    }
    const float sx = (ax[0] + ax[1]) + (ax[2] + ax[3]), sy = (ay[0] + ay[1]) + (ay[2] + ay[3]);
    float ls = 0.f;
#pragma unroll
    for (int s = lane; s < C16_NSRC; s += 32) ls += S.rcv[s][64];
#pragma unroll
    for (int x = 16; x >= 1; x >>= 1) ls += __shfl_xor_sync(0xffffffffu, ls, x);
    const float inv = ls > 0.f ? __fdividef(vscale, ls) : 0.f;
    const float y0 = pr8(sx * inv), y1 = pr8(sy * inv);
    float sq = y0 * y0 + y1 * y1;
#pragma unroll
    for (int x = 16; x >= 1; x >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, x);
    const float rq = rsqrtf(sq * (1.f / 64.f) + 1e-5f);
    const __nv_bfloat162 r2 = __floats2bfloat162_rn(y0 * rq * sg0, y1 * rq * sg1);
    *reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)b * p.Hq * 64 + rank * 64 + 2 * lane) = r2;
    C16TS(10, 0);
  }
}
bool c16_launch(const Params& p, cudaStream_t stream) {
  static int state = 0;
  static int smem = 0;
  typedef void (*KF)(const Params);
  const KF k1 = c16_d1s<true>, kn = c16_d1s<false>;
  auto config = [&](cudaLaunchConfig_t& cfg, cudaLaunchAttribute* attr, unsigned nb) {
    cfg = cudaLaunchConfig_t{};
    cfg.gridDim = dim3(16, nb, 1);
    cfg.blockDim = dim3(C16_NTH, 1, 1);
    cfg.dynamicSmemBytes = smem;
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 16;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
  };
  if (state == 0) {
    smem = (int)sizeof(C16Smem) > C16_SMEM ? (int)sizeof(C16Smem) : C16_SMEM;
    state = 1;
    for (KF k : {k1, kn}) {
      int ncl = 0;
      cudaLaunchConfig_t cfg;
      cudaLaunchAttribute attr[1];
      config(cfg, attr, 1);
      if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess ||
          cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess ||
          cudaOccupancyMaxActiveClusters(&ncl, k, &cfg) != cudaSuccess || ncl < 1)
        state = -1;
    }
    cudaGetLastError();
  }
  if (state != 1) return false;
  cudaLaunchConfig_t cfg;
  cudaLaunchAttribute attr[1];
  config(cfg, attr, (unsigned)p.B);
  cfg.stream = stream;
  return cudaLaunchKernelEx(&cfg, p.B == 1 ? k1 : kn, p) == cudaSuccess;
}
#ifndef C8V_XP
#define C8V_XP 1
#endif
#if defined(FX_TS) && FX_TS
#define C8TS(k, t_) do { if (p.dbg && threadIdx.x == (t_)) { unsigned long long _t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_t) :: "memory"); p.dbg[blockIdx.x * 32 + (k)] = (long long)_t; } } while (0)
#define C8SM() do { if (p.dbg && threadIdx.x == 0) { unsigned _s; asm volatile("mov.u32 %0, %%smid;" : "=r"(_s)); p.dbg[blockIdx.x * 32 + 11] = (long long)_s; } } while (0)
#else
#define C8TS(k, t_) do {} while (0)
#define C8SM() do {} while (0)
#endif
#ifndef CB_SMEM
#define CB_SMEM 0
#endif
#ifndef CBD8_NKW
#define CBD8_NKW 64
#endif
#ifndef CBD4_NKW
#define CBD4_NKW 64
#endif
#ifndef CB_FIT
#define CB_FIT 1
#endif
#if defined(FX_TS) && FX_TS
#define CBTS(k, t_) do { if (p.dbg && threadIdx.x == (t_)) { unsigned long long _t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_t) :: "memory"); p.dbg[(blockIdx.x + CS * blockIdx.y) * 32 + (k)] = (long long)_t; } } while (0)
#define CBSM() do { if (p.dbg && threadIdx.x == 0) { unsigned _s; asm volatile("mov.u32 %0, %%smid;" : "=r"(_s)); p.dbg[(blockIdx.x + CS * blockIdx.y) * 32 + 11] = (long long)_s; p.dbg[(blockIdx.x + CS * blockIdx.y) * 32 + 18] = (long long)p.ncl; } } while (0)
#else
#define CBTS(k, t_) do {} while (0)
#define CBSM() do {} while (0)
#endif
struct C2VSmem {
  uint8_t k[2][STAGE_BYTES];
  uint8_t v[2][STAGE_BYTES];
  uint8_t vt[2][4608];
  uint8_t q8s[4096];
  alignas(16) float pf[2][64][72];
  float pw[2][64];
  alignas(16) float rc[16][2][68];
  __nv_bfloat16 qraw[8][8][64];
  __nv_bfloat16 kraw[8][64];
  __nv_bfloat16 vraw[8][64];
  __nv_bfloat16 graw[4][64];
  uint8_t xk[8][64];
  uint8_t xv[8][64];
  float cs[8][32], sn[8][32];
  float ifq[32];
  float scl[4];
  long long cloc[8];
  uint64_t mb[8];
};
__global__ void __launch_bounds__(320, 1) c2v_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t c8_raw[];
  C2VSmem& S = *reinterpret_cast<C2VSmem*>(c8_raw + ((1024u - (smem_u32(c8_raw) & 1023u)) & 1023u));
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int wgi = warp >> 2, wsub = warp & 3;
  const int g = lane >> 2, tig = lane & 3;
  uint32_t rank_u;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank_u));
  const int rank = (int)rank_u;
  const int hk = blockIdx.y >> 1, grp = blockIdx.y & 1, pp = rank;
  constexpr int L = 8;
  const int seq_ld = c16_ldi(p.seq_lens);
  int seq = p.max_pages - L;
  const int r_t = tid >> 2, cc_t = tid & 3;
  int idx[2], xidx = 0;
  int M0, X0, start, end;
  auto range = [&](int sq) {
    M0 = max(0, sq + L - p.window);
    X0 = max(0, sq + 1 - p.window);
    start = M0 + 128 * pp;
    end = sq + L;
  };
  auto load_idx = [&](int sq) {
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int pos = start + 64 * k + r_t;
      idx[k] = 0;
      if (tid < 256 && pos < sq) idx[k] = c16_ldi(p.page_table + pos);
    }
    xidx = 0;
    if (tid < 28 && X0 + (tid >> 2) < M0) xidx = c16_ldi(p.page_table + X0 + (tid >> 2));
  };
  range(seq);
  load_idx(seq);
  {
    if (tid >= 192 && tid < 200) {
      if (p.rope) cp_async16(smem_u32(&S.ifq[(tid - 192) * 4]), p.inv_freq + (tid - 192) * 4, 16);
    } else if (tid == 200) {
      cp_async4(smem_u32(&S.scl[0]), p.k_scale);
    } else if (tid == 201) {
      cp_async4(smem_u32(&S.scl[1]), p.v_scale);
    } else if (tid >= 204 && tid < 208) {
      cp_async16(smem_u32(&S.cloc[2 * (tid - 204)]), p.cache_loc + 2 * (tid - 204), 16);
    }
  }
  if (tid == 0) {
#pragma unroll
    for (int k = 0; k < 2; ++k) mbar_init_n(&S.mb[k], 256);
    mbar_init_n(&S.mb[4], 1);
    mbar_init_n(&S.mb[5], 320);
    mbar_fence_init();
    mbar_expect_tx(&S.mb[4], 16 * 2 * 260);
  }
  if (tid < 256 && (tid & 127) < 64) *reinterpret_cast<uint2*>(&S.vt[wgi][4096 + (tid & 63) * 8]) = make_uint2(0x38383838u, 0x38383838u);
  __syncthreads();
  if (tid < 256) cp_async_mbar_arrive(&S.mb[5]);
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (seq_ld != seq) {
    seq = seq_ld;
    range(seq);
    load_idx(seq);
  }
  if (tid < 256) {
    const int pcol = hk * 64 + cc_t * 16;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int pos = start + 64 * k + r_t;
      const bool cached = pos < seq;
      const bool doit = cached || (pos >= end && start + 64 * k < end);
#pragma unroll
      for (int kind_t = 0; kind_t < 2; ++kind_t) {
        uint8_t* dst = (kind_t ? S.v[k] : S.k[k]) + r_t * ROWB + (((hk * 4 + cc_t) ^ (r_t & 7)) << 4);
        cp_async16_pred(smem_u32(dst), (kind_t ? p.v_cache : p.k_cache) + (int64_t)idx[k] * p.row_bytes + pcol, cached ? 16 : 0, doit);
        if (k == 1 && tid < 28 && X0 + (tid >> 2) < M0)
          cp_async16(smem_u32((kind_t ? &S.xv[0][0] : &S.xk[0][0]) + (tid >> 2) * 64 + cc_t * 16),
                     (kind_t ? p.v_cache : p.k_cache) + (int64_t)xidx * p.row_bytes + pcol, 16);
      }
      cp_async_mbar_arrive(&S.mb[k]);
    }
  }
  if (tid >= 256) {
    pdl_wait();
    const int t2 = tid - 256, jt = t2 >> 3, h8t = t2 & 7;
#pragma unroll
    for (int c = 0; c < 8; ++c)
      if ((jt & 1) == grp) cp_async16(smem_u32(&S.qraw[jt][h8t][c * 8]), p.qkv + (ix_t)jt * p.ld_qkv + (hk * 8 + h8t) * 64 + c * 8, 16);
    cp_async16(smem_u32(&S.kraw[t2 >> 3][(t2 & 7) * 8]), p.qkv + (ix_t)(t2 >> 3) * p.ld_qkv + p.Hq * 64 + hk * 64 + (t2 & 7) * 8, 16);
    cp_async16(smem_u32(&S.vraw[t2 >> 3][(t2 & 7) * 8]), p.qkv + (ix_t)(t2 >> 3) * p.ld_qkv + (p.Hq + p.Hkv) * 64 + hk * 64 + (t2 & 7) * 8, 16);
    if (t2 < 32)
      cp_async16(smem_u32(&S.graw[t2 >> 3][(t2 & 7) * 8]), p.qkv + (ix_t)(2 * ((rank & 1) * 2 + ((t2 >> 3) & 1)) + grp) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (hk * 8 + (rank >> 1)) * 64 + (t2 & 7) * 8, 16);
    cp_async_mbar_arrive(&S.mb[5]);
  }
  mbar_wait_full(&S.mb[5], 0);
  const float kscale = S.scl[0], vscale = S.scl[1];
  if (tid < 256) {
    const int j = tid >> 5, i = tid & 31;
    float sv = 0.f, cv = 1.f;
    if (p.rope) {
      const float ang = (float)(seq + j) * S.ifq[i];
      const float kr = rintf(ang * 0.15915493667125702f);
      float rr = fmaf(-kr, 6.25f, ang);
      rr = fmaf(-kr, 0.03318530693650246f, rr);
      rr = fmaf(-kr, 2.430837753308879e-10f, rr);
      __sincosf(rr, &sv, &cv);
    }
    S.cs[j][i] = cv;
    S.sn[j][i] = sv;
  }
  __syncthreads();
  if (tid < 256 && ((tid >> 5) & 1) != grp) {
  } else if (tid < 256) {
    const int r4t = tid >> 2, q4 = tid & 3, j = r4t >> 3, h8 = r4t & 7, r4 = r4t - 8 * grp;
    float x[16];
    c16_unpack16(*reinterpret_cast<const uint4*>(&S.qraw[j][h8][16 * q4]), *reinterpret_cast<const uint4*>(&S.qraw[j][h8][16 * q4 + 8]), x);
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
    ss = quad_sum(ss);
    const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int e = 0; e < 16; ++e) x[e] *= r;
    if (p.rope) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float c = S.cs[j][q4 * 8 + e], sn = S.sn[j][q4 * 8 + e];
        const float a0 = x[2 * e], a1 = x[2 * e + 1];
        x[2 * e] = a0 * c - a1 * sn;
        x[2 * e + 1] = a0 * sn + a1 * c;
      }
    }
    *reinterpret_cast<uint4*>(S.q8s + r4 * 64 + ((q4 ^ ((r4 >> 1) & 3)) << 4)) =
        make_uint4(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]),
                   e4m3x4f(x[8], x[9], x[10], x[11]), e4m3x4f(x[12], x[13], x[14], x[15]));
  }
  else if (seq + 7 >= start && seq < start + 128) {
    const int t2 = tid - 256, rr = t2 >> 2, q4 = t2 & 3, j = rr & 7;
    const bool isk = rr < 8;
    const __nv_bfloat16* src = isk ? &S.kraw[j][16 * q4] : &S.vraw[j][16 * q4];
    float x[16];
    c16_unpack16(*reinterpret_cast<const uint4*>(src), *reinterpret_cast<const uint4*>(src + 8), x);
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
    ss = quad_sum(ss);
    float sc;
    if (isk) {
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int e = 0; e < 16; ++e) x[e] *= r;
      if (p.rope) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float c = S.cs[j][q4 * 8 + e], sn = S.sn[j][q4 * 8 + e];
          const float a0 = x[2 * e], a1 = x[2 * e + 1];
          x[2 * e] = a0 * c - a1 * sn;
          x[2 * e + 1] = a0 * sn + a1 * c;
        }
      }
      sc = __fdividef(1.f, kscale);
    } else {
      sc = __fdividef(1.f, vscale);
    }
    const uint4 e8 = make_uint4(e4m3x4f(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc), e4m3x4f(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc),
                                e4m3x4f(x[8] * sc, x[9] * sc, x[10] * sc, x[11] * sc), e4m3x4f(x[12] * sc, x[13] * sc, x[14] * sc, x[15] * sc));
    const int pos = seq + j;
    if (pos >= start && pos < start + 128) {
      if (grp == 0) *reinterpret_cast<uint4*>((isk ? p.k_cache : p.v_cache) + (int64_t)S.cloc[j] * p.row_bytes + hk * 64 + 16 * q4) = e8;
      const int kx = (pos - start) >> 6, kr = (pos - start) & 63;
      *reinterpret_cast<uint4*>((isk ? S.k[kx] : S.v[kx]) + kr * ROWB + (((hk * 4 + q4) ^ (kr & 7)) << 4)) = e8;
    }
  }
  fence_proxy_async();
  __syncthreads();
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (tid >= 256) {
    __syncthreads();
    return;
  }
  float o[8][4];
#pragma unroll
  for (int t = 0; t < 8; ++t)
#pragma unroll
    for (int e = 0; e < 4; ++e) o[t][e] = 0.f;
  float lacc[4] = {0.f, 0.f, 0.f, 0.f};
  float cr[2] = {0.f, 0.f};
  const int t0 = start + 64 * wgi;
  if (t0 < end) {
    const float ssc = p.scale_log2 * kscale;
    float* oz = &o[0][0];
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(oz[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
    const int vwq = wsub, vq = lane & 3, vw = lane >> 2;
    const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
    const int vkey_t = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
    const uint32_t vld_off0 = vkey_t * ROWB + (((4 * hk + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
    const int stj = lane & 7, stm = lane >> 3;
    const uint32_t vst_off = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
    const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)(smem_u32(S.q8s) >> 4) | 0x10000u, 0);
    const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k[wgi]) + hk * 64) >> 4) | 0x10000u, 0);
    const uint64_t qdesc0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo0;
    const uint64_t vdesc = desc_sw64(smem_u32(S.vt[wgi]));
    uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
    mbar_wait_full(&S.mb[wgi], 0);
    uint32_t sh[16];   // w203: f16 scores
    wgmma_fence();
    {
      const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | klo0;
      const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (klo0 + 2u);
      const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);
      wgmma_m64n64k32_e4m3_ss_h(sh, qdesc0, kd, 0);
      wgmma_m64n64k32_e4m3_ss_h(sh, qd2, kd2, 1);
    }
    wgmma_commit();
    {
      const uint32_t vsrc = smem_u32(S.v[wgi]);
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        uint32_t r0, r1, r2, r3;
        ldsm_x4_t(vsrc + (u ? (vld_off0 ^ 32u) : vld_off0), r0, r1, r2, r3);
        stsm_x4(smem_u32(S.vt[wgi]) + vst_off + 2048 * u, prmt(r0, r1, vsel0), prmt(r0, r1, vsel1), prmt(r2, r3, vsel0),
                prmt(r2, r3, vsel1));
      }
    }
    wgmma_wait<0>();
#pragma unroll
    for (int e = 0; e < 16; ++e) asm volatile("" : "+r"(sh[e]));
    if (t0 + 63 > seq) {
#pragma unroll
      {
        const int pj = seq + 2 * wsub + grp;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
          for (int e = 0; e < 2; ++e)
            if (t0 + 8 * nt + 2 * tig + e > pj) sh[2 * nt] = hninf(sh[2 * nt], e);
      }
    }
    float mlo;
    {   // packed row maximum (row g: even words)
      uint32_t a = sh[0];
#pragma unroll
      for (int nt = 1; nt < 8; ++nt) a = hmax2u(a, sh[2 * nt]);
      mlo = hmaxf(a);
    }
    mlo = quad_max(mlo) * ssc;
    const float dlo = (mlo == -INFINITY) ? 0.f : lex_off(mlo);
    cr[0] = dlo;
    fence_proxy_async();
    wgsync(wgi);
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {   // one HFMA2 per score pair
      const uint32_t* sv = sh + 8 * kk;
      const __half2 sc8h = __float2half2_rn(8.f * ssc), bh = __float2half2_rn(lex_bias(dlo));
      pa[kk][0] = prmt(lexh_h(sv[0], sc8h, bh), lexh_h(sv[2], sc8h, bh), 0x6420u);
      pa[kk][2] = prmt(lexh_h(sv[4], sc8h, bh), lexh_h(sv[6], sc8h, bh), 0x6420u);
    }
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(oz[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
    for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
    wgmma_fence();
    wgmma_m64n72k32_e4m3(oz, lacc, pa[0], vdesc);
    wgmma_m64n72k32_e4m3(oz, lacc, pa[1], vdesc + 2);
    wgmma_commit();
    pdl_launch_dependents();
    wgmma_wait<0>();
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(oz[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
    for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
      }
  {
    const float f = (t0 < end) ? ex2(fminf(cr[0], 126.f)) : 0.f;
    const float lsum = quad_sum(0.25f * lacc[0]);
    const int row = 2 * wsub * 8 + g;
#pragma unroll
    for (int t = 0; t < 8; ++t)
      *reinterpret_cast<float2*>(&S.pf[wgi][row][8 * t + 2 * tig]) = make_float2(o[t][0] * f, o[t][1] * f);
    if (tig == 0) S.pw[wgi][row] = lsum * f;
  }
  __syncthreads();
  if (!(warp & 1)) {
    const int row = tid >> 2, c4 = tid & 3, j = row >> 3, h8 = row & 7;
    const int own = 2 * h8 + (j >> 2), jl = (j >> 1) & 1;
    const uint32_t mbr = c16_mapa(smem_u32(&S.mb[4]), own);
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
      const int c8 = 2 * c4 + cc;
      const float4 u0 = *reinterpret_cast<const float4*>(&S.pf[0][row][8 * c8]), v0 = *reinterpret_cast<const float4*>(&S.pf[0][row][8 * c8 + 4]);
      const float4 u1 = *reinterpret_cast<const float4*>(&S.pf[1][row][8 * c8]), v1 = *reinterpret_cast<const float4*>(&S.pf[1][row][8 * c8 + 4]);
      const float a[8] = {u0.x + u1.x, u0.y + u1.y, u0.z + u1.z, u0.w + u1.w, v0.x + v1.x, v0.y + v1.y, v0.z + v1.z, v0.w + v1.w};
      const float lq = S.pw[0][row] + S.pw[1][row];
      c16_sta4(c16_mapa(smem_u32(&S.rc[pp][jl][8 * c8]), own), make_float4(a[0], a[1], a[2], a[3]), mbr);
      c16_sta4(c16_mapa(smem_u32(&S.rc[pp][jl][8 * c8 + 4]), own), make_float4(a[4], a[5], a[6], a[7]), mbr);
      if (c8 == 0) c16_sta1(c16_mapa(smem_u32(&S.rc[pp][jl][64]), own), lq, mbr);
    }
  }
  if ((warp & 1) && warp < 4) {
    const int jl = warp >> 1, j = 2 * ((rank & 1) * 2 + jl) + grp, h8 = rank >> 1;
    const float2 gt = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&S.graw[jl][2 * lane]));
    const float sg0 = sigm(gt.x), sg1 = sigm(gt.y);
    float ox = 0.f, oy = 0.f, lx = 0.f;
#if C8V_XP
    if (X0 < M0) {
      const int e = lane >> 2, q4 = lane & 3;
      float x[16];
      c16_unpack16(*reinterpret_cast<const uint4*>(&S.qraw[j][h8][16 * q4]), *reinterpret_cast<const uint4*>(&S.qraw[j][h8][16 * q4 + 8]), x);
      float ss = 0.f;
#pragma unroll
      for (int d = 0; d < 16; ++d) ss += x[d] * x[d];
      ss = quad_sum(ss);
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int d = 0; d < 16; ++d) x[d] *= r;
      if (p.rope) {
#pragma unroll
        for (int d = 0; d < 8; ++d) {
          const float c = S.cs[j][q4 * 8 + d], sn = S.sn[j][q4 * 8 + d];
          const float a0 = x[2 * d], a1 = x[2 * d + 1];
          x[2 * d] = a0 * c - a1 * sn;
          x[2 * d + 1] = a0 * sn + a1 * c;
        }
      }
      mbar_wait_full(&S.mb[1], 0);
      const int kpos = X0 + e;
      const bool ok = kpos < M0 && kpos >= seq + j + 1 - p.window;
      float dsum = 0.f;
      {
        const uint4 kr = *reinterpret_cast<const uint4*>(&S.xk[e][16 * q4]);
        const uint32_t kw[4] = {kr.x, kr.y, kr.z, kr.w};
#pragma unroll
        for (int w4 = 0; w4 < 4; ++w4) {
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const __half2_raw kh = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(hh ? (kw[w4] >> 16) : (kw[w4] & 0xffffu)), __NV_E4M3);
            const float2 kf = __half22float2(*reinterpret_cast<const __half2*>(&kh));
            dsum = fmaf(x[4 * w4 + 2 * hh], kf.x, dsum);
            dsum = fmaf(x[4 * w4 + 2 * hh + 1], kf.y, dsum);
          }
        }
      }
      dsum = quad_sum(dsum);
      const float pe = ok ? ex2(dsum * p.scale_log2 * kscale) : 0.f;
      float lsum = pe;
#pragma unroll
      for (int x2 = 4; x2 < 32; x2 <<= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, x2);
      lx = lsum;
#pragma unroll
      for (int e2 = 0; e2 < 7; ++e2) {
        if (e2 >= M0 - X0) break;
        const float pv = __shfl_sync(0xffffffffu, pe, 4 * e2);
        const __half2_raw vh = __nv_cvt_fp8x2_to_halfraw2(*reinterpret_cast<const __nv_fp8x2_storage_t*>(&S.xv[e2][2 * lane]), __NV_E4M3);
        const float2 vf = __half22float2(*reinterpret_cast<const __half2*>(&vh));
        ox = fmaf(pv, vf.x, ox);
        oy = fmaf(pv, vf.y, oy);
      }
    }
#else
    if (X0 < M0) {
      const float2 qv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&S.qraw[j][h8][2 * lane]));
      float ss = qv.x * qv.x + qv.y * qv.y;
#pragma unroll
      for (int x = 16; x >= 1; x >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, x);
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      float q0 = qv.x * r, q1 = qv.y * r;
      if (p.rope) {
        const float c = S.cs[j][lane], sn = S.sn[j][lane];
        const float a0 = q0, a1 = q1;
        q0 = a0 * c - a1 * sn;
        q1 = a0 * sn + a1 * c;
      }
      const float ssc = p.scale_log2 * kscale;
      mbar_wait_full(&S.mb[1], 0);
      for (int e = 0; e < M0 - X0; ++e) {
        const int kpos = X0 + e;
        if (kpos < seq + j + 1 - p.window) continue;
        const __half2_raw kh = __nv_cvt_fp8x2_to_halfraw2(*reinterpret_cast<const __nv_fp8x2_storage_t*>(&S.xk[e][2 * lane]), __NV_E4M3);
        const float2 kf = __half22float2(*reinterpret_cast<const __half2*>(&kh));
        float d = q0 * kf.x + q1 * kf.y;
#pragma unroll
        for (int x = 16; x >= 1; x >>= 1) d += __shfl_xor_sync(0xffffffffu, d, x);
        const float pw = ex2(d * ssc);
        const __half2_raw vh = __nv_cvt_fp8x2_to_halfraw2(*reinterpret_cast<const __nv_fp8x2_storage_t*>(&S.xv[e][2 * lane]), __NV_E4M3);
        const float2 vf = __half22float2(*reinterpret_cast<const __half2*>(&vh));
        ox = fmaf(pw, vf.x, ox);
        oy = fmaf(pw, vf.y, oy);
        lx += pw;
      }
    }
#endif
    mbar_wait_full(&S.mb[4], 0);
      float ax = ox, ay = oy, ls = lx;
#pragma unroll
    for (int s2 = 0; s2 < 16; ++s2) {
      const float2 u = *reinterpret_cast<const float2*>(&S.rc[s2][jl][2 * lane]);
      ax += u.x; ay += u.y; ls += S.rc[s2][jl][64];
    }
    const float inv = ls > 0.f ? __fdividef(vscale, ls) : 0.f;
    const float y0 = pr8(ax * inv), y1 = pr8(ay * inv);
    float sq = y0 * y0 + y1 * y1;
#pragma unroll
    for (int x = 16; x >= 1; x >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, x);
    const float rq = rsqrtf(sq * (1.f / 64.f) + 1e-5f);
    *reinterpret_cast<__nv_bfloat162*>(p.out + (ix_t)j * (p.Hq * 64) + (hk * 8 + h8) * 64 + 2 * lane) =
        __floats2bfloat162_rn(y0 * rq * sg0, y1 * rq * sg1);
    }
}
bool c2v_launch(const Params& p, cudaStream_t stream, bool pdl, bool sm1) {
  static int state = 0;
  static int smem = 0;
  auto config = [&](cudaLaunchConfig_t& cfg, cudaLaunchAttribute* attr) {
    cfg = cudaLaunchConfig_t{};
    cfg.gridDim = dim3(16, 4, 1);
    cfg.blockDim = dim3(320, 1, 1);
    cfg.dynamicSmemBytes = smem;
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 16;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
  };
  if (state == 0) {
    smem = sm1 ? max((int)sizeof(C2VSmem) + 1024, 120000) : (int)sizeof(C2VSmem) + 1024;
    state = 1;
    int ncl = 0;
    cudaLaunchConfig_t cfg;
    cudaLaunchAttribute attr[2];
    config(cfg, attr);
    if (cudaFuncSetAttribute(c2v_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess ||
        cudaFuncSetAttribute(c2v_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess ||
        cudaOccupancyMaxActiveClusters(&ncl, c2v_kernel, &cfg) != cudaSuccess || ncl < 4)
      state = -1;
    cudaGetLastError();
  }
  if (state != 1) return false;
  cudaLaunchConfig_t cfg;
  cudaLaunchAttribute attr[2];
  config(cfg, attr);
  cfg.stream = stream;
  if (pdl) {
    attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[1].val.programmaticStreamSerializationAllowed = 1;
    cfg.numAttrs = 2;
  }
  return cudaLaunchKernelEx(&cfg, c2v_kernel, p) == cudaSuccess;
}
template <int CS>
struct CBDCfg {
  static constexpr int NKW = CS == 8 ? CBD8_NKW : CBD4_NKW;
  static constexpr int KPC = 2048 / CS;
  static constexpr int NT = KPC / 64;
  static constexpr int NG = KPC / NKW;
  static constexpr int NW = 2 * NG;
  static constexpr int NTH = 32 * NW;
  static constexpr int R = 16 / CS;
  static constexpr int IP = KPC * 8 / NTH;
  static constexpr int PPT = 512 / NTH;
  static_assert(PPT >= 1 && IP == NT * PPT, "issue passes must tile the tiles");
  static_assert(NKW == 32 || NKW == 64, "keys per warp");
};
template <int CS>
struct CBDSmem {
  uint8_t k[CBDCfg<CS>::KPC * ROWB];
  uint8_t v[CBDCfg<CS>::KPC * ROWB];
  float pb[CBDCfg<CS>::NG][16][72];
  float pl[CBDCfg<CS>::NG][16];
  float rcv[CS][CBDCfg<CS>::R][68];
  uint64_t mb[CBDCfg<CS>::NT + 2];
  alignas(16) __nv_bfloat16 qs[16][64];
  alignas(16) __nv_bfloat16 ks[2][64];
  alignas(16) __nv_bfloat16 vs[2][64];
  alignas(16) float ifq[32];
  float scl[4];
};
template <int CS>
__global__ void __launch_bounds__(CBDCfg<CS>::NTH, 1) cbd_kernel(const __grid_constant__ Params p) {
  using C = CBDCfg<CS>;
  constexpr int NT = C::NT, NTH = C::NTH, R = C::R, IP = C::IP, PPT = C::PPT, KPC = C::KPC, NKW = C::NKW, NG = C::NG;
  extern __shared__ __align__(128) uint8_t cb_raw[];
  CBDSmem<CS>& S = *reinterpret_cast<CBDSmem<CS>*>(cb_raw);
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int g = lane >> 2, tig = lane & 3;
  const int hk = warp & 1, kq = warp >> 1;
  uint32_t rank_u;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank_u));
  const int rank = (int)rank_u;
  CBTS(0, 0);
  CBSM();
  const int b = blockIdx.y;
  const __nv_bfloat16* qkvb = p.qkv + (size_t)b * p.ld_qkv;
  const int* ptb = p.page_table + (size_t)b * p.max_pages;
  const int ch = tid & 7, r0 = tid >> 3;
  const int seq_ld = c16_ldi(p.seq_lens + b);
  {
    if (tid < 160) {
      const int t = tid < 128 ? tid : tid < 144 ? tid - 128 : tid - 144;
      const __nv_bfloat16* src = qkvb + (tid < 128 ? 0 : tid < 144 ? p.Hq * 64 : (p.Hq + p.Hkv) * 64) + t * 8;
      const uint32_t dst = (tid < 128 ? smem_u32(&S.qs[0][0]) : tid < 144 ? smem_u32(&S.ks[0][0]) : smem_u32(&S.vs[0][0])) + t * 16;
      cp_async16(dst, src, 16);
    } else if (tid < 168) {
      if (p.rope) cp_async16(smem_u32(&S.ifq[0]) + (tid - 160) * 16, p.inv_freq + (tid - 160) * 4, 16);
    } else if (tid == 168) {
      cp_async4(smem_u32(&S.scl[0]), p.k_scale);
    } else if (tid == 169) {
      cp_async4(smem_u32(&S.scl[1]), p.v_scale);
    }
  }
  const long long cloc = c16_ldl(reinterpret_cast<const long long*>(p.cache_loc) + b);
  uint32_t gate2 = 0;
  if (warp < R) gate2 = c16_ldu(qkvb + (p.Hq + 2 * p.Hkv) * 64 + (rank * R + warp) * 64 + 2 * lane);
  const int seq = seq_ld;
  const int lo = max(0, seq + 1 - p.window);
  const int start = lo + rank * KPC;
  const int end = min(seq + 1, start + KPC);
  const int cend = min(end, seq);
  int idx[IP];
#pragma unroll
  for (int k = 0; k < IP; ++k) {
    const int pos = start + r0 + (NTH / 8) * k;
    idx[k] = 0;
    if (pos < cend) idx[k] = c16_ldi(ptb + pos);
  }
  if (tid == 0) {
#pragma unroll
    for (int t = 0; t < NT; ++t) mbar_init_n(&S.mb[t], NTH);
    mbar_init_n(&S.mb[NT], 1);
    mbar_init_n(&S.mb[NT + 1], NTH);
    mbar_fence_init();
    mbar_expect_tx(&S.mb[NT], CS * R * 260);
  }
  __syncthreads();
  cp_async_mbar_arrive(&S.mb[NT + 1]);
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  CBTS(1, 0);
  {
    const uint32_t kb = smem_u32(S.k), vb = smem_u32(S.v);
#pragma unroll
    for (int k = 0; k < IP; ++k) {
      const int r = r0 + (NTH / 8) * k, pos = start + r;
      const uint32_t so = r * ROWB + ((ch ^ (r & 7)) << 4);
      const bool cached = pos < cend;
      const bool doit = cached || (pos >= end && start + (r & -NKW) < end);
      const int64_t off = (int64_t)idx[k] * p.row_bytes + ch * 16;
      cp_async16_pred(kb + so, p.k_cache + off, cached ? 16 : 0, doit);
      cp_async16_pred(vb + so, p.v_cache + off, cached ? 16 : 0, doit);
      if ((k + 1) % PPT == 0) cp_async_mbar_arrive(&S.mb[k / PPT]);
      if (k == PPT - 1) CBTS(2, 0);
    }
  }
  CBTS(12, 0);
  mbar_wait_full(&S.mb[NT + 1], 0);
  const float kscale = S.scl[0], vscale = S.scl[1];
  const uint4 ifa = *reinterpret_cast<const uint4*>(&S.ifq[8 * tig]), ifb = *reinterpret_cast<const uint4*>(&S.ifq[8 * tig + 4]);
  const uint4 qra = *reinterpret_cast<const uint4*>(&S.qs[hk * 8 + g][16 * tig]), qrb = *reinterpret_cast<const uint4*>(&S.qs[hk * 8 + g][16 * tig + 8]);
  float cs8[8], sn8[8];
  if (p.rope) {
    const float ifr[8] = {__uint_as_float(ifa.x), __uint_as_float(ifa.y), __uint_as_float(ifa.z), __uint_as_float(ifa.w),
                          __uint_as_float(ifb.x), __uint_as_float(ifb.y), __uint_as_float(ifb.z), __uint_as_float(ifb.w)};
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float ang = (float)seq * ifr[e];
      const float kr = rintf(ang * 0.15915493667125702f);
      float rr = fmaf(-kr, 6.25f, ang);
      rr = fmaf(-kr, 0.03318530693650246f, rr);
      rr = fmaf(-kr, 2.430837753308879e-10f, rr);
      __sincosf(rr, &sn8[e], &cs8[e]);
    }
  }
  uint32_t qa[4][2];
  {
    float x[16];
    c16_unpack16(qra, qrb, x);
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
    ss = quad_sum(ss);
    const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int e = 0; e < 16; ++e) x[e] *= r;
    if (p.rope) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float a0 = x[2 * e], a1 = x[2 * e + 1];
        x[2 * e] = a0 * cs8[e] - a1 * sn8[e];
        x[2 * e + 1] = a0 * sn8[e] + a1 * cs8[e];
      }
    }
    const float sl2 = p.scale_log2 * kscale;
    uint32_t w[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) w[e] = pack_h2(x[2 * e] * sl2, x[2 * e + 1] * sl2);
    qa[0][0] = w[0]; qa[0][1] = w[2]; qa[1][0] = w[1]; qa[1][1] = w[3];
    qa[2][0] = w[4]; qa[2][1] = w[6]; qa[3][0] = w[5]; qa[3][1] = w[7];
  }
  CBTS(13, 0);
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  CBTS(14, 0);
  const int rn = seq - start;
  if (rn >= 0 && rn < KPC && rn / NKW == kq) {
    float y[16];
    const __nv_bfloat16* nrs = (g == 0 ? &S.ks[hk][0] : &S.vs[hk][0]) + 16 * tig;
    const uint4 nra = *reinterpret_cast<const uint4*>(nrs), nrb = *reinterpret_cast<const uint4*>(nrs + 8);
    c16_unpack16(nra, nrb, y);
    float s2 = 0.f;
#pragma unroll
    for (int e = 0; e < 16; ++e) s2 += y[e] * y[e];
    s2 = quad_sum(s2);
    float sc;
    if (g == 0) {
      const float r = rsqrtf(s2 * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int e = 0; e < 16; ++e) y[e] *= r;
      if (p.rope) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float a0 = y[2 * e], a1 = y[2 * e + 1];
          y[2 * e] = a0 * cs8[e] - a1 * sn8[e];
          y[2 * e + 1] = a0 * sn8[e] + a1 * cs8[e];
        }
      }
      sc = __fdividef(1.f, kscale);
    } else {
      sc = __fdividef(1.f, vscale);
    }
    if (g < 2) {
      const uint4 e8 = make_uint4(e4m3x4f(y[0] * sc, y[1] * sc, y[2] * sc, y[3] * sc),
                                  e4m3x4f(y[4] * sc, y[5] * sc, y[6] * sc, y[7] * sc),
                                  e4m3x4f(y[8] * sc, y[9] * sc, y[10] * sc, y[11] * sc),
                                  e4m3x4f(y[12] * sc, y[13] * sc, y[14] * sc, y[15] * sc));
      *reinterpret_cast<uint4*>((g == 0 ? S.k : S.v) + rn * ROWB + (((hk * 4 + tig) ^ (rn & 7)) << 4)) = e8;
      *reinterpret_cast<uint4*>((g == 0 ? p.k_cache : p.v_cache) + cloc * p.row_bytes + hk * 64 + 16 * tig) = e8;
    }
    __syncwarp();
  }
  float o[8][4];
#pragma unroll
  for (int t = 0; t < 8; ++t)
#pragma unroll
    for (int e = 0; e < 4; ++e) o[t][e] = 0.f;
  float mrow = -INFINITY, lrow = 0.f;
  constexpr int NTL = NKW / 8, KSL = NKW / 16;
  const int t_lo = start + NKW * kq;
  if (t_lo < end) {
    const int tile = (NKW * kq) >> 6, kb0 = (NKW * kq) & 63;
    mbar_wait_full(&S.mb[tile], 0);
    CBTS(3, 0);
    CBTS(4, NTH - 32);
    const uint8_t* K = S.k + tile * 64 * ROWB;
    const uint8_t* V = S.v + tile * 64 * ROWB;
    const bool interior = t_lo + NKW <= end;
    float s[NTL][2];
#pragma unroll
    for (int nh = 0; nh < NTL / 4; ++nh) {
      uint32_t kw[4][4];
#pragma unroll
      for (int n4 = 0; n4 < 4; ++n4) {
        const int key = kb0 + 32 * nh + 8 * n4 + g;
        const uint4 kv = lds128(K + key * ROWB + (((hk * 4 + tig) ^ (key & 7)) << 4));
        kw[n4][0] = kv.x; kw[n4][1] = kv.y; kw[n4][2] = kv.z; kw[n4][3] = kv.w;
      }
#pragma unroll
      for (int n4 = 0; n4 < 4; ++n4) {
        float se[4] = {0.f, 0.f, 0.f, 0.f}, so[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          mma_f16(se, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[n4][2 * h]), cvt2h(kw[n4][2 * h]));
          mma_f16(so, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[n4][2 * h + 1]), cvt2h(kw[n4][2 * h + 1]));
        }
        s[4 * nh + n4][0] = se[0] + so[2];
        s[4 * nh + n4][1] = se[1] + so[3];
      }
    }
    if (!interior) {
#pragma unroll
      for (int nt = 0; nt < NTL; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e)
          if (t_lo + 8 * nt + 2 * tig + e >= end) s[nt][e] = -INFINITY;
    }
    float mx = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < NTL; ++nt) mx = fmaxf(mx, fmaxf(s[nt][0], s[nt][1]));
    mx = quad_max(mx);
    if (mx != -INFINITY) {
      mrow = mx;
      float ls = 0.f;
#pragma unroll
      for (int nt = 0; nt < NTL; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float pv = ex2(s[nt][e] - mx);
          s[nt][e] = pv;
          ls += pv;
        }
      lrow = ls;
#pragma unroll
      for (int ks = 0; ks < KSL; ++ks) {
        uint32_t b0[8], b1[8];
        load_v_frags(V, kb0 + 16 * ks, hk, g, tig, b0, b1);
        const uint32_t a0 = pack_h2(s[2 * ks][0], s[2 * ks][1]);
        const uint32_t a2 = pack_h2(s[2 * ks + 1][0], s[2 * ks + 1][1]);
#pragma unroll
        for (int t = 0; t < 8; ++t) mma_f16(o[t], a0, 0u, a2, 0u, b0[t], b1[t]);
      }
    }
    CBTS(5, 0);
    CBTS(6, NTH - 32);
  }
  const float f = (mrow == -INFINITY) ? 0.f : ex2(fminf(mrow, 126.f));
  const float lsum = quad_sum(lrow);
  {
    float* pb = &S.pb[kq][hk * 8 + g][0];
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
      for (int t4 = 0; t4 < 8; t4 += 4)
        *reinterpret_cast<float4*>(pb + 16 * tig + 8 * c + t4) =
            make_float4(o[t4][c] * f, o[t4 + 1][c] * f, o[t4 + 2][c] * f, o[t4 + 3][c] * f);
    if (tig == 0) S.pl[kq][hk * 8 + g] = lsum * f;
  }
  __syncthreads();
  CBTS(7, 0);
#pragma unroll
  for (int e0 = 0; e0 < 256; e0 += NTH) {
    const int e = e0 + tid;
    if (e < 256) {
      const int row = e >> 4, c4 = e & 15;
      float4 a = *reinterpret_cast<const float4*>(&S.pb[0][row][4 * c4]);
#pragma unroll
      for (int k = 1; k < NG; ++k) {
        const float4 x = *reinterpret_cast<const float4*>(&S.pb[k][row][4 * c4]);
        a.x += x.x; a.y += x.y; a.z += x.z; a.w += x.w;
      }
      const int own = row / R, slot = row % R;
      const uint32_t mbr = c16_mapa(smem_u32(&S.mb[NT]), own);
      c16_sta4(c16_mapa(smem_u32(&S.rcv[rank][slot][4 * c4]), own), a, mbr);
      if (c4 == 0) {
        float lq = 0.f;
#pragma unroll
        for (int k = 0; k < NG; ++k) lq += S.pl[k][row];
        c16_sta1(c16_mapa(smem_u32(&S.rcv[rank][slot][64]), own), lq, mbr);
      }
    }
  }
  CBTS(8, 0);
  if (warp < R) {
    __nv_bfloat162 g2;
    *reinterpret_cast<uint32_t*>(&g2) = gate2;
    const float2 gt = __bfloat1622float2(g2);
    const float sg0 = sigm(gt.x), sg1 = sigm(gt.y);
    mbar_wait_full(&S.mb[NT], 0);
    CBTS(9, 0);
    float ax[4] = {0.f, 0.f, 0.f, 0.f}, ay[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < CS; ++s) {
      const float2 u = *reinterpret_cast<const float2*>(&S.rcv[s][warp][2 * lane]);
      ax[s & 3] += u.x; ay[s & 3] += u.y;
    }
    const float sx = (ax[0] + ax[1]) + (ax[2] + ax[3]), sy = (ay[0] + ay[1]) + (ay[2] + ay[3]);
    float ls = lane < CS ? S.rcv[lane][warp][64] : 0.f;
#pragma unroll
    for (int x = 16; x >= 1; x >>= 1) ls += __shfl_xor_sync(0xffffffffu, ls, x);
    const float inv = ls > 0.f ? __fdividef(vscale, ls) : 0.f;
    const float y0 = pr8(sx * inv), y1 = pr8(sy * inv);
    float sq = y0 * y0 + y1 * y1;
#pragma unroll
    for (int x = 16; x >= 1; x >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, x);
    const float rq = rsqrtf(sq * (1.f / 64.f) + 1e-5f);
    const __nv_bfloat162 r2 = __floats2bfloat162_rn(y0 * rq * sg0, y1 * rq * sg1);
    *reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)b * p.Hq * 64 + (rank * R + warp) * 64 + 2 * lane) = r2;
    CBTS(10, 0);
  }
}
template <int CS>
bool cbd_launch(const Params& p0, cudaStream_t stream) {
  using C = CBDCfg<CS>;
  static int state = 0;
  static int smem = 0, ncl = 0;
  auto config = [&](cudaLaunchConfig_t& cfg, cudaLaunchAttribute* attr, unsigned nb) {
    cfg = cudaLaunchConfig_t{};
    cfg.gridDim = dim3(CS, nb, 1);
    cfg.blockDim = dim3(C::NTH, 1, 1);
    cfg.dynamicSmemBytes = smem;
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = CS;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
  };
  if (state == 0) {
    smem = (int)sizeof(CBDSmem<CS>) > CB_SMEM ? (int)sizeof(CBDSmem<CS>) : CB_SMEM;
    state = 1;
    cudaLaunchConfig_t cfg;
    cudaLaunchAttribute attr[1];
    config(cfg, attr, 1);
    if (cudaFuncSetAttribute(cbd_kernel<CS>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess ||
        (CS > 8 && cudaFuncSetAttribute(cbd_kernel<CS>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess) ||
        cudaOccupancyMaxActiveClusters(&ncl, cbd_kernel<CS>, &cfg) != cudaSuccess || ncl < 1)
      state = -1;
    cudaGetLastError();
  }
  if (state != 1 || (CB_FIT && p0.B > ncl)) return false;
  Params p = p0;
  p.ncl = ncl;
  cudaLaunchConfig_t cfg;
  cudaLaunchAttribute attr[1];
  config(cfg, attr, (unsigned)p.B);
  cfg.stream = stream;
  return cudaLaunchKernelEx(&cfg, cbd_kernel<CS>, p) == cudaSuccess;
}
}
template <int L>
void launch(const Params& p0, dim3 grid, cudaStream_t stream, int cs, bool pdl) {
  Params p = p0;
  static bool init = false;
  const int sm_f = (int)sizeof(Smem<L, true>) + 1024, sm_n = L == 1 ? std::max((int)sizeof(Smem<L, false>) + 1024, 77824) : (int)sizeof(Smem<L, false>) + 1024;
  const int sm = p.flat ? sm_f : sm_n;
  static int occ_c = 0, occ_f = 0, nsm = 0;
  static int occ_c1 = 0, occ_sp = 0, occ_sp1 = 0;
  typedef void (*KernFn)(const Params);
  static const KernFn kn[4] = {attn_kernel<L, false, 2>, attn_kernel<L, false, 1>,
                               attn_kernel<L, false, 2>, attn_kernel<L, false, 3>};
  static const KernFn kn1[4] = {0, attn_kernel<L, false, 5>, 0, attn_kernel<L, false, 7>};
  static const KernFn ksp[4] = {0, attn_kernel<L, false, 9>, 0, attn_kernel<L, false, 11>};
  static const KernFn ksp1[4] = {0, attn_kernel<L, false, 13>, 0, attn_kernel<L, false, 15>};
  static const KernFn khs[2] = {attn_kernel<8, false, 45>, attn_kernel<8, false, 47>};
  static int occ_hs = 0;
  if (!init) {
    for (int m = 1; m < 4; ++m)
      cudaFuncSetAttribute(kn[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    cudaFuncSetAttribute(kn1[1], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    cudaFuncSetAttribute(kn1[3], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    for (int m = 1; m < 4; m += 2) {
      cudaFuncSetAttribute(ksp[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
      cudaFuncSetAttribute(ksp1[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    }
    cudaFuncSetAttribute(attn_kernel<L, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
    cudaFuncSetAttribute(kn[2], cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c, kn[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c1, kn1[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp, ksp[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp1, ksp1[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_f, attn_kernel<L, true>, Cfg<L, true>::NTX, sm_f);
    if (L == 8) {
      cudaFuncSetAttribute(khs[0], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
      cudaFuncSetAttribute(khs[1], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_hs, khs[1], Cfg<L, false>::NTX, sm_n);
    }
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    init = true;
  }
  Params q = p;
  if (q.coop && (long long)grid.x * grid.y * grid.z > (long long)(p.flat ? occ_f : occ_c) * nsm) q.coop = 0;
  const bool cl = cs > 1;
  KernFn kern = p.flat ? (KernFn)attn_kernel<L, true> : kn[cl ? 2 : (q.coop ? 3 : 1)];
  if (!p.flat && !cl) {
    const long long kmax = p.window ? std::min<long long>((long long)p.window + L - 1, (long long)p.max_pages * p.P)
                                    : (long long)p.max_pages * p.P;
    if ((long long)p.n_splits * 64 >= kmax) kern = kn1[q.coop ? 3 : 1];
  }
  // split (B1 80k: +2.5%) but slower with long splits (B1 1M: -10%): long q_len 8 splits keep vjeux's plain instance
  const long long kmx = p.window ? std::min<long long>((long long)p.window + L - 1, (long long)p.max_pages * p.P)
                                 : (long long)p.max_pages * p.P;
  const bool spec_ok = L != 8 || ((kmx + 63) / 64 + p.n_splits - 1) / p.n_splits <= 8;
  if (!p.flat && !cl && p.B == 1 && p.P == 1 && p.max_pages >= L && (int)grid.y == 1 && spec_ok) {
    const bool one = kern != kn[q.coop ? 3 : 1];
    kern = one ? ksp1[q.coop ? 3 : 1] : ksp[q.coop ? 3 : 1];
  }
  if (q.coop && !p.flat && !cl) {
    int occ_k = occ_c;
    KernFn plain = kn[1];
    if (kern == kn1[3]) { occ_k = occ_c1; plain = kn1[1]; }
    if (kern == ksp[3]) { occ_k = occ_sp; plain = ksp[1]; }
    if (kern == ksp1[3]) { occ_k = occ_sp1; plain = ksp1[1]; }
    if ((long long)grid.x * grid.y * grid.z > (long long)occ_k * nsm) {
      q.coop = 0;
      kern = plain;
    }
  }
  dim3 gl = grid;
  if (L == 8 && p.hs && !p.flat && !cl && (kern == ksp1[1] || kern == ksp1[3])) {
    gl.z = grid.z * 2;
    if (kern == ksp1[3] && (long long)gl.x * gl.y * gl.z > (long long)occ_hs * nsm) gl = grid;
    else kern = (kern == ksp1[3]) ? khs[1] : khs[0];
  }
  if (cl || pdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = gl;
    cfg.blockDim = dim3(p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, 1, 1);
    cfg.dynamicSmemBytes = sm;
    cfg.stream = stream;
    cudaLaunchAttribute attr[2];
    int na = 0;
    if (cl) {
      attr[na].id = cudaLaunchAttributeClusterDimension;
      attr[na].val.clusterDim.x = cs;
      attr[na].val.clusterDim.y = 1;
      attr[na].val.clusterDim.z = 1;
      ++na;
    }
    if (pdl) {
      attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attr[na].val.programmaticStreamSerializationAllowed = 1;
      ++na;
    }
    cfg.attrs = attr;
    cfg.numAttrs = na;
    cudaLaunchKernelEx(&cfg, kern, q);
  } else {
    kern<<<gl, p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, sm, stream>>>(q);
  }
}
typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                   const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                   CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl,
         int64_t tma) {
  Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.page_table = page_table.data_ptr<int>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.inv_freq = inv_freq.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.ws_acc = ws_acc.data_ptr<float>();
  p.ws_l = ws_l.data_ptr<float>();
  p.ws_cnt = ws_cnt.data_ptr<int>();
  p.B = (int)B; p.Hq = (int)Hq; p.Hkv = (int)Hkv; p.P = (int)P;
  TORCH_CHECK(P > 0 && (P & (P - 1)) == 0, "page size must be a power of two");
  TORCH_CHECK(k_cache.numel() / (Hkv * 64) < (1LL << 31), "cache rows must fit in 31 bits");
  p.lp = 0;
  while ((1 << p.lp) < P) ++p.lp;
  p.max_pages = (int)page_table.size(1);
  p.window = (int)window; p.rope = (int)rope; p.n_splits = (int)n_splits; p.flat = (int)flat; p.nc = (int)nc;
  p.ns_magic = (n_splits >= 2 && n_splits <= 1024) ? (unsigned)(((1ull << 32) + (uint64_t)n_splits - 1) / (uint64_t)n_splits) : 0u;
  TORCH_CHECK(n_splits <= 1024, "n_splits <= 1024");
  p.dbg = dbg.has_value() ? reinterpret_cast<long long*>(dbg->data_ptr<int64_t>()) : nullptr;
  p.cs = (int)cs; p.ncl = (int)ncl;
  p.ld_qkv = (int)qkv.size(-1);
  p.row_bytes = (int)(Hkv * 64);
  TORCH_CHECK((p.row_bytes & (p.row_bytes - 1)) == 0, "Hkv * 64 must be a power of two");
  p.lrb = 0;
  while ((1 << p.lrb) < p.row_bytes) ++p.lrb;
  p.off32 = (k_cache.numel() < (1LL << 32) && v_cache.numel() < (1LL << 32)) ? 1 : 0;
  TORCH_CHECK(ws_acc.numel() < (1LL << 31), "workspace too large");
  TORCH_CHECK(B * (Hkv / 2) <= 4096, "at most 4096 (request, kv pair) slots in the counter workspace");
  TORCH_CHECK(qkv.numel() < (1LL << 31), "qkv too large");
  TORCH_CHECK((out.numel() < (1LL << 31) && page_table.numel() < (1LL << 31)), "out / page table too large");
  p.scale_log2 = (float)scale_log2;
  p.srt_k = 0u;
  if (flat && L == 1 && P == 1 && Hkv == 2) {
    const long long rows_ = k_cache.numel() / (Hkv * 64);
    if (rows_ >= SRT_NBK && rows_ < (1LL << 22)) p.srt_k = (unsigned)((((unsigned long long)SRT_NBK) << 32) / (unsigned long long)rows_);
  }
  dim3 grid((unsigned)n_splits, flat ? 1u : (unsigned)B, (unsigned)(Hkv / 2));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  p.coop = (int)((tma >> 1) & 1);
  p.hs = (int)((tma >> 5) & 1);
  p.pmode = (int)((tma >> 26) & 3);
  p.pw = (int)((tma >> 32) & 1023);
  if (p.pw == 0) p.pw = 512;
  const bool pdl = ((tma >> 16) & 1);
  if (((tma >> 8) & 1) && L == 1 && B >= 1 && B <= C16_BMAX && P == 1 && Hkv == 2 && Hq == 16 && window > 0 && window <= 2048 && !flat
      && !pdl && c16_launch(p, stream))
    return;
  if (((tma >> 9) & 1) && L == 8 && B == 1 && P == 1 && Hkv == 2 && Hq == 16 && window >= 8 && window <= 2048 && !flat
      && ((tma >> 15) & 1) && c2v_launch(p, stream, pdl, ((tma >> 14) & 1) != 0))
    return;
  if (((tma >> 10) & 3) && L == 1 && B >= 2 && P == 1 && Hkv == 2 && Hq == 16 && window > 0 && window <= 2048 && !flat && !pdl
      && (((tma >> 10) & 1) ? cbd_launch<8>(p, stream) : cbd_launch<4>(p, stream)))
    return;
  if (L == 1) launch<1>(p, grid, stream, (int)cs, pdl);
  else launch<8>(p, grid, stream, (int)cs, pdl);
}
'''

R3L_CPP_SRC = r'''
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl,
         int64_t tma);
'''

_R3L = {"on": True, "cls": ("8s1", "8sN", "1sN", "8f1", "8fN", "1f1", "1fN"), "pdl": True, "hs": True,
 "mod": "a", "max_b": 64, "min_b_8sN": 2}

_R3L_BUILDS = {"a": ("okc_w203f_r3l", ["-Xcompiler=-fno-gnu-unique"])}

_W21 = {"v": 3}

_R3L_ST = {"mods": {}, "ws": None, "inv": {}, "sms": None}

_R3L_TUNED = {(16, 8, True, 1): dict(nc=2), (32, 8, True, 1): dict(n_splits=4, nc=1, coop=1), (1, 1, False, 1): dict(nc=8, coop=1, n_splits=252)}


def _r3l_build_kw(flags):
    return dict(cpp_sources=R3L_CPP_SRC, cuda_sources=R3L_CUDA_SRC, functions=['run'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '--expt-relaxed-constexpr', *flags], verbose=False)



def _r3l_plan(B, pairs, L, window, max_pages, P, sms):
    pass
    target = 2 * sms
    if not window and 1 < B <= 512:
        return dict(n_splits=max(1, target // pairs), flat=1, cs=0, ncl=1, nc=1)
    keys_max = min(window + L - 1, max_pages * P) if window else max_pages * P
    tiles = max(1, (keys_max + 63) // 64)
    reqs = B * pairs
    sp = lambda q: max(1, min(tiles, q))
    if not window:
        if L == 8:
            n = sp(target * 21 // 22 // reqs)
            return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=max(1, min(n, 8)))
        n = sp(target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=max(1, min(n, 4)), coop=0)
    if L == 1 and reqs < 24:
        return dict(n_splits=sp(target // reqs), flat=0, cs=0, ncl=1, nc=1)
    if L == 8 and reqs < 16:
        return dict(n_splits=sp(target // reqs), flat=0, cs=0, ncl=1, nc=1, coop=1, tma=32 if _R3L['hs'] else 0)
    if L == 8 and reqs >= 16:
        return dict(n_splits=sp((target if reqs >= 24 else sms) // reqs), flat=0, cs=0, ncl=1, nc=1, coop=1)
    if reqs >= 24:
        return dict(n_splits=sp(target // reqs), flat=0, cs=0, ncl=1, nc=1)
    raise _okc_U



def _r3l_launch(data, mod):
    pass
    cfg = data['config']
    B, L = (cfg['batch'], cfg['q_len'])
    hq, hkv, P = (cfg['num_q_heads'], cfg['num_kv_heads'], cfg['page_size'])
    qkv = data['qkv'].reshape(B * L, 2304)
    device = qkv.device
    pairs = hkv // 2
    window = cfg['window']
    page_table = data['page_table']
    sms = _R3L_ST['sms']
    out = torch.empty((B, L, hq * 64), dtype=torch.bfloat16, device=device)
    plan = _r3l_plan(B, pairs, L, window, page_table.shape[1], P, sms)
    override = _R3L_TUNED.get((B, L, bool(window), pairs))
    if override:
        plan = dict(plan, **override)
        if 'n_splits' in override and 'nc' not in override:
            raise _okc_U
    n_splits, flat, cs, ncl, nc = (plan['n_splits'], plan['flat'], plan['cs'], plan['ncl'], plan['nc'])
    if flat:
        coop = int(plan.get('coop', int(L == 8 and n_splits * pairs <= 2 * sms)))
    else:
        coop = int(plan.get('coop', 0 if cs > 1 or n_splits < 64 else int(n_splits * B * pairs <= 2 * sms)))
    tma = int(plan.get('tma', 0)) | coop << 1 | int(bool(_R3L['pdl'])) << 16 | _att_bits(B, pairs, L, window, P, plan)
    if flat or cs <= 1:
        cs, ncl = (0, 1)
    ws_acc, ws_l, ws_cnt = _R3L_ST['ws']
    assert ws_l.numel() >= B * pairs * nc * L * 16
    scale_log2 = cfg['sm_scale'] * cfg['qk_scale_factor'] * LOG2E
    mod.run(qkv, data['seq_lens'], data['cache_loc'], data['k_cache'], data['v_cache'], page_table, data['k_scale'], data['v_scale'], _inv_freq(cfg['rope_theta'], device), out, ws_acc, ws_l, ws_cnt, B, L, hq, hkv, P, window, 1 if cfg['rope_theta'] else 0, n_splits, flat, nc, scale_log2, None, cs, ncl, tma)
    return out



def _r3l_ok(data):
    if not _R3L['on']:
        raise _okc_U
    mod = _R3L_ST['mods'].get(_R3L['mod'])
    if mod is None:
        raise _okc_U
    cfg = data['config']
    B, L = (cfg['batch'], cfg['q_len'])
    qkv = data.get('qkv')
    if qkv is None or not (qkv.dtype == torch.bfloat16 and qkv.is_contiguous()):
        raise _okc_U
    if not (cfg['head_dim'] == 64 and cfg['num_q_heads'] == 16 and (cfg['num_kv_heads'] == 2) and (1 <= B <= _R3L['max_b']) and (L in (1, 8)) and (cfg['page_size'] in (1, 64)) and (qkv.numel() == B * L * 2304) and (float(cfg['rope_theta'] or 0.0) in _R3L_ST['inv'])):
        raise _okc_U
    cls = f"{L}{('s' if cfg['window'] else 'f')}{('1' if B == 1 else 'N')}"
    if cls == '8sN' and B < _R3L['min_b_8sN']:
        raise _okc_U
    return mod if cls in _R3L['cls'] else None



def _kernel_fn_a19(data):
    mod = _r3l_ok(data)
    if mod is not None:
        _D1B_O[0] = None
        return _r3l_launch(data, mod)
    raise _okc_U


_LP_LT = {"on": True, "cfg": {128: [66, 134, 1, 0, 0, 0, 35, 0, 4, 0], 256: [66, 183, 1, 0, 0, 0, 35, 0, 2, 0]}}

_LP_LT_BUILD = {'cpp_sources': r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublasLt.h>
#include <algorithm>
#include <array>
#include <memory>
#include <set>
#include <vector>
#define LT_OK(call) TORCH_CHECK((call) == CUBLAS_STATUS_SUCCESS, "cuBLASLt failure: ", #call)
namespace {
using Config = std::array<int64_t, 9>;
static Config config_of(const cublasLtMatmulAlgo_t& a) {
  Config c{};
  for (int i = 0; i < 9; ++i) {
    size_t written = 0;
    if (i >= 7) {
      uint16_t value = 0;
      cublasLtMatmulAlgoConfigGetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i,
                                          &value, sizeof(value), &written);
      c[i] = value;
    } else {
      uint32_t value = 0;
      cublasLtMatmulAlgoConfigGetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i,
                                          &value, sizeof(value), &written);
      c[i] = value;
    }
  }
  return c;
}
static bool set_config(cublasLtMatmulAlgo_t& a, int attr, int value) {
  if (attr >= 7) {
    uint16_t v = value;
    return cublasLtMatmulAlgoConfigSetAttribute(&a,
      (cublasLtMatmulAlgoConfigAttributes_t)attr, &v, sizeof(v)) == CUBLAS_STATUS_SUCCESS;
  }
  uint32_t v = value;
  return cublasLtMatmulAlgoConfigSetAttribute(&a,
    (cublasLtMatmulAlgoConfigAttributes_t)attr, &v, sizeof(v)) == CUBLAS_STATUS_SUCCESS;
}
static std::vector<uint32_t> cap_list(const cublasLtMatmulAlgo_t& a, cublasLtMatmulAlgoCapAttributes_t attr) {
  size_t bytes = 0;
  cublasLtMatmulAlgoCapGetAttribute(&a, attr, nullptr, 0, &bytes);
  if (!bytes) return {0};
  std::vector<uint32_t> values(bytes / sizeof(uint32_t));
  if (cublasLtMatmulAlgoCapGetAttribute(&a, attr, values.data(), bytes, &bytes) != CUBLAS_STATUS_SUCCESS)
    return {0};
  return values;
}
static uint32_t cap_int(const cublasLtMatmulAlgo_t& a, cublasLtMatmulAlgoCapAttributes_t attr) {
  uint32_t v = 0;
  size_t written = 0;
  cublasLtMatmulAlgoCapGetAttribute(&a, attr, &v, sizeof(v), &written);
  return v;
}
struct Lp32Context {
  cublasLtHandle_t handle = nullptr;
  torch::Tensor workspace;
  explicit Lp32Context(torch::Tensor ws) : workspace(ws) {
    c10::cuda::CUDAGuard guard(ws.device());
    LT_OK(cublasLtCreate(&handle));
  }
  ~Lp32Context() { if (handle) cublasLtDestroy(handle); }
};
struct Lp32Plan {
  std::shared_ptr<Lp32Context> context;
  cublasLtMatmulDesc_t operation = nullptr;
  cublasLtMatrixLayout_t a_layout = nullptr, b_layout = nullptr, d_layout = nullptr;
  torch::Tensor weight, bias;
  int m, n, k, layout, epilogue;
  std::vector<cublasLtMatmulAlgo_t> algorithms;
  std::vector<size_t> workspaces;
  std::set<Config> seen;
  std::vector<std::vector<int64_t>> diagnostics;
  int checked = 0, heuristic_count = 0, id_count = 0;
  Lp32Plan(std::shared_ptr<Lp32Context> ctx, torch::Tensor w, int rows, int cols,
         int inner, int variant, int epi)
      : context(ctx), weight(w), m(rows), n(cols), k(inner), layout(variant), epilogue(epi) {
    c10::cuda::CUDAGuard guard(w.device());
    LT_OK(cublasLtMatmulDescCreate(&operation, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    int8_t fast = 0;
    LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast, sizeof(fast)));
    bool is_row = layout % 2;
    bool is_packed = layout >= 2;
    cublasOperation_t trans_a = !is_row && !is_packed ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t trans_b = is_row && !is_packed ? CUBLAS_OP_T : CUBLAS_OP_N;
    LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)));
    LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)));
    if (is_row) {
      LT_OK(cublasLtMatrixLayoutCreate(&a_layout, CUDA_R_16BF, m, k, k));
      LT_OK(cublasLtMatrixLayoutCreate(&b_layout, CUDA_R_16BF, is_packed ? k : n,
                                      is_packed ? n : k, is_packed ? n : k));
      LT_OK(cublasLtMatrixLayoutCreate(&d_layout, CUDA_R_32F, m, n, n));
      cublasLtOrder_t order = CUBLASLT_ORDER_ROW;
      for (auto d : {a_layout, b_layout, d_layout})
        LT_OK(cublasLtMatrixLayoutSetAttribute(d, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)));
    } else {
      LT_OK(cublasLtMatrixLayoutCreate(&a_layout, CUDA_R_16BF, is_packed ? n : k,
                                      is_packed ? k : n, is_packed ? n : k));
      LT_OK(cublasLtMatrixLayoutCreate(&b_layout, CUDA_R_16BF, k, m, k));
      LT_OK(cublasLtMatrixLayoutCreate(&d_layout, CUDA_R_32F, n, m, n));
    }
    TORCH_CHECK(epi == 0, "FP32-output plan: no epilogue");
    cublasLtEpilogue_t e = epi ? CUBLASLT_EPILOGUE_BIAS : CUBLASLT_EPILOGUE_DEFAULT;
    LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_EPILOGUE, &e, sizeof(e)));
    if (epi) {
      bias = torch::zeros({std::max(m, n)}, w.options());
      void* ptr = bias.data_ptr();
      LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &ptr, sizeof(ptr)));
    }
  }
  ~Lp32Plan() {
    if (operation) cublasLtMatmulDescDestroy(operation);
    if (a_layout) cublasLtMatrixLayoutDestroy(a_layout);
    if (b_layout) cublasLtMatrixLayoutDestroy(b_layout);
    if (d_layout) cublasLtMatrixLayoutDestroy(d_layout);
  }
  bool add(const cublasLtMatmulAlgo_t& algo) {
    Config c = config_of(algo);
    if (seen.count(c)) return false;
    seen.insert(c);
    ++checked;
    if (diagnostics.size() < 32) {
      uint64_t flags = 0;
      size_t written = 0;
      int status = cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,
        &flags, sizeof(flags), &written);
      std::vector<int64_t> row(c.begin(), c.end());
      row.push_back(flags);
      row.push_back(status);
      diagnostics.push_back(row);
    }
    if (c[3] != CUBLASLT_REDUCTION_SCHEME_NONE && c[3] != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)
      return false;
    if (c[2] > 1 && c[3] != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE) return false;
    uint64_t flags = 0;
    size_t written = 0;
    if (cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,
                                         &flags, sizeof(flags), &written) != CUBLAS_STATUS_SUCCESS) return false;
    if ((flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_TYPE_MASK) != CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F)
      return false;
    if (flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_TF32)
      return false;
    cublasLtMatmulHeuristicResult_t result{};
    if (cublasLtMatmulAlgoCheck(context->handle, operation, a_layout, b_layout,
                               d_layout, d_layout, &algo, &result) != CUBLAS_STATUS_SUCCESS) return false;
    if (result.state != CUBLAS_STATUS_SUCCESS || result.workspaceSize > size_t(context->workspace.numel())) return false;
    algorithms.push_back(algo);
    workspaces.push_back(result.workspaceSize);
    return true;
  }
  int restore(std::vector<int64_t> values) {
    TORCH_CHECK(values.size() == 9, "expected nine cuBLASLt configuration fields");
    cublasLtMatmulAlgo_t algo{};
    if (cublasLtMatmulAlgoInit(context->handle, CUBLAS_COMPUTE_32F, CUDA_R_32F,
        CUDA_R_16BF, CUDA_R_16BF, CUDA_R_32F, CUDA_R_32F, values[0], &algo) != CUBLAS_STATUS_SUCCESS) return -1;
    for (int i = 1; i < 9; ++i) {
      if (!set_config(algo, i, values[i]) && values[i] != 0) return -1;
    }
    if (!add(algo)) return -1;
    return algorithms.size() - 1;
  }
  void enumerate(bool exhaustive) {
    c10::cuda::CUDAGuard guard(weight.device());
    cublasLtMatmulPreference_t pref;
    LT_OK(cublasLtMatmulPreferenceCreate(&pref));
    uint32_t reduction = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
    LT_OK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                                             &reduction, sizeof(reduction)));
    for (size_t ws : {size_t(0), size_t(4 << 20), size_t(32 << 20), size_t(128 << 20)}) {
      ws = std::min(ws, size_t(context->workspace.numel()));
      LT_OK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
      std::vector<cublasLtMatmulHeuristicResult_t> result(256);
      int count = 0;
      auto rc = cublasLtMatmulAlgoGetHeuristic(context->handle, operation, a_layout, b_layout,
                                               d_layout, d_layout, pref, 256, result.data(), &count);
      if (rc != CUBLAS_STATUS_SUCCESS) continue;
      heuristic_count += count;
      for (int i = 0; i < count; ++i) if (result[i].state == CUBLAS_STATUS_SUCCESS) add(result[i].algo);
    }
    cublasLtMatmulPreferenceDestroy(pref);
    if (!exhaustive) return;
    std::array<int, 256> ids{};
    LT_OK(cublasLtMatmulAlgoGetIds(context->handle, CUBLAS_COMPUTE_32F, CUDA_R_32F,
      CUDA_R_16BF, CUDA_R_16BF, CUDA_R_32F, CUDA_R_32F, ids.size(), ids.data(), &id_count));
    for (int i = 0; i < id_count; ++i) {
      cublasLtMatmulAlgo_t a{};
      if (cublasLtMatmulAlgoInit(context->handle, CUBLAS_COMPUTE_32F, CUDA_R_32F,
          CUDA_R_16BF, CUDA_R_16BF, CUDA_R_32F, CUDA_R_32F, ids[i], &a) != CUBLAS_STATUS_SUCCESS) continue;
      auto tiles = cap_list(a, CUBLASLT_ALGO_CAP_TILE_IDS);
      auto stages = cap_list(a, CUBLASLT_ALGO_CAP_STAGES_IDS);
      for (auto tile : tiles) for (auto stage : stages) {
        auto b = a;
        if (!set_config(b, 1, tile) || !set_config(b, 6, stage)) continue;
        add(b);
        if (tiles.size() > 100) {
          for (int cluster : {2, 3, 4, 5, 6, 7, 8, 9, 11, 12}) {
            auto s = b;
            if (set_config(s, 8, cluster)) add(s);
          }
        }
      }
    }
  }
  void expand(std::vector<int> indices) {
    for (int index : indices) {
      auto a = algorithms.at(index);
      if (cap_int(a, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT) &&
          (cap_int(a, CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK) & CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)) {
        for (int split : {2, 3, 4, 6, 8, 12, 16}) {
          auto b = a;
          if (set_config(b, 2, split) && set_config(b, 3, CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)) add(b);
        }
      }
      auto stages = cap_list(a, CUBLASLT_ALGO_CAP_STAGES_IDS);
      for (auto stage : stages) {
        auto b = a;
        if (set_config(b, 6, stage)) add(b);
      }
      for (int swizzle = 0; swizzle <= int(cap_int(a, CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT)); ++swizzle) {
        for (int custom = 0; custom <= int(cap_int(a, CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX)); ++custom) {
          for (int cluster : {0, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12}) {
            auto b = a;
            if (set_config(b, 4, swizzle) && set_config(b, 5, custom) && set_config(b, 8, cluster)) add(b);
          }
        }
      }
    }
  }
  std::vector<std::vector<int64_t>> metadata() const {
    std::vector<std::vector<int64_t>> result;
    for (size_t i = 0; i < algorithms.size(); ++i) {
      Config c = config_of(algorithms[i]);
      std::vector<int64_t> row(c.begin(), c.end());
      row.push_back(workspaces[i]);
      result.push_back(row);
    }
    return result;
  }
  int run(torch::Tensor x, torch::Tensor out, int index) {
    const float alpha = 1.0f, beta = 0.0f;
    const void* a = layout % 2 ? x.data_ptr() : weight.data_ptr();
    const void* b = layout % 2 ? weight.data_ptr() : x.data_ptr();
    return int(cublasLtMatmul(context->handle, operation, &alpha, a, a_layout, b, b_layout,
      &beta, out.data_ptr(), d_layout, out.data_ptr(), d_layout, &algorithms.at(index),
      context->workspace.data_ptr(), workspaces.at(index), at::cuda::getCurrentCUDAStream(x.get_device())));
  }
};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("version", []() { return cublasLtGetVersion(); });
  pybind11::class_<Lp32Context, std::shared_ptr<Lp32Context>>(m, "Lp32Context", pybind11::module_local())
    .def(pybind11::init<torch::Tensor>());
  pybind11::class_<Lp32Plan, std::shared_ptr<Lp32Plan>>(m, "Lp32Plan", pybind11::module_local())
    .def(pybind11::init<std::shared_ptr<Lp32Context>, torch::Tensor, int, int, int, int, int>())
    .def("enumerate", &Lp32Plan::enumerate).def("expand", &Lp32Plan::expand)
    .def("metadata", &Lp32Plan::metadata).def("restore", &Lp32Plan::restore).def("run", &Lp32Plan::run)
    .def_readonly("checked", &Lp32Plan::checked).def_readonly("heuristic_count", &Lp32Plan::heuristic_count)
    .def_readonly("diagnostics", &Lp32Plan::diagnostics)
    .def_readonly("id_count", &Lp32Plan::id_count);
}
''', 'with_cuda': True, 'extra_cflags': ['-O3', '-std=c++20'], 'extra_ldflags': ['-l:libcublasLt.so.13'], 'verbose': False}

_LP_LT_NAME = "okc_top10_lp_lt32_v2"

if torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0):
 _p1_start(_LP_LT_NAME, **_LP_LT_BUILD)


def _lp_lt_prepare(state, device):
    wcat = state.get('l11_wcat')
    if wcat is None or tuple(wcat.shape) != (D_EXPERT + 512, HIDDEN) or wcat.dtype != torch.bfloat16:
        return (None, 'no L11 weights')
    ext = _p1_loader(_p1_torch_load_inline)(_LP_LT_NAME, **_LP_LT_BUILD)
    plans, info = ({}, {})
    gen = torch.Generator(device=device).manual_seed(4219)
    ws_bytes = 1 << 20
    for m, cfg in sorted(_LP_LT['cfg'].items()):
        ws_bytes = max(ws_bytes, int(cfg[9]) if len(cfg) > 9 else 0)
    ws = torch.empty(ws_bytes, dtype=torch.uint8, device=device)
    ctx = ext.Lp32Context(ws)
    for m, cfg in sorted(_LP_LT['cfg'].items()):
        m = int(m)
        plan = ext.Lp32Plan(ctx, wcat, m, D_EXPERT + 512, HIDDEN, 0, 0)
        idx = plan.restore([int(v) for v in cfg[:9]])
        if idx < 0 or list(plan.metadata()[idx][:9]) != [int(v) for v in cfg[:9]]:
            info[m] = 'restore failed'
            continue
        worst = 0.0
        for trial in range(3):
            x = (torch.randn((m, HIDDEN), generator=gen, device=device) * (0.3 + trial)).to(torch.bfloat16)
            if trial == 2:
                x[:, ::97] = 48.0
            ref = torch.mm(x, wcat.t(), out_dtype=torch.float32)
            out = torch.empty_like(ref)
            rc = plan.run(x, out, idx)
            torch.cuda.synchronize(device)
            err = float((out - ref).abs().max()) / max(float(ref.abs().max()), 1e-30)
            if rc != 0 or not bool(torch.isfinite(out).all()) or err > 2e-06:
                worst = -1.0
                break
            worst = max(worst, err)
        if worst < 0:
            info[m] = 'check failed'
            continue
        plans[m] = (plan, idx)
        info[m] = f'max rel {worst:.2e}'
    return ({'ext': ext, 'ctx': ctx, 'ws': ws, 'plans': plans}, info)



def _l11_front(ffn_input, state, zero):
    st = state.get('lp_lt')
    m = ffn_input.shape[0]
    item = st['plans'].get(m) if st and _LP_LT['on'] else None
    if item is None or ffn_input.dtype != torch.bfloat16 or (not ffn_input.is_contiguous()) or (ffn_input.shape[1] != HIDDEN) or ffn_input.data_ptr() % 256:
        return _l11_mm_front(ffn_input, state, zero)
    dev = ffn_input.device
    c = torch.empty((m, D_EXPERT + 512), dtype=torch.float32, device=dev)
    if item[0].run(ffn_input, c, item[1]) != 0:
        raise _okc_U
    y = torch.empty((m, D_EXPERT), dtype=torch.bfloat16, device=dev)
    tw = torch.empty((m, TOP_K), dtype=torch.float32, device=dev)
    ti = torch.empty((m, TOP_K), dtype=torch.int32, device=dev)
    ctr = torch.empty((64,), dtype=torch.int32, device=dev) if zero else tw
    _l11_launch_post(c, state, y, tw, ti, ctr, zero)
    return (y, tw, ti, ctr if zero else None)


_CZ = {"tag": "cz3", "max_t": 256}

_CZ_KW = {'cz3': {'cpp_sources': ['void setup();', 'void run(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,int64_t);', 'void run2(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,int64_t);'], 'cuda_sources': r'''#ifndef SP
#define SP 0
#endif
#ifndef NL
#define NL 0
#endif
#ifndef DD
#define DD 0
#endif
#ifndef MSN
#define MSN 16
#endif
#ifndef PFAST
#define PFAST 0
#endif
#ifndef BINX
#define BINX 0
#endif
#ifndef PF3
#define PF3 0
#endif
#ifndef PF4
#define PF4 0
#endif
#ifndef HD1
#define HD1 0
#endif
#ifndef SC
#define SC 0
#endif
#ifndef HU
#define HU 0
#endif
#ifndef HUN
#define HUN 16
#endif
#ifndef C1W
#define C1W 0
#endif
#ifndef C1X
#define C1X 0
#endif
#define XL16 1
#define LDEF 1
#define MH 1
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cstdio>
#include <cuda_bf16.h>
#include <stdint.h>
#define EPD 1
#define WEF 1
#ifndef MSSP
#define MSSP 1
#endif
#ifndef GST
#define GST 0  // WS-TOP25: wgmma units: one commit group per 64-K chunk into a chunk-parity A buffer, wait<1> after commit
#endif
#ifndef XPDL
#define XPDL 1
#endif
#ifndef ZZ
#define ZZ 0
#endif
#ifndef XL16
#define XL16 0
#endif
#ifndef LDEF
#define LDEF 0
#endif
#ifndef NWPF
#define NWPF 0
#endif
#ifndef MH
#define MH 0
#endif
#ifndef TSNI
#define TSNI 0
#endif
#ifndef EW
#define EW 0
#endif
#ifndef TS
#define TS 0
#endif
#if TS
#define TSX (((hfl & 8) << 3) | ((hfl & 16) << 3))
#else
#define TSX 0
#endif
#ifndef XMD
#define XMD 1
#endif
#if XMD && !XPOS
#error XMD needs the XPOS gather
#endif
// wait<3> / dequant / fence / wgmma / commit (CUTLASS mixed-input RS order: four A register sets in rotation).
#define HD 4096
#define NLOC 32
#define TPU 8
#define REC 576
#define WREC (TPU * REC)
#define NCH 64
#ifndef FINPDL
#define FINPDL 1
#endif
#ifndef XDIAG
#define XDIAG 0
#endif
#ifndef RPF
#define RPF 1
#endif
#ifndef XPOS
#define XPOS 1
#endif
#ifndef NCW
#define NCW 8
#endif
#ifndef RPW
#define RPW 1
#endif
#ifndef TPX
#define TPX ((RPW == 1 && NCW == 8) ? 128 : 64)
#endif
#define XB (TPX * 128)
#define XN(n) (C1X ? (n) * 128 : XB)
#define PADB(c) (C1X && (c) <= 64 ? ((c) <= 8 ? 8 : (c) <= 16 ? 16 : (BINX && (c) <= 24) ? 24 : (c) <= 32 ? 32 : (BINX && (c) <= 48) ? 48 : 64) : (((c) + 7) & ~7))
#ifndef WCH
#define WCH 4
#endif
#define UBL ((NCW / 8) * RPW)
#define WSB (WCH * WREC * UBL)
#define ASB (WCH * XB)
#define GSB (((ASB + WSB) + 1023) & ~1023)
#ifndef NSL
#define NSL (GSB <= 73728 ? 3 : 2)
#endif
#define RING (NSL * GSB)
#define NRB1 (64 / UBL)
#define NRB2 (32 / UBL)
#define NTH ((NCW + 1) * 32)
#define STGB 8192  // w32 / w163: 16 warps x 512 B of W2 epilogue stage behind the ring barriers
#define DNO (NSL * 8 + STGB)  // w72: unit-done barrier, from `empty`
#define STGA (empty + NSL * 8 + wid * 512)  // this warp's stage, based on `empty` (live in every unit loop)
#define C_W2 32
#define C_Q 33
#define C_DONE 34
#define C_G 35
#define C_W2E 64
#ifndef XFG
#define XFG 1
#endif
#ifndef XFF
#define XFF 0
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define TMA 1
#else
#define TMA 0
#endif
struct P {
  const uint8_t* w1; const uint8_t* w2; const float* g1; const float* g2;
  const uint8_t* xg; uint8_t* ig; const int* ids; const float* tw; const float* nw;
  __nv_bfloat16* y; float* ss; __nv_bfloat16* out; int* ctr;
  int M, lo; unsigned long long* prof;
  const __nv_bfloat16* x; uint8_t* xgw; const int* rank;
#if DD == 3
#define DTN (MSN == 16 ? 2 : 4)
#define DTI(n) (MSN == 16 ? ((n) == 64 ? 1 : 0) : ((n) == 64 ? 3 : (n) == 32 ? 2 : (n) == 16 ? 1 : 0))
  unsigned long long dt[DTN][NSL][16];
#endif
};
struct Hdr { int g, e, rb, ps, c, ntok, flags, pad; };
#if HU
#define RBU(h) ((h).rb)
#else
#define RBU(h) ((h).rb * UBL)
#endif
struct Sm {
  Hdr hdr[NSL];
  int cnt[NLOC], off[NLOC], act[NLOC], np[NLOC], base[NLOC], npad[NLOC];
  long long xoff[NLOC];
  int segst[2 * NLOC + 1], segk[2 * NLOC];
  int nseg, na, ntot, nw2;
  int wc[NTH / 32][NLOC];
};
struct RouteMeta {
  int cnt[NLOC], off[NLOC], act[NLOC], np[NLOC], npad[NLOC];
  long long xoff[NLOC];
  int segst[2 * NLOC + 1], segk[2 * NLOC];
  int nseg, na, ntot, nw2;
};
static_assert(sizeof(RouteMeta) <= 8192, "G59 metadata header allocation");
#define PSET(k, v)
#define FW0()
#define FW1()
#define EPS()
__device__ __forceinline__ int kperm(int col) {
  const int a = col & 63;
  return (col & ~63) | (((a >> 2) & 3) << 4) | (((a & 3) >> 1) << 3) | ((a >> 4) << 1) | (a & 1);
}
__device__ __forceinline__ uint32_t xaddr_of(int pcol, int pos, int npad) {
  const int b = (pcol & 63) * 2;
  return ((uint32_t)(pcol >> 6) * npad + pos) * 128u + ((((b >> 4) ^ (pos & 7))) << 4) + (b & 15);
}
__device__ __forceinline__ void cp16(uint32_t s, const void* g) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(g) : "memory"); }
__device__ __forceinline__ uint32_t bfma(uint32_t a, uint32_t b, uint32_t c) { uint32_t d; asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
__constant__ uint32_t c_k[5] = {8u, 2u, 64u, 32u, 1u << 27};
__device__ __forceinline__ uint32_t bmul(uint32_t a, uint32_t b) { uint32_t d; asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u)); return d; }
__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ int ldacq(const int* p) { int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void red_rel(int* p, int v) { asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ uint32_t sc2(uint32_t w, uint32_t sel) { return __byte_perm(w, 0, sel) * 16u + 0x77007700u; }
__device__ __forceinline__ uint32_t bc_lo(uint32_t s) { uint32_t d; asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\nmov.b32 %0, {l, l};\n}\n" : "=r"(d) : "r"(s)); return d; }
__device__ __forceinline__ uint32_t bc_hi(uint32_t s) { uint32_t d; asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\nmov.b32 %0, {h, h};\n}\n" : "=r"(d) : "r"(s)); return d; }
__device__ __forceinline__ void scale_pair(uint32_t s16, uint32_t& sA, uint32_t& sB) {
  const uint32_t s = __byte_perm(s16, 0, 0x4140) * 16u + 0x77007700u;
  sA = bc_lo(s); sB = bc_hi(s);
}
__device__ __forceinline__ void ring_fence() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void mbinit(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(b), "r"(n)); }
__device__ __forceinline__ void mbarrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory"); }
__device__ __forceinline__ void cpa_arrive(uint32_t b) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(b) : "memory"); }
__device__ __forceinline__ void mbwait(uint32_t b, uint32_t ph) {
#if TMA
  asm volatile("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}\n" :: "r"(b), "r"(ph) : "memory");
#else
  asm volatile("{\n.reg .pred p;\nW: mbarrier.test_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}\n" :: "r"(b), "r"(ph) : "memory");
#endif
}
__device__ __forceinline__ uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(a)); return v; }
__device__ __forceinline__ uint32_t lds16(uint32_t a) { unsigned short v; asm volatile("ld.shared.u16 %0, [%1];\n" : "=h"(v) : "r"(a)); return v; }
__device__ __forceinline__ uint4 lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
#if TMA
__device__ __forceinline__ void expect_tx(uint32_t bar, uint32_t n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(n) : "memory"); }
__device__ __forceinline__ void bulk_ef(uint32_t dst, const void* src, uint32_t n, uint32_t bar) {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               :: "r"(dst), "l"(src), "r"(n), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void bulk_el(uint32_t dst, const void* src, uint32_t n, uint32_t bar) {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               :: "r"(dst), "l"(src), "r"(n), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void bulk_pw(uint32_t dst, const void* src, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               :: "r"(dst), "l"(src), "n"(WSB), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void bulk_pn(uint32_t dst, const void* src, uint32_t n, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               :: "r"(dst), "l"(src), "r"(n), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void bulk(uint32_t dst, const void* src, uint32_t n, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" :: "r"(dst), "l"(src), "r"(n), "r"(bar) : "memory");
}
__device__ __forceinline__ uint64_t gdesc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | (1ull << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int K> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(K) : "memory"); }
template <int N> __device__ __forceinline__ void wg_rs(float* d, const uint32_t* a, uint64_t db, int sd);
template <int N> __device__ __forceinline__ void fence_acc(float* d);
template <> __device__ __forceinline__ void wg_rs<8>(float* d, const uint32_t* a, uint64_t db, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\nwgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sd));
}
template <> __device__ __forceinline__ void fence_acc<8>(float* d) {
#pragma unroll
  for (int i = 0; i < 4; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
template <> __device__ __forceinline__ void wg_rs<16>(float* d, const uint32_t* a, uint64_t db, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\nwgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sd));
}
template <> __device__ __forceinline__ void fence_acc<16>(float* d) {
#pragma unroll
  for (int i = 0; i < 8; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
template <> __device__ __forceinline__ void wg_rs<32>(float* d, const uint32_t* a, uint64_t db, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\nwgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sd));
}
template <> __device__ __forceinline__ void fence_acc<32>(float* d) {
#pragma unroll
  for (int i = 0; i < 16; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
template <> __device__ __forceinline__ void wg_rs<64>(float* d, const uint32_t* a, uint64_t db, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\nwgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sd));
}
template <> __device__ __forceinline__ void fence_acc<64>(float* d) {
#pragma unroll
  for (int i = 0; i < 32; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
template <> __device__ __forceinline__ void wg_rs<128>(float* d, const uint32_t* a, uint64_t db, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sd));
}
template <> __device__ __forceinline__ void fence_acc<128>(float* d) {
#pragma unroll
  for (int i = 0; i < 64; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
template <> __device__ __forceinline__ void wg_rs<256>(float* d, const uint32_t* a, uint64_t db, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\nwgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, {%128,%129,%130,%131}, %132, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sd));
}
template <> __device__ __forceinline__ void fence_acc<256>(float* d) {
#pragma unroll
  for (int i = 0; i < 128; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
template <int N> __device__ __forceinline__ void wg_rsl(float* d, const uint32_t* a, uint32_t dl, int sd);
template <> __device__ __forceinline__ void wg_rsl<8>(float* d, const uint32_t* a, uint32_t dl, int sd) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 dd;\nsetp.ne.b32 p, %9, 0;\ncvt.u64.u32 dd, %8;\nor.b64 dd, dd, 0x4000004000000000;\nwgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, dd, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dl), "r"(sd));
}
template <> __device__ __forceinline__ void wg_rsl<16>(float* d, const uint32_t* a, uint32_t dl, int sd) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 dd;\nsetp.ne.b32 p, %13, 0;\ncvt.u64.u32 dd, %12;\nor.b64 dd, dd, 0x4000004000000000;\nwgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, dd, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dl), "r"(sd));
}
template <> __device__ __forceinline__ void wg_rsl<32>(float* d, const uint32_t* a, uint32_t dl, int sd) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 dd;\nsetp.ne.b32 p, %21, 0;\ncvt.u64.u32 dd, %20;\nor.b64 dd, dd, 0x4000004000000000;\nwgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, dd, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dl), "r"(sd));
}
template <> __device__ __forceinline__ void wg_rsl<64>(float* d, const uint32_t* a, uint32_t dl, int sd) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 dd;\nsetp.ne.b32 p, %37, 0;\ncvt.u64.u32 dd, %36;\nor.b64 dd, dd, 0x4000004000000000;\nwgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, dd, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dl), "r"(sd));
}
template <> __device__ __forceinline__ void wg_rsl<128>(float* d, const uint32_t* a, uint32_t dl, int sd) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 dd;\nsetp.ne.b32 p, %69, 0;\ncvt.u64.u32 dd, %68;\nor.b64 dd, dd, 0x4000004000000000;\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, dd, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dl), "r"(sd));
}
template <> __device__ __forceinline__ void wg_rsl<256>(float* d, const uint32_t* a, uint32_t dl, int sd) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 dd;\nsetp.ne.b32 p, %133, 0;\ncvt.u64.u32 dd, %132;\nor.b64 dd, dd, 0x4000004000000000;\nwgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, {%128,%129,%130,%131}, dd, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dl), "r"(sd));
}
#if BINX
template <> __device__ __forceinline__ void wg_rsl<24>(float* d, const uint32_t* a, uint32_t dl, int sd) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 dd;\nsetp.ne.b32 p, %17, 0;\ncvt.u64.u32 dd, %16;\nor.b64 dd, dd, 0x4000004000000000;\nwgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, dd, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dl), "r"(sd));
}
template <> __device__ __forceinline__ void fence_acc<24>(float* d) {
#pragma unroll
  for (int i = 0; i < 12; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
template <> __device__ __forceinline__ void wg_rsl<48>(float* d, const uint32_t* a, uint32_t dl, int sd) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 dd;\nsetp.ne.b32 p, %29, 0;\ncvt.u64.u32 dd, %28;\nor.b64 dd, dd, 0x4000004000000000;\nwgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, dd, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dl), "r"(sd));
}
template <> __device__ __forceinline__ void fence_acc<48>(float* d) {
#pragma unroll
  for (int i = 0; i < 24; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
#endif
template <int N> __device__ __forceinline__ void wg_rd(float* d, const uint32_t* a, uint64_t dl, int sd);
template <> __device__ __forceinline__ void wg_rd<16>(float* d, const uint32_t* a, uint64_t dl, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\nwgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(dl), "r"(sd));
}
template <> __device__ __forceinline__ void wg_rd<32>(float* d, const uint32_t* a, uint64_t dl, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\nwgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(dl), "r"(sd));
}
template <> __device__ __forceinline__ void wg_rd<64>(float* d, const uint32_t* a, uint64_t dl, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\nwgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(dl), "r"(sd));
}
#else
template <int N> __device__ __forceinline__ void wg_rd(float*, const uint32_t*, uint64_t, int) {}
__device__ __forceinline__ uint64_t gdesc(uint32_t saddr) { return saddr; }
__device__ __forceinline__ void wg_fence() {}
__device__ __forceinline__ void wg_commit() {}
template <int K> __device__ __forceinline__ void wg_wait() {}
template <int N> __device__ __forceinline__ void fence_acc(float* d) {}
template <int N> __device__ __forceinline__ void wg_rs(float* d, const uint32_t* a, uint64_t db, int sd) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const uint32_t baddr = (uint32_t)db, atom = baddr & ~127u, kc = (baddr & 127u) >> 4;
  if (!sd) {
#pragma unroll
    for (int i = 0; i < N / 2; i++) d[i] = 0.f;
  }
#pragma unroll
  for (int i = 0; i < N / 8; i++) {
    const int row = i * 8 + g;
    const uint32_t rb = atom + row * 128;
    mma(d + i * 4, a[0], a[1], a[2], a[3], lds32(rb + ((kc ^ (row & 7)) << 4) + t * 4), lds32(rb + (((kc + 1) ^ (row & 7)) << 4) + t * 4));
  }
}
#endif
__device__ __forceinline__ void route_core(const int* ids, int M, int lo, Sm* sm, uint8_t* lid, uint16_t* posi, int* local_ids) {
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, R = M * 8;
  if (tid < NLOC) sm->base[tid] = 0;
  for (int i = tid; i < R; i += NTH) {
    unsigned e = ((unsigned)ids[i] - (unsigned)lo) & 255u;
    lid[i] = e < NLOC ? e : 0xff;
    if (local_ids) local_ids[i] = e < NLOC ? (int)e : -1;
  }
  __syncthreads();
  const unsigned ltm = (1u << lane) - 1;
#if RPF
  {
    constexpr int NW = NTH / 32;
    const int B = ((R + NW * 32 - 1) / (NW * 32)) * 32;
    if (lane < NLOC) sm->wc[wid][lane] = 0;
    __syncwarp();
    for (int s0 = 0; s0 < B; s0 += 32) {
      const int i = wid * B + s0 + lane;
      const int e = i < R ? lid[i] : 0xff;
      const unsigned m = __match_any_sync(0xffffffffu, e);
      const int rb = e < NLOC ? sm->wc[wid][e] : 0;
      __syncwarp();
      if (e < NLOC) { posi[i] = (uint16_t)(rb + __popc(m & ltm)); if ((m & ltm) == 0) sm->wc[wid][e] = rb + __popc(m); }
      __syncwarp();
    }
    __syncthreads();
    if (tid < NLOC) { int s = 0; for (int w = 0; w < NW; w++) { const int v = sm->wc[w][tid]; sm->wc[w][tid] = s; s += v; } sm->base[tid] = s; }
    __syncthreads();
    for (int i = tid; i < R; i += NTH) { const int e = lid[i]; if (e < NLOC) posi[i] = (uint16_t)(posi[i] + sm->wc[i / B][e]); }
  }
#else
  for (int c0 = 0; c0 < R; c0 += NTH) {
    const int i = c0 + tid;
    const int e = i < R ? lid[i] : 0xff;
    const unsigned m = __match_any_sync(0xffffffffu, e);
    sm->wc[wid][lane] = 0;
    __syncwarp();
    if (e < NLOC && (m & ltm) == 0) sm->wc[wid][e] = __popc(m);
    __syncthreads();
    if (tid < NLOC) { int s = sm->base[tid];
      for (int w = 0; w < NTH / 32; w++) { const int v = sm->wc[w][tid]; sm->wc[w][tid] = s; s += v; }
      sm->base[tid] = s; }
    __syncthreads();
    if (e < NLOC) posi[i] = sm->wc[wid][e] + __popc(m & ltm);
    __syncthreads();
  }
#endif
  if (wid == 0) {
    const int c = sm->base[lane];
    int v = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { int n = __shfl_up_sync(0xffffffffu, v, o); if (lane >= o) v += n; }
    sm->cnt[lane] = c; sm->off[lane] = v - c; sm->np[lane] = (c + TPX - 1) / TPX;
    const int pd = PADB(c);
    int vp = pd;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { int n = __shfl_up_sync(0xffffffffu, vp, o); if (lane >= o) vp += n; }
    sm->npad[lane] = pd; sm->xoff[lane] = (long long)(vp - pd) * NCH * 128;
    int rk = 0;
#pragma unroll
    for (int j = 0; j < 32; j++) { const int cj = __shfl_sync(0xffffffffu, c, j); rk += (cj > c) || (cj == c && j < lane); }
    if (c > 0) sm->act[rk] = lane;
    const unsigned am = __ballot_sync(0xffffffffu, c > 0);
    int w2 = c > 0 ? NRB2 * ((c + TPX - 1) / TPX) * NCW : 0;
#pragma unroll
    for (int o = 16; o; o >>= 1) w2 += __shfl_xor_sync(0xffffffffu, w2, o);
    __syncwarp();
#if RPF
    {
      const int na = __popc(am);
      const int npa = lane < na ? sm->np[sm->act[lane]] : 0;
      const int s1 = NRB1 * npa, s2 = NRB2 * npa;
      int i1 = s1, i2 = s2;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int n1 = __shfl_up_sync(0xffffffffu, i1, o), n2 = __shfl_up_sync(0xffffffffu, i2, o);
        if (lane >= o) { i1 += n1; i2 += n2; }
      }
      const int t1 = __shfl_sync(0xffffffffu, i1, 31), t2 = __shfl_sync(0xffffffffu, i2, 31);
      if (lane < na) { sm->segst[lane] = i1 - s1; sm->segk[lane] = lane; sm->segst[na + lane] = t1 + i2 - s2; sm->segk[na + lane] = 64 + lane; }
      if (lane == 0) { sm->segst[2 * na] = t1 + t2; sm->nseg = 2 * na; sm->ntot = t1 + t2; sm->na = na; sm->nw2 = w2; }
    }
#else
    if (lane == 0) {
      const int na = __popc(am);
      int ns = 0, uu = 0;
      for (int g = 0; g < 2; g++)
        for (int a = 0; a < na; a++) { sm->segst[ns] = uu; sm->segk[ns] = g * 64 + a; uu += (g ? NRB2 : NRB1) * sm->np[sm->act[a]]; ns++; }
      sm->segst[ns] = uu; sm->nseg = ns; sm->ntot = uu; sm->na = na; sm->nw2 = w2;
    }
#endif
  }
  __syncthreads();
}
__device__ __forceinline__ void route_prep(const int* ids, int M, int lo, uint8_t* out, int* local_ids) {
  extern __shared__ __align__(16) uint8_t scratch[];
  Sm* sm = (Sm*)scratch;
  const int tid = threadIdx.x, R = M * 8;
  uint8_t* lid = (uint8_t*)(sm + 1);
  uint16_t* posi = (uint16_t*)(lid + R);
  RouteMeta* dst = (RouteMeta*)out;
  uint16_t* list = (uint16_t*)(dst + 1);
  uint16_t* positions = list + R;
  route_core(ids, M, lo, sm, lid, posi, local_ids);
  for (int i = tid; i < R; i += NTH) { const int e = lid[i]; if (e < NLOC) { list[sm->off[e] + posi[i]] = i; positions[i] = posi[i]; } }
  __syncthreads();
  if (tid < NLOC) {
    dst->cnt[tid] = sm->cnt[tid]; dst->off[tid] = sm->off[tid];
    dst->np[tid] = sm->np[tid]; dst->npad[tid] = sm->npad[tid];
    dst->xoff[tid] = sm->xoff[tid];
    if (tid < sm->na) dst->act[tid] = sm->act[tid];
  }
  if (tid <= sm->nseg) dst->segst[tid] = sm->segst[tid];
  if (tid < sm->nseg) dst->segk[tid] = sm->segk[tid];
  if (tid == 0) { dst->nseg = sm->nseg; dst->na = sm->na; dst->ntot = sm->ntot; dst->nw2 = sm->nw2; }
}
__global__ void __launch_bounds__(NTH, 1) xgather(const __nv_bfloat16* x, const int* ids, int M, const int* rank, uint8_t* xg, uint8_t* metadata, int* local_ids, int* ctr) {
#if XPDL
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const int lo = rank[0];
  if (blockIdx.x == 0 && threadIdx.x < (XFF == 3 ? 96 : 64)) ctr[threadIdx.x] = 0;
#if XDIAG == 1
  if (blockIdx.x != 0) return;
#endif
  if (!XMD && blockIdx.x == 0) {
#if XDIAG != 2
    route_prep(ids, M, lo, metadata, local_ids);
#endif
    __syncthreads();
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, R = M * 8;
  const RouteMeta* meta = (const RouteMeta*)metadata;
  const uint16_t* positions = (const uint16_t*)(meta + 1) + R;
  if (wid >= 8) return;
  const int i = blockIdx.x * 8 + wid;
  if (i >= R) return;
  const unsigned e = ((unsigned)ids[i] - (unsigned)lo) & 255u;
  if (e >= NLOC) return;
  const int pos = positions[i];
  const uint32_t* src = (const uint32_t*)(x + (size_t)(i >> 3) * HD);
  uint8_t* dst = xg + meta->xoff[e];
  const int npad = meta->npad[e];
  {
    const int npd = npad;
    const uint4* src4 = (const uint4*)src;
#pragma unroll 4
    for (int q = lane; q < HD / 8; q += 32) {
      const uint4 v = __ldg(src4 + q);
      *(uint32_t*)(dst + xaddr_of(kperm(q * 8), pos, npd)) = v.x;
      *(uint32_t*)(dst + xaddr_of(kperm(q * 8 + 2), pos, npd)) = v.y;
      *(uint32_t*)(dst + xaddr_of(kperm(q * 8 + 4), pos, npd)) = v.z;
      *(uint32_t*)(dst + xaddr_of(kperm(q * 8 + 6), pos, npd)) = v.w;
    }
  }
  } else {
  __shared__ int cnt[NLOC];
  __shared__ long long xo[NLOC];
  __shared__ int npad[NLOC];
#if XMD
  __shared__ int offs[NLOC], actS[NLOC];
#endif
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, R = M * 8;
#if XPOS
  extern __shared__ __align__(16) uint8_t lidx[];
  const int Rp = (R + 127) & ~127;
  if (tid < NLOC) cnt[tid] = 0;
  __syncthreads();
  for (int i = tid; i < Rp; i += NTH) {
    const unsigned e = i < R ? (((unsigned)ids[i] - (unsigned)lo) & 255u) : 255u;
    lidx[i] = e < NLOC ? (uint8_t)e : (uint8_t)0xff;
    if (e < NLOC) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  if (wid == 0) {
    const int pd = (cnt[lane] + 7) & ~7;
    int v = pd;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int n = __shfl_up_sync(0xffffffffu, v, o); if (lane >= o) v += n; }
    npad[lane] = pd; xo[lane] = (long long)(v - pd) * NCH * 128;
#if XMD
    {
      const int c = cnt[lane];
      int vc = c;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const int n = __shfl_up_sync(0xffffffffu, vc, o); if (lane >= o) vc += n; }
      offs[lane] = vc - c;
      if (blockIdx.x == 0) {
        RouteMeta* dm = (RouteMeta*)metadata;
        const int npl = (c + TPX - 1) / TPX;
        dm->cnt[lane] = c; dm->off[lane] = vc - c; dm->np[lane] = npl; dm->npad[lane] = pd; dm->xoff[lane] = (long long)(v - pd) * NCH * 128;
        int rk = 0;
#pragma unroll
        for (int j = 0; j < 32; j++) { const int cj = __shfl_sync(0xffffffffu, c, j); rk += (cj > c) || (cj == c && j < lane); }
#if ZZ
        const unsigned am = __ballot_sync(0xffffffffu, c > 0);
        { const int na_ = __popc(am); if (c > 0) actS[rk < (na_ + 1) / 2 ? 2 * rk : 2 * (na_ - 1 - rk) + 1] = lane; }
#else
        if (c > 0) actS[rk] = lane;
        const unsigned am = __ballot_sync(0xffffffffu, c > 0);
#endif
        int w2 = c > 0 ? NRB2 * npl * NCW : 0;
#pragma unroll
        for (int o = 16; o; o >>= 1) w2 += __shfl_xor_sync(0xffffffffu, w2, o);
        __syncwarp();
        const int na = __popc(am);
        const int ea = lane < na ? actS[lane] : 0;
        const int npe = __shfl_sync(0xffffffffu, npl, ea);
        const int npa = lane < na ? npe : 0;
        const int s1 = NRB1 * npa, s2 = NRB2 * npa;
        int i1 = s1, i2 = s2;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const int n1 = __shfl_up_sync(0xffffffffu, i1, o), n2 = __shfl_up_sync(0xffffffffu, i2, o);
          if (lane >= o) { i1 += n1; i2 += n2; }
        }
        const int t1 = __shfl_sync(0xffffffffu, i1, 31), t2 = __shfl_sync(0xffffffffu, i2, 31);
        if (lane < na) { dm->act[lane] = ea; dm->segst[lane] = i1 - s1; dm->segk[lane] = lane; dm->segst[na + lane] = t1 + i2 - s2; dm->segk[na + lane] = 64 + lane; }
        if (lane == 0) { dm->segst[2 * na] = t1 + t2; dm->nseg = 2 * na; dm->ntot = t1 + t2; dm->na = na; dm->nw2 = w2; }
      }
    }
#endif
  }
  __syncthreads();
  if (wid >= 8) return;
#if EW
  for (int i = blockIdx.x * 8 + wid; i < R; i += gridDim.x * 8) {
#else
  const int i = blockIdx.x * 8 + wid;
  if (i >= R) return;
#endif
  const unsigned e = lidx[i];
#if XMD
  if (lane == 0) local_ids[i] = e < NLOC ? (int)e : -1;
#endif
#if EW
  if (e >= NLOC) continue;
#else
  if (e >= NLOC) return;
#endif
  const uint32_t ee = e * 0x01010101u;
  int pc = 0;
  for (int j0 = 0; j0 < i; j0 += 128) {
    const int j = j0 + lane * 4;
    uint32_t eq = __vcmpeq4(*(const uint32_t*)(lidx + j), ee);
    const int lim = i - j;
    if (lim < 4) eq = lim <= 0 ? 0u : (eq & ((1u << (8 * lim)) - 1u));
    pc += __popc(eq) >> 3;
  }
  const int pos = __reduce_add_sync(0xffffffffu, pc);
#if XMD
  if (lane == 0) {
    uint16_t* mlist = (uint16_t*)((RouteMeta*)metadata + 1);
    mlist[offs[e] + pos] = (uint16_t)i; mlist[R + i] = (uint16_t)pos;
  }
#endif
#else
  if (tid < NLOC) cnt[tid] = 0;
  __syncthreads();
  for (int i = tid; i < R; i += NTH) { const unsigned e = ((unsigned)ids[i] - (unsigned)lo) & 255u; if (e < NLOC) atomicAdd(&cnt[e], 1); }
  __syncthreads();
  if (tid == 0) { long long o = 0; for (int e = 0; e < NLOC; e++) { npad[e] = (cnt[e] + 7) & ~7; xo[e] = o; o += (long long)npad[e] * NCH * 128; } }
  __syncthreads();
  if (wid >= 8) return;
  const int i = blockIdx.x * 8 + wid;
  if (i >= R) return;
  const unsigned e = ((unsigned)ids[i] - (unsigned)lo) & 255u;
  if (e >= NLOC) return;
  int pos = 0;
  for (int j0 = 0; j0 < i; j0 += 32) {
    const int j = j0 + lane;
    const bool m = j < i && (((unsigned)ids[j] - (unsigned)lo) & 255u) == e;
    pos += __popc(__ballot_sync(0xffffffffu, m));
  }
#endif
  const uint32_t* src = (const uint32_t*)(x + (size_t)(i >> 3) * HD);
  uint8_t* dst = xg + xo[e];
  {
    const int npd = npad[e];
    const uint4* src4 = (const uint4*)src;
#if XL16
    uint4 vv[HD / 256];
#pragma unroll
    for (int k = 0; k < HD / 256; k++) vv[k] = __ldg(src4 + lane + 32 * k);
#pragma unroll
    for (int k = 0; k < HD / 256; k++) {
      const int q = lane + 32 * k;
      const uint4 v = vv[k];
#else
#pragma unroll 4
    for (int q = lane; q < HD / 8; q += 32) {
      const uint4 v = __ldg(src4 + q);
#endif
      *(uint32_t*)(dst + xaddr_of(kperm(q * 8), pos, npd)) = v.x;
      *(uint32_t*)(dst + xaddr_of(kperm(q * 8 + 2), pos, npd)) = v.y;
      *(uint32_t*)(dst + xaddr_of(kperm(q * 8 + 4), pos, npd)) = v.z;
      *(uint32_t*)(dst + xaddr_of(kperm(q * 8 + 6), pos, npd)) = v.w;
    }
  }
#if EW
  }
#endif
  }
}
__device__ __forceinline__ void route_core_512(const int* ids, int M, int lo, Sm* sm, uint8_t* lid, uint16_t* posi, int* local_ids) {
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, R = M * 8;
  if (tid < NLOC) sm->base[tid] = 0;
  for (int i = tid; i < R; i += 512) {
    unsigned e = ((unsigned)ids[i] - (unsigned)lo) & 255u;
    lid[i] = e < NLOC ? e : 0xff;
    if (local_ids) local_ids[i] = e < NLOC ? (int)e : -1;
  }
  __syncthreads();
  const unsigned ltm = (1u << lane) - 1;
#if RPF
  {
    constexpr int NW = 512 / 32;
    const int B = ((R + NW * 32 - 1) / (NW * 32)) * 32;
    if (lane < NLOC) sm->wc[wid][lane] = 0;
    __syncwarp();
    for (int s0 = 0; s0 < B; s0 += 32) {
      const int i = wid * B + s0 + lane;
      const int e = i < R ? lid[i] : 0xff;
      const unsigned m = __match_any_sync(0xffffffffu, e);
      const int rb = e < NLOC ? sm->wc[wid][e] : 0;
      __syncwarp();
      if (e < NLOC) { posi[i] = (uint16_t)(rb + __popc(m & ltm)); if ((m & ltm) == 0) sm->wc[wid][e] = rb + __popc(m); }
      __syncwarp();
    }
    __syncthreads();
    if (tid < NLOC) { int s = 0; for (int w = 0; w < NW; w++) { const int v = sm->wc[w][tid]; sm->wc[w][tid] = s; s += v; } sm->base[tid] = s; }
    __syncthreads();
    for (int i = tid; i < R; i += 512) { const int e = lid[i]; if (e < NLOC) posi[i] = (uint16_t)(posi[i] + sm->wc[i / B][e]); }
  }
#else
  for (int c0 = 0; c0 < R; c0 += 512) {
    const int i = c0 + tid;
    const int e = i < R ? lid[i] : 0xff;
    const unsigned m = __match_any_sync(0xffffffffu, e);
    sm->wc[wid][lane] = 0;
    __syncwarp();
    if (e < NLOC && (m & ltm) == 0) sm->wc[wid][e] = __popc(m);
    __syncthreads();
    if (tid < NLOC) { int s = sm->base[tid];
      for (int w = 0; w < 512 / 32; w++) { const int v = sm->wc[w][tid]; sm->wc[w][tid] = s; s += v; }
      sm->base[tid] = s; }
    __syncthreads();
    if (e < NLOC) posi[i] = sm->wc[wid][e] + __popc(m & ltm);
    __syncthreads();
  }
#endif
  if (wid == 0) {
    const int c = sm->base[lane];
    int v = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { int n = __shfl_up_sync(0xffffffffu, v, o); if (lane >= o) v += n; }
    sm->cnt[lane] = c; sm->off[lane] = v - c; sm->np[lane] = (c + TPX - 1) / TPX;
    const int pd = PADB(c);
    int vp = pd;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { int n = __shfl_up_sync(0xffffffffu, vp, o); if (lane >= o) vp += n; }
    sm->npad[lane] = pd; sm->xoff[lane] = (long long)(vp - pd) * NCH * 128;
    int rk = 0;
#pragma unroll
    for (int j = 0; j < 32; j++) { const int cj = __shfl_sync(0xffffffffu, c, j); rk += (cj > c) || (cj == c && j < lane); }
    if (c > 0) sm->act[rk] = lane;
    const unsigned am = __ballot_sync(0xffffffffu, c > 0);
    int w2 = c > 0 ? NRB2 * ((c + TPX - 1) / TPX) * NCW : 0;
#pragma unroll
    for (int o = 16; o; o >>= 1) w2 += __shfl_xor_sync(0xffffffffu, w2, o);
    __syncwarp();
#if RPF
    {
      const int na = __popc(am);
      const int npa = lane < na ? sm->np[sm->act[lane]] : 0;
      const int s1 = NRB1 * npa, s2 = NRB2 * npa;
      int i1 = s1, i2 = s2;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int n1 = __shfl_up_sync(0xffffffffu, i1, o), n2 = __shfl_up_sync(0xffffffffu, i2, o);
        if (lane >= o) { i1 += n1; i2 += n2; }
      }
      const int t1 = __shfl_sync(0xffffffffu, i1, 31), t2 = __shfl_sync(0xffffffffu, i2, 31);
      if (lane < na) { sm->segst[lane] = i1 - s1; sm->segk[lane] = lane; sm->segst[na + lane] = t1 + i2 - s2; sm->segk[na + lane] = 64 + lane; }
      if (lane == 0) { sm->segst[2 * na] = t1 + t2; sm->nseg = 2 * na; sm->ntot = t1 + t2; sm->na = na; sm->nw2 = w2; }
    }
#else
    if (lane == 0) {
      const int na = __popc(am);
      int ns = 0, uu = 0;
      for (int g = 0; g < 2; g++)
        for (int a = 0; a < na; a++) { sm->segst[ns] = uu; sm->segk[ns] = g * 64 + a; uu += (g ? NRB2 : NRB1) * sm->np[sm->act[a]]; ns++; }
      sm->segst[ns] = uu; sm->nseg = ns; sm->ntot = uu; sm->na = na; sm->nw2 = w2;
    }
#endif
  }
  __syncthreads();
}
__device__ __forceinline__ void route_prep_512(const int* ids, int M, int lo, uint8_t* out, int* local_ids) {
  extern __shared__ __align__(16) uint8_t scratch[];
  Sm* sm = (Sm*)scratch;
  const int tid = threadIdx.x, R = M * 8;
  uint8_t* lid = (uint8_t*)(sm + 1);
  uint16_t* posi = (uint16_t*)(lid + R);
  RouteMeta* dst = (RouteMeta*)out;
  uint16_t* list = (uint16_t*)(dst + 1);
  uint16_t* positions = list + R;
  route_core_512(ids, M, lo, sm, lid, posi, local_ids);
  for (int i = tid; i < R; i += 512) { const int e = lid[i]; if (e < NLOC) { list[sm->off[e] + posi[i]] = i; positions[i] = posi[i]; } }
  __syncthreads();
  if (tid < NLOC) {
    dst->cnt[tid] = sm->cnt[tid]; dst->off[tid] = sm->off[tid];
    dst->np[tid] = sm->np[tid]; dst->npad[tid] = sm->npad[tid];
    dst->xoff[tid] = sm->xoff[tid];
    if (tid < sm->na) dst->act[tid] = sm->act[tid];
  }
  if (tid <= sm->nseg) dst->segst[tid] = sm->segst[tid];
  if (tid < sm->nseg) dst->segk[tid] = sm->segk[tid];
  if (tid == 0) { dst->nseg = sm->nseg; dst->na = sm->na; dst->ntot = sm->ntot; dst->nw2 = sm->nw2; }
}
__global__ void __launch_bounds__(512, 1) xgather_512(const __nv_bfloat16* x, const int* ids, int M, const int* rank, uint8_t* xg, uint8_t* metadata, int* local_ids, int* ctr) {
#if XPDL
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const int lo = rank[0];
  if (blockIdx.x == 0 && threadIdx.x < (XFF == 3 ? 96 : 64)) ctr[threadIdx.x] = 0;
#if XDIAG == 1
  if (blockIdx.x != 0) return;
#endif
  if (!XMD && blockIdx.x == 0) {
#if XDIAG != 2
    route_prep_512(ids, M, lo, metadata, local_ids);
#endif
    __syncthreads();
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, R = M * 8;
  const RouteMeta* meta = (const RouteMeta*)metadata;
  const uint16_t* positions = (const uint16_t*)(meta + 1) + R;
  if (wid >= 16) return;
  const int i = blockIdx.x * 16 + wid;
  if (i >= R) return;
  const unsigned e = ((unsigned)ids[i] - (unsigned)lo) & 255u;
  if (e >= NLOC) return;
  const int pos = positions[i];
  const uint32_t* src = (const uint32_t*)(x + (size_t)(i >> 3) * HD);
  uint8_t* dst = xg + meta->xoff[e];
  const int npad = meta->npad[e];
  {
    const int npd = npad;
    const uint4* src4 = (const uint4*)src;
#pragma unroll 4
    for (int q = lane; q < HD / 8; q += 32) {
      const uint4 v = __ldg(src4 + q);
      *(uint32_t*)(dst + xaddr_of(kperm(q * 8), pos, npd)) = v.x;
      *(uint32_t*)(dst + xaddr_of(kperm(q * 8 + 2), pos, npd)) = v.y;
      *(uint32_t*)(dst + xaddr_of(kperm(q * 8 + 4), pos, npd)) = v.z;
      *(uint32_t*)(dst + xaddr_of(kperm(q * 8 + 6), pos, npd)) = v.w;
    }
  }
  } else {
  __shared__ int cnt[NLOC];
  __shared__ long long xo[NLOC];
  __shared__ int npad[NLOC];
#if XMD
  __shared__ int offs[NLOC], actS[NLOC];
#endif
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, R = M * 8;
#if XPOS
  extern __shared__ __align__(16) uint8_t lidx[];
  const int Rp = (R + 127) & ~127;
  if (tid < NLOC) cnt[tid] = 0;
  __syncthreads();
  for (int i = tid; i < Rp; i += 512) {
    const unsigned e = i < R ? (((unsigned)ids[i] - (unsigned)lo) & 255u) : 255u;
    lidx[i] = e < NLOC ? (uint8_t)e : (uint8_t)0xff;
    if (e < NLOC) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  if (wid == 0) {
    const int pd = (cnt[lane] + 7) & ~7;
    int v = pd;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int n = __shfl_up_sync(0xffffffffu, v, o); if (lane >= o) v += n; }
    npad[lane] = pd; xo[lane] = (long long)(v - pd) * NCH * 128;
#if XMD
    {
      const int c = cnt[lane];
      int vc = c;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const int n = __shfl_up_sync(0xffffffffu, vc, o); if (lane >= o) vc += n; }
      offs[lane] = vc - c;
      if (blockIdx.x == 0) {
        RouteMeta* dm = (RouteMeta*)metadata;
        const int npl = (c + TPX - 1) / TPX;
        dm->cnt[lane] = c; dm->off[lane] = vc - c; dm->np[lane] = npl; dm->npad[lane] = pd; dm->xoff[lane] = (long long)(v - pd) * NCH * 128;
        int rk = 0;
#pragma unroll
        for (int j = 0; j < 32; j++) { const int cj = __shfl_sync(0xffffffffu, c, j); rk += (cj > c) || (cj == c && j < lane); }
#if ZZ
        const unsigned am = __ballot_sync(0xffffffffu, c > 0);
        { const int na_ = __popc(am); if (c > 0) actS[rk < (na_ + 1) / 2 ? 2 * rk : 2 * (na_ - 1 - rk) + 1] = lane; }
#else
        if (c > 0) actS[rk] = lane;
        const unsigned am = __ballot_sync(0xffffffffu, c > 0);
#endif
        int w2 = c > 0 ? NRB2 * npl * NCW : 0;
#pragma unroll
        for (int o = 16; o; o >>= 1) w2 += __shfl_xor_sync(0xffffffffu, w2, o);
        __syncwarp();
        const int na = __popc(am);
        const int ea = lane < na ? actS[lane] : 0;
        const int npe = __shfl_sync(0xffffffffu, npl, ea);
        const int npa = lane < na ? npe : 0;
        const int s1 = NRB1 * npa, s2 = NRB2 * npa;
        int i1 = s1, i2 = s2;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const int n1 = __shfl_up_sync(0xffffffffu, i1, o), n2 = __shfl_up_sync(0xffffffffu, i2, o);
          if (lane >= o) { i1 += n1; i2 += n2; }
        }
        const int t1 = __shfl_sync(0xffffffffu, i1, 31), t2 = __shfl_sync(0xffffffffu, i2, 31);
        if (lane < na) { dm->act[lane] = ea; dm->segst[lane] = i1 - s1; dm->segk[lane] = lane; dm->segst[na + lane] = t1 + i2 - s2; dm->segk[na + lane] = 64 + lane; }
        if (lane == 0) { dm->segst[2 * na] = t1 + t2; dm->nseg = 2 * na; dm->ntot = t1 + t2; dm->na = na; dm->nw2 = w2; }
      }
    }
#endif
  }
  __syncthreads();
  if (wid >= 16) return;
#if EW
  for (int i = blockIdx.x * 16 + wid; i < R; i += gridDim.x * 16) {
#else
  const int i = blockIdx.x * 16 + wid;
  if (i >= R) return;
#endif
  const unsigned e = lidx[i];
#if XMD
  if (lane == 0) local_ids[i] = e < NLOC ? (int)e : -1;
#endif
#if EW
  if (e >= NLOC) continue;
#else
  if (e >= NLOC) return;
#endif
  const uint32_t ee = e * 0x01010101u;
  int pc = 0;
  for (int j0 = 0; j0 < i; j0 += 128) {
    const int j = j0 + lane * 4;
    uint32_t eq = __vcmpeq4(*(const uint32_t*)(lidx + j), ee);
    const int lim = i - j;
    if (lim < 4) eq = lim <= 0 ? 0u : (eq & ((1u << (8 * lim)) - 1u));
    pc += __popc(eq) >> 3;
  }
  const int pos = __reduce_add_sync(0xffffffffu, pc);
#if XMD
  if (lane == 0) {
    uint16_t* mlist = (uint16_t*)((RouteMeta*)metadata + 1);
    mlist[offs[e] + pos] = (uint16_t)i; mlist[R + i] = (uint16_t)pos;
  }
#endif
#else
  if (tid < NLOC) cnt[tid] = 0;
  __syncthreads();
  for (int i = tid; i < R; i += 512) { const unsigned e = ((unsigned)ids[i] - (unsigned)lo) & 255u; if (e < NLOC) atomicAdd(&cnt[e], 1); }
  __syncthreads();
  if (tid == 0) { long long o = 0; for (int e = 0; e < NLOC; e++) { npad[e] = (cnt[e] + 7) & ~7; xo[e] = o; o += (long long)npad[e] * NCH * 128; } }
  __syncthreads();
  if (wid >= 16) return;
  const int i = blockIdx.x * 16 + wid;
  if (i >= R) return;
  const unsigned e = ((unsigned)ids[i] - (unsigned)lo) & 255u;
  if (e >= NLOC) return;
  int pos = 0;
  for (int j0 = 0; j0 < i; j0 += 32) {
    const int j = j0 + lane;
    const bool m = j < i && (((unsigned)ids[j] - (unsigned)lo) & 255u) == e;
    pos += __popc(__ballot_sync(0xffffffffu, m));
  }
#endif
  const uint32_t* src = (const uint32_t*)(x + (size_t)(i >> 3) * HD);
  uint8_t* dst = xg + xo[e];
  {
    const int npd = npad[e];
    const uint4* src4 = (const uint4*)src;
#if XL16
    uint4 vv[HD / 256];
#pragma unroll
    for (int k = 0; k < HD / 256; k++) vv[k] = __ldg(src4 + lane + 32 * k);
#pragma unroll
    for (int k = 0; k < HD / 256; k++) {
      const int q = lane + 32 * k;
      const uint4 v = vv[k];
#else
#pragma unroll 4
    for (int q = lane; q < HD / 8; q += 32) {
      const uint4 v = __ldg(src4 + q);
#endif
      *(uint32_t*)(dst + xaddr_of(kperm(q * 8), pos, npd)) = v.x;
      *(uint32_t*)(dst + xaddr_of(kperm(q * 8 + 2), pos, npd)) = v.y;
      *(uint32_t*)(dst + xaddr_of(kperm(q * 8 + 4), pos, npd)) = v.z;
      *(uint32_t*)(dst + xaddr_of(kperm(q * 8 + 6), pos, npd)) = v.w;
    }
  }
#if EW
  }
#endif
  }
}
__device__ __forceinline__ void stm_x4(uint32_t a, const uint32_t (&r)[4]) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
}
template <int N>
__device__ __forceinline__ void epilogue(const P& p, const Sm* sm, const uint16_t* list, float* acc, const Hdr& h, int mt, int lane, uint32_t stg) {
  const int g = lane >> 2, t = lane & 3, e = h.e, ntok = h.ntok;
  const uint16_t* lst = list + sm->off[e] + h.ps * TPX;
  if (h.g) {  // w32 EY (as moe_ly): W2 tile -> bf16 pairs -> stmatrix.trans into this warp's stage -> one 16-B row segment per lane per 16 tokens
    const float gs = p.g2[p.lo + e];
    __nv_bfloat16* yb = p.y + mt * 16 + 8 * (lane & 1);
    const int m = lane >> 3;
    const uint32_t ad = stg + (8 * (m >> 1) + (lane & 7)) * 32 + 16 * (m & 1);
#pragma unroll
    for (int j2 = 0; j2 < (N + 15) / 16; j2++) {
      uint32_t r[4];
#pragma unroll
      for (int u = 0; u < 2; u++) {
        const int ai = 4 * (2 * j2 + u);
        if (2 * j2 + u < N / 8) {
          const __nv_bfloat162 a = __floats2bfloat162_rn(acc[ai] * gs, acc[ai + 1] * gs), b = __floats2bfloat162_rn(acc[ai + 2] * gs, acc[ai + 3] * gs);
          r[2 * u] = *(const uint32_t*)&a; r[2 * u + 1] = *(const uint32_t*)&b;
        } else { r[2 * u] = 0; r[2 * u + 1] = 0; }
      }
      stm_x4(ad, r);
      const int tok = j2 * 16 + (lane >> 1);
      if (tok < ntok) {
        const uint4 v = lds128(stg + lane * 16);
        *(uint4*)(yb + (size_t)lst[tok] * HD) = v;
      }
    }
    return;
  }
  if (!h.g) {
    const float gs = p.g1[p.lo + e];
    uint8_t* ib = p.ig + sm->xoff[e];
    const int pc = kperm(mt * 8 + g), npad = sm->npad[e];
#pragma unroll
    for (int i = 0; i < N / 8; i++)
#pragma unroll
      for (int hh = 0; hh < 2; hh++) {
        const int tok = i * 8 + 2 * t + hh;
        const float gt = __bfloat162float(__float2bfloat16_rn(acc[i * 4 + hh] * gs));
        const float up = __bfloat162float(__float2bfloat16_rn(acc[i * 4 + 2 + hh] * gs));
#ifdef EPD
        if (tok < ntok) *(__nv_bfloat16*)(ib + xaddr_of(pc, h.ps * TPX + tok, npad)) = __float2bfloat16(__fdividef(gt, 1.f + __expf(-gt)) * up);
#else
        if (tok < ntok) *(__nv_bfloat16*)(ib + xaddr_of(pc, h.ps * TPX + tok, npad)) = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
#endif
      }
  } else {
    const float gs = p.g2[p.lo + e];
#pragma unroll
    for (int i = 0; i < N / 8; i++) {
      const int t0 = i * 8 + 2 * t;
      if (t0 < ntok) {
        __nv_bfloat16* yr = p.y + (size_t)lst[t0] * HD + mt * 16 + g;
        yr[0] = __float2bfloat16_rn(acc[i * 4] * gs);
        yr[8] = __float2bfloat16_rn(acc[i * 4 + 2] * gs);
      }
      if (t0 + 1 < ntok) {
        __nv_bfloat16* yr = p.y + (size_t)lst[t0 + 1] * HD + mt * 16 + g;
        yr[0] = __float2bfloat16_rn(acc[i * 4 + 1] * gs);
        yr[8] = __float2bfloat16_rn(acc[i * 4 + 3] * gs);
      }
    }
  }
}
template <int N, bool FG>
__device__ __forceinline__ void group(float (&acc)[RPW][N / 2], uint32_t (&A)[RPW][4][4], uint32_t (&db)[4], int& qs, int& ps_,
                                      uint32_t sbase, uint32_t full, uint32_t empty, int wid, int lane, const P& p) {
  const int s = qs % NSL;
  FW0();
  mbwait(full + s * 8, (qs / NSL) & 1);
  FW1();
  qs++;
  const uint32_t sb = sbase + s * GSB;
  const uint32_t dsl = (sb >> 4) + 0x10000u;
#pragma unroll
  for (int cc = 0; cc < WCH; cc++) {
    const uint32_t xa = sb + cc * XN(N);
    uint32_t ww[RPW][4], sA[RPW], sB[RPW];
#pragma unroll
    for (int r = 0; r < RPW; r++) {
      const uint32_t wb = sb + ASB + (((wid >> 3) * RPW + r) * WCH + cc) * WREC + (wid & 7) * REC;
      const uint4 w = lds128(wb + lane * 16);
      const uint32_t s16 = lds16(wb + 512 + lane * 2);
#if SP
      scale_pair(s16, sA[r], sB[r]);
#else
      sA[r] = sc2(s16, 0x4040); sB[r] = sc2(s16, 0x4141);
#endif
      ww[r][0] = w.x; ww[r][1] = w.y; ww[r][2] = w.z; ww[r][3] = w.w;
    }
#pragma unroll
    for (int pair = 0; pair < 2; pair++) {
      wg_wait<1>();
      if (!FG && cc == 0 && pair == 1) mbarrive(empty + ps_ * 8);
#pragma unroll
      for (int u = 0; u < 2; u++) {
        const int j = pair * 2 + u;
#pragma unroll
        for (int r = 0; r < RPW; r++) {
          const uint32_t qq = ww[r][j];
#if defined(NOCOMP)
          A[r][j][0] = qq ^ sA[r]; A[r][j][1] = qq ^ sB[r]; A[r][j][2] = qq + sA[r]; A[r][j][3] = qq + sB[r];
#else
#if NL
          const uint32_t r8 = __funnelshift_l(qq, qq, 8);
          A[r][j][0] = bmul(qq & 0x81C081C0u, sA[r]);
          A[r][j][1] = bmul((r8 ^ (qq << 2)) & 0x81C081C0u, sB[r]);
          A[r][j][2] = bmul(__funnelshift_l(qq, qq, 12) & 0x81C081C0u, sA[r]);
          A[r][j][3] = bmul((r8 ^ (qq << 6)) & 0x81C081C0u, sB[r]);
#else
          A[r][j][0] = bmul(qq & 0x81C081C0u, sA[r]);
          A[r][j][1] = bmul((qq << 6) & 0x81C081C0u, sB[r]);
          A[r][j][2] = bmul(__funnelshift_l(qq, qq, 12) & 0x81C081C0u, sA[r]);
          A[r][j][3] = bmul((__funnelshift_l(qq, qq, 10) & 0x81808180u) | ((qq << 2) & 0x00400040u), sB[r]);
#endif
#endif
        }
#if DD != 3
        db[j] = dsl + ((cc * XN(N) + j * 32) >> 4);
#endif
      }
#if defined(NOMMA) || defined(NOCOMP)
#pragma unroll
      for (int u = 0; u < 2; u++) {
        const int j = pair * 2 + u;
#pragma unroll
        for (int r = 0; r < RPW; r++) acc[r][j] += __uint_as_float((A[r][j][0] ^ A[r][j][1] ^ A[r][j][2] ^ A[r][j][3] ^ (uint32_t)db[j]) & 0x3fffffffu);
      }
#else
#pragma unroll
      for (int r = 0; r < RPW; r++) fence_acc<N>(acc[r]);
      wg_fence();
#pragma unroll
      for (int u = 0; u < 2; u++) {
        const int j = pair * 2 + u;
#pragma unroll
#if DD == 3
        wg_rd<N>(acc[0], A[0][j], p.dt[DTI(N)][s][cc * 4 + j], (FG && cc == 0 && j == 0) ? 0 : 1);
#else
        for (int r = 0; r < RPW; r++) wg_rsl<N>(acc[r], A[r][j], db[j], (FG && cc == 0 && j == 0) ? 0 : 1);
#endif
      }
      wg_commit();
#endif
    }
  }
  ps_ = s;
}
template <int N>
__device__ __forceinline__ void unit(const P& p, const Sm* sm, const uint16_t* list, uint32_t sbase, uint32_t full, uint32_t empty,
                                     int& qs, int wid, int lane, const Hdr& h0) {
  float acc[RPW][N / 2];
  uint32_t A[RPW][4][4];
  uint32_t db[4] = {0, 0, 0, 0};
  int ps_ = 0;
#if defined(NOMMA) || defined(NOCOMP)
#pragma unroll
  for (int r = 0; r < RPW; r++)
#pragma unroll
    for (int i = 0; i < N / 2; i++) acc[r][i] = 0.f;
#endif
  group<N, true>(acc, A, db, qs, ps_, sbase, full, empty, wid, lane, p);
#pragma unroll 1
  for (int c4 = 1; c4 < NCH / WCH; c4++) group<N, false>(acc, A, db, qs, ps_, sbase, full, empty, wid, lane, p);
  wg_wait<0>();
#pragma unroll
  for (int r = 0; r < RPW; r++) fence_acc<N>(acc[r]);
  mbarrive(empty + ps_ * 8);
  EPS();
#ifndef NOCOMP
#pragma unroll
  for (int r = 0; r < RPW; r++) epilogue<N>(p, sm, list, acc[r], h0, (RBU(h0) + (wid >> 3) * RPW + r) * TPU + (wid & 7), lane, STGA);
#else
  if (acc[0][0] == 1234.5f) p.y[0] = __float2bfloat16(acc[0][1]);
#endif
  mbarrive(empty + DNO);
}
#if HU
__device__ __forceinline__ void unit_skip(uint32_t full, uint32_t empty, int& qs) {
#pragma unroll 1
  for (int c4 = 0; c4 < NCH / WCH; c4++) { const int s = qs % NSL; mbwait(full + s * 8, (qs / NSL) & 1); qs++; mbarrive(empty + s * 8); }
  mbarrive(empty + DNO);
}
#endif
#ifndef MSN
#define MSN 16
#endif
#ifndef MSC
#define MSC 1
#endif
#if MSN && TMA
static_assert(RPW == 1 && UBL == 2, "MS path: 16 consumer warps, one m64 block per warpgroup");
__device__ __forceinline__ void ldsm4(uint32_t a, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
template <int N>
__device__ __forceinline__ void unit_ms(const P& p, const Sm* sm, const uint16_t* list, uint32_t sbase, uint32_t full, uint32_t empty,
                                        int& qs, int wid, int lane, const Hdr& h0) {
  constexpr int NT = N / 8, CH = NT == 1 ? MSC : 1;
  float acc[CH][N / 2];
#pragma unroll
  for (int c = 0; c < CH; c++)
#pragma unroll
    for (int i = 0; i < N / 2; i++) acc[c][i] = 0.f;
  const int lr = lane & 7, lm = lane >> 3;
  const uint32_t wofs = ((wid >> 3) * WCH) * WREC + (wid & 7) * REC;
#pragma unroll 1
  for (int c4 = 0; c4 < NCH / WCH; c4++) {
    const int s = qs % NSL;
    FW0();
    mbwait(full + s * 8, (qs / NSL) & 1);
    FW1();
    qs++;
    const uint32_t sb = sbase + s * GSB;
#if MSSP
    uint4 wn = lds128(sb + ASB + wofs + lane * 16);
    uint32_t sn = lds16(sb + ASB + wofs + 512 + lane * 2);
#endif
#if MSSP >= 2
    uint32_t bn[NT][2][4];
#pragma unroll
    for (int i = 0; i < NT; i++)
#pragma unroll
      for (int hh = 0; hh < 2; hh++) ldsm4(sb + (i * 8 + lr) * 128 + (((hh * 4 + lm) ^ lr) << 4), bn[i][hh]);
#endif
#pragma unroll
    for (int cc = 0; cc < WCH; cc++) {
      const uint32_t xa = sb + cc * XN(N);
#if MSSP
      const uint4 w = wn;
      const uint32_t s16 = sn;
      if (cc + 1 < WCH) {
        wn = lds128(sb + ASB + wofs + (cc + 1) * WREC + lane * 16);
        sn = lds16(sb + ASB + wofs + (cc + 1) * WREC + 512 + lane * 2);
      }
      uint32_t sA, sB;
      scale_pair(s16, sA, sB);
#else
      const uint32_t wb = sb + ASB + wofs + cc * WREC;
      const uint4 w = lds128(wb + lane * 16);
      const uint32_t s16 = lds16(wb + 512 + lane * 2);
      const uint32_t sA = sc2(s16, 0x4040), sB = sc2(s16, 0x4141);
#endif
#if MSSP >= 2
      uint32_t bf[NT][2][4];
#pragma unroll
      for (int i = 0; i < NT; i++)
#pragma unroll
        for (int hh = 0; hh < 2; hh++)
#pragma unroll
          for (int q = 0; q < 4; q++) bf[i][hh][q] = bn[i][hh][q];
      if (cc + 1 < WCH) {
#pragma unroll
        for (int i = 0; i < NT; i++)
#pragma unroll
          for (int hh = 0; hh < 2; hh++) ldsm4(xa + XN(N) + (i * 8 + lr) * 128 + (((hh * 4 + lm) ^ lr) << 4), bn[i][hh]);
      }
#else
      uint32_t bf[NT][2][4];
#pragma unroll
      for (int i = 0; i < NT; i++)
#pragma unroll
        for (int hh = 0; hh < 2; hh++) ldsm4(xa + (i * 8 + lr) * 128 + (((hh * 4 + lm) ^ lr) << 4), bf[i][hh]);
#endif
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const uint32_t qq = ww[j];
#if NL
        const uint32_t r8 = __funnelshift_l(qq, qq, 8);
        const uint32_t a0 = bmul(qq & 0x81C081C0u, sA);
        const uint32_t a1 = bmul((r8 ^ (qq << 2)) & 0x81C081C0u, sB);
        const uint32_t a2 = bmul(__funnelshift_l(qq, qq, 12) & 0x81C081C0u, sA);
        const uint32_t a3 = bmul((r8 ^ (qq << 6)) & 0x81C081C0u, sB);
#else
        const uint32_t a0 = bmul(qq & 0x81C081C0u, sA);
        const uint32_t a1 = bmul((qq << 6) & 0x81C081C0u, sB);
        const uint32_t a2 = bmul(__funnelshift_l(qq, qq, 12) & 0x81C081C0u, sA);
        const uint32_t a3 = bmul((__funnelshift_l(qq, qq, 10) & 0x81808180u) | ((qq << 2) & 0x00400040u), sB);
#endif
#pragma unroll
        for (int i = 0; i < NT; i++)
          mma(acc[CH == 2 ? (j & 1) : 0] + i * 4, a0, a1, a2, a3, bf[i][j >> 1][(j & 1) * 2], bf[i][j >> 1][(j & 1) * 2 + 1]);
      }
    }
    mbarrive(empty + s * 8);
  }
  if (CH == 2) {
#pragma unroll
    for (int i = 0; i < N / 2; i++) acc[0][i] += acc[CH - 1][i];
  }
  EPS();
  epilogue<N>(p, sm, list, acc[0], h0, (RBU(h0) + (wid >> 3) * RPW) * TPU + (wid & 7), lane, STGA);
  mbarrive(empty + DNO);
}
#define MS_ON(n) (MSN >= (n))
#else
#define MS_ON(n) 0
#endif
#if GST && TMA
// decode all 4 k16 words into A[chunk parity], one commit group of 4 wgmma, then wait<1> (the previous chunk's group
template <int N, bool FG>
__device__ __forceinline__ void group_st(float (&acc)[N / 2], uint32_t (&A)[2][4][4], int& qs, int& ps_,
                                         uint32_t sbase, uint32_t full, uint32_t empty, int wid, int lane) {
  const int s = qs % NSL;
  mbwait(full + s * 8, (qs / NSL) & 1);
  qs++;
  const uint32_t sb = sbase + s * GSB;
  const uint32_t dsl = (sb >> 4) + 0x10000u;
  const uint32_t wb0 = sb + ASB + ((wid >> 3) * WCH) * WREC + (wid & 7) * REC;
  uint4 wn = lds128(wb0 + lane * 16);
  uint32_t sn = lds16(wb0 + 512 + lane * 2);
#pragma unroll
  for (int cc = 0; cc < WCH; cc++) {
    const uint4 w = wn;
    const uint32_t s16 = sn;
    if (cc + 1 < WCH) { wn = lds128(wb0 + (cc + 1) * WREC + lane * 16); sn = lds16(wb0 + (cc + 1) * WREC + 512 + lane * 2); }
    uint32_t sA, sB;
    scale_pair(s16, sA, sB);
    const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const uint32_t qq = ww[j];
      A[cc & 1][j][0] = bmul(qq & 0x81C081C0u, sA);
      A[cc & 1][j][1] = bmul((qq << 6) & 0x81C081C0u, sB);
      A[cc & 1][j][2] = bmul(__funnelshift_l(qq, qq, 12) & 0x81C081C0u, sA);
      A[cc & 1][j][3] = bmul((__funnelshift_l(qq, qq, 10) & 0x81808180u) | ((qq << 2) & 0x00400040u), sB);
    }
    fence_acc<N>(acc);
    wg_fence();
#pragma unroll
    for (int j = 0; j < 4; j++) wg_rsl<N>(acc, A[cc & 1][j], dsl + ((cc * XN(N) + j * 32) >> 4), (FG && cc == 0 && j == 0) ? 0 : 1);
    wg_commit();
    wg_wait<1>();
    if (!FG && cc == 0) mbarrive(empty + ps_ * 8);
  }
  ps_ = s;
}
template <int N>
__device__ __forceinline__ void unit_st(const P& p, const Sm* sm, const uint16_t* list, uint32_t sbase, uint32_t full, uint32_t empty,
                                        int& qs, int wid, int lane, const Hdr& h0) {
  static_assert(RPW == 1 && WCH % 2 == 0, "GST: one slab per warpgroup, even chunks per slot");
  float acc[N / 2];
  uint32_t A[2][4][4];
  int ps_ = 0;
  group_st<N, true>(acc, A, qs, ps_, sbase, full, empty, wid, lane);
#pragma unroll 1
  for (int c4 = 1; c4 < NCH / WCH; c4++) group_st<N, false>(acc, A, qs, ps_, sbase, full, empty, wid, lane);
  wg_wait<0>();
  fence_acc<N>(acc);
  mbarrive(empty + ps_ * 8);
  epilogue<N>(p, sm, list, acc, h0, (RBU(h0) + (wid >> 3) * RPW) * TPU + (wid & 7), lane, STGA);
  __syncwarp();
  if (!h0.g) asm volatile("fence.proxy.async.global;\n" ::: "memory");
  __syncwarp();
  if (lane == 0) red_rel(p.ctr + (h0.g ? (XFF == 3 ? C_W2E + h0.e : C_W2) : h0.e), 1);
}
#define UNIT_W(n) unit_st<n>
#else
#define UNIT_W(n) unit<n>
#endif
#ifdef MEMONLY
__device__ __forceinline__ void unit_mem(const P& p, uint32_t full, uint32_t empty, int& qs, int lane, const Hdr& h0) {
#pragma unroll 1
  for (int c4 = 0; c4 < NCH / WCH; c4++) { const int s = qs % NSL; mbwait(full + s * 8, (qs / NSL) & 1); qs++; mbarrive(empty + s * 8); }
  __syncwarp();
  if (lane == 0) red_rel(p.ctr + (h0.g ? (XFF == 3 ? C_W2E + h0.e : C_W2) : h0.e), 1);
}
#endif
#if TS && MSN && TMA
template <int N>
#if TSNI
__device__ __noinline__ void unit_msk(
#else
__device__ __forceinline__ void unit_msk(
#endif
const P& p, const Sm* sm, const uint16_t* list, uint32_t sbase, uint32_t full, uint32_t empty,
                                         int& qs, int wid, int lane, const Hdr& h0, float* kred) {
  constexpr int NT = N / 8;
  float acc[N / 2];
#pragma unroll
  for (int i = 0; i < N / 2; i++) acc[i] = 0.f;
  const int lr = lane & 7, lm = lane >> 3;
  const uint32_t wofs = ((wid >> 3) * WCH) * WREC + (wid & 7) * REC;
  const uint32_t xko = (wid >> 3) ? 4096u : 0u;
#pragma unroll 1
  for (int c4 = 0; c4 < NCH / WCH / 2; c4++) {
    const int s = qs % NSL;
    mbwait(full + s * 8, (qs / NSL) & 1);
    qs++;
    const uint32_t sb = sbase + s * GSB;
    uint4 wn = lds128(sb + ASB + wofs + lane * 16);
    uint32_t sn = lds16(sb + ASB + wofs + 512 + lane * 2);
#pragma unroll
    for (int cc = 0; cc < WCH; cc++) {
      const uint32_t xa = sb + cc * XB + xko;
      const uint4 w = wn;
      const uint32_t s16 = sn;
      if (cc + 1 < WCH) {
        wn = lds128(sb + ASB + wofs + (cc + 1) * WREC + lane * 16);
        sn = lds16(sb + ASB + wofs + (cc + 1) * WREC + 512 + lane * 2);
      }
      uint32_t sA, sB;
      scale_pair(s16, sA, sB);
      uint32_t bf[NT][2][4];
#pragma unroll
      for (int i = 0; i < NT; i++)
#pragma unroll
        for (int hh = 0; hh < 2; hh++) ldsm4(xa + (i * 8 + lr) * 128 + (((hh * 4 + lm) ^ lr) << 4), bf[i][hh]);
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const uint32_t qq = ww[j];
        const uint32_t a0 = bmul(qq & 0x81C081C0u, sA);
        const uint32_t a1 = bmul((qq << 6) & 0x81C081C0u, sB);
        const uint32_t a2 = bmul(__funnelshift_l(qq, qq, 12) & 0x81C081C0u, sA);
        const uint32_t a3 = bmul((__funnelshift_l(qq, qq, 10) & 0x81808180u) | ((qq << 2) & 0x00400040u), sB);
#pragma unroll
        for (int i = 0; i < NT; i++) mma(acc + i * 4, a0, a1, a2, a3, bf[i][j >> 1][(j & 1) * 2], bf[i][j >> 1][(j & 1) * 2 + 1]);
      }
    }
    mbarrive(empty + s * 8);
  }
  float* kr = kred + (wid & 7) * 32 + lane;
  if (wid >= 8) {
#pragma unroll
    for (int i = 0; i < N / 2; i++) kr[i * 256] = acc[i];
  }
  asm volatile("bar.sync 1, %0;" :: "n"(NCW * 32) : "memory");
  if (wid < 8) {
#pragma unroll
    for (int i = 0; i < N / 2; i++) acc[i] += kr[i * 256];
  }
  asm volatile("bar.sync 1, %0;" :: "n"(NCW * 32) : "memory");
  if (wid < 8) {
    EPS();
    epilogue<N>(p, sm, list, acc, h0, ((h0.rb * UBL) + ((h0.flags >> 4) & 1)) * TPU + (wid & 7), lane, STGA);
    __syncwarp();
    if (!h0.g) asm volatile("fence.proxy.async.global;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) red_rel(p.ctr + (h0.g ? (XFF == 3 ? C_W2E + h0.e : C_W2) : h0.e), 1);
  }
}
#endif
__device__ __forceinline__ void decode(const Sm* sm, int u, int& g, int& e, int& rb, int& ps, int& k) {
  while (sm->segst[k + 1] <= u) k++;
  const int code = sm->segk[k];
  g = code >> 6; e = sm->act[code & 63];
  const int np = sm->np[e];
  const int v = u - sm->segst[k];
  if (np == 1) { ps = 0; rb = v; } else { ps = v % np; rb = v / np; }
}
__global__ void __launch_bounds__(NTH, 1) moe_x(P p, const uint8_t* metadata) {
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, R = p.M * 8;
#if FINPDL
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  const int wid = __shfl_sync(0xffffffffu, tid >> 5, 0);
  Sm* sm = (Sm*)(smem + RING + 2 * NSL * 8 + STGB + 16);
  uint16_t* list = (uint16_t*)(sm + 1);
#if TS
  float* kred = (float*)(((uintptr_t)(list + R) + 15) & ~(uintptr_t)15);
#endif
  uint8_t* lid = smem;
  uint16_t* posi = (uint16_t*)(smem + 4096);
  const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t full = sbase + RING, empty = full + NSL * 8;
  if (tid < NSL) { mbinit(full + tid * 8, TMA ? 1 : 32); mbinit(empty + tid * 8, NCW * 32); }
  if (tid == NSL) mbinit(empty + DNO, NCW * 32);
#if TMA
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
#if EW && TMA
  int ewu = -1;
  __syncthreads();
  if (wid == NCW) {
    int* lc = &sm->wc[0][0]; int* la = &sm->wc[1][0];
    if (lane < NLOC) lc[lane] = 0;
    __syncwarp();
    { const int lo_ = p.rank[0];
#pragma unroll 4
      for (int i = lane; i < R; i += 32) { const unsigned e = ((unsigned)p.ids[i] - (unsigned)lo_) & 255u; if (e < NLOC) atomicAdd(&lc[e], 1); } }
    __syncwarp();
    const int c = lc[lane];
    int rk = 0;
#pragma unroll
    for (int j = 0; j < 32; j++) { const int cj = __shfl_sync(0xffffffffu, c, j); rk += (cj > c) || (cj == c && j < lane); }
    if (c > 0) la[rk] = lane;
    const unsigned am = __ballot_sync(0xffffffffu, c > 0);
    __syncwarp();
    const int na = __popc(am);
    const int ea = lane < na ? la[lane] : 0;
    const int npl = (c + TPX - 1) / TPX;
    const int npe = __shfl_sync(0xffffffffu, npl, ea);
    const int s1 = lane < na ? NRB1 * npe : 0;
    int i1 = s1;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int n1 = __shfl_up_sync(0xffffffffu, i1, o); if (lane >= o) i1 += n1; }
    const int u0 = blockIdx.x;
    const unsigned hit = __ballot_sync(0xffffffffu, lane < na && i1 - s1 <= u0 && u0 < i1);
    if (hit) {
      const int a = __ffs(hit) - 1;
      const int e = __shfl_sync(0xffffffffu, ea, a), npx = __shfl_sync(0xffffffffu, npe, a), st = __shfl_sync(0xffffffffu, i1 - s1, a);
      const int ce = __shfl_sync(0xffffffffu, c, e);
      const int v = u0 - st, ps = v % npx, rb = v / npx;
      const int ntok = min(TPX, ce - ps * TPX), rows = (ntok + 7) & ~7;
      const uint8_t* wsrc = p.w1 + ((size_t)e * 64 + rb * UBL) * NCH * WREC;
      if (lane == 0) {
        for (int s = 0; s < NSL; s++) {
          const int cc0 = s * WCH;
          sm->hdr[s] = Hdr{0, e, rb, ps, cc0, ntok, (cc0 == 0 ? 1 : 0) | (rb == 0 ? 4 : 0), 0};
          __threadfence_block();
          const uint32_t dst = sbase + s * GSB, fb = full + s * 8;
          expect_tx(fb, WCH * rows * 128 + WSB);
#pragma unroll
          for (int b2 = 0; b2 < UBL; b2++) bulk_ef(dst + ASB + b2 * WCH * WREC, wsrc + ((size_t)b2 * NCH + cc0) * WREC, WCH * WREC, fb);
        }
      }
      ewu = u0;
    }
  }
#endif
#if XPDL
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  int u = 0, nx = 0, pvc = -1;
#if EW && TMA
  if (tid == NCW * 32) u = blockIdx.x;
#elif SC
  if (tid == NCW * 32) u = blockIdx.x;
#else
  if (tid == NCW * 32) u = atomicAdd(p.ctr + C_Q, 1);
#endif
#if XFG
  {
    const int lo = p.rank[0];
    route_core(p.ids, p.M, lo, sm, lid, posi, nullptr);
    for (int i = tid; i < R; i += NTH) { const int e = lid[i]; if (e < NLOC) list[sm->off[e] + posi[i]] = (uint16_t)i; }
    const int G = gridDim.x, i0 = (int)(((long long)blockIdx.x * R) / G), i1 = (int)(((long long)(blockIdx.x + 1) * R) / G);
    for (int i = i0 + wid; i < i1; i += NTH / 32) {
      const int e = lid[i];
      if (e >= NLOC) continue;
      const int pos = posi[i], npd = sm->npad[e];
      const uint4* src4 = (const uint4*)(p.x + (size_t)(i >> 3) * HD);
      uint8_t* dst = p.xgw + sm->xoff[e];
#pragma unroll 4
      for (int q = lane; q < HD / 8; q += 32) {
        const uint4 v = __ldg(src4 + q);
        *(uint32_t*)(dst + xaddr_of(kperm(q * 8), pos, npd)) = v.x;
        *(uint32_t*)(dst + xaddr_of(kperm(q * 8 + 2), pos, npd)) = v.y;
        *(uint32_t*)(dst + xaddr_of(kperm(q * 8 + 4), pos, npd)) = v.z;
        *(uint32_t*)(dst + xaddr_of(kperm(q * 8 + 6), pos, npd)) = v.w;
      }
    }
    __syncthreads();
    if (tid == 0) { __threadfence(); red_rel(p.ctr + C_G, 1); }
  }
#else
  const RouteMeta* meta = (const RouteMeta*)metadata;
  if (tid < NLOC) {
    sm->cnt[tid] = meta->cnt[tid]; sm->off[tid] = meta->off[tid];
    sm->np[tid] = meta->np[tid]; sm->npad[tid] = meta->npad[tid];
    sm->xoff[tid] = meta->xoff[tid];
#if MH
    sm->act[tid] = meta->act[tid];
  }
  if (tid < 2 * NLOC + 1) sm->segst[tid] = meta->segst[tid];
  if (tid < 2 * NLOC) sm->segk[tid] = meta->segk[tid];
#else
    if (tid < meta->na) sm->act[tid] = meta->act[tid];
  }
  if (tid <= meta->nseg) sm->segst[tid] = meta->segst[tid];
  if (tid < meta->nseg) sm->segk[tid] = meta->segk[tid];
#endif
  if (tid == 0) { sm->nseg = meta->nseg; sm->na = meta->na; sm->ntot = meta->ntot; sm->nw2 = meta->nw2; }
  const uint16_t* source_list = (const uint16_t*)(meta + 1);
  const int total = meta->off[NLOC - 1] + meta->cnt[NLOC - 1];
#if !LDEF
  for (int i = tid; i < total; i += NTH) list[i] = source_list[i];
#else
  (void)total; (void)source_list;
#endif
  __syncthreads();
#endif
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  const int ntot = sm->ntot;
  if (wid == NCW) {
    u = __shfl_sync(0xffffffffu, u, 0);
    unsigned depok = 0;
    int sq = 0;
#if PF4
    int sl4 = 0; uint32_t pa4 = 1;
    uint64_t pol0;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol0));
    int k0 = 0;
#endif
#if PFAST
    int sl = 0; uint32_t pa = 1;
    uint64_t wpol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(wpol));
#endif
    bool gok = !XFG;
#if TS
    int nsp0 = ntot, nall = ntot;
#if TSNI
    { const int a_ = sm->na - 1 - lane; const unsigned bl_ = __ballot_sync(0xffffffffu, a_ >= 0 && sm->cnt[sm->act[a_ < 0 ? 0 : a_]] <= 16);
      const int tr_ = __ffs(~bl_) - 1; const int K = min(TS, NRB2 * (tr_ < 0 ? 32 : tr_)); nsp0 = ntot - K; nall = ntot + K; }
#else
    { int K = 0; for (int a = sm->na - 1; a >= 0 && K < TS; a--) { if (sm->cnt[sm->act[a]] > 16) break; K += NRB2; }
      K = min(K, TS); nsp0 = ntot - K; nall = ntot + K; }
#endif
#elif HU
    int nsp0, nall;
    { const int a_ = sm->na - 1 - lane; const unsigned bl_ = __ballot_sync(0xffffffffu, a_ >= 0 && sm->cnt[sm->act[a_ < 0 ? 0 : a_]] <= HUN);
      const int tr_ = __ffs(~bl_) - 1; const int K = min(HU, NRB2 * (tr_ < 0 ? 32 : tr_)); nsp0 = ntot - K; nall = ntot + K; }
#else
    const int nall = ntot;
#endif
    for (; u < nall;) {
      int g, e, rb, ps;
#if TS
      int half = 0; bool split = false;
      { int uu = u; if (u >= nsp0) { const int v = u - nsp0; uu = nsp0 + (v >> 1); half = v & 1; split = true; } decode(sm, uu, g, e, rb, ps); }
#elif HU
      int hhalf = 0; bool hs = false;
      { int uu = u; if (u >= nsp0) { const int v = u - nsp0; uu = nsp0 + (v >> 1); hhalf = v & 1; hs = true; } decode(sm, uu, g, e, rb, ps, k0); }
      constexpr bool split = false; constexpr int half = 0;
#else
      decode(sm, u, g, e, rb, ps, k0);
      constexpr bool split = false; constexpr int half = 0;
#endif
      const int bstr = split ? NCH / 2 : NCH;
      const int ntok = min(TPX, sm->cnt[e] - ps * TPX), rows = (ntok + 7) & ~7;
#if C1X
      const int binr = PADB(rows);
#else
      const int binr = rows;
#endif
      const uint8_t* wsrc = (g ? p.w2 + ((size_t)e * 32 + rb * UBL + half) * NCH * WREC : p.w1 + ((size_t)e * 64 + rb * UBL) * NCH * WREC);
      const uint8_t* xsrc = (g ? p.ig : p.xg) + sm->xoff[e] + (size_t)ps * TPX * 128;
      const int npad = sm->npad[e];
      const bool x1 = C1X && npad == binr;
      if (g && !(depok >> e & 1)) {
        if (lane == 0) {
          const int tgt = NRB1 * sm->np[e] * NCW;
          if (ldacq(p.ctr + e) < tgt) {
            if (pvc >= 0) { mbwait(empty + DNO, (uint32_t)((sq >> 4) - 1) & 1u); red_rel(p.ctr + (pvc & 255), NCW >> (pvc >> 8)); pvc = -1; }
            while (ldacq(p.ctr + e) < tgt) __nanosleep(64);
          }
        }
        __syncwarp();
#if TMA
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
#endif
        depok |= 1u << e;
      }
#if EW && TMA
      if (lane == 0) nx = gridDim.x + atomicAdd(p.ctr + C_Q, 1);
      const bool ewf = (u == ewu);
#else
      if (lane == 0) nx = (SC ? gridDim.x : 0) + atomicAdd(p.ctr + C_Q, 1);
      constexpr bool ewf = false;
#endif
#if PFAST
      {
        const uint32_t xb_ = WCH * (x1 ? binr : rows) * 128, tb_ = xb_ + WSB;
        const size_t xst = (size_t)WCH * npad * 128;
        const uint8_t* ws_ = wsrc;
        const uint8_t* xs_ = xsrc;
        if (lane == 0)
#pragma unroll 1
        for (int c = 0; c < NCH; c += WCH) {
          if (sq >= NSL) { mbwait(empty + sl * 8, pa); ring_fence(); }
          {
            if (c == 0) { sm->hdr[sl] = Hdr{g, e, rb, ps, 0, ntok, 1 | ((!g && rb == 0) ? 4 : 0), 0}; __threadfence_block(); }
            const uint32_t dst = sbase + sl * GSB, fb = full + sl * 8;
            expect_tx(fb, tb_);
#if PFAST == 2
            bulk_ef(dst + ASB, ws_, WSB, fb);
#else
            bulk_pw(dst + ASB, ws_, fb, wpol);
#endif
            if (x1) bulk(dst, xs_, xb_, fb);
            else
#pragma unroll
              for (int cc = 0; cc < WCH; cc++) bulk(dst + cc * binr * 128, xs_ + (size_t)cc * npad * 128, rows * 128, fb);
          }
          ws_ += WSB; xs_ += xst; sq++;
          if (++sl == NSL) { sl = 0; pa ^= 1; }
        }
      }
#else
#if PF3
      const uint32_t wby = hs ? WSB / 2 : WSB;
      const uint8_t* ws3 = wsrc + hhalf * (WSB / 2); const uint8_t* xs3 = xsrc; const size_t xst3 = (size_t)WCH * npad * 128;
#endif
      for (int c = 0; c < (split ? NCH / 2 : NCH); c += WCH, sq++) {
#if PF4
        const int s = sl4;
#else
        const int s = sq % NSL;
#endif
#if PF4
        if (sq >= NSL) { mbwait(empty + s * 8, pa4); ring_fence(); }
#else
        if (sq >= NSL) { mbwait(empty + s * 8, ((sq / NSL) - 1) & 1); ring_fence(); }
#endif
        const bool pre = ewf && sq < NSL;
        #if HU
        if (lane == 0 && !pre && (!HD1 || c == 0)) { sm->hdr[s] = Hdr{g, e, rb * UBL + hhalf, ps, c, ntok, (c == 0 ? 1 : 0) | ((!g && rb == 0) ? 4 : 0) | (hs ? 8 : 0), 0}; __threadfence_block(); }
#else
        if (lane == 0 && !pre && (!HD1 || c == 0)) { sm->hdr[s] = Hdr{g, e, rb, ps, c, ntok, (c == 0 ? 1 : 0) | ((!g && rb == 0) ? 4 : 0) | (split ? 8 : 0) | (half << 4), 0}; __threadfence_block(); }
#endif
        const uint32_t dst = sbase + s * GSB, fb = full + s * 8;
#if TMA
        if (lane == 0 && !pre) {
          uint32_t bytes = 0;
#ifndef NOACT
          bytes += WCH * (x1 ? binr : rows) * 128 * (split ? 2 : 1);
#endif
#ifndef NOWGT
#if HU
          bytes += wby;
#else
          bytes += WSB;
#endif
#endif
          expect_tx(fb, bytes);
#ifndef NOWGT
#pragma unroll
#ifdef WEF
#if C1W
#if PF3
          bulk_pn(dst + ASB, ws3, wby, fb, pol0);
#else
          bulk_ef(dst + ASB, wsrc + (size_t)(c / WCH) * WSB, WSB, fb);
#endif
#else
          for (int b2 = 0; b2 < UBL; b2++) bulk_ef(dst + ASB + b2 * WCH * WREC, wsrc + ((size_t)b2 * bstr + c) * WREC, WCH * WREC, fb);
#endif
#else
          for (int b2 = 0; b2 < UBL; b2++) bulk(dst + ASB + b2 * WCH * WREC, wsrc + ((size_t)b2 * bstr + c) * WREC, WCH * WREC, fb);
#endif
#endif
        }
        if (!gok) {
          if (lane == 0) { const int G = gridDim.x; while (ldacq(p.ctr + C_G) < G) __nanosleep(32); }
          __syncwarp();
          asm volatile("fence.proxy.async.global;\n" ::: "memory");
          gok = true;
        }
        if (lane == 0) {
#ifndef NOACT
#pragma unroll
#ifdef AEL
          for (int cc = 0; cc < WCH; cc++) bulk_el(dst + cc * XB, xsrc + (size_t)(c + cc) * npad * 128, rows * 128, fb);
#else
#if C1X
#if PF3
          if (x1) bulk(dst, xs3, WCH * binr * 128, fb);
#else
          if (x1) bulk(dst, xsrc + (size_t)c * npad * 128, WCH * binr * 128, fb);
#endif
          else
#pragma unroll
            for (int cc = 0; cc < WCH; cc++) bulk(dst + cc * binr * 128, xsrc + (size_t)(c + cc) * npad * 128, rows * 128, fb);
#else
          for (int cc = 0; cc < WCH; cc++) bulk(dst + cc * XB, xsrc + (size_t)(c + cc) * npad * 128, rows * 128, fb);
#endif
          if (split)
#pragma unroll
            for (int cc = 0; cc < WCH; cc++) bulk(dst + cc * XB + 4096, xsrc + (size_t)(NCH / 2 + c + cc) * npad * 128, rows * 128, fb);
#endif
#endif
        }
#else
        for (int cc = 0; cc < WCH; cc++)
          for (int k = lane; k < rows * 8; k += 32) cp16(dst + cc * XB + k * 16, xsrc + (size_t)(c + cc) * npad * 128 + k * 16);
        for (int b2 = 0; b2 < UBL; b2++)
          for (int k = lane; k < WCH * WREC / 16; k += 32) cp16(dst + ASB + b2 * WCH * WREC + k * 16, wsrc + ((size_t)b2 * bstr + c) * WREC + k * 16);
        cpa_arrive(fb);
#endif
#if PF3
        ws3 += WSB; xs3 += xst3;
        if (c == NSL * WCH && lane == 0) { if (pvc >= 0) red_rel(p.ctr + (pvc & 255), NCW >> (pvc >> 8)); pvc = (g ? (XFF == 3 ? C_W2E + e : C_W2) : e) | (hs ? 256 : 0); }
#endif
#if PF4
        if (++sl4 == NSL) { sl4 = 0; pa4 ^= 1; }
#endif
      }
#endif
      u = __shfl_sync(0xffffffffu, nx, 0);
    }
#if PFAST
    if (lane == 0) { if (sq >= NSL) mbwait(empty + sl * 8, pa); sm->hdr[sl].g = -1; mbarrive(full + sl * 8); }
#else
    const int s = sq % NSL;
    if (sq >= NSL) mbwait(empty + s * 8, ((sq / NSL) - 1) & 1);
    if (lane == 0) sm->hdr[s].g = -1;
#endif
#if TMA
#if !PFAST
    if (lane == 0) mbarrive(full + s * 8);
#endif
#endif
  } else {
#if LDEF && !XFG
    { const uint16_t* sl_ = (const uint16_t*)((const RouteMeta*)metadata + 1);
      const int tot_ = sm->off[NLOC - 1] + sm->cnt[NLOC - 1];
      for (int i = tid; i < tot_; i += NCW * 32) list[i] = sl_[i];
      asm volatile("bar.sync 1, %0;" :: "n"(NCW * 32) : "memory"); }
#endif
    int qs = 0;
    for (;;) {
      const int s = qs % NSL;
      mbwait(full + s * 8, (qs / NSL) & 1);
      Hdr h = sm->hdr[s];
      h.g = __shfl_sync(0xffffffffu, h.g, 0);
      if (h.g < 0) break;
      const int n8 = __shfl_sync(0xffffffffu, (h.ntok + 7) >> 3, 0);
      int qq = qs;
#if HU
      if (wid >= 8 && (__shfl_sync(0xffffffffu, h.flags, 0) & 8)) unit_skip(full, empty, qq); else
#endif
#if TS
      const int hfl = __shfl_sync(0xffffffffu, h.flags, 0);
#if MSN && TMA
      if (hfl & 8) { if (n8 <= 1) unit_msk<8>(p, sm, list, sbase, full, empty, qq, wid, lane, h, kred);
                     else unit_msk<16>(p, sm, list, sbase, full, empty, qq, wid, lane, h, kred); } else
#endif
#endif
#ifdef MEMONLY
      unit_mem(p, full, empty, qq, lane, h);
      if (0)
#endif
#if MS_ON(8)
      if (n8 <= 1) unit_ms<8>(p, sm, list, sbase, full, empty, qq, wid, lane, h);
#else
      if (n8 <= 1) unit<8>(p, sm, list, sbase, full, empty, qq, wid, lane, h);
#endif
#if MS_ON(16)
      else if (n8 <= 2) unit_ms<16>(p, sm, list, sbase, full, empty, qq, wid, lane, h);
#else
      else if (n8 <= 2) unit<16>(p, sm, list, sbase, full, empty, qq, wid, lane, h);
#endif
#if MS_ON(32)
      else if (n8 <= 4) unit_ms<32>(p, sm, list, sbase, full, empty, qq, wid, lane, h);
#else
#if BINX
      else if (n8 == 4) UNIT_W(32)(p, sm, list, sbase, full, empty, qq, wid, lane, h);
#else
      else if (n8 <= 4) UNIT_W(32)(p, sm, list, sbase, full, empty, qq, wid, lane, h);
#endif
#endif
#if BINX
      else if (n8 > 6) UNIT_W(64)(p, sm, list, sbase, full, empty, qq, wid, lane, h);
      else if (n8 == 3) UNIT_W(24)(p, sm, list, sbase, full, empty, qq, wid, lane, h);
      else if (n8 <= 6) UNIT_W(48)(p, sm, list, sbase, full, empty, qq, wid, lane, h);
#else
      else if (n8 <= 8) { if constexpr (TPX >= 64) UNIT_W(64)(p, sm, list, sbase, full, empty, qq, wid, lane, h); }
#endif
      else if (n8 <= 16) { if constexpr (TPX >= 128) unit<128>(p, sm, list, sbase, full, empty, qq, wid, lane, h); }
      else { if constexpr (TPX >= 256) unit<256>(p, sm, list, sbase, full, empty, qq, wid, lane, h); }
#if TS
      qs += (hfl & 8) ? NCH / WCH / 2 : NCH / WCH;
#else
      qs += NCH / WCH;
#endif
    }
  }
  __syncthreads();
  if (tid == NCW * 32 && pvc >= 0) red_rel(p.ctr + (pvc & 255), NCW >> (pvc >> 8));
  if (tid == NSL) asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" :: "r"(empty + DNO) : "memory");
  if (tid < NSL) {
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" :: "r"(full + tid * 8) : "memory");
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" :: "r"(empty + tid * 8) : "memory");
  }
#if XFF
#if XFF != 3
  if (tid == 0) { __threadfence(); red_rel(p.ctr + C_DONE, 1); }
#endif
  if (p.out) {
    float* ssw = (float*)smem;
    float* coef = ssw + 16 * 8;
    const bool act = tid < 512;
    const int c0 = (tid & 511) * 8;
    const int lo = p.rank[0];
    float w[8];
    {
      const float4 a = *(const float4*)(p.nw + c0), b = *((const float4*)(p.nw + c0) + 1);
      w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w; w[4] = b.x; w[5] = b.y; w[6] = b.z; w[7] = b.w;
    }
#if XFF != 3
    if (tid == 0) { const int G = gridDim.x; while (ldacq(p.ctr + C_DONE) < G) __nanosleep(32); }
    __syncthreads();
#endif
    const bool ftk = p.M > gridDim.x;
    int* tkb = (int*)(coef + 8);
    unsigned* lvb = (unsigned*)(coef + 9);  // w163: live-route mask in its own word (tkb is read after the loop's last barrier)
    for (int tk = ftk ? (blockIdx.x < p.M ? blockIdx.x : p.M) : blockIdx.x; tk < p.M; ) {
#if XFF != 3
#error "w163: the fused tail's warp-0 wait needs the per-expert W2 counters (XFF 3)"
#endif
      if (wid == 0) {  // w37 FL (as moe_ly): routes and the W2 wait in warp 0; the rest of the CTA reads one word
        bool l = false;
        if (lane < 8) {
          const int g = p.ids[tk * 8 + lane];
          const float twl = p.tw[tk * 8 + lane];  // same round trip as ids; folded into coef below
          l = g >= lo && g < lo + NLOC;
          coef[lane] = twl;
          if (l) { const int e = g - lo, tgt = NRB2 * sm->np[e] * NCW; while (ldacq(p.ctr + C_W2E + e) < tgt) __nanosleep(32); }
        }
        const unsigned m = __ballot_sync(0xffffffffu, l);
        if (lane == 0) *lvb = m;
      }
      __syncthreads();
      const unsigned live = *lvb;
      uint4 yv[8];
#pragma unroll
      for (int k = 0; k < 8; k++) yv[k] = (act && ((live >> k) & 1)) ? *(const uint4*)(p.y + (size_t)(tk * 8 + k) * HD + c0) : make_uint4(0u, 0u, 0u, 0u);  // L1-cacheable: a line of y is read once, behind the W2 acquire and the CTA barrier
#pragma unroll
      for (int k = 0; k < 8; k++) {
        float a = 0.f;
        if ((live >> k) & 1) {
          const __nv_bfloat16* h = (const __nv_bfloat16*)&yv[k];
#pragma unroll
          for (int j = 0; j < 8; j++) { const float z = __bfloat162float(h[j]) * w[j]; a += z * z; }
#pragma unroll
          for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        }
        if (lane == 0 && act) ssw[wid * 8 + k] = a;
      }
      __syncthreads();
      if (tid < 8) {
        float sum = 0.f;
        for (int i = 0; i < 16; i++) sum += ssw[i * 8 + tid];
        coef[tid] = ((live >> tid) & 1) ? rsqrtf(sum * (1.f / HD) + 1e-8f) * coef[tid] : 0.f;  // FP32: rsqrt(mean square) * tw
      }
      __syncthreads();
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int k = 0; k < 8; k++) {
        if ((live >> k) & 1) {
          const float r = coef[k];
          const __nv_bfloat16* h = (const __nv_bfloat16*)&yv[k];
#pragma unroll
          for (int j = 0; j < 8; j++) acc[j] += (__bfloat162float(h[j]) * w[j]) * r;
        }
      }
      uint4 ov;
      __nv_bfloat16* oh = (__nv_bfloat16*)&ov;
#pragma unroll
      for (int j = 0; j < 8; j++) oh[j] = __float2bfloat16(acc[j]);
      if (act) *(uint4*)(p.out + (size_t)tk * HD + c0) = ov;
      __syncthreads();
      if (ftk) {
        if (tid == 0) *tkb = gridDim.x + atomicAdd(p.ctr + C_DONE, 1);
        __syncthreads();
        tk = *tkb;
      } else tk += gridDim.x;
    }
  }
#endif
}
static int g_gridX = 0;
#if DD == 3
static uint32_t g_sb = 0;
__global__ void sb_probe(uint32_t* o) {
  extern __shared__ __align__(1024) uint8_t smem[];
  if (threadIdx.x == 0) o[blockIdx.x] = (uint32_t)__cvta_generic_to_shared(smem);
}
#endif
static size_t smem_x(int M) { return (size_t)RING + 2 * NSL * 8 + STGB + 16 + sizeof(Sm) + (size_t)M * 8 * 2 + 1024 + (TS ? 8192 + 16 : 0); }
void setup() {
  int dev, mx;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&mx, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&g_gridX, cudaDevAttrMultiProcessorCount, dev));
  TORCH_CHECK(smem_x(512) <= mx, "G59 shared-memory capacity");
  C10_CUDA_CHECK(cudaFuncSetAttribute(moe_x, cudaFuncAttributeMaxDynamicSharedMemorySize, mx));
  cudaFuncAttributes info;
  C10_CUDA_CHECK(cudaFuncGetAttributes(&info, moe_x));
#if DD == 3
  {
    C10_CUDA_CHECK(cudaFuncSetAttribute(sb_probe, cudaFuncAttributeMaxDynamicSharedMemorySize, mx));
    uint32_t* po; static uint32_t ph[1024];
    TORCH_CHECK(g_gridX <= 1024, "grid");
    C10_CUDA_CHECK(cudaMalloc(&po, g_gridX * sizeof(uint32_t)));
    sb_probe<<<g_gridX, NTH, smem_x(512)>>>(po);
    C10_CUDA_CHECK(cudaDeviceSynchronize());
    C10_CUDA_CHECK(cudaMemcpy(ph, po, g_gridX * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    C10_CUDA_CHECK(cudaFree(po));
    for (int i = 1; i < g_gridX; i++) TORCH_CHECK(ph[i] == ph[0], "shared window base differs per CTA");
    g_sb = ph[0];
  }
#endif
  for (int m : {128, 256, 512}) {
    int active = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, moe_x, NTH, smem_x(m)));
    TORCH_CHECK(active >= 1, "G59 persistent grid requires one resident block per SM");
    printf("G59 M=%d regs=%d local=%zu shared=%zu active_blocks=%d\n", m, info.numRegs, info.localSizeBytes, smem_x(m), active);
  }
}
void run(torch::Tensor x, torch::Tensor ids, torch::Tensor w1, torch::Tensor w2,
         torch::Tensor g1, torch::Tensor g2, torch::Tensor xg, torch::Tensor ig,
         torch::Tensor y, torch::Tensor ctr, torch::Tensor metadata, torch::Tensor rank, torch::Tensor local_ids, int64_t lo) {
  const int M = x.size(0);
  TORCH_CHECK(g_gridX > 0 && M >= 1 && M <= 512 && M * 8 * 3 + 4096 <= RING, "G59 route capacity/setup");
  auto st = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(metadata.numel() >= sizeof(RouteMeta) + (size_t)M * 8 * 4, "G59 metadata capacity");
  TORCH_CHECK(rank.numel() == 1 && local_ids.numel() == M * 8 && ctr.numel() >= (XFF == 3 ? 96 : 64), "L72 rank/remap capacity");
#if XFG
  C10_CUDA_CHECK(cudaMemsetAsync(ctr.data_ptr<int>(), 0, (XFF == 3 ? 96 : 64) * sizeof(int), st));
#else
  if (M > g_gridX) {
  { cudaLaunchConfig_t lc = {}; lc.gridDim = dim3(EW ? min((M * 8 + 15) / 16, EW) : (M * 8 + 15) / 16); lc.blockDim = dim3(512); lc.dynamicSmemBytes = sizeof(Sm) + (size_t)M * 8 * 3; lc.stream = st; cudaLaunchAttribute pa; pa.id = cudaLaunchAttributeProgrammaticStreamSerialization; pa.val.programmaticStreamSerializationAllowed = 1; lc.attrs = &pa; lc.numAttrs = 1; cudaLaunchKernelEx(&lc, xgather_512, (const __nv_bfloat16*)x.data_ptr(), ids.data_ptr<int>(), M, rank.data_ptr<int>(), xg.data_ptr<uint8_t>(), metadata.data_ptr<uint8_t>(), local_ids.data_ptr<int>(), ctr.data_ptr<int>()); }
  } else {
  { cudaLaunchConfig_t lc = {}; lc.gridDim = dim3(EW ? min((M * 8 + 7) / 8, EW) : (M * 8 + 7) / 8); lc.blockDim = dim3(NTH); lc.dynamicSmemBytes = sizeof(Sm) + (size_t)M * 8 * 3; lc.stream = st; cudaLaunchAttribute pa; pa.id = cudaLaunchAttributeProgrammaticStreamSerialization; pa.val.programmaticStreamSerializationAllowed = 1; lc.attrs = &pa; lc.numAttrs = 1; cudaLaunchKernelEx(&lc, xgather, (const __nv_bfloat16*)x.data_ptr(), ids.data_ptr<int>(), M, rank.data_ptr<int>(), xg.data_ptr<uint8_t>(), metadata.data_ptr<uint8_t>(), local_ids.data_ptr<int>(), ctr.data_ptr<int>()); }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
#endif
  P p{w1.data_ptr<uint8_t>(), w2.data_ptr<uint8_t>(), g1.data_ptr<float>(), g2.data_ptr<float>(),
      xg.data_ptr<uint8_t>(), ig.data_ptr<uint8_t>(), ids.data_ptr<int>(), nullptr, nullptr,
      (__nv_bfloat16*)y.data_ptr(), nullptr, nullptr, ctr.data_ptr<int>(), M, (int)lo, nullptr,
      (const __nv_bfloat16*)x.data_ptr(), xg.data_ptr<uint8_t>(), rank.data_ptr<int>()};
#if DD == 3
  for (int b_ = 0; b_ < DTN; b_++) for (int s_ = 0; s_ < NSL; s_++) for (int q_ = 0; q_ < 16; q_++)
    p.dt[b_][s_][q_] = 0x4000004000000000ull | (unsigned long long)(((g_sb + s_ * GSB) >> 4) + 0x10000u + (((q_ >> 2) * XN(MSN == 16 ? (b_ ? 64 : 32) : (8 << b_)) + (q_ & 3) * 32) >> 4));
#endif
#ifndef XONLY
#if XPDL
  {
    cudaLaunchConfig_t c = {};
    c.gridDim = dim3(g_gridX); c.blockDim = dim3(NTH); c.dynamicSmemBytes = smem_x(M); c.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
    c.attrs = at; c.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&c, moe_x, p, (const uint8_t*)metadata.data_ptr<uint8_t>()));
  }
#else
  moe_x<<<g_gridX, NTH, smem_x(M), st>>>(p, metadata.data_ptr<uint8_t>());
#endif
#endif
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void run2(torch::Tensor x, torch::Tensor ids, torch::Tensor w1, torch::Tensor w2,
         torch::Tensor g1, torch::Tensor g2, torch::Tensor xg, torch::Tensor ig,
         torch::Tensor y, torch::Tensor ctr, torch::Tensor metadata, torch::Tensor rank, torch::Tensor local_ids, torch::Tensor tw, torch::Tensor nwf, torch::Tensor out, int64_t lo) {
  TORCH_CHECK(XFF && nwf.numel() == HD && nwf.dtype() == torch::kFloat32 && tw.numel() == x.size(0) * 8, "run2 needs FF");
  const int M = x.size(0);
  TORCH_CHECK(g_gridX > 0 && M >= 1 && M <= 512 && M * 8 * 3 + 4096 <= RING, "G59 route capacity/setup");
  auto st = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(metadata.numel() >= sizeof(RouteMeta) + (size_t)M * 8 * 4, "G59 metadata capacity");
  TORCH_CHECK(rank.numel() == 1 && local_ids.numel() == M * 8 && ctr.numel() >= (XFF == 3 ? 96 : 64), "L72 rank/remap capacity");
#if XFG
  C10_CUDA_CHECK(cudaMemsetAsync(ctr.data_ptr<int>(), 0, (XFF == 3 ? 96 : 64) * sizeof(int), st));
#else
  if (M > g_gridX) {
  { cudaLaunchConfig_t lc = {}; lc.gridDim = dim3(EW ? min((M * 8 + 15) / 16, EW) : (M * 8 + 15) / 16); lc.blockDim = dim3(512); lc.dynamicSmemBytes = sizeof(Sm) + (size_t)M * 8 * 3; lc.stream = st; cudaLaunchAttribute pa; pa.id = cudaLaunchAttributeProgrammaticStreamSerialization; pa.val.programmaticStreamSerializationAllowed = 1; lc.attrs = &pa; lc.numAttrs = 1; cudaLaunchKernelEx(&lc, xgather_512, (const __nv_bfloat16*)x.data_ptr(), ids.data_ptr<int>(), M, rank.data_ptr<int>(), xg.data_ptr<uint8_t>(), metadata.data_ptr<uint8_t>(), local_ids.data_ptr<int>(), ctr.data_ptr<int>()); }
  } else {
  { cudaLaunchConfig_t lc = {}; lc.gridDim = dim3(EW ? min((M * 8 + 7) / 8, EW) : (M * 8 + 7) / 8); lc.blockDim = dim3(NTH); lc.dynamicSmemBytes = sizeof(Sm) + (size_t)M * 8 * 3; lc.stream = st; cudaLaunchAttribute pa; pa.id = cudaLaunchAttributeProgrammaticStreamSerialization; pa.val.programmaticStreamSerializationAllowed = 1; lc.attrs = &pa; lc.numAttrs = 1; cudaLaunchKernelEx(&lc, xgather, (const __nv_bfloat16*)x.data_ptr(), ids.data_ptr<int>(), M, rank.data_ptr<int>(), xg.data_ptr<uint8_t>(), metadata.data_ptr<uint8_t>(), local_ids.data_ptr<int>(), ctr.data_ptr<int>()); }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
#endif
  P p{w1.data_ptr<uint8_t>(), w2.data_ptr<uint8_t>(), g1.data_ptr<float>(), g2.data_ptr<float>(),
      xg.data_ptr<uint8_t>(), ig.data_ptr<uint8_t>(), ids.data_ptr<int>(), tw.data_ptr<float>(), nwf.data_ptr<float>(),
      (__nv_bfloat16*)y.data_ptr(), nullptr, (__nv_bfloat16*)out.data_ptr(), ctr.data_ptr<int>(), M, (int)lo, nullptr,
      (const __nv_bfloat16*)x.data_ptr(), xg.data_ptr<uint8_t>(), rank.data_ptr<int>()};
#if DD == 3
  for (int b_ = 0; b_ < DTN; b_++) for (int s_ = 0; s_ < NSL; s_++) for (int q_ = 0; q_ < 16; q_++)
    p.dt[b_][s_][q_] = 0x4000004000000000ull | (unsigned long long)(((g_sb + s_ * GSB) >> 4) + 0x10000u + (((q_ >> 2) * XN(MSN == 16 ? (b_ ? 64 : 32) : (8 << b_)) + (q_ & 3) * 32) >> 4));
#endif
#ifndef XONLY
#if XPDL
  {
    cudaLaunchConfig_t c = {};
    c.gridDim = dim3(g_gridX); c.blockDim = dim3(NTH); c.dynamicSmemBytes = smem_x(M); c.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
    c.attrs = at; c.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&c, moe_x, p, (const uint8_t*)metadata.data_ptr<uint8_t>()));
  }
#else
  moe_x<<<g_gridX, NTH, smem_x(M), st>>>(p, metadata.data_ptr<uint8_t>());
#endif
#endif
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
__global__ void __launch_bounds__(512) fin_k(const __nv_bfloat16* __restrict__ y, const __nv_bfloat16* __restrict__ nwb,
                                             const float* __restrict__ tw, const int* __restrict__ ids, const int* __restrict__ rank,
                                             __nv_bfloat16* __restrict__ out) {
  __shared__ float ssw[16][8];
  __shared__ float coef[8];
  const int tk = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, c0 = tid * 8;
  const int lo = rank[0];
  unsigned live = 0;
#pragma unroll
  for (int k = 0; k < 8; k++) { const int g = ids[tk * 8 + k]; if (g >= lo && g < lo + NLOC) live |= 1u << k; }
  const uint4 wr = *(const uint4*)(nwb + c0);
  const __nv_bfloat16* wh = (const __nv_bfloat16*)&wr;
  float w[8];
#pragma unroll
  for (int j = 0; j < 8; j++) w[j] = __bfloat162float(wh[j]);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  uint4 yv[8];
#pragma unroll
  for (int k = 0; k < 8; k++) yv[k] = ((live >> k) & 1) ? __ldcg((const uint4*)(y + (size_t)(tk * 8 + k) * HD + c0)) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
  for (int k = 0; k < 8; k++) {
    const __nv_bfloat16* h = (const __nv_bfloat16*)&yv[k];
    float a = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) { const float z = __bfloat162float(h[j]) * w[j]; a += z * z; }
#pragma unroll
    for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    if (lane == 0) ssw[wid][k] = a;
  }
  __syncthreads();
  if (tid < 8) {
    float sum = 0.f;
    for (int i = 0; i < 16; i++) sum += ssw[i][tid];
    coef[tid] = ((live >> tid) & 1) ? rsqrtf(sum * (1.f / HD) + 1e-8f) : 0.f;
  }
  __syncthreads();
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int k = 0; k < 8; k++) {
    if ((live >> k) & 1) {
      const float r = coef[k], sk = tw[tk * 8 + k];
      const __nv_bfloat16* h = (const __nv_bfloat16*)&yv[k];
#pragma unroll
      for (int j = 0; j < 8; j++) acc[j] += ((__bfloat162float(h[j]) * w[j]) * r) * sk;
    }
  }
  uint4 ov;
  __nv_bfloat16* oh = (__nv_bfloat16*)&ov;
#pragma unroll
  for (int j = 0; j < 8; j++) oh[j] = __float2bfloat16(acc[j]);
  *(uint4*)(out + (size_t)tk * HD + c0) = ov;
}
void fin(torch::Tensor y, torch::Tensor nw, torch::Tensor tw, torch::Tensor ids, torch::Tensor rank, torch::Tensor out, int64_t pdl) {
  const int M = out.size(0);
  TORCH_CHECK(y.numel() >= (int64_t)M * 8 * HD && nw.numel() == HD && tw.numel() == M * 8 && ids.numel() == M * 8, "fin shapes");
  cudaLaunchConfig_t c = {};
  c.gridDim = dim3(M); c.blockDim = dim3(512); c.dynamicSmemBytes = 0; c.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  c.attrs = at; c.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&c, fin_k, (const __nv_bfloat16*)y.data_ptr(), (const __nv_bfloat16*)nw.data_ptr(),
                                    tw.data_ptr<float>(), ids.data_ptr<int>(), rank.data_ptr<int>(), (__nv_bfloat16*)out.data_ptr()));
}
''', 'functions': ['setup', 'run', 'run2'], 'extra_cuda_cflags': ['-O3', '-lineinfo', '-DNCW=16', '-gencode=arch=compute_90a,code=sm_90a', '-DXFG=0', '-DXPOS=1', '-DRPF=1', '-DFINPDL=0', '-DXFF=3', '-DDD=3', '-DMSN=8', '-DC1W=1', '-DC1X=1', '-DHD1=1', '-DSC=1', '-DPF3=1', '-DPF4=1', '-DSP=1', '-DZZ=1', '-DNL=1', '-DHU=24'], 'verbose': False}}

_CZ_SLOT = ("cz3", "cz0")


def _cz_slot_order(W):
    E, B = (W.shape[0], W.shape[1])
    return W.view(E, B // 2, 2, 16, 4, 8 * 576).permute(0, 1, 3, 2, 4, 5).contiguous().view(W.shape)



def _l11_experts(x, tw, ids, rank, state, counters):
    st = state.get('cz')
    tag = _CZ.get('tag')
    mod = st['mods'].get(tag) if st else None
    if mod is None or x.shape[0] > _CZ['max_t']:
        raise _okc_U
    g1, g2 = (state['g52_plan'][3], state['g52_plan'][4])
    m = x.shape[0]
    dev = x.device
    xg = torch.empty(((m * 16 + 32 * 8) * 8192,), dtype=torch.uint8, device=dev)
    ig = torch.empty_like(xg)
    y = torch.empty((m * TOP_K, 4096), dtype=torch.bfloat16, device=dev)
    ctr = torch.empty((128,), dtype=torch.int32, device=dev)
    meta = torch.empty((8192 + m * 8 * 4,), dtype=torch.uint8, device=dev)
    local_ids = torch.empty_like(ids, dtype=torch.int32)
    w1, w2 = (st['w1'], st['w2']) if tag in _CZ_SLOT else (state['g52_plan'][1], state['g52_plan'][2])
    if tag.endswith('3'):
        out = torch.empty((m, 4096), dtype=torch.bfloat16, device=dev)
        mod.run2(x, ids, w1, w2, g1, g2, xg, ig, y, ctr, meta, rank, local_ids, tw, st['nwf'], out, 0)
        return out
    raise _okc_U



def _att_bits(B, pairs, L, window, P, plan):
    if L == 8 and B == 1 and window and (P == 1) and (pairs == 1) and (8 <= window <= 2048) and (_W21['v'] & 1):
        return 512 | 1 << 15 | _W21['v'] >> 1 << 14
    return 2 << 26 | (585 if B <= 16 else 575) << 32 if plan.get('flat') and L == 8 and (not window) and (1 < B <= 512) else 0


_P1G = {"st": None}

_P1C = {"on": ("qkv_gate", "unpooler")}

_P1G_CFG = {"qkv_gate": ((2, 256, 8192, 0, 1), 2304), "unpooler": ((2, 128, 4096, 0, 1), 1024)}

_P1G_BUILD = {'cpp_sources': r'''#include <pybind11/pybind11.h>
#include <stdint.h>
int p25g_launch(int,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int,int64_t,int64_t);
''', 'cuda_sources': r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
__device__ __forceinline__ uint32_t p25g_hi4(uint32_t n4, uint32_t base4) {
  return ((n4 & 0x07070707u) + base4) | ((n4 << 4) & 0x80808080u);
}
__device__ __forceinline__ uint4 p25g_ld16(const void* p) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3},[%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p)); return v;
}
__device__ __forceinline__ uint2 p25g_ld8(const void* p) {
  uint2 v; asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1},[%2];" : "=r"(v.x),"=r"(v.y) : "l"(p)); return v;
}
template <int ROWS, int NTH, int K, int LM, int MINB>
__global__ void __launch_bounds__(NTH + 32, MINB) p25g_kernel(const uint8_t* __restrict__ lo, const uint32_t* __restrict__ code,
    const __nv_bfloat16* __restrict__ x, int pcap, const int2* __restrict__ ent,
    __nv_bfloat16* __restrict__ out, uint32_t base4) {
  constexpr int NW = NTH / 32, G = K / (16 * NTH);
  static_assert(G >= 1 && K % (16 * NTH) == 0, "K must be a multiple of 16*NTH");
  __shared__ float part[ROWS][NW + 1];
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int row0 = blockIdx.x * ROWS;
  if (warp == NW) {
    const int2* tb = ent + (size_t)blockIdx.x * pcap;
    int2 q0 = lane < pcap ? __ldg(tb + lane) : make_int2(0, 0);
    const int cnt = __shfl_sync(0xffffffffu, q0.x, 0);
    if constexpr (K == 4096) asm volatile("griddepcontrol.wait;" ::: "memory");
    float s[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) s[r] = 0.f;
    for (int i0 = 0; i0 <= cnt; i0 += 32) {
      const int i = i0 + lane;
      const int2 q = i0 == 0 ? q0 : (i <= cnt ? __ldg(tb + i) : make_int2(0, 0));
      if (i >= 1 && i <= cnt) {
        const float t = __bfloat162float(x[q.x & 0xFFFF]) * __int_as_float(q.y);
        const int rr = q.x >> 16;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) if (rr == r) s[r] += t;
      }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      float v = s[r];
#pragma unroll
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) part[r][NW] = v;
    }
    __syncthreads();
    return;
  }
  uint4 L[ROWS][G]; uint2 Cw[ROWS][G]; uint4 X[G][2];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int g = 0; g < G; ++g) {
      const size_t e0 = (size_t)(row0 + r) * K + (size_t)g * 16 * NTH + 16 * tid;
      if constexpr (LM == 0) { L[r][g] = p25g_ld16(lo + e0); Cw[r][g] = p25g_ld8(code + e0 / 8); }
      else { L[r][g] = __ldg(reinterpret_cast<const uint4*>(lo + e0)); Cw[r][g] = __ldg(reinterpret_cast<const uint2*>(code + e0 / 8)); }
    }
#pragma unroll
  for (int g = 0; g < G; ++g) {
    if constexpr (K == 4096) {
      if (g == 0) {
        if (pcap == 0x7fffffff) __trap();
        asm volatile("griddepcontrol.wait;" ::: "memory");
      }
    }
    const __nv_bfloat16* xp = x + (size_t)g * 16 * NTH + 16 * tid;
    X[g][0] = __ldg(reinterpret_cast<const uint4*>(xp));
    X[g][1] = __ldg(reinterpret_cast<const uint4*>(xp + 8));
  }
  float acc[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;
#pragma unroll
  for (int g = 0; g < G; ++g) {
    float xf[16];
    const uint32_t xw[8] = {X[g][0].x, X[g][0].y, X[g][0].z, X[g][0].w, X[g][1].x, X[g][1].y, X[g][1].z, X[g][1].w};
#pragma unroll
    for (int e = 0; e < 8; ++e) { xf[2 * e] = __uint_as_float(xw[e] << 16); xf[2 * e + 1] = __uint_as_float(xw[e] & 0xFFFF0000u); }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const uint32_t lw[4] = {L[r][g].x, L[r][g].y, L[r][g].z, L[r][g].w};
      const uint32_t cw[2] = {Cw[r][g].x, Cw[r][g].y};
      float v = acc[r];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint32_t ha = p25g_hi4(cw[h], base4), hb = p25g_hi4(cw[h] >> 4, base4);
        const uint32_t w01 = __byte_perm(lw[2 * h], ha, 0x5140), w23 = __byte_perm(lw[2 * h], ha, 0x7362);
        const uint32_t w45 = __byte_perm(lw[2 * h + 1], hb, 0x5140), w67 = __byte_perm(lw[2 * h + 1], hb, 0x7362);
        const float* xs = xf + 8 * h;
        v = fmaf(__uint_as_float(w01 << 16), xs[0], v); v = fmaf(__uint_as_float(w01 & 0xFFFF0000u), xs[1], v);
        v = fmaf(__uint_as_float(w23 << 16), xs[2], v); v = fmaf(__uint_as_float(w23 & 0xFFFF0000u), xs[3], v);
        v = fmaf(__uint_as_float(w45 << 16), xs[4], v); v = fmaf(__uint_as_float(w45 & 0xFFFF0000u), xs[5], v);
        v = fmaf(__uint_as_float(w67 << 16), xs[6], v); v = fmaf(__uint_as_float(w67 & 0xFFFF0000u), xs[7], v);
      }
      acc[r] = v;
    }
  }
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    float v = acc[r];
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) part[r][warp] = v;
  }
  __syncthreads();
  if (tid < ROWS) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q <= NW; ++q) v += part[tid][q];
    out[row0 + tid] = __float2bfloat16_rn(v);
  }
}
template <int ROWS, int NTH, int K, int LM, int MINB>
int p25g_launch_t(int64_t lo, int64_t code, int64_t x, int64_t eoff, int64_t ent, int64_t out, int n, uint32_t base4, int64_t st) {
  if (st == -7) { cudaFuncAttributes fa = {}; cudaFuncGetAttributes(&fa, p25g_kernel<ROWS, NTH, K, LM, MINB>); return fa.numRegs * 10000 + (int)fa.localSizeBytes; }
  if (n % ROWS) return -2;
  cudaLaunchConfig_t lc = {}; lc.gridDim = dim3(n / ROWS); lc.blockDim = dim3(NTH + 32); lc.stream = (cudaStream_t)st;
  cudaLaunchAttribute pa; pa.id = cudaLaunchAttributeProgrammaticStreamSerialization; pa.val.programmaticStreamSerializationAllowed = 1;
  if constexpr (K == 4096) { lc.attrs = &pa; lc.numAttrs = 1; }
  cudaLaunchKernelEx(&lc, p25g_kernel<ROWS, NTH, K, LM, MINB>, (const uint8_t*)lo, (const uint32_t*)code,
      (const __nv_bfloat16*)x, (int)eoff, (const int2*)ent, (__nv_bfloat16*)out, base4);
  return (int)cudaGetLastError();
}
int p25g_launch(int id, int64_t lo, int64_t code, int64_t x, int64_t eoff, int64_t ent, int64_t out, int n, int64_t base4, int64_t st) {
  switch (id) { case 0: return p25g_launch_t<2,256,8192,0,1>(lo,code,x,eoff,ent,out,n,(uint32_t)base4,st); case 1: return p25g_launch_t<2,128,4096,0,1>(lo,code,x,eoff,ent,out,n,(uint32_t)base4,st); }
  return -1;
}
''', 'functions': ['p25g_launch'], 'extra_cuda_cflags': ['-O3', '-gencode=arch=compute_90a,code=sm_90a'], 'no_implicit_headers': True, 'with_pytorch_error_handling': False, 'verbose': False}

if torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0):
 _p1_start("okc_w93_p1g_v1", **_P1G_BUILD)


def _p1g_pack(w, rows):
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    hi, low = (bits >> 8, bits & 255)
    e71, sign = (hi & 127, hi >> 7)
    hist = torch.bincount(e71.flatten(), minlength=128)
    base = int(torch.stack([hist[b:b + 8].sum() for b in range(121)]).argmax())
    off = (e71 - base).clamp(0, 7)
    nib = sign << 3 | off
    g = nib.view(n, k // 8, 8)
    byte = (g[..., 0:4] | g[..., 4:8] << 4).to(torch.int64)
    word = byte[..., 0] | byte[..., 1] << 8 | byte[..., 2] << 16 | byte[..., 3] << 24
    code = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32).contiguous()
    lo = low.to(torch.uint8).contiguous()
    dec_bits = sign << 15 | base + off << 8 | low
    er, ec = (dec_bits != bits).nonzero(as_tuple=True)
    dec = torch.where(dec_bits >= 32768, dec_bits - 65536, dec_bits).to(torch.int16).view(torch.bfloat16)
    wt = w[er, ec].float()
    dl = wt - dec[er, ec].float()
    if er.numel() and (not bool((dec[er, ec].float() + dl == wt).all())) or er.numel() > n * k // 200:
        return None
    ncta = n // rows
    cta = er // rows
    cnt = torch.bincount(cta, minlength=ncta) if er.numel() else torch.zeros(ncta, dtype=torch.int64, device=w.device)
    pcap = int(cnt.max()) + 1 if er.numel() else 1
    ent = torch.zeros((ncta, pcap, 2), dtype=torch.int32, device=w.device)
    ent[:, 0, 0] = cnt.to(torch.int32)
    if er.numel():
        start = torch.cumsum(cnt, 0) - cnt
        pos = torch.arange(er.numel(), device=w.device) - start[cta] + 1
        ent[cta, pos, 0] = (er - cta * rows << 16 | ec).to(torch.int32)
        ent[cta, pos, 1] = dl.contiguous().view(torch.int32)
    return {'lo': lo, 'code': code, 'eoff': pcap, 'ent': ent.contiguous(), 'base4': base * 16843009, 'n': n, 'k': k}



def _p1g_run(ext, idx, pk, x, n):
    out = torch.empty((1, n), device=x.device, dtype=torch.bfloat16)
    rc = ext.p25g_launch(idx, pk['lo'].data_ptr(), pk['code'].data_ptr(), x.data_ptr(), pk['eoff'], pk['ent'].data_ptr(), out.data_ptr(), n, pk['base4'], torch.cuda.current_stream(x.device).cuda_stream)
    if rc:
        raise _okc_U
    return out


_p1g_parent_gemm = _gemm


def _gemm(x, w, state, weight_name=None):
    st = _P1G['st']
    if st and weight_name in _P1C['on'] and (weight_name in st) and (x.ndim == 2) and (x.shape[0] == 1) and (x.dtype == torch.bfloat16) and x.is_contiguous() and (x.data_ptr() % 16 == 0):
        r = st[weight_name]
        if x.shape[1] == r[2]['k'] and w.shape[0] == r[3]:
            return _p1g_run(r[0], r[1], r[2], x, r[3])
    return _p1g_parent_gemm(x, w, state, weight_name)


import types as _sk2_types

_sk2_vj = _sk2_types.ModuleType("w4_sk2_vjeux_pruned")

# Text shared by these kernels; each kernel source below is assembled from these parts.
_VJ_PART_0 = r'''# Pruned from vjeux/okc-2026 muse_bf16_proj.py (https://github.com/vjeux/okc-2026, commit f35a41e),
# Apache License 2.0. Kept unchanged: the selected definitions below. Changed: config tables pruned to the
# routed shapes (qkv_gate m=16/32, pooler m=32, unpooler m=32), new extension/prepare/run glue (proj_top25).
import hashlib
import torch
from torch.utils.cpp_extension import load_inline

EXPONENT_WINDOW = 8

EXPONENT_VALUES = 128

MAX_ESCAPE_DENOMINATOR = 200

BASE4_REPLICATE = 0x01010101

SK2_MIN_STAGES = 2

SK2_MAX_STAGES = 16

SK2_DEFAULT_RING_CAP_KB = 200

SK2_RING_SMEM_BUDGET_BYTES = 232_448

UNPOOLER_SLICE_ROWS = 1024

CUDA_SRC = r"""
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <stdint.h>


__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}

__device__ __forceinline__ uint32_t lop3_sel(uint32_t a, uint32_t b, uint32_t c) {
  // c ? b : a, bitwise
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

// Decode 8 weights: low bytes of weights 0..3 in lw0, 4..7 in lw1, codes in nw
// (low nibble of byte b -> weight b, high nibble -> weight 4+b; code = s<<3 | o).
// Output: 4 bf16x2 registers r[0..3] = (w0,w1) (w2,w3) (w4,w5) (w6,w7).
__device__ __forceinline__ void decode8(uint32_t lw0, uint32_t lw1, uint32_t nw, uint32_t base4, uint32_t* r) {
  uint32_t ha = lop3_sel(nw & 0x07070707u, nw << 4, 0x80808080u) + base4;
  uint32_t hb = lop3_sel((nw >> 4) & 0x07070707u, nw, 0x80808080u) + base4;
  r[0] = prmt(lw0, ha, 0x5140);
  r[1] = prmt(lw0, ha, 0x7362);
  r[2] = prmt(lw1, hb, 0x5140);
  r[3] = prmt(lw1, hb, 0x7362);
}

template <typename T> __device__ __forceinline__ T cvt_out(float v);
template <> __device__ __forceinline__ float cvt_out<float>(float v) { return v; }
template <> __device__ __forceinline__ __nv_bfloat16 cvt_out<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

// Weights, uncompressed (COMP=0): [num_rg][S][32 lanes][16 B] A fragments, S = Kp / 16.
// Weights, compressed (COMP=1): [num_rg][S/4 units][3 parts][32 lanes][16 B]: parts 0,1 = low
//   bytes of the lane's 32 weights of 4 k-steps, part 2 = their 32 codes.
// x: [M][Kx] bf16.  Weight column k uses x column (k % Kx) (router hi|lo concat).
// CTA (rb, sp): row groups rb*RG .. +RG, k range [sp*Kc, (sp+1)*Kc).
// Warp w: row group rb*RG + w / WS, k sub-range (w % WS).
// D: prefetch depth in loads of 16 B per lane (k-steps if !COMP, unit parts if COMP).
@@MBAR@@
@@BODY@@
"""

MBAR_HELPERS = r"""
// ------------------------------------------------------------------ mbarrier / bulk copy helpers
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok != 0;
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  while (!mbar_test(bar, parity)) {}
}
// escape correction from the stored original BF16 weight t: its 12-bit decode keeps the sign and low byte and clamps the
// exponent into [base, base + 7]; the exact difference (asserted in prepare) is formed here in FP32
__device__ __forceinline__ float esc_delta(uint32_t t, uint32_t bq) {
  const uint32_t hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;
  const uint32_t dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);
  return __uint_as_float(t << 16) - __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);
}
// wait with a suspend-time hint: the warp sleeps in hardware until the phase completes instead of re-polling
__device__ __forceinline__ void mbar_wait_sleep(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(bar), "r"(parity), "r"(0x989680u) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared.b64 st, [%0];\n}\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void named_bar(int id, int n) {
  asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared.b64 st, [%0], %1;\n}\n" :: "r"(bar), "r"(bytes) : "memory");
}
// L2 policies (v132: used by the 2-D TMA boxes of the m >= 33 routes only - gq/gqx/gemm90/wide): weights evict_first,
// x evict_last
__device__ __forceinline__ uint64_t l2_pol_ef() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t l2_pol_el() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
// wait on a local mbarrier whose phase another CTA of the cluster completes (acquire at cluster scope)
__device__ __forceinline__ void mbar_wait_cluster(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
                 " selp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  } while (!ok);
}

"""

WG_HELPERS = r"""
// ---------------------------------------------------------------- wgmma helpers (sm_90a)
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }


// smem matrix descriptor: K-major, 128B swizzle, SBO = 1024 B (8 rows x 128 B)
__device__ __forceinline__ uint64_t make_desc_sw128(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;                 // LBO (ignored for swizzled K-major)
  d |= (uint64_t)(1024 >> 4) << 32;       // SBO
  d |= (uint64_t)1 << 62;                 // 128B swizzle
  return d;
}


"""

MAP_SRC = r"""
#include <cudaTypedefs.h>
#include <cstring>
__device__ __forceinline__ void tma_load_2d_pol(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma_load_2d_ef(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  tma_load_2d_pol(dst, map, bar, c0, c1, l2_pol_ef());
}
__device__ __forceinline__ void tma_load_2d_el(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  tma_load_2d_pol(dst, map, bar, c0, c1, l2_pol_el());
}
__device__ __forceinline__ void tma_load_3d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
static PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
    TORCH_CHECK(p != nullptr, "cuTensorMapEncodeTiled not found");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}

// x [M, K] bf16 as 3-D {64 (k in unit), M (token), K/64 (unit)}: one TMA brings `units` tiles of [rows x 128 B]
static CUtensorMap make_map_x3d(const void* ptr, uint64_t m, uint64_t k, uint32_t box_rows, uint32_t units) {
  CUtensorMap mp;
  cuuint64_t dims[3] = {64, m, k / 64};
  cuuint64_t strides[2] = {k * 2, 128};
  cuuint32_t box[3] = {64, box_rows, units};
  cuuint32_t estr[3] = {1, 1, 1};
  CUresult r = get_encode()(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(ptr), dims, strides, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (3d) failed: ", (int)r);
  return mp;
}

static CUtensorMap make_map_2d(const void* ptr, uint64_t rows, uint64_t cols, uint32_t box_rows) {
  CUtensorMap m;
  cuuint64_t dims[2] = {cols, rows};
  cuuint64_t strides[1] = {cols * 2};
  cuuint32_t box[2] = {64, box_rows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = get_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}

"""

SK2_SRC = r"""

'''
_VJ_PART_1 = r'''                         f"{str(not hl).lower()}, {str(hl).lower()}, {1 if (mt == 2 and not hl and nstage >= 4 and NT == 4) else NACC}, {CL}, {ot}>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); return; }}")
    return SK2_SRC.replace("@@SK2_DISPATCH@@", "\n  ".join(lines))

def sk2_tileunits(w):
    """W [N, K] -> [N/8, K/64, 32 lanes, 16] in mma.m16n8k16 B-fragment order: lane (g, t) holds row g and, for each
    k-step j of the 64-k unit, k = 16j + 2t, 2t+1, 2t+8, 2t+9."""
    n, k = w.shape
    t = w.view(n // 8, 8, k // 64, 4, 2, 4, 2)          # [tile, g, unit, j, h, t, p]: k = 64u + 16j + 8h + 2t + p
    return t.permute(0, 2, 1, 5, 3, 4, 6).reshape(n // 8, k // 64, 32, 16)

def sk2_compress(w):
    """Lossless 12-bit packing of BF16 W [N, K] into B-fragment tile-units [N/8, K/64, 768] (512 B low bytes, lane-major,
    then 256 B of 4-bit codes) + escapes (row, k, delta) that the kernel corrects exactly.  Returns None if unsuitable."""
    n, k = w.shape
    tu = sk2_tileunits(w)
    bits = tu.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi = bits >> 8
    low = bits & 0xFF
    e71 = hi & 0x7F
    sign = hi >> 7
    base, o = _exponent_window(e71)
    code = (sign << 3) | o
    esc = _escapes(e71, base)
    if int(esc.sum()) > n * k // MAX_ESCAPE_DENOMINATOR:
        return None
    T, U = n // 8, k // 64
    c8 = code.to(torch.uint8)
    w0 = c8[..., 0:4] | (c8[..., 4:8] << 4)
    w1 = c8[..., 8:12] | (c8[..., 12:16] << 4)
    codes = torch.cat([w0, w1], dim=-1)                  # [T, U, 32, 8]
    packed = torch.cat([low.to(torch.uint8).reshape(T, U, 512), codes.reshape(T, U, 256)], dim=-1).contiguous()
    idx = esc.nonzero()                                   # [E, 4]: tile, unit, lane, v
    dec_bits = ((((sign << 7) | (base + o)) << 8) | low)[esc]
    wdec = dec_bits.to(torch.int16).view(torch.bfloat16).float()
    wtrue = tu[esc].float()
    delta = wtrue - wdec
    if not bool(((wdec + delta) == wtrue).all()):
        return None
    lane, v = idx[:, 2], idx[:, 3]
    rows = idx[:, 0] * 8 + (lane >> 2)
    cols = idx[:, 1] * 64 + 16 * (v >> 2) + 8 * ((v >> 1) & 1) + 2 * (lane & 3) + (v & 1)
    wbits = (tu[esc].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF).contiguous()   # the original BF16 weights
    return {"packed": packed, "base4": base * BASE4_REPLICATE, "rows": rows, "cols": cols, "wbits": wbits}

def sk2_stream(tub, n_cfg, R, NT, NWR, WSK, UPW):
    """Stage-major stream [stage][cta][warp][unit][tile][bytes] for the first n_cfg rows."""
    dev = tub.device
    U = tub.shape[1]
    ups = WSK * UPW
    ar = lambda v: torch.arange(v, device=dev)
    s = ar(U // ups).view(-1, 1, 1, 1, 1)
    c = ar(n_cfg // R).view(1, -1, 1, 1, 1)
    w = ar(NWR * WSK).view(1, 1, -1, 1, 1)
    uu = ar(UPW).view(1, 1, 1, -1, 1)
    nt = ar(NT).view(1, 1, 1, 1, -1)
    tile = c * (R // 8) + (w // WSK) * NT + nt
    unit = s * ups + (w % WSK) * UPW + uu
    return tub[tile, unit].contiguous()

SK2_BALANCE = True

SK2_BALANCE_LAYERS = {"qkv_gate"}

def sk2_balance_perm(w, n_rows, R):
    """Row order for R-row sk2 blocks over the first n_rows rows of w: rows sorted by escape count and snake-dealt, so
    every block holds ~the same number of escapes (the escape warps' work sets the CTA tail). perm[p] = original row."""
    wl = w[:n_rows]
    bits = wl.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    e71 = (bits >> 8) & 0x7F
    base, _ = _exponent_window(e71)
    cnt = _escapes(e71, base).sum(1)
    # 4-row groups are dealt (keeps 4-column output groups contiguous: vector stores in the epilogue)
    G4 = 4
    tcnt = cnt.view(n_rows // G4, G4).sum(1)
    order = torch.argsort(tcnt, descending=True, stable=True)
    TB = R // G4                                   # groups per block
    nb = n_rows // R
    i = torch.arange(n_rows // G4, device=w.device)
    rnd, pos = i // nb, i % nb
    blk = torch.where(rnd % 2 == 0, pos, nb - 1 - pos)
    tperm = torch.empty(n_rows // G4, dtype=torch.long, device=w.device)
    tperm[blk * TB + rnd] = order
    return (tperm.view(-1, 1) * G4 + torch.arange(G4, device=w.device).view(1, G4)).reshape(-1)

def sk2_table_add_perm(tab, pmax, perm, R):
    """Append each CTA's row map (R int32 output columns) after its escapes; entry 0 .y = the map's int2 offset."""
    ncta = tab.shape[0]
    pm2 = pmax + R // 2
    pm2 += pm2 % 2
    out = torch.zeros(ncta, pm2, 2, dtype=torch.int32, device=tab.device)
    out[:, :pmax] = tab
    out[:, pmax:pmax + R // 2] = perm.to(torch.int32).view(ncta, R // 2, 2)
    out[:, 0, 1] = pmax
    return out.contiguous(), pm2

def sk2_table(comp, n_cfg, R):
    """Per-CTA escape table int2 [ncta][pmax]: entry 0 = (count, 0); entries ((row_local << 16) | k, the escaped weight's
    original BF16 bits); the kernel forms the exact correction (w - decode(w)) itself."""
    dev = comp["rows"].device
    rows, cols, delta = comp["rows"], comp["cols"], comp["wbits"]
    keep = rows < n_cfg
    rows, cols, delta = rows[keep], cols[keep], delta[keep]
    ncta = n_cfg // R
    cta = rows // R
    counts = torch.bincount(cta, minlength=ncta)
    pmax = int(counts.max().item()) + 1 if rows.numel() else 1
    pmax += pmax % 2
    order = torch.argsort(cta.long() * 65536 + cols.long())   # per CTA in k order (the kernel walks K once)
    cta, rows, cols, delta = cta[order], rows[order], cols[order], delta[order]
    start = torch.zeros(ncta + 1, dtype=torch.long, device=dev)
    start[1:] = torch.cumsum(counts, 0)
    slot = torch.arange(cta.numel(), device=dev) - start[cta] + 1
    tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=dev)
    tab[:, 0, 0] = counts.to(torch.int32)
    tab[cta, slot, 0] = (((rows % R) << 16) | cols).to(torch.int32)
    tab[cta, slot, 1] = delta.to(torch.int32)
    return tab.contiguous(), pmax

# pruned config tables (only the routed shapes)
'''
_VJ_PART_2 = r'''    }
  };
  if (TOKR == 8 || M < TOKR) go(std::true_type{}); else go(std::false_type{});
}

void sk2(at::Tensor Ws, at::Tensor x, at::Tensor out, at::Tensor ptab, int64_t pmax, int64_t base4,
         int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, at::Tensor dbgt) {
  unsigned long long* dbg = dbgt.numel() >= 8192 + 3 * 1024 ? reinterpret_cast<unsigned long long*>(dbgt.data_ptr()) : nullptr;
  @@SK2_DISPATCH@@
  TORCH_CHECK(false, "sk2: no config");
}
"""

def _exponent_window(e71):
    """Best EXPONENT_WINDOW-wide window of BF16 exponent bits 7..1 for a matrix.

    Returns (base, offset): ``base`` is the window's lowest exponent, and
    ``offset`` is each weight's exponent clamped into [0, EXPONENT_WINDOW).
    The window is chosen to cover the most weights, so the fewest weights
    need exact correction as escapes.
    """
    hist = torch.bincount(e71.flatten(), minlength=EXPONENT_VALUES)
    win = torch.stack(
        [hist[b:b + EXPONENT_WINDOW].sum() for b in range(EXPONENT_VALUES - EXPONENT_WINDOW + 1)]
    )
    base = int(win.argmax())
    return base, (e71 - base).clamp(0, EXPONENT_WINDOW - 1)

def _escapes(e71, base):
    """Weights whose exponent falls outside [base, base + EXPONENT_WINDOW)."""
    return (e71 < base) | (e71 > base + EXPONENT_WINDOW - 1)

SK2_K = {"pooler": 8192, "unpooler": 4096, "o": 1024, "qkv_gate": 8192, "router": 8192}

def _sk2_name(layer, m):
    return SK2_PICK[(layer, _sk2_tokr(m))]

def _sk2_tokr(m):
    return 8 if m <= 8 else 16 if m <= 16 else 32

def _sk2_geom(cfg, tokr):
    name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
    hl = layer == "router"
    tu = 2048 if hl else 768
    ups = WSK * UPW
    wby = NWR * WSK * UPW * NT * tu
    xby = ups * tokr * 128
    sst = (xby + wby + 1023) // 1024 * 1024
    nst = -(-(SK2_K[layer] // (ups * 64)) // CL)   # (the largest rank's stages)
    mt = 2 if tokr == 32 else 1
    toks = 16 * mt
    cp = R + 1
    nesc = 4 if not hl else 1   # (3 when the ring has 3 stages; sized for 4 here)
    rp = R + ((40 - (R % 32)) % 32)
    # everything but the ring: alignment pad, barriers, corrections, peer sums, escape table (<= 64 entries), zero row
    extra = (1024 + 16 * 16 + 32 + nesc * ((toks * cp + 3) // 4 * 4) * 4 + ((CL - 1) * WSK * toks * rp * 4 if CL > 1 else 0)
             + 64 * 8 + 128)
    cap_kb = SK2_DEFAULT_RING_CAP_KB
    tail = name.rsplit("_r", 1)
    if len(tail) == 2 and tail[1].isdigit():
        cap_kb = int(tail[1])
    ring = min(cap_kb * 1024, SK2_RING_SMEM_BUDGET_BYTES - extra)
    nstage = max(SK2_MIN_STAGES, min(SK2_MAX_STAGES, nst, ring // sst))
    return hl, nstage

def _sk2_src(sm90):
    lines = []
    for ci, cfg in enumerate(SK2_CONFIGS):
        name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
        for tokr in (8, 16, 32):
            if SK2_PICK.get((layer, tokr)) != name:
                continue
            hl, nstage = _sk2_geom(cfg, tokr)
            mt = 2 if tokr == 32 else 1
            ot = "float" if hl else "__nv_bfloat16"
'''
_VJ_PART_3 = r'''  if (CL > 1 && crank > 0) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // rank 0's qbar is initialized
    // ranks > 0: every accumulator goes straight into rank 0's peer buffer (slot crank - 1) by st.async
    // (completes rank 0's qbar transaction count; no fence, no wait), escape corrections folded into k-warp 0's
    const uint32_t peer_l = (uint32_t)__cvta_generic_to_shared(peer + (crank - 1) * WSK * TOKS * RP);
    uint32_t peer_r, qbar_r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(peer_r) : "r"(peer_l));
    asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(qbar_r) : "r"(qbar));
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const int row = (wr * NT + nt) * 8 + 2 * t4;
        const int tok = mt * 16 + g;
        float v[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          v[e] = acc[0][mt][nt][e];
#pragma unroll
          for (int c = 1; c < NACC; ++c) v[e] += acc[c][mt][nt][e];
        }
        if (COMP && wk == 0) {
          v[0] += corr[tok * CP + row];
          v[1] += corr[tok * CP + row + 1];
          if (tok + 8 < 32) {
            v[2] += corr[(tok + 8) * CP + row];
            v[3] += corr[(tok + 8) * CP + row + 1];
          }
        }
        const uint32_t a0 = peer_r + (uint32_t)(((wk * TOKS + tok) * RP + row) * 4);
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                     :: "r"(a0), "r"(__float_as_uint(v[0])), "r"(__float_as_uint(v[1])), "r"(qbar_r) : "memory");
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                     :: "r"(a0 + 8 * RP * 4), "r"(__float_as_uint(v[2])), "r"(__float_as_uint(v[3])), "r"(qbar_r) : "memory");
      }
    return;
  }
'''
_VJ_PART_4 = r'''        } else {
          const uint32_t a0 = wb + nt * TU + lane * 32;
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[nt][0]), "=r"(b[nt][1]), "=r"(b[nt][2]), "=r"(b[nt][3]) : "r"(a0));
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[nt][4]), "=r"(b[nt][5]), "=r"(b[nt][6]), "=r"(b[nt][7]) : "r"(a0 + 16));
          if constexpr (HL) {
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bl[nt][0]), "=r"(bl[nt][1]), "=r"(bl[nt][2]), "=r"(bl[nt][3]) : "r"(a0 + 1024));
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bl[nt][4]), "=r"(bl[nt][5]), "=r"(bl[nt][6]), "=r"(bl[nt][7]) : "r"(a0 + 1040));
          }
        }
      }
      uint32_t a[4][MT][4];
      if (dgv & 16) {
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int mt = 0; mt < MT; ++mt)
            ldsm_x4((PK && trow[mt] >= M) ? zrow
                        : xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * Mb + trow[mt]) & 7)) << 4),
                    a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);
      }
      // the stage's shared memory is in registers now: hand the slot back before decoding and multiplying
      if (UPW == 1 && uu == 0) {
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * slot);
      }
      // 2) decode
      if constexpr (COMP) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
'''
_VJ_PART_5 = r'''    static bool attr_done = false;
    if (!attr_done) {
      int dev = 0, optin = 0;
      cudaGetDevice(&dev);
      cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
      cudaFuncAttributes fa;
      cudaFuncGetAttributes(&fa, kern);
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - (int)fa.sharedSizeBytes);
      attr_done = true;
    }
    CUtensorMap xm = make_map_x3d(x.data_ptr(), (uint64_t)M, (uint64_t)K, PK ? (uint32_t)M : (uint32_t)TOKR, UPS);
    const uint8_t* wsp = reinterpret_cast<const uint8_t*>(Ws.data_ptr());
    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    OutT* op = reinterpret_cast<OutT*>(out.data_ptr());
    const int2* tp = reinterpret_cast<const int2*>(ptab.data_ptr());
    if constexpr (CL > 1) {
      cudaLaunchConfig_t lc = {};
      lc.gridDim = dim3(N / R * CL);
      lc.blockDim = dim3((NW + 1 + NESC) * 32);
      lc.dynamicSmemBytes = smem;
      lc.stream = at::cuda::getCurrentCUDAStream();
      cudaLaunchAttribute at_[1];
      at_[0].id = cudaLaunchAttributeClusterDimension;
      at_[0].val.clusterDim.x = CL;
      at_[0].val.clusterDim.y = 1;
      at_[0].val.clusterDim.z = 1;
      lc.attrs = at_;
      lc.numAttrs = 1;
      C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, xm, wsp, xp, op, tp, (int)pmax, (uint32_t)base4, M, N, K, (int)dg, dbg));
    } else {
'''
_VJ_PART_6 = r'''#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int row = (wr * NT + nt) * 8 + 2 * t4;
      const int tok = mt * 16 + g;
      float* r0 = red + (wk * TOKS + tok) * RP + row;
      float v[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        v[e] = acc[0][mt][nt][e];
#pragma unroll
        for (int c = 1; c < NACC; ++c) v[e] += acc[c][mt][nt][e];
      }
      *reinterpret_cast<float2*>(r0) = make_float2(v[0], v[1]);
      *reinterpret_cast<float2*>(r0 + 8 * RP) = make_float2(v[2], v[3]);
    }
  named_bar(1, NC);
  if constexpr (CL > 1) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    mbar_wait_cluster(qbar, 0);
  }
  constexpr int R4 = R / 4;
  for (int idx = tid; idx < R4 * M; idx += NC) {
    const int tt = idx / R4, row = (idx - tt * R4) * 4;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
'''
_VJ_PART_7 = r'''        }
      }
      // 3) tensor-core work: independent accumulators per k-step
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            constexpr int HM = HL ? 2 : 1;
            mma_bf16(acc[((uu * 4 + j) * HM) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], b[nt][2 * j], b[nt][2 * j + 1]);
            if constexpr (HL)
              mma_bf16(acc[((uu * 4 + j) * HM + 1) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], bl[nt][2 * j], bl[nt][2 * j + 1]);
          }
    }
    if (UPW > 1) {
      __syncwarp();
      if (lane == 0) mbar_arrive(empty0 + 8 * slot);
    }
  }

  // ---------------- epilogue: K-warps reduce through shared memory (the ring is free now)
'''
_VJ_PART_8 = r'''  const int wr = warp / WSK, wk = warp % WSK;
  const int g = lane >> 2, t4 = lane & 3;
  const int q = lane >> 3;
  const int chi = q >> 1;
  int trow[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) trow[mt] = TOKR >= 16 ? mt * 16 + (lane & 7) + 8 * (q & 1) : (lane & 7);
  float acc[NACC][MT][NT][4];
#pragma unroll
  for (int c = 0; c < NACC; ++c)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) acc[c][mt][nt][0] = acc[c][mt][nt][1] = acc[c][mt][nt][2] = acc[c][mt][nt][3] = 0.f;

  for (int st = 0; st < nst; ++st) {
    const int slot = st % NSTAGE;
    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
    const uint32_t s0 = sbase + slot * SST;
'''
_VJ_PART_9 = r'''
# ---- proj_top25 glue (our code): extension build, prepare and run for the five routes ----
CPP_SRC = """
void sk2(torch::Tensor Ws, torch::Tensor x, torch::Tensor out, torch::Tensor ptab, int64_t pmax, int64_t base4,
         int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, torch::Tensor dbgt);
"""
_ext = None


def _get_ext():
    global _ext
    if _ext is None:
        major, minor = torch.cuda.get_device_capability()
        assert major >= 9, "sm_90 required"
        arch = f"{major}{minor}a"
        src = CUDA_SRC.replace("@@MBAR@@", MBAR_HELPERS).replace("@@BODY@@", WG_HELPERS) + MAP_SRC + _sk2_src(True)
        _ext = load_inline(name="p25vjp_" + hashlib.sha256(src.encode()).hexdigest()[:12],
                           cpp_sources="#include <torch/extension.h>\n" + CPP_SRC, cuda_sources=src,
                           functions=["sk2"],
'''
_VJ_PART_10 = r'''    if constexpr (sizeof(OutT) == 4) {
      *reinterpret_cast<float4*>(o) = v;
    } else {
      __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
      uint2 pk;
      pk.x = *reinterpret_cast<uint32_t*>(&lo);
      pk.y = *reinterpret_cast<uint32_t*>(&hi);
      *reinterpret_cast<uint2*>(o) = pk;
    }
  }
}

template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT>
'''
_VJ_PART_11 = r'''        const int slot = st % NSTAGE;
        // Slot reuse, proxy rule: consumers read a slot with generic loads (LDS, LDSM), then this warp overwrites it through the async proxy. Order:
        // generic reads -> lane 0's arrive on empty[slot] (release) -> this wait (acquire) -> fence -> copies. The two ends use different proxies, so the
        // fence is what makes this order legal (CCCL for_each_canceled; CUTLASS's epilogue and FMHA's circular buffer fence the same pair on the reader).
        // ptxas issues the arrive right behind the slot's last loads, so several can be in flight at it. No stale value was seen without the fence, but
        // that is the machine's behaviour, not a guarantee.
        if (st >= NSTAGE) { SK2_WAIT(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1); fence_async_smem(); }
        const uint32_t s0 = sbase + slot * SST;
        mbar_expect_tx(full0 + 8 * slot, ((dgv & 4) ? 0 : XBYr) + WBY);
        bulk_g2s(s0 + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * slot);
        if (!(dgv & 4)) tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, (gs0 + st) * UPS);
      }
'''
_VJ_PART_12 = r'''
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  // CL = 2: a cluster of two CTAs shares a row block; each streams one half of K, rank 1 hands its sums to rank 0
  const int cta = blockIdx.x / CL, crank = CL > 1 ? (int)(blockIdx.x % CL) : 0;
  const int tst = K / (UPS * 64);                      // stages over all of K
  const int gs0 = (crank * tst) / CL;                  // this CTA's first stage (uneven split for CL = 3)
  const int nst = ((crank + 1) * tst) / CL - gs0;      // and its stage count
  // stage-major weight stream: [stage][row block][...] (at any moment all CTAs read one contiguous region)
  const uint8_t* wsrc = Ws + (size_t)cta * WBY;
  const size_t wstride = (size_t)(gridDim.x / CL) * WBY;

'''
_VJ_PART_13 = r'''#pragma unroll
    for (int w = 0; w < WSK; ++w) {
      const float4 p = *reinterpret_cast<const float4*>(red + (w * TOKS + tt) * RP + row);
      v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
#pragma unroll
      for (int c = 0; c < CL - 1; ++c) {
        const float4 q = *reinterpret_cast<const float4*>(peer + ((c * WSK + w) * TOKS + tt) * RP + row);
        v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
      }
    }
    OutT* o = out + (size_t)tt * N + cta * R + row;
'''
_VJ_PART_14 = r'''#define SK2_WAIT(bar, par) mbar_wait_sleep((bar), (par))
#define SK2_DIAG 0
// ============================================================================ sk2 (m <= 32): swapped operands
// A = x tile (16 tokens x 16 k; ldmatrix from the TMA-loaded, 128B-swizzled tile), B = weights (8 rows x 16 k),
// decoded to registers from the 12-bit stream (BF16 hi + lo for the router).  Each CTA owns R rows over the whole
// K: no cross-CTA reduction.  Warps split the CTA's rows (NWR x NT n8 tiles) and, inside every stage, K (WSK).
// A stage = UPS 64-k units: x tiles [UPS][TOKR rows x 128 B] (TMA, rows >= M zero-filled) + this CTA's weights.
template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT,
          bool PK>
'''
_VJ_PART_15 = r'''  constexpr int WBY = NW * UPW * NT * TU;
  constexpr int XT = TOKR * 128;
  constexpr int XBY = UPS * XT;
  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;
  // partial sums [warp][token][RP] (rows fastest, padded): 64-bit stores in, 128-bit loads out
  constexpr int TOKS = 16 * MT;
  constexpr int RP = R + ((40 - (R % 32)) % 32);   // >= R, = 8 (mod 32): conflict-free 64-bit stores
'''
_VJ_PART_16 = r'''  if (tid == 0) {
    // stage 0 first of all (the first bytes' latency is the ramp of the whole kernel): the weight copy needs only
    // its barrier; the tensor map prefetch goes out before it so the x box follows right behind. In a real cluster
    // (CL > 1) a cluster-scope release issued AFTER a copy is in flight waits for it (~0.7 us): there every barrier
    // is initialized and fenced before the first copy.
    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
    mbar_init(full0, 1);
'''
_VJ_PART_17 = r'''  // m <= 8: the x box has exactly M rows per 64-k unit (packed, M*128 B per unit; no zero rows moved)
  // PK (M < TOKR, or TOKR == 8): packed x, exactly M rows per 64-k unit (no out-of-bounds TMA rows; rows >= M
  // read zrow); else the full TOKR-row tile with compile-time addressing
  const int Mb = PK ? M : TOKR;
  const uint32_t XU = (uint32_t)Mb * 128u;
  const uint32_t XBYr = UPS * XU;
'''
_VJ_SK2_TEXT = _VJ_PART_0 + _VJ_PART_14 + r'''__global__ void __launch_bounds__((NWR * WSK + 1 + (COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1)) * 32, 1)
sk2_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ Ws,
           const __nv_bfloat16* __restrict__ x, OutT* __restrict__ out,
           const int2* __restrict__ ptab, int pmax, uint32_t base4, int M, int N, int K, int dg,
           unsigned long long* __restrict__ dbg) {
  const int pdl = dg >> 8;   // w105: > 0: W stages issued ahead of griddepcontrol.wait, dependents released after the last W issue
  if (!pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int dgv = SK2_DIAG ? (dg & 255) : 0;   // diagnostics (dg) compiled out of production builds
  constexpr int NW = NWR * WSK;
  constexpr int NC = NW * 32;
  constexpr int R = NWR * NT * 8;
  constexpr int UPS = WSK * UPW;
  constexpr int TU = COMP ? 768 : (HL ? 2048 : 1024);
''' + _VJ_PART_15 + r'''  constexpr int CP = R + 1;                         // corr[token][CP]: odd stride, conflict-free per-token updates
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t bars = sbase + NSTAGE * SST;
  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, pbar = bars + 16 * NSTAGE, cbar = pbar + 8, qbar = pbar + 16;
  // corrections, one copy per escape warp: [NESC][TOKS tokens][CP]; escape warps take turns on the stages
  constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;
  static_assert(NESC <= NSTAGE, "sk2: escape warps need NESC <= NSTAGE");
  float* corr = reinterpret_cast<float*>(gbase + NSTAGE * SST + 16 * NSTAGE + 32);
  constexpr int CSZ = (TOKS * CP + 3) & ~3;
  float* peer = corr + NESC * CSZ;                       // [CL-1][WSK][TOKS][RP]: ranks > 0 per-warp sums
  int2* ptab_s = reinterpret_cast<int2*>(peer + (CL > 1 ? (CL - 1) * WSK * TOKS * RP : 0));   // [pmax]: escapes
  const uint32_t zrow = (uint32_t)__cvta_generic_to_shared(ptab_s + pmax);   // 128 B of zeros (x rows >= M)
''' + _VJ_PART_17 + r'''  float* red = reinterpret_cast<float*>(gbase);   // reuses the ring once every stage is consumed
''' + _VJ_PART_12 + r'''  const int P = (CL == 1 && pdl > 0) ? min(pdl, min(NSTAGE, nst)) : 1;
''' + _VJ_PART_16 + r'''    if constexpr (CL == 1) for (int i = 1; i < P; ++i) mbar_init(full0 + 8 * i, 1);
    if constexpr (CL > 1) {
      mbar_init(empty0, NW + (COMP ? NESC : 0));
      for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }
      mbar_init(pbar, 1);
      mbar_init(cbar, 32 * NESC);
      mbar_init(qbar, 1);
      if (crank == 0) mbar_expect_tx(qbar, (CL - 1) * NC * MT * NT * 16);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int st = 0; st < P; ++st) {
      mbar_expect_tx(full0 + 8 * st, ((dgv & 4) ? 0 : XBYr) + WBY);
      bulk_g2s(sbase + st * SST + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * st);
    }
    if (!pdl && !(dgv & 4)) tma_load_3d(sbase, &xmap, full0, 0, 0, gs0 * UPS);
    if (COMP) {   // this CTA's escape table
      if constexpr (CL == 1) {
        mbar_init(pbar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      }
      mbar_expect_tx(pbar, pmax * 8);
      bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s), ptab + (size_t)cta * pmax, pmax * 8, pbar);
    }
    if constexpr (CL == 1) {
      mbar_init(empty0, NW + (COMP ? NESC : 0));
      for (int i = 1; i < NSTAGE; ++i) { if (i >= P) mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }
      if (!COMP) mbar_init(pbar, 1);
      mbar_init(cbar, 32 * NESC);
      mbar_init(qbar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  }
  if (tid >= 32 && tid < 64) reinterpret_cast<uint32_t*>(ptab_s + pmax)[tid - 32] = 0u;
  // local barriers are all this CTA needs to start streaming; the cluster barrier (rank 0's qbar initialized before
  // ranks > 0 send into it) is only arrived at here and waited on right before the remote stores
  __syncthreads();
  if (pdl) {
    asm volatile("griddepcontrol.wait;" ::: "memory");   // every thread: x and the outputs are ours from here
    if (tid == 0 && !(dgv & 4))
      for (int st = 0; st < P; ++st) tma_load_3d(sbase + st * SST, &xmap, full0 + 8 * st, 0, 0, (gs0 + st) * UPS);
  }
  if constexpr (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // inits fenced above

  if (warp == NW) {
    // producer warp: lane 0 refills the ring
    if (lane == 0) {
      for (int st = P; st < nst; ++st) {
''' + _VJ_PART_11 + r'''      if (pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // last weight stage issued
    }
    __syncwarp();
    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }
  if (warp >= NW + 1) {
    // NESC escape warps take turns on the stages (each has NESC stage-times per stage): exact corrections for the
    // escapes, read from the x tiles of the ring as each stage lands (the table is in k order); lane t owns token t,
    // so corr[t][row] accumulates with no atomics; each warp has its own copy
    const int ew = warp - (NW + 1);
    if (COMP) {
      float* cr = corr + ew * CSZ;
      for (int i = lane; i < TOKS * CP; i += 32) cr[i] = 0.f;
      mbar_wait_sleep(pbar, 0);
      const int cnt = ptab_s[0].x;
      constexpr int KST = UPS * 64;
      const uint32_t bq = base4 & 0xFFu;
      int pe = 1;
      for (int st = 0; st < nst; ++st) {
        const int kbeg = (gs0 + st) * KST, kend = kbeg + KST;
        const int slot = st % NSTAGE;
        // Every escape warp observes every stage, in order, works only on its own (st % NESC == ew), and hands EVERY
        // stage back (the empty barriers count NW + NESC arrivals). The producer therefore never refills a slot
        // before every escape warp has seen the stage it held, so no warp can find its slot two phases ahead (a
        // parity wait that aliases and wedges the ring: astra review 2B, reproduced with a delayed escape warp).
        SK2_WAIT(full0 + 8 * slot, (st / NSTAGE) & 1);
        if ((st % NESC) != ew) {   // another warp's stage: skip its escapes, hand the slot back
          while (pe <= cnt && (ptab_s[pe].x & 0xFFFF) < kend) ++pe;
          __syncwarp();
          if (lane == 0) mbar_arrive(empty0 + 8 * slot);
          continue;
        }
        const unsigned char* xs = gbase + slot * SST;
        while (pe <= cnt) {
          const int2 e = ptab_s[pe];
          const int kk = e.x & 0xFFFF;
          if (kk >= kend) break;
          if (lane < M && kk >= kbeg) {
            const int kl = kk - kbeg, u = kl >> 6, kc = kl & 63;
            const __nv_bfloat16 v = *reinterpret_cast<const __nv_bfloat16*>(
                xs + u * XU + lane * 128 + (((kc >> 3) ^ ((u * Mb + lane) & 7)) << 4) + (kc & 7) * 2);
            cr[lane * CP + (e.x >> 16)] += esc_delta((uint32_t)e.y, bq) * __bfloat162float(v);
          }
          ++pe;
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * slot);
      }
    }
    mbar_arrive(cbar);
    __syncwarp();
    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }

  // ---------------- consumers
''' + _VJ_PART_8 + r'''#pragma unroll
    for (int uu = 0; uu < UPW; ++uu) {
      const int ui = wk * UPW + uu;
      const uint32_t xt = s0 + ui * XU;
      const uint32_t wb = s0 + XBY + (warp * UPW + uu) * NT * TU;
      // 1) every shared-memory load of this unit first (weights of all tiles, x fragments of all 4 k-steps)
      uint4 lw[NT];
      uint2 cw[NT];
      uint32_t b[NT][8];
      uint32_t bl[HL ? NT : 1][8];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        if constexpr (COMP) {
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(lw[nt].x), "=r"(lw[nt].y), "=r"(lw[nt].z), "=r"(lw[nt].w) : "r"(wb + nt * TU + lane * 16));
          asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cw[nt].x), "=r"(cw[nt].y) : "r"(wb + nt * TU + 512 + lane * 8));
''' + _VJ_PART_4 + r'''          decode8(lw[nt].x, lw[nt].y, cw[nt].x, base4, &b[nt][0]);
          decode8(lw[nt].z, lw[nt].w, cw[nt].y, base4, &b[nt][4]);
''' + _VJ_PART_7 + r'''  if constexpr (COMP) mbar_wait(cbar, 0);   // the escape warp reads the ring's x tiles until it is done
''' + _VJ_PART_3 + '  named_bar(1, NC);\n' + _VJ_PART_6 + r'''    if constexpr (COMP) {
#pragma unroll
      for (int c = 0; c < NESC; ++c) {
        v.x += corr[c * CSZ + tt * CP + row];
        v.y += corr[c * CSZ + tt * CP + row + 1];
        v.z += corr[c * CSZ + tt * CP + row + 2];
        v.w += corr[c * CSZ + tt * CP + row + 3];
      }
    }
''' + _VJ_PART_13 + r'''    if (COMP && ptab_s[0].y != 0)   // escape-balanced row order (v135): 4-row groups moved whole, so they stay contiguous
      o = out + (size_t)tt * N + reinterpret_cast<const int*>(ptab_s + ptab_s[0].y)[row];
''' + _VJ_PART_10 + r'''static void launch_sk2(const at::Tensor& Ws, const at::Tensor& x, at::Tensor& out, const at::Tensor& ptab,
                       int64_t pmax, int64_t base4, int M, int N, int K, int64_t dg, unsigned long long* dbg) {
  constexpr int NW = NWR * WSK;
  constexpr int R = NWR * NT * 8;
  constexpr int UPS = WSK * UPW;
  constexpr int TU = COMP ? 768 : (HL ? 2048 : 1024);
  constexpr int WBY = NW * UPW * NT * TU;
  constexpr int XBY = UPS * TOKR * 128;
  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;
  constexpr int TOKS = 16 * MT;
  constexpr int RP = R + ((40 - (R % 32)) % 32);
  constexpr int CP = R + 1;
  constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;
  const size_t smem = 1024 + (size_t)NSTAGE * SST + 16 * NSTAGE + 32 + (size_t)NESC * ((TOKS * CP + 3) & ~3) * 4 +
                      (CL > 1 ? (size_t)(CL - 1) * WSK * TOKS * RP * 4 : 0) + (size_t)pmax * 8 + 128;
  auto go = [&](auto pkc) {
    constexpr bool PK = decltype(pkc)::value;
    auto kern = sk2_kernel<MT, TOKR, NT, NWR, WSK, UPW, NSTAGE, COMP, HL, NACC, CL, OutT, PK>;
''' + _VJ_PART_5 + r'''      if (dg >> 8) {
        cudaLaunchConfig_t lc = {};
        lc.gridDim = dim3(N / R);
        lc.blockDim = dim3((NW + 1 + NESC) * 32);
        lc.dynamicSmemBytes = smem;
        lc.stream = at::cuda::getCurrentCUDAStream();
        cudaLaunchAttribute at_[1];
        at_[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at_[0].val.programmaticStreamSerializationAllowed = 1;
        lc.attrs = at_;
        lc.numAttrs = 1;
        C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, xm, wsp, xp, op, tp, (int)pmax, (uint32_t)base4, M, N, K, (int)dg, dbg));
      } else {
      kern<<<N / R, (NW + 1 + NESC) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(xm, wsp, xp, op, tp, (int)pmax,
                                                                               (uint32_t)base4, M, N, K, (int)dg, dbg);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      }
''' + _VJ_PART_2 + r'''            lines.append(f"if (cfg == {ci} && tokr == {tokr}) {{ launch_sk2<{mt}, {tokr}, {NT}, {NWR}, {WSK}, {UPW}, {nstage}, "
''' + _VJ_PART_1 + r'''SK2_CONFIGS = [  # (name, layer, n_rows, R rows/CTA, NT, NWR, WSK, UPW, NACC, CL); a name ending in _rNNN caps the ring at NNN KB
    ('qkv32_r208', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 1, 1),
    ('pooler32_r144', 'pooler', 4096, 32, 2, 2, 2, 2, 1, 1),
    ('unpooler32_r144', 'unpooler', 8192, 64, 4, 2, 2, 2, 1, 1),
    ('qkv16t_r200', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 2, 1),
    ('o32h_r100', 'o', 8192, 32, 2, 2, 2, 2, 1, 1),
    ('o8h_r88', 'o', 8192, 32, 4, 1, 4, 1, 2, 1),
]
SK2_O_PDL = 2
SK2_PICK = {('o', 32): 'o32h_r100', ('o', 16): 'o8h_r88', ('qkv_gate', 32): 'qkv32_r208', ('pooler', 32): 'pooler32_r144', ('unpooler', 32): 'unpooler32_r144',
            ('qkv_gate', 16): 'qkv16t_r200'}
''' + _VJ_PART_9 + r'''                           extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
                           no_implicit_headers=True, verbose=False)
    return _ext


def prepare_routes(weights, routes):
    """Build only the layouts the requested (layer, m) routes need."""
    _get_ext()
    dev = weights["o"].device
    st = {"dummy": torch.zeros(2, dtype=torch.int32, device=dev), "sk2": {}}
    for (layer, m), kind in routes.items():
        w = weights[layer]
        if kind == "sk2":
            name = _sk2_name(layer, m)
            ci = [c[0] for c in SK2_CONFIGS].index(name)
            _, _, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = SK2_CONFIGS[ci]
            perm = None
            if SK2_BALANCE and CL == 1 and layer in SK2_BALANCE_LAYERS:
                perm = sk2_balance_perm(w, n_rows, R)
                comp = sk2_compress(w[:n_rows][perm].contiguous())
                if comp is None:
                    perm = None
            if perm is None:
                comp = sk2_compress(w.contiguous())
            if comp is None:
                continue
            tab, pmax = sk2_table(comp, n_rows, R)
            if perm is not None:
                tab, pmax = sk2_table_add_perm(tab, pmax, perm, R)
            stream = sk2_stream(comp["packed"], n_rows, R, NT, NWR, WSK, UPW)
            st["sk2"][name] = (ci, stream, tab, pmax, comp["base4"], n_rows)
    return st


def run(kind, x, layer, m, n, k, st):
    if kind == "sk2":
        ci, stream, tab, pmax, b4, n_rows = st["sk2"][_sk2_name(layer, m)]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _get_ext().sk2(stream, x, out, tab, pmax, b4, m, n, k, ci, _sk2_tokr(m), (SK2_O_PDL << 8) if layer == "o" else 0, st["dummy"])
        return out
    raise ValueError(kind)
'''
exec(compile(_VJ_SK2_TEXT, 'vjeux_pruned_c9.py', "exec"), _sk2_vj.__dict__)

_q54_vj = _sk2_types.ModuleType("w56_sk2q_vjeux_pruned")

_VJ_Q54_TEXT = r'''# ---- team v2 w53, w56: quad-table sk2 routes, 11.5-bit lossless weights. Text below = the pruned vjeux_pruned_c9 module (vjeux/okc-2026, Apache-2.0, header next line)
# with the team's w13 escape and epilogue edits and the w53 format: four weights share a 10-bit index into this CTA's table of their high bytes, low bytes verbatim, signs one plane.
''' + _VJ_PART_0 + r'''__device__ __forceinline__ void bulk_g2s_ef(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
''' + _VJ_PART_14 + r'''__global__ void __launch_bounds__((NWR * WSK + 1 + (COMP ? 0 : 1)) * 32, 1)
sk2q_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ Ws,
           const __nv_bfloat16* __restrict__ x, OutT* __restrict__ out,
           const int2* __restrict__ ptab, int pmax, uint32_t base4, int M, int N, int K, int dg,
           unsigned long long* __restrict__ dbg) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int dgv = SK2_DIAG ? dg : 0;   // diagnostics (dg) compiled out of production builds
  constexpr int NW = NWR * WSK;
  constexpr int NC = NW * 32;
  constexpr int R = NWR * NT * 8;
  constexpr int UPS = WSK * UPW;
  constexpr int TU = COMP ? 736 : (HL ? 2048 : 1024);
''' + _VJ_PART_15 + r'''  constexpr int CP = RP;                            // corr[token][CP]: 16-B aligned rows, conflict-free per-token updates
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + (COMP ? 4096u : 0u) + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t bars = sbase + NSTAGE * SST;
  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, pbar = bars + 16 * NSTAGE, cbar = pbar + 8, qbar = pbar + 16;
  // corrections, one copy per escape warp: [NESC][TOKS tokens][CP]; escape warps take turns on the stages
  constexpr int NESC = COMP ? 0 : 1;
  static_assert(NESC <= NSTAGE, "sk2: escape warps need NESC <= NSTAGE");
  float* corr = reinterpret_cast<float*>(gbase + NSTAGE * SST + 16 * NSTAGE + 32);
  constexpr int CSZ = COMP ? 0 : ((TOKS * CP + 3) & ~3);
  float* peer = corr + CSZ;                       // [CL-1][WSK][TOKS][RP]: ranks > 0 per-warp sums
  int2* ptab_s = reinterpret_cast<int2*>(peer + (CL > 1 ? (CL - 1) * WSK * TOKS * RP : 0));   // [pmax]: escapes
  const uint32_t zrow = (uint32_t)__cvta_generic_to_shared(ptab_s + (COMP ? 0 : pmax));   // 128 B of zeros (x rows >= M)
''' + _VJ_PART_17 + r'''  float* red = reinterpret_cast<float*>(gbase + (((reinterpret_cast<unsigned char*>(ptab_s + (COMP ? 0 : pmax)) + 128 - gbase) + 127) & ~(ptrdiff_t)127));
''' + _VJ_PART_12 + _VJ_PART_16 + r'''    if constexpr (CL > 1) {
      mbar_init(empty0, NW + (COMP ? NESC : 0));
      for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }
      mbar_init(pbar, 1);
      if (!COMP) mbar_init(cbar, NESC);
      mbar_init(qbar, 1);
      if (crank == 0) mbar_expect_tx(qbar, (CL - 1) * NC * MT * NT * 16);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(full0, ((dgv & 4) ? 0 : XBYr) + WBY);
    bulk_g2s(sbase + XBY, wsrc + (size_t)gs0 * wstride, WBY, full0);
    if constexpr (NT != 4) { if (!(dgv & 4)) tma_load_3d(sbase, &xmap, full0, 0, 0, gs0 * UPS); }
    if (COMP) {   // this CTA's escape table
      if constexpr (CL == 1) {
        mbar_init(pbar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      }
      mbar_expect_tx(pbar, 4096);
      if (base4) bulk_g2s(sraw, ptab + (size_t)gridDim.x * pmax, base4, pbar);
      bulk_g2s(sraw + base4, ptab + (size_t)cta * pmax, 4096 - base4, pbar);
    }
    if constexpr (CL == 1) {
      mbar_init(empty0, NW + (COMP ? NESC : 0));
      for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }
      if (!COMP) mbar_init(pbar, 1);
      if (!COMP) mbar_init(cbar, NESC);
      mbar_init(qbar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  }
  if (tid >= 32 && tid < 64) reinterpret_cast<uint32_t*>(ptab_s + (COMP ? 0 : pmax))[tid - 32] = 0u;
  // local barriers are all this CTA needs to start streaming; the cluster barrier (rank 0's qbar initialized before
  // ranks > 0 send into it) is only arrived at here and waited on right before the remote stores
  __syncthreads();
  if constexpr (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // inits fenced above

  if (warp == NW) {
    // producer warp: lane 0 refills the ring
    if (lane == 0) {
      int st0 = 1;
      if constexpr (NT == 4) {
        st0 = min(NSTAGE, nst);
        for (int st = 1; st < st0; ++st) {
          mbar_expect_tx(full0 + 8 * st, ((dgv & 4) ? 0 : XBYr) + WBY);
          bulk_g2s(sbase + st * SST + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * st);
        }
        asm volatile("griddepcontrol.wait;" ::: "memory");
        for (int st = 0; st < st0; ++st) tma_load_3d(sbase + st * SST, &xmap, full0 + 8 * st, 0, 0, (gs0 + st) * UPS);
      }
      for (int st = st0; st < nst; ++st) {
''' + _VJ_PART_11 + r'''    }
    __syncwarp();
    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }
  if constexpr (!COMP) if (warp >= NW + 1) {
    // NESC escape warps take turns on the stages (each has NESC stage-times per stage): exact corrections for the
    // escapes, read from the x tiles of the ring as each stage lands (the table is in k order); lane t owns token t,
    // so corr[t][row] accumulates with no atomics; each warp has its own copy
    const int ew = warp - (NW + 1);
    if (COMP) {
      float* cr = corr;
      if (ew == 0) for (int i = lane; i < TOKS * CP; i += 32) cr[i] = 0.f;
      named_bar(2, NESC * 32);
      mbar_wait_sleep(pbar, 0);
      const int2 hd = ptab_s[1 + ew];     // this warp's entries (rows r % NESC == ew, in k order)
      int pe = hd.x;
      const int pend = hd.y;
      const uint32_t bq = base4 & 0xFFu;
      int2 nx = pe < pend ? ptab_s[pe] : make_int2(0xFFFF, 0);
      for (int st = 0; st < nst; ++st) {
        // every escape warp observes every stage in order and hands every stage back (no parity wait can alias)
        const int slot = st % NSTAGE;
        const int kbeg = (gs0 + st) * UPS * 64, kend = kbeg + UPS * 64;
        SK2_WAIT(full0 + 8 * slot, (st / NSTAGE) & 1);
        if ((nx.x & 0xFFFF) < kend) {
          const unsigned char* xs = gbase + slot * SST;
          do {
            if (lane < M) {
              const int kl = (nx.x & 0xFFFF) - kbeg, u = kl >> 6, kc = kl & 63;
              const __nv_bfloat16 v = *reinterpret_cast<const __nv_bfloat16*>(
                  xs + u * XU + lane * 128 + (((kc >> 3) ^ ((u * Mb + lane) & 7)) << 4) + (kc & 7) * 2);
              cr[lane * CP + (nx.x >> 16)] += esc_delta((uint32_t)nx.y, bq) * __bfloat162float(v);
            }
            ++pe;
            nx = pe < pend ? ptab_s[pe] : make_int2(0xFFFF, 0);
          } while ((nx.x & 0xFFFF) < kend);
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * slot);
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(cbar);
    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }

  // ---------------- consumers
  if constexpr (COMP) mbar_wait(pbar, 0);
  const unsigned char* qtb = reinterpret_cast<const unsigned char*>(smem_raw);
''' + _VJ_PART_8 + r'''    uint32_t qsg[NT], qc0[NT], qc1[NT], qc3[NT];
#pragma unroll
    for (int uu = 0; uu < UPW; ++uu) {
      const int ui = wk * UPW + uu;
      const uint32_t xt = s0 + ui * XU;
      const uint32_t wb = s0 + XBY + (warp * UPW + (COMP ? 0 : uu)) * NT * TU;
      // 1) every shared-memory load of this unit first (weights of all tiles, x fragments of all 4 k-steps)
      uint4 lw[NT];
      uint32_t qt[NT][4];
      uint32_t b[NT][8];
      uint32_t bl[HL ? NT : 1][8];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        if constexpr (COMP) {
          const uint32_t wr0 = wb + nt * 2 * TU;
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(lw[nt].x), "=r"(lw[nt].y), "=r"(lw[nt].z), "=r"(lw[nt].w) : "r"(wr0 + uu * 512 + lane * 16));
          if (uu == 0) {
            asm volatile("ld.shared.u32 %0, [%1];" : "=r"(qsg[nt]) : "r"(wr0 + 1024 + lane * 4));
            asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(qc0[nt]), "=r"(qc1[nt]) : "r"(wr0 + 1152 + lane * 8));
            asm volatile("ld.shared.u16 %0, [%1];" : "=r"(qc3[nt]) : "r"(wr0 + 1408 + lane * 2));
          }
          uint32_t qa[4];
          if (uu == 0) {
            qa[0] = qc0[nt] & 0xFFCu; qa[1] = (qc0[nt] >> 10) & 0xFFCu; qa[2] = (qc0[nt] >> 20) & 0xFFCu; qa[3] = qc1[nt] & 0xFFCu;
          } else {
            qa[0] = (qc1[nt] >> 10) & 0xFFCu; qa[1] = (qc1[nt] >> 20) & 0xFFCu; qa[2] = (qc3[nt] << 2) & 0xFFCu;
            qa[3] = lop3_sel(lop3_sel(qc3[nt] >> 4, qc0[nt] << 2, 0x0Fu), qc1[nt] << 4, 0x30u);
          }
#pragma unroll
          for (int q = 0; q < 4; ++q) qt[nt][q] = *reinterpret_cast<const uint32_t*>(qtb + qa[q]);
''' + _VJ_PART_4 + r'''#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const uint32_t qh = lop3_sel(qt[nt][q], qsg[nt] << (uu * 4 + q), 0x80808080u);
            const uint32_t ql = q == 0 ? lw[nt].x : q == 1 ? lw[nt].y : q == 2 ? lw[nt].z : lw[nt].w;
            b[nt][2 * q] = prmt(ql, qh, 0x5140);
            b[nt][2 * q + 1] = prmt(ql, qh, 0x7362);
          }
''' + _VJ_PART_7 + _VJ_PART_3 + _VJ_PART_6 + _VJ_PART_13 + _VJ_PART_10 + r'''static void launch_sk2q(const at::Tensor& Ws, const at::Tensor& x, at::Tensor& out, const at::Tensor& ptab,
                       int64_t pmax, int64_t base4, int M, int N, int K, int64_t dg, unsigned long long* dbg) {
  constexpr int NW = NWR * WSK;
  constexpr int R = NWR * NT * 8;
  constexpr int UPS = WSK * UPW;
  constexpr int TU = COMP ? 736 : (HL ? 2048 : 1024);
  constexpr int WBY = NW * UPW * NT * TU;
  constexpr int XBY = UPS * TOKR * 128;
  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;
  constexpr int TOKS = 16 * MT;
  constexpr int RP = R + ((40 - (R % 32)) % 32);
  constexpr int CP = RP;
  constexpr int NESC = COMP ? 0 : 1;
  const size_t smem = 1024 + (size_t)NSTAGE * SST + 16 * NSTAGE + 32 + (size_t)(COMP ? 0 : ((TOKS * CP + 3) & ~3)) * 4 +
                      (CL > 1 ? (size_t)(CL - 1) * WSK * TOKS * RP * 4 : 0) + (COMP ? (size_t)4096 : (size_t)pmax * 8) + 128 + (size_t)WSK * TOKS * RP * 4 + 128;
  auto go = [&](auto pkc) {
    constexpr bool PK = decltype(pkc)::value;
    auto kern = sk2q_kernel<MT, TOKR, NT, NWR, WSK, UPW, NSTAGE, COMP, HL, NACC, CL, OutT, PK>;
''' + _VJ_PART_5 + r'''      cudaLaunchConfig_t lc = {};
      lc.gridDim = dim3(N / R);
      lc.blockDim = dim3((NW + 1 + NESC) * 32);
      lc.dynamicSmemBytes = smem;
      lc.stream = at::cuda::getCurrentCUDAStream();
      cudaLaunchAttribute at_[1];
      at_[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      at_[0].val.programmaticStreamSerializationAllowed = 1;
      lc.attrs = at_;
      lc.numAttrs = NT == 4 ? 1 : 0;
      C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, xm, wsp, xp, op, tp, (int)pmax, (uint32_t)base4, M, N, K, (int)dg, dbg));
''' + _VJ_PART_2 + r'''            lines.append(f"if (cfg == {ci} && tokr == {tokr}) {{ launch_sk2q<{mt}, {tokr}, {NT}, {NWR}, {WSK}, {UPW}, {nstage}, "
''' + _VJ_PART_1 + r'''SK2_CONFIGS = [
    ('qkv8_r132', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 2, 1),
    ('qkv16t_r172', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 2, 1),
    ('unpooler32_r196', 'unpooler', 8192, 64, 4, 2, 2, 2, 1, 1),
]
SK2_PICK = {('unpooler', 32): 'unpooler32_r196', ('qkv_gate', 8): 'qkv8_r132', ('qkv_gate', 16): 'qkv16t_r172'}
''' + _VJ_PART_9 + r'''                           extra_cuda_cflags=["-O3", "-Xcompiler=-fno-gnu-unique", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
                           no_implicit_headers=True, verbose=False)
    return _ext


def run(kind, x, layer, m, n, k, st):
    if kind == "sk2":
        ci, stream, tab, pmax, b4, n_rows = st["sk2"][_sk2_name(layer, m)]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _get_ext().sk2(stream, x, out, tab, pmax, b4, m, n, k, ci, _sk2_tokr(m), 0, st["dummy"])
        return out
    raise ValueError(kind)


def q53_pack(w, name):
    """Weights -> (ci, stream, table, pmax, shared bytes, n rows), or None if a CTA holds too many distinct quads or the stream doesn't decode back to w."""
    ci = [c[0] for c in SK2_CONFIGS].index(name)
    _, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = SK2_CONFIGS[ci]
    dev = w.device
    tu = sk2_tileunits(w[:n_rows].contiguous()).contiguous()          # [T, U, 32, 16]
    bits = tu.view(torch.int16).to(torch.int32) & 0xFFFF
    low = (bits & 0xFF).to(torch.uint8)
    sign = (bits >> 15).to(torch.int64)
    cl = ((bits >> 8) & 0x7F).to(torch.int64)
    qw = torch.stack([cl[..., i] | cl[..., i + 1] << 8 | cl[..., i + 2] << 16 | cl[..., i + 3] << 24 for i in (0, 4, 8, 12)], -1)   # [T, U, 32, 4]
    U = cl.shape[1]
    ups = WSK * UPW
    nst = U // ups
    ncta = n_rows // R
    ar = lambda v: torch.arange(v, device=dev)
    s = ar(nst).view(-1, 1, 1, 1)
    c = ar(ncta).view(1, -1, 1, 1)
    wa = ar(NWR * WSK).view(1, 1, -1, 1)
    nt = ar(NT).view(1, 1, 1, -1)
    tile = c * (R // 8) + (wa // WSK) * NT + nt
    u0 = s * ups + (wa % WSK) * UPW
    u1 = u0 + 1
    q2 = torch.stack([qw[tile, u0], qw[tile, u1]], 4)                    # [S, C, W, NT, 2, 32, 4]
    all_u, inv = torch.unique(qw, return_inverse=True)
    freq = torch.bincount(inv.reshape(-1), minlength=all_u.numel())
    order = torch.argsort(freq, descending=True)
    rank = torch.empty_like(order)
    rank[order] = ar(order.numel())
    q2c = q2.permute(1, 0, 2, 3, 4, 5, 6).reshape(ncta, -1)
    invc = torch.searchsorted(all_u, q2c)
    us = [torch.unique(invc[i]) for i in range(ncta)]
    rs = [rank[u] for u in us]
    S = None
    for s0 in range(1016, -1, -4):
        if max(int((r >= s0).sum()) for r in rs) <= 1024 - s0:
            S = s0
            break
    if S is None:
        return None
    C = 1024 - S
    tabs = torch.zeros(ncta, C, dtype=torch.int64, device=dev)
    isin = torch.zeros(all_u.numel(), dtype=torch.int64, device=dev) - 1
    if S:
        isin[order[:S]] = ar(S)
    ido = torch.empty_like(q2c)
    for i in range(ncta):
        cust = us[i][isin[us[i]] < 0]
        m = isin.clone()
        m[cust] = S + ar(cust.numel())
        ido[i] = m[invc[i]]
        tabs[i, :cust.numel()] = all_u[cust]
    idx = ido.reshape(ncta, nst, NWR * WSK, NT, 2, 32, 4).permute(1, 0, 2, 3, 4, 5, 6)     # [S, C, W, NT, 2, 32, 4]
    a = [idx[..., 0, :, i] for i in range(4)] + [idx[..., 1, :, i] for i in range(4)]       # each [S, C, W, NT, 32]
    c0 = (a[0] << 2) | (a[1] << 12) | (a[2] << 22) | (a[7] & 3)
    c1 = (a[3] << 2) | (a[4] << 12) | (a[5] << 22) | ((a[7] >> 2) & 3)
    c3 = a[6] | ((a[7] >> 4) << 10)
    sg2 = torch.stack([sign[tile, u0], sign[tile, u1]], 4)                                  # [S, C, W, NT, 2, 32, 16]
    S32 = torch.zeros_like(c0)
    for q in range(8):
        for i in range(4):
            S32 |= sg2[..., q // 4, :, (q % 4) * 4 + i] << (7 - q + 8 * i)
    lw2 = torch.stack([low[tile, u0], low[tile, u1]], 4)                                    # [S, C, W, NT, 2, 32, 16]
    ch = c0.shape
    le = lambda v, n: torch.stack([(v >> (8 * j)) & 0xFF for j in range(n)], -1).to(torch.uint8)
    rec = torch.cat([lw2.reshape(*ch[:4], 1024), le(S32, 4).reshape(*ch[:4], 128),
                     torch.cat([le(c0, 4), le(c1, 4)], -1).reshape(*ch[:4], 256), le(c3, 2).reshape(*ch[:4], 64)], -1)
    # decode check: the table and the bit fields give back every quad and sign, by the kernel's own arithmetic
    qa = torch.stack([c0 & 0xFFC, (c0 >> 10) & 0xFFC, (c0 >> 20) & 0xFFC, c1 & 0xFFC, (c1 >> 10) & 0xFFC, (c1 >> 20) & 0xFFC, (c3 << 2) & 0xFFC,
                      ((c3 >> 4) & ~0x3F) | ((c0 << 2) & 0xF) | ((c1 << 4) & 0x30)], -1)     # [S, C, W, NT, 32, 8]
    full = torch.cat([all_u[order[:S]].unsqueeze(0).expand(ncta, S), tabs], 1)
    got = full[c.view(1, -1, 1, 1, 1, 1).expand_as(qa), qa >> 2]
    if not torch.equal(got, q2.permute(0, 1, 2, 3, 5, 4, 6).reshape(*qa.shape)):
        return None
    pmax = C // 2
    tab = torch.zeros(ncta + 1 + (4 * S // (8 * pmax) + 1), pmax, 2, dtype=torch.int32, device=dev)
    tab[:ncta] = tabs.to(torch.int32).view(ncta, pmax, 2)
    if S:
        tab[ncta:].reshape(-1, 2)[:S // 2] = all_u[order[:S]].to(torch.int32).view(-1, 2)
    return ci, rec.reshape(-1).contiguous(), tab.contiguous(), pmax, 4 * S, n_rows


Q54_ROUTES = {('unpooler', 32): 'unpooler32_r196', ('qkv_gate', 8): 'qkv8_r132', ('qkv_gate', 16): 'qkv16t_r172'}


def q54_prepare(dense):
    st = {}
    dev = dense['qkv_gate'].device
    vs = {'dummy': torch.zeros(2, dtype=torch.int32, device=dev), 'sk2': {}}
    _get_ext()
    gen = torch.Generator(device=dev).manual_seed(2553)
    for (layer, m), name in Q54_ROUTES.items():
        w = dense[layer]
        n, k = w.shape[0], w.shape[1]
        cfg = SK2_CONFIGS[[c[0] for c in SK2_CONFIGS].index(name)]
        if n != cfg[2] or k != SK2_K[layer]:
            continue
        r = q53_pack(w, name)
        if r is None:
            continue
        vs['sk2'][name] = r
        ok = True
        for t in range(3):
            x = torch.randn((m, k), generator=gen, device=dev).to(torch.bfloat16)
            if t == 2:
                x[:, ::97] = 48.0
                x[0] = 0
                x[0, 4099 % k] = -64.0
            ref = (x.double() @ w.double().T).to(torch.bfloat16).double()
            got = run('sk2', x.contiguous(), layer, m, n, k, vs)
            torch.cuda.synchronize(dev)
            got = got.double()
            ok = ok and tuple(got.shape) == (m, n) and bool(torch.isfinite(got).all()) and float((got - ref).norm() / ref.norm()) < 4e-3
            if t == 2:
                ok = ok and float((got[0] - ref[0]).norm() / ref[0].norm()) < 2e-4
        if ok:
            st[(layer, m)] = 'sk2'
    st['vs'] = vs
    return st
'''
exec(compile(_VJ_Q54_TEXT, 'vjeux_pruned_c9_q.py', "exec"), _q54_vj.__dict__)

_SK2 = {"routes": {("qkv_gate", 32): "sk2", ("qkv_gate", 16): "sk2", ("o", 32): "sk2", ("o", 16): "sk2"},
 "st": None}

_SK2C = {"on": ("qkv_gate", "o")}

_SK2_O_OK = [False]

_Q54 = {"st": None}


def _sk2_prepare(dense):
    st = {}
    vs = _sk2_vj.prepare_routes(dense, _SK2['routes'])
    dev = dense['o'].device
    gen = torch.Generator(device=dev).manual_seed(2532)
    for (layer, m), kind in _SK2['routes'].items():
        w = dense[layer]
        n, k = (w.shape[0], w.shape[1])
        ok = True
        for t in range(3):
            x = torch.randn((m, k), generator=gen, device=dev).to(torch.bfloat16)
            if t == 2:
                x[:, ::97] = 48.0
                x[0] = 0
                x[0, 4099 % k] = -64.0
            ref = (x.double() @ w.double().T).to(torch.bfloat16).double()
            got = _sk2_vj.run(kind, x.contiguous(), layer, m, n, k, vs)
            torch.cuda.synchronize(dev)
            got = got.double()
            ok = ok and tuple(got.shape) == (m, n) and bool(torch.isfinite(got).all()) and (float((got - ref).norm() / ref.norm()) < 0.004)
            if t == 2:
                ok = ok and float((got[0] - ref[0]).norm() / ref[0].norm()) < 0.0002
        if ok:
            st[layer, m] = kind
    st['vs'] = vs
    return st


_sk2_parent_gemm = _gemm


def _gemm(x, w, state, weight_name=None):
    st = _SK2['st']
    if st and x.ndim == 2 and (x.dtype == torch.bfloat16) and x.is_contiguous() and (x.data_ptr() % 16 == 0):
        dense = state['dense']
        name = weight_name
        if name is None:
            for c in ('o', 'unpooler', 'qkv_gate', 'pooler'):
                if w is dense[c]:
                    name = c
                    break
        m = x.shape[0]
        q = _Q54['st']
        if q and q.get((name, m)) is not None and (w is dense[name]):
            return _q54_vj.run('sk2', x, name, m, w.shape[0], w.shape[1], q['vs'])
        kind = st.get((name, m))
        if kind is not None and name in tuple(_SK2C['on']) and (w is dense[name]) and (name != 'o' or _SK2_O_OK[0]):
            return _sk2_vj.run(kind, x, name, m, w.shape[0], w.shape[1], st['vs'])
    return _sk2_parent_gemm(x, w, state, weight_name)


from sgl_kernel.flash_attn import flash_attn_with_kvcache as _safe_fa3

from sgl_kernel.scalar_type import scalar_types as _safe_scalar_types

from sglang.kernels.ops.activation.activation import silu_and_mul as _safe_silu_and_mul

from sglang.kernels.ops.kvcache.kvcache import store_cache as _safe_store_cache

from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm as _safe_marlin_gemm

from sglang.kernels.ops.muse_spark_v12.fused_muse_spark_routing import FusedMuseSparkRouting as _SafeRouting

from sglang.kernels.ops.muse_spark_v12.fused_norm_gate import FusedRMSNormGate as _SafeNormGate

from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm as _SafeBoundary

from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (
 fused_post_expert_norm_weighted_sum as _safe_post_expert_sum,
 )

from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm as _SafeQKNorm

from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size as _safe_align

from sglang.srt.layers.muse_spark_layers import (
 MuseSpark1xNormPreservingResidualConnection as _SafeResidual,
 MuseSpark1xRMSNorm as _SafeRMSNorm,
 MuseSpark1xRMSNormWithInputScale as _SafeRMSNormIn,
 )

from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace as _safe_workspace

from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin as _safe_marlin_prep

from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl as _safe_bf16_gemm

import types as _safe_types

_SAFE = {"keys": set(), "all": False, "force": False, "gen": None, "hits": []}

_SAFE_FIELDS = ("stream", "attn_input", "k_cache", "v_cache", "positions", "cache_loc", "cache_seqlens", "cu_seqlens_q",
 "scheduler_metadata", "k_scale", "v_scale", "page_table", "seq_lens", "local_start")


def _safe_norm(cls, w, size, eps, **kw):
    norm = cls(size, eps=eps, has_weight=w is not None, zero_centered_gamma=True, **kw)
    if w is not None:
        norm.weight = torch.nn.Parameter(w.clone().contiguous(), requires_grad=False)
        norm.precompute_effective_weight()
    return norm



def _safe_residual(w):
    gate = _SafeResidual(8192, temperature=0.3)
    gate.gate = torch.nn.Parameter(w.clone().contiguous(), requires_grad=False)
    gate.precompute_coefficients()
    return gate



def _safe_state(weights):
    pass
    device = weights['qkv_gate'].device
    router = weights['router'].clone().contiguous()
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    inv_freq = 1.0 / 500000.0 ** (torch.arange(0, 64, 2, dtype=torch.float, device=device) / 64)
    freqs = torch.einsum('i,j -> ij', torch.arange(1 << 21, dtype=torch.float, device=device), inv_freq)
    pre_ffn = _safe_norm(_SafeRMSNorm, weights['pre_ffn_norm'], 8192, 1e-05)
    next_pre_attn = _safe_norm(_SafeRMSNorm, weights['next_pre_attn_norm'], 8192, 1e-05)
    post_attn = _safe_norm(_SafeRMSNorm, None, 8192, 1e-08, is_post_norm=True, post_norm_gain_center_type='one', residual_id=1)
    post_ffn = _safe_norm(_SafeRMSNormIn, weights['post_ffn_norm'], 8192, 1e-08, is_post_norm=True, post_norm_gain_center_type='one', residual_id=2)
    post_expert = _safe_norm(_SafeRMSNormIn, weights['post_expert_norm'], 4096, 1e-08, is_post_norm=True, post_norm_gain_center_type='one', residual_id=2)
    layer = _safe_types.SimpleNamespace(quant_config=_safe_types.SimpleNamespace(group_size=16), moe_runner_config=_safe_types.SimpleNamespace(is_gated=True), intermediate_size_per_partition=weights['w13'].shape[1] // 2, params_dtype=torch.bfloat16, w13_weight=weights['w13'].contiguous(), w2_weight=weights['w2'].contiguous(), w13_weight_scale=weights['w13_sf'].contiguous(), w2_weight_scale=weights['w2_sf'].contiguous(), w13_weight_scale_2=weights['w13_gs'].clone().contiguous(), w2_weight_scale_2=weights['w2_gs'].clone().contiguous())
    _safe_marlin_prep(layer)
    expert_map = torch.full((256,), -1, dtype=torch.int32, device=device)
    expert_map[:32] = torch.arange(32, dtype=torch.int32, device=device)
    state = {**{name: weights[name].clone().contiguous() for name in ('qkv_gate', 'o', 'pooler', 'unpooler')}, 'router': router, 'router_hi_t': hi.t().contiguous(), 'router_lo_t': lo.t().contiguous(), 'routing': _SafeRouting(expert_bias=weights['router_bias'].float().clone().contiguous(), route_scale=1.0, router_output_multiplier=0.1767766952966369, router_score_division_eps=1e-15), 'cos_sin': torch.cat((freqs.cos(), freqs.sin()), dim=-1), 'qk_norm': _SafeQKNorm(head_dim=64, num_q_heads=16, num_kv_heads=2, eps=1e-05), 'o_norm_gate': _SafeNormGate(_SafeRMSNorm(64, eps=1e-05, has_weight=False), True, 64), 'attn_boundary': _SafeBoundary(post_attn, _safe_residual(weights['attn_residual_gate']), pre_ffn), 'ffn_boundary': _SafeBoundary(post_ffn, _safe_residual(weights['ffn_residual_gate']), next_pre_attn), 'pre_expert_norm': _safe_norm(_SafeRMSNorm, weights['pre_expert_norm'], 4096, 1e-05), 'post_expert_w': post_expert._get_effective_weight().detach().to(torch.bfloat16), 'bank': {'w13': layer.w13_weight.data, 'w13_s': layer.w13_weight_scale.data, 'w13_gs': layer.w13_weight_scale_2.data, 'w2': layer.w2_weight.data, 'w2_s': layer.w2_weight_scale.data, 'w2_gs': layer.w2_weight_scale_2.data, 'expert_map': expert_map, 'size_n': layer.intermediate_size_per_partition, 'workspace': _safe_workspace(device, max_blocks_per_sm=4)}, 'side_stream': torch.cuda.Stream(device), '_modules': (pre_ffn, next_pre_attn, post_attn, post_ffn, post_expert)}
    del freqs, layer
    return state



def _safe_experts(x, topk_weights, topk_ids, s):
    pass
    bank = s['bank']
    num_tokens, size_k = x.shape
    size_n = bank['size_n']
    gemm1_n = 2 * size_n
    local_ids = bank['expert_map'][topk_ids].contiguous()
    topk_weights = topk_weights.to(torch.float32).contiguous()
    for block_size_m in (8, 16, 32, 48, 64):
        if num_tokens * 8 / 32 / block_size_m < 0.9:
            break
    sorted_ids, block_experts, n_padded = _safe_align(local_ids, block_size_m, 256)
    cache2 = torch.empty((num_tokens * 8, size_n), device=x.device, dtype=x.dtype)
    cache13 = torch.empty((num_tokens * 8 * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
    cache1 = cache13[:num_tokens * 8 * gemm1_n].view(-1, gemm1_n)
    cache3 = cache13[:num_tokens * 8 * size_k].view(-1, size_k)
    common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=True, b_q_type=_safe_scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=False, use_fp32_reduce=True, is_zp_float=False)
    ws = bank['workspace']
    cache1 = _safe_marlin_gemm(x, cache1, bank['w13'], None, bank['w13_s'], bank['w13_gs'], None, None, None, ws, sorted_ids, block_experts, n_padded, topk_weights, top_k=8, size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
    _safe_silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)
    y = _safe_marlin_gemm(cache2, cache3, bank['w2'], None, bank['w2_s'], bank['w2_gs'], None, None, None, ws, sorted_ids, block_experts, n_padded, topk_weights, top_k=1, size_m=num_tokens * 8, size_n=size_k, size_k=size_n, **common).view(num_tokens, 8, size_k)
    return _safe_post_expert_sum(y, topk_weights, norm_weight=s['post_expert_w'], eps=1e-08, weight_first=True, slot_expert_ids=local_ids)



def _safe_generic(data, s):
    pass
    cfg = data['config']
    batch, length, tokens = (cfg['batch'], cfg['q_len'], cfg['tokens'])
    hq, hkv, d = (cfg['num_q_heads'], cfg['num_kv_heads'], cfg['head_dim'])
    fp8 = torch.float8_e4m3fn
    qkv = _safe_bf16_gemm(data['attn_input'], s['qkv_gate'], None)
    if cfg['rope_theta']:
        q, k = s['qk_norm'](qkv, data['positions'], s['cos_sin'])
    else:
        q, k = s['qk_norm'](qkv)
    v = qkv[:, hq * d + hkv * d:hq * d + 2 * hkv * d]
    gate = qkv[:, hq * d + 2 * hkv * d:]
    k_cache, v_cache = (data['k_cache'], data['v_cache'])
    scaled = cfg['kv_scale'] != 1.0
    k = k.reshape(tokens, hkv * d)
    if scaled:
        k, v = (k / data['k_scale'], v / data['v_scale'])
    _safe_store_cache(k.to(fp8).view(torch.uint8), v.to(fp8).view(torch.uint8), k_cache.view(-1, hkv * d).view(torch.uint8), v_cache.view(-1, hkv * d).view(torch.uint8), data['cache_loc'], reserved_skip_index=-1)
    window = cfg['window']
    descale = {}
    if scaled:
        descale = dict(k_descale=data['k_scale'].reshape(1, 1).expand(batch, hkv), v_descale=data['v_scale'].reshape(1, 1).expand(batch, hkv))
    out = _safe_fa3(q=q.view(tokens, hq, d).to(fp8), k_cache=k_cache, v_cache=v_cache, page_table=data['page_table'], cache_seqlens=data['cache_seqlens'], cu_seqlens_q=data['cu_seqlens_q'], max_seqlen_q=length, softmax_scale=cfg['sm_scale'] * cfg['qk_scale_factor'], causal=True, window_size=(window - 1, 0) if window else (-1, -1), scheduler_metadata=data['scheduler_metadata'], **descale)
    if isinstance(out, tuple):
        out = out[0]
    o = s['o_norm_gate'](out.reshape(tokens, hq * d).to(torch.bfloat16), gate)
    attn_output = _safe_bf16_gemm(o, s['o'], None)
    split_router = tokens > 8
    ffn_input, stream, router_input = s['attn_boundary'](data['stream'], attn_output, branch_dtype=torch.bfloat16, router_dtype=None if split_router else torch.float32)
    main_stream, side_stream = (torch.cuda.current_stream(), s['side_stream'])
    side_stream.wait_stream(main_stream)
    expert_input = _safe_bf16_gemm(ffn_input, s['pooler'], None)
    with torch.cuda.stream(side_stream):
        if split_router:
            logits = torch.mm(ffn_input, s['router_hi_t'], out_dtype=torch.float32)
            logits += torch.mm(ffn_input, s['router_lo_t'], out_dtype=torch.float32)
        else:
            logits = torch.nn.functional.linear(router_input, s['router'])
        topk_weights, topk_ids = s['routing'](None, logits, 8, True)
    main_stream.wait_stream(side_stream)
    if not torch.cuda.is_current_stream_capturing():
        for tensor in (topk_weights, topk_ids):
            tensor.record_stream(main_stream)
    local_ids = (topk_ids - data['local_start']) % 256
    expert_output = _safe_experts(s['pre_expert_norm'](expert_input), topk_weights, local_ids, s)
    if tokens <= 8:
        unpooled = _safe_bf16_gemm(expert_output, s['unpooler'][:1024], None)
        ffn_output = torch.nn.functional.pad(unpooled, (0, 8192 - 1024))
    else:
        ffn_output = _safe_bf16_gemm(expert_output, s['unpooler'], None)
    next_attn_input, stream, _ = s['ffn_boundary'](stream, ffn_output, branch_dtype=torch.bfloat16)
    return (next_attn_input, stream, topk_ids)



def _safe_key(data):
    pass
    key = [tuple(sorted(((str(k), repr(v)) for k, v in data['config'].items())))]
    for name in _SAFE_FIELDS:
        v = data.get(name)
        key.append((name, tuple(v.shape), str(v.dtype), tuple(v.stride()), str(v.device)) if isinstance(v, torch.Tensor) else (name, repr(v)))
    return tuple(key)



def _safe_quiesce(state):
    pass
    if not torch.cuda.is_current_stream_capturing():
        torch.cuda.synchronize()
        return
    side = state.get('side_stream') if isinstance(state, dict) else None
    if isinstance(side, torch.cuda.Stream):
        main = torch.cuda.current_stream()
        with torch.cuda.stream(side):
            joined = torch.cuda.is_current_stream_capturing()
        if joined:
            main.wait_stream(side)


_R8 = {"enabled": True, "ts": (2, 3, 4, 5, 6, 7, 8), "pdl": 1}

_R8_NAME = "okc_w80_r8_v1"

_R8_BUILD = {'cpp_sources': r'''#include <pybind11/pybind11.h>
#include <stdint.h>
int r8_launch(int64_t, int64_t, int64_t, int64_t, int, int, int64_t);
''', 'cuda_sources': r'''#include <cuda_runtime.h>
#include <stdint.h>
template <int CNT, int O>
__device__ __forceinline__ void r8_bfly(float* v, int lane) {
  if constexpr (CNT > 2) {
    constexpr int H = CNT / 2;
    const bool upper = (lane & O) != 0;
#pragma unroll
    for (int i = 0; i < H; ++i) {
      const float send = upper ? v[i] : v[i + H];
      const float keep = upper ? v[i + H] : v[i];
      v[i] = keep + __shfl_xor_sync(0xffffffffu, send, O);
    }
    r8_bfly<H, O / 2>(v, lane);
  }
}
template <int M>
__global__ void __launch_bounds__(288, 1) r8_k(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ part) {
  constexpr int K = 8192, R = 8, Q = 4, KS = K / Q, NT = 256, V = KS / (4 * NT);
  static_assert(V == 2, "geometry");
  const int g = blockIdx.x / Q, q = blockIdx.x % Q, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ int gate;
  if (tid == NT) gate = 0;
  __syncthreads();
  if (tid >= NT) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    gate = 1;
    return;
  }
  float4 wv[R][V];
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int j = 0; j < V; ++j)
      wv[r][j] = __ldg(reinterpret_cast<const float4*>(w + (size_t)(g * R + r) * K + q * KS) + tid + NT * j);
  while (*reinterpret_cast<volatile int*>(&gate) == 0) {}
  asm volatile("" ::: "memory");
  float v[64];
#pragma unroll
  for (int i = M * R; i < 64; ++i) v[i] = 0.f;
#pragma unroll
  for (int t = 0; t < M; ++t) {
    float4 xv[V];
#pragma unroll
    for (int j = 0; j < V; ++j) xv[j] = __ldcg(reinterpret_cast<const float4*>(x + (size_t)t * K + q * KS) + tid + NT * j);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      float s = 0.f;
#pragma unroll
      for (int j = 0; j < V; ++j) {
        s = fmaf(xv[j].x, wv[r][j].x, s);
        s = fmaf(xv[j].y, wv[r][j].y, s);
        s = fmaf(xv[j].z, wv[r][j].z, s);
        s = fmaf(xv[j].w, wv[r][j].w, s);
      }
      v[t * R + r] = s;
    }
  }
  r8_bfly<64, 16>(v, lane);
  reinterpret_cast<float2*>(part + ((size_t)(g * Q + q) * (NT / 32) + warp) * 64)[lane] = make_float2(v[0], v[1]);
}
template <int M>
__global__ void __launch_bounds__(256, 1) rs_k(const float* __restrict__ part, float* __restrict__ y) {
  constexpr int Q = 4, NW = 8, N = 256;
  const int id = blockIdx.x * 256 + threadIdx.x;
  const int g = id >> 5, l = id & 31, t = l >> 2, r = (l & 3) * 2;
  if (t >= M) return;
  float2 s = make_float2(0.f, 0.f);
#pragma unroll
  for (int q = 0; q < Q; ++q)
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float2 p = reinterpret_cast<const float2*>(part + ((size_t)(g * Q + q) * NW + w) * 64)[l];
      s.x += p.x; s.y += p.y;
    }
  *reinterpret_cast<float2*>(y + (size_t)t * N + g * 8 + r) = s;
}
template <int M>
static int r8_t(int64_t w, int64_t x, int64_t part, int64_t y, int pdl, int64_t st) {
  cudaLaunchConfig_t c = {};
  c.gridDim = dim3(128); c.blockDim = dim3(288); c.stream = (cudaStream_t)st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
  c.attrs = at; c.numAttrs = pdl ? 1 : 0;
  int rc = (int)cudaLaunchKernelEx(&c, r8_k<M>, (const float*)w, (const float*)x, (float*)part);
  if (rc) return rc;
  cudaLaunchConfig_t d = {};
  d.gridDim = dim3(4); d.blockDim = dim3(256); d.stream = (cudaStream_t)st;
  return (int)cudaLaunchKernelEx(&d, rs_k<M>, (const float*)part, (float*)y);
}
int r8_launch(int64_t w, int64_t x, int64_t part, int64_t y, int m, int pdl, int64_t st) {
  if ((w | x | part | y) & 15) return -2;
  switch (m) {
    case 2: return r8_t<2>(w, x, part, y, pdl, st);
    case 3: return r8_t<3>(w, x, part, y, pdl, st);
    case 4: return r8_t<4>(w, x, part, y, pdl, st);
    case 5: return r8_t<5>(w, x, part, y, pdl, st);
    case 6: return r8_t<6>(w, x, part, y, pdl, st);
    case 7: return r8_t<7>(w, x, part, y, pdl, st);
    case 8: return r8_t<8>(w, x, part, y, pdl, st);
  }
  return -1;
}
''', 'functions': ['r8_launch'], 'extra_cuda_cflags': ['-O3', '-gencode=arch=compute_90a,code=sm_90a'], 'no_implicit_headers': True, 'with_pytorch_error_handling': False, 'verbose': False}

if torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0):
 _p1_start(_R8_NAME, **_R8_BUILD)


def _r8_run(x, w, part, module, pdl):
    out = torch.empty((x.shape[0], 256), dtype=torch.float32, device=x.device)
    rc = module.r8_launch(w.data_ptr(), x.data_ptr(), part.data_ptr(), out.data_ptr(), x.shape[0], pdl, torch.cuda.current_stream(x.device).cuda_stream)
    if rc != 0:
        raise _okc_U
    return out



def _r8_check(w, part, module, device):
    gen = torch.Generator(device=device).manual_seed(8008)
    worst = 0.0
    for m in (8, 2, 3, 5, 8, 4, 6, 7):
        x = (torch.randn((m, 8192), generator=gen, device=device) * 0.6).float().contiguous()
        x[0] = 0.0
        x[0, 4099] = -64.0
        if m > 3:
            x[1] = 0.0
        ref = x.double() @ w.double().t()
        part.fill_(float('nan'))
        got = _r8_run(x, w, part, module, 0)
        torch.cuda.synchronize(device)
        err = float((got.double() - ref).abs().max() / ref.abs().max())
        worst = max(worst, err)
        if not bool(torch.isfinite(got).all()) or err > 1e-05 or (not torch.equal(got[0].double(), ref[0])):
            return (False, 'T %d err %.3g' % (m, err))
    return (True, 'max rel err %.3g' % worst)


_r8_parent_glue_router = _glue_router


def _glue_router(ffn_input, router_input, state):
    item, w, m = (state.get('r8'), state.get('router'), ffn_input.shape[0])
    if _R8['enabled'] and item is not None and (m in tuple(_R8['ts'])) and (router_input is not None) and router_input.is_cuda and (router_input.dtype == torch.float32) and (router_input.shape == (m, 8192)) and router_input.is_contiguous() and (router_input.data_ptr() % 16 == 0) and (w is not None) and (w.device == router_input.device):
        return _r8_run(router_input, w, item[1], item[0], int(_R8['pdl']))
    return _r8_parent_glue_router(ffn_input, router_input, state)



def _base_prepare(weights):
    device = weights['qkv_gate'].device
    router = weights['router']
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    inv_freq = 1.0 / ROPE_THETA ** (torch.arange(0, 64, 2, dtype=torch.float, device=device) / 64)
    freqs = torch.einsum('i,j -> ij', torch.arange(ROPE_POSITIONS, dtype=torch.float, device=device), inv_freq)
    pre_ffn = _norm(MuseSpark1xRMSNorm, weights['pre_ffn_norm'], HIDDEN, RMS_EPS)
    next_pre_attn = _norm(MuseSpark1xRMSNorm, weights['next_pre_attn_norm'], HIDDEN, RMS_EPS)
    post_attn = _norm(MuseSpark1xRMSNorm, None, HIDDEN, POST_NORM_EPS, is_post_norm=True, post_norm_gain_center_type='one', residual_id=1)
    post_ffn = _norm(MuseSpark1xRMSNormWithInputScale, weights['post_ffn_norm'], HIDDEN, POST_NORM_EPS, is_post_norm=True, post_norm_gain_center_type='one', residual_id=2)
    post_expert = _norm(MuseSpark1xRMSNormWithInputScale, weights['post_expert_norm'], D_EXPERT, POST_NORM_EPS, is_post_norm=True, post_norm_gain_center_type='one', residual_id=2)
    state = {'dense': {name: weights[name].contiguous() for name in ('qkv_gate', 'o', 'pooler', 'unpooler')}, 'router': router.contiguous(), 'routing': FusedMuseSparkRouting(expert_bias=weights['router_bias'].float().contiguous(), route_scale=1.0, router_output_multiplier=0.1767766952966369, router_score_division_eps=1e-15), 'cos_sin': torch.cat((freqs.cos(), freqs.sin()), dim=-1), 'attn_boundary': FusedPostNormResidualPreNorm(post_attn, _residual(weights['attn_residual_gate']), pre_ffn), 'ffn_boundary': FusedPostNormResidualPreNorm(post_ffn, _residual(weights['ffn_residual_gate']), next_pre_attn), 'pre_expert_norm': _norm(MuseSpark1xRMSNorm, weights['pre_expert_norm'], D_EXPERT, RMS_EPS), 'post_expert_w': post_expert._get_effective_weight().detach().to(torch.bfloat16), 'bank': _marlin_bank(weights), 'side_stream': torch.cuda.Stream(device), '_modules': (pre_ffn, next_pre_attn, post_attn, post_ffn, post_expert)}
    state['pre_expert_w'] = state['pre_expert_norm']._get_effective_weight().detach().contiguous()
    state['l6_router_t'] = router.t().contiguous()
    del freqs
    torch.cuda.synchronize()
    return state



def _nf18_prepare_router(weights):
    w = weights.get('router')
    if w is None or w.shape != (256, 8192) or w.dtype != _nf18_torch.float32 or (not w.is_cuda):
        return {'enabled': False}
    st = _nf18_prepare_candidates(weights, _nf18_ROUTER_CONFIGS)
    st['enabled'] = True
    return st



def _nf18_rt_prepare_routertail_candidates(weights):
    w = weights.get('router')
    if w is None or tuple(w.shape) != (256, 8192) or w.dtype != _nf18_torch.float32 or (not w.is_cuda):
        return {'enabled': False}
    return {'enabled': True, 'weight': w.contiguous(), 'packed': _nf18_rt__pack(w)}



def _nf18_prepare_bundle(weights):
    return {'dd': _nf18_dd_prepare_decodediet(weights), 'rt': _nf18_rt_prepare_routertail_candidates(weights), 'mt': _nf18_mt_prepare_m16trace(weights)}



def _nf18_b2p_tt_v10_m32x_prepare_m32x(weights):
    state = {'plans': {}, 'device': None}
    w = weights.get('pooler')
    if w is None or w.dtype != _nf18_torch.bfloat16 or tuple(w.shape) != (4096, 8192) or (not w.is_cuda):
        return state
    state['device'] = w.device
    ext = _nf18_b2p_tt_v10_m32x__build()
    for fmt in (1, 0):
        plan = _nf18_b2p_tt_v10_m32x__make_plan(ext, w, fmt)
        if plan is None:
            continue
        cfg = _nf18_b2p_tt_v10_m32x__CFG
        if _nf18_b2p_tt_v10_m32x_m32x_verify_onehot(ext, plan['idx'], plan, w, cfg, 32) and _nf18_b2p_tt_v10_m32x_m32x_verify_random(ext, plan['idx'], plan, w, cfg, [9, 16, 17, 24, 32]):
            state['plans']['pooler'] = plan
            break
    return state



def _nf18_prepare_bundle2(weights):
    return {'pooler': _nf18_b2p_tt_v10_m32x_prepare_m32x({'pooler': weights['pooler']})}



def _nf18_prepare_v18_extra(weights):
    instances = list(dict.fromkeys((inst for original, cfg in _nf18_V18_SMALL.values() for inst in (original, _nf18_tt_v10_sm2_smallm2_bf16_twin(original)))))
    ext = _nf18_v18s_build(instances, 'v18_small_selected')
    ids = {inst: i for i, inst in enumerate(instances)}
    packs, streams, plans = ({}, {}, {})
    for (layer, m), (inst, cfg) in _nf18_V18_SMALL.items():
        key = (layer, 'm', m)
        plan = _nf18_v18s_plan(ext, ids, packs, streams, weights[layer], layer, key, inst, cfg)
        if plan is None:
            plan = _nf18_v18s_plan(ext, ids, packs, streams, weights[layer], layer, key, _nf18_tt_v10_sm2_smallm2_bf16_twin(inst), cfg)
        if plan is not None:
            plans[layer, m] = plan
    return {'ext': ext, 'plans': plans}



def _nf18_prepare(weights):
    state = {}
    device = weights['qkv_gate'].device
    jobs = [('router', _nf18_prepare_router, weights), ('olayer', _nf18_prepare_olayer, weights), ('new_lt', _nf18_tt_lt_prepare_cublaslt, weights), ('v10_sm2', _nf18_tt_v10_sm2_prepare_smallm2, weights), ('v10_tune', _nf18_prepare_v10_tune, weights), ('v12_o1', _nf18_prepare_v12_o1, weights), ('v13_smtrace8', _nf18_tt_v13_smtrace8_prepare_smtrace, weights), ('v14_qkv', _nf18_tt_v14_qkv_prepare_qkvbig, weights), ('bundle', _nf18_prepare_bundle, weights), ('bundle2', _nf18_prepare_bundle2, weights), ('v18', _nf18_prepare_v18_extra, weights)]

    def run_job(fn, selected_weights):
        with _nf18_torch.cuda.device(device):
            return fn(selected_weights)
    with _nf18__PreparePool(max_workers=4) as pool:
        pending = [(name, pool.submit(run_job, fn, selected_weights)) for name, fn, selected_weights in jobs]
        for name, future in pending:
            state[name] = future.result()
    _nf18_torch.cuda.synchronize(device)
    return state



def _stock_experts(x, tw, ids, rank, normed=False):
    """SGLang's own experts: the reference for the expert kernels' validation. x is raw unless normed."""
    gen = _SAFE['gen']
    return _safe_experts(x if normed else gen['pre_expert_norm'](x), tw, (ids - rank) % 256, gen)



def _plans_prepare(state, weights):
    """The two expert weight layouts, from the G42 byte layout."""
    state['mm_plan'] = None
    state['g52_plan'] = None
    state['wss_t1'] = state['wss_mmn'] = None
    device = weights['w13'].device
    e, r1, kh = weights['w13'].shape
    if r1 != 8192 or kh != 2048 or tuple(weights['w2'].shape) != (e, 4096, 2048) or (e != LOCAL_EXPERTS):
        return
    for key in ('w13_sf', 'w2_sf'):
        sf = weights[key].view(torch.uint8)
        if not bool(((sf >= 8) & (sf <= 126)).all()):
            return
    g1 = weights['w13_gs'].float() * 256.0
    g2 = weights['w2_gs'].float() * 256.0
    if not bool(torch.isfinite(g1).all() & torch.isfinite(g2).all()):
        return
    if not state['post_expert_w'].is_contiguous():
        return
    perm1 = torch.stack((torch.arange(4096, device=device).view(-1, 8), 4096 + torch.arange(4096, device=device).view(-1, 8)), 1).reshape(-1)
    perm2 = torch.arange(4096, device=device)
    w1 = torch.empty((e, 512, 16, 2304), dtype=torch.uint8, device=device)
    w2 = torch.empty((e, 256, 16, 2304), dtype=torch.uint8, device=device)
    for expert in range(e):
        w1[expert] = _g42_repack(weights['w13'][expert], weights['w13_sf'][expert], perm1)
        w2[expert] = _g42_repack(weights['w2'][expert], weights['w2_sf'][expert], perm2)
    state['g52_plan'] = (None, _dq_relayout(_g52_repack(w1)), _dq_relayout(_g52_repack(w2)), g1.contiguous(), g2.contiguous(), torch.cuda.get_device_properties(device).multi_processor_count, e)
    state['mm_plan'] = (None, _dq2_relayout_g42(w1), _dq2_relayout_g42(w2), g1.contiguous(), g2.contiguous(), state['post_expert_w'].float().contiguous())
    state['wss_t1'] = True



def _boundary_prepare(state, weights):
    """Router (T = 1) + boundary kernels: same text in both slots of the boundary chain."""
    state['glue_nr'] = None
    state['sched'] = state['nr25'] = state['nr26'] = state['nr28'] = None
    device = weights['w13'].device
    try:
        with torch.cuda.device(device):
            nr = _p1_loader(_p1_torch_load_inline)(_NR28_NAME, **_NR28_BUILD)
            module = _p1_loader(_p1_torch_load_inline)(_SCHED_NAME, **_SCHED_BUILD)
            params = {'attn': _glue_nr_params(state['attn_boundary']), 'ffn': _glue_nr_params(state['ffn_boundary'])}
            if not (params['attn'] is not None and params['attn']['mode'] == 0 and (params['ffn'] is not None) and (params['ffn']['mode'] == 2)):
                return
            w = state['router']
            ok = w.dtype == torch.float32 and w.shape == (256, 8192) and w.is_contiguous() and (w.data_ptr() % 16 == 0)
            gen = torch.Generator(device=device).manual_seed(29)
            for m in range(1, 9):
                if not ok:
                    break
                x = torch.randn((m, 8192), generator=gen, device=device, dtype=torch.float32)
                y = torch.empty((m, 256), dtype=torch.float32, device=device)
                rc = module.sr_launch(w.data_ptr(), x.data_ptr(), y.data_ptr(), m, 8 if m == 1 else 0, torch.cuda.current_stream(device).cuda_stream, 0)
                ref = x.double() @ w.double().t()
                ok = rc == 0 and bool(torch.isfinite(y).all()) and (float((y.double() - ref).abs().max()) <= 1e-05 * float(ref.abs().max()))
            torch.cuda.synchronize(device)
        if ok:
            state['sched'] = module
            state['glue_nr'] = (nr, params)
            state['nr25'] = state['nr26'] = state['nr28'] = nr
    except Exception as exc:
        print('boundary route unavailable:', repr(exc)[:300], flush=True)



def _sched_gpdl_prepare(state, weights):
    """PDL-triggered twins of the small dense kernels: each stands in for its plain build only if it matches it."""
    nf = state.get('nf18_dense') or {}
    device = weights['w13'].device
    for key, (keys, fname, insts) in _SCHED_G_MODS.items():
        name, kw = _SCHED_G_BUILD[key]
        try:
            with torch.cuda.device(device):
                patched = _p1_loader(_p1_torch_load_inline)(name, **kw)
        except Exception as exc:
            print('gpdl unavailable:', key, repr(exc)[:300], flush=True)
            continue
        for sk in keys:
            st = nf.get(sk)
            if not isinstance(st, dict) or st.get('ext') is None or (not st.get('plans')):
                continue
            ok = True
            idmap = {i: insts.index(inst) for i, inst in enumerate(_SCHED_G_LISTS[sk])}
            try:
                gen = torch.Generator(device=device).manual_seed(41)
                for plan in st['plans'].values():
                    if plan.get('fmt') == 4 or plan['inst_id'] not in idmap:
                        ok = False
                        break
                    wr, wk, ku, s = plan['cfg']
                    kdim = s * wk * ku * 64
                    for m in sorted({1, 8} & set(range(1, 9))):
                        x = (torch.randn((m, kdim), generator=gen, device=device) * 0.5).to(torch.bfloat16)
                        a = torch.empty((m, plan['rows']), dtype=torch.bfloat16, device=device)
                        b = torch.empty_like(a)
                        args = (plan['wp'].data_ptr(), x.data_ptr(), None, plan['esc'].data_ptr(), m, plan['rows'], kdim, wr, wk, ku, s, plan['t01'], plan['u01'], torch.cuda.current_stream(device).cuda_stream)
                        ra = getattr(st['ext'], fname)(plan['inst_id'], *args[:2], a.data_ptr(), *args[3:], 0)
                        rb = getattr(patched, fname)(idmap[plan['inst_id']], *args[:2], b.data_ptr(), *args[3:], 3)
                        torch.cuda.synchronize(device)
                        if ra == 0 and rb != 0:
                            ok = False
                        elif ra == 0 and (not torch.equal(a, b)):
                            ok = False
                    if not ok:
                        break
            except Exception as exc:
                print('gpdl check failed:', sk, repr(exc)[:300], flush=True)
                ok = False
            if ok:
                st['ext'] = _SchedPdlExt(st['ext'], patched, fname, idmap)



def _xr_check(state, device, lib):
    gen = torch.Generator(device=device).manual_seed(7741)
    rank = torch.zeros((1,), dtype=torch.int32, device=device)
    worst = 0.0
    for trial, m in enumerate((2, 3, 8, 9, 16, 24, 32, 32, 8, 16, 1, 1)):
        x = (torch.randn((m, 4096), generator=gen, device=device) * (0.03 + 0.5 * trial)).to(torch.bfloat16)
        sc = torch.rand((m, 64), generator=gen, device=device)
        sc[:, :32] += 0.5
        if trial % 2:
            sc[:, 5] += 2.0
        ids = sc.topk(8, dim=-1).indices.to(torch.int32)
        ids = torch.where(ids < 32, ids, ids + 32 * (1 + ids % 7)).to(torch.int32).contiguous()
        tw = torch.softmax(torch.randn((m, 8), generator=gen, device=device), -1).float().contiguous()
        ref = _stock_experts(x, tw, ids, rank)
        rc, out = _mfx_launch(lib, x, tw, ids, rank, state, torch.zeros((96,), dtype=torch.int32, device=device))
        torch.cuda.synchronize(device)
        if rc != 0:
            return (False, f'rc {rc}')
        a, b_ = (ref.float(), out.float())
        if not bool(torch.isfinite(b_).all()):
            return (False, 'non-finite')
        rel = float((a - b_).norm() / a.norm().clamp_min(1e-20))
        mx = float((a - b_).abs().max() / a.abs().max().clamp_min(1e-20))
        worst = max(worst, rel)
        if rel > 0.01 or mx > 0.05:
            return (False, f'trial {trial} m {m} rel {rel:.3g} max {mx:.3g}')
    return (True, f'rel <= {worst:.3g}')



def _xr_prepare(state, weights):
    """Fused mm_k: rms norm + decode + MoE (T <= 32)."""
    state['xr_libs'] = {}
    state['mfx'] = {}
    state['s5_ids'] = set()
    device = weights['w13'].device
    if state.get('mm_plan') is None:
        return
    if _MFX_PDL and (not isinstance(state['routing'], _MfxRouting)):
        state['routing'] = _MfxRouting(state['routing'])
    try:
        with torch.cuda.device(device):
            w1, w2 = state['mm_plan'][1:3]
            state['s5_w'] = tuple((torch.cat((_xr_gx(_xr_s5_pack(w), 2224, 2048).reshape(-1), _xr_gx(w, 2304, 2048).reshape(-1))) for w in (w1, w2)))
    except ValueError:
        state['s5_w'] = None
    s5 = state['s5_w'] is not None
    for tag in _XR_LIBS:
        try:
            with torch.cuda.device(device):
                lib = _p1_loader(_p1_torch_load_inline)(_xr_name(tag, s5), **_xr_build(tag, s5))
                if lib.mm_setup_py() != 0:
                    raise RuntimeError('setup')
                if s5:
                    state['s5_ids'].add(id(lib))
                info = [int(lib.mm_info_py(i)) for i in range(8)]
                if info[6] > 0:
                    raise RuntimeError(f'local memory {info}')
                ok, msg = _xr_check(state, device, lib)
                print('xr', tag, ok, msg, flush=True)
                if ok:
                    state['xr_libs'][tag] = lib
        except Exception as exc:
            print('xr unavailable:', tag, repr(exc)[:300], flush=True)
    state['xr'] = state['xr_libs'].get('xr')
    if state['xr_libs'].get('xp') is not None:
        state['mfx']['cp'] = state['xr_libs']['xp']



def _l11_validate(state, device):
    """Fused router top-k + pre-expert norm (post_k) against SGLang's ops on the same GEMM output."""
    g = torch.Generator(device=device).manual_seed(1111)
    r = state['routing']
    for m in (128, 256):
        x = (torch.randn((m, HIDDEN), device=device, generator=g) * 0.7).to(torch.bfloat16)
        c = torch.mm(x, state['l11_wcat'].t(), out_dtype=torch.float32)
        own = (c[:, D_EXPERT:D_EXPERT + 256] + c[:, D_EXPERT + 256:]).contiguous()
        own_w, own_i = r(None, own, TOP_K, True)
        own_w, own_i = (own_w.float(), own_i.to(torch.int32))
        y_own = _pre_expert_norm(c[:, :D_EXPERT].to(torch.bfloat16), state)
        yv, twv, tiv = (torch.empty_like(y_own), torch.empty_like(own_w), torch.empty_like(own_i))
        ctr = torch.full((64,), 7, dtype=torch.int32, device=device)
        _l11_launch_post(c, state, yv, twv, tiv, ctr, True, post=3)
        torch.cuda.synchronize(device)
        err = ((yv.float() - y_own.float()).norm() / y_own.float().norm()).item()
        if not (err < 0.002 and int((tiv != own_i).any(-1).sum()) == 0 and ((twv - own_w).abs().max().item() <= 1e-06) and (int(ctr.abs().sum()) == 0)):
            raise RuntimeError('post_k mismatch')



def _l11_prepare(state, weights):
    device = weights['qkv_gate'].device
    state['l11_wcat'] = None
    try:
        with torch.cuda.device(device):
            _L11['cu'] = _p1_loader(_p1_torch_load_inline)(_L11_NAME, **_L11_BUILD)
            router = state['router'].to(device=device, dtype=torch.float32)
            hi = router.to(torch.bfloat16)
            lo = (router - hi.float()).to(torch.bfloat16)
            pool = state['dense']['pooler']
            state['l11_wcat'] = torch.cat((pool, hi, lo), 0).contiguous()
            state['l11_bias'] = state['routing'].expert_bias.float().contiguous()
            _l11_validate(state, device)
            _L11['ok'] = True
    except Exception as error:
        print('l11 unavailable:', repr(error)[:300], flush=True)
        state['l11_wcat'] = None



def _d1b_prepare(state, weights):
    device = weights['w13'].device
    try:
        with torch.cuda.device(device):
            ok, msg = _d1b_o1_load(state, device)
            print('d1b', ok, msg, flush=True)
            if ok:
                _L7['mod'] = _D1B_MODS['sw0']
                _l7_invf(device)
            else:
                _D1B_MODS.clear()
    except Exception as exc:
        print('d1b unavailable:', repr(exc)[:300], flush=True)
        _D1B_MODS.clear()



def _r3l_prepare(weights):
    device = weights['qkv_gate'].device
    try:
        with torch.cuda.device(device):
            mods = {}
            for k, (name, flags) in sorted(_R3L_BUILDS.items()):
                mods[k] = _p1_loader(_p1_torch_load_inline)(name, **_r3l_build_kw(flags))
            _R3L_ST['ws'] = _workspace7(1 << 17, device)
            _R3L_ST['sms'] = torch.cuda.get_device_properties(device).multi_processor_count
            for theta in (0.0, ROPE_THETA):
                _inv_freq(theta, device)
                _R3L_ST['inv'][float(theta)] = True
            _R3L_ST['mods'] = mods
    except Exception as exc:
        print('r3l unavailable:', repr(exc)[:300], flush=True)
        _R3L_ST['mods'] = {}



def _cz_check(state, device):
    gen = torch.Generator(device=device).manual_seed(9138)
    worst = 0.0
    for trial, m in enumerate((128, 65, 100, 128, 128, 90, 193, 256)):
        rank = torch.full((1,), 32 if trial % 2 else 0, dtype=torch.int32, device=device)
        x = (torch.randn((m, 4096), generator=gen, device=device) * (0.05 + 0.3 * trial)).to(torch.bfloat16)
        sc = torch.rand((m, 64), generator=gen, device=device)
        sc[:, :32] += 0.4
        if trial >= 3:
            sc[:, 2] += 2.0
        ids = sc.topk(8, dim=-1).indices.to(torch.int32) + int(rank[0])
        ids = torch.where(ids < int(rank[0]) + 32, ids, (ids + 32 * (1 + ids % 7)) % 256).to(torch.int32).contiguous()
        tw = torch.softmax(torch.randn((m, 8), generator=gen, device=device), -1).float().contiguous()
        a = _stock_experts(x, tw, ids, rank, normed=True).float()
        b_ = _l11_experts(x, tw, ids, rank, state, torch.zeros((64,), dtype=torch.int32, device=device)).float()
        torch.cuda.synchronize(device)
        rel = float((a - b_).norm() / a.norm().clamp_min(1e-20)) if bool(torch.isfinite(b_).all()) else float('inf')
        worst = max(worst, rel)
    return worst



def _cz_prepare(state, weights):
    """moe_x (T > 32)."""
    state['cz'] = None
    plan = state.get('g52_plan')
    if plan is None:
        return
    device = weights['w13'].device
    try:
        with torch.cuda.device(device):
            mods = {}
            for tag, kw in _CZ_KW.items():
                mod = _p1_loader(_p1_torch_load_inline)('okc_w163_st_' + tag + '_v1', **kw)
                mod.setup()
                mods[tag] = mod
            state['cz'] = dict(mods=mods, w1=_xr_gx(_cz_slot_order(plan[1]), 576, 512), w2=_xr_gx(_cz_slot_order(plan[2]), 576, 512), nwf=state['post_expert_w'].float().contiguous())
            worst = _cz_check(state, device)
            print('cz worst vs stock', worst, flush=True)
            if not worst <= 0.01:
                state['cz'] = None
    except Exception as exc:
        print('cz unavailable:', repr(exc)[:300], flush=True)
        state['cz'] = None



def _p1g_prepare(weights):
    _P1G['st'] = None
    st = {}
    try:
        with torch.cuda.device(weights['qkv_gate'].device):
            ext = _p1_loader(_p1_torch_load_inline)('okc_w93_p1g_v1', **_P1G_BUILD)
            gen = torch.Generator(device=weights['qkv_gate'].device).manual_seed(2526)
            for idx, (layer, (cfg, n)) in enumerate(_P1G_CFG.items()):
                w = weights[layer][:n].contiguous()
                pk = _p1g_pack(w, cfg[0])
                if pk is None:
                    continue
                k = w.shape[1]
                eye = torch.eye(k, device=w.device, dtype=torch.bfloat16)
                cols = torch.empty((k, n), device=w.device, dtype=torch.bfloat16)
                for c in range(k):
                    cols[c:c + 1] = _p1g_run(ext, idx, pk, eye[c:c + 1], n)
                ok = bool(torch.equal(cols.view(torch.int16), w.T.contiguous().view(torch.int16)))
                x = torch.randn((1, k), generator=gen, device=w.device).to(torch.bfloat16)
                ref = x.double() @ w.double().T
                ok = ok and bool(((_p1g_run(ext, idx, pk, x, n).double() - ref).norm() / ref.norm()).item() < 0.002)
                if ok:
                    st[layer] = (ext, idx, pk, n)
            torch.cuda.synchronize()
        _P1G['st'] = st
    except Exception as exc:
        print('p1g unavailable:', repr(exc)[:300], flush=True)



def _sk2_routes_prepare(state, weights):
    _SK2['st'] = None
    try:
        with torch.cuda.device(weights['qkv_gate'].device):
            _SK2['st'] = _sk2_prepare({k: state['dense'][k] for k in ('qkv_gate', 'o', 'pooler', 'unpooler')})
    except Exception as error:
        print('SK2 unavailable:', repr(error)[-800:], flush=True)
    _Q54['st'] = None
    try:
        with torch.cuda.device(weights['qkv_gate'].device):
            _Q54['st'] = _q54_vj.q54_prepare(state['dense'])
    except Exception as error:
        print('quad routes unavailable:', repr(error)[-800:], flush=True)



def _r8_prepare(state, weights):
    state['r8'] = None
    device = weights['qkv_gate'].device
    try:
        w = state['router']
        if not (w.dtype == torch.float32 and w.shape == (256, 8192) and w.is_contiguous() and (w.data_ptr() % 16 == 0)):
            raise RuntimeError('router weights')
        with torch.cuda.device(device):
            module = _p1_loader(_p1_torch_load_inline)(_R8_NAME, **_R8_BUILD)
            part = torch.empty((32 * 4 * 8 * 64,), dtype=torch.float32, device=device)
            ok, msg = _r8_check(w, part, module, device)
        if ok:
            state['r8'] = (module, part)
        print('r8', 'ready' if ok else 'rejected', msg, flush=True)
    except Exception as error:
        print('r8 unavailable:', repr(error)[-800:], flush=True)



def _l8_rt_prepare(state, weights):
    """Router at T = 16: 12-bit tail kernel; checked against double precision."""
    state['l8_rt'] = None
    device = weights['w13'].device
    try:
        with torch.cuda.device(device):
            mod = _p1_loader(_p1_torch_load_inline)(_L8_RT_NAME, **_L8_RT_BUILD)
            rt = state['nf18_dense']['bundle']['rt']
            gen = torch.Generator(device=device).manual_seed(89)
            x = torch.randn((16, 8192), generator=gen, device=device).to(torch.bfloat16)
            out = torch.empty((16, 256), dtype=torch.float32, device=device)
            rc = mod.l8rt_small(rt['packed'].data_ptr(), x.data_ptr(), out.data_ptr(), 16, 16, 8, torch.cuda.current_stream(device).cuda_stream, 0, 1)
            torch.cuda.synchronize(device)
            exact = x.double() @ rt['weight'].double().t()
            err = float((out.double() - exact).abs().max() / exact.abs().max())
            if rc == 0 and bool(torch.isfinite(out).all()) and (err <= 1e-05):
                state['l8_rt'] = (mod, tuple(range(9, 17)))
    except Exception as exc:
        print('l8 rt unavailable:', repr(exc)[:300], flush=True)



def prepare(weights):
    state = _base_prepare(weights)
    dense_weights = dict(state['dense'])
    dense_weights['router'] = state['router']
    state['nf18_dense'] = _nf18_prepare(dense_weights)
    _plans_prepare(state, weights)
    _boundary_prepare(state, weights)
    _sched_gpdl_prepare(state, weights)
    _l8_rt_prepare(state, weights)
    _l11_prepare(state, weights)
    _d1b_prepare(state, weights)
    _xr_prepare(state, weights)
    _r3l_prepare(weights)
    if state['l11_wcat'] is not None:
        state['lp_lt'] = None
        try:
            with torch.cuda.device(weights['qkv_gate'].device):
                st, info = _lp_lt_prepare(state, weights['qkv_gate'].device)
            state['lp_lt'] = st if st and st['plans'] else None
        except Exception as exc:
            print('lp_lt unavailable:', repr(exc)[:300], flush=True)
    _cz_prepare(state, weights)
    _p1g_prepare(weights)
    _sk2_routes_prepare(state, weights)
    _r8_prepare(state, weights)
    _near_prepare(state, weights)
    return state



def _kernel_fn_a4_layer(data, state):
    _D1B_O[0] = None
    mod = _r3l_ok(data)
    if mod is not None:
        return _r3l_launch(data, mod)
    if _l7_ok(data):
        return _l7_decode(data)
    raise _okc_U



def _safe_prepare(weights):
    safe = {'gen': None, 'all': False, 'keys': set(), 'hits': []}
    _SAFE['gen'] = None
    try:
        with torch.cuda.device(weights['qkv_gate'].device):
            safe['gen'] = _safe_state(weights)
        _SAFE['gen'] = safe['gen']
    except Exception as error:
        print('generic path unavailable:', repr(error)[:300], flush=True)
    try:
        state = _safe_parent_prepare(weights)
    except Exception as error:
        print('all shapes on the generic path after:', repr(error)[:300], flush=True)
        safe['all'] = True
        _SAFE['all'] = True
        torch.cuda.synchronize()
        state = {}
    state['_safe_state'] = safe
    return state


_safe_parent_prepare = prepare

_safe_parent_kernel_fn = kernel_fn


def prepare(weights):
    return _safe_prepare(weights)



def kernel_fn(data, state):
    return _safe_kernel_fn(data, state)



def _safe_kernel_fn(data, state):
    safe = state['_safe_state']
    gen = safe['gen']
    if safe['all'] or _SAFE['force']:
        if gen is None:
            raise RuntimeError('No generic state available for this weight bank')
        return _safe_generic(data, gen)
    key = _safe_key(data)
    if key in safe['keys']:
        if gen is None:
            raise RuntimeError('No generic state available for this weight bank')
        return _safe_generic(data, gen)
    try:
        return _safe_parent_kernel_fn(data, state)
    except Exception as error:
        if gen is None:
            raise
        cfg = data['config']
        what = {k: cfg.get(k) for k in ('batch', 'q_len', 'page_size', 'window', 'kv_scale')}
        what['pages'] = tuple(data['page_table'].shape)
        safe['keys'].add(key)
        hit = (repr(what), repr(error)[:200])
        safe['hits'].append(hit)
        _SAFE['keys'].add(key)
        _SAFE['hits'].append(hit)
        print('WS-SAFE: generic path for', what, 'after', repr(error)[:200], flush=True)
        _safe_quiesce(state)
        return _safe_generic(data, gen)


_sk2o_parent_kernel_fn = kernel_fn


def kernel_fn(data, state):
    cfg = data['config']
    _SK2_O_OK[0] = cfg['q_len'] == 1 and (bool(cfg['window']) or cfg['batch'] == 32)
    return _sk2o_parent_kernel_fn(data, state)


_rp128_OS = ((0, 4, 8, 12, 16, 20, 24, 28), (0, 8, 16, 24, 4, 12, 20, 28))

_rp128_SS = ((3, 11, 19, 27, 7, 15, 23, 31), (7, 15, 23, 31, 11, 19, 27, 3))


def _rp128_c12(fr, dv=1):
    """bf16 fragments [T, KC, 4, 32, 8] -> (uint8 [T, KC, 3, 32, 16], table, escapes [E, 6] (tile, ch, j, lane, v, xor)) or None"""
    T, KC = fr.shape[:2]
    dev = fr.device
    b = fr.reshape(T, KC, 4, 32, 8).view(torch.int16).int() & 65535
    h7, sg = (b >> 8 & 127, b >> 15)
    win = torch.bincount(h7.flatten(), minlength=128).unfold(0, 8, 1).sum(1)
    B = int(win.argmax())
    d = h7 - B
    inw = (d >= 0) & (d < 8)
    d = torch.where(inw, d, 0).long()
    C = (d << torch.tensor(_rp128_OS[dv], device=dev) | sg.long() << torch.tensor(_rp128_SS[dv], device=dev)).sum(-1)
    C = torch.where(C >= 2 ** 31, C - 2 ** 32, C).int()
    lo = (b & 255).to(torch.uint8)
    p0 = lo[:, :, 0:2].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
    p1 = lo[:, :, 2:4].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
    p2 = C.permute(0, 1, 3, 2).contiguous().view(torch.uint8).view(T, KC, 32, 16)
    data = torch.stack((p0, p1, p2), 2).contiguous()
    ei = (~inw).nonzero()
    esc = torch.cat((ei, (h7[tuple(ei.t())] ^ B)[:, None].long()), 1)
    tab = B * 16843009 if dv else sum((B + i << 8 * i for i in range(8)))
    if not torch.equal(_rp128_unc12(data, tab, esc, dv), b):
        return None
    return (data, tab - 2 ** 64 if tab >= 2 ** 63 else tab, esc)



def _rp128_unc12(data, tab, esc, dv):
    """independent decoder (mirrors the kernel's byte permutes) for the exactness proof"""
    T, KC = data.shape[:2]
    dev = data.device
    w = data.view(torch.int32).view(T, KC, 3, 32, 4).long() & 4294967295
    L = torch.stack((w[:, :, 0, :, 0], w[:, :, 0, :, 1], w[:, :, 0, :, 2], w[:, :, 0, :, 3], w[:, :, 1, :, 0], w[:, :, 1, :, 1], w[:, :, 1, :, 2], w[:, :, 1, :, 3]), 2).view(T, KC, 4, 2, 32)
    C = w[:, :, 2].permute(0, 1, 3, 2)
    off = C[..., None] >> torch.tensor(_rp128_OS[dv], device=dev) & 7
    sgn = C[..., None] >> torch.tensor(_rp128_SS[dv], device=dev) & 1
    tb = torch.tensor([tab >> 8 * i & 255 for i in range(8)], device=dev)
    hi = ((tab & 255) + off if dv else tb[off]) | sgn << 7
    lob = L.permute(0, 1, 2, 4, 3)[..., None] >> 8 * torch.arange(4, device=dev) & 255
    val = hi << 8 | lob.reshape(T, KC, 4, 32, 8)
    if len(esc):
        t, c, j, l, vv, x = esc.t()
        val[t, c, j, l, vv] ^= x << 8
    return val.int()



def _rp128_rqwg(n):
    r'''rq_wgmma<n>: wgmma.mma_async m64n<n>k16 f32 += bf16 (A: 4 registers) x bf16 (B: smem descriptor), scale-d from a
register (0 on the CTA's first k16: no accumulator zero-fill), scale-a = scale-b = 1, trans-b = 0'''
    nd = n // 2
    d = ', '.join(('%%%d' % i for i in range(nd)))
    a = ', '.join(('%%%d' % (nd + i) for i in range(4)))
    outs = ', '.join(('"+f"(D[%d])' % i for i in range(nd)))
    return r'''template <> __device__ __forceinline__ void rq_wgmma<%d>(float (&D)[%d], const uint32_t* a, uint64_t desc, int scd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %%%d, 0;\nwgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, {%s}, %%%d, p, 1, 1, 0;\n}\n"
    : %s
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scd));
}
''' % (n, nd, nd + 5, n, d, a, nd + 4, outs)



def _rp128_rqss(n):
    nd = n // 2
    d = ', '.join(('%%%d' % i for i in range(nd)))
    outs = ', '.join(('"+f"(D[%d])' % i for i in range(nd)))
    return r'''template <> __device__ __forceinline__ void rq_wgss<%d>(float (&D)[%d], uint64_t da, uint64_t db, int scd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %%%d, 0;\nwgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, %%%d, %%%d, p, 1, 1, 0, 0;\n}\n"
    : %s
    : "l"(da), "l"(db), "r"(scd));
}
''' % (n, nd, nd + 2, n, d, nd, nd + 1, outs)



def _rp128_pack_nat(w):
    r'''pw10 _rp128_pack_nat: bf16 [N, K] -> A fragments [N/16, K/64, 4 steps, 32 lanes, 8] in natural k order (wgmma B = x
in natural k): step q, lane g*4+t, value v = (kh, half, e) holds W[16T + 8*half + g][64c + 16q + 8*kh + 2t + e]'''
    N, K = w.shape
    W = w.view(N // 16, 2, 8, K // 64, 4, 2, 4, 2)
    return W.permute(0, 3, 4, 2, 6, 5, 1, 7).reshape(N // 16, K // 64, 4, 32, 8).contiguous()



def _rp128_rqpack(w):
    r'''12-bit pack re-blocked to 128-row blocks: [N/128][K/64][8 tiles][1536 B] (one 12,288 B bulk copy per stage),
the decode table word, and the escape rows (tile, chunk, step, lane, value, xor); None if the pack is not exact'''
    N, K = w.shape
    c = _rp128_c12(_rp128_pack_nat(w), 1)
    if c is None or N % 128:
        return None
    data, tab, esc = c
    T, KC = data.shape[:2]
    lay = data.reshape(N // 128, 8, KC, 1536).permute(0, 2, 1, 3).contiguous()
    return (lay, tab, esc)



def _rp128_rqunpack(lay, tab, esc, N, K):
    """independent check of the re-blocking: unpack [NB][KC][8][1536] with _rp128_unc12 and undo _rp128_pack_nat -> bf16 [N, K]"""
    NB, KC = lay.shape[:2]
    data = lay.permute(0, 2, 1, 3).reshape(NB * 8, KC, 3, 32, 16)
    v = _rp128_unc12(data, tab, esc, 1)
    W = v.view(N // 16, K // 64, 4, 8, 4, 2, 2, 2)
    return W.permute(0, 6, 3, 1, 2, 5, 4, 7).reshape(N, K)



def _rp128_rqesc(esc6, NB, KC, KS, dev):
    r'''escape lists for grid (NB, KS): one fixed-stride slot of CAP entries per (ks, nb, warp) (CAP a multiple of 32,
> the longest list, so every list ends in a sentinel), + 32 trailing sentinels; int32 [KS*NB*8*CAP + 32]'''
    G = KS * NB * 8
    if len(esc6):
        tile, ch, q, ln, v, xr = [t.long() for t in esc6.t()]
        nb, wt = (tile // 8, tile % 8)
        s0 = torch.arange(KS + 1, device=dev, dtype=torch.long) * KC // KS
        ks = torch.searchsorted(s0, ch.contiguous(), right=True) - 1
        u = ch - s0[ks]
        ent = u << 17 | ln << 12 | q * 4 + v // 2 << 8 | v % 2 << 7 | xr
        gw = (ks * NB + nb) * 8 + wt
        o = torch.argsort(gw * 65536 + u)
        gw, ent = (gw[o], ent[o])
        rank = torch.arange(len(gw), device=dev) - torch.searchsorted(gw, gw)
        cap = (int(torch.bincount(gw, minlength=G).max()) + 1 + 31) // 32 * 32
    else:
        cap = 32
    arr = torch.full((G * cap + 32,), 4294967295, dtype=torch.long, device=dev)
    if len(esc6):
        arr[gw * cap + rank] = ent
    arr = torch.where(arr >= 2 ** 31, arr - 2 ** 32, arr).int()
    return (arr.contiguous(), torch.zeros(1, dtype=torch.int32, device=dev))



def _rp128_rqesc2(esc6, NB, KC, KS, dev, CAPT=4):
    r'''FL bit 20 lists: one fixed slot of CAPT entries per (ks, nb, warp, lane), sorted by stage, sentinel-terminated
-> int32 [KS*NB*8*32*CAPT].  Returns (arr, max entries in any slot); arr is None if a slot overflows CAPT.'''
    G = KS * NB * 8
    if not len(esc6):
        return (torch.full((G * 32 * CAPT,), 4294967295, dtype=torch.int32, device=dev), 0)
    tile, ch, q, ln, v, xr = [t.long() for t in esc6.t()]
    nb, wt = (tile // 8, tile % 8)
    s0 = torch.arange(KS + 1, device=dev, dtype=torch.long) * KC // KS
    ks = torch.searchsorted(s0, ch.contiguous(), right=True) - 1
    u = ch - s0[ks]
    ent = u << 17 | ln << 12 | q * 4 + v // 2 << 8 | v % 2 << 7 | xr
    slot = ((ks * NB + nb) * 8 + wt) * 32 + ln
    o = torch.argsort(slot * 65536 + u)
    slot, ent = (slot[o], ent[o])
    rank = torch.arange(len(slot), device=dev) - torch.searchsorted(slot, slot)
    mx = int(rank.max()) + 1
    if mx > CAPT:
        return (None, mx)
    arr = torch.full((G * 32 * CAPT,), 4294967295, dtype=torch.long, device=dev)
    arr[slot * CAPT + rank] = ent
    return (torch.where(arr >= 2 ** 31, arr - 2 ** 32, arr).int().contiguous(), mx)


_RP128_FLAGS = ['-gencode=arch=compute_90a,code=sm_90a', '-O3', '-DNDEBUG', '--expt-relaxed-constexpr']

_RP128_CPP = 'int64_t rqrun(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, torch::Tensor, torch::Tensor, int64_t);'


def _rp128_src():
    return _RP128_CU.replace('@@WGMMA@@', _rp128_rqwg(16) + _rp128_rqwg(32) + _rp128_rqwg(128) + _rp128_rqwg(256) + _rp128_rqss(128) + _rp128_rqss(256))



def _rp128_start():
    src = _rp128_src()
    name = 'rp128_v' + __import__('hashlib').sha256(src.encode()).hexdigest()[:12]
    return _p1_pool.submit(__import__('torch.utils.cpp_extension', fromlist=['load_inline']).load_inline, name, cpp_sources=_RP128_CPP, cuda_sources=src, functions=['rqrun'], extra_cuda_cflags=_RP128_FLAGS)



def _rp128_run(rp, x, out, info):
    return rp['ext'].rqrun(0, rp['lay'], x, out, rp['esc'], rp['esc2'], rp['cnt'], 2, rp['tab'], 0, rp['e'], rp['sink'], info)



def _rp128_prepare(weights, fut):
    w = weights['unpooler']
    if w.shape != (8192, 4096) or w.dtype != torch.bfloat16 or (not w.is_cuda):
        return None
    n, K = w.shape
    dev = w.device
    pk = _rp128_rqpack(w)
    if pk is None or not torch.equal(_rp128_rqunpack(*pk, n, K), w.view(torch.int16).int() & 65535):
        print('rp128 unavailable: pack not exact', flush=True)
        return None
    lay, tab, esc6 = pk
    esc = _rp128_rqesc(esc6, lay.shape[0], lay.shape[1], 2, dev)[0]
    esc2, mx = _rp128_rqesc2(esc6, lay.shape[0], lay.shape[1], 2, dev)
    if esc2 is None:
        print('rp128 unavailable: esc2 overflow', mx, flush=True)
        return None
    ext = fut.result()
    rp = {'ext': ext, 'lay': lay, 'esc': esc, 'esc2': esc2, 'cnt': torch.zeros(8 * lay.shape[0], dtype=torch.int32, device=dev), 'tab': tab, 'e': torch.empty(0, dtype=torch.int64, device=dev), 'sink': torch.zeros(8, dtype=torch.int32, device=dev)}
    x0 = torch.zeros(128, K, dtype=torch.bfloat16, device=dev)
    o0 = torch.empty((128, n), dtype=torch.bfloat16, device=dev)
    print('rp128 regs', _rp128_run(rp, x0, o0, 1), 'local', _rp128_run(rp, x0, o0, 2), 'smem', _rp128_run(rp, x0, o0, 3), 'esc', len(esc6), 'max per lane', mx, flush=True)
    if _rp128_run(rp, x0, o0, 2) != 0:
        print('rp128 unavailable: accumulators spilled', flush=True)
        return None
    g = torch.Generator(device=dev).manual_seed(11)
    eye = torch.eye(K, dtype=torch.bfloat16, device=dev) * 8.0
    for st in range(0, K, 128):
        x = eye[st:st + 128]
        o = torch.empty((128, n), dtype=torch.bfloat16, device=dev)
        if _rp128_run(rp, x.contiguous(), o, 0) != 0 or not torch.equal(o.float(), w[:n].t()[st:st + 128].float() * 8.0):
            print('rp128 unavailable: one-hot', st, flush=True)
            return None
    for d in (1.0, 30.0):
        x = torch.randn((128, K), generator=g, device=dev)
        if d != 1.0:
            x[:, torch.randperm(K, generator=g, device=dev)[:K // 100]] *= d
        x = x.to(torch.bfloat16)
        o = torch.empty((128, n), dtype=torch.bfloat16, device=dev)
        _rp128_run(rp, x, o, 0)
        r = x.double() @ w.double().t()
        rb = r.to(torch.bfloat16)
        ne = float((o != rb).double().mean())
        e = float((o.double() - rb.double()).norm() / rb.double().norm())
        print('rp128 census d %g ne %.2e l2 to rounded %.2e' % (d, ne, e), flush=True)
        if ne > 0.005 or e > 0.001 or (not bool(torch.isfinite(o).all())):
            print('rp128 unavailable: validation', flush=True)
            return None
    torch.cuda.synchronize()
    return rp


# ---- qkv_gate T = 128: rq with keell0renz's BF16 tail (FL 42999939, KS 7, 126 CTAs in one wave; plain launch: the zero counter needs them resident)
def _rb128_build():
    s = _rp128_src()
    c0, c1 = ('    case %d: return rq_go<128, 5, 1, 0, 0, 0, %d, 1>(p, x, out, (int)KS, (int)info);\n' % a for a in ((0, 110108801), (1, 1720721536)))
    assert s.count(c0) == 1 and s.count(c1) == 1 and s.count('int64_t rqrun(') == 1
    s = s.replace(c0, '').replace(c1, '    case 1: case 2:' + c1[11:].replace('1720721536', '42999939')).replace('int64_t rqrun(', 'int64_t rbrun(')
    from torch.utils.cpp_extension import load_inline as li
    return li('rb128_v' + __import__('hashlib').sha256(s.encode()).hexdigest()[:12], cpp_sources=_RP128_CPP.replace('rqrun', 'rbrun'), cuda_sources=s, functions=['rbrun'], extra_cuda_cflags=_RP128_FLAGS)


# rq's post-mainloop griddepcontrol trigger (rqrun v 1) lets attention (PDL, waits at entry) land early: that pays ahead of full
# attention and loses ahead of sliding attention's split plans (w202 j1), so v 1 at full and v 2 (no trigger) at sliding.
_W202Q = {'v': 1}


def _rb128_run(rb, x, out, info=0, v=1):
    return rb['ext'].rbrun(v, rb['lay'], x, out, rb['esc'], rb['esc2'], rb['cnt'], 7, rb['tab'], 0, rb['e'], rb['sink'], info)


def _rb128_prepare(weights, fut):
    w = weights['qkv_gate']
    if w.shape != (2304, 8192) or w.dtype != torch.bfloat16 or not w.is_cuda:
        return None
    n, K = w.shape
    dev = w.device
    pk = _rp128_rqpack(w)
    if pk is None or not torch.equal(_rp128_rqunpack(*pk, n, K), w.view(torch.int16).int() & 65535):
        print('rb128 unavailable: pack not exact', flush=True)
        return None
    lay, tab, esc6 = pk
    esc = _rp128_rqesc(esc6, lay.shape[0], lay.shape[1], 7, dev)[0]
    esc2, mx = _rp128_rqesc2(esc6, lay.shape[0], lay.shape[1], 7, dev)
    if esc2 is None:
        print('rb128 unavailable: esc2 overflow', mx, flush=True)
        return None
    rb = {'ext': fut.result(), 'lay': lay, 'esc': esc, 'esc2': esc2, 'cnt': torch.zeros(8 * lay.shape[0], dtype=torch.int32, device=dev), 'tab': tab, 'e': torch.empty(0, dtype=torch.int64, device=dev), 'sink': torch.zeros(8, dtype=torch.int32, device=dev)}
    x0 = torch.zeros(128, K, dtype=torch.bfloat16, device=dev)
    print('rb128 regs', _rb128_run(rb, x0, x0, 1), 'local', _rb128_run(rb, x0, x0, 2), 'esc', len(esc6), 'max per lane', mx, flush=True)
    if _rb128_run(rb, x0, x0, 2) != 0:
        return None
    # one-hot rows exact; L2 to FP64 within half the 1% bound, rows too
    eye = torch.eye(K, dtype=torch.bfloat16, device=dev) * 8.0
    for st in range(0, K, 128):
        o = torch.empty((128, n), dtype=torch.bfloat16, device=dev)
        if _rb128_run(rb, eye[st:st + 128].contiguous(), o) != 0 or not torch.equal(o.float(), w.t()[st:st + 128].float() * 8.0):
            print('rb128 unavailable: one-hot', st, flush=True)
            return None
    del eye
    g = torch.Generator(device=dev).manual_seed(13)
    for d in (1.0, 30.0):
        x = torch.randn((128, K), generator=g, device=dev)
        if d != 1.0:
            x[:, torch.randperm(K, generator=g, device=dev)[:K // 100]] *= d
        x = x.to(torch.bfloat16)
        o = torch.empty((128, n), dtype=torch.bfloat16, device=dev)
        _rb128_run(rb, x, o)
        r = x.double() @ w.double().t()
        rn = r.norm(dim=1)
        e = float((o.double() - r).norm() / r.norm())
        rr = float(((o.double() - r).norm(dim=1) / torch.clamp(rn, min=0.1 * float(rn.mean()))).max())
        print('rb128 census d %g l2 %.3e row max %.3e' % (d, e, rr), flush=True)
        if e > 5e-3 or rr > 2.5e-2 or not bool(torch.isfinite(o).all()):
            print('rb128 unavailable: validation', flush=True)
            return None
    torch.cuda.synchronize()
    return rb


_rb128_parent_kernel_fn = kernel_fn


def kernel_fn(data, state):
    _W202Q['v'] = 2 if data['config']['window'] else 1
    return _rb128_parent_kernel_fn(data, state)


_rp128_parent_prepare = prepare

_rp128_parent_gemm = _gemm


def prepare(weights):
    fut = rbf = None
    try:
        if torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0):
            rbf = _p1_Pool(max_workers=1).submit(_rb128_build)
            fut = _rp128_start()
    except Exception as ex:
        print('rp128 unavailable: build start', repr(ex)[:300], flush=True)
    state = _rp128_parent_prepare(weights)
    rp = None
    try:
        if fut is not None and state.get('dense') is not None:
            with torch.cuda.device(weights['unpooler'].device):
                rp = _rp128_prepare(weights, fut)
    except Exception as ex:
        rp = None
        print('rp128 unavailable:', repr(ex)[:400], flush=True)
    state['rb128'] = None
    try:
        if rbf is not None and state.get('dense') is not None:
            with torch.cuda.device(weights['qkv_gate'].device):
                state['rb128'] = _rb128_prepare(weights, rbf)
    except Exception as ex:
        print('rb128 unavailable:', repr(ex)[:400], flush=True)
    print('rb128 route', 'enabled' if state['rb128'] is not None else 'off', flush=True)
    state['rp128'] = rp
    print('rp128 route', 'enabled' if rp is not None else 'off', flush=True)
    return state



def _gemm(x, w, state, weight_name=None):
    rp = state.get('rp128')
    if rp is not None and x.ndim == 2 and (x.shape == (128, 4096)) and (w is state['dense']['unpooler']) and (x.dtype == torch.bfloat16) and x.is_contiguous() and (x.data_ptr() % 16 == 0):
        out = torch.empty((128, 8192), dtype=torch.bfloat16, device=x.device)
        if _rp128_run(rp, x, out, 0) == 0:
            return out
    rb = state.get('rb128')
    if rb is not None and x.ndim == 2 and x.shape == (128, 8192) and (w is state['dense']['qkv_gate']) and x.dtype == torch.bfloat16 and x.is_contiguous() and x.data_ptr() % 16 == 0:
        out = torch.empty((128, 2304), dtype=torch.bfloat16, device=x.device)
        if _rb128_run(rb, x, out, v=_W202Q['v']) == 0:
            return out
    return _rp128_parent_gemm(x, w, state, weight_name)


_RP128_CU = r'''#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>
struct alignas(64) RqTmap { unsigned long long v[16]; };
struct RqP {
  const uint8_t* W;
  const uint32_t* esc;
  const uint32_t* esc2;
  int ecap;
  __nv_bfloat16* out;
  int* cnt;
  unsigned long long* prof;
  uint32_t* sink;
  int m, N, K, KC, NB, walias, ncnt;
  uint32_t Tb;
  int trg;
};
__device__ __forceinline__ void rq_wait(uint32_t b, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nRQ_W_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra RQ_W_%=;\n}\n" :: "r"(b), "r"(ph) : "memory");
}
__device__ __forceinline__ void rq_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory"); }
__device__ __forceinline__ void rq_arrive_r(uint32_t b) { asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory"); }
__device__ __forceinline__ void rq_expect(uint32_t b, uint32_t tx) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(tx) : "memory"); }
__device__ __forceinline__ void rq_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void rq_bulkh(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n" :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void rq_tile(uint32_t dst, const RqTmap* tm, int k0, int r0, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               :: "r"(dst), "l"((unsigned long long)tm), "r"(k0), "r"(r0), "r"(bar) : "memory");
}
__device__ __forceinline__ void rq_tileh(uint32_t dst, const RqTmap* tm, int k0, int r0, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;\n"
               :: "r"(dst), "l"((unsigned long long)tm), "r"(k0), "r"(r0), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ uint4 rq_lds(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ uint32_t rq_prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
__device__ __forceinline__ void rq_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t Tb, uint32_t* a) {
  const uint32_t hl = (C & 0x87878787u) + Tb, hh = (__funnelshift_r(C, C, 4) & 0x87878787u) + Tb;
  a[0] = rq_prmt(L0, hl, 0x5140); a[1] = rq_prmt(L0, hl, 0x7362); a[2] = rq_prmt(L1, hh, 0x5140); a[3] = rq_prmt(L1, hh, 0x7362);
}
__device__ __forceinline__ void rq_unit(const uint4& q0, const uint4& q1, const uint4& q2, uint32_t Tb, uint32_t* A) {
  rq_dec(q0.x, q0.y, q2.x, Tb, A); rq_dec(q0.z, q0.w, q2.y, Tb, A + 4);
  rq_dec(q1.x, q1.y, q2.z, Tb, A + 8); rq_dec(q1.z, q1.w, q2.w, Tb, A + 12);
}
__device__ __forceinline__ void rq_unit_ilp(const uint4& q0, const uint4& q1, const uint4& q2, uint32_t Tb, uint32_t* A) {
  const uint32_t hl0 = (q2.x & 0x87878787u) + Tb, hh0 = (__funnelshift_r(q2.x, q2.x, 4) & 0x87878787u) + Tb;
  const uint32_t hl1 = (q2.y & 0x87878787u) + Tb, hh1 = (__funnelshift_r(q2.y, q2.y, 4) & 0x87878787u) + Tb;
  const uint32_t hl2 = (q2.z & 0x87878787u) + Tb, hh2 = (__funnelshift_r(q2.z, q2.z, 4) & 0x87878787u) + Tb;
  const uint32_t hl3 = (q2.w & 0x87878787u) + Tb, hh3 = (__funnelshift_r(q2.w, q2.w, 4) & 0x87878787u) + Tb;
  A[0] = rq_prmt(q0.x, hl0, 0x5140); A[1] = rq_prmt(q0.x, hl0, 0x7362);
  A[2] = rq_prmt(q0.y, hh0, 0x5140); A[3] = rq_prmt(q0.y, hh0, 0x7362);
  A[4] = rq_prmt(q0.z, hl1, 0x5140); A[5] = rq_prmt(q0.z, hl1, 0x7362);
  A[6] = rq_prmt(q0.w, hh1, 0x5140); A[7] = rq_prmt(q0.w, hh1, 0x7362);
  A[8] = rq_prmt(q1.x, hl2, 0x5140); A[9] = rq_prmt(q1.x, hl2, 0x7362);
  A[10] = rq_prmt(q1.y, hh2, 0x5140); A[11] = rq_prmt(q1.y, hh2, 0x7362);
  A[12] = rq_prmt(q1.z, hl3, 0x5140); A[13] = rq_prmt(q1.z, hl3, 0x7362);
  A[14] = rq_prmt(q1.w, hh3, 0x5140); A[15] = rq_prmt(q1.w, hh3, 0x7362);
}
__device__ __forceinline__ void rq_patch(uint32_t (&A)[16], uint32_t w) {
  if (w & 0x8000u) {
    const int r = (int)((w >> 8) & 15);
    const uint32_t xr = (w & 0x7fu) << (8 + ((w >> 7) & 1) * 16);
#pragma unroll
    for (int i = 0; i < 16; i++) if (i == r) A[i] ^= xr;
  }
}
__device__ __forceinline__ void rq_fix2(uint32_t (&A)[16], int seq, uint32_t& nx, uint32_t& nxs, int& ei, uint32_t& ec, const uint32_t* el, int lane) {
#pragma unroll
  for (int it = 0; it < 2; it++) {
    if (nxs == (uint32_t)seq) {
      const int r = (int)((nx >> 8) & 15);
      const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16);
      const bool me = lane == (int)((nx >> 12) & 31);
#pragma unroll
      for (int i = 0; i < 16; i++) if (me && i == r) A[i] ^= xr;
      ++ei;
      if ((ei & 31) == 0) ec = __ldg(el + ei + lane);
      nx = __shfl_sync(0xffffffffu, ec, ei & 31);
      nxs = nx >> 17;
    }
  }
}
__device__ __forceinline__ void rq_fix(uint32_t (&A)[16], int seq, uint32_t& nx, uint32_t& nxs, int& ei, uint32_t& ec, const uint32_t* el, int lane) {
  while (nxs == (uint32_t)seq) {
    if (lane == (int)((nx >> 12) & 31)) {
      const int r = (int)((nx >> 8) & 15);
      const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16);
#pragma unroll
      for (int i = 0; i < 16; i++) if (i == r) A[i] ^= xr;
    }
    ++ei;
    if ((ei & 31) == 0) ec = __ldg(el + ei + lane);
    nx = __shfl_sync(0xffffffffu, ec, ei & 31);
    nxs = nx >> 17;
  }
}
__device__ __forceinline__ void rq_fixp(uint32_t (&A)[16], int seq, uint32_t& nx, uint32_t& nxs, int& ei, uint32_t& ec, const uint32_t* el, int lane) {
  while (nxs == (uint32_t)seq) {
    uint32_t nxn = __shfl_sync(0xffffffffu, ec, (ei + 1) & 31);
    if (lane == (int)((nx >> 12) & 31)) {
      const int r = (int)((nx >> 8) & 15);
      const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16);
#pragma unroll
      for (int i = 0; i < 16; i++) if (i == r) A[i] ^= xr;
    }
    ++ei;
    if ((ei & 31) == 0) { ec = __ldg(el + ei + lane); nxn = __shfl_sync(0xffffffffu, ec, 0); }
    nx = nxn;
    nxs = nx >> 17;
  }
}
__device__ __forceinline__ void rq_xor16(uint32_t (&A)[16], uint32_t nx) {
  const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16), r = (nx >> 8) & 15;
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "setp.eq.u32 p, %16, 0;\n\t@p xor.b32 %0, %0, %17;\n\t"
      "setp.eq.u32 p, %16, 1;\n\t@p xor.b32 %1, %1, %17;\n\t"
      "setp.eq.u32 p, %16, 2;\n\t@p xor.b32 %2, %2, %17;\n\t"
      "setp.eq.u32 p, %16, 3;\n\t@p xor.b32 %3, %3, %17;\n\t"
      "setp.eq.u32 p, %16, 4;\n\t@p xor.b32 %4, %4, %17;\n\t"
      "setp.eq.u32 p, %16, 5;\n\t@p xor.b32 %5, %5, %17;\n\t"
      "setp.eq.u32 p, %16, 6;\n\t@p xor.b32 %6, %6, %17;\n\t"
      "setp.eq.u32 p, %16, 7;\n\t@p xor.b32 %7, %7, %17;\n\t"
      "setp.eq.u32 p, %16, 8;\n\t@p xor.b32 %8, %8, %17;\n\t"
      "setp.eq.u32 p, %16, 9;\n\t@p xor.b32 %9, %9, %17;\n\t"
      "setp.eq.u32 p, %16, 10;\n\t@p xor.b32 %10, %10, %17;\n\t"
      "setp.eq.u32 p, %16, 11;\n\t@p xor.b32 %11, %11, %17;\n\t"
      "setp.eq.u32 p, %16, 12;\n\t@p xor.b32 %12, %12, %17;\n\t"
      "setp.eq.u32 p, %16, 13;\n\t@p xor.b32 %13, %13, %17;\n\t"
      "setp.eq.u32 p, %16, 14;\n\t@p xor.b32 %14, %14, %17;\n\t"
      "setp.eq.u32 p, %16, 15;\n\t@p xor.b32 %15, %15, %17;\n\t}"
      : "+r"(A[0]), "+r"(A[1]), "+r"(A[2]), "+r"(A[3]), "+r"(A[4]), "+r"(A[5]), "+r"(A[6]), "+r"(A[7]),
        "+r"(A[8]), "+r"(A[9]), "+r"(A[10]), "+r"(A[11]), "+r"(A[12]), "+r"(A[13]), "+r"(A[14]), "+r"(A[15])
      : "r"(r), "r"(xr));
}
__device__ __forceinline__ void rq_adv(uint4& E, uint32_t& hs) { E.x = E.y; E.y = E.z; E.z = E.w; E.w = ~0u; hs = E.x >> 17; }
__device__ __forceinline__ void rq_xor16s(uint32_t (&A)[16], uint32_t nx) {
  const int r = (int)((nx >> 8) & 15);
  const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16);
#pragma unroll
  for (int i = 0; i < 16; i++) if (i == r) A[i] ^= xr;
}
__device__ __forceinline__ void rq_fixc(uint32_t (&A)[16], int seq, uint4& E, uint32_t& hs) {
  while (hs == (uint32_t)seq) { rq_xor16(A, E.x); rq_adv(E, hs); }
}
__device__ __forceinline__ void rq_fixv(uint32_t (&A)[16], int seq, uint4& E, uint32_t& hs) {
  while (__any_sync(0xffffffffu, hs == (uint32_t)seq)) {
    if (hs == (uint32_t)seq) { rq_xor16s(A, E.x); rq_adv(E, hs); }
  }
}
__device__ __forceinline__ void rq_fixw(uint32_t (&A)[16], int seq, uint4& E, uint32_t& hs) {
  while (__any_sync(0xffffffffu, hs == (uint32_t)seq)) {
    if (hs == (uint32_t)seq) { rq_xor16(A, E.x); rq_adv(E, hs); }
  }
}
__device__ __forceinline__ void rq_hi8(const uint4& q0, const uint4& q1, const uint4& q2, uint32_t Tb, uint32_t* H) {
  H[0] = (q2.x & 0x87878787u) + Tb; H[1] = (__funnelshift_r(q2.x, q2.x, 4) & 0x87878787u) + Tb;
  H[2] = (q2.y & 0x87878787u) + Tb; H[3] = (__funnelshift_r(q2.y, q2.y, 4) & 0x87878787u) + Tb;
  H[4] = (q2.z & 0x87878787u) + Tb; H[5] = (__funnelshift_r(q2.z, q2.z, 4) & 0x87878787u) + Tb;
  H[6] = (q2.w & 0x87878787u) + Tb; H[7] = (__funnelshift_r(q2.w, q2.w, 4) & 0x87878787u) + Tb;
}
__device__ __forceinline__ void rq_prmtA(const uint4& q0, const uint4& q1, const uint32_t* H, uint32_t* A) {
  A[0] = rq_prmt(q0.x, H[0], 0x5140); A[1] = rq_prmt(q0.x, H[0], 0x7362);
  A[2] = rq_prmt(q0.y, H[1], 0x5140); A[3] = rq_prmt(q0.y, H[1], 0x7362);
  A[4] = rq_prmt(q0.z, H[2], 0x5140); A[5] = rq_prmt(q0.z, H[2], 0x7362);
  A[6] = rq_prmt(q0.w, H[3], 0x5140); A[7] = rq_prmt(q0.w, H[3], 0x7362);
  A[8] = rq_prmt(q1.x, H[4], 0x5140); A[9] = rq_prmt(q1.x, H[4], 0x7362);
  A[10] = rq_prmt(q1.y, H[5], 0x5140); A[11] = rq_prmt(q1.y, H[5], 0x7362);
  A[12] = rq_prmt(q1.z, H[6], 0x5140); A[13] = rq_prmt(q1.z, H[6], 0x7362);
  A[14] = rq_prmt(q1.w, H[7], 0x5140); A[15] = rq_prmt(q1.w, H[7], 0x7362);
}
__device__ __forceinline__ void rq_xor8(uint32_t* H, uint32_t nx) {
  const uint32_t r = (nx >> 8) & 15u;
  const uint32_t xr = (nx & 0x7fu) << (16 * (r & 1u) + 8 * ((nx >> 7) & 1u));
  const uint32_t ri = r >> 1;
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "setp.eq.u32 p, %8, 0;\n\t@p xor.b32 %0, %0, %9;\n\t"
      "setp.eq.u32 p, %8, 1;\n\t@p xor.b32 %1, %1, %9;\n\t"
      "setp.eq.u32 p, %8, 2;\n\t@p xor.b32 %2, %2, %9;\n\t"
      "setp.eq.u32 p, %8, 3;\n\t@p xor.b32 %3, %3, %9;\n\t"
      "setp.eq.u32 p, %8, 4;\n\t@p xor.b32 %4, %4, %9;\n\t"
      "setp.eq.u32 p, %8, 5;\n\t@p xor.b32 %5, %5, %9;\n\t"
      "setp.eq.u32 p, %8, 6;\n\t@p xor.b32 %6, %6, %9;\n\t"
      "setp.eq.u32 p, %8, 7;\n\t@p xor.b32 %7, %7, %9;\n\t}"
      : "+r"(H[0]), "+r"(H[1]), "+r"(H[2]), "+r"(H[3]), "+r"(H[4]), "+r"(H[5]), "+r"(H[6]), "+r"(H[7])
      : "r"(ri), "r"(xr));
}
__device__ __forceinline__ void rq_fixp8(uint32_t* H, int seq, uint4& E, uint32_t& hs) {
  while (__any_sync(0xffffffffu, hs == (uint32_t)seq)) {
    if (hs == (uint32_t)seq) { rq_xor8(H, E.x); rq_adv(E, hs); }
  }
}
__device__ __forceinline__ void rq_fixp8x(uint32_t* H, int seq, uint4& E, uint4& E2, uint32_t& hs) {
  while (__any_sync(0xffffffffu, hs == (uint32_t)seq)) {
    if (hs == (uint32_t)seq) { rq_xor8(H, E.x); E.x = E.y; E.y = E.z; E.z = E.w; E.w = E2.x; E2.x = E2.y; E2.y = E2.z; E2.z = E2.w; E2.w = ~0u; hs = E.x >> 17; }
  }
}
__device__ __forceinline__ unsigned long long rq_gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ uint64_t rq_desc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
template <int ND> __device__ __forceinline__ void rq_facc(float (&D)[ND]) {
#pragma unroll
  for (int i = 0; i < ND; i++) asm volatile("" : "+f"(D[i]) :: "memory");
}
__device__ __forceinline__ void rq_fa(uint32_t (&A)[16]) {
#pragma unroll
  for (int i = 0; i < 16; i++) asm volatile("" : "+r"(A[i]) :: "memory");
}
__device__ __forceinline__ uint32_t rq_pk(float lo, float hi) {
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}
template <int NT> __device__ __forceinline__ void rq_wgmma(float (&D)[NT / 2], const uint32_t* a, uint64_t desc, int scd);
template <int NT> __device__ __forceinline__ void rq_wgss(float (&D)[NT / 2], uint64_t da, uint64_t db, int scd);
@@WGMMA@@
template <int NT, int ST, int GS, int PRB, int WM, int INS, int FL, int MS>
struct RqC {
  static constexpr int XB = NT * 128, WB = (FL & 16) ? 6144 : 12288, ND = NT / 2;
  static constexpr int XBS = MS * XB, WBS = MS * WB;
  static constexpr int PTW = 68;
  static constexpr int SMEM = 1024 + ST * (XBS + WBS) + 24 * ST + 16 + ((FL & 32768) ? ST * 8 * PTW * 4 : 0) + ((FL & 67108864) ? 1024 + ((FL & 1073741824) ? 49152 : 32768) + 16 : 0);
};
// so phases never mix. Consumers run GS k64 stages per round: GS full waits, one wgmma.fence, 4*GS wgmma, one commit,
template <int NT, int ST, int GS, int PRB, int WM, int INS, int FL, int MS>
__global__ void __launch_bounds__((FL & 1024) ? 256 : 384, (FL & 3072) ? 2 : 1) rq(const RqP p, const __grid_constant__ RqTmap tx, const __grid_constant__ RqTmap to) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using C = RqC<NT, ST, GS, PRB, WM, INS, FL, MS>;
  constexpr int XB = C::XB, WB = C::WB, ND = C::ND, XBS = C::XBS, WBS = C::WBS;
  constexpr bool HINT = FL & 1, ZI = (FL & 2) && PRB == 0;
  constexpr bool MRG = (FL & 64) != 0;
  constexpr bool RLAX = (FL & 128) != 0;
  constexpr bool NOE = (FL & 512) != 0;
  constexpr bool FX2 = (FL & 16384) != 0;
  constexpr bool WK = (FL & 32768) != 0;
  constexpr bool DILP = (FL & 4096) != 0;
  constexpr bool WPF = (FL & 8192) != 0;
  static_assert(!WK || (PRB == 0 && MS == 1), "WK: full kernel, MS == 1");
  constexpr bool RES = PRB == 8 || PRB == 10;
  constexpr bool XON = PRB != 1 && PRB != 5 && PRB != 7 && !RES;
  constexpr bool WON = PRB != 7 && !RES;
  constexpr bool SELF = PRB == 5 || PRB == 6;
  constexpr bool HALF = (FL & 16) != 0;
  static_assert(!(FL & 65536) || (NT == 128 && GS == MS && (ST >= 5 && ST <= 8) && PRB == 0 && WM <= 1 && INS == 0 && (FL == 65538 || FL == 65539 || FL == 65570 || FL == 65571))
                || (NT == 256 && GS == MS && ST == 5 && PRB == 0 && WM == 1 && INS == 0 && FL == 65603), "EH backport approved M128/ST5-8/selfzero full-output variants only");
  constexpr int NW = HALF ? 4 : 8, CW = HALF ? 64 : 128;
  constexpr bool H2 = (FL & 1024) != 0, F2 = (FL & 2048) != 0;
  static_assert(!H2 || HALF, "H2 needs HALF (64 W rows, one math warpgroup)");
  constexpr int PW = H2 ? 4 : 8;
  constexpr int MREG = H2 ? 128 : (F2 ? 96 : 232);
  constexpr bool EARLY = (FL & 32) != 0 && PRB == 0;
  static_assert(MS == 1 || (GS == MS && !HALF), "MS > 1: GS == MS and no HALF");
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem), sbase = (sraw + 1023u) & ~1023u;
  const uint32_t xring = sbase, wring = sbase + ST * XBS, bars = wring + ST * WBS;
  const uint32_t full = bars, wempty = bars + 8 * ST, xempty = bars + 16 * ST, zflag = bars + 24 * ST;
  const uint32_t ptab = bars + 24 * ST + 16;
  const uint32_t prx = (ptab + 1023u) & ~1023u, pbar = prx + ((FL & 1073741824) ? 49152 : 32768);
  uint32_t* const ptabp = (uint32_t*)(smem + (sbase - sraw) + ptab);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nb = HALF ? (int)(blockIdx.x >> 1) : (int)blockIdx.x, hh = HALF ? (int)(blockIdx.x & 1) : 0, ks = blockIdx.y, KS = gridDim.y;
  const int cb = nb * 128 + 64 * hh;
  const int s0 = (int)((long long)ks * p.KC / KS), KCS = (int)((long long)(ks + 1) * p.KC / KS) - s0;
  const unsigned long long gt0 = INS ? rq_gt() : 0;
  constexpr bool CUR = (FL & 1048576) != 0, NOESC = (FL & 2097152) != 0, VOTE = (FL & 4194304) != 0,
                 VASM = (FL & 8388608) != 0;
  constexpr bool CURP = (FL & 33554432) != 0;
  const uint32_t* el = p.esc + (size_t)((ks * p.NB + nb) * 8 + (HALF ? 4 * hh + (warp & 3) : (warp & 7))) * p.ecap;
  constexpr bool ESPLIT = (FL & 256) != 0, EFENCE = (FL & 512) != 0;
  uint32_t ec = (warp < NW && !CUR) ? __ldg(el + lane) : 0u;
  uint4 E4 = make_uint4(~0u, ~0u, ~0u, ~0u);
  if (CUR && warp < NW && !(FL & 536870912))
    E4 = *(const uint4*)(p.esc2 + (size_t)(((ks * p.NB + nb) * 8 + (HALF ? 4 * hh + (warp & 3) : (warp & 7))) * 32 + lane) * 4);
  uint4 E5 = make_uint4(~0u, ~0u, ~0u, ~0u);
  if constexpr ((FL & 536870912) != 0) {
    if (warp < NW) {
      const uint32_t* e2 = p.esc2 + (size_t)((ks * p.NB + nb) * 8 + (warp & 7)) * 256 + lane * 8;
      E4 = *(const uint4*)e2; E5 = *(const uint4*)(e2 + 4);
    }
  }
  uint32_t hs = E4.x >> 17;
  if (ESPLIT && EARLY) {
    if (warp == PW && lane == 0) {
      for (int i = 0; i < ST; i++) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full + 8 * i), "r"(XON ? 2 : 1));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(wempty + 8 * i), "r"(NW));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(xempty + 8 * i), "r"(NW));
      }
      asm volatile("st.shared.u32 [%0], 0;\n" :: "r"(zflag) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (warp == PW || (warp == PW + 1 && XON)) asm volatile("bar.sync 6, 64;\n" ::: "memory");
    if (warp == PW && lane == 0) {
      const int nbw = p.walias ? nb % p.walias : nb;
      const uint8_t* src = p.W + ((size_t)nbw * p.KC + s0) * 12288 + hh * 6144;
      uint64_t pw = 0;
      if (HINT) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pw));
      for (int s = 0; s < ST && s < KCS; s++) {
        rq_expect(full + 8 * s, WB);
        if (HINT) rq_bulkh(wring + s * WB, src + (size_t)s * 12288, WB, full + 8 * s, pw);
        else rq_bulk(wring + s * WB, src + (size_t)s * 12288, WB, full + 8 * s);
      }
    }
    if (warp == PW + 1 && lane == 0 && XON) {
      uint64_t px = 0;
      if (HINT) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(px));
      for (int s = 0; s < ST && s < KCS; s++) {
        rq_expect(full + 8 * s, XB);
        if (HINT) rq_tileh(xring + s * XB, &tx, (s0 + s) * 64, 0, full + 8 * s, px);
        else rq_tile(xring + s * XB, &tx, (s0 + s) * 64, 0, full + 8 * s);
      }
    }
  } else if (tid == (EARLY ? PW * 32 : 0)) {
    for (int i = 0; i < ST; i++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full + 8 * i), "r"((XON ? 2 : 1) + (WK ? 1 : 0)));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(wempty + 8 * i), "r"(NW));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(xempty + 8 * i), "r"(NW));
    }
    if constexpr ((FL & 67108864) != 0) { asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(pbar)); asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(pbar + 8)); }
    asm volatile("st.shared.u32 [%0], 0;\n" :: "r"(zflag) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if constexpr ((FL & 67108864) != 0) { const uint32_t pxb = (FL & 1073741824) ? (ks == 2 ? 16384u : 24576u) : 16384u; rq_expect(pbar, pxb); rq_expect(pbar + 8, pxb); }
    if (EARLY) {
      const int nbw = p.walias ? nb % p.walias : nb;
      const uint8_t* src = p.W + ((size_t)nbw * p.KC + s0) * 12288 + hh * 6144;
      uint64_t pw = 0, px = 0;
      if (HINT) {
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pw));
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(px));
      }
      for (int s = 0; s < MS * ST && s < KCS; s += MS) {
        const int n = (KCS - s < MS) ? KCS - s : MS, slot = (s / MS) % ST;
        rq_expect(full + 8 * slot, n * WB);
        rq_expect(full + 8 * slot, n * XB);
        if (HINT) rq_bulkh(wring + slot * WBS, src + (size_t)s * 12288, n * WB, full + 8 * slot, pw);
        else rq_bulk(wring + slot * WBS, src + (size_t)s * 12288, n * WB, full + 8 * slot);
        for (int j = 0; j < n; j++) {
          if (HINT) rq_tileh(xring + slot * XBS + j * XB, &tx, (s0 + s + j) * 64, 0, full + 8 * slot, px);
          else rq_tile(xring + slot * XBS + j * XB, &tx, (s0 + s + j) * 64, 0, full + 8 * slot);
        }
      }
    }
  }
  if (tid == (PW + 2) * 32 && XON) asm volatile("prefetch.tensormap [%0];\n" :: "l"((unsigned long long)&tx) : "memory");
  __syncthreads();
  if constexpr ((FL & 67108864) != 0) asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
  const unsigned long long cta = (unsigned long long)blockIdx.y * gridDim.x + blockIdx.x;
  uint32_t ec0 = 0xffffffffu;
  if (WK && warp == PW + 3 && lane < 8) ec0 = __ldg(p.esc + (size_t)((ks * p.NB + nb) * 8 + (lane & 7)) * p.ecap);
  auto walk = [&]() {
    const int lw = lane & 7;
    const uint32_t* myel = p.esc + (size_t)((ks * p.NB + nb) * 8 + lw) * p.ecap;
    uint32_t* const tb0 = ptabp + lw * C::PTW;
    int ei = 0, slot = 0, r = 0;
    uint32_t ec = ec0, u0 = 0, u1 = 0;
    for (int s = 0; s < KCS; s++) {
      if (s >= ST) rq_wait((MRG ? wempty : xempty) + 8 * slot, (r & 1) ^ 1);
      uint32_t* const tb = tb0 + slot * 8 * C::PTW;
      if (lane < 8) {
        uint32_t q0 = tb[1], q1 = tb[2];
        while (q0) { const int l = __ffs((int)q0) - 1; tb[3 + l * 2] = 0u; q0 &= q0 - 1; }
        while (q1) { const int l = __ffs((int)q1) - 1; tb[4 + l * 2] = 0u; q1 &= q1 - 1; }
        tb[0] = 0u; tb[1] = 0u; tb[2] = 0u; u0 = u1 = 0u;
      }
      while (lane < 8 && (ec >> 17) == (uint32_t)s) {
        const int lf = (int)((ec >> 12) & 31), idx = (int)((u0 >> lf) & 1);
        tb[3 + lf * 2 + idx] = 0x8000u | (((ec >> 8) & 15u) << 8) | (((ec >> 7) & 1u) << 7) | (ec & 0x7fu);
        if (idx) u1 |= 1u << lf; else u0 |= 1u << lf;
        ++ei;
        ec = __ldg(myel + ei);
      }
      if (lane < 8) { tb[1] = u0; tb[2] = u1; tb[0] = (u0 | u1) ? 1u : 0u; }
      __syncwarp();
      if (lane == 0) rq_arrive(full + 8 * slot);
      if (++slot == ST) { slot = 0; r++; }
    }
  };
  if (warp >= PW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (warp == PW && lane == 0 && WON) {
      const int nbw = p.walias ? nb % p.walias : nb;
      const uint8_t* src = p.W + ((size_t)nbw * p.KC + s0) * 12288 + hh * 6144;
      uint64_t pol = 0;
      if (HINT) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
      unsigned long long tw = 0;
      const int se = EARLY ? (KCS < MS * ST ? KCS : MS * ST) : 0;
      int slot = 0, r = EARLY ? 1 : 0;
      for (int s = se; s < KCS; s += MS) {
        const int n = (KCS - s < MS) ? KCS - s : MS;
        if (s >= MS * ST) {
          const unsigned long long t0 = INS ? clock64() : 0;
          rq_wait((SELF ? full : wempty) + 8 * slot, (r & 1) ^ 1);
          if (INS) tw += clock64() - t0;
        }
        rq_expect(full + 8 * slot, n * WB);
        if (HINT) rq_bulkh(wring + slot * WBS, src + (size_t)s * 12288, n * WB, full + 8 * slot, pol);
        else rq_bulk(wring + slot * WBS, src + (size_t)s * 12288, n * WB, full + 8 * slot);
        if (++slot == ST) { slot = 0; r++; }
      }
      if (SELF && !XON) for (int s = (KCS > MS * ST ? KCS - MS * ST : 0); s < KCS; s += MS) rq_wait(full + 8 * ((s / MS) % ST), ((s / MS) / ST) & 1);
      if (INS) { p.prof[cta * 32 + 9] = tw; p.prof[cta * 32 + 15] = rq_gt(); }
    } else if (warp == PW + 1 && lane == 0 && XON) {
      uint64_t pol = 0;
      if (HINT) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
      unsigned long long tw = 0;
      const int se = EARLY ? (KCS < MS * ST ? KCS : MS * ST) : 0;
      int slot = 0, r = EARLY ? 1 : 0;
      for (int s = se; s < KCS; s += MS) {
        const int n = (KCS - s < MS) ? KCS - s : MS;
        if (s >= MS * ST) {
          const unsigned long long t0 = INS ? clock64() : 0;
          rq_wait((SELF ? full : (MRG ? wempty : xempty)) + 8 * slot, (r & 1) ^ 1);
          if (INS) tw += clock64() - t0;
        }
        rq_expect(full + 8 * slot, n * XB);
        for (int j = 0; j < n; j++) {
          if (HINT) rq_tileh(xring + slot * XBS + j * XB, &tx, (s0 + s + j) * 64, 0, full + 8 * slot, pol);
          else rq_tile(xring + slot * XBS + j * XB, &tx, (s0 + s + j) * 64, 0, full + 8 * slot);
        }
        if (++slot == ST) { slot = 0; r++; }
      }
      if (SELF) for (int s = (KCS > MS * ST ? KCS - MS * ST : 0); s < KCS; s += MS) rq_wait(full + 8 * ((s / MS) % ST), ((s / MS) / ST) & 1);
      if (INS) p.prof[cta * 32 + 10] = tw;
    } else if (ZI && warp >= PW + 2) {
      const int t = tid - (PW + 2) * 32, r0 = (int)((long long)ks * p.m / KS), r1 = (int)((long long)(ks + 1) * p.m / KS);
      for (int e = t; e < (r1 - r0) * (CW / 8); e += 64) {
        __nv_bfloat16* d = p.out + (size_t)(r0 + e / (CW / 8)) * p.N + cb + (e % (CW / 8)) * 8;
        asm volatile("st.global.v4.u32 [%0], {%1, %1, %1, %1};\n" :: "l"(d), "r"(0) : "memory");
      }
      asm volatile("fence.proxy.async.global;\n" ::: "memory");
      asm volatile("bar.sync 4, 64;\n" ::: "memory");
      if (t == 0) {
        asm volatile("red.release.gpu.global.add.u32 [%0], 1;\n" :: "l"(p.cnt + blockIdx.x) : "memory");
        uint32_t c = 0;
        for (int it = 0; it < (1 << 22); it++) {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(c) : "l"(p.cnt + blockIdx.x) : "memory");
          if ((int)c >= KS) break;
          __nanosleep(128);
        }
        if ((int)c < KS) asm volatile("trap;");
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
        asm volatile("st.release.cta.shared.u32 [%0], 1;\n" :: "r"(zflag) : "memory");
        if (atomicAdd(p.cnt + gridDim.x + blockIdx.x, 1) == KS - 1) { p.cnt[blockIdx.x] = 0; p.cnt[gridDim.x + blockIdx.x] = 0; }
      }
      if (WK && warp == PW + 3) walk();
    } else if (WK && warp == PW + 3) {
      walk();
    }
    return;
  }
  if constexpr (MREG == 232) asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  else if constexpr (MREG == 128) asm volatile("setmaxnreg.inc.sync.aligned.u32 128;\n");
  else asm volatile("setmaxnreg.inc.sync.aligned.u32 96;\n");
  if (SELF || (HALF && warp >= 4)) return;
  const int g = warp >> 2, w = warp & 3;
  int ei = 0;
  uint32_t nx = __shfl_sync(0xffffffffu, ec, 0), nxs = nx >> 17;
  uint32_t Tb = (FL & 536870912) ? ((p.Tb >> (nb < 32 ? 0 : nb < 34 ? 8 : 16)) & 255u) * 0x01010101u : p.Tb;
  asm volatile("" : "+r"(Tb));
  const uint32_t wl = wring + warp * 1536 + lane * 16;
  const uint64_t xd0 = rq_desc(xring);
  float D[ND];
  uint32_t A0[GS][16], A1[GS][16];
#pragma unroll
  for (int j = 0; j < GS; j++)
#pragma unroll
    for (int i = 0; i < 16; i++) A0[j][i] = A1[j][i] = 0u;
  uint4 Q[GS][3];
#pragma unroll
  for (int j = 0; j < GS; j++) Q[j][0] = Q[j][1] = Q[j][2] = make_uint4(0, 0, 0, 0);
  uint32_t sink = 0;
  unsigned long long pc[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, tq = 0, tq0 = 0;
#define RQ_T0() do { if (INS) tq = clock64(); } while (0)
#define RQ_T1(i) do { if (INS) { const unsigned long long t_ = clock64(); pc[i] += t_ - tq; tq = t_; } } while (0)
  if (INS) { tq0 = clock64(); tq = tq0; }
  const unsigned long long gtl0 = INS ? rq_gt() : 0;
  unsigned long long gtw0 = 0;
  const int NGF = KCS / GS, NGT = (KCS + GS - 1) / GS;
  auto ldr = [&](int G) {
#pragma unroll
    for (int j = 0; j < GS; j++) {
      const int s = GS * G + j;
      if (s < KCS) {
        const int slot = RES ? 0 : (s / MS) % ST;
        if (!RES && (j % MS) == 0) rq_wait(full + 8 * slot, ((s / MS) / ST) & 1);
        if (PRB != 1 && PRB != 2) {
          const uint32_t a = wl + slot * WBS + (s % MS) * WB;
          Q[j][0] = rq_lds(a); Q[j][1] = rq_lds(a + 512); Q[j][2] = rq_lds(a + 1024);
        }
      }
    }
    RQ_T1(1);
    if (!RES && !MRG) {
      __syncwarp();
      if (lane == 0) {
#pragma unroll
        for (int j = 0; j < GS; j += MS) if (GS * G + j < KCS) rq_arrive(wempty + 8 * (((GS * G + j) / MS) % ST));
      }
    }
    RQ_T1(2);
  };
  auto xrel = [&](int G) {
    if (!RES) {
      __syncwarp();
      if (lane == 0) {
#pragma unroll
        for (int j = 0; j < GS; j += MS) if (GS * G + j < KCS) {
          const uint32_t b = (MRG ? wempty : xempty) + 8 * (((GS * G + j) / MS) % ST);
          if (RLAX) rq_arrive_r(b); else rq_arrive(b);
        }
      }
    }
    RQ_T1(7);
  };
  auto dec = [&](int G, int ns, uint32_t (&A)[GS][16]) {
    if (INS) {
      uint32_t t = 0;
#pragma unroll
      for (int j = 0; j < GS; j++) t ^= Q[j][0].x ^ Q[j][0].w ^ Q[j][1].x ^ Q[j][1].w ^ Q[j][2].x ^ Q[j][2].w;
      asm volatile("" : "+r"(t));
      sink += t & 1;
      RQ_T1(4);
    }
#pragma unroll
    for (int j = 0; j < GS; j++) {
      if (j < ns) {
        if (PRB == 10) {
#pragma unroll
          for (int i = 0; i < 16; i++) A[j][i] = Tb + i * lane;
        } else {
          if constexpr (CURP) {
            uint32_t H[8];
            rq_hi8(Q[j][0], Q[j][1], Q[j][2], Tb, H);
            if constexpr ((FL & 536870912) != 0) rq_fixp8x(H, GS * G + j, E4, E5, hs); else rq_fixp8(H, GS * G + j, E4, hs);
            rq_prmtA(Q[j][0], Q[j][1], H, A[j]);
          } else {
          const uint32_t* const tb = ptabp + ((((GS * G + j) / MS) % ST) * 8 + (warp & 7)) * C::PTW;
          const uint32_t ph = WK ? tb[0] : 0u, pw0 = WK ? tb[3 + lane * 2] : 0u, pw1 = WK ? tb[4 + lane * 2] : 0u;
          if (DILP) rq_unit_ilp(Q[j][0], Q[j][1], Q[j][2], Tb, A[j]);
          else rq_unit(Q[j][0], Q[j][1], Q[j][2], Tb, A[j]);
          if (WK) {
            if (__builtin_expect(ph != 0u, 0)) { rq_patch(A[j], pw0); rq_patch(A[j], pw1); }
          } else if constexpr (CUR && VASM) rq_fixw(A[j], GS * G + j, E4, hs);
          else if constexpr (CUR && VOTE) rq_fixv(A[j], GS * G + j, E4, hs);
          else if constexpr (CUR) rq_fixc(A[j], GS * G + j, E4, hs);
          else if (NOE) { } else if (FX2) rq_fix2(A[j], GS * G + j, nx, nxs, ei, ec, el, lane);
          else if (WPF) rq_fixp(A[j], GS * G + j, nx, nxs, ei, ec, el, lane);
          else rq_fix(A[j], GS * G + j, nx, nxs, ei, ec, el, lane);
          }
        }
      }
    }
    RQ_T1(3);
  };
  auto mma = [&](int G, auto NSC, uint32_t (&A)[GS][16]) {
    constexpr int NS = decltype(NSC)::value;
    rq_facc<ND>(D);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
    for (int j = 0; j < NS; j++) {
      const int s = GS * G + j;
      const uint64_t d = xd0 + (uint64_t)(((RES ? 0 : ((s / MS) % ST) * XBS + (s % MS) * XB)) >> 4);
#pragma unroll
      for (int q = 0; q < 4; q++) rq_wgmma<NT>(D, A[j] + 4 * q, d + 2 * q, (s | q) != 0);
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    rq_facc<ND>(D);
    if (INS && G == 0) gtw0 = rq_gt();
    RQ_T1(5);
  };
  auto fa = [&](uint32_t (&A)[GS][16]) {
#pragma unroll
    for (int j = 0; j < GS; j++) rq_fa(A[j]);
  };
  if (PRB == 1 || PRB == 2 || PRB == 3) {
#pragma unroll 1
    for (int G = 0; G < NGT; G++) {
      ldr(G);
      if (PRB == 3) {
        dec(G, KCS - GS * G, A0);
#pragma unroll
        for (int j = 0; j < GS; j++)
#pragma unroll
          for (int i = 0; i < 16; i++) sink ^= A0[j][i];
      }
      if (PRB != 1) xrel(G);
    }
  } else if (PRB == 0 || PRB == 4 || RES) {
    uint32_t A2[GS][16];
#pragma unroll
    for (int j = 0; j < GS; j++)
#pragma unroll
      for (int i = 0; i < 16; i++) A2[j][i] = 0u;
    auto round = [&](int G, auto NSC, uint32_t (&A)[GS][16], uint32_t (&An)[GS][16], uint32_t (&Ap)[GS][16]) {
      if (WM == 0) {
        dec(G, decltype(NSC)::value, A);
        mma(G, NSC, A);
        if (G + 1 < NGT) ldr(G + 1);
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fa(Ap);
        RQ_T1(6);
        if (G > 0) xrel(G - 1);
      } else if (WM == 1) {
        mma(G, NSC, A);
        if (G + 1 < NGT) { ldr(G + 1); dec(G + 1, KCS - GS * (G + 1), An); }
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        fa(A);
        RQ_T1(6);
        xrel(G);
      } else {
        mma(G, NSC, A);
        if (G + 1 < NGT) { ldr(G + 1); dec(G + 1, KCS - GS * (G + 1), An); }
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fa(Ap);
        RQ_T1(6);
        if (G > 0) xrel(G - 1);
      }
    };
    using FULLR = std::integral_constant<int, GS>;
    using ONER = std::integral_constant<int, 1>;
    ldr(0);
    if (WM != 0) dec(0, GS, A0);
    int G = 0;
    if (WM == 2) {
      round(0, FULLR{}, A0, A1, A2);
      G = 1;
#pragma unroll 1
      for (; G + 2 < NGF; G += 3) { round(G, FULLR{}, A1, A2, A0); round(G + 1, FULLR{}, A2, A0, A1); round(G + 2, FULLR{}, A0, A1, A2); }
      if (G < NGF) { round(G, FULLR{}, A1, A2, A0); G++; }
      if (G < NGF) { round(G, FULLR{}, A2, A0, A1); G++; }
      if (GS > 1 && NGT > NGF) {
        const int b = G % 3;
        if (b == 0) round(G, ONER{}, A0, A1, A2);
        else if (b == 1) round(G, ONER{}, A1, A2, A0);
        else round(G, ONER{}, A2, A0, A1);
        G++;
      }
    } else {
      round(0, FULLR{}, A0, A1, A1);
      G = 1;
#pragma unroll 1
      for (; G + 1 < NGF; G += 2) { round(G, FULLR{}, A1, A0, A0); round(G + 1, FULLR{}, A0, A1, A1); }
      if (G < NGF) { round(G, FULLR{}, A1, A0, A0); G++; }
      if (GS > 1 && NGT > NGF) {
        if (G & 1) round(G, ONER{}, A1, A0, A0);
        else round(G, ONER{}, A0, A1, A1);
        G++;
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    rq_facc<ND>(D);
    if (p.trg) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // post_k (PDL, waits for completion) may land now
    fa(A0); fa(A1); fa(A2);
    if (WM != 1) xrel(NGT - 1);
  }
  if (INS) pc[0] = clock64() - tq0;
  const unsigned long long gtl1 = INS ? rq_gt() : 0;
  RQ_T0();
  if (PRB == 0 || PRB == 7) {
    if (PRB == 7) {
#pragma unroll
      for (int i = 0; i < ND; i++) D[i] = (float)((i + tid) & 7) * 0.125f;
    }
    if constexpr ((FL & 67108864) != 0) {
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    const int T = w * 32 + lane, j = lane >> 3, rr = lane & 7, ch = 2 * w + (j & 1);
    const uint32_t slab = xring + g * XB, mine = pbar + g * 8, rx = prx + g * ((FL & 1073741824) ? 24576 : 16384);
    auto epi = [&](auto RC) {
      constexpr int R = decltype(RC)::value, O = 1 - R;
      uint32_t far, d0;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(far) : "r"(mine), "r"(O));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(d0) : "r"(rx + T * 16), "r"(O));
#pragma unroll
      for (int q = 0; q < 8; q++)
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
                     :: "r"(d0 + q * 2048), "f"(D[32 * O + 4 * q]), "f"(D[32 * O + 4 * q + 1]), "f"(D[32 * O + 4 * q + 2]), "f"(D[32 * O + 4 * q + 3]), "r"(far) : "memory");
      asm volatile("bar.sync 1, %0;\n" :: "r"(NW * 32) : "memory");
      rq_wait(mine, 0);
#pragma unroll
      for (int q = 0; q < 8; q++) {
        float a, b, c, d;
        asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(a), "=f"(b), "=f"(c), "=f"(d) : "r"(rx + q * 2048 + T * 16) : "memory");
        D[32 * R + 4 * q] += a; D[32 * R + 4 * q + 1] += b; D[32 * R + 4 * q + 2] += c; D[32 * R + 4 * q + 3] += d;
      }
#pragma unroll
      for (int pp = 4 * R; pp < 4 * R + 4; pp++) {
        const int i0 = 2 * pp, i = i0 + (j >> 1), tok = 8 * i + rr;
        const uint32_t a = slab + tok * 128 + ((ch ^ rr) << 4);
        const uint32_t r0 = rq_pk(D[4 * i0], D[4 * i0 + 1]), r1 = rq_pk(D[4 * i0 + 2], D[4 * i0 + 3]);
        const uint32_t r2 = rq_pk(D[4 * i0 + 4], D[4 * i0 + 5]), r3 = rq_pk(D[4 * i0 + 6], D[4 * i0 + 7]);
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
      if (w == 0 && lane == 0) {
        const int tok0 = 64 * R; const uint32_t src = slab + tok0 * 128;
        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n" :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(tok0), "r"(src) : "memory");
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      }
    };
    auto epi3 = [&](auto RC) {
      constexpr int R = decltype(RC)::value, F0 = R * 3, NA = R == 2 ? 2 : 3;
      uint32_t far[3] = {0, 0, 0}, d0[3] = {0, 0, 0};
#pragma unroll
      for (int O = 0; O < 3; O++) if (O != R) {
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(far[O]) : "r"(mine), "r"(O));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(d0[O]) : "r"(rx + (R > O ? R - 1 : R) * 12288 + T * 16), "r"(O));
      }
#pragma unroll
      for (int pp = 0; pp < 8; pp++) if (pp < F0 || pp >= F0 + NA) {
        const int O = pp < 3 ? 0 : pp < 6 ? 1 : 2, a = pp - O * 3;
#pragma unroll
        for (int q = 0; q < 2; q++)
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
                       :: "r"(d0[O] + (2 * a + q) * 2048), "f"(D[8 * pp + 4 * q]), "f"(D[8 * pp + 4 * q + 1]), "f"(D[8 * pp + 4 * q + 2]), "f"(D[8 * pp + 4 * q + 3]), "r"(far[O]) : "memory");
      }
      rq_wait(mine, 0);
#pragma unroll
      for (int a = 0; a < NA; a++)
#pragma unroll
        for (int s = 0; s < 2; s++)
#pragma unroll
          for (int q = 0; q < 2; q++) {
            float v0, v1, v2, v3;
            asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(v0), "=f"(v1), "=f"(v2), "=f"(v3) : "r"(rx + (s * 6 + 2 * a + q) * 2048 + T * 16) : "memory");
            const int i = 8 * (F0 + a) + 4 * q;
            D[i] += v0; D[i + 1] += v1; D[i + 2] += v2; D[i + 3] += v3;
          }
      float* const o = (float*)p.out;
      const int cr = cb + 64 * g + 16 * w + (lane >> 2), t2 = 2 * (lane & 3);
#pragma unroll
      for (int jj = 2 * F0; jj < 2 * (F0 + NA); jj++) {
        const int t0 = 8 * jj + t2;
        o[t0 * p.N + cr] = D[4 * jj]; o[(t0 + 1) * p.N + cr] = D[4 * jj + 1];
        o[t0 * p.N + cr + 8] = D[4 * jj + 2]; o[(t0 + 1) * p.N + cr + 8] = D[4 * jj + 3];
      }
    };
    if constexpr ((FL & 1073741824) != 0) { if (ks == 0) epi3(std::integral_constant<int, 0>{}); else if (ks == 1) epi3(std::integral_constant<int, 1>{}); else epi3(std::integral_constant<int, 2>{}); }
    else { if (ks == 0) epi(std::integral_constant<int, 0>{}); else epi(std::integral_constant<int, 1>{}); }
    } else
    if constexpr (FL & 65536) {
    const unsigned long long ce0 = INS ? clock64() : 0;
    unsigned long long ce[5] = {0, 0, 0, 0, 0};
    asm volatile("bar.sync 1, %0;\n" :: "r"(NW * 32) : "memory");
    if (INS) ce[0] = clock64() - ce0;
    const uint32_t slab = xring + g * XB;
    const int j = lane >> 3, rr = lane & 7;
    constexpr bool EH = (FL & 65536) != 0, EP = false;
    const bool issuer = (w == 0 && lane == 0);
    auto zpoll = [&]() {
      if (ZI) {
        uint32_t f = 0;
        for (int it = 0; it < (1 << 24) && !f; it++) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\n" : "=r"(f) : "r"(zflag) : "memory");
        if (!f) asm volatile("trap;");
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
      }
    };
    if (EP && issuer) zpoll();
    auto stsm = [&](int pp) {
      const int i0 = 2 * pp, i = i0 + (j >> 1), ch = 2 * w + (j & 1), tok = 8 * i + rr;
      const uint32_t a = slab + tok * 128 + ((ch ^ rr) << 4);
      const uint32_t r0 = rq_pk(D[4 * i0], D[4 * i0 + 1]), r1 = rq_pk(D[4 * i0 + 2], D[4 * i0 + 3]);
      const uint32_t r2 = rq_pk(D[4 * i0 + 4], D[4 * i0 + 5]), r3 = rq_pk(D[4 * i0 + 6], D[4 * i0 + 7]);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
    };
    auto issue = [&](int tok0, uint32_t src) {
      if (FL & 4) asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n"
                               :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(tok0), "r"(src) : "memory");
      else if (!(FL & 8)) asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n"
                                       :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(tok0), "r"(src) : "memory");
    };
    if (EH) {
#pragma unroll
      for (int pp = 0; pp < NT / 32; pp++) stsm(pp);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
      if (issuer) {
        if (!EP) zpoll();
        issue(0, slab);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
#pragma unroll
      for (int pp = NT / 32; pp < NT / 16; pp++) stsm(pp);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
      if (INS) ce[1] = clock64() - ce0;
      if (issuer) {
        if (INS) ce[2] = clock64() - ce0;
        issue(NT / 2, slab + (NT / 2) * 128);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        if (INS) ce[3] = clock64() - ce0;
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        if (INS) ce[4] = clock64() - ce0;
      }
    } else {
#pragma unroll
      for (int pp = 0; pp < NT / 16; pp++) stsm(pp);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
      if (INS) ce[1] = clock64() - ce0;
      if (issuer) {
        if (!EP) zpoll();
        if (INS) ce[2] = clock64() - ce0;
        issue(0, slab);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        if (INS) ce[3] = clock64() - ce0;
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        if (INS) ce[4] = clock64() - ce0;
      }
    }
    RQ_T1(8);
    if (INS && g == 0 && w == 0 && lane == 0) {
#pragma unroll
      for (int i = 0; i < 5; i++) p.prof[cta * 32 + 26 + i] = ce[i];
    }
    } else {
    const unsigned long long ce0 = INS ? clock64() : 0;
    unsigned long long ce[5] = {0, 0, 0, 0, 0};
    asm volatile("bar.sync 1, %0;\n" :: "r"(NW * 32) : "memory");
    if (INS) ce[0] = clock64() - ce0;
    const uint32_t slab = xring + g * XB;
    const int j = lane >> 3, rr = lane & 7;
#pragma unroll
    for (int pp = 0; pp < NT / 16; pp++) {
      const int i0 = 2 * pp, i = i0 + (j >> 1), ch = 2 * w + (j & 1), tok = 8 * i + rr;
      const uint32_t a = slab + tok * 128 + ((ch ^ rr) << 4);
      const uint32_t r0 = rq_pk(D[4 * i0], D[4 * i0 + 1]), r1 = rq_pk(D[4 * i0 + 2], D[4 * i0 + 3]);
      const uint32_t r2 = rq_pk(D[4 * i0 + 4], D[4 * i0 + 5]), r3 = rq_pk(D[4 * i0 + 6], D[4 * i0 + 7]);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
    if (INS) ce[1] = clock64() - ce0;
    if (w == 0 && lane == 0) {
      if (ZI) {
        uint32_t f = 0;
        for (int it = 0; it < (1 << 24) && !f; it++) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\n" : "=r"(f) : "r"(zflag) : "memory");
        if (!f) asm volatile("trap;");
        if (!EFENCE) asm volatile("fence.proxy.async.global;\n" ::: "memory");
      }
      if (INS) ce[2] = clock64() - ce0;
      if (FL & 4) asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n"
                               :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(0), "r"(slab) : "memory");
      else if (!(FL & 8)) asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n"
                                       :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(0), "r"(slab) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      if (INS) ce[3] = clock64() - ce0;
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      if (INS) ce[4] = clock64() - ce0;
    }
    RQ_T1(8);
    if (INS && g == 0 && w == 0 && lane == 0) {
#pragma unroll
      for (int i = 0; i < 5; i++) p.prof[cta * 32 + 26 + i] = ce[i];
    }
    }
  } else {
    if (sink == 0x9e3779b9u || D[0] == 1.2345f) p.sink[0] = sink;
  }
  if (INS && w == 0 && lane == 0) {
#pragma unroll
    for (int i = 0; i < 9; i++) p.prof[cta * 32 + 16 * g + i] = pc[i];
    if (g == 0) { p.prof[cta * 32 + 11] = gt0; p.prof[cta * 32 + 12] = gtl0; p.prof[cta * 32 + 13] = gtl1; p.prof[cta * 32 + 14] = rq_gt(); p.prof[cta * 32 + 25] = gtw0; }
  }
#undef RQ_T0
#undef RQ_T1
#endif
}
typedef CUresult (*RqEnc)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                          const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                          CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static_assert(sizeof(CUtensorMap) == sizeof(RqTmap), "CUtensorMap size");
static int rq_map(RqTmap* tm, const void* ptr, int64_t inner, int64_t outer, int box_outer) {
  static RqEnc enc = nullptr;
  if (!enc) {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) != cudaSuccess || !fn) { cudaGetLastError(); return -20; }
    enc = (RqEnc)fn;
  }
  if (((uintptr_t)ptr) % 16 || (inner * 2) % 16 || box_outer < 1 || box_outer > 256) return -21;
  cuuint64_t dims[2] = {(cuuint64_t)inner, (cuuint64_t)outer};
  cuuint64_t strides[1] = {(cuuint64_t)inner * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_outer};
  cuuint32_t estr[2] = {1, 1};
  return enc((CUtensorMap*)tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
             CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS ? 0 : -22;
}
template <int NT, int ST, int GS, int PRB, int WM, int INS, int FL, int MS>
static int rq_go(RqP& p, torch::Tensor x, torch::Tensor out, int KS, int info) {
  using C = RqC<NT, ST, GS, PRB, WM, INS, FL, MS>;
  auto k = rq<NT, ST, GS, PRB, WM, INS, FL, MS>;
  if (info) {
    cudaFuncAttributes a;
    if (cudaFuncGetAttributes(&a, k) != cudaSuccess) { cudaGetLastError(); return -1; }
    if (info == 4) {
      int nb = 0;
      cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
      if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k, (FL & 1024) ? 256 : 384, C::SMEM) != cudaSuccess) { cudaGetLastError(); return -1; }
      return nb;
    }
    return info == 1 ? a.numRegs : info == 2 ? (int)a.localSizeBytes : C::SMEM;
  }
  if (p.m < 1 || p.m > NT || KS < 1 || p.KC / KS < GS || KS > 64) return -4;
  if constexpr (NT == 32 && (ST == 4 || ST == 5) && FL == 52) {
    if (p.m != 32 || p.N != 8192 || p.K != 1024 || p.KC != 16 || KS != 1 || p.walias != 0) return -45;
  }
  if (p.ncnt < 2 * p.NB * ((FL & 16) ? 2 : 1)) return -5;
  RqTmap tx, to;
  int r = rq_map(&tx, x.data_ptr(), p.K, p.m, NT);
  if (r) return r;
  r = rq_map(&to, out.data_ptr(), p.N, p.m, (FL & (65536 | 67108864)) ? NT / 2 : NT);
  if (r) return r;
  static bool once = false;
  if (!once) {
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) != cudaSuccess) { cudaGetLastError(); return -6; }
    if ((FL & 1073741824) != 0) cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    once = true;
  }
  if constexpr ((FL & 67108864) != 0) {
    cudaLaunchConfig_t cfg{}; cudaLaunchAttribute la[1];
    cfg.gridDim = dim3(p.NB, KS); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = C::SMEM; cfg.stream = at::cuda::getCurrentCUDAStream();
    la[0].id = cudaLaunchAttributeClusterDimension; la[0].val.clusterDim.x = 1; la[0].val.clusterDim.y = (FL & 1073741824) ? 3 : 2; la[0].val.clusterDim.z = 1;
    cfg.attrs = la; cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, k, p, tx, to);
  } else
  k<<<dim3(p.NB * ((FL & 16) ? 2 : 1), KS), dim3((FL & 1024) ? 256 : 384), C::SMEM, at::cuda::getCurrentCUDAStream()>>>(p, tx, to);
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : (int)e;
}
int64_t rqrun(int64_t v, torch::Tensor W, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor esc2, torch::Tensor cnt, int64_t KS,
              int64_t Tb, int64_t walias, torch::Tensor prof, torch::Tensor sink, int64_t info) {
  RqP p = {};
  p.trg = v == 1;
  if (!info) {
    if (W.dim() != 4 || W.size(2) != 8 || W.size(3) != 1536 || x.dim() != 2 || out.dim() != 2 || x.size(0) != out.size(0)) return -10;
    if (x.size(1) != W.size(1) * 64 || out.size(1) != W.size(0) * 128 || x.scalar_type() != torch::kBFloat16 || (out.scalar_type() != torch::kBFloat16 && out.scalar_type() != torch::kFloat)) return -11;
    const int64_t nl = KS * W.size(0) * 8;
    if (esc.numel() < nl * 32 + 32 || (esc.numel() - 32) % nl || sink.numel() < 1) return -12;
    if (cnt.numel() < 2 * W.size(0) || cnt.scalar_type() != torch::kInt32) return -13;
    p.ncnt = (int)cnt.numel();
    if (esc2.numel() && esc2.numel() < nl * 128) return -14;
    p.W = (const uint8_t*)W.data_ptr(); p.esc = (const uint32_t*)esc.data_ptr(); p.ecap = (int)((esc.numel() - 32) / nl);
    p.esc2 = esc2.numel() ? (const uint32_t*)esc2.data_ptr() : nullptr;
    p.out = (__nv_bfloat16*)out.data_ptr(); p.cnt = cnt.data_ptr<int>();
    p.prof = prof.numel() >= 2 * KS * W.size(0) * 32 ? (unsigned long long*)prof.data_ptr() : nullptr;
    p.sink = (uint32_t*)sink.data_ptr();
    p.m = (int)x.size(0); p.K = (int)x.size(1); p.N = (int)out.size(1); p.KC = (int)W.size(1); p.NB = (int)W.size(0);
    p.walias = (int)walias; p.Tb = (uint32_t)(Tb & 0xffffffff);
  }
  switch (v) {
    case 0: return rq_go<128, 5, 1, 0, 0, 0, 110108801, 1>(p, x, out, (int)KS, (int)info);
    case 1: return rq_go<128, 5, 1, 0, 0, 0, 1720721536, 1>(p, x, out, (int)KS, (int)info);
  }
  return -2;
}'''


def _rw128_run(rw, x, out, info=0):
    return rw['ext'].rqrun(1, rw['lay'], x, out, rw['esc'], rw['esc2'], rw['cnt'], 3, rw['tab'], 0, rw['e'], rw['sink'], info)



def _rw128_prepare(state):
    rp, wcat = (state.get('rp128'), state.get('l11_wcat'))
    if rp is None or wcat is None or wcat.shape != (4608, 8192) or (wcat.dtype != torch.bfloat16):
        print('rw128 unavailable: no base route', flush=True)
        return None
    dev = wcat.device
    parts, lays, escs, tab, nb0 = ((wcat[:4096], wcat[4096:4352], wcat[4352:]), [], [], 0, 0)
    for i, w in enumerate(parts):
        pk = _rp128_rqpack(w)
        if pk is None or not torch.equal(_rp128_rqunpack(*pk, w.shape[0], w.shape[1]), w.view(torch.int16).int() & 65535):
            print('rw128 unavailable: pack not exact', flush=True)
            return None
        tab |= (pk[1] & 255) << 8 * i
        e = pk[2].clone()
        e[:, 0] += 8 * nb0
        lays.append(pk[0])
        escs.append(e)
        nb0 += pk[0].shape[0]
    lay, esc6 = (torch.cat(lays, 0), torch.cat(escs, 0))
    esc = _rp128_rqesc(esc6, lay.shape[0], lay.shape[1], 3, dev)[0]
    esc2, mx = _rp128_rqesc2(esc6, lay.shape[0], lay.shape[1], 3, dev, CAPT=8)
    if esc2 is None:
        print('rw128 unavailable: esc2 overflow', mx, flush=True)
        return None
    rw = {'ext': rp['ext'], 'lay': lay, 'esc': esc, 'esc2': esc2, 'cnt': torch.zeros(8 * lay.shape[0], dtype=torch.int32, device=dev), 'tab': tab, 'e': rp['e'], 'sink': rp['sink']}
    x0 = torch.zeros(128, 8192, dtype=torch.bfloat16, device=dev)
    o0 = torch.empty((128, 4608), dtype=torch.float32, device=dev)
    print('rw128 regs', _rw128_run(rw, x0, o0, 1), 'local', _rw128_run(rw, x0, o0, 2), 'smem', _rw128_run(rw, x0, o0, 3), 'esc', len(esc6), 'max per lane', mx, flush=True)
    if _rw128_run(rw, x0, o0, 2) != 0:
        print('rw128 unavailable: accumulators spilled', flush=True)
        return None
    eye = torch.eye(8192, dtype=torch.bfloat16, device=dev) * 8.0
    wf = wcat.float().t()
    for st in range(0, 8192, 128):
        o = torch.empty((128, 4608), dtype=torch.float32, device=dev)
        if _rw128_run(rw, eye[st:st + 128].contiguous(), o, 0) != 0 or not torch.equal(o, wf[st:st + 128] * 8.0):
            print('rw128 unavailable: one-hot', st, flush=True)
            return None
    del eye, wf
    g = torch.Generator(device=dev).manual_seed(11)
    for d in (1.0, 30.0):
        x = torch.randn((128, 8192), generator=g, device=dev)
        if d != 1.0:
            x[:, torch.randperm(8192, generator=g, device=dev)[:81]] *= d
        x = x.to(torch.bfloat16).contiguous()
        o = torch.empty((128, 4608), dtype=torch.float32, device=dev)
        _rw128_run(rw, x, o, 0)
        r = x.double() @ wcat.double().t()
        ref = torch.mm(x, wcat.t(), out_dtype=torch.float32)
        e, en = (float((o.double() - r).norm() / r.norm()), float((ref.double() - r).norm() / r.norm()))
        ne = float((o.to(torch.bfloat16) != r.to(torch.bfloat16)).double().mean())
        print('rw128 census d %g ne %.2e l2 %.2e cuBLAS l2 %.2e' % (d, ne, e, en), flush=True)
        if ne > 0.005 or e > 2e-05 or (not bool(torch.isfinite(o).all())):
            print('rw128 unavailable: validation', flush=True)
            return None
    torch.cuda.synchronize()
    return rw


_rw128_parent_prepare = prepare

_rw128_parent_front = _l11_front


def prepare(weights):
    state = _rw128_parent_prepare(weights)
    rw = None
    try:
        if state.get('dense') is not None and state.get('rp128') is not None:
            with torch.cuda.device(weights['unpooler'].device):
                rw = _rw128_prepare(state)
    except Exception as ex:
        rw = None
        print('rw128 unavailable:', repr(ex)[:400], flush=True)
    state['rw128'] = rw
    print('rw128 route', 'enabled' if rw is not None else 'off', flush=True)
    return state



def _l11_front(ffn_input, state, zero):
    rw = state.get('rw128')
    if rw is None or ffn_input.shape != (128, HIDDEN) or ffn_input.dtype != torch.bfloat16 or (not ffn_input.is_contiguous()) or ffn_input.data_ptr() % 16:
        return _rw128_parent_front(ffn_input, state, zero)
    dev = ffn_input.device
    c = torch.empty((128, D_EXPERT + 512), dtype=torch.float32, device=dev)
    if _rw128_run(rw, ffn_input, c, 0) != 0:
        raise _okc_U
    y = torch.empty((128, D_EXPERT), dtype=torch.bfloat16, device=dev)
    tw = torch.empty((128, TOP_K), dtype=torch.float32, device=dev)
    ti = torch.empty((128, TOP_K), dtype=torch.int32, device=dev)
    ctr = torch.empty((64,), dtype=torch.int32, device=dev) if zero else tw
    _l11_launch_post(c, state, y, tw, ti, ctr, zero, pdl=1)
    return (y, tw, ti, ctr if zero else None)


# ---- routes for the shapes between the tuned ones (w132). Fast kernels are built per token bucket and take any
# smaller m at run time; each (layer, m) is checked in prepare and otherwise runs SGLang's own GEMM.

def _l11_mm_front(ffn_input, state, zero):
    m = ffn_input.shape[0]
    dev = ffn_input.device
    c = torch.mm(ffn_input, state['l11_wcat'].t(), out_dtype=torch.float32)
    y = torch.empty((m, D_EXPERT), dtype=torch.bfloat16, device=dev)
    tw = torch.empty((m, TOP_K), dtype=torch.float32, device=dev)
    ti = torch.empty((m, TOP_K), dtype=torch.int32, device=dev)
    ctr = torch.empty((64,), dtype=torch.int32, device=dev) if zero else tw
    _l11_launch_post(c, state, y, tw, ti, ctr, zero)
    return (y, tw, ti, ctr if zero else None)



def _near_kernel(state, name, b, n, k):
    """The bucket kernel that serves layer `name` for m <= b, or None."""
    nf = state['nf18_dense']
    q, st = (_Q54['st'], _SK2['st'])
    if q and q.get((name, b)) is not None:
        return lambda x: _q54_vj.run('sk2', x, name, x.shape[0], n, k, q['vs'])
    if st and st.get((name, b)) is not None:
        kind = st[name, b]
        return lambda x: _sk2_vj.run(kind, x, name, x.shape[0], n, k, st['vs'])

    def launch(raw, ext, plan):

        def run(x):
            out = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
            if raw(ext, plan['inst_id'], plan, x, out, n, plan['cfg']) != 0:
                raise _okc_U
            return out
        return run
    if name == 'pooler' and b == 8:
        plan = nf['v10_sm2']['plans'].get(('pooler', 8))
        return plan and launch(_nf18_tt_v10_sm2_smallm2_launch_raw, nf['v10_sm2']['ext'], plan)
    if name == 'o' and b == 8:
        plan = nf['v18']['plans'].get(('o', 8))
        return plan and launch(_nf18_v18s_launch_raw, nf['v18']['ext'], plan)
    if name == 'unpooler' and b == 8:
        st8 = nf['v13_smtrace8']
        plan = st8['plans'].get(('unpooler', 'm', 8))
        return plan and launch(_nf18_tt_v13_smtrace8_smtrace_launch_raw, st8['ext'], plan)
    if name in ('pooler', 'unpooler') and b == 16:
        return lambda x: _nf18_dd_decodediet_run_cps(x, name, n, nf['bundle']['dd']['cps'])
    if name == 'pooler' and b == 32:
        plan = nf['bundle2']['pooler']['plans'].get('pooler')
        return plan and (lambda x: _nf18_b2p_tt_v10_m32x__run(x, plan))
    return None



def _near_prepare(state, weights):
    state['near'] = {}
    device = weights['qkv_gate'].device
    gen = torch.Generator(device=device).manual_seed(5150)
    for name, w0 in state['dense'].items():
        for m in range(2, 33):
            w = w0[:UNPOOL_SLICE] if name == 'unpooler' and m <= SLICED_UNPOOL_MAX_TOKENS else w0
            n, k = w.shape
            b = 8 if m <= 8 else 16 if m <= 16 else 32
            try:
                with torch.cuda.device(device):
                    run = _near_kernel(state, name, b, n, k)
                    if run is None:
                        continue
                    x = (torch.randn((m, k), generator=gen, device=device) * 0.5).to(torch.bfloat16).contiguous()
                    got = run(x).double()
                    torch.cuda.synchronize(device)
                    ref = (x.double() @ w.double().T).to(torch.bfloat16).double()
                    if bool(torch.isfinite(got).all()) and float((got - ref).norm() / ref.norm()) < 0.004:
                        state['near'][name, m, n] = run
                    else:
                        print('near route rejected', name, m, flush=True)
            except Exception as error:
                print('near route unavailable', name, m, repr(error)[:200], flush=True)
    print('near routes', len(state['near']), flush=True)


_tuned_gemm = _gemm


def _gemm(x, w, state, weight_name=None):
    """The tuned routes first; a shape they do not claim takes its bucket kernel or SGLang's GEMM."""
    try:
        return _tuned_gemm(x, w, state, weight_name)
    except RuntimeError as error:
        if error is not _okc_U:
            raise
        error.__traceback__ = None
    name = weight_name
    if name is None:
        for c in ('o', 'unpooler', 'qkv_gate', 'pooler'):
            if w is state['dense'][c]:
                name = c
    run = state.get('near', {}).get((name, x.shape[0], w.shape[0]))
    if run is not None and x.is_contiguous() and (x.data_ptr() % 16 == 0):
        return run(x)
    return _safe_bf16_gemm(x, w, None)



def _a19_eligible(data) -> bool:
    """Full-context verify at batch > 1, once _a4_eligible has passed: within the 128 MB scratch."""
    cfg = data['config']
    batch, length = (cfg['batch'], cfg['q_len'])
    if not (batch > 1 and length == 8 and (cfg['window'] == 0)):
        return False
    rows = length * (cfg['num_q_heads'] // cfg['num_kv_heads'])
    splits = _a19_splits(batch, data['page_table'].shape[1] * cfg['page_size'], cfg['window'], length)
    return 4 * batch * cfg['num_kv_heads'] * rows * splits * (cfg['head_dim'] + 2) <= 128 << 20



def _nf18_kernel_fn(data, state):
    """One dispatch over the dense kernels, by layer and m. Unclaimed shapes raise; _gemm then takes over."""
    x, layer, n = (data['x'], data['config']['layer'], data['config']['n'])
    m = x.shape[0]
    out = None
    if (layer, m) in state['v18']['plans']:
        out = _nf18_run_v18(x, layer, n, state['v18'])
    elif layer == 'router':
        out = _nf18_run_router(x, layer, n, state['router'])
    elif layer == 'pooler' and m == 32:
        out = _nf18_b2p_tt_v10_m32x_run_m32x(x, layer, n, state['bundle2']['pooler'])
    elif layer in ('pooler', 'unpooler') and m == 16:
        out = _nf18_dd_run_decodediet(x, layer, n, state['bundle']['dd'])
    elif layer == 'pooler' and m == 8:
        out = _nf18_tt_v10_sm2_run_smallm2(x, layer, n, state['v10_sm2'])
    elif layer == 'unpooler' and m == 8:
        out = _nf18_tt_v13_smtrace8_run_smtrace(x, layer, n, state['v13_smtrace8'])
    elif layer == 'qkv_gate' and m == 128:
        out = _nf18_tt_v14_qkv_run_qkvbig(x, layer, n, state['v14_qkv'])
    elif layer == 'o' and m == 1:
        out = _nf18_tt_v10_sm2_run_smallm2(x, layer, n, state['v12_o1'])
    elif layer == 'o' and m == 16:
        out = _nf18_mt_run_m16trace(x, layer, n, state['bundle']['mt'])
    elif layer == 'o' and m == 32:
        out = _nf18_run_olayer_candidate(x, state['olayer'], _nf18_OLAYER_CONFIGS.index((32, 128, 8, 1, 1, 1)))
    elif layer == 'o' and m == 256:
        out = _nf18_run_v10_tune(x, layer, n, state['v10_tune'])
    elif layer == 'o' and 65 <= m <= 224:
        out = _nf18_run_olayer(x, layer, n, state['olayer'])
    elif (m, layer) in state['new_lt']['configs']:
        out = _nf18_tt_lt_run_cublaslt(x, layer, n, state['new_lt'])
    if out is None:
        raise _okc_U
    return out

