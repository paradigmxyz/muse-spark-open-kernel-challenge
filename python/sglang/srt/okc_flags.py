import os
# Frozen code defaults; an environment variable of the same name overrides any of them.
FROZEN_DEFAULTS = dict(
 OKC_S2="1",
 OKC_H1="1",
 OKC_K2="1",
 OKC_K2_NORM="1",
 OKC_K2_ATTN="1",
 OKC_ATTN_OKCK="1",
 OKC_ATTN_OKCK_B1_FA3="0",
 OKC_R1="1",
 OKC_R1_POOL="1",
 OKC_P3="1",
 OKC_DENSE_OKCK="1",
 OKC_AR_NOCOPY="1",
 OKC_D2U="1",
 OKC_MOE_OKCK="1",
 OKC_D2U_SHADOW="1",
 OKC_FULL_SP="1",
 OKC_SP_TAIL_RS="1",
 OKC_SP_TAIL_FP32="0",
 OKC_D2U_DIRECT_FINALIZE="1",
 OKC_D2U_TIGHT_WORKSPACE="1",
 OKC_D2U_FUSE_INIT="1",
 OKC_S0="1",
 OKC_INCR_TOK="1",
 OKC_PREFILL_ATTN="1",
 OKC_PAIR="1",
 OKC_DRAFT_SKIP="1",
 OKC_D2U_KORDER="2",
 OKC_SKIP_TAIL="1",
 OKC_DFLASH_SP="1",
 OKC_DFLASH_FC_COL="1",
 OKC_SP_TOPK="1",
 OKC_FULL_SP_MIN="2048",
 OKC_O_REPLICATION="0",
 OKC_PAIR_OCOMM="1",
 OKC_DKV="2",
 OKC_MEM_EXTRA_GB="-1.5",
 OKC_SWA_RESERVE_REQS="11",
 OKC_ADMIT="3",
 )
def get(name: str) -> str:
 override = os.environ.get(name)
 return FROZEN_DEFAULTS[name] if override is None else override
DWIN = [0]
def dskip_rows(b):
 # OKC_DRAFT_SKIP: per request, the leading rows of this prefill pass that lie DWIN or more before the prompt end; the draft never reads their KV. None: keep all.
 w = DWIN[0]
 if not w or get("OKC_DRAFT_SKIP") not in ("1", "2") or b.forward_mode.name != "EXTEND" or b.return_logprob or getattr(b, "decoding_reqs", None) or len(b.reqs) != len(b.extend_lens):
  return None
 if getattr(b, "input_embeds", None) is not None or any(r.multimodal_inputs is not None for r in b.reqs):
  return None
 return [max(0, min(e, len(r.full_untruncated_fill_ids) - w - p)) for r, p, e in zip(b.reqs, b.prefix_lens, b.extend_lens)]
def dskip(b):
 s = dskip_rows(b)
 return bool(s) and s == list(b.extend_lens)
def init_native_defaults() -> None:
 os.environ.setdefault("OKC_H1", get("OKC_H1"))
