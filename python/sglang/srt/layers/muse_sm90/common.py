"""Shared helpers of the Muse Spark fast paths: the registered stock-path switches and the PDL launch arguments.
Importing this module does not touch CUDA."""

from sglang.srt.environ import envs

RMS_EPS = 1e-5

# The names SGLANG_MUSE_SPARK_STOCK_PATHS accepts, one per fast path.
STOCK_PATH_TOKENS = ("xmhold", "attn", "route", "dense", "experts", "bf16_experts", "prefill_experts", "token_shard",
                     "pu_shard", "finalize", "sched", "sp2", "dflash_proj", "lastlayer", "hicache_stage",
                     "verify_norm", "prefetch", "ep_balance", "plookup", "epbalv", "draftfast", "layerbound2",
                     "tree8", "xsched", "fa3plan", "turn2k", "lastattn", "taplocal", "lastfloor", "bf16route",
                     "layerbound3", "spentry", "ceag", "nwaist", "nwstream", "quantum", "a2a", "a2arecv", "warmsp",
                     "warmnw", "cestag", "lastchunk", "yxs", "dwarm")

_STOCK_PATHS: dict[str, bool] = {}


def stock_path(token: str) -> bool:
    """Whether SGLANG_MUSE_SPARK_STOCK_PATHS turns the fast path `token` off (it lists `token` or "all"), so the
    stock path must run. The switch is read once per token."""
    off = _STOCK_PATHS.get(token)
    if off is None:
        if token not in STOCK_PATH_TOKENS:
            raise KeyError(f"unknown Muse Spark fast path {token!r}")
        names = {name.strip() for name in envs.SGLANG_MUSE_SPARK_STOCK_PATHS.get().split(",")}
        off = _STOCK_PATHS[token] = "all" in names or token in names
    return off


def __getattr__(name: str):
    # `_PDL_KW`: the build and launch arguments of the kernels that take USE_PDL. It needs the device, so it is
    # resolved at first use and not when this module is imported.
    if name != "_PDL_KW":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from sglang.kernels.jit.utils import is_arch_support_pdl

    kwargs = globals()[name] = {"USE_PDL": True, "launch_pdl": True} if is_arch_support_pdl() else {}
    return kwargs
