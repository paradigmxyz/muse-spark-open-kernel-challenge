# okc serving piece 5: expert placement across the EP ranks (SGLANG_OKC_EP_SWAPS). Ours (Prasanna Gautam, team
# prasincs), Apache-2.0.
#
# Stock gives rank r experts 32r..32r+31 of each layer. Routing is uneven (median busiest-rank load 1.52x the mean on
# 13K-token prompts), and the other ranks wait for the busiest one at the next collective. Each layer below lists up
# to 8 pairwise swaps (a, b as 2-byte hex), chosen from routing counts that stock 297e54fd produced on a fixed text
# (excerpts of SGLang's own source, 4 prompts, ~54K tokens; tools/serving/expert_swaps.py in the okc repo): busiest
# rank 1.52x -> 1.17x the mean on held-out prompts. Weights, routes and routing weights are unchanged; only which rank
# computes an expert, so a route's term joins another rank's FP32 partial before the cross-rank sum.
import torch

from sglang.srt.environ import envs

_SWAPS = """
e8aedf4ef40a39b3cc695493e2980548
92d14c3988d57618f53542b99bb5c85b
77a01d5b7a9c6dad7a27e9c15cb00f7f
0d9300470339ad8215fec0421d3ae476
9fc382297600a7ed6a3f09578de399ad
16ed9524b15f17ff7438c18d78563718
755d16446eb81122788fa8e70f4c2f7b
d95bf313d145b777c889e54fb3085fc2
bf89d61efc58609435ae7c1d84c8e853
d5b38359b566df5e36f25f075e89ec76
279527e2f4a9e385f35834adfc88fa5d
91d6885fbd33f1692d0aba32b9132e60
7d2cb353e82dc678360cc51ffb297f4e
18c95285d2fb56a20a6fd2344992e3aa
5268b5c55c9157dd9cbe2fed7d1c24cd
e6b2c03de059147b802b49bb597e4d0a
f4c0bc6bfc410c27a7cd6626bd17cb4f
72301d81712fa88c6b532ed16cfb56f8
d29d37f3590aa011b278028940291cce
6c956a175a287a8d40ed2613b1757590
cd9c51e9c6963d1642ef28a5d38d1362
782af516ca9f492f6e08f035b5416897
9f4d86e6752dd60a5a6c65b95b8c3bfb
297b539b3ebc9e698e79d2ec5ead81cd
44fd91a42d0d63cd9fb62e153faa048e
69461c99ca4b22b884ea037a38fec214
fe8c0ac9e774b558fbc5048e314312af
a8499dfbb64614a2ab4500272d8d04f1
e345a1c6f06da52d0e81ee4c76e53058
a4c0f64e9ec56d46360ab7676e8402da
ff02f568f40725968c66edc931a50f8e
27024c7d96bb3dc3e05d3b74d0b84736
ed412289d265fe6da4dde3407d9c460e
00527487f832c2591e42a19ecd244be7
91bdff63e5ca765ea988112881dda3fa
26a94ec02a624c0586f128c8f5825879
114aa31b48e54e375eeb50388ddb45ec
64ac2dd35c8872e3cfa259bc118137e1
790a2d428aeccdad690f26f03847f9bf
26b4250772c929144fb1c7e17b9606c1
177499e14029027f8e43ca3e64e847a1
85ec9461b04c9203cde223625bae2a02
a671d60bbe53d1933ff56d0b703ccb9a
a7076c28975704cb07da6d8317ef61e5
629447e2be207eeed180025be4163c51
7f4b11397c40ef23c495cf6d8915b6c5
7aa53a8bd11e59a87b82f83886d86042
b4e0ca2da30d8c614c0938859fdf27b7
46f7763ccb088fe159bfcf35076d9cb9
3b50f72fedd24d950db33177fc8ed62e
265cbbf8ca8e225069f501ac7c11feb5
20de1d7d96a6593b9f1aa97cdfe44c83
82eaa47f00c08545bb5b7c9106e12777
d3158621d844f10b6a356cb01cb9db6d
3978be16ace2084ada477be896bc0f23
cee67a187ea7c7370483eb5be3bc587c
f6cbc475c24ade82cbc42d401546526b
866b1a4729b7ff6f9d17d070f3a6847b
43648fb43107547fe98c53b97108d22d
c38eabeb581c7ae4adc58b257d02d24e
f943593f402542799b7b5438af114a35
567e052199ce54be7af53b44197543eb
"""


def local_experts(layer: int, rank: int, world: int, num: int):
    """Global ids of the experts this rank holds in `layer`, or None for stock's contiguous block."""
    lines = _SWAPS.strip("\n").split("\n")
    if not envs.SGLANG_OKC_EP_SWAPS.get() or (world, num) != (8, 256) or layer >= len(lines) or not lines[layer]:
        return None
    layout = list(range(num))
    where = list(range(num))
    pairs = bytes.fromhex(lines[layer])
    for a, b in zip(pairs[0::2], pairs[1::2]):
        ia, ib = where[a], where[b]
        layout[ia], layout[ib] = b, a
        where[a], where[b] = ib, ia
    local = num // world
    return torch.tensor(layout[rank * local:(rank + 1) * local], dtype=torch.long)
