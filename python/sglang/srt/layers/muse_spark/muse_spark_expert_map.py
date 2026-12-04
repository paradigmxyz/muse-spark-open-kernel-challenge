"""Which GPU holds which routed expert of Muse Spark under EP8, per NVFP4 layer.

A decode step waits at each MoE layer's all-reduce for the rank with the most active
experts, and part of that imbalance is static: a layer's popular experts can share a
rank. The table trades experts between ranks, from checkpoint order (expert e on rank
e // 32); it was fitted on routing dumps of generic traffic only. The router and its
top-k are unchanged: the routing op renames each chosen expert to its slot (rank r
holds slots 32 r to 32 r + 31) and each rank loads the experts of its slots, so only
which rank sums which route changes.
"""

from __future__ import annotations

import functools
import logging
from typing import Dict, List, Optional

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# layer -> checkpoint expert ids, read two at a time: each pair trades ranks, in order.
_LAYER_SWAPS = {
    1: (37, 245, 170, 244, 209, 243),
    2: (11, 56, 62, 94, 147, 206),
    3: (22, 57, 29, 101, 6, 227, 23, 231, 92, 158, 88, 200, 105, 163),
    4: (41, 215, 66, 189, 112, 177),
    5: (75, 241, 106, 244, 129, 171, 139, 237),
    6: (7, 167, 31, 189, 2, 202, 32, 108, 33, 152, 78, 96),
    7: (11, 248, 32, 117, 49, 119, 35, 208, 72, 210, 137, 171),
    8: (4, 135, 35, 66, 60, 211, 36, 225, 41, 245, 86, 169),
    9: (1, 172, 39, 123, 71, 239, 131, 161, 134, 196, 149, 203, 159, 211),
    10: (52, 133, 36, 188, 70, 117),
    11: (27, 79, 72, 212, 97, 144, 136, 251, 163, 224, 165, 225, 195, 254),
    12: (35, 71, 44, 73, 43, 132, 80, 249, 149, 216, 129, 247, 164, 236),
    13: (13, 203, 38, 233, 41, 249),
    14: (12, 217, 18, 241, 39, 180, 51, 188, 94, 118, 143, 246),
    15: (8, 140, 10, 243, 61, 134, 70, 185, 93, 187, 115, 248),
    16: (11, 141, 0, 173, 39, 95, 156, 177, 157, 246),
    17: (27, 55, 11, 164, 75, 115, 97, 129, 105, 130, 138, 253),
    18: (20, 88, 0, 209, 80, 142, 101, 190, 129, 213),
    19: (12, 215, 3, 241, 46, 93, 105, 226, 146, 162),
    20: (7, 49, 20, 177, 22, 187, 40, 199, 72, 98, 105, 154, 134, 192, 135, 200),
    21: (72, 202, 69, 229, 101, 177, 141, 183, 164, 255),
    22: (9, 94, 60, 176, 110, 131, 136, 201, 172, 236),
    23: (29, 229, 51, 134, 56, 140, 41, 227, 64, 107),
    24: (22, 121, 4, 143, 54, 244, 147, 179, 183, 213),
    25: (11, 118, 35, 180, 175, 232, 200, 230),
    26: (2, 140, 20, 153, 78, 134, 150, 240),
    27: (36, 141, 51, 142, 65, 136, 73, 145, 111, 234, 164, 243),
    28: (90, 143, 69, 160, 107, 193),
    29: (8, 163, 17, 189, 62, 151, 38, 165, 43, 174, 89, 142, 115, 182, 127, 203,
         191, 227),
    30: (19, 226, 39, 166, 43, 231, 138, 223),
    31: (25, 74, 48, 69),
    32: (11, 117, 35, 137, 55, 206, 142, 204, 182, 251),
    33: (0, 80, 37, 132, 56, 178, 51, 239, 68, 232, 71, 243),
    34: (12, 186, 56, 77, 80, 228, 109, 147, 117, 194, 143, 255),
    35: (7, 163, 56, 200, 70, 171, 79, 177, 93, 203, 91, 233, 134, 169, 139, 175,
         151, 231, 158, 235),
    36: (26, 51, 16, 225, 36, 91, 61, 95, 60, 209, 173, 208),
    37: (7, 160, 59, 192, 61, 202, 118, 153),
    38: (8, 160, 65, 106, 91, 113),
    39: (16, 35, 7, 113, 54, 77, 85, 98, 102, 129, 127, 137, 149, 206),
    40: (62, 74, 38, 245, 52, 254, 64, 202, 151, 208),
    41: (16, 130, 13, 219, 71, 167, 196, 236, 214, 252),
    42: (24, 63, 8, 161, 11, 175, 39, 247, 72, 158, 179, 194),
    43: (1, 210, 18, 224, 98, 162, 142, 249),
    44: (26, 187, 118, 230, 128, 166, 137, 169, 134, 204),
    45: (24, 176, 56, 96, 57, 107, 76, 200, 136, 188, 156, 234),
    46: (5, 154, 29, 187, 59, 155, 62, 165, 175, 240),
    47: (83, 227, 116, 173),
    48: (47, 132, 76, 168, 66, 209, 121, 130, 99, 251),
    49: (41, 97, 95, 253, 176, 230),
    50: (13, 161, 39, 195, 46, 209, 75, 149),
    51: (21, 173, 220, 236),
    52: (17, 63, 0, 192, 106, 172, 122, 206, 101, 225),
    53: (21, 110, 0, 154, 72, 170, 55, 125, 125, 197),
    54: (22, 59, 2, 81, 1, 130, 58, 193, 93, 205, 127, 225),
    55: (15, 46, 30, 150, 5, 187, 49, 83, 35, 229, 67, 183, 164, 219),
    56: (1, 69, 61, 110, 74, 240, 134, 167, 193, 246),
    57: (71, 183, 101, 238, 111, 255, 142, 161),
    58: (14, 173, 42, 96, 60, 101, 157, 178),
    59: (9, 190, 138, 173, 152, 181),
    60: (31, 77, 56, 142, 61, 184, 157, 199),
}

# layer -> ranks 0 to 7 in turn, each its six most active experts on generic traffic,
# hottest first: base-32 digits (0-9, a-v), positions among the rank's experts by
# ascending id. They take the rank's first slots, which bank_experts copies.
_LAYER_HOT: Dict[int, str] = {
    1: "q6jgt3 hpdvl3 cs641h tfpkv5 jus8a6 9pbvsc vhurb0 k54n3u",
    2: "sgpr6h v5o0rc clme5i d8q15e v35tbu 2on31h de3tsn v5dk3c",
    3: "ojkd80 cph0kd 5896e3 08oe6k 0cas8f p5fji8 10gmol 1i0a4s",
    4: "jv6ar5 vac9fu v9oeh0 p8v0fk c985ma 834dlt 65tma8 3nogdj",
    5: "gnkpl4 uklnad p54k79 tkec15 4goerk 0nid7p k0ei2j 0gs28i",
    6: "5qg7pa 2mvuo0 ev3o5h 2rco53 q7npk6 0163og 0bpnsu 3lqmpc",
    7: "lv4skm m4rach grejuf 0dimo9 7j2buh 0ljf9e jv04m1 8ntdcp",
    8: "vtf8u1 715hi4 vc30tr gfkvh7 adopcm 4j62ep her10g 0g1kt6",
    9: "9rjsge 1l5q9h 5srhmg ur0589 mq4eb6 0tm172 102kip 07pmas",
    10: "kao8tu 7qhe3k bhueft 0n74hi 059nbj r20imk b9o6ht 9801rq",
    11: "cknm39 5mials 8vjmbi cvbps9 sqof8c b1ah04 21rsj6 e1230u",
    12: "imdejv hm3q2l qv05o9 18e9rd hvqjb0 1ub4dg 4panm2 c4e8hj",
    13: "2tmirp 6bjpq9 lu5i4m enui1g 76c024 1ghki5 0tmjnp e91i4r",
    14: "2h14be vron2s m5hpfn 45lson okp4td f38hjk 0sg37h 10f2qm",
    15: "vp0luq vboj9r kt647d vutsgn ham392 01635l pdrelf p5kgrj",
    16: "3te810 mka5hi c0dhs2 kfe4gj uvq052 fr9avi 6bup3c bi85ga",
    17: "hpsjnt pn0fdi h4tv1u f3orbe v1028s dt1025 6prqs8 neci16",
    18: "su4lcv 6cb4sd 1kcgi7 jvbsq4 t0vogh 5emt7i m8cfqp 0bpane",
    19: "o78iqd 6h2vsj 6rib2t gtje4k 48l92n m0s8vf h5l1i9 0qm1hi",
    20: "ui421v n687fd e0a1mf v7f30a n6m82j 3mksqu 19q0u2 qr0j3p",
    21: "bo4k9r n6dpuo 9mv56u fargsu f15l4j v120ta ui4k5t h2fu4t",
    22: "m5h024 46idrh a4g5o9 jk4tm5 0vlpsh vld57g 4rbq9k rqt9hb",
    23: "2f7qm1 erpkfg 082lh4 4o90l6 0f26ev odp1g8 i6bclt 106vqb",
    24: "gaj7ol s4kvji 5cfdj4 0bltp7 79umlt 0vtfnb kmj1e8 l8cgt6",
    25: "o402ha vsug2b u1c74p 0b1r2s tgl7vi 4ebno8 587cq2 0b15gp",
    26: "gkfcpn m3h0en kn1gio adt512 0v2k1f tb9214 bnfd1p lamfgi",
    27: "cdilgp vcup31 ui9t2h 7pg8vh vrflcj vagf9i rm285g v2l43p",
    28: "6l0tfv 8g1ev7 vfukdn cdaj53 2v5dh9 pg6rqt 0s4kbn vm6o01",
    29: "5c07up sua9mc dvuom1 v9l0ue i73jam ut6l5d d7asc9 l105rv",
    30: "vqldf8 6vu5dm bpr579 o9vau0 k12s5b s9v48f ah70p5 psmktv",
    31: "1lbegq j48ila 10nmr5 nf1q67 ihjsfq pomft3 grp80i fuol0q",
    32: "kdnval gu18io q0vnjk 0ptgse 2egsok v46o8q 1qgtk3 q1un90",
    33: "pij6ag uv6p9e ov95et n70kei 1afmc8 1cav58 c0eud7 mpijtg",
    34: "htck9o hsgpt7 vtmsj0 nes184 0crveh 0sil1c b0l1oh v9ftpk",
    35: "jmsr9u okbj9d 2ib3e0 utskna cim1fk 32410n 8u1okq 920h1f",
    36: "c9s8nq tuv0c4 p48qcv ubtp5l 0admer vr2936 ghvus4 0olvsi",
    37: "92nmld 9vudkg qr2mst vil1q9 rs6aft 0qm3u5 f2rnod 2ovp4m",
    38: "6s2tj5 5hor0p vj63au itfg2s fhpole u0l45n 5s2hg0 fo2pcj",
    39: "ur3hv4 obp9ac l0evrf on5kmf vb01at md3g7r mqs3h2 mhe5d6",
    40: "uer0a2 tvucql rbnkd0 b3fe5n sfg0m1 6n4jat 0k1cvm 9sdb8a",
    41: "vqucg7 brim47 v9oge2 iteumf 1fe4md 6vcgrk 4dgsho 0jcb1p",
    42: "tevrju c97doe t6cvkb a8stbq qlatkd n7gtra 0u1pgl gli0h8",
    43: "uv0dqr lkg20v tfsg0b ka35fh ab0ve4 0j3h6d hir19d eqrt7j",
    44: "r2a1t3 cdtl6b 8ohsl7 921oip jlkbos 01j2pf gek9n6 q4sfir",
    45: "0vuhb1 2vdegn k90h5f 38o9ml auvmb1 9e86qc 1hqedr 1pl39a",
    46: "eil6br 316t5q qcj6m1 5oq0b7 10378c 1ve0sj hbr26q jtprv1",
    47: "8j9a7v 8uo4d6 v0oqsm gl5vs6 d9341h kh4nbj 3hb1nr k7lut9",
    48: "d84blf kvjmg9 pnbat8 veuilk bimkju eu7jf5 08e3rd 10rgt7",
    49: "eoghcq gn3dpq ghdf65 0j6vf1 9isgd7 f8db91 gc31re 013imr",
    50: "vmebsl 7ob1c9 8veu3h e6bq8t 6c5u2o bv8p6r 1p0ef7 ufq0hd",
    51: "72otar 0uls6o bp42s8 v5hblg goikc9 0oj86u vtuo19 fl3bqj",
    52: "usrkvl udq8i9 l3sf6i vtu6lb 5j7b6d 5rvltg r3f24q 765c9u",
    53: "u5krli ahr59t v270p3 p3cl49 j9oa8m e6rqlg 0crk8s hublac",
    54: "a74i1j vq3ika ocl0ds oepfn3 cbj0fe fcnsuv q7i6eh 8nhgav",
    55: "4ad3e0 0cluvj 7h3q69 r9apmo jgtb37 01kgsc k7hupi 5ndolr",
    56: "tc25gu k04pfg v610fl 40tvej vbouje rdhcei vc5lns qf4spl",
    57: "cq4sr8 ipom72 74jnph vhu637 sl6bte 0smu5v jum28d 648kud",
    58: "2bvd3k vu2qm1 nagup5 6te2kj v06fqe q5oapu ibg8j6 rme0gc",
    59: "i8gv3t jtei70 lqtdba 6a0fbn ujrvt6 o47udp mf1qn3 lfjump",
    60: "0cfgsu vua03r 026gks h1mkd8 tguna5 gsd4to vhgfl0 avp1nu",
}


@functools.lru_cache(maxsize=None)
def _hot_positions() -> Dict[int, List[List[int]]]:
    """The well-formed entries of _LAYER_HOT, parsed; none when switched off."""
    table = {}
    if _LAYER_HOT and envs.SGLANG_ENABLE_MUSE_SPARK_HOT_EXPERT_COPIES.get():
        digits = "0123456789abcdefghijklmnopqrstuv"
        for layer, text in _LAYER_HOT.items():
            ranks = [[digits.find(c) for c in group] for group in text.split()]
            if len(ranks) == 8 and all(
                len(set(p)) == len(p) == 6 and min(p) >= 0 for p in ranks
            ):
                table[layer] = ranks
    logger.info(
        "Muse Spark EP8 copied experts: each rank's hottest first in %d layers.",
        len(table),
    )
    return table


def slot_experts(layer: int, num_experts: int, ep_size: int) -> Optional[List[int]]:
    """The checkpoint expert in each slot of ``layer``, or None for checkpoint order;
    rank by rank, the hot experts of _LAYER_HOT first, then ascending id."""
    swaps = _LAYER_SWAPS.get(layer)
    if swaps is None or (num_experts, ep_size) != (256, 8):
        return None
    if not envs.SGLANG_ENABLE_MUSE_SPARK_EXPERT_MAP.get():
        return None
    rank = [e // 32 for e in range(256)]
    for x, y in zip(swaps[::2], swaps[1::2]):
        rank[x], rank[y] = rank[y], rank[x]
    slots = sorted(range(256), key=lambda e: (rank[e], e))
    hot = _hot_positions().get(layer)
    if hot is None:
        return slots
    order = []
    for r, first in enumerate(hot):
        own = slots[32 * r : 32 * r + 32]
        rest = [e for i, e in enumerate(own) if i not in first]
        order += [own[i] for i in first] + rest
    return order


def bank_experts(slots: Optional[List[int]], rank: int, replicas: int) -> List[int]:
    """The checkpoint expert in each bank slot of ``rank``: its 32 slots (of ``slots``,
    else checkpoint order), then a copy of slot i of rank (rank - 1 - i) % 8 for each
    i < replicas, whose host the decode expert kernel picks per batch (assign_hosts)."""
    slots = slots or list(range(256))
    copies = [slots[32 * ((rank - 1 - i) % 8) + i] for i in range(replicas)]
    return slots[32 * rank : 32 * rank + 32] + copies
