# SPDX-SnippetBegin
# SPDX-License-Identifier: Apache-2.0
# SPDX-SnippetCopyrightText: Copyright the okc-kernels authors (gauravjain14)
# SPDX-SnippetComment: host side of muse_moe_w4a16/11_cold_start_end_chain_item_loop/build.py (build i4) from
#   gauravjain14/muse-okc-submissions, commit 30a2bcf. Changes: switches the judged source bakes are evaluated
#   (constants below); one weight layout per layer (his wc13_6 / wc2_6 stage blocks, or his 8-bit wc13 / wc2 when
#   a block scale does not fit the 6 bits) replaces his seven, every kernel reads it (see _cuda_src.py); a kernel
#   the local toolchain spills is left out and its batch sizes run as launches of a smaller size (module); the
#   one-token kernels, 5-bit scales, MOE_F16 blocks, tensor maps, trace buffers and the PyTorch path are gone (one
#   token runs as two, batches past 512 tokens in 512-token chunks); 8-bit scale bytes are the scale stock Marlin
#   applies (marlin_scale_bytes); the per-call scratch is one set per device shared by every layer.
"""Host side of the milestone-11 NVFP4 expert kernels: weight layouts, kernel configs and launches."""

import ctypes

import torch

from sglang.kernels.ops.moe.muse_spark_m11._cuda_src import CUDA_SRC

H = 4096
I = 4096
TOPK = 8
NLOCAL = 32
MAX_M = 512
NS_MAX = 4
CTR_WORDS = 16384
SMEM_MAX = 232448
GATHER_MIN = 4
WG4 = True
BLK = 35840
BLK8 = 36864
PAR_OFF = 65536
WPA_SCR_WORDS_PER_SM = 64 * 1040 // 4

BUCKETS = [
    (1, (2, 1, 1)),
    (8, (4, 1, 1)),
    (16, (4, 2, 1)),
    (32, (8, 4, 1)),
    (64, (8, 4, 1)),
    (MAX_M, (8, 8, 1)),
]


def _has_wg(rw, nt):
    return rw == 8 and nt >= (4 if WG4 else 8)


def _s6_cfg(rw, nt, mw, s6):
    if not s6 or (rw == 2 and nt == 1 and mw == 1):
        return False
    if rw == 8 and nt >= 4:
        return True
    return rw == 4


def _stage_bytes(rw, nt, mw, s6):
    kw = 8 // rw
    rgs = 2 * rw
    wb, sb = rgs * 2048 * kw, rgs * (192 if _s6_cfg(rw, nt, mw, s6) else 256) * kw
    xb = 8 * nt * (256 * kw * 2 + 16)
    if _has_wg(rw, nt):
        return (wb + sb + max(xb, 8 * nt * 512) + 1023) // 1024 * 1024
    return (wb + sb + xb + 127) // 128 * 128


def _wpa_bufb(rw, nt, mw):
    if rw != 8:
        return 0
    if nt == 4:
        return 16384 if mw == 1 else (15360 if mw == 2 else (13312 if mw <= 4 else 0))
    if nt == 8:
        return 13312 if mw <= 8 else 0
    return 0


def _smem_bytes(rw, nt, ns, mw, s6):
    kw = 8 // rw
    t = 8 * nt
    maxp = mw * 32 * 8
    maxt = 32 + maxp // t
    route = (32 * mw * 8 + maxt * 16 + maxp * 3 + 127) // 128 * 128
    red = (kw - 1) * rw * 1024 * nt
    nw1s = 16384 if nt == 1 else 0
    if rw == 4 and nt == 1 and mw == 1:
        nw1s += 2 * ((2 * 8 * 132 * 4 + 48 + 127) // 128 * 128)
    zpad = _wpa_bufb(rw, nt, mw)
    return (1024 + route + (2 * red + 127) // 128 * 128 + 1023) // 1024 * 1024 + ns * _stage_bytes(rw, nt, mw, s6) + nw1s + zpad


def _mw(M):
    return 1 if M <= 32 else (2 if M <= 64 else (4 if M <= 128 else (8 if M <= 256 else 16)))


def kernel_cfg(M, s6):
    for bound, (rw, nt, ks2) in BUCKETS:
        if M <= bound:
            break
    mw = _mw(M)
    ns = NS_MAX
    while ns > 2 and _smem_bytes(rw, nt, ns, mw, s6) > SMEM_MAX:
        ns -= 1
    return rw, nt, ks2, ns, mw


def serving_cfgs(s6):
    """The configs of M = 2..MAX_M (M = 1 takes moe1t)."""
    return sorted({kernel_cfg(M, s6) for M in range(2, MAX_M + 1)})


def kernel_name(cfg):
    return "moe_" + "_".join(str(v) for v in cfg)


class _Cuda:
    """NVRTC-compiled module and driver-API launches on torch's current stream."""

    def __init__(self, src):
        from cuda.bindings import driver, nvrtc

        self.driver = driver
        err, prog = nvrtc.nvrtcCreateProgram(src.encode(), b"moe.cu", 0, [], [])
        self._check(err, "nvrtcCreateProgram")
        major, minor = torch.cuda.get_device_capability()
        arch = f"--gpu-architecture=sm_{major}{minor}{'a' if major >= 9 else ''}".encode()
        self.opts = opts = [arch, b"-std=c++17"]
        (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            _, size = nvrtc.nvrtcGetProgramLogSize(prog)
            log = b" " * size
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError("NVRTC failed:\n" + log.decode(errors="replace"))
        err, size = nvrtc.nvrtcGetCUBINSize(prog)
        self._check(err, "nvrtcGetCUBINSize")
        cubin = b" " * size
        (err,) = nvrtc.nvrtcGetCUBIN(prog, cubin)
        self._check(err, "nvrtcGetCUBIN")
        err, self.module = driver.cuModuleLoadData(cubin)
        self._check(err, "cuModuleLoadData")
        self.funcs = {}

    @staticmethod
    def _check(err, what):
        if int(err) != 0:
            raise RuntimeError(f"{what} failed: {err}")

    def func(self, name, smem=0):
        if name not in self.funcs:
            d = self.driver
            err, f = d.cuModuleGetFunction(self.module, name.encode())
            self._check(err, f"cuModuleGetFunction({name})")
            if smem > 48 * 1024:
                (err,) = d.cuFuncSetAttribute(
                    f, d.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem)
                self._check(err, "cuFuncSetAttribute")
            self.funcs[name] = f
        return self.funcs[name]

    def check_resources(self, name, block, smem):
        """Raises unless one CTA of ``name`` fits an SM and the kernel keeps no local memory (spills): the caller then         keeps Marlin, before any weights are replaced."""
        d = self.driver
        f = self.func(name, smem)
        attr = d.CUfunction_attribute
        err, regs = d.cuFuncGetAttribute(attr.CU_FUNC_ATTRIBUTE_NUM_REGS, f)
        self._check(err, "cuFuncGetAttribute(NUM_REGS)")
        err, local = d.cuFuncGetAttribute(attr.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f)
        self._check(err, "cuFuncGetAttribute(LOCAL_SIZE_BYTES)")
        err, blocks = d.cuOccupancyMaxActiveBlocksPerMultiprocessor(f, block, smem)
        self._check(err, "cuOccupancyMaxActiveBlocksPerMultiprocessor")
        if int(local) != 0 or int(blocks) < 1:
            raise RuntimeError(f"{name}: {regs} registers, {local} B local memory, {blocks} CTAs per SM")

    def launch(self, name, grid, block, smem, params):
        f = self.func(name, smem)
        stream = self.driver.CUstream(torch.cuda.current_stream().cuda_stream)
        argv = (ctypes.c_void_p * 1)(ctypes.addressof(params))
        (err,) = self.driver.cuLaunchKernel(f, grid, 1, 1, block, 1, 1, smem, stream, ctypes.addressof(argv), 0)
        self._check(err, f"launch {name}")


class ParamsC(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_void_p), ("ids", ctypes.c_void_p), ("topk_w", ctypes.c_void_p),
        ("M", ctypes.c_int), ("local_start", ctypes.c_int),
        ("w13", ctypes.c_void_p), ("s13", ctypes.c_void_p), ("gs13", ctypes.c_void_p),
        ("w2", ctypes.c_void_p), ("s2", ctypes.c_void_p), ("gs2", ctypes.c_void_p), ("nw1", ctypes.c_void_p),
        ("inter", ctypes.c_void_p), ("ypart", ctypes.c_void_p), ("out", ctypes.c_void_p),
        ("ctr", ctypes.c_void_p), ("pmax", ctypes.c_int), ("xs", ctypes.c_void_p),
        ("ssq", ctypes.c_void_p), ("tmap", ctypes.c_void_p), ("yh", ctypes.c_void_p),
        ("wc13", ctypes.c_void_p), ("wc2", ctypes.c_void_p),
        ("wc13h", ctypes.c_void_p), ("wc2h", ctypes.c_void_p),
        ("w13h", ctypes.c_void_p), ("w2h", ctypes.c_void_p),
        ("wb13", ctypes.c_void_p), ("wb2", ctypes.c_void_p),
    ]


_MODS = {}
_DECODE_MODS = {}


_SPLIT = {}
_SPLIT_NOTES = {}


LOCAL_MAX = 64
_BUILD = {}


def module(s8=False):
    """The NVRTC module of one scale layout (compiled once per process each): 6-bit S6O scales, or with s8 the"""
    key = "s8" if s8 else "m"
    if key not in _MODS:
        cfgs = serving_cfgs(not s8)
        head = ("#define MOE_S8\n" if s8 else "") + CUDA_SRC
        src = head + "".join(f"INST({rw}, {nt}, {ks2}, {ns}, {mw})\n" for rw, nt, ks2, ns, mw in cfgs)
        mod = _Cuda(src)
        bad, notes = set(), []
        for cfg in cfgs:
            try:
                mod.check_resources(kernel_name(cfg), 384, _smem_bytes(*cfg[:2], cfg[3], cfg[4], not s8))
            except RuntimeError as exc:
                bad.add(cfg)
                notes.append(str(exc)[:72])
        if bad:
            try:
                bad, _BUILD[key] = _refit(mod, head, bad, s8)
                notes = [n for n in _BUILD[key] if n.endswith("-> out")]
            except Exception as exc:
                _BUILD[key] = [f"ladder {type(exc).__name__}: {str(exc)[:80]}"]
        if kernel_cfg(2, not s8) in bad:
            raise RuntimeError("; ".join(notes))
        split, good = {}, 2
        for M in range(2, MAX_M + 1):
            if kernel_cfg(M, not s8) in bad:
                split[M] = good
            else:
                good = M
        _SPLIT[key], _SPLIT_NOTES[key] = split, notes
        _MODS[key] = mod
    return _MODS[key]


def _refit(mod, head, bad, s8):
    """V6: kernels that keep local memory (or fit no SM) at rung n: ptxas report, then rungs j / p of a module with"""
    from sglang.kernels.ops import muse_spark_nvrtc as nv

    src = head + "".join(f"INST({rw}, {nt}, {ks2}, {ns}, {mw})\n" for rw, nt, ks2, ns, mw in sorted(bad))
    smem = {c: _smem_bytes(*c[:2], c[3], c[4], not s8) for c in bad}
    pr = nv.report(src, b"moe.cu", mod.opts)
    best, notes = {}, {}
    for c in bad:
        f, regs, local, ctas = nv.measure(mod.module, kernel_name(c), 384, smem[c])
        best[c], notes[c] = (local if ctas >= 1 else 1 << 30, f), [nv.text("n", regs, local, pr.get(kernel_name(c)))]
    for tag, m, rp in nv.rungs(src, b"moe.cu", mod.opts):
        for c in bad:
            if m is None:
                notes[c].append(f"{tag} {rp}")
                continue
            f, regs, local, ctas = nv.measure(m, kernel_name(c), 384, smem[c])
            notes[c].append(nv.text(tag, regs, local, rp.get(kernel_name(c))))
            if ctas >= 1 and local < best[c][0]:
                best[c] = (local, f)
        if all(b[0] == 0 for b in best.values()):
            break
    out = {c for c in bad if best[c][0] > LOCAL_MAX}
    for c in bad - out:
        mod.funcs[kernel_name(c)] = best[c][1]
    return out, [f"{kernel_name(c)}: {', '.join(notes[c])} -> {'out' if c in out else f'{best[c][0]}B'}"
                 for c in sorted(bad)]


def build_text():
    """V6: per module, the ladder notes of the kernels rung n left with local memory ('' when none)."""
    return "; ".join(f"{k}: {'; '.join(v)}" for k, v in sorted(_BUILD.items()))[:600]


def split_text():
    """Kernels left out by check_resources in the modules built so far ('' when none): for the startup log."""
    return "; ".join(f"{key}: {'; '.join(notes)}" for key, notes in sorted(_SPLIT_NOTES.items()) if notes)




_POS = [
    [(15, 8, 7, 6), (31, 24, 23, 22)],
    [(11, 4, 3, 2), (27, 20, 19, 18)],
    [(5, 30, 29, 28), (21, 14, 13, 12)],
    [(9, 26, 1, 0), (25, 10, 17, 16)],
]
_E2M1_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def gate_up_rows(device):
    """Row order of the repacked w13: group j = gate rows 8j..8j+7, then up rows 8j..8j+7."""
    j = torch.arange(512, device=device).view(512, 1)
    r = torch.arange(16, device=device).view(1, 16)
    return torch.where(r < 8, 8 * j + r, 4096 + 8 * j + (r - 8)).flatten()


def codes_to_words(c):
    """c int64 [..., 8] codes in (pairsel, rowhalf, h) order -> int32 words (bit positions _POS)."""
    c = c.reshape(-1, 8)
    q = torch.zeros(c.shape[0], dtype=torch.int64, device=c.device)
    for v in range(8):
        o, h = v // 2, v % 2
        sgn, m2, m1, m0 = _POS[o][h]
        cv = c[:, v]
        q |= ((cv >> 3) & 1) << sgn
        q |= ((cv >> 2) & 1) << m2
        q |= ((cv >> 1) & 1) << m1
        q |= (cv & 1) << m0
    return q.view(torch.int32).view(-1, 2)[:, 0].contiguous()


def repack(packed, sf, rows=None):
    """packed uint8 [R, 2048], sf fp8 [R, 256] -> (words int32 [R*512], scales uint8 [R*256])."""
    R = packed.shape[0]
    codes = torch.stack((packed & 15, packed >> 4), -1).reshape(R, 4096)
    sb = sf.view(torch.uint8)

    codes = codes.masked_fill((sb == 0).repeat_interleave(16, dim=1), 0)
    if rows is not None:
        codes, sb = codes[rows], sb[rows]
    c = codes.view(R // 16, 2, 8, 16, 4, 4, 4, 2, 2).permute(3, 0, 4, 2, 5, 6, 7, 1, 8)
    words = codes_to_words(c.reshape(-1, 8).to(torch.int64))
    s = sb.reshape(R // 16, 2, 8, 16, 4, 4).permute(3, 0, 2, 5, 4, 1).contiguous().flatten()
    return words, s


def _fits6(b):
    return bool((((b >= 0x40) & (b <= 0x7F)) | (b == 0)).all())


def pack_s6o(s):
    """6-bit fields f = byte - 0x40 (zero scales as 0; None if a scale is outside 0x40..0x7F), in the layout the"""
    b = s.view(torch.uint8)
    if not _fits6(b):
        return None
    count = b.shape[0]
    v = b.view(count, -1, 2, 32, 8).permute(0, 1, 3, 2, 4).to(torch.int64)
    f = torch.where(v == 0, torch.zeros_like(v), v - 0x40)
    P = lambda rg, kk: (f[..., rg, 2 * kk], f[..., rg, 2 * kk + 1])
    (al, ah), (bl, bh), (cl, ch), (dl, dh) = P(0, 0), P(1, 0), P(0, 1), P(1, 1)
    (el, eh), (fl, fh), (gl, gh), (hl, hh) = P(0, 2), P(1, 2), P(0, 3), P(1, 3)
    w0 = (al << 4) | (ah << 20) | (bl << 10) | (bh << 26) | (gl & 15) | ((gh & 15) << 16)
    w1 = (cl << 4) | (ch << 20) | (dl << 10) | (dh << 26) | (hl & 15) | ((hh & 15) << 16)
    w2 = (el << 4) | (eh << 20) | (fl << 10) | (fh << 26) | (gl >> 4) | ((hl >> 4) << 2) | ((gh >> 4) << 16) | ((hh >> 4) << 18)
    words = torch.stack((w0, w1, w2), -1)
    words = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)
    return words.contiguous().view(count, -1).view(torch.uint8)


def marlin_scale_bytes(sf):
    """E4M3 block-scale bytes -> the 8-bit layout's bytes, uint8 of the same shape: the scale stock Marlin applies."""
    b = sf.view(torch.uint8) & 0x7F
    if bool((b == 0x7F).any()):
        return None
    return torch.where(b < 0x08, torch.zeros_like(b), b)


def fits6(*scales):
    """True when every raw block-scale byte is 0 or 0x40..0x7E: the 6-bit S6O layout holds them (V2..V4 condition)."""
    for sc in scales:
        b = sc.view(torch.uint8)
        if not bool((((b >= 0x40) & (b <= 0x7E)) | (b == 0)).all()):
            return False
    return True


def fast_scales_ok(*scales):
    """True when every scale byte is 0 or a positive normal E4M3 below NaN (0x08..0x7E)."""
    for sc in scales:
        b = sc.view(torch.uint8)
        if not bool((((b >= 0x08) & (b <= 0x7E)) | (b == 0)).all()):
            return False
    return True


def set_norm_weight(state, nw1):
    """Sets the post-expert norm weight the kernels multiply by (1 + w), in place (graph-capturable)."""
    state["nw1"].copy_(nw1.float())


def pack_layer(packed, sf, rows=None, s8=False):
    """One expert's NVFP4 tensor (uint8 [R, 2048] codes, e4m3 [R, 256] scales) -> its blocks of the layout, uint8"""
    if s8:
        sb = marlin_scale_bytes(sf)
        if sb is None:
            return None
        words, sc = repack(packed, sb, rows)
        if not fast_scales_ok(sc):
            return None
        nb = packed.shape[0] // 256
        return torch.cat([words.view(torch.uint8).view(16, nb, 32768), sc.view(16, nb, 4096)], -1)
    words, sc = repack(packed, sf, rows)
    if not fast_scales_ok(sc):
        return None
    s6 = pack_s6o(sc.view(1, -1))
    if s6 is None:
        return None
    nb = packed.shape[0] // 256
    return torch.cat([words.view(torch.uint8).view(16, nb, 32768), s6.view(16, nb, 3072)], -1)


def prepare(weights, sms=None, build_module=True, s8=None):
    """weights: w13 uint8 [E, 8192, 2048] (gate rows, then up rows), w13_sf e4m3 [E, 8192, 256], w13_gs [E],     w2 uint8 [E, 4096, 2048], w2_sf e4m3 [E, 4096, 256], w2_gs [E]."""
    dev = weights["w13"].device
    count = weights["w13"].shape[0]
    assert count <= NLOCAL
    s8 = bool(s8) if s8 is not None else not fits6(weights["w13_sf"], weights["w2_sf"])
    blk = BLK8 if s8 else BLK
    rows13 = gate_up_rows(dev)



    layout = torch.empty(count * 16 * 48 * blk, dtype=torch.uint8, device=dev)
    n13 = count * 16 * 32 * blk
    l13 = layout[:n13].view(count, 16, 32, blk)
    l2 = layout[n13:].view(count, 16, 16, blk)
    for e in range(count):
        a = pack_layer(weights["w13"][e], weights["w13_sf"][e], rows13, s8)
        b = pack_layer(weights["w2"][e], weights["w2_sf"][e], None, s8)
        if a is None or b is None:
            raise ValueError("milestone-11 kernels: NaN block scales (E4M3 0x7F / 0xFF)" if s8 else
                             "milestone-11 kernels: these weights do not fit the 6-bit block scales")
        l13[e], l2[e] = a, b
    if sms is None:
        sms = torch.cuda.get_device_properties(dev).multi_processor_count
    if build_module:
        module(s8)
    state = {
        "l13": l13, "l2": l2, "start": 0, "count": count, "sms": sms, "s8": s8,

        "gs13": weights["w13_gs"].to(torch.bfloat16).float().contiguous(),
        "gs2": weights["w2_gs"].to(torch.bfloat16).float().contiguous(),
        "nw1": torch.ones(H, dtype=torch.float32, device=dev),
        **scratch(dev, sms),
    }
    if build_module:
        try:
            from . import large_moe

            from . import decode_reuse

            decode_reuse.prepare(state)
            large_moe.prepare(state)
        except Exception:
            pass
    return state



SHARED = ("ctr", "ykz", "wpa_scr", "z")
_SCRATCH = {}


def scratch(dev, sms):
    """The per-call scratch of the kernels, one set per device (see prepare)."""
    key = (str(dev), sms)
    if key not in _SCRATCH:
        _SCRATCH[key] = {
            "ctr": torch.zeros(max(CTR_WORDS, PAR_OFF + 16384 + 64), dtype=torch.int32, device=dev),
            "ykz": torch.zeros(2 * 256 * H, dtype=torch.float32, device=dev),
            "wpa_scr": torch.empty(sms * WPA_SCR_WORDS_PER_SM, dtype=torch.int32, device=dev),
            "z": torch.zeros(1, dtype=torch.int32, device=dev),
        }
    return _SCRATCH[key]


def launch_plan(M, state):
    """(kernel name, grid, block, smem, params as [(field, state key | buffer name | int)], buffers {name: (shape,"""
    s6 = not state.get("s8", False)
    rw, nt, ks2, ns, mw = kc = kernel_cfg(M, s6)
    pmax = M * TOPK
    T = 8 * nt
    xp = 256 * (8 // rw) * 2 + 16
    tiles_max = NLOCAL + (pmax + T - 1) // T
    bufs = {"inter": ((tiles_max * (16 // (8 // rw)) * T * xp // 2,), torch.bfloat16)}
    xs = "@xs" if nt >= GATHER_MIN else "@inter"
    if nt >= GATHER_MIN:
        bufs["xs"] = bufs["inter"]
    if rw == 4 and mw == 1 and nt in (1, 2):
        ypart = "ykz"
    else:
        ypart = "@ypart"

        bufs["ypart"] = ((max(ks2, 2), pmax, H), torch.float32)
    bufs["out"] = ((M, H), torch.bfloat16)
    bufs["ssq"] = ((pmax * 64,), torch.float32)
    bufs["yh"] = ((pmax, H), torch.bfloat16)
    f = [("x", "@x"), ("ids", "@ids"), ("topk_w", "@tw"), ("M", M), ("local_start", state["start"]),
         ("w13", "l13"), ("s13", "l13"), ("gs13", "gs13"), ("w2", "l2"), ("s2", "l2"), ("gs2", "gs2"), ("nw1", "nw1"),
         ("inter", "@inter"), ("ypart", ypart), ("out", "@out"), ("ctr", "ctr"), ("pmax", pmax), ("xs", xs),
         ("ssq", "@ssq"), ("tmap", "z"), ("yh", "@yh"), ("wc13", "l13"), ("wc2", "l2"), ("wc13h", "z"), ("wc2h", "z"),
         ("w13h", "z"), ("w2h", "wpa_scr" if rw == 8 else "z"), ("wb13", "l13"), ("wb2", "l2")]
    return kernel_name(kc), state["sms"], 384, _smem_bytes(rw, nt, ns, mw, s6), f, bufs


def kernel_fn(x, ids, tw, state, out=None):
    """x bf16 [M, 4096], ids int32 [M, 8] local expert ids (outside [start, start + count): another rank), tw fp32"""
    M = x.shape[0]
    assert 1 <= M <= MAX_M
    if M == 1:

        x = torch.cat([x, x.new_zeros((1, H))])
        ids = torch.cat([ids, ids.new_full((1, TOPK), -1)])
        tw = torch.cat([tw, tw.new_zeros((1, TOPK))])
        result = kernel_fn(x, ids, tw, state)[:1]
        if out is None:
            return result
        out.copy_(result)
        return out
    step = _SPLIT.get("s8" if state.get("s8", False) else "m", {}).get(M)
    if step is not None:
        result = out if out is not None else x.new_empty((M, H))
        step = -(-M // -(-M // step))
        for first in range(0, M, step):
            last = min(first + step, M)
            kernel_fn(x[first:last], ids[first:last], tw[first:last], state, out=result[first:last])
        return result
    name, grid, block, smem, fields, bufs = launch_plan(M, state)
    dev = x.device
    tmp = {"x": x, "ids": ids, "tw": tw}
    for k, (shape, dt) in bufs.items():
        tmp[k] = out if k == "out" and out is not None else torch.empty(shape, dtype=dt, device=dev)
    vals = []
    for _, src in fields:
        if isinstance(src, int):
            vals.append(src)
        elif src.startswith("@"):
            vals.append(tmp[src[1:]].data_ptr())
        else:
            vals.append(state[src].data_ptr())
    mod = state.get("decode_module", _DECODE_MODS.get((str(dev), bool(state.get("s8", False)), kernel_cfg(M, not state.get("s8", False)))))
    mod = mod or module(state.get("s8", False))
    mod.launch(name, grid, block, smem, ParamsC(*vals))
    return tmp["out"]
# SPDX-SnippetEnd
