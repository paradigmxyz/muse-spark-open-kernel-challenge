"""Resource ladder for the Muse Spark NVRTC kernels (M11 MoE, XD / XE verify attention), imported only when the callers' own build (rung n) keeps local memory."""

import os
import re
import shutil
import subprocess
import tempfile

_PROPS = re.compile(r"properties for (\w+)\s+(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads")
_INFO = {}


def _lib():
    try:
        with open("/proc/self/maps") as f:
            return next((ln.split()[-1] for ln in f if "libnvrtc.so" in ln), "?")
    except OSError:
        return "?"


def _ptxas():
    exe = os.path.join(os.environ.get("CUDA_HOME") or "/usr/local/cuda", "bin", "ptxas")
    return exe if os.path.exists(exe) else shutil.which("ptxas")


def versions():
    """'nvrtc 13.0 <library> drv 13000 ptxas 13.0.88' (cached)."""
    if "v" not in _INFO:
        from cuda.bindings import driver, nvrtc

        out = []
        for f in (lambda: "nvrtc %d.%d " % tuple(nvrtc.nvrtcVersion()[1:]) + _lib(),
                  lambda: f"drv {int(driver.cuDriverGetVersion()[1])}",
                  lambda: "ptxas " + re.findall(r"V([\d.]+)", subprocess.run(
                      [_ptxas(), "--version"], capture_output=True, text=True, timeout=30).stdout)[-1]):
            try:
                out.append(f())
            except Exception as e:
                out.append(f"?{type(e).__name__}")
        _INFO["v"] = " ".join(out)
    return _INFO["v"]


def nvrtc_image(src, name, opts, ptx=False):
    """(SASS or PTX bytes, program log); RuntimeError with the log on a failed compile."""
    from cuda.bindings import nvrtc

    err, prog = nvrtc.nvrtcCreateProgram(src.encode(), name, 0, [], [])
    (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    _, n = nvrtc.nvrtcGetProgramLogSize(prog)
    log = b" " * n
    nvrtc.nvrtcGetProgramLog(prog, log)
    log = log.decode(errors="replace")
    if int(err) != 0:
        raise RuntimeError(f"NVRTC ({name.decode()}) failed:\n" + log)
    size, get = (nvrtc.nvrtcGetPTXSize, nvrtc.nvrtcGetPTX) if ptx else (nvrtc.nvrtcGetCUBINSize, nvrtc.nvrtcGetCUBIN)
    img = b" " * size(prog)[1]
    get(prog, img)
    return img, log


def load(img):
    from cuda.bindings import driver

    err, mod = driver.cuModuleLoadData(img)
    if int(err) != 0:
        raise RuntimeError(f"cuModuleLoadData {err}")
    return mod


def props(log):
    """{kernel: (stack frame, spill stores, spill loads)} of a ptxas -v report."""
    return {m.group(1): tuple(int(v) for v in m.groups()[1:]) for m in _PROPS.finditer(log)}


def report(src, name, opts):
    """ptxas -v properties of rung n (-v adds the report only: same SASS); {} if refused."""
    try:
        return props(nvrtc_image(src, name, opts + [b"--ptxas-options=-v"])[1])
    except Exception:
        return {}


def rungs(src, name, opts):
    """Yields (tag, module or None, ptxas properties or error text) for rungs j, p."""
    arch = opts[0].decode().split("=")[-1]
    try:
        ptx = nvrtc_image(src, name, [b"--gpu-architecture=" + arch.replace("sm_", "compute_").encode()] + opts[1:],
                          True)[0]
        yield "j", load(ptx), {}
    except Exception as e:
        yield "j", None, str(e)[:40]
        return
    exe = _ptxas()
    if not exe or os.path.dirname(os.path.realpath(_lib())) == os.path.realpath(
            os.path.join(os.path.dirname(os.path.dirname(exe)), "lib64")):
        return
    try:
        with tempfile.TemporaryDirectory() as tmp:
            with open(tmp + "/k.ptx", "wb") as f:
                f.write(ptx.rstrip(b"\0"))
            r = subprocess.run([exe, f"-arch={arch}", "-v", "-o", tmp + "/k.cubin", tmp + "/k.ptx"],
                               capture_output=True, text=True, timeout=900)
            if r.returncode != 0:
                raise RuntimeError(r.stderr[-40:])
            with open(tmp + "/k.cubin", "rb") as f:
                img = f.read()
        yield "p", load(img), props(r.stderr)
    except Exception as e:
        yield "p", None, str(e)[:40]


def measure(mod, kernel, block, smem):
    """(function, registers, local bytes, CTAs per SM)."""
    from cuda.bindings import driver as d

    err, f = d.cuModuleGetFunction(mod, kernel.encode())
    a = d.CUfunction_attribute
    if int(err) != 0 or (smem > 49152 and int(
            d.cuFuncSetAttribute(f, a.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem)[0]) != 0):
        raise RuntimeError(f"{kernel}: {err}")
    return (f, int(d.cuFuncGetAttribute(a.CU_FUNC_ATTRIBUTE_NUM_REGS, f)[1]),
            int(d.cuFuncGetAttribute(a.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f)[1]),
            int(d.cuOccupancyMaxActiveBlocksPerMultiprocessor(f, block, smem)[1]))


def text(tag, regs, local, prop=None):
    """'n 168r 24B(sf 0 st 24 ld 24)': rung, registers, local bytes, ptxas stack frame / spill stores / loads."""
    return f"{tag} {regs}r {local}B" + (f"(sf {prop[0]} st {prop[1]} ld {prop[2]})" if prop else "")


def ladder(src, name, opts, kernel, block, smem, limit, mod):
    """``kernel`` keeps local memory (or fits no SM) in rung n's ``mod``: (module, notes) of the first rung without"""
    _, regs, local, ctas = measure(mod, kernel, block, smem)
    notes = [text("n", regs, local, report(src, name, opts).get(kernel))]
    best = (local if ctas >= 1 else 1 << 30, mod)
    for tag, m, pr in rungs(src, name, opts) if best[0] else ():
        if m is None:
            notes.append(f"{tag} {pr}")
            continue
        _, regs, local, ctas = measure(m, kernel, block, smem)
        notes.append(text(tag, regs, local, pr.get(kernel)))
        if ctas >= 1 and local < best[0]:
            best = (local, m)
        if best[0] == 0:
            break
    if best[0] > limit:
        raise RuntimeError(f"{kernel}: " + ", ".join(notes))
    return best[1], notes
