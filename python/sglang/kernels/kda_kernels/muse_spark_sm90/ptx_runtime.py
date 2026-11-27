from __future__ import annotations

import ctypes
import logging
import os
import re
import shutil
import subprocess
import tempfile

import torch

logger = logging.getLogger(__name__)
_SUB = re.compile(r"\$\{(.*?)\}")
_REG = re.compile(r"%([wqfphd])_[A-Za-z0-9_]+")
_REG_TYPE = {
    "w": ".b32",
    "q": ".b64",
    "f": ".f32",
    "p": ".pred",
    "h": ".b16",
    "d": ".f64",
}
_PARAM = re.compile(
    r"\.param\s+\.(u64|s64|b64|u32|s32|b32|f32)\s+([A-Za-z_][A-Za-z0-9_]*)"
)
_ENTRY = re.compile(
    r"\.entry\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:\((.*?)\))?\s*\n?\s*\{", re.S
)
_COMPILED_PARAM = re.compile(
    r"\.param\s+(?:\.align\s+\d+\s+)?"
    r"\.(u64|s64|b64|u32|s32|b32|f32|f64|u16|s16|u8|s8|b8)"
    r"(?:\s+\.ptr(?:\s+\.(?:global|const|shared|local))?(?:\s+\.align\s+\d+)?)?"
    r"\s+([A-Za-z_][A-Za-z0-9_$.]*)(?:\[(\d+)\])?"
)
_COMPILED_ENTRY = re.compile(
    r"\.entry\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*(?:\(([^)]*)\))?\s*"
    r"((?:\.[A-Za-z_]+[^\n{]*\n\s*)*)\{"
)


# Lane-local squares and ordered warp reduction used by expert gather.
ROW_SUM_SQUARES = r"""	mov.f32 %f_ss, 0f00000000;
#for i, src in enumerate(("%w_a", "%w_b", "%w_c", "%w_d"))
	cvt.u16.u32 %h_lo, ${src};
	shr.u32 %w_hi, ${src}, 16;
	cvt.u16.u32 %h_hi, %w_hi;
	cvt.f32.bf16 %f_v${2 * i}, %h_lo;
	cvt.f32.bf16 %f_v${2 * i + 1}, %h_hi;
	fma.rn.f32 %f_ss, %f_v${2 * i}, %f_v${2 * i}, %f_ss;
	fma.rn.f32 %f_ss, %f_v${2 * i + 1}, %f_v${2 * i + 1}, %f_ss;
#end
"""
WARP_SUM_SQUARES = r"""#for mask in (1, 2, 4, 8, 16)
	mov.b32 %w_shi, %f_ss;
	shfl.sync.bfly.b32 %w_sho, %w_shi, ${mask}, 31, 0xffffffff;
	mov.b32 %f_sh, %w_sho;
	add.f32 %f_ss, %f_ss, %f_sh;
#end
"""


def _expand(src: str, params: dict) -> str:
    code, depth = [], 0

    def put(stmt):
        code.append("    " * depth + stmt)

    for number, line in enumerate(src.split("\n"), 1):
        text = line.strip()
        if text.startswith("#"):
            body = text[1:].strip()
            word = body.split(None, 1)[0] if body else ""
            if word in ("for", "if", "while", "def"):
                put(body.rstrip(":") + ":")
                depth += 1
                if word == "def":
                    put("pass")
            elif word in ("elif", "else"):
                depth -= 1
                put(body.rstrip(":") + ":")
                depth += 1
            elif word == "end":
                depth -= 1
            elif word in ("set", "call"):
                put(body[len(word) :].strip())
            else:
                raise SyntaxError(f"PTX template line {number}: unknown {text!r}")
            if depth < 0:
                raise SyntaxError(f"PTX template line {number}: unbalanced #end")
            continue
        parts = _SUB.split(line)
        pieces = [
            repr(p) if i % 2 == 0 else f"str({p})"
            for i, p in enumerate(parts)
            if i % 2 or p
        ]
        put(f"__out({' + '.join(pieces) if pieces else repr('')})")
    if depth:
        raise SyntaxError("PTX template: missing #end")
    lines: list[str] = []
    scope = dict(params)
    scope["__out"] = lines.append
    exec("\n".join(code), scope)
    return "\n".join(lines)


def _declare_registers(ptx: str) -> str:
    out: list[str] = []
    body: list[str] = []
    depth, start = 0, 0
    for line in ptx.split("\n"):
        code = line.split("//", 1)[0]
        opens, closes = code.count("{"), code.count("}")
        if depth == 0 and opens and code.strip() == "{":
            depth, start = 1, len(out)
            out.append(line)
            body = []
            continue
        if depth:
            depth += opens - closes
            body.append(code)
            if depth == 0:
                names: dict[str, str] = {}
                for match in _REG.finditer("\n".join(body)):
                    names.setdefault(match.group(0), _REG_TYPE[match.group(1)])
                decls = []
                for kind in dict.fromkeys(names.values()):
                    regs = sorted(n for n, t in names.items() if t == kind)
                    for i in range(0, len(regs), 8):
                        decls.append(
                            f"\t.reg {kind} " + ", ".join(regs[i : i + 8]) + ";"
                        )
                out[start + 1 : start + 1] = decls
        out.append(line)
    return "\n".join(out)


def target() -> tuple[str, str]:
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) == (9, 0):
        return "8.4", "sm_90a"
    return ("8.7" if major >= 10 else "8.4"), f"sm_{major}{minor}"


def render(src: str, **params) -> str:
    version, arch = target()
    params.setdefault("ARCH", arch)
    params.setdefault("HOPPER", arch == "sm_90a")
    body = _declare_registers(_expand(src, params))
    return f".version {version}\n.target {arch}\n.address_size 64\n\n{body}\n"


_cu = None
_CTYPE = {
    "u64": ctypes.c_uint64,
    "s64": ctypes.c_int64,
    "b64": ctypes.c_uint64,
    "u32": ctypes.c_uint32,
    "s32": ctypes.c_int32,
    "b32": ctypes.c_uint32,
    "f32": ctypes.c_float,
    "f64": ctypes.c_double,
    "u16": ctypes.c_uint16,
    "s16": ctypes.c_int16,
    "u8": ctypes.c_uint8,
    "s8": ctypes.c_int8,
    "b8": ctypes.c_uint8,
}
_JIT_INFO_LOG, _JIT_INFO_LOG_SIZE, _JIT_ERROR_LOG, _JIT_ERROR_LOG_SIZE = 3, 4, 5, 6
_FUNC_NUM_REGS, _FUNC_MAX_DYNAMIC_SHARED_SIZE = 4, 8
_DEVICE_MULTIPROCESSOR_COUNT, _DEVICE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN = 16, 97
_ATTR_CLUSTER_DIMENSION = 4
_ATTR_PROGRAMMATIC_STREAM_SERIALIZATION = 6
_ATTR_PREFERRED_SHARED_MEMORY_CARVEOUT = 14


class _LaunchValue(ctypes.Union):
    _fields_ = [
        ("pad", ctypes.c_char * 64),
        ("flag", ctypes.c_int),
        ("dims", ctypes.c_uint * 3),
        ("pointer", ctypes.c_void_p),
    ]


class _LaunchAttribute(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_int),
        ("pad", ctypes.c_char * 4),
        ("value", _LaunchValue),
    ]


class _LaunchConfig(ctypes.Structure):
    _fields_ = [
        ("grid", ctypes.c_uint * 3),
        ("block", ctypes.c_uint * 3),
        ("smem", ctypes.c_uint),
        ("stream", ctypes.c_void_p),
        ("attrs", ctypes.POINTER(_LaunchAttribute)),
        ("count", ctypes.c_uint),
    ]


def _driver():
    global _cu
    if _cu is None:
        torch.cuda.init()
        torch.zeros(1, device="cuda")
        cu = ctypes.CDLL("libcuda.so.1")
        vp, u32, c_int = ctypes.c_void_p, ctypes.c_uint, ctypes.c_int
        cu.cuModuleLoadDataEx.argtypes = [
            ctypes.POINTER(vp),
            ctypes.c_char_p,
            u32,
            ctypes.POINTER(c_int),
            ctypes.POINTER(vp),
        ]
        cu.cuModuleLoadData.argtypes = [ctypes.POINTER(vp), ctypes.c_char_p]
        cu.cuModuleGetFunction.argtypes = [ctypes.POINTER(vp), vp, ctypes.c_char_p]
        cu.cuLaunchKernel.argtypes = [
            vp,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            vp,
            ctypes.POINTER(vp),
            ctypes.POINTER(vp),
        ]
        cu.cuFuncSetAttribute.argtypes = [vp, c_int, c_int]
        cu.cuFuncGetAttribute.argtypes = [ctypes.POINTER(c_int), c_int, vp]
        cu.cuLaunchKernelEx.argtypes = [
            ctypes.POINTER(_LaunchConfig),
            vp,
            ctypes.POINTER(vp),
            ctypes.POINTER(vp),
        ]
        cu.cuCtxGetDevice.argtypes = [ctypes.POINTER(c_int)]
        cu.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(c_int), c_int, c_int]
        cu.cuDriverGetVersion.argtypes = [ctypes.POINTER(c_int)]
        _cu = cu
    return _cu


def device_attribute(code: int) -> int:
    cu = _driver()
    device, value = ctypes.c_int(), ctypes.c_int()
    if cu.cuCtxGetDevice(ctypes.byref(device)) or cu.cuDeviceGetAttribute(
        ctypes.byref(value), code, device
    ):
        raise RuntimeError(f"cuDeviceGetAttribute({code}) failed")
    return value.value


def sm_count() -> int:
    return device_attribute(_DEVICE_MULTIPROCESSOR_COUNT)


def smem_per_block() -> int:
    return device_attribute(_DEVICE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)


_DEVICE_INFO: dict[int, dict] = {}


def device_info() -> dict:
    device = torch.cuda.current_device()
    if device not in _DEVICE_INFO:
        _DEVICE_INFO[device] = _query_device_info()
    return dict(_DEVICE_INFO[device])


def _query_device_info() -> dict:
    return {
        "sms": sm_count(),
        "l2_bytes": device_attribute(38),
        "smem_per_block": smem_per_block(),
        "smem_per_sm": device_attribute(81),
        "registers_per_sm": device_attribute(82),
        "threads_per_sm": device_attribute(39),
        "clock_khz": device_attribute(13),
    }


def assembler_path() -> str | None:
    try:
        from sglang.kernels.jit.utils.compile.toolchain import cuda_home

        home = cuda_home()
    except ImportError:
        home = "/usr/local/cuda"
    for path in (os.path.join(home, "bin", "ptxas"), shutil.which("ptxas")):
        if path and os.path.exists(path):
            return path
    return None


def assemble(ptx: str) -> bytes:
    tool = assembler_path()
    if tool is None:
        raise RuntimeError("ptxas not found")
    arch = re.search(r"^\.target\s+([A-Za-z0-9_]+)", ptx, re.M).group(1)
    with tempfile.TemporaryDirectory() as folder:
        source, image = os.path.join(folder, "m.ptx"), os.path.join(folder, "m.cubin")
        with open(source, "w") as handle:
            handle.write(ptx)
        run = subprocess.run(
            [tool, "--gpu-name", arch, "-o", image, source],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if run.returncode:
            raise RuntimeError(f"ptxas failed:\n{(run.stdout + run.stderr).strip()}")
        with open(image, "rb") as handle:
            return handle.read()


def _load_with_driver(ptx: str) -> tuple[int, ctypes.c_void_p, str]:
    size = 1 << 18
    info, error = ctypes.create_string_buffer(size), ctypes.create_string_buffer(size)
    keys = (ctypes.c_int * 4)(
        _JIT_INFO_LOG, _JIT_INFO_LOG_SIZE, _JIT_ERROR_LOG, _JIT_ERROR_LOG_SIZE
    )
    vals = (ctypes.c_void_p * 4)(
        ctypes.cast(info, ctypes.c_void_p),
        ctypes.c_void_p(size),
        ctypes.cast(error, ctypes.c_void_p),
        ctypes.c_void_p(size),
    )
    handle = ctypes.c_void_p()
    rc = _driver().cuModuleLoadDataEx(
        ctypes.byref(handle), ptx.encode() + b"\0", 4, keys, vals
    )
    return rc, handle, error.value.decode(errors="replace")


def _load_with_assembler(ptx: str) -> ctypes.c_void_p:
    image = assemble(ptx)
    handle = ctypes.c_void_p()
    rc = _driver().cuModuleLoadData(ctypes.byref(handle), image)
    if rc:
        raise RuntimeError(f"cuModuleLoadData failed (rc={rc})")
    return handle


def _compiled_param_kinds(text: str) -> list[str]:
    kinds = [
        f"{kind}:{int(count) * ctypes.sizeof(_CTYPE[kind])}" if count else kind
        for kind, _, count in _COMPILED_PARAM.findall(text)
    ]
    if len(kinds) != text.count(".param"):
        raise ValueError(f"unreadable parameters: {' '.join(text.split())[:200]}")
    return kinds


def _compiled_entries(ptx: str, tag: str) -> dict[str, list[str]]:
    entries = {
        found.group(1): _compiled_param_kinds(found.group(2) or "")
        for found in _COMPILED_ENTRY.finditer(ptx)
    }
    written = len(re.findall(r"\.entry\s", ptx))
    if written != len(entries):
        raise ValueError(f"{tag}: {written} entries in the text, {len(entries)} read")
    return entries


def _by_value(name: str, kind: str, arg) -> ctypes.Array:
    size = int(kind.split(":")[1])
    raw = bytes(arg)
    if len(raw) != size:
        raise TypeError(f"{name}: a parameter of {size} bytes got {len(raw)}")
    return ctypes.create_string_buffer(raw, size)


class Kernel:
    def __init__(self, handle, name: str, param_types: list[str]):
        self.handle, self.name, self.param_types = handle, name, param_types
        self._smem = 0

    @property
    def registers(self) -> int:
        value = ctypes.c_int()
        if _driver().cuFuncGetAttribute(
            ctypes.byref(value), _FUNC_NUM_REGS, self.handle
        ):
            raise RuntimeError(f"{self.name}: cuFuncGetAttribute failed")
        return value.value

    def launch(
        self,
        grid,
        block,
        *args,
        smem: int = 0,
        pdl: bool = False,
        cluster=None,
        carveout: int | None = None,
    ):
        if len(args) != len(self.param_types):
            raise TypeError(
                f"{self.name}: {len(self.param_types)} parameters, got {len(args)}"
            )
        cu = _driver()
        if smem > self._smem:
            rc = cu.cuFuncSetAttribute(self.handle, _FUNC_MAX_DYNAMIC_SHARED_SIZE, smem)
            if rc:
                raise RuntimeError(f"{self.name}: {smem} B of shared memory (rc={rc})")
            self._smem = smem
        values = []
        for kind, arg in zip(self.param_types, args):
            if isinstance(arg, torch.Tensor):
                arg = arg.data_ptr()
            values.append(
                _by_value(self.name, kind, arg) if ":" in kind else _CTYPE[kind](arg)
            )
        array = (ctypes.c_void_p * len(values))(
            *[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in values]
        )
        grid = tuple(grid) + (1,) * (3 - len(grid))
        block = tuple(block) + (1,) * (3 - len(block))
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        if pdl or cluster or carveout is not None:
            attributes = (_LaunchAttribute * 3)()
            count = 0
            if carveout is not None:
                attributes[count].id = _ATTR_PREFERRED_SHARED_MEMORY_CARVEOUT
                attributes[count].value.flag = int(carveout)
                count += 1
            if pdl:
                attributes[count].id = _ATTR_PROGRAMMATIC_STREAM_SERIALIZATION
                attributes[count].value.flag = 1
                count += 1
            if cluster:
                dims = tuple(cluster) + (1,) * (3 - len(cluster))
                attributes[count].id = _ATTR_CLUSTER_DIMENSION
                attributes[count].value.dims = (ctypes.c_uint * 3)(*dims)
                count += 1
            config = _LaunchConfig(
                (ctypes.c_uint * 3)(*grid),
                (ctypes.c_uint * 3)(*block),
                smem,
                stream,
                ctypes.cast(attributes, ctypes.POINTER(_LaunchAttribute)),
                count,
            )
            rc = cu.cuLaunchKernelEx(ctypes.byref(config), self.handle, array, None)
        else:
            rc = cu.cuLaunchKernel(
                self.handle, *grid, *block, smem, stream, array, None
            )
        if rc:
            raise RuntimeError(
                f"{self.name}: launch failed (rc={rc}) grid={grid} block={block} smem={smem}"
            )


class Module:
    def __init__(
        self,
        ptx: str,
        tag: str = "ptx",
        loader: str | None = None,
        *,
        compiled: bool = False,
    ):
        self.ptx, self.tag = ptx, tag
        self._kernels: dict[str, Kernel] = {}
        if compiled:
            self._params = _compiled_entries(ptx, tag)
        else:
            self._params = {
                found.group(1): [
                    kind for kind, _ in _PARAM.findall(found.group(2) or "")
                ]
                for found in _ENTRY.finditer(ptx)
            }
        if loader == "assembler":
            self.handle, self.loader = _load_with_assembler(ptx), "assembler"
            return
        rc, self.handle, message = _load_with_driver(ptx)
        self.loader = "driver"
        if rc and loader is None and assembler_path() is not None:
            logger.info("PTX %s: driver JIT rc=%d, assembling with ptxas", tag, rc)
            self.handle, self.loader = _load_with_assembler(ptx), "assembler"
        elif rc:
            raise RuntimeError(f"PTX JIT failed for {tag} (rc={rc})\n{message}")

    def __getitem__(self, name: str) -> Kernel:
        if name not in self._kernels:
            handle = ctypes.c_void_p()
            rc = _driver().cuModuleGetFunction(
                ctypes.byref(handle), self.handle, name.encode()
            )
            if rc:
                raise KeyError(f"{self.tag}: no entry {name!r} (rc={rc})")
            self._kernels[name] = Kernel(handle, name, self._params[name])
        return self._kernels[name]


_MODULES: dict = {}
_LOADED: dict = {}


def loader_in_use() -> str | None:
    return next((module.loader for module in _LOADED.values()), None)


def load_compiled(ptx: str, tag: str) -> Module:
    if ptx not in _LOADED:
        _LOADED[ptx] = Module(ptx, tag, compiled=True)
    return _LOADED[ptx]


def build(src: str, tag: str = "ptx", **params) -> Module:
    key = (tag, src, tuple(sorted((k, repr(v)) for k, v in params.items())))
    if key not in _MODULES:
        ptx = render(src, **params)
        if ptx not in _LOADED:
            _LOADED[ptx] = Module(ptx, tag)
        _MODULES[key] = _LOADED[ptx]
    return _MODULES[key]
