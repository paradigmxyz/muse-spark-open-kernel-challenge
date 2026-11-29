"""NVRTC compile, launch, occupancy, tensor maps and the wgmma wrapper text for the Muse Spark sm_90 kernel modules.
Kernels compile on first use and launch by cuLaunchKernelEx on the current stream, so CUDA graph capture records them
like any other launch."""

import ctypes
import logging

import torch

# fmt: off

logger = logging.getLogger(__name__)
_lib = None  # the CUDA driver library, resolved once
_tmaps: dict = {}  # tensor maps by all they are encoded from (read-only: a launch copies its map)

def _driver():
  global _lib
  if _lib is None:
    _lib = torch.cuda._utils._get_gpu_runtime_library()
  return _lib

class _LaunchAttr(ctypes.Structure):
  _fields_ = [("id", ctypes.c_int), ("pad", ctypes.c_char * 4), ("value", ctypes.c_char * 64)]

class _LaunchConfig(ctypes.Structure):
  _fields_ = [
    ("grid", ctypes.c_uint * 3), ("block", ctypes.c_uint * 3),
    ("smem", ctypes.c_uint), ("stream", ctypes.c_void_p),
    ("attrs", ctypes.POINTER(_LaunchAttr)), ("nattrs", ctypes.c_uint),
  ]

# cleared when the driver refuses the PDL launch attribute
_pdl = True

# CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION, shared by every launch (read-only)
_PDL_ATTR = _LaunchAttr(id=6)
_PDL_ATTR.value = (1).to_bytes(4, "little") + bytes(60)
_PDL_ATTRS = ctypes.pointer(_PDL_ATTR)

def _params(args) -> tuple:
  """-> (8-byte value slots, one pointer an argument) for cuLaunchKernelEx: a tensor is its address, None 0, an int
    an int32 in the low bytes (little-endian hosts), a tensor map (ctypes array) its own buffer."""
  n = len(args)
  slots, ptrs = (ctypes.c_uint64 * n)(), (ctypes.c_void_p * n)()
  base = ctypes.addressof(slots)
  for i, a in enumerate(args):
    if isinstance(a, torch.Tensor):
      slots[i] = a.data_ptr()
    elif isinstance(a, ctypes.Array):
      ptrs[i] = ctypes.addressof(a)
      continue
    elif a is not None:
      slots[i] = a & 0xFFFFFFFF
    ptrs[i] = base + 8 * i
  return slots, ptrs

class Kernels:
  """One module's kernels. source(name) returns the CUDA text that defines kernel `name` and the keyword arguments
    torch.cuda._compile_kernel takes for it."""

  def __init__(self, owner: str, source):
    self.owner, self.source = owner, source
    self._compiled: dict[str, object] = {}
    self._per_sm: dict[str, int] = {}

  def get(self, name: str, smem: int = 0):
    """The compiled kernel, built on first use. smem: its dynamic shared memory in bytes."""
    k = self._compiled.get(name)
    if k is None:
      src, options = self.source(name)
      k = torch.cuda._compile_kernel(src, name, **options)
      if smem >= 48 * 1024:
        k.set_shared_memory_config(smem)
      self._compiled[name] = k
    return k

  def launch(self, name: str, grid, block, args, smem: int = 0, pdl: bool = False) -> None:
    """Launch kernel `name` on the current stream. pdl=True makes it a programmatic dependent of the previous
        launch on the stream, an edge CUDA graphs capture."""
    global _pdl
    k = self.get(name, smem)
    keep, params = _params(args)  # keep: the slots stay alive until the launch has copied them
    use = pdl and _pdl
    cfg = _LaunchConfig(
      (ctypes.c_uint * 3)(*grid), (ctypes.c_uint * 3)(*block), smem,
      ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),
      _PDL_ATTRS if use else None, 1 if use else 0,
    )
    lib = _driver()
    rc = lib.cuLaunchKernelEx(ctypes.byref(cfg), k.func, params, None)
    if rc != 0 and use:  # a refused PDL attribute: the same launch without it
      cfg.attrs, cfg.nattrs = None, 0
      rc = lib.cuLaunchKernelEx(ctypes.byref(cfg), k.func, params, None)
      if rc == 0:
        _pdl = False
        logger.warning("%s: the driver refused the PDL launch attribute; launching without it from here on", name)
    if rc != 0:
      raise RuntimeError(f"{self.owner}: cuLaunchKernelEx({name}): {rc}")

  def occupancy(self, name: str, smem: int, threads: int = 128) -> int:
    """Resident CTAs per SM of kernel `name` (CUDA occupancy API)."""
    if name not in self._per_sm:
      n = ctypes.c_int()
      lib = _driver()
      rc = lib.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(n), self.get(name, smem).func, threads, smem)
      if rc != 0:
        raise RuntimeError(f"{self.owner}: cuOccupancyMaxActiveBlocksPerMultiprocessor({name}): {rc}")
      self._per_sm[name] = max(1, n.value)
    return self._per_sm[name]

def tensor_map(t: torch.Tensor, dtype: int, dims, strides, box, swizzle: int, l2_promotion: int = 3) -> ctypes.Array:
  """CUtensorMap (cuTensorMapEncodeTiled) over t's memory: dims / box in elements (innermost first), strides in bytes
    of dims 1.., no interleave, L2 promotion 3 = 256 B (2 = 128 B), out-of-bounds elements read as zeros. Encoded on the
    host, so a captured graph keeps the bytes."""
  n = len(dims)
  # a prefill step asks for the same maps at every call
  key = (t.data_ptr(), dtype, tuple(dims), tuple(strides), tuple(box), swizzle, l2_promotion)
  tm = _tmaps.get(key)
  if tm is not None:
    return tm
  if len(_tmaps) >= 4096:
    _tmaps.clear()
  # cuTensorMapEncodeTiled needs a 64-byte-aligned CUtensorMap; ctypes aligns to 8. The view keeps its buffer alive.
  raw = (ctypes.c_uint8 * (128 + 63))()
  tm = (ctypes.c_uint64 * 16).from_buffer(raw, -ctypes.addressof(raw) % 64)
  rc = _driver().cuTensorMapEncodeTiled(
    tm, dtype, n, ctypes.c_void_p(t.data_ptr()), (ctypes.c_uint64 * n)(*dims),
    (ctypes.c_uint64 * (n - 1))(*strides), (ctypes.c_uint32 * n)(*box),
    (ctypes.c_uint32 * n)(*([1] * n)), 0, swizzle, l2_promotion, 0,
  )
  if rc != 0:
    raise RuntimeError(f"muse_spark_sm90_launch: cuTensorMapEncodeTiled: {rc}")
  _tmaps[key] = tm
  return tm

def wgmma_fn(n: int) -> str:
  """CUDA source of wg<n>: d[64 x n] += A[64 x 16] (registers, m16n8k16 fragment layout per warp) * B[n x 16]
    (shared-memory descriptor), FP32 accumulate."""
  k = n // 2
  outs = ", ".join(f'"+f"(d[{i}])' for i in range(k))
  regs = ",".join(f"%{i}" for i in range(k))
  return (
    f"__device__ __forceinline__ void wg{n}(float* d, const u32* a, u64 b) {{\n"
    f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"\n'
    f'    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, '
    f'{{%{k},%{k + 1},%{k + 2},%{k + 3}}}, %{k + 4}, p, 1, 1, 0;\\n}}\\n"\n'
    f'    : {outs}\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));\n}}\n'
  )

_TYPES = r"""typedef unsigned int u32;
typedef unsigned short u16;
#define KD 4096"""
_GRIDDEP = r"""// programmatic dependent launch: wait for the previous grid's results / let the next grid start early
__device__ __forceinline__ void griddep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }"""
_DONE_WAIT = r"""__device__ __forceinline__ void done_wait(const int* c, int need, unsigned ns) {
  unsigned long long t0 = 0, t;
  while (true) {
    int v;
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(c) : "memory");
    if (v >= need) break;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    if (!t0) t0 = t;
    if (t - t0 > WAIT_NS) asm volatile("trap;");
    __nanosleep(ns);
  }
}"""
_BMUL = r"""__device__ __forceinline__ u32 bmul(u32 a, u32 b) {
  u32 d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ u32 rotr(u32 q, int n) { return __funnelshift_r(q, q, n); }"""
_BMULH = r"""__device__ __forceinline__ u32 bmulh(u32 a, u32 s, bool hi) {
  u32 b;
  if (hi) asm("{ .reg .b16 l, h; mov.b32 {l, h}, %1; mov.b32 %0, {h, h}; }" : "=r"(b) : "r"(s));
  else asm("{ .reg .b16 l, h; mov.b32 {l, h}, %1; mov.b32 %0, {l, l}; }" : "=r"(b) : "r"(s));
  return bmul(a, b);
}"""
_DEC8 = r"""__device__ __forceinline__ void dec8(u32 q, u32 s, u32 kc, u32& p0, u32& p1, u32& p2, u32& p3) {
  p0 = bmulh(q & 0x81C081C0u, s, false);
  p1 = bmulh(rotr(q, 22) & 0x81C081C0u, s, true);
  p2 = bmulh(((q & 0x001B001Bu) * kc) & 0x81C081C0u, s, false);
  p3 = bmulh(rotr(q, 19) & 0x81C081C0u, s, true);
}"""
_SCALE2 = r"""__device__ __forceinline__ void scale2(u32 v, u32& s0, u32& s1) {
  u32 h;
  asm("{ .reg .b16 t; cvt.u16.u32 t, %1; cvt.rn.f16x2.e4m3x2 %0, t; }" : "=r"(h) : "r"(v));
  float f0, f1;
  asm("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %2; cvt.f32.f16 %0, lo; cvt.f32.f16 %1, hi; }" : "=f"(f0), "=f"(f1) : "r"(h));
  f0 *= 128.0f;
  f1 *= 128.0f;
  asm("cvt.rn.bf16x2.f32 %0, %1, %1;" : "=r"(s0) : "f"(f0));
  asm("cvt.rn.bf16x2.f32 %0, %1, %1;" : "=r"(s1) : "f"(f1));
}"""
_SCALE4 = r"""__device__ __forceinline__ void scale4_pair(u32 v, u32 k16, u32& sa, u32& sb) {
  sa = __byte_perm(v, 0, 0x4140) * k16 + 0x3F803F80u;
  sb = __byte_perm(v, 0, 0x4342) * k16 + 0x3F803F80u;
}"""
_BF16_CVT = r"""__device__ __forceinline__ u16 f2bf(float f) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }
__device__ __forceinline__ float bf2f(u16 h) { return __uint_as_float((u32)h << 16); }
"""
_WGMMA_SYNC = r"""__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }"""
