"""Content-addressed native builds. Source stays readable in the patch."""
import hashlib
from pathlib import Path
import torch
from torch.utils.cpp_extension import load_inline as _load_inline


def source(path):
    return Path(path).read_text()


def load_inline(name, **kwargs):
    identity = repr((torch.__version__, torch.version.cuda, kwargs)).encode()
    return _load_inline(name=name + '_' + hashlib.sha256(identity).hexdigest()[:16], **kwargs)


def grouped(fast=False):
    if fast not in _GROUPED:
        root = Path(__file__).parent
        _GROUPED[fast] = load_inline('muse_serving_grouped', cpp_sources=source(root/'grouped.cpp'),
            cuda_sources=source(root/'grouped.cu'), extra_cuda_cflags=[
                '-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a',
                '--use_fast_math', f'-DMOE_FAST_SCALE={int(fast)}'])
        _GROUPED[fast].moe_init(227*1024)
    return _GROUPED[fast]


def glue():
    global _GLUE
    if _GLUE is None:
        _GLUE = load_inline('muse_serving_glue', cpp_sources='',
            cuda_sources=source(Path(__file__).with_name('glue.cu')),
            extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'])
    return _GLUE


def persistent(defines):
    """Selected decode variants with layer-owned prepared tensor maps."""
    key = tuple(defines)
    if key not in _PERSISTENT:
        root = Path(__file__).parent
        flags = ['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a',
                 '-DOKC_NS=3', '-DOKC_NSF=3', '-DOKC_DQ7=1', *key]
        mod = load_inline('muse_serving_persistent_' + hashlib.sha256(repr(key).encode()).hexdigest()[:12],
            cpp_sources=source(root/'persistent.cpp'), cuda_sources=source(root/'persistent.cu'),
            functions=['okc_prepare_maps', 'okc_run', 'okc_set_pdl'], extra_cuda_cflags=flags)
        mod.okc_set_pdl(0)
        _PERSISTENT[key] = mod
    return _PERSISTENT[key]


_GROUPED = {}
_GLUE = None
_PERSISTENT = {}
