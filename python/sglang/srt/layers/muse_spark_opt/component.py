import logging
import os
import sys
import zlib
from typing import Any, Callable, Optional
import torch
logger = logging.getLogger(__name__)
_REGISTRY: dict = {}
class Component:
    def __init__(
        self,
        *,
        name: str,
        enabled: bool,
        build: Callable[[], Callable],
        self_test: Callable[..., None],
        rank_local_fallback: bool = True,
        collective_self_test: bool = False,
    ) -> None:
        self.name = name
        self._rank_local_fallback = rank_local_fallback
        self._collective_self_test = collective_self_test
        self._enabled = enabled
        self._build = build
        self._self_test = self_test
        self._run: Optional[Callable] = None
        self._loaded = False
        self._reason = ""
        _REGISTRY[name] = self
    @property
    def active(self) -> bool:
        return self._run is not None
    @property
    def loaded(self) -> bool:
        return self._loaded
    def load(self, **context: Any) -> None:
        if self._loaded:
            return
        self._loaded = True
        run, reason = None, "switched off in code"
        if self._enabled:
            run, reason = self._build_and_test(context)
        if not _all_ranks_agree(run is not None) and run is not None:
            run, reason = None, "off on another rank"
        self._run = run
        self._reason = "" if run is not None else reason
        if run is not None:
            logger.info("muse_spark_opt %s: on", self.name)
        else:
            logger.warning("muse_spark_opt %s: off, stock op (%s)", self.name, reason)
    def _build_and_test(self, context: dict) -> tuple:
        previous = torch.get_default_dtype()
        torch.set_default_dtype(torch.float32)
        try:
            try:
                run, failure = self._build(), None
            except Exception as exc:
                run, failure = None, exc
            if self._collective_self_test and not _all_ranks_agree(failure is None):
                return None, f"{type(failure).__name__}: {failure}" if failure is not None else "build failed on another rank"
            if failure is not None:
                return None, f"{type(failure).__name__}: {failure}"
            self._self_test(run, **context)
            return run, ""
        except Exception as exc:
            return None, f"{type(exc).__name__}: {exc}"
        finally:
            torch.set_default_dtype(previous)
    def call(self, stock: Callable, /, *args: Any, **kwargs: Any) -> Any:
        run = self._run
        if run is None:
            return stock(*args, **kwargs)
        try:
            return run(*args, **kwargs)
        except Exception as exc:
            if not self._rank_local_fallback or (
                torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
            ):
                logger.error("muse_spark_opt %s: run-time error, no fallback (%s: %s)", self.name, type(exc).__name__, exc)
                raise
            self._run = None
            self._reason = f"after a run-time error, {type(exc).__name__}: {exc}"
            logger.warning(
                "muse_spark_opt %s: off after a run-time error, stock op (%s: %s)",
                self.name,
                type(exc).__name__,
                exc,
            )
            return stock(*args, **kwargs)
def summary() -> str:
    parts = []
    for name, component in _REGISTRY.items():
        if not component.loaded:
            parts.append(f"{name}=unloaded")
        elif component.active:
            parts.append(f"{name}=on")
        else:
            parts.append(f"{name}=off({_brief(component._reason)})")
    if MEMORY_CENSUS:
        parts.append(memory_census())
    return f"[muse-opt] torch={torch.__version__} cuda={torch.version.cuda} " + " ".join(parts)
MEMORY_CENSUS = False
def memory_census(*, groups: int = 24) -> str:
    try:
        import gc
        gib = 2**30
        free, device_total = torch.cuda.mem_get_info()
        seen, by_kind = set(), {}
        for obj in gc.get_objects():
            if not issubclass(type(obj), torch.Tensor) or not obj.is_cuda:
                continue
            try:
                storage = obj.untyped_storage()
                pointer, nbytes = storage.data_ptr(), storage.nbytes()
            except Exception:
                continue
            if pointer in seen:
                continue
            seen.add(pointer)
            kind = (tuple(obj.shape), str(obj.dtype).replace("torch.", ""))
            count, total_bytes = by_kind.get(kind, (0, 0))
            by_kind[kind] = (count + 1, total_bytes + nbytes)
        largest = sorted(by_kind.items(), key=lambda item: -item[1][1])[:groups]
        listed = " ".join(f"{count}x{list(shape)}{dtype}={nbytes / gib:.2f}" for (shape, dtype), (count, nbytes) in largest)
        return (
            f"| mem GiB: device_used={(device_total - free) / gib:.2f} allocated={torch.cuda.memory_allocated() / gib:.2f} "
            f"reserved={torch.cuda.memory_reserved() / gib:.2f} tensors={sum(n for _, n in by_kind.values()) / gib:.2f} | {listed}"
        )
    except Exception as exc:
        return f"| mem census failed ({type(exc).__name__}: {exc})"
def _brief(reason: str) -> str:
    lines = reason.splitlines()
    errors = [line.strip() for line in lines[1:] if "error" in line.lower()]
    return " | ".join(([lines[0][:160]] if lines else []) + [line[:300] for line in errors[:4]])
class AgreementOutOfStep(BaseException):
    pass
def _all_ranks_agree(ok: bool) -> bool:
    try:
        from sglang.srt.runtime_context import get_parallel
        group = get_parallel().tp_group
    except Exception:
        return ok
    if group is None or group.world_size <= 1:
        return ok
    caller = sys._getframe(1)
    site = f"{os.path.basename(caller.f_code.co_filename)}:{caller.f_code.co_name}:{caller.f_lineno}"
    mine = torch.tensor([zlib.crc32(site.encode()), int(ok)], dtype=torch.int64)
    every = [torch.zeros_like(mine) for _ in range(group.world_size)]
    torch.distributed.all_gather(every, mine, group=group.cpu_group)
    if len({int(t[0]) for t in every}) != 1:
        logger.error("muse_spark_opt: ranks out of step at the agreement %s", site)
        raise AgreementOutOfStep(f"muse_spark_opt: ranks out of step at the agreement {site}")
    return all(bool(t[1]) for t in every)
def run_phases(*, prepare: Callable[[], Any], collectives: Callable[[Any], Any], compare: Callable[[Any, Any], None]) -> None:
    state, failure = None, None
    try:
        state = prepare()
    except Exception as exc:
        failure = exc
    if not _all_ranks_agree(failure is None):
        raise AssertionError(f"self-test setup failed ({type(failure).__name__}: {failure})" if failure is not None else "self-test setup failed on another rank")
    compare(state, collectives(state))
def relative_error(got: torch.Tensor, want: torch.Tensor) -> float:
    got, want = got.float(), want.float()
    return ((got - want).norm() / want.norm().clamp_min(1e-6)).item()
def check_close(
    got: torch.Tensor, want: torch.Tensor, *, tol: float, what: str
) -> None:
    if got.shape != want.shape or got.dtype != want.dtype:
        raise AssertionError(
            f"{what}: got {got.dtype}{tuple(got.shape)}, want {want.dtype}{tuple(want.shape)}"
        )
    error = relative_error(got, want)
    if not error <= tol:
        raise AssertionError(f"{what}: relative error {error:.3e} > {tol:.0e}")
def run_in_cuda_graph(fn: Callable[[], Any]) -> Any:
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        fn()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    graph.replay()
    torch.cuda.synchronize()
    return _copy(out)
def _copy(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.clone()
    return type(value)(_copy(item) for item in value)
