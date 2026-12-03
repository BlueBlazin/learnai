"""Zero-boilerplate WebGPU compute runner for standalone WGSL kernel problems.

    from learnai.kit.wgpukit import (
        WGPUContext,
        WGPUBuffer,
        compare_kernels,
        dispatch_wgsl,
        get_context,
        pack_struct,
        pack_u32,
        pack_uniforms,
        time_wgsl,
        webgpu_available,
    )

``wgpu`` is imported lazily on first GPU use so importing this module on CPU-only
machines without ``wgpu`` never fails. Uniform helpers pad payloads to 16-byte
multiples to satisfy WGSL / ``naga`` uniform buffer alignment rules.
"""

from __future__ import annotations

import contextlib
import gc
import math
import statistics
import struct
import time
from collections.abc import Callable, Iterator, Sequence
from typing import Any, Self

import numpy as np

from learnai.kit.counters import Counters

_SUPPORTED_DTYPES = frozenset({np.dtype(np.float32), np.dtype(np.int32), np.dtype(np.uint32)})
_BYTE_ORDERS = frozenset({"@", "=", "<", ">", "!"})

_SHARED_ADAPTER: Any = None
_SHARED_DEVICE: Any = None
_DEFAULT_CONTEXT: WGPUContext | None = None


def _import_wgpu() -> Any:
    try:
        import wgpu
    except ImportError as exc:
        raise RuntimeError(
            "WebGPU support requires the `wgpu` package (install with `--extra webgpu`)"
        ) from exc
    return wgpu


def _request_adapter(wgpu: Any) -> Any:
    adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    if adapter is None:
        adapter = wgpu.gpu.request_adapter_sync()
    return adapter


def _shared_device() -> Any:
    global _SHARED_ADAPTER, _SHARED_DEVICE
    if _SHARED_DEVICE is not None:
        return _SHARED_DEVICE
    wgpu = _import_wgpu()
    if _SHARED_ADAPTER is None:
        adapter = _request_adapter(wgpu)
        if adapter is None:
            raise RuntimeError("no WebGPU adapter available on this machine")
        _SHARED_ADAPTER = adapter
    _SHARED_DEVICE = _SHARED_ADAPTER.request_device_sync()
    return _SHARED_DEVICE


def webgpu_available() -> bool:
    """Return True if ``wgpu`` is installed and a WebGPU adapter can be obtained."""
    try:
        wgpu = _import_wgpu()
        return _request_adapter(wgpu) is not None
    except Exception:  # noqa: BLE001 - missing package or unavailable GPU adapter
        return False


def _pad16(raw: bytes) -> bytes:
    """Pad ``raw`` with zero bytes to a non-empty multiple of 16 bytes."""
    if not raw:
        return b"\x00" * 16
    rem = len(raw) % 16
    return raw if rem == 0 else raw + b"\x00" * (16 - rem)


def pack_uniforms(*values: float | np.generic) -> bytes:
    """Pack scalar ints and floats into a 16-byte-aligned little-endian uniform buffer.

    - ``bool`` packs as unsigned 32-bit integer (``<I``, 0 or 1).
    - Non-negative ints in ``[0, 2**32 - 1]`` pack as ``u32`` (``<I``); negative ints
      in ``[-2**31, -1]`` pack as ``i32`` (``<i``).
    - Floats pack as ``f32`` (``<f``).
    - Output is zero-padded to a multiple of 16 bytes (minimum 16 bytes).
    """
    chunks: list[bytes] = []
    for val in values:
        if isinstance(val, (bool, np.bool_)):
            chunks.append(struct.pack("<I", 1 if val else 0))
        elif isinstance(val, (int, np.integer)):
            ival = int(val)
            if 0 <= ival <= 0xFFFFFFFF:
                chunks.append(struct.pack("<I", ival))
            elif -(1 << 31) <= ival < 0:
                chunks.append(struct.pack("<i", ival))
            else:
                raise ValueError(f"uniform integer {ival} does not fit in 32 bits")
        elif isinstance(val, (float, np.floating)):
            chunks.append(struct.pack("<f", float(val)))
        else:
            raise TypeError(
                f"pack_uniforms accepts int, float, or bool values, got {type(val).__name__}"
            )
    return _pad16(b"".join(chunks))


def pack_u32(*values: int | np.integer) -> bytes:
    """Pack unsigned 32-bit integers into a 16-byte-aligned little-endian uniform buffer."""
    ints: list[int] = []
    for val in values:
        if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
            raise TypeError(f"pack_u32 expects integers, got {type(val).__name__}")
        ival = int(val)
        if not (0 <= ival <= 0xFFFFFFFF):
            raise ValueError(f"pack_u32 value {ival} out of range [0, 2**32 - 1]")
        ints.append(ival)
    raw = struct.pack(f"<{len(ints)}I", *ints) if ints else b""
    return _pad16(raw)


def pack_struct(fmt: str, *values: Any) -> bytes:
    """Pack ``values`` with ``struct`` format ``fmt`` (little-endian by default), padded to 16 B."""
    if not fmt:
        if values:
            raise ValueError("pack_struct received values with an empty format string")
        return b"\x00" * 16
    full_fmt = fmt if fmt[0] in _BYTE_ORDERS else "<" + fmt
    return _pad16(struct.pack(full_fmt, *values))


pack_uniforms_fmt = pack_struct


def _normalize_workgroups(
    workgroups: int | tuple[int, ...] | Sequence[int],
) -> tuple[int, int, int]:
    if isinstance(workgroups, (int, np.integer)) and not isinstance(workgroups, bool):
        dims = (int(workgroups), 1, 1)
    else:
        seq = tuple(int(d) for d in workgroups)
        if not 1 <= len(seq) <= 3:
            raise ValueError(f"workgroups must have 1 to 3 dimensions, got {workgroups!r}")
        dims = (seq[0], seq[1] if len(seq) > 1 else 1, seq[2] if len(seq) > 2 else 1)
    if any(d < 0 for d in dims):
        raise ValueError(f"workgroup dimensions must be non-negative, got {dims!r}")
    return dims


def _normalize_shape(shape: int | Sequence[int]) -> tuple[int, ...]:
    if isinstance(shape, (int, np.integer)) and not isinstance(shape, bool):
        dims = (int(shape),)
    else:
        dims = tuple(int(d) for d in shape)
    if any(d < 0 for d in dims):
        raise ValueError(f"buffer shape dimensions must be non-negative, got {dims!r}")
    return dims


def _normalize_dtype(dtype: Any) -> np.dtype[Any]:
    dt = np.dtype(dtype)
    if dt not in _SUPPORTED_DTYPES:
        raise TypeError(
            f"WGPU buffers support float32, int32, and uint32; got {dt}"
        )
    return dt


class WGPUBuffer:
    """Handle wrapping a ``wgpu.GPUBuffer`` with shape, dtype, and host readback."""

    def __init__(
        self,
        gpu_buffer: Any,
        nbytes: int,
        dtype: np.dtype[Any],
        shape: tuple[int, ...],
        ctx: WGPUContext,
    ) -> None:
        self.gpu_buffer = gpu_buffer
        self.nbytes = int(nbytes)
        self.dtype = np.dtype(dtype)
        self.shape = tuple(shape)
        self._ctx = ctx
        self._freed = False

    @property
    def size(self) -> int:
        return math.prod(self.shape)

    @property
    def freed(self) -> bool:
        return self._freed

    def read(self) -> np.ndarray[Any, Any]:
        """Copy buffer contents back to host memory as a NumPy array."""
        return self._ctx.read(self)

    def free(self) -> None:
        """Destroy the underlying GPU buffer and update live allocation accounting."""
        self._ctx.free(self)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.free()

    def __repr__(self) -> str:
        status = ", freed" if self._freed else ""
        return f"WGPUBuffer(shape={self.shape}, dtype={self.dtype}, nbytes={self.nbytes}{status})"


class WGPUContext:
    """WebGPU compute execution context with pipeline caching, buffer tracking, and timing.

    Instrumentation counters are exposed on ``self.counters``:
    ``dispatches``, ``pipelines_compiled``, ``buffers_allocated``, ``bytes_allocated``,
    ``peak_bytes``, and ``readbacks``.
    """

    def __init__(self, device: Any = None) -> None:
        self._device = device
        self._pipelines: dict[tuple[str, str], Any] = {}
        self._sync_buf: Any = None
        self.counters = Counters(
            "dispatches",
            "pipelines_compiled",
            "buffers_allocated",
            "bytes_allocated",
            "peak_bytes",
            "readbacks",
        )
        self._live_bytes = 0
        self._live_buffers: dict[int, int] = {}
        self._owned_buffers: list[WGPUBuffer] = []

    def _ensure_device(self) -> Any:
        if self._device is None:
            self._device = _shared_device()
        return self._device

    def reset_counters(self) -> None:
        """Reset all instrumentation counters and live peak tracking to zero."""
        self.counters.reset()
        self._live_bytes = 0
        self._live_buffers.clear()

    @contextlib.contextmanager
    def fresh_counters(self) -> Iterator[WGPUContext]:
        """Reset counters on entry and yield this context for scoped cost checks."""
        self.reset_counters()
        yield self

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        for buf in list(self._owned_buffers):
            if not buf._freed:
                self.free(buf)
        self._owned_buffers.clear()

    def _record_alloc(self, buf: WGPUBuffer) -> None:
        nbytes = buf.nbytes
        self.counters.add("buffers_allocated", 1)
        self.counters.add("bytes_allocated", nbytes)
        self._live_buffers[id(buf)] = nbytes
        self._live_bytes += nbytes
        if self._live_bytes > self.counters.peak_bytes:
            self.counters.add("peak_bytes", self._live_bytes - self.counters.peak_bytes)
        self._owned_buffers.append(buf)

    def upload(self, arr: np.ndarray[Any, Any] | Any, *, usage: int | None = None) -> WGPUBuffer:
        """Upload a contiguous ``float32``/``int32``/``uint32`` NumPy array to GPU storage."""
        wgpu = _import_wgpu()
        dev = self._ensure_device()
        np_arr = np.ascontiguousarray(np.asarray(arr))
        dt = _normalize_dtype(np_arr.dtype)
        buf_usage = (
            usage
            if usage is not None
            else (
                wgpu.BufferUsage.STORAGE
                | wgpu.BufferUsage.COPY_SRC
                | wgpu.BufferUsage.COPY_DST
            )
        )
        raw = np_arr.tobytes() or b"\x00\x00\x00\x00"
        gpu_buf = dev.create_buffer_with_data(data=raw, usage=buf_usage)
        buf = WGPUBuffer(gpu_buf, np_arr.nbytes, dt, np_arr.shape, self)
        self._record_alloc(buf)
        return buf

    def alloc(
        self,
        shape: int | Sequence[int],
        dtype: Any = np.float32,
        *,
        usage: int | None = None,
    ) -> WGPUBuffer:
        """Allocate a zero-initialized GPU storage buffer of ``shape`` and ``dtype``."""
        wgpu = _import_wgpu()
        dev = self._ensure_device()
        dims = _normalize_shape(shape)
        dt = _normalize_dtype(dtype)
        nbytes = math.prod(dims) * dt.itemsize
        buf_usage = (
            usage
            if usage is not None
            else (
                wgpu.BufferUsage.STORAGE
                | wgpu.BufferUsage.COPY_SRC
                | wgpu.BufferUsage.COPY_DST
            )
        )
        gpu_buf = dev.create_buffer(size=max(4, nbytes), usage=buf_usage)
        buf = WGPUBuffer(gpu_buf, nbytes, dt, dims, self)
        self._record_alloc(buf)
        return buf

    def free(self, buf: WGPUBuffer) -> None:
        """Destroy ``buf`` on the GPU and subtract its live bytes from ``peak_bytes`` tracking."""
        if buf._freed:
            return
        buf._freed = True
        destroy = getattr(buf.gpu_buffer, "destroy", None)
        if callable(destroy):
            destroy()
        tracked = self._live_buffers.pop(id(buf), 0)
        if tracked:
            self._live_bytes = max(0, self._live_bytes - tracked)

    def compile(self, wgsl: str, entry_point: str = "main") -> Any:
        """Compile ``wgsl`` into a ``GPUComputePipeline``, caching by ``(wgsl, entry_point)``."""
        key = (wgsl, entry_point)
        pipe = self._pipelines.get(key)
        if pipe is not None:
            return pipe
        dev = self._ensure_device()
        module = dev.create_shader_module(code=wgsl)
        pipe = dev.create_compute_pipeline(
            layout="auto",
            compute={"module": module, "entry_point": entry_point},
        )
        self._pipelines[key] = pipe
        self.counters.add("pipelines_compiled", 1)
        return pipe

    def _build_bind_group(
        self,
        pipeline: Any,
        bindings: Sequence[WGPUBuffer | bytes | bytearray | memoryview],
    ) -> tuple[Any, list[Any]]:
        wgpu = _import_wgpu()
        dev = self._ensure_device()
        entries: list[dict[str, Any]] = []
        temp_buffers: list[Any] = []
        for idx, item in enumerate(bindings):
            if isinstance(item, WGPUBuffer):
                if item._freed:
                    raise RuntimeError(f"binding {idx} is a freed WGPUBuffer")
                gpu_buf = item.gpu_buffer
                entries.append(
                    {"binding": idx, "resource": {"buffer": gpu_buf, "offset": 0, "size": gpu_buf.size}}
                )
            elif isinstance(item, (bytes, bytearray, memoryview)):
                payload = _pad16(bytes(item))
                ubuf = dev.create_buffer_with_data(
                    data=payload,
                    usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
                )
                temp_buffers.append(ubuf)
                entries.append(
                    {"binding": idx, "resource": {"buffer": ubuf, "offset": 0, "size": ubuf.size}}
                )
            else:
                raise TypeError(
                    f"binding {idx} must be a WGPUBuffer or uniform bytes, got {type(item).__name__}"
                )
        bind_group = dev.create_bind_group(
            layout=pipeline.get_bind_group_layout(0),
            entries=entries,
        )
        return bind_group, temp_buffers

    def dispatch(
        self,
        wgsl: str,
        bindings: Sequence[WGPUBuffer | bytes | bytearray | memoryview],
        workgroups: int | tuple[int, ...] | Sequence[int],
        *,
        entry_point: str = "main",
    ) -> None:
        """Compile (cached) and submit one WGSL compute dispatch with automatic bind-group layout."""
        gx, gy, gz = _normalize_workgroups(workgroups)
        if gx == 0 or gy == 0 or gz == 0:
            return
        dev = self._ensure_device()
        pipeline = self.compile(wgsl, entry_point=entry_point)
        bind_group, _temp = self._build_bind_group(pipeline, bindings)
        encoder = dev.create_command_encoder()
        pass_enc = encoder.begin_compute_pass()
        pass_enc.set_pipeline(pipeline)
        pass_enc.set_bind_group(0, bind_group)
        pass_enc.dispatch_workgroups(gx, gy, gz)
        pass_enc.end()
        dev.queue.submit([encoder.finish()])
        self.counters.add("dispatches", 1)

    def read(self, buf: WGPUBuffer) -> np.ndarray[Any, Any]:
        """Read ``buf`` from GPU memory back to a NumPy array and increment ``readbacks``."""
        if buf._freed:
            raise RuntimeError("cannot read from a freed WGPUBuffer")
        if buf.nbytes == 0:
            self.counters.add("readbacks", 1)
            return np.empty(buf.shape, dtype=buf.dtype)
        dev = self._ensure_device()
        raw = dev.queue.read_buffer(buf.gpu_buffer, 0, buf.nbytes)
        self.counters.add("readbacks", 1)
        return np.frombuffer(raw, dtype=buf.dtype).copy().reshape(buf.shape)

    def sync(self) -> None:
        """Block until all previously submitted GPU work completes (4-byte readback fence)."""
        wgpu = _import_wgpu()
        dev = self._ensure_device()
        if self._sync_buf is None:
            self._sync_buf = dev.create_buffer(
                size=4,
                usage=wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST,
            )
        dev.queue.read_buffer(self._sync_buf, 0, 4)

    def run_kernel(
        self,
        wgsl: str,
        inputs: Sequence[np.ndarray[Any, Any] | WGPUBuffer],
        output_specs: Sequence[tuple[Any, Any] | int | tuple[int, ...]],
        workgroups: int | tuple[int, ...] | Sequence[int],
        uniforms: bytes | bytearray | memoryview | None = None,
        *,
        entry_point: str = "main",
    ) -> list[np.ndarray[Any, Any]]:
        """Upload inputs, allocate outputs, dispatch ``wgsl``, read outputs, and free temporaries."""
        in_bufs: list[WGPUBuffer] = []
        temp_bufs: list[WGPUBuffer] = []
        out_bufs: list[WGPUBuffer] = []
        try:
            for item in inputs:
                if isinstance(item, WGPUBuffer):
                    in_bufs.append(item)
                else:
                    buf = self.upload(item)
                    in_bufs.append(buf)
                    temp_bufs.append(buf)
            for spec in output_specs:
                shape, dtype = _parse_output_spec(spec)
                obuf = self.alloc(shape, dtype=dtype)
                out_bufs.append(obuf)
                temp_bufs.append(obuf)
            bindings: list[WGPUBuffer | bytes | bytearray | memoryview] = [*in_bufs, *out_bufs]
            if uniforms is not None:
                bindings.append(uniforms)
            self.dispatch(wgsl, bindings, workgroups, entry_point=entry_point)
            return [self.read(obuf) for obuf in out_bufs]
        finally:
            for buf in temp_bufs:
                self.free(buf)

    def time_kernel(
        self,
        wgsl: str,
        bindings: Sequence[WGPUBuffer | bytes | bytearray | memoryview],
        workgroups: int | tuple[int, ...] | Sequence[int],
        *,
        warmup: int = 3,
        iters: int = 10,
        repeats: int = 5,
        entry_point: str = "main",
    ) -> float:
        """Return median GPU execution time in milliseconds per dispatch.

        Compiles and binds once, runs ``warmup`` untimed dispatches + sync, then times
        ``repeats`` batches of ``iters`` back-to-back dispatches synced cleanly via a
        4-byte readback fence. Does not increment user dispatch/readback counters.
        """
        if iters <= 0 or repeats <= 0 or warmup < 0:
            raise ValueError("warmup must be >= 0 and iters/repeats must be > 0")
        gx, gy, gz = _normalize_workgroups(workgroups)
        if gx == 0 or gy == 0 or gz == 0:
            return 0.0
        dev = self._ensure_device()
        pipeline = self.compile(wgsl, entry_point=entry_point)
        bind_group, _temp = self._build_bind_group(pipeline, bindings)

        def submit_batch(n: int) -> None:
            encoder = dev.create_command_encoder()
            pass_enc = encoder.begin_compute_pass()
            pass_enc.set_pipeline(pipeline)
            pass_enc.set_bind_group(0, bind_group)
            for _ in range(n):
                pass_enc.dispatch_workgroups(gx, gy, gz)
            pass_enc.end()
            dev.queue.submit([encoder.finish()])
            self.sync()

        if warmup > 0:
            submit_batch(warmup)

        samples_ms: list[float] = []
        was_enabled = gc.isenabled()
        gc.disable()
        try:
            for _ in range(repeats):
                t0 = time.perf_counter()
                submit_batch(iters)
                t1 = time.perf_counter()
                samples_ms.append((t1 - t0) * 1000.0 / iters)
        finally:
            if was_enabled:
                gc.enable()
        return float(statistics.median(samples_ms))

    def compare_kernels(
        self,
        candidate_fn: Callable[[], Any],
        baseline_fn: Callable[[], Any],
        *,
        warmup: int = 3,
        repeats: int = 7,
    ) -> tuple[float, float, float]:
        """Interleaved GPU comparison returning ``(candidate_ms, baseline_ms, ratio)``."""
        return compare_kernels(
            candidate_fn,
            baseline_fn,
            warmup=warmup,
            repeats=repeats,
            sync_fn=self.sync,
        )


def _parse_output_spec(spec: Any) -> tuple[tuple[int, ...], np.dtype[Any]]:
    if isinstance(spec, tuple) and len(spec) == 2:
        first, second = spec
        # Distinguish ((M, N), np.float32) or (N, np.float32) from a 2-D shape (M, N).
        if not isinstance(second, (int, np.integer)):
            return _normalize_shape(first), _normalize_dtype(second)
    return _normalize_shape(spec), np.dtype(np.float32)


def get_context() -> WGPUContext:
    """Return the process-wide cached ``WGPUContext``."""
    global _DEFAULT_CONTEXT
    if _DEFAULT_CONTEXT is None:
        _DEFAULT_CONTEXT = WGPUContext()
    return _DEFAULT_CONTEXT


def dispatch_wgsl(
    wgsl: str,
    bindings: Sequence[WGPUBuffer | bytes | bytearray | memoryview],
    workgroups: int | tuple[int, ...] | Sequence[int],
    *,
    entry_point: str = "main",
    ctx: WGPUContext | None = None,
) -> None:
    """Convenience wrapper calling ``(ctx or get_context()).dispatch(...)``."""
    (ctx if ctx is not None else get_context()).dispatch(
        wgsl, bindings, workgroups, entry_point=entry_point
    )


def time_wgsl(
    wgsl: str,
    bindings: Sequence[WGPUBuffer | bytes | bytearray | memoryview],
    workgroups: int | tuple[int, ...] | Sequence[int],
    *,
    warmup: int = 3,
    iters: int = 10,
    repeats: int = 5,
    entry_point: str = "main",
    ctx: WGPUContext | None = None,
) -> float:
    """Convenience wrapper calling ``(ctx or get_context()).time_kernel(...)``."""
    return (ctx if ctx is not None else get_context()).time_kernel(
        wgsl,
        bindings,
        workgroups,
        warmup=warmup,
        iters=iters,
        repeats=repeats,
        entry_point=entry_point,
    )


def compare_kernels(
    candidate_fn: Callable[[], Any],
    baseline_fn: Callable[[], Any],
    *,
    warmup: int = 3,
    repeats: int = 7,
    sync_fn: Callable[[], None] | None = None,
) -> tuple[float, float, float]:
    """Interleaved relative-speed comparison of two zero-argument callables.

    Runs ``warmup`` untimed calls of each callable, then ``repeats`` rounds alternating
    which callable runs first to cancel thermal drift and background noise. Returns
    ``(candidate_median_ms, baseline_median_ms, ratio)`` where
    ``ratio = candidate_median_ms / baseline_median_ms`` (``< 1.0`` means candidate is
    faster).
    """
    if warmup < 0 or repeats <= 0:
        raise ValueError("warmup must be >= 0 and repeats must be > 0")

    def run_once(fn: Callable[[], Any]) -> float:
        t0 = time.perf_counter()
        fn()
        if sync_fn is not None:
            sync_fn()
        t1 = time.perf_counter()
        return (t1 - t0) * 1000.0

    for _ in range(warmup):
        candidate_fn()
        if sync_fn is not None:
            sync_fn()
        baseline_fn()
        if sync_fn is not None:
            sync_fn()

    cand_samples: list[float] = []
    base_samples: list[float] = []
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        for r in range(repeats):
            if r % 2 == 0:
                cand_samples.append(run_once(candidate_fn))
                base_samples.append(run_once(baseline_fn))
            else:
                base_samples.append(run_once(baseline_fn))
                cand_samples.append(run_once(candidate_fn))
    finally:
        if was_enabled:
            gc.enable()

    cand_ms = float(statistics.median(cand_samples))
    base_ms = float(statistics.median(base_samples))
    ratio = cand_ms / base_ms if base_ms > 0.0 else float("inf")
    return cand_ms, base_ms, ratio
