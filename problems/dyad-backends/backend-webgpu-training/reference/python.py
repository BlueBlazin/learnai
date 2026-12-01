"""backends: NumPy and WebGPU device backends for dyad.

Implements two additional ``dyad.Device`` backends against the fixed device
contract of ``dyad``:

- ``NumpyDevice`` (registered as ``"numpy"``): flat 1-D NumPy storage buffers with
  vectorized position-array kernels (``fill``, ``copy``, ``unary``, ``binary``,
  ``where``, ``reduce``, ``matmul``, ``take``, ``put``, ``put_add``).
- ``FastNumpyDevice`` (subclass of ``NumpyDevice``, upgrades ``"numpy"``): skips
  position arrays via ``is_contiguous``, ``coalesce_axes``, and zero-copy strided
  NumPy views (``as_numpy_view``).
- ``WebGPUDevice`` (registered as ``"webgpu"``): ``wgpu`` GPU storage buffers and
  WGSL compute shaders supporting ``float32``, ``int64`` (32-bit on GPU), and
  ``bool`` (32-bit ``0u``/``1u`` on GPU), with pipeline caching, GPU-side aliasing
  snapshots, race-free reductions, batched ``matmul``, and atomic ``put_add`` so
  unmodified ``nabla`` trains directly on the GPU.
"""

import array
import math
import random
import struct

import numpy as np
import wgpu

# isort: split
import dyad as dd
import nabla as nb

# =====================================================================================
# Part A: The NumPy backend.
# =====================================================================================

# ---- backend-numpy-memory (given) ----

_NP_DTYPE = {
    dd.float32: np.dtype(np.float32),
    dd.float64: np.dtype(np.float64),
    dd.int64: np.dtype(np.int64),
    dd.bool: np.dtype(np.bool_),
}

_DD_DTYPE = {np_dt: dd_dt for dd_dt, np_dt in _NP_DTYPE.items()}


# ---- backend-numpy-memory ----


def _view_positions(view):
    """Return a flat 1-D ``np.intp`` array of storage positions for ``view`` in row-major order.

    ``view`` is a ``dd.View(buffer, offset, shape, strides)``. A shape containing 0
    returns an empty 1-D array; a 0-d view returns ``np.array([offset], dtype=np.intp)``.
    """
    _, offset, shape, strides = view
    if 0 in shape:
        return np.empty(0, dtype=np.intp)
    pos = np.array([offset], dtype=np.intp)
    for size, stride in zip(shape, strides):
        step = np.arange(size, dtype=np.intp) * stride
        pos = (pos[:, None] + step[None, :]).ravel()
    return pos


# ---- backend-numpy-elementwise ----


def _np_unary(op, x):
    """Apply the unary operation ``op`` (a key of ``dd.UNARY_FUNCTIONS``) to NumPy array ``x``."""
    with np.errstate(all="ignore"):
        if op == "neg":
            return -x
        if op == "abs":
            return np.abs(x)
        if op == "exp":
            return np.exp(x)
        if op == "log":
            return np.log(x)
        if op == "sqrt":
            return np.sqrt(x)
        if op == "tanh":
            return np.tanh(x)
        if op == "logical_not":
            return np.logical_not(x)
        if op == "bitwise_not":
            return np.bitwise_not(x)
        if op == "isnan":
            return np.isnan(x)
    raise ValueError(f"unknown unary op: {op!r}")


def _np_binary(op, x, y):
    """Apply the binary operation ``op`` (a key of ``dd.BINARY_FUNCTIONS``) to NumPy arrays ``x, y``."""
    with np.errstate(all="ignore"):
        if op == "add":
            return x + y
        if op == "sub":
            return x - y
        if op == "mul":
            return x * y
        if op == "div":
            return np.divide(x, y)
        if op == "pow":
            if x.dtype == np.int64:
                pos_pow = np.power(x, np.maximum(y, 0))
                neg_pow = np.where(
                    x == 1,
                    1,
                    np.where(x == -1, np.where((y & 1) == 0, 1, -1), 0),
                )
                return np.where(y < 0, neg_pow, pos_pow).astype(np.int64)
            return np.power(x, y)
        if op == "maximum":
            return np.maximum(x, y)
        if op == "minimum":
            return np.minimum(x, y)
        if op == "eq":
            return x == y
        if op == "ne":
            return x != y
        if op == "lt":
            return x < y
        if op == "le":
            return x <= y
        if op == "gt":
            return x > y
        if op == "ge":
            return x >= y
        if op == "logical_and":
            return np.logical_and(x, y)
        if op == "logical_or":
            return np.logical_or(x, y)
        if op == "logical_xor":
            return np.logical_xor(x, y)
        if op == "bitwise_and":
            return np.bitwise_and(x, y)
        if op == "bitwise_or":
            return np.bitwise_or(x, y)
        if op == "bitwise_xor":
            return np.bitwise_xor(x, y)
    raise ValueError(f"unknown binary op: {op!r}")


# ---- backend-numpy-reduce-matmul (given) ----

_REDUCE_UFUNCS = {
    "add": np.add,
    "mul": np.multiply,
    "maximum": np.maximum,
    "minimum": np.minimum,
    "logical_and": np.logical_and,
    "logical_or": np.logical_or,
}


# ---- backend-numpy-memory ----


class NumpyDevice(dd.Device):
    """A ``dyad.Device`` backed by flat 1-D NumPy arrays and vectorized kernels."""

    name = "numpy"
    dtypes = (dd.float32, dd.float64, dd.int64, dd.bool)

    # ---- backend-numpy-memory ----

    def allocate(self, n, dtype):
        """Return a zero-filled 1-D NumPy buffer of ``n`` elements of ``dtype``."""
        return np.zeros(n, dtype=_NP_DTYPE[dtype])

    def upload(self, values, dtype):
        """Return a 1-D NumPy buffer holding ``values`` cast to ``dtype``."""
        cast = dtype.python_type
        with np.errstate(over="ignore"):
            return np.array([cast(v) for v in values], dtype=_NP_DTYPE[dtype])

    def download(self, buffer):
        """Return every element of ``buffer`` as a flat list of native Python values."""
        return buffer.tolist()

    def read(self, buffer, position):
        """Return the element at ``position`` as a native Python ``bool``, ``int``, or ``float``."""
        return buffer[position].item()

    def write(self, buffer, position, value):
        """Cast ``value`` to the buffer's dtype and store it at ``position``."""
        dtype = _DD_DTYPE[buffer.dtype]
        with np.errstate(over="ignore"):
            buffer[position] = dtype.python_type(value)

    def fill(self, dst, value):
        """Set every cell covered by ``dst`` to ``value`` cast to the buffer's dtype."""
        if 0 in dst.shape:
            return
        dtype = _DD_DTYPE[dst.buffer.dtype]
        with np.errstate(over="ignore"):
            dst.buffer[_view_positions(dst)] = dtype.python_type(value)

    def copy(self, dst, src):
        """Copy elements from ``src`` into ``dst``, casting to ``dst``'s dtype."""
        if 0 in dst.shape:
            return
        vals = src.buffer[_view_positions(src)]
        with np.errstate(all="ignore"):
            dst.buffer[_view_positions(dst)] = vals.astype(dst.buffer.dtype, copy=False)

    # ---- backend-numpy-elementwise ----

    def unary(self, op, dst, src):
        """Apply unary ``op`` to ``src`` and write into ``dst``."""
        if 0 in dst.shape:
            return
        vals = src.buffer[_view_positions(src)]
        dst.buffer[_view_positions(dst)] = _np_unary(op, vals)

    def binary(self, op, dst, a, b):
        """Apply binary ``op`` to ``a`` and ``b`` and write into ``dst``."""
        if 0 in dst.shape:
            return
        x = a.buffer[_view_positions(a)]
        y = b.buffer[_view_positions(b)]
        dst.buffer[_view_positions(dst)] = _np_binary(op, x, y)

    def where(self, dst, condition, a, b):
        """Write ``a`` where ``condition`` is true and ``b`` elsewhere into ``dst``."""
        if 0 in dst.shape:
            return
        c = condition.buffer[_view_positions(condition)]
        x = a.buffer[_view_positions(a)]
        y = b.buffer[_view_positions(b)]
        dst.buffer[_view_positions(dst)] = np.where(c, x, y)

    # ---- backend-numpy-reduce-matmul ----

    def reduce(self, op, dst, src):
        """Fold ``src`` into ``dst`` along the stride-0 axes of ``dst`` using ``op``."""
        if 0 in src.shape:
            return
        ufunc = _REDUCE_UFUNCS[op]
        vals = src.buffer[_view_positions(src)]
        dst_pos = _view_positions(dst)
        with np.errstate(all="ignore"):
            ufunc.at(dst.buffer, dst_pos, vals)

    def matmul(self, dst, a, b):
        """Batched matrix product ``(B, n, m) @ (B, m, p) -> (B, n, p)``."""
        batches, n, m = a.shape
        p = b.shape[2]
        if batches == 0 or n == 0 or p == 0:
            return
        if m == 0:
            self.fill(dst, 0)
            return
        a_mat = a.buffer[_view_positions(a)].reshape(batches, n, m)
        b_mat = b.buffer[_view_positions(b)].reshape(batches, m, p)
        with np.errstate(all="ignore"):
            out = np.matmul(a_mat, b_mat)
        dst.buffer[_view_positions(dst)] = out.ravel()

    # ---- backend-numpy-positions ----

    def take(self, dst, src_buffer, positions):
        """Gather ``dst[i] = src_buffer[positions[i]]``."""
        if 0 in dst.shape:
            return
        idx = positions.buffer[_view_positions(positions)]
        dst.buffer[_view_positions(dst)] = src_buffer[idx]

    def put(self, dst_buffer, positions, src):
        """Scatter ``dst_buffer[positions[i]] = src[i]``."""
        if 0 in positions.shape:
            return
        idx = positions.buffer[_view_positions(positions)]
        vals = src.buffer[_view_positions(src)]
        dst_buffer[idx] = vals

    def put_add(self, dst_buffer, positions, src):
        """Accumulate ``dst_buffer[positions[i]] += src[i]`` (logical OR for bool)."""
        if 0 in positions.shape:
            return
        idx = positions.buffer[_view_positions(positions)]
        vals = src.buffer[_view_positions(src)]
        with np.errstate(over="ignore"):
            if dst_buffer.dtype == np.bool_:
                np.logical_or.at(dst_buffer, idx, vals)
            else:
                np.add.at(dst_buffer, idx, vals)


# ---- backend-numpy-memory (given) ----

numpy_device = dd.register_device(NumpyDevice())


# =====================================================================================
# Fast paths for the NumPy backend.
# =====================================================================================

# ---- backend-fast-paths (given) ----


def _is_non_overlapping_view(shape, strides):
    """Return True when distinct index tuples within ``shape`` map to distinct cells."""
    if 0 in shape or not shape:
        return True
    active = sorted((s, n) for n, s in zip(shape, strides) if n > 1)
    if any(s == 0 for s, _ in active):
        return False
    max_offset = 0
    for stride, size in active:
        if stride <= max_offset:
            return False
        max_offset += (size - 1) * stride
    return True


# ---- backend-fast-paths ----


def is_contiguous(view):
    """Return True if ``view`` is laid out contiguously in row-major order."""
    _, _, shape, strides = view
    if 0 in shape:
        return True
    expected = 1
    for size, stride in zip(reversed(shape), reversed(strides)):
        if size == 1:
            continue
        if stride != expected:
            return False
        expected *= size
    return True


def coalesce_axes(views):
    """Merge adjacent axes that are contiguous in every view of ``views``.

    Drops size-1 axes and merges adjacent axes ``(d, d + 1)`` whenever
    ``v.strides[d] == shape[d + 1] * v.strides[d + 1]`` for every view ``v``.
    Returns a tuple of views with the coalesced shape and strides.
    """
    shape = views[0].shape
    if 0 in shape:
        return tuple(views)
    kept = [d for d, size in enumerate(shape) if size != 1]
    if not kept:
        return tuple(dd.View(v.buffer, v.offset, (), ()) for v in views)
    c_shape = [shape[d] for d in kept]
    c_strides = [[v.strides[d] for d in kept] for v in views]
    d = len(c_shape) - 2
    while d >= 0:
        next_size = c_shape[d + 1]
        if all(st[d] == next_size * st[d + 1] for st in c_strides):
            c_shape[d] *= next_size
            c_shape.pop(d + 1)
            for st in c_strides:
                st[d] = st[d + 1]
                st.pop(d + 1)
        d -= 1
    final_shape = tuple(c_shape)
    return tuple(
        dd.View(v.buffer, v.offset, final_shape, tuple(st))
        for v, st in zip(views, c_strides)
    )


def as_numpy_view(view):
    """Return a zero-copy strided NumPy view over ``view.buffer`` matching ``view``."""
    buf, offset, shape, strides = view
    if 0 in shape:
        return np.empty(shape, dtype=buf.dtype)
    itemsize = buf.dtype.itemsize
    byte_strides = tuple(s * itemsize for s in strides)
    return np.lib.stride_tricks.as_strided(buf[offset:], shape=shape, strides=byte_strides)


class FastNumpyDevice(NumpyDevice):
    """``NumpyDevice`` upgraded with contiguous and coalesced zero-copy fast paths."""

    name = "numpy"

    def fill(self, dst, value):
        """Fill ``dst`` using a contiguous slice or zero-copy strided view."""
        if 0 in dst.shape:
            return
        dtype = _DD_DTYPE[dst.buffer.dtype]
        scalar = dtype.python_type(value)
        if is_contiguous(dst):
            n = math.prod(dst.shape)
            with np.errstate(over="ignore"):
                dst.buffer[dst.offset : dst.offset + n] = scalar
            return
        # Collapse stride-0 axes to size 1 so every written address is visited once.
        dedup_shape = tuple(1 if s == 0 else n for n, s in zip(dst.shape, dst.strides))
        (dst_c,) = coalesce_axes((dd.View(dst.buffer, dst.offset, dedup_shape, dst.strides),))
        with np.errstate(over="ignore"):
            as_numpy_view(dst_c)[...] = scalar

    def copy(self, dst, src):
        """Copy ``src`` into ``dst`` without position arrays when ``dst`` has no overlap."""
        if 0 in dst.shape:
            return
        if is_contiguous(dst) and is_contiguous(src):
            n = math.prod(dst.shape)
            src_slice = src.buffer[src.offset : src.offset + n]
            if dst.buffer is src.buffer:
                src_slice = src_slice.copy()
            with np.errstate(all="ignore"):
                dst.buffer[dst.offset : dst.offset + n] = src_slice.astype(
                    dst.buffer.dtype, copy=False
                )
            return
        dst_c, src_c = coalesce_axes((dst, src))
        if not _is_non_overlapping_view(dst_c.shape, dst_c.strides):
            super().copy(dst, src)
            return
        src_arr = as_numpy_view(src_c)
        dst_arr = as_numpy_view(dst_c)
        if dst.buffer is src.buffer:
            src_arr = src_arr.copy()
        with np.errstate(all="ignore"):
            if dst_arr.dtype != src_arr.dtype:
                src_arr = src_arr.astype(dst_arr.dtype)
            dst_arr[...] = src_arr

    def unary(self, op, dst, src):
        """Apply unary ``op`` via contiguous slices or coalesced zero-copy NumPy views."""
        if 0 in dst.shape:
            return
        if is_contiguous(dst) and is_contiguous(src):
            n = math.prod(dst.shape)
            dst.buffer[dst.offset : dst.offset + n] = _np_unary(
                op, src.buffer[src.offset : src.offset + n]
            )
            return
        dst_c, src_c = coalesce_axes((dst, src))
        if not _is_non_overlapping_view(dst_c.shape, dst_c.strides):
            super().unary(op, dst, src)
            return
        src_arr = as_numpy_view(src_c)
        dst_arr = as_numpy_view(dst_c)
        dst_arr[...] = _np_unary(op, src_arr)

    def binary(self, op, dst, a, b):
        """Apply binary ``op`` via contiguous slices or coalesced zero-copy NumPy views."""
        if 0 in dst.shape:
            return
        if is_contiguous(dst) and is_contiguous(a) and is_contiguous(b):
            n = math.prod(dst.shape)
            dst.buffer[dst.offset : dst.offset + n] = _np_binary(
                op,
                a.buffer[a.offset : a.offset + n],
                b.buffer[b.offset : b.offset + n],
            )
            return
        dst_c, a_c, b_c = coalesce_axes((dst, a, b))
        if not _is_non_overlapping_view(dst_c.shape, dst_c.strides):
            super().binary(op, dst, a, b)
            return
        a_arr = as_numpy_view(a_c)
        b_arr = as_numpy_view(b_c)
        dst_arr = as_numpy_view(dst_c)
        dst_arr[...] = _np_binary(op, a_arr, b_arr)

    def where(self, dst, condition, a, b):
        """Apply ``where`` via contiguous slices or coalesced zero-copy NumPy views."""
        if 0 in dst.shape:
            return
        if (
            is_contiguous(dst)
            and is_contiguous(condition)
            and is_contiguous(a)
            and is_contiguous(b)
        ):
            n = math.prod(dst.shape)
            dst.buffer[dst.offset : dst.offset + n] = np.where(
                condition.buffer[condition.offset : condition.offset + n],
                a.buffer[a.offset : a.offset + n],
                b.buffer[b.offset : b.offset + n],
            )
            return
        dst_c, cond_c, a_c, b_c = coalesce_axes((dst, condition, a, b))
        if not _is_non_overlapping_view(dst_c.shape, dst_c.strides):
            super().where(dst, condition, a, b)
            return
        dst_arr = as_numpy_view(dst_c)
        dst_arr[...] = np.where(as_numpy_view(cond_c), as_numpy_view(a_c), as_numpy_view(b_c))

    def reduce(self, op, dst, src):
        """Fold ``src`` into ``dst`` via NumPy ufunc ``.reduce`` over stride-0 axes."""
        if 0 in src.shape:
            return
        dst_c, src_c = coalesce_axes((dst, src))
        shape = dst_c.shape
        reduced = tuple(d for d, (n, s) in enumerate(zip(shape, dst_c.strides)) if s == 0 and n > 1)
        kept_shape = tuple(n for d, n in enumerate(shape) if d not in reduced)
        kept_strides = tuple(s for d, s in enumerate(dst_c.strides) if d not in reduced)
        if not _is_non_overlapping_view(kept_shape, kept_strides):
            super().reduce(op, dst, src)
            return
        ufunc = _REDUCE_UFUNCS[op]
        src_arr = as_numpy_view(src_c)
        if dst.buffer is src.buffer:
            src_arr = src_arr.copy()
        dst_arr = as_numpy_view(dd.View(dst.buffer, dst.offset, kept_shape, kept_strides))
        with np.errstate(all="ignore"):
            folded = ufunc.reduce(src_arr, axis=reduced) if reduced else src_arr
            dst_arr[...] = ufunc(dst_arr, folded)

    def matmul(self, dst, a, b):
        """Batched matrix product directly over zero-copy strided NumPy views."""
        batches, n, m = a.shape
        p = b.shape[2]
        if batches == 0 or n == 0 or p == 0:
            return
        if m == 0:
            self.fill(dst, 0)
            return
        if not _is_non_overlapping_view(dst.shape, dst.strides):
            super().matmul(dst, a, b)
            return
        a_arr = as_numpy_view(a)
        b_arr = as_numpy_view(b)
        dst_arr = as_numpy_view(dst)
        with np.errstate(all="ignore"):
            dst_arr[...] = np.matmul(a_arr, b_arr)


# ---- backend-fast-paths (given) ----

fast_numpy_device = dd.register_device(FastNumpyDevice())


# =====================================================================================
# Part B: The WebGPU backend.
# =====================================================================================

# ---- backend-webgpu-memory (given) ----

_WGPU_FMT = {
    dd.float32: "f",
    dd.int64: "i",
    dd.bool: "I",
}

_WGPU_TYPE = {
    dd.float32: "f32",
    dd.int64: "i32",
    dd.bool: "u32",
}


def webgpu_available():
    """Return True if a WebGPU adapter can be requested on this host."""
    try:
        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        if adapter is None:
            adapter = wgpu.gpu.request_adapter_sync()
        return adapter is not None
    except (RuntimeError, OSError):
        return False


class WebGPUBuffer:
    """Handle for a flat 4-byte-per-element GPU storage buffer with logical size and dtype."""

    def __init__(self, gpu_buffer, size, dtype):
        self.gpu_buffer = gpu_buffer
        self.size = size
        self.dtype = dtype

    def __repr__(self):
        return f"WebGPUBuffer(size={self.size}, dtype={self.dtype.name})"


# ---- backend-webgpu-binary (given) ----

_MAX_DIMS = 8
_WORKGROUP_SIZE = 64

_WGSL_HELPERS = """
fn is_nan_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u;
}
fn fmax_nan(a: f32, b: f32) -> f32 {
    if (is_nan_f32(a)) { return a; }
    if (is_nan_f32(b)) { return b; }
    return max(a, b);
}
fn fmin_nan(a: f32, b: f32) -> f32 {
    if (is_nan_f32(a)) { return a; }
    if (is_nan_f32(b)) { return b; }
    return min(a, b);
}
fn safe_tanh(x: f32) -> f32 {
    if (is_nan_f32(x)) { return x; }
    if (x > 20.0) { return 1.0; }
    if (x < -20.0) { return -1.0; }
    return tanh(x);
}
fn safe_log(x: f32) -> f32 {
    if (is_nan_f32(x)) { return x; }
    if (x < 0.0) { return bitcast<f32>(0x7fc00000u); }
    if (x == 0.0) { return bitcast<f32>(0xff800000u); }
    return log(x);
}
fn safe_sqrt(x: f32) -> f32 {
    if (is_nan_f32(x)) { return x; }
    if (x < 0.0) { return bitcast<f32>(0x7fc00000u); }
    return sqrt(x);
}
fn safe_exp(x: f32) -> f32 {
    if (is_nan_f32(x)) { return x; }
    if (x > 88.72284) { return bitcast<f32>(0x7f800000u); }
    if (x < -104.0) { return 0.0; }
    return exp(x);
}
fn safe_div(a: f32, b: f32) -> f32 {
    if (b == 0.0) {
        if (a == 0.0 || is_nan_f32(a)) { return bitcast<f32>(0x7fc00000u); }
        let s = (bitcast<u32>(a) ^ bitcast<u32>(b)) & 0x80000000u;
        return bitcast<f32>(s | 0x7f800000u);
    }
    return a / b;
}
fn safe_pow_f32(a: f32, b: f32) -> f32 {
    if (b == 0.0) { return 1.0; }
    if (is_nan_f32(a) || is_nan_f32(b)) { return bitcast<f32>(0x7fc00000u); }
    if (a == 1.0) { return 1.0; }
    if (a == 0.0) {
        let a_neg = (bitcast<u32>(a) & 0x80000000u) != 0u;
        let is_int = trunc(b) == b;
        let is_odd = is_int && (abs(b) < 16777216.0) && ((i32(trunc(b)) & 1) != 0);
        if (b < 0.0) {
            let inf = bitcast<f32>(0x7f800000u);
            return select(inf, -inf, a_neg && is_odd);
        }
        return select(0.0, -0.0, a_neg && is_odd);
    }
    if (a < 0.0) {
        if (trunc(b) != b) { return bitcast<f32>(0x7fc00000u); }
        let mag = pow(-a, b);
        let is_odd = (abs(b) < 16777216.0) && ((i32(trunc(b)) & 1) != 0);
        return select(mag, -mag, is_odd);
    }
    return pow(a, b);
}
fn ipow(base: i32, exp: i32) -> i32 {
    if (exp < 0) {
        if (base == 1) { return 1; }
        if (base == -1) { return select(1, -1, (exp & 1) != 0); }
        return 0;
    }
    var res: i32 = 1;
    var b: i32 = base;
    var e: i32 = exp;
    while (e > 0) {
        if ((e & 1) != 0) { res = res * b; }
        b = b * b;
        e = e >> 1u;
    }
    return res;
}
"""


# ---- backend-webgpu-binary ----


def _pack_strided_meta(shape, views):
    """Pack ``(ndim, size, offsets..., shape[8], strides...[8])`` as little-endian ``u32`` bytes.

    Normalizes 0-d ``shape == ()`` to a single axis ``(1,)`` with stride ``(0,)``.
    Raises ``ValueError`` when ``len(shape) > _MAX_DIMS``.
    """
    if len(shape) > _MAX_DIMS:
        raise ValueError(f"webgpu supports at most {_MAX_DIMS} dimensions, got {len(shape)}")
    if not shape:
        ndim = 1
        size = 1
        norm_shape = (1,)
        norm_strides = [(0,) for _ in views]
    else:
        ndim = len(shape)
        size = math.prod(shape)
        norm_shape = shape
        norm_strides = [v.strides for v in views]

    def pad(xs):
        return list(xs) + [0] * (_MAX_DIMS - len(xs))

    words = [ndim, size]
    words.extend(v.offset for v in views)
    words.extend(pad(norm_shape))
    for st in norm_strides:
        words.extend(pad(st))
    return struct.pack(f"<{len(words)}I", *words)


def _wgsl_binary_expr(op, dtype):
    """Return ``(out_wgsl_type, expr)`` for binary ``op`` on operands ``va`` and ``vb`` of ``dtype``."""
    t = _WGPU_TYPE[dtype]
    if op == "add":
        return t, "va + vb"
    if op == "sub":
        return t, "va - vb"
    if op == "mul":
        return t, "va * vb"
    if op == "div":
        return t, "safe_div(va, vb)"
    if op == "pow":
        if dtype is dd.float32:
            return t, "safe_pow_f32(va, vb)"
        if dtype is dd.int64:
            return t, "ipow(va, vb)"
        return t, "select(1u, va, vb != 0u)"
    if op == "maximum":
        return t, "fmax_nan(va, vb)" if dtype is dd.float32 else "max(va, vb)"
    if op == "minimum":
        return t, "fmin_nan(va, vb)" if dtype is dd.float32 else "min(va, vb)"
    if op in ("eq", "ne", "lt", "le", "gt", "ge"):
        sym = {"eq": "==", "ne": "!=", "lt": "<", "le": "<=", "gt": ">", "ge": ">="}[op]
        if dtype is dd.float32:
            if op == "ne":
                cond = "(is_nan_f32(va) || is_nan_f32(vb) || (va != vb))"
            else:
                cond = f"(!is_nan_f32(va) && !is_nan_f32(vb) && (va {sym} vb))"
            return "u32", f"select(0u, 1u, {cond})"
        return "u32", f"select(0u, 1u, va {sym} vb)"
    if op == "logical_and":
        return "u32", "select(0u, 1u, (va != 0u) && (vb != 0u))"
    if op == "logical_or":
        return "u32", "select(0u, 1u, (va != 0u) || (vb != 0u))"
    if op == "logical_xor":
        return "u32", "select(0u, 1u, (va != 0u) != (vb != 0u))"
    if op == "bitwise_and":
        return t, "va & vb"
    if op == "bitwise_or":
        return t, "va | vb"
    if op == "bitwise_xor":
        return t, "va ^ vb"
    raise ValueError(f"unknown binary op: {op!r}")


def _wgsl_binary_source(op, dtype):
    """Build WGSL source for a strided, broadcast binary compute kernel."""
    in_t = _WGPU_TYPE[dtype]
    out_t, expr = _wgsl_binary_expr(op, dtype)
    return f"""{_WGSL_HELPERS}
struct Meta {{
    ndim: u32,
    size: u32,
    dst_off: u32,
    a_off: u32,
    b_off: u32,
    shape: array<u32, 8>,
    dst_str: array<u32, 8>,
    a_str: array<u32, 8>,
    b_str: array<u32, 8>,
}};
@group(0) @binding(0) var<storage, read> A: array<{in_t}>;
@group(0) @binding(1) var<storage, read> B: array<{in_t}>;
@group(0) @binding(2) var<storage, read_write> O: array<{out_t}>;
@group(0) @binding(3) var<storage, read> M: Meta;

@compute @workgroup_size({_WORKGROUP_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {{
    let i = gid.x + gid.y * nwg.x * {_WORKGROUP_SIZE}u;
    if (i >= M.size) {{ return; }}
    var rem = i;
    var pd = M.dst_off;
    var pa = M.a_off;
    var pb = M.b_off;
    for (var d: i32 = i32(M.ndim) - 1; d >= 0; d--) {{
        let k = rem % M.shape[d];
        rem = rem / M.shape[d];
        pd += k * M.dst_str[d];
        pa += k * M.a_str[d];
        pb += k * M.b_str[d];
    }}
    let va = A[pa];
    let vb = B[pb];
    O[pd] = {expr};
}}
"""


# ---- backend-webgpu-templates ----


def _wgsl_fill_source(dtype):
    """Build WGSL source for a strided fill compute kernel."""
    t = _WGPU_TYPE[dtype]
    return f"""
struct Meta {{
    ndim: u32,
    size: u32,
    dst_off: u32,
    shape: array<u32, 8>,
    dst_str: array<u32, 8>,
    val: {t},
}};
@group(0) @binding(0) var<storage, read_write> O: array<{t}>;
@group(0) @binding(1) var<storage, read> M: Meta;

@compute @workgroup_size({_WORKGROUP_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {{
    let i = gid.x + gid.y * nwg.x * {_WORKGROUP_SIZE}u;
    if (i >= M.size) {{ return; }}
    var rem = i;
    var pd = M.dst_off;
    for (var d: i32 = i32(M.ndim) - 1; d >= 0; d--) {{
        let k = rem % M.shape[d];
        rem = rem / M.shape[d];
        pd += k * M.dst_str[d];
    }}
    O[pd] = M.val;
}}
"""


def _wgsl_copy_source(dst_dtype, src_dtype):
    """Build WGSL source for a strided copy compute kernel with cross-dtype casting."""
    dst_t = _WGPU_TYPE[dst_dtype]
    src_t = _WGPU_TYPE[src_dtype]
    if dst_dtype is src_dtype:
        cast_expr = "v"
    elif dst_dtype is dd.bool:
        if src_dtype is dd.float32:
            cast_expr = "select(0u, 1u, is_nan_f32(v) || (v != 0.0))"
        else:
            cast_expr = "select(0u, 1u, v != 0)"
    else:
        cast_expr = f"{dst_t}(v)"
    return f"""{_WGSL_HELPERS}
struct Meta {{
    ndim: u32,
    size: u32,
    dst_off: u32,
    src_off: u32,
    shape: array<u32, 8>,
    dst_str: array<u32, 8>,
    src_str: array<u32, 8>,
}};
@group(0) @binding(0) var<storage, read> S: array<{src_t}>;
@group(0) @binding(1) var<storage, read_write> O: array<{dst_t}>;
@group(0) @binding(2) var<storage, read> M: Meta;

@compute @workgroup_size({_WORKGROUP_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {{
    let i = gid.x + gid.y * nwg.x * {_WORKGROUP_SIZE}u;
    if (i >= M.size) {{ return; }}
    var rem = i;
    var pd = M.dst_off;
    var ps = M.src_off;
    for (var d: i32 = i32(M.ndim) - 1; d >= 0; d--) {{
        let k = rem % M.shape[d];
        rem = rem / M.shape[d];
        pd += k * M.dst_str[d];
        ps += k * M.src_str[d];
    }}
    let v = S[ps];
    O[pd] = {cast_expr};
}}
"""


def _wgsl_unary_source(op, dtype):
    """Build WGSL source for a strided unary compute kernel."""
    in_t = _WGPU_TYPE[dtype]
    out_t = in_t
    if op == "neg":
        expr = "-v"
    elif op == "abs":
        expr = "v" if dtype is dd.bool else "abs(v)"
    elif op == "exp":
        expr = "safe_exp(v)"
    elif op == "log":
        expr = "safe_log(v)"
    elif op == "sqrt":
        expr = "safe_sqrt(v)"
    elif op == "tanh":
        expr = "safe_tanh(v)"
    elif op == "logical_not":
        out_t = "u32"
        if dtype is dd.bool:
            expr = "select(0u, 1u, v == 0u)"
        elif dtype is dd.int64:
            expr = "select(0u, 1u, v == 0)"
        else:
            expr = "select(0u, 1u, !is_nan_f32(v) && (v == 0.0))"
    elif op == "bitwise_not":
        expr = "~v"
    elif op == "isnan":
        out_t = "u32"
        expr = "select(0u, 1u, is_nan_f32(v))" if dtype is dd.float32 else "0u"
    else:
        raise ValueError(f"unknown unary op: {op!r}")
    return f"""{_WGSL_HELPERS}
struct Meta {{
    ndim: u32,
    size: u32,
    dst_off: u32,
    src_off: u32,
    shape: array<u32, 8>,
    dst_str: array<u32, 8>,
    src_str: array<u32, 8>,
}};
@group(0) @binding(0) var<storage, read> S: array<{in_t}>;
@group(0) @binding(1) var<storage, read_write> O: array<{out_t}>;
@group(0) @binding(2) var<storage, read> M: Meta;

@compute @workgroup_size({_WORKGROUP_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {{
    let i = gid.x + gid.y * nwg.x * {_WORKGROUP_SIZE}u;
    if (i >= M.size) {{ return; }}
    var rem = i;
    var pd = M.dst_off;
    var ps = M.src_off;
    for (var d: i32 = i32(M.ndim) - 1; d >= 0; d--) {{
        let k = rem % M.shape[d];
        rem = rem / M.shape[d];
        pd += k * M.dst_str[d];
        ps += k * M.src_str[d];
    }}
    let v = S[ps];
    O[pd] = {expr};
}}
"""


def _wgsl_where_source(dtype):
    """Build WGSL source for a strided ternary ``where`` compute kernel."""
    t = _WGPU_TYPE[dtype]
    return f"""
struct Meta {{
    ndim: u32,
    size: u32,
    dst_off: u32,
    c_off: u32,
    a_off: u32,
    b_off: u32,
    shape: array<u32, 8>,
    dst_str: array<u32, 8>,
    c_str: array<u32, 8>,
    a_str: array<u32, 8>,
    b_str: array<u32, 8>,
}};
@group(0) @binding(0) var<storage, read> C: array<u32>;
@group(0) @binding(1) var<storage, read> A: array<{t}>;
@group(0) @binding(2) var<storage, read> B: array<{t}>;
@group(0) @binding(3) var<storage, read_write> O: array<{t}>;
@group(0) @binding(4) var<storage, read> M: Meta;

@compute @workgroup_size({_WORKGROUP_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {{
    let i = gid.x + gid.y * nwg.x * {_WORKGROUP_SIZE}u;
    if (i >= M.size) {{ return; }}
    var rem = i;
    var pd = M.dst_off;
    var pc = M.c_off;
    var pa = M.a_off;
    var pb = M.b_off;
    for (var d: i32 = i32(M.ndim) - 1; d >= 0; d--) {{
        let k = rem % M.shape[d];
        rem = rem / M.shape[d];
        pd += k * M.dst_str[d];
        pc += k * M.c_str[d];
        pa += k * M.a_str[d];
        pb += k * M.b_str[d];
    }}
    O[pd] = select(B[pb], A[pa], C[pc] != 0u);
}}
"""


# ---- backend-webgpu-reduce-matmul ----


def _wgsl_reduce_source(op, dtype):
    """Build WGSL source for a race-free one-thread-per-output reduction kernel."""
    t = _WGPU_TYPE[dtype]
    if op == "add":
        step = "acc = acc + v;"
    elif op == "mul":
        step = "acc = acc * v;"
    elif op == "maximum":
        step = "acc = fmax_nan(acc, v);" if dtype is dd.float32 else "acc = max(acc, v);"
    elif op == "minimum":
        step = "acc = fmin_nan(acc, v);" if dtype is dd.float32 else "acc = min(acc, v);"
    elif op == "logical_and":
        step = "acc = select(0u, 1u, (acc != 0u) && (v != 0u));"
    elif op == "logical_or":
        step = "acc = select(0u, 1u, (acc != 0u) || (v != 0u));"
    else:
        raise ValueError(f"unknown reduce op: {op!r}")
    return f"""{_WGSL_HELPERS}
struct Meta {{
    kept_ndim: u32,
    red_ndim: u32,
    out_size: u32,
    red_size: u32,
    dst_off: u32,
    src_off: u32,
    kept_shape: array<u32, 8>,
    kept_dst_str: array<u32, 8>,
    kept_src_str: array<u32, 8>,
    red_shape: array<u32, 8>,
    red_src_str: array<u32, 8>,
}};
@group(0) @binding(0) var<storage, read> S: array<{t}>;
@group(0) @binding(1) var<storage, read_write> O: array<{t}>;
@group(0) @binding(2) var<storage, read> M: Meta;

@compute @workgroup_size({_WORKGROUP_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {{
    let i = gid.x + gid.y * nwg.x * {_WORKGROUP_SIZE}u;
    if (i >= M.out_size) {{ return; }}
    var rem = i;
    var pd = M.dst_off;
    var ps_base = M.src_off;
    for (var d: i32 = i32(M.kept_ndim) - 1; d >= 0; d--) {{
        let k = rem % M.kept_shape[d];
        rem = rem / M.kept_shape[d];
        pd += k * M.kept_dst_str[d];
        ps_base += k * M.kept_src_str[d];
    }}
    var acc = O[pd];
    for (var r: u32 = 0u; r < M.red_size; r++) {{
        var rrem = r;
        var ps = ps_base;
        for (var d: i32 = i32(M.red_ndim) - 1; d >= 0; d--) {{
            let k = rrem % M.red_shape[d];
            rrem = rrem / M.red_shape[d];
            ps += k * M.red_src_str[d];
        }}
        let v = S[ps];
        {step}
    }}
    O[pd] = acc;
}}
"""


def _wgsl_matmul_source(dtype):
    """Build WGSL source for a strided batched ``(B, n, m) @ (B, m, p)`` kernel."""
    t = _WGPU_TYPE[dtype]
    zero = "0.0" if dtype is dd.float32 else "0"
    return f"""
struct Meta {{
    batches: u32,
    n: u32,
    m: u32,
    p: u32,
    total: u32,
    dst_off: u32,
    a_off: u32,
    b_off: u32,
    dst_s0: u32,
    dst_s1: u32,
    dst_s2: u32,
    a_s0: u32,
    a_s1: u32,
    a_s2: u32,
    b_s0: u32,
    b_s1: u32,
    b_s2: u32,
}};
@group(0) @binding(0) var<storage, read> A: array<{t}>;
@group(0) @binding(1) var<storage, read> B: array<{t}>;
@group(0) @binding(2) var<storage, read_write> O: array<{t}>;
@group(0) @binding(3) var<storage, read> M: Meta;

@compute @workgroup_size({_WORKGROUP_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {{
    let idx = gid.x + gid.y * nwg.x * {_WORKGROUP_SIZE}u;
    if (idx >= M.total) {{ return; }}
    let j = idx % M.p;
    let tmp = idx / M.p;
    let row = tmp % M.n;
    let batch = tmp / M.n;
    let a_base = M.a_off + batch * M.a_s0 + row * M.a_s1;
    let b_base = M.b_off + batch * M.b_s0 + j * M.b_s2;
    var acc: {t} = {zero};
    for (var k: u32 = 0u; k < M.m; k++) {{
        acc += A[a_base + k * M.a_s2] * B[b_base + k * M.b_s1];
    }}
    let d_pos = M.dst_off + batch * M.dst_s0 + row * M.dst_s1 + j * M.dst_s2;
    O[d_pos] = acc;
}}
"""


# ---- backend-webgpu-training ----


def _wgsl_take_source(dtype):
    """Build WGSL source for strided gather ``dst[i] = src_buffer[positions[i]]``."""
    t = _WGPU_TYPE[dtype]
    return f"""
struct Meta {{
    ndim: u32,
    size: u32,
    dst_off: u32,
    pos_off: u32,
    shape: array<u32, 8>,
    dst_str: array<u32, 8>,
    pos_str: array<u32, 8>,
}};
@group(0) @binding(0) var<storage, read> S: array<{t}>;
@group(0) @binding(1) var<storage, read> P: array<i32>;
@group(0) @binding(2) var<storage, read_write> O: array<{t}>;
@group(0) @binding(3) var<storage, read> M: Meta;

@compute @workgroup_size({_WORKGROUP_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {{
    let i = gid.x + gid.y * nwg.x * {_WORKGROUP_SIZE}u;
    if (i >= M.size) {{ return; }}
    var rem = i;
    var pd = M.dst_off;
    var pp = M.pos_off;
    for (var d: i32 = i32(M.ndim) - 1; d >= 0; d--) {{
        let k = rem % M.shape[d];
        rem = rem / M.shape[d];
        pd += k * M.dst_str[d];
        pp += k * M.pos_str[d];
    }}
    O[pd] = S[u32(P[pp])];
}}
"""


def _wgsl_put_source(dtype):
    """Build WGSL source for strided scatter ``dst_buffer[positions[i]] = src[i]``."""
    t = _WGPU_TYPE[dtype]
    return f"""
struct Meta {{
    ndim: u32,
    size: u32,
    pos_off: u32,
    src_off: u32,
    shape: array<u32, 8>,
    pos_str: array<u32, 8>,
    src_str: array<u32, 8>,
}};
@group(0) @binding(0) var<storage, read> P: array<i32>;
@group(0) @binding(1) var<storage, read> S: array<{t}>;
@group(0) @binding(2) var<storage, read_write> O: array<{t}>;
@group(0) @binding(3) var<storage, read> M: Meta;

@compute @workgroup_size({_WORKGROUP_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {{
    let i = gid.x + gid.y * nwg.x * {_WORKGROUP_SIZE}u;
    if (i >= M.size) {{ return; }}
    var rem = i;
    var pp = M.pos_off;
    var ps = M.src_off;
    for (var d: i32 = i32(M.ndim) - 1; d >= 0; d--) {{
        let k = rem % M.shape[d];
        rem = rem / M.shape[d];
        pp += k * M.pos_str[d];
        ps += k * M.src_str[d];
    }}
    O[u32(P[pp])] = S[ps];
}}
"""


def _wgsl_put_add_source(dtype):
    """Build WGSL source for race-free atomic accumulating scatter ``put_add``.

    Uses ``atomicAdd`` for ``i32``, ``atomicOr`` for ``bool`` (``u32``), and an
    ``atomicCompareExchangeWeak`` CAS loop over ``atomic<u32>`` for ``f32``.
    """
    src_t = _WGPU_TYPE[dtype]
    if dtype is dd.int64:
        dst_decl = "array<atomic<i32>>"
        update = "atomicAdd(&O[dst_idx], val);"
    elif dtype is dd.bool:
        dst_decl = "array<atomic<u32>>"
        update = "atomicOr(&O[dst_idx], val);"
    else:
        dst_decl = "array<atomic<u32>>"
        update = """loop {
        let old_bits = atomicLoad(&O[dst_idx]);
        let new_bits = bitcast<u32>(bitcast<f32>(old_bits) + val);
        let res = atomicCompareExchangeWeak(&O[dst_idx], old_bits, new_bits);
        if (res.exchanged) { break; }
    }"""
    return f"""
struct Meta {{
    ndim: u32,
    size: u32,
    pos_off: u32,
    src_off: u32,
    shape: array<u32, 8>,
    pos_str: array<u32, 8>,
    src_str: array<u32, 8>,
}};
@group(0) @binding(0) var<storage, read> P: array<i32>;
@group(0) @binding(1) var<storage, read> S: array<{src_t}>;
@group(0) @binding(2) var<storage, read_write> O: {dst_decl};
@group(0) @binding(3) var<storage, read> M: Meta;

@compute @workgroup_size({_WORKGROUP_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {{
    let i = gid.x + gid.y * nwg.x * {_WORKGROUP_SIZE}u;
    if (i >= M.size) {{ return; }}
    var rem = i;
    var pp = M.pos_off;
    var ps = M.src_off;
    for (var d: i32 = i32(M.ndim) - 1; d >= 0; d--) {{
        let k = rem % M.shape[d];
        rem = rem / M.shape[d];
        pp += k * M.pos_str[d];
        ps += k * M.src_str[d];
    }}
    let dst_idx = u32(P[pp]);
    let val = S[ps];
    {update}
}}
"""


# ---- backend-webgpu-memory ----


class WebGPUDevice(dd.Device):
    """A ``dyad.Device`` running WGSL compute shaders on a WebGPU adapter."""

    name = "webgpu"
    dtypes = (dd.float32, dd.int64, dd.bool)

    # ---- backend-webgpu-memory (given) ----

    def __init__(self, adapter=None, device=None):
        self._adapter = adapter
        self._device = device
        self._pipelines = {}
        self.readbacks = 0
        self.dispatches = 0

    def reset_stats(self):
        """Reset the ``readbacks`` and ``dispatches`` counters to zero."""
        self.readbacks = 0
        self.dispatches = 0

    # ---- backend-webgpu-memory ----

    def _ensure_device(self):
        """Lazily request and cache the WebGPU adapter and logical GPUDevice."""
        if self._device is not None:
            return self._device
        if self._adapter is None:
            adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
            if adapter is None:
                adapter = wgpu.gpu.request_adapter_sync()
            if adapter is None:
                raise RuntimeError("no WebGPU adapter available")
            self._adapter = adapter
        self._device = self._adapter.request_device_sync()
        return self._device

    def allocate(self, n, dtype):
        """Allocate a zero-filled GPU storage buffer of ``n`` elements of ``dtype``."""
        dev = self._ensure_device()
        usage = (
            wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST
        )
        byte_size = max(4, n * 4)
        gpu_buf = dev.create_buffer(size=byte_size, usage=usage)
        return WebGPUBuffer(gpu_buf, n, dtype)

    def upload(self, values, dtype):
        """Upload flat Python sequence ``values`` cast to ``dtype`` into a GPU storage buffer."""
        dev = self._ensure_device()
        cast = dtype.python_type
        fmt = _WGPU_FMT[dtype]
        if dtype is dd.bool:
            packed = array.array(fmt, (1 if cast(v) else 0 for v in values))
        else:
            packed = array.array(fmt, (cast(v) for v in values))
        raw = packed.tobytes() or b"\x00\x00\x00\x00"
        usage = (
            wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST
        )
        gpu_buf = dev.create_buffer_with_data(data=raw, usage=usage)
        return WebGPUBuffer(gpu_buf, len(packed), dtype)

    def download(self, buffer):
        """Read back all elements of ``buffer`` from the GPU as a flat Python list."""
        if buffer.size == 0:
            return []
        dev = self._ensure_device()
        self.readbacks += 1
        raw = dev.queue.read_buffer(buffer.gpu_buffer, 0, buffer.size * 4)
        values = raw.cast(_WGPU_FMT[buffer.dtype]).tolist()
        if buffer.dtype is dd.bool:
            return [v != 0 for v in values]
        return values

    def read(self, buffer, position):
        """Read back the single element at ``position`` from the GPU."""
        dev = self._ensure_device()
        self.readbacks += 1
        raw = dev.queue.read_buffer(buffer.gpu_buffer, position * 4, 4)
        val = raw.cast(_WGPU_FMT[buffer.dtype])[0]
        if buffer.dtype is dd.bool:
            return val != 0
        return val

    def write(self, buffer, position, value):
        """Cast ``value`` to ``buffer.dtype`` and write 4 bytes at ``position`` on the GPU."""
        dev = self._ensure_device()
        cast = buffer.dtype.python_type
        fmt = _WGPU_FMT[buffer.dtype]
        coerced = (1 if cast(value) else 0) if buffer.dtype is dd.bool else cast(value)
        raw = array.array(fmt, [coerced]).tobytes()
        dev.queue.write_buffer(buffer.gpu_buffer, position * 4, raw)

    # ---- backend-webgpu-binary ----

    def _get_pipeline(self, key, source_fn):
        """Return the cached compute pipeline for ``key``, compiling ``source_fn()`` on a miss."""
        pipe = self._pipelines.get(key)
        if pipe is None:
            dev = self._ensure_device()
            module = dev.create_shader_module(code=source_fn())
            pipe = dev.create_compute_pipeline(
                layout="auto", compute={"module": module, "entry_point": "main"}
            )
            self._pipelines[key] = pipe
        return pipe

    def _dispatch(self, pipeline, read_buffers, write_buffer, meta_bytes, count):
        """Submit one compute pass with ``count`` threads, copying any aliased read buffers on GPU."""
        if count == 0:
            return
        dev = self._ensure_device()
        usage = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
        meta_buf = dev.create_buffer_with_data(data=meta_bytes, usage=wgpu.BufferUsage.STORAGE)
        encoder = dev.create_command_encoder()
        bound_reads = []
        aliases = {}
        for buf in read_buffers:
            gpu = buf.gpu_buffer
            if gpu is write_buffer.gpu_buffer:
                tmp = aliases.get(id(gpu))
                if tmp is None:
                    tmp = dev.create_buffer(size=gpu.size, usage=usage)
                    encoder.copy_buffer_to_buffer(gpu, 0, tmp, 0, gpu.size)
                    aliases[id(gpu)] = tmp
                bound_reads.append(tmp)
            else:
                bound_reads.append(gpu)
        all_bufs = [*bound_reads, write_buffer.gpu_buffer, meta_buf]
        entries = [
            {"binding": idx, "resource": {"buffer": b, "offset": 0, "size": b.size}}
            for idx, b in enumerate(all_bufs)
        ]
        bind_group = dev.create_bind_group(layout=pipeline.get_bind_group_layout(0), entries=entries)
        wg = (count + _WORKGROUP_SIZE - 1) // _WORKGROUP_SIZE
        gx, gy = (wg, 1) if wg <= 65535 else (65535, (wg + 65534) // 65535)
        pass_enc = encoder.begin_compute_pass()
        pass_enc.set_pipeline(pipeline)
        pass_enc.set_bind_group(0, bind_group)
        pass_enc.dispatch_workgroups(gx, gy, 1)
        pass_enc.end()
        dev.queue.submit([encoder.finish()])
        self.dispatches += 1

    def binary(self, op, dst, a, b):
        """Run strided broadcast binary ``op`` on ``a`` and ``b`` into ``dst`` on the GPU."""
        if 0 in dst.shape:
            return
        count = math.prod(dst.shape) if dst.shape else 1
        dtype = a.buffer.dtype
        pipe = self._get_pipeline(
            ("binary", op, dtype.name), lambda: _wgsl_binary_source(op, dtype)
        )
        meta = _pack_strided_meta(dst.shape, (dst, a, b))
        self._dispatch(pipe, (a.buffer, b.buffer), dst.buffer, meta, count)

    # ---- backend-webgpu-templates ----

    def fill(self, dst, value):
        """Fill ``dst`` with scalar ``value`` on the GPU."""
        if 0 in dst.shape:
            return
        count = math.prod(dst.shape) if dst.shape else 1
        dtype = dst.buffer.dtype
        cast = dtype.python_type
        coerced = (1 if cast(value) else 0) if dtype is dd.bool else cast(value)
        val_bytes = array.array(_WGPU_FMT[dtype], [coerced]).tobytes()
        meta = _pack_strided_meta(dst.shape, (dst,)) + val_bytes
        pipe = self._get_pipeline(("fill", dtype.name), lambda: _wgsl_fill_source(dtype))
        self._dispatch(pipe, (), dst.buffer, meta, count)

    def copy(self, dst, src):
        """Copy ``src`` into ``dst`` with dtype casting on the GPU."""
        if 0 in dst.shape:
            return
        count = math.prod(dst.shape) if dst.shape else 1
        dst_dt, src_dt = dst.buffer.dtype, src.buffer.dtype
        pipe = self._get_pipeline(
            ("copy", dst_dt.name, src_dt.name),
            lambda: _wgsl_copy_source(dst_dt, src_dt),
        )
        meta = _pack_strided_meta(dst.shape, (dst, src))
        self._dispatch(pipe, (src.buffer,), dst.buffer, meta, count)

    def unary(self, op, dst, src):
        """Apply unary ``op`` to ``src`` into ``dst`` on the GPU."""
        if 0 in dst.shape:
            return
        count = math.prod(dst.shape) if dst.shape else 1
        dtype = src.buffer.dtype
        pipe = self._get_pipeline(
            ("unary", op, dtype.name), lambda: _wgsl_unary_source(op, dtype)
        )
        meta = _pack_strided_meta(dst.shape, (dst, src))
        self._dispatch(pipe, (src.buffer,), dst.buffer, meta, count)

    def where(self, dst, condition, a, b):
        """Select ``a`` where ``condition`` is true and ``b`` elsewhere into ``dst`` on the GPU."""
        if 0 in dst.shape:
            return
        count = math.prod(dst.shape) if dst.shape else 1
        dtype = a.buffer.dtype
        pipe = self._get_pipeline(("where", dtype.name), lambda: _wgsl_where_source(dtype))
        meta = _pack_strided_meta(dst.shape, (dst, condition, a, b))
        self._dispatch(pipe, (condition.buffer, a.buffer, b.buffer), dst.buffer, meta, count)

    # ---- backend-webgpu-reduce-matmul ----

    def reduce(self, op, dst, src):
        """Fold ``src`` into ``dst`` on the GPU using one thread per output element."""
        if 0 in src.shape:
            return
        if len(src.shape) > _MAX_DIMS:
            raise ValueError(f"webgpu supports at most {_MAX_DIMS} dimensions, got {len(src.shape)}")
        kept = [d for d, (n, s) in enumerate(zip(src.shape, dst.strides)) if not (s == 0 and n > 1)]
        red = [d for d, (n, s) in enumerate(zip(src.shape, dst.strides)) if s == 0 and n > 1]
        out_size = math.prod(src.shape[d] for d in kept) if kept else 1
        red_size = math.prod(src.shape[d] for d in red) if red else 1

        def pad(xs):
            vals = list(xs)
            return vals + [0] * (_MAX_DIMS - len(vals))

        words = [
            len(kept),
            len(red),
            out_size,
            red_size,
            dst.offset,
            src.offset,
            *pad(src.shape[d] for d in kept),
            *pad(dst.strides[d] for d in kept),
            *pad(src.strides[d] for d in kept),
            *pad(src.shape[d] for d in red),
            *pad(src.strides[d] for d in red),
        ]
        meta = struct.pack(f"<{len(words)}I", *words)
        dtype = src.buffer.dtype
        pipe = self._get_pipeline(
            ("reduce", op, dtype.name), lambda: _wgsl_reduce_source(op, dtype)
        )
        self._dispatch(pipe, (src.buffer,), dst.buffer, meta, out_size)

    def matmul(self, dst, a, b):
        """Run batched ``(B, n, m) @ (B, m, p)`` matrix multiplication on the GPU."""
        batches, n, m = a.shape
        p = b.shape[2]
        total = batches * n * p
        if total == 0:
            return
        dtype = a.buffer.dtype
        meta = struct.pack(
            "<17I",
            batches,
            n,
            m,
            p,
            total,
            dst.offset,
            a.offset,
            b.offset,
            *dst.strides,
            *a.strides,
            *b.strides,
        )
        pipe = self._get_pipeline(("matmul", dtype.name), lambda: _wgsl_matmul_source(dtype))
        self._dispatch(pipe, (a.buffer, b.buffer), dst.buffer, meta, total)

    # ---- backend-webgpu-training ----

    def take(self, dst, src_buffer, positions):
        """Gather ``dst[i] = src_buffer[positions[i]]`` on the GPU."""
        if 0 in dst.shape:
            return
        count = math.prod(dst.shape) if dst.shape else 1
        dtype = src_buffer.dtype
        pipe = self._get_pipeline(("take", dtype.name), lambda: _wgsl_take_source(dtype))
        meta = _pack_strided_meta(dst.shape, (dst, positions))
        self._dispatch(pipe, (src_buffer, positions.buffer), dst.buffer, meta, count)

    def put(self, dst_buffer, positions, src):
        """Scatter ``dst_buffer[positions[i]] = src[i]`` on the GPU."""
        if 0 in positions.shape:
            return
        count = math.prod(positions.shape) if positions.shape else 1
        dtype = dst_buffer.dtype
        pipe = self._get_pipeline(("put", dtype.name), lambda: _wgsl_put_source(dtype))
        meta = _pack_strided_meta(positions.shape, (positions, src))
        self._dispatch(pipe, (positions.buffer, src.buffer), dst_buffer, meta, count)

    def put_add(self, dst_buffer, positions, src):
        """Atomically accumulate ``dst_buffer[positions[i]] += src[i]`` on the GPU."""
        if 0 in positions.shape:
            return
        count = math.prod(positions.shape) if positions.shape else 1
        dtype = dst_buffer.dtype
        pipe = self._get_pipeline(("put_add", dtype.name), lambda: _wgsl_put_add_source(dtype))
        meta = _pack_strided_meta(positions.shape, (positions, src))
        self._dispatch(pipe, (positions.buffer, src.buffer), dst_buffer, meta, count)


# ---- backend-webgpu-memory (given) ----

webgpu_device = dd.register_device(WebGPUDevice())


# ---- backend-webgpu-training ----


def train_rnn_on_device(
    sequence,
    vocab_size,
    embed_dim=8,
    hidden_dim=16,
    *,
    steps=25,
    lr=0.08,
    max_grad_norm=5.0,
    seed=0,
    device="webgpu",
):
    """Train ``nabla.RNNLanguageModel`` in ``float32`` on ``device`` to memorize ``sequence``.

    Uses unmodified ``nabla`` (``RNNLanguageModel``, ``Adam``, ``train_truncated_bptt``).
    Returns ``(model, losses)`` where ``losses`` is the list of pre-update float losses.
    """
    dev = dd.device(device)
    rng = random.Random(seed)
    model = nb.RNNLanguageModel(
        vocab_size, embed_dim, hidden_dim, generator=rng, dtype=dd.float32, device=dev
    )
    opt = nb.Adam(model.parameters(), lr=lr)
    tokens = dd.tensor([sequence[:-1]], dtype=dd.int64, device=dev)
    targets = dd.tensor([sequence[1:]], dtype=dd.int64, device=dev)
    chunks = [(tokens, targets)] * steps
    losses, _ = nb.train_truncated_bptt(
        model, chunks, opt, max_grad_norm=max_grad_norm, dtype=dd.float32, device=dev
    )
    return model, losses
