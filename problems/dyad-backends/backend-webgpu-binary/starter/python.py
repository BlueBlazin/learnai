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

import numpy as np
import wgpu

# isort: split
import dyad as dd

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
    raise NotImplementedError


def _wgsl_binary_expr(op, dtype):
    """Return ``(out_wgsl_type, expr)`` for binary ``op`` on operands ``va`` and ``vb`` of ``dtype``."""
    raise NotImplementedError


def _wgsl_binary_source(op, dtype):
    """Build WGSL source for a strided, broadcast binary compute kernel."""
    raise NotImplementedError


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
        raise NotImplementedError

    def _dispatch(self, pipeline, read_buffers, write_buffer, meta_bytes, count):
        """Submit one compute pass with ``count`` threads, copying any aliased read buffers on GPU."""
        raise NotImplementedError

    def binary(self, op, dst, a, b):
        """Run strided broadcast binary ``op`` on ``a`` and ``b`` into ``dst`` on the GPU."""
        raise NotImplementedError


# ---- backend-webgpu-memory (given) ----

webgpu_device = dd.register_device(WebGPUDevice())
