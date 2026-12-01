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


import numpy as np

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
    raise NotImplementedError


def coalesce_axes(views):
    """Merge adjacent axes that are contiguous in every view of ``views``.

    Drops size-1 axes and merges adjacent axes ``(d, d + 1)`` whenever
    ``v.strides[d] == shape[d + 1] * v.strides[d + 1]`` for every view ``v``.
    Returns a tuple of views with the coalesced shape and strides.
    """
    raise NotImplementedError


def as_numpy_view(view):
    """Return a zero-copy strided NumPy view over ``view.buffer`` matching ``view``."""
    raise NotImplementedError


class FastNumpyDevice(NumpyDevice):
    """``NumpyDevice`` upgraded with contiguous and coalesced zero-copy fast paths."""

    name = "numpy"

    def fill(self, dst, value):
        """Fill ``dst`` using a contiguous slice or zero-copy strided view."""
        raise NotImplementedError

    def copy(self, dst, src):
        """Copy ``src`` into ``dst`` without position arrays when ``dst`` has no overlap."""
        raise NotImplementedError

    def unary(self, op, dst, src):
        """Apply unary ``op`` via contiguous slices or coalesced zero-copy NumPy views."""
        raise NotImplementedError

    def binary(self, op, dst, a, b):
        """Apply binary ``op`` via contiguous slices or coalesced zero-copy NumPy views."""
        raise NotImplementedError

    def where(self, dst, condition, a, b):
        """Apply ``where`` via contiguous slices or coalesced zero-copy NumPy views."""
        raise NotImplementedError

    def reduce(self, op, dst, src):
        """Fold ``src`` into ``dst`` via NumPy ufunc ``.reduce`` over stride-0 axes."""
        raise NotImplementedError

    def matmul(self, dst, a, b):
        """Batched matrix product directly over zero-copy strided NumPy views."""
        raise NotImplementedError


# ---- backend-fast-paths (given) ----

fast_numpy_device = dd.register_device(FastNumpyDevice())


# =====================================================================================
# Part B: The WebGPU backend.
# =====================================================================================
