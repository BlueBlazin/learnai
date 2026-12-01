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
    raise NotImplementedError


def _np_binary(op, x, y):
    """Apply the binary operation ``op`` (a key of ``dd.BINARY_FUNCTIONS``) to NumPy arrays ``x, y``."""
    raise NotImplementedError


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
        raise NotImplementedError

    def binary(self, op, dst, a, b):
        """Apply binary ``op`` to ``a`` and ``b`` and write into ``dst``."""
        raise NotImplementedError

    def where(self, dst, condition, a, b):
        """Write ``a`` where ``condition`` is true and ``b`` elsewhere into ``dst``."""
        raise NotImplementedError


# ---- backend-numpy-memory (given) ----

numpy_device = dd.register_device(NumpyDevice())


# =====================================================================================
# Fast paths for the NumPy backend.
# =====================================================================================


# =====================================================================================
# Part B: The WebGPU backend.
# =====================================================================================
