"""dyad: a tensor library in pure Python that works the way PyTorch does.

A tensor is a small record over a flat storage. The element at index
``(i0, ..., ik)`` lives at storage position ``offset + sum(i_d * strides[d])``.
Strides are counted in elements, as in PyTorch.

The library has two halves.

- The front end (``Tensor`` and the module functions) owns the metadata: offset,
  shape, strides, broadcasting, dtype promotion, and the rules for views. It never
  reads or writes a buffer itself.
- A device owns memory and loops. The front end hands a device ``View`` records
  ``(buffer, offset, shape, strides)`` and the device runs a kernel over them.
  ``Device`` is the whole contract. ``PythonDevice`` implements it with
  ``array.array`` buffers and Python loops.

Inside each class, and then among the module functions, the code stands in the order
it was written in. A comment line of dashes with a name in it heads each part.
"""

import builtins
import math
from collections import namedtuple

# =====================================================================================
# The fixed layout: dtypes, the view record, and the device contract.
# =====================================================================================

# ---- dyad-storage-and-strides (given) ----


class DType:
    """An element type.

    ``typecode`` is the ``array.array`` code that stores it and ``itemsize`` its size
    in bytes. ``category`` orders the kinds for promotion: 0 for bool, 1 for integers,
    2 for floats. ``python_type`` converts a Python value to this type the way a cast
    does: ``int`` truncates toward zero and ``bool`` is true for anything nonzero.
    """

    def __init__(self, name, typecode, itemsize, category, python_type):
        self.name = name
        self.typecode = typecode
        self.itemsize = itemsize
        self.category = category
        self.python_type = python_type

    @property
    def is_floating_point(self):
        return self.category == 2

    def __repr__(self):
        return f"dyad.{self.name}"


float32 = DType("float32", "f", 4, 2, float)
float64 = DType("float64", "d", 8, 2, float)
int64 = DType("int64", "q", 8, 1, int)
bool = DType("bool", "B", 1, 0, builtins.bool)  # from here on, bool is the dtype

# The Python type that a cast into an array.array of each typecode applies.
_PYTHON_TYPE = {dtype.typecode: dtype.python_type for dtype in (float32, float64, int64, bool)}

# What a kernel receives for each operand: a buffer of the device and the three numbers
# that say which of its elements the operand covers.
View = namedtuple("View", ["buffer", "offset", "shape", "strides"])


class Device:
    """The device contract: memory functions and kernels.

    A buffer is whatever the device wants it to be. It holds ``n`` elements of one
    dtype and it knows that dtype. Nothing outside the device looks inside a buffer.

    Every ``View`` passed to one kernel call has the same shape. The front end has
    already broadcast the operands (with stride 0) and cast them to the dtype the
    operation computes in. A kernel never allocates and never returns a value. It
    writes into the destination it was given.
    """

    name = "device"
    dtypes = (float32, float64, int64, bool)

    def supports(self, dtype):
        """Whether this device can store ``dtype``."""
        return dtype in self.dtypes

    def __repr__(self):
        return f"device(type='{self.name}')"

    # Memory.

    def allocate(self, n, dtype):
        """Return a new buffer of ``n`` elements of ``dtype``, all zero."""
        raise NotImplementedError

    def upload(self, values, dtype):
        """Return a new buffer holding the flat list ``values`` cast to ``dtype``."""
        raise NotImplementedError

    def download(self, buffer):
        """Return every element of ``buffer`` as a flat list of Python values."""
        raise NotImplementedError

    def read(self, buffer, position):
        """Return the element at ``position`` as a Python bool, int, or float."""
        raise NotImplementedError

    def write(self, buffer, position, value):
        """Store the Python scalar ``value``, cast to the buffer's dtype, at ``position``."""
        raise NotImplementedError

    # Kernels.

    def fill(self, dst, value):
        """Set every element of ``dst`` to the Python scalar ``value``, cast to its dtype."""
        raise NotImplementedError

    def copy(self, dst, src):
        """Set ``dst[i] = src[i]`` for every index ``i``, cast to the dtype of ``dst``."""
        raise NotImplementedError

    def unary(self, op, dst, src):
        """Set ``dst[i] = op(src[i])``. ``op`` is a key of ``UNARY_FUNCTIONS``."""
        raise NotImplementedError

    def binary(self, op, dst, a, b):
        """Set ``dst[i] = op(a[i], b[i])``. ``op`` is a key of ``BINARY_FUNCTIONS``.

        ``a`` and ``b`` have one dtype. ``dst`` has that dtype, or bool for a
        comparison. ``dst`` may be the same view as ``a`` (an in-place operation).
        """
        raise NotImplementedError

    def where(self, dst, condition, a, b):
        """Set ``dst[i] = a[i] if condition[i] else b[i]``. ``condition`` is bool."""
        raise NotImplementedError

    def reduce(self, op, dst, src):
        """Fold ``src`` into ``dst``: ``dst[i] = op(dst[i], src[i])`` for every index ``i``.

        ``dst`` has the shape of ``src`` and stride 0 on the reduced axes, so many
        indices land on one destination element. The front end has set that element
        to the starting value. ``op`` is ``add``, ``mul``, ``maximum``, ``minimum``,
        ``logical_and``, or ``logical_or``.
        """
        raise NotImplementedError

    def matmul(self, dst, a, b):
        """Batched matrix product of ``a`` ``(B, n, m)`` and ``b`` ``(B, m, p)`` into ``dst``."""
        raise NotImplementedError

    def take(self, dst, src_buffer, positions):
        """Set ``dst[i] = src_buffer[positions[i]]``. ``positions`` is an int64 view."""
        raise NotImplementedError

    def put(self, dst_buffer, positions, src):
        """Set ``dst_buffer[positions[i]] = src[i]``. For a repeated position the last wins."""
        raise NotImplementedError

    def put_add(self, dst_buffer, positions, src):
        """Add ``src[i]`` to ``dst_buffer[positions[i]]``. Repeated positions accumulate."""
        raise NotImplementedError


_devices = {}  # name -> Device, filled below and by register_device


def _find_device(spec):
    """Turn ``None`` (the default device), a registered name, or a ``Device`` into a ``Device``."""
    if spec is None:
        return _devices["python"]
    if isinstance(spec, Device):
        return spec
    if spec not in _devices:
        raise RuntimeError(
            f"unknown device {spec!r}, the registered devices are {sorted(_devices)}"
        )
    return _devices[spec]


# =====================================================================================
# The python device.
# =====================================================================================


# ---- dyad-storage-and-strides ----


class PythonDevice(Device):
    """The reference device: ``array.array`` buffers and Python loops."""

    name = "python"

    # ---- dyad-storage-and-strides: memory ----

    def allocate(self, n, dtype):
        """See ``Device.allocate``. A buffer of this device is an ``array.array``."""
        raise NotImplementedError

    def upload(self, values, dtype):
        """See ``Device.upload``. Each value is cast with ``dtype.python_type`` first."""
        raise NotImplementedError

    def download(self, buffer):
        """See ``Device.download``. Each element comes back as the Python type of the dtype."""
        raise NotImplementedError

    def read(self, buffer, position):
        """See ``Device.read``. A bool element is a Python ``bool``, not the int 0 or 1."""
        raise NotImplementedError

    def write(self, buffer, position, value):
        """See ``Device.write``. The cast is the one ``upload`` applies."""
        raise NotImplementedError


_devices["python"] = PythonDevice()


# =====================================================================================
# Storage and Tensor.
# =====================================================================================

# ---- dyad-storage-and-strides ----


class Storage:
    """A flat buffer on a device, its dtype, its length, and a version number.

    Every view of a tensor shares one ``Storage``. ``_version`` counts the in-place
    writes made through any of them.

    Attributes: ``device``, ``dtype``, ``size`` (the number of elements), ``buffer``
    (the device's buffer), and ``_version`` (0 for a new storage).
    """

    def __init__(self, device, dtype, size=0, values=None):
        """Allocate ``size`` zeros on ``device``, or upload the flat list ``values``.

        With ``values``, ``size`` is ``len(values)``.
        """
        raise NotImplementedError

    def tolist(self):
        """Every element of the buffer, in storage order."""
        raise NotImplementedError


def _contiguous_strides(shape):
    """The strides of a row-major layout: each stride is the product of the sizes to its right.

    A size of 0 counts as 1, as in PyTorch.
    """
    raise NotImplementedError


def _scalar_dtype(value):
    """The dtype PyTorch gives a Python scalar: bool, int64, or the default float32."""
    raise NotImplementedError


def _normalize_dim(dim, ndim):
    """Wrap a negative ``dim`` and raise PyTorch's error when it is out of range.

    With ``ndim`` 0 it accepts 0 and -1 and returns 0, as most PyTorch methods do
    for a 0-d tensor (``squeeze``, ``transpose``, ``sum``). ``size(dim)`` and
    ``stride(dim)`` are exceptions in PyTorch: they refuse a 0-d tensor themselves.
    """
    limit = max(ndim, 1)
    if not -limit <= dim < limit:
        raise IndexError(
            f"Dimension out of range (expected to be in range of [{-limit}, {limit - 1}], "
            f"but got {dim})"
        )
    return dim % limit


def _unpack(args):
    """Accept sizes or dims as separate arguments or as one sequence: ``f(2, 3)``, ``f((2, 3))``."""
    if not args:
        raise TypeError("missing the sizes or dims")
    if len(args) == 1 and isinstance(args[0], (tuple, list)):
        return tuple(args[0])
    return tuple(args)


def _has_tensor_index(index):
    """Whether an index tuple holds a list or an index tensor.

    Every tensor is an index tensor except a 0-d int64 tensor, which acts as an
    integer, as in PyTorch.
    """
    return any(
        isinstance(item, list)
        or (isinstance(item, Tensor) and not (item.ndim == 0 and item.dtype is int64))
        for item in index
    )


def _format_tensor(t):
    """The text of ``repr(t)``, in PyTorch's layout.

    Floats are printed with four decimals, or as ``1.`` when every float is whole.
    PyTorch switches to scientific notation for very large and very small values;
    this function does not, so those print differently.
    """

    def flatten(value):
        if isinstance(value, list):
            for child in value:
                yield from flatten(child)
        else:
            yield value

    values = t.tolist()
    items = list(flatten(values))
    finite = [v for v in items if isinstance(v, float) and math.isfinite(v)]
    whole = all(v == int(v) for v in finite)

    def text(v):
        if not isinstance(v, float) or not math.isfinite(v):
            return str(v)
        return f"{v:.0f}." if whole else f"{v:.4f}"

    width = max((len(text(v)) for v in items), default=0)

    def nest(value, depth, levels):
        if not isinstance(value, list):
            return text(value).rjust(width if levels else 0)
        if levels == 1:
            return "[" + ", ".join(nest(child, depth + 1, 0).rjust(width) for child in value) + "]"
        gap = ",\n" + "\n" * (levels - 2) + " " * (len("tensor(") + depth + 1)
        return "[" + gap.join(nest(child, depth + 1, levels - 1) for child in value) + "]"

    body, suffix = nest(values, 0, t.ndim), ""
    if t.numel() == 0:
        body = "[]"
        suffix += f", size={t.shape}" if t.ndim > 1 else ""
    if t.dtype is float64:
        suffix += f", dtype={t.dtype!r}"
    if t._storage.device.name != "python":
        suffix += f", device='{t._storage.device.name}'"
    return f"tensor({body}{suffix})"


class Tensor:
    """A view of a storage: an offset, a shape, and strides.

    ``_base`` is ``None`` for a tensor that owns its storage. For a view it is the
    tensor the storage was first made for (the root, not the parent view).
    """

    # ---- dyad-storage-and-strides ----

    def __init__(self, storage, shape, strides=None, offset=0):
        """A tensor over ``storage``. Nothing is checked and nothing is copied.

        Sets ``_storage``, ``shape`` (a tuple), ``_strides`` (a tuple: ``strides``, or
        the contiguous strides of ``shape`` when it is ``None``), ``_offset``, and
        ``_base`` (``None``).
        """
        raise NotImplementedError

    def __repr__(self):
        return _format_tensor(self)

    @property
    def dtype(self):
        """The dtype of the storage."""
        raise NotImplementedError

    @property
    def ndim(self):
        """The number of axes."""
        raise NotImplementedError

    @property
    def _version(self):
        """The version number of the storage, so every view of it reports the same."""
        raise NotImplementedError

    def dim(self):
        """The number of axes, as a method. PyTorch has both spellings."""
        raise NotImplementedError

    def size(self, dim=None):
        """The shape, or the size of axis ``dim``. ``dim`` goes through ``_normalize_dim``.

        A 0-d tensor has no axis: any ``dim`` raises ``IndexError``.
        """
        raise NotImplementedError

    def stride(self, dim=None):
        """The strides, or the stride of axis ``dim``. ``dim`` goes through ``_normalize_dim``.

        A 0-d tensor has no axis: any ``dim`` raises ``IndexError``.
        """
        raise NotImplementedError

    def storage_offset(self):
        """The storage position of the element at index ``(0, ..., 0)``."""
        raise NotImplementedError

    def numel(self):
        """The number of elements: the product of the sizes, which is 1 for a 0-d tensor."""
        raise NotImplementedError

    def __len__(self):
        """The size of axis 0. A 0-d tensor raises ``TypeError``."""
        raise NotImplementedError

    def item(self):
        """The one element of a one-element tensor, as a Python value.

        The tensor may have any number of axes. Any other number of elements raises
        ``RuntimeError``.
        """
        raise NotImplementedError

    def __bool__(self):
        """The truth of the one element. Any other number of elements raises ``RuntimeError``."""
        raise NotImplementedError

    def tolist(self):
        """The elements as nested lists of Python values, one level of nesting per axis.

        Entry ``[i0]...[ik]`` is the element at storage position
        ``offset + sum(i_d * strides[d])``. A 0-d tensor gives the bare value.
        """
        raise NotImplementedError


# =====================================================================================
# Module functions, in lesson order.
# =====================================================================================

# ---- dyad-storage-and-strides ----


def _flatten_nested(data):
    """``(shape, flat)`` for a number or for nested lists or tuples.

    ``shape`` is the shape of the nesting and ``flat`` holds the values in row-major
    order. Ragged nesting raises ``ValueError`` when two lists at one depth differ in
    length and ``TypeError`` when a number stands beside a list. A string as the first
    element of a list raises ``ValueError``: PyTorch reads it as one more level of
    nesting.
    """
    raise NotImplementedError


def tensor(data, dtype=None, device=None):
    """A tensor from a number or from nested lists.

    The shape comes from the nesting and the elements are stored in row-major order.
    Without ``dtype``, all bools give bool, bools and ints give int64, and any float
    gives float32. An empty list gives float32. With ``dtype``, every value is cast to
    it. ``device`` is ``None``, a registered name, or a ``Device``. The result owns a
    new storage of exactly its elements, with contiguous strides and offset 0. Ragged
    nesting raises ``ValueError`` or ``TypeError``. An int outside the range of int64
    raises ``ValueError`` when the dtype is int64.
    """
    raise NotImplementedError
