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

The lines above describe the finished library. A file part of the way through the
course holds what its lessons have written so far. Inside each class, and then among
the module functions, the code stands in lesson order, and a comment line of dashes
heads each part with the id of its lesson. A kernel is a loop over storage. The first
one is written in lesson dyad-strided-loop, and nothing before that lesson uses a
``View``.
"""

import array
import builtins
import itertools
import math
import operator
from collections import namedtuple

# =====================================================================================
# The fixed layout: dtypes, the view record, and the device contract.
# =====================================================================================

# ---- dyad-device-memory (given) ----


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

    Every ``View`` passed to one call of an elementwise kernel (``fill``, ``copy``,
    ``unary``, ``binary``, ``where``, ``reduce``) has the same shape. The front end
    has already broadcast the operands (with stride 0) and cast them to the dtype
    the operation computes in. ``matmul`` takes three shapes that fit a matrix
    product. ``take``, ``put``, and ``put_add`` take a whole buffer and two views
    of one shape. A kernel never allocates and never returns a value. It writes
    into the destination it was given. An int64 result outside the range of int64
    wraps around, as in C: a kernel does not raise for it.
    """

    name = "device"
    dtypes = (float32, float64, int64, bool)

    def supports(self, dtype):
        """Whether this device can store ``dtype``."""
        return dtype in self.dtypes

    def __repr__(self):
        return f"device(type='{self.name}')"

    # Memory. Lesson dyad-device-memory implements these five.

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

    # Kernels. Nothing calls one before lesson dyad-strided-loop, which implements the
    # first (fill). Each of the others is implemented by the lesson that first needs
    # it. Skip from here to the end of the class until then.

    def fill(self, dst, value):
        """Set every element of ``dst`` to the Python scalar ``value``, cast to its dtype."""
        raise NotImplementedError

    def copy(self, dst, src):
        """Set ``dst[i] = src[i]`` for every index ``i``, cast to the dtype of ``dst``."""
        raise NotImplementedError

    def unary(self, op, dst, src):
        """Set ``dst[i] = op(src[i])``. ``op`` is a key of ``UNARY_FUNCTIONS``.

        ``dst`` has the dtype of ``src``, or bool for ``isnan``.
        """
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
        """Set ``dst_buffer[positions[i]] = src[i]``.

        When a position repeats, its cell ends up holding one of the values written
        to it. Which one is not specified: a device may write in any order.
        """
        raise NotImplementedError

    def put_add(self, dst_buffer, positions, src):
        """Add ``src[i]`` to ``dst_buffer[positions[i]]``. Repeated positions accumulate.

        In a bool buffer the sum is a logical or.
        """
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

# ---- dyad-elementwise (given) ----
# The scalar function behind each operator name. Python raises where IEEE arithmetic
# returns inf or nan. These follow IEEE, as PyTorch does. Values from a bool buffer
# arrive as the integers 0 and 1.


def _div(a, b):
    try:
        return a / b
    except ZeroDivisionError:
        if a == 0 or math.isnan(a):
            return math.nan
        return math.copysign(math.inf, a) * math.copysign(1.0, b)


def _pow(a, b):
    if isinstance(a, int) and isinstance(b, int) and b < 0:
        # PyTorch keeps the integer dtype: only 1 and -1 have a nonzero result.
        return 1 if a == 1 else (-1) ** (b % 2) if a == -1 else 0
    try:
        result = a**b
    except ZeroDivisionError:  # zero to a negative power
        return math.copysign(math.inf, a) if b % 2 == 1 else math.inf
    except OverflowError:
        return math.inf if a > 0 or b % 2 == 0 else -math.inf
    return math.nan if isinstance(result, complex) else result


def _exp(a):
    try:
        return math.exp(a)
    except OverflowError:
        return math.inf


def _log(a):
    if a > 0:
        return math.log(a)
    return -math.inf if a == 0 else math.nan


def _sqrt(a):
    return math.sqrt(a) if a >= 0 else math.nan


def _maximum(a, b):
    return a if a >= b or math.isnan(a) else b  # a nan in either operand wins


def _minimum(a, b):
    return a if a <= b or math.isnan(a) else b


def _wrap_int64(value):
    """The int64 that C arithmetic leaves for the exact integer ``value``.

    An int64 buffer refuses a Python int outside ``[-2**63, 2**63)`` with
    ``OverflowError``. PyTorch's integer arithmetic wraps around there: the result is
    ``value`` modulo ``2**64``, taken from the signed range.
    """
    return (value + 2**63) % 2**64 - 2**63


UNARY_FUNCTIONS = {
    "neg": operator.neg,
    "abs": abs,
    "exp": _exp,
    "log": _log,
    "sqrt": _sqrt,
    "tanh": math.tanh,
    "logical_not": operator.not_,
    "bitwise_not": operator.invert,
    "isnan": math.isnan,
}

BINARY_FUNCTIONS = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "div": _div,
    "pow": _pow,
    "maximum": _maximum,
    "minimum": _minimum,
    "eq": operator.eq,
    "ne": operator.ne,
    "lt": operator.lt,
    "le": operator.le,
    "gt": operator.gt,
    "ge": operator.ge,
    "logical_and": operator.and_,
    "logical_or": operator.or_,
    "logical_xor": operator.xor,
    "bitwise_and": operator.and_,
    "bitwise_or": operator.or_,
    "bitwise_xor": operator.xor,
}

_COMPARISONS = ("eq", "ne", "lt", "le", "gt", "ge")
_LOGICAL = ("logical_and", "logical_or", "logical_xor")
# What ``&``, ``|``, ``^``, and ``~`` compute on integers, by the name of what they
# compute on bools.
_BITWISE = {
    "logical_and": "bitwise_and",
    "logical_or": "bitwise_or",
    "logical_xor": "bitwise_xor",
    "logical_not": "bitwise_not",
}

# ---- dyad-strided-loop ----


def strided_positions(view):
    """Yield the storage position of every element of ``view`` in row-major order.

    ``view`` is a ``View``; its buffer is not used. The position of the element at
    index ``(i0, ..., ik)`` is ``offset + sum(i_d * strides[d])``, and the indices
    run with the last one fastest. A shape with a 0 in it yields nothing, and a 0-d
    view yields its offset once. A stride may be 0, and then one position is yielded
    more than once. The kernels of every later lesson walk their operands with this
    function.
    """
    # This is the odometer. The last axis is the fastest wheel: a run of n positions
    # `step` apart, which `range` produces without a Python-level loop. When the run
    # ends, the axis to its left advances by one stride. An axis that reaches its size
    # resets to zero (its stride is taken back `size` times) and carries into the next
    # axis to the left. On the outer axes a stride of 0 needs no special case: the
    # wheel turns and the position stays. `range` refuses a step of 0, so the run of
    # the last axis is then one position repeated.
    _, offset, shape, strides = view
    if 0 in shape:
        return
    if not shape:
        yield offset
        return
    *outer_shape, n = shape
    *outer_strides, step = strides
    index = [0] * len(outer_shape)
    row = offset
    while True:
        yield from range(row, row + n * step, step) if step else itertools.repeat(row, n)
        for d in reversed(range(len(outer_shape))):
            index[d] += 1
            row += outer_strides[d]
            if index[d] < outer_shape[d]:
                break
            index[d] = 0
            row -= outer_strides[d] * outer_shape[d]
        else:
            return  # the carry ran off the left end: every element was visited


# ---- dyad-device-memory ----


class PythonDevice(Device):
    """The reference device: ``array.array`` buffers and Python loops."""

    name = "python"

    # ---- dyad-device-memory ----

    def allocate(self, n, dtype):
        """See ``Device.allocate``. A buffer of this device is an ``array.array``."""
        return array.array(dtype.typecode, bytes(n * dtype.itemsize))

    def upload(self, values, dtype):
        """See ``Device.upload``. Each value is cast with ``dtype.python_type`` first."""
        return array.array(dtype.typecode, map(dtype.python_type, values))

    def download(self, buffer):
        """See ``Device.download``. Each element comes back as the Python type of the dtype."""
        return list(map(_PYTHON_TYPE[buffer.typecode], buffer))

    def read(self, buffer, position):
        """See ``Device.read``. A bool element is a Python ``bool``, not the int 0 or 1."""
        return _PYTHON_TYPE[buffer.typecode](buffer[position])

    def write(self, buffer, position, value):
        """See ``Device.write``. The cast is the one ``upload`` applies."""
        buffer[position] = _PYTHON_TYPE[buffer.typecode](value)

    # ---- dyad-strided-loop ----

    def fill(self, dst, value):
        """See ``Device.fill``. Only the cells that ``dst`` covers change."""
        out = dst.buffer
        value = _PYTHON_TYPE[out.typecode](value)
        for position in strided_positions(dst):
            out[position] = value

    # ---- dyad-contiguity ----

    def copy(self, dst, src):
        """See ``Device.copy``. Each view is walked by its own offset and strides.

        The cast is the one ``write`` applies. Only the cells that ``dst`` covers
        change.
        """
        out, data = dst.buffer, src.buffer
        cast = _PYTHON_TYPE[out.typecode]
        for po, ps in zip(strided_positions(dst), strided_positions(src)):
            out[po] = cast(data[ps])

    # ---- dyad-elementwise ----

    def unary(self, op, dst, src):
        """See ``Device.unary``. Each view is walked by its own offset and strides.

        An int64 result outside the range of int64 is stored as ``_wrap_int64`` of it.
        """
        f = UNARY_FUNCTIONS[op]
        out, data = dst.buffer, src.buffer
        for po, ps in zip(strided_positions(dst), strided_positions(src)):
            value = f(data[ps])
            try:
                out[po] = value
            except OverflowError:  # an int64 result out of range wraps around
                out[po] = _wrap_int64(value)

    def binary(self, op, dst, a, b):
        """See ``Device.binary``. Each view is walked by its own offset and strides.

        An int64 result outside the range of int64 is stored as ``_wrap_int64`` of it.
        """
        f = BINARY_FUNCTIONS[op]
        out, x, y = dst.buffer, a.buffer, b.buffer
        for po, pa, pb in zip(strided_positions(dst), strided_positions(a), strided_positions(b)):
            value = f(x[pa], y[pb])
            try:
                out[po] = value
            except OverflowError:  # an int64 result out of range wraps around
                out[po] = _wrap_int64(value)

    # ---- dyad-masks ----

    def where(self, dst, condition, a, b):
        """See ``Device.where``. Each view is walked by its own offset and strides."""
        out, c, x, y = dst.buffer, condition.buffer, a.buffer, b.buffer
        walk = zip(*map(strided_positions, (dst, condition, a, b)))
        for po, pc, pa, pb in walk:
            out[po] = x[pa] if c[pc] else y[pb]

    # ---- dyad-reductions ----

    def reduce(self, op, dst, src):
        """See ``Device.reduce``. Each view is walked by its own offset and strides.

        ``op`` is a key of ``BINARY_FUNCTIONS``. Only the cells that ``dst`` covers
        change. An int64 result outside the range of int64 is stored as
        ``_wrap_int64`` of it, as in ``binary``.
        """
        f = BINARY_FUNCTIONS[op]
        out, data = dst.buffer, src.buffer
        # dst has stride 0 on the reduced axes, so po stays put while ps moves along them.
        for po, ps in zip(strided_positions(dst), strided_positions(src)):
            value = f(out[po], data[ps])
            try:
                out[po] = value
            except OverflowError:  # an int64 result out of range wraps around
                out[po] = _wrap_int64(value)

    # ---- dyad-matmul ----

    def matmul(self, dst, a, b):
        """See ``Device.matmul``. ``dst`` has the shape ``(B, n, p)``.

        Sets ``dst[t, i, j]`` to the sum over ``k`` of ``a[t, i, k] * b[t, k, j]``. Each
        view is read through its own offset and strides, and any of them may be 0.
        With ``m`` 0 the sum has no terms and every element of ``dst`` is set to 0.
        Only the cells that ``dst`` covers change. An int64 result outside the range
        of int64 is stored as ``_wrap_int64`` of it.
        """
        batches, n, m = a.shape
        p = b.shape[2]
        out, x, y = dst.buffer, a.buffer, b.buffer
        for batch in range(batches):
            a0 = a.offset + batch * a.strides[0]
            b0 = b.offset + batch * b.strides[0]
            d0 = dst.offset + batch * dst.strides[0]
            # Read each column of b once. Each row of a is then paired with every column.
            columns = [
                [y[b0 + k * b.strides[1] + j * b.strides[2]] for k in range(m)] for j in range(p)
            ]
            for i in range(n):
                row = [x[a0 + i * a.strides[1] + k * a.strides[2]] for k in range(m)]
                for j, column in enumerate(columns):
                    value = sum(map(operator.mul, row, column))
                    try:
                        out[d0 + i * dst.strides[1] + j * dst.strides[2]] = value
                    except OverflowError:  # an int64 result out of range wraps around
                        out[d0 + i * dst.strides[1] + j * dst.strides[2]] = _wrap_int64(value)

    # ---- dyad-index-tensors ----

    def take(self, dst, src_buffer, positions):
        """See ``Device.take``. ``dst`` and ``positions`` have one shape.

        Each is walked by its own offset and strides. An element of ``positions`` is
        a position in ``src_buffer``, used as it is. Only the cells that ``dst``
        covers change.
        """
        out, index = dst.buffer, positions.buffer
        for po, pp in zip(strided_positions(dst), strided_positions(positions)):
            out[po] = src_buffer[index[pp]]

    # ---- dyad-index-put ----

    def put(self, dst_buffer, positions, src):
        """See ``Device.put``. ``positions`` and ``src`` have one shape.

        Each is walked by its own offset and strides, in row-major order of the
        index. An element of ``positions`` is a position in ``dst_buffer``, used as
        it is. Only the cells that ``positions`` names change. When a position
        repeats, its cell ends up with one of the values written to it.
        """
        index, data = positions.buffer, src.buffer
        for pp, ps in zip(strided_positions(positions), strided_positions(src)):
            dst_buffer[index[pp]] = data[ps]

    def put_add(self, dst_buffer, positions, src):
        """See ``Device.put_add``. Like ``put``, but each value is added to its cell.

        A position that repeats takes every one of its values. An int64 sum outside
        the range of int64 wraps around. In a bool buffer the sum is a logical or:
        a cell is true when it was true or a true value was added to it.
        """
        index, data = positions.buffer, src.buffer
        is_bool = dst_buffer.typecode == bool.typecode
        for pp, ps in zip(strided_positions(positions), strided_positions(src)):
            value = dst_buffer[index[pp]] + data[ps]
            try:
                dst_buffer[index[pp]] = value > 0 if is_bool else value
            except OverflowError:  # an int64 result out of range wraps around
                dst_buffer[index[pp]] = _wrap_int64(value)


_devices["python"] = PythonDevice()


# =====================================================================================
# Storage and Tensor.
# =====================================================================================

# ---- dyad-device-memory ----


class Storage:
    """A flat buffer on a device, its dtype, its length, and a version number.

    Every view of a tensor shares one ``Storage``. ``_version`` counts the in-place
    writes made through any of them.

    Attributes: ``device``, ``dtype``, ``size`` (the number of elements), ``buffer``
    (the device's buffer), and ``_version`` (0 for a new storage).
    """

    def __init__(self, device, dtype, size=0, values=None):
        """Allocate ``size`` zeros on ``device``, or upload the flat list ``values``.

        With ``values``, ``size`` is ``len(values)``. Raises ``TypeError`` if
        ``device.supports(dtype)`` is false (checked from lesson dyad-devices on).
        """
        if not device.supports(dtype):  # dyad-devices
            raise TypeError(f"the {device.name} device does not support {dtype.name}")
        self.device = device
        self.dtype = dtype
        self.size = size if values is None else len(values)
        if values is None:
            self.buffer = device.allocate(size, dtype)
        else:
            self.buffer = device.upload(values, dtype)
        self._version = 0

    def tolist(self):
        """Every element of the buffer, in storage order."""
        return self.device.download(self.buffer)


# ---- dyad-storage-and-strides ----


def _contiguous_strides(shape):
    """The strides of a row-major layout: each stride is the product of the sizes to its right.

    A size of 0 counts as 1, as in PyTorch.
    """
    strides = [1] * len(shape)
    for d in range(len(shape) - 2, -1, -1):
        strides[d] = strides[d + 1] * max(shape[d + 1], 1)
    return tuple(strides)


# ---- dyad-storage-and-strides (given) ----


def _format_tensor(t):
    """The text of ``repr(t)``, in PyTorch's layout.

    Floats are printed with four decimals, or as ``1.`` when every float is whole.
    This function never uses scientific notation. PyTorch does for some tensors
    (``torch.tensor([0.1, 100.25])`` prints as ``tensor([1.0000e-01, 1.0025e+02])``),
    and those print differently here.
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


# ---- dyad-index-views (given) ----


def _has_tensor_index(index):
    """Whether an index tuple holds a list, a tuple, a Python bool, or an index tensor.

    A list or a tuple inside the index is read as an index tensor, as in PyTorch:
    ``x[(0, 1),]`` picks rows 0 and 1, while ``x[0, 1]`` is two integers. A Python
    bool is read as a 0-d bool mask. Every tensor is an index tensor except a 0-d
    int64 tensor, which acts as an integer.
    """
    return any(
        isinstance(item, (list, tuple, builtins.bool))
        or (isinstance(item, Tensor) and not (item.ndim == 0 and item.dtype is int64))
        for item in index
    )


def _index_tuple(index):
    """The ``index`` of ``x[index]`` as a tuple of items, by PyTorch's rule.

    A tuple is its items. A list is one item, an index tensor, unless it has fewer
    than 32 items and one of them is a tensor, a list, a tuple, a string, a slice,
    ``None``, or ``...``. Such a list is read as the tuple of its items, so
    ``x[[0, [1, 2]]]`` is ``x[0, [1, 2]]`` and ``x[[[0, 1]]]`` is ``x[[0, 1],]``.
    Anything else is one item.
    """
    if isinstance(index, tuple):
        return index
    if isinstance(index, list) and len(index) < 32:
        for item in index:
            if item is None or item is Ellipsis:
                return tuple(index)
            if isinstance(item, (Tensor, list, tuple, str, slice)):
                return tuple(index)
    return (index,)


# ---- dyad-write-element (given) ----

# The largest finite float32.
_FLOAT32_MAX = (2.0 - 2.0**-23) * 2.0**127


def _check_number(value, dtype, unpack=False):
    """Raise where PyTorch refuses to store the Python number ``value`` as ``dtype``.

    ``value`` must be a bool, an int, or a float: anything else raises
    ``TypeError``. A float raises ``RuntimeError`` when ``dtype`` is int64 and the
    float is a nan, an infinity, or outside the range of int64, and when ``dtype``
    is float32 and the float is finite and beyond the largest float32. An int
    outside the range of int64 raises ``ValueError`` with ``unpack``, which is how
    ``x[index] = value`` reads a number. Without ``unpack`` (``fill_``, ``full``,
    ``masked_fill``) it raises ``OverflowError`` when it is outside ``[0, 2**64)``
    and ``RuntimeError`` when ``dtype`` is int64. Every other number passes: a
    float is truncated toward zero for int64, and any nonzero number is true for
    bool. Returns ``None``.
    """
    if not isinstance(value, (int, float)):
        raise TypeError(f"can't assign a {type(value).__name__} to a {dtype.name} tensor")
    if isinstance(value, float):
        if dtype is int64 and not -(2.0**63) <= value < 2.0**63:
            raise RuntimeError("value cannot be converted to type int64 without overflow")
        if dtype is float32 and math.isfinite(value) and abs(value) > _FLOAT32_MAX:
            raise RuntimeError("value cannot be converted to type float32 without overflow")
    elif not -(2**63) <= value < 2**63:
        if unpack:
            raise ValueError("Overflow when unpacking long long")
        if not 0 <= value < 2**64:
            raise OverflowError("int too big to convert")
        if dtype is int64:
            raise RuntimeError("value cannot be converted to type int64 without overflow")


# ---- dyad-permute-squeeze (given) ----


def _is_int(value):
    """Whether PyTorch reads ``value`` as one int argument, such as a ``dim``.

    True for a Python int that is not a bool and for a 0-d int64 tensor.
    """
    if isinstance(value, Tensor):
        return value.ndim == 0 and value.dtype is int64
    return isinstance(value, int) and not isinstance(value, builtins.bool)


def _normalize_dim(dim, ndim):
    """Wrap a negative ``dim`` and raise PyTorch's error when it is out of range.

    Returns a Python int. With ``ndim`` 0 it accepts 0 and -1 and returns 0, as most
    PyTorch methods do for a 0-d tensor (``squeeze``, ``transpose``, ``sum``).
    ``size(dim)`` and ``stride(dim)`` are exceptions in PyTorch, which is why they do
    not call this. A ``dim`` that ``_is_int`` refuses (a bool, a float, ``None``, a
    tensor with axes) raises ``TypeError``.
    """
    if not _is_int(dim):
        raise TypeError(f"argument 'dim' must be int, not {type(dim).__name__}")
    dim = operator.index(dim)
    limit = max(ndim, 1)
    if not -limit <= dim < limit:
        raise IndexError(
            f"Dimension out of range (expected to be in range of [{-limit}, {limit - 1}], "
            f"but got {dim})"
        )
    return dim % limit


def _unpack(args):
    """Accept sizes or dims as separate arguments or as one sequence: ``f(2, 3)``, ``f((2, 3))``.

    Returns a tuple of Python ints. As in PyTorch, an entry that is a float or anything
    else that is not an integer raises ``TypeError``, and so does a call with no
    arguments. A one-element integer tensor counts as an integer. A bool raises
    ``TypeError`` as the first entry and counts as 0 or 1 after it, which is what
    PyTorch does.
    """
    if not args:
        raise TypeError("missing the sizes or dims")
    if len(args) == 1 and isinstance(args[0], (tuple, list)):
        args = args[0]
    values = []
    for position, value in enumerate(args):
        try:
            if position == 0 and isinstance(value, builtins.bool):
                raise TypeError
            values.append(int(operator.index(value)))
        except TypeError:
            raise TypeError(
                f"must be tuple of ints, but found element of type {type(value).__name__} "
                f"at pos {position}"
            ) from None
    return tuple(values)


# ---- dyad-reductions (given) ----

# The value of an argument that was not passed. It is the default of ``dim`` in
# ``sum``, ``prod``, and ``mean``, so that a call without ``dim`` can be told from
# ``dim=None`` (both reduce every axis), and the default of their ``keepdim``, which
# PyTorch takes only together with ``dim``. ``max`` and ``min`` use it the same way.
_NO_DIM = object()


# ---- dyad-storage-and-strides ----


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
        self._storage = storage
        self.shape = tuple(shape)
        self._strides = _contiguous_strides(self.shape) if strides is None else tuple(strides)
        self._offset = offset
        self._base = None

    @property
    def dtype(self):
        """The dtype of the storage."""
        return self._storage.dtype

    @property
    def ndim(self):
        """The number of axes."""
        return len(self.shape)

    def size(self, dim=None):
        """The shape, or the size of axis ``dim``.

        A negative ``dim`` counts from the end. A ``dim`` outside ``[-ndim, ndim - 1]``
        raises ``IndexError``. A 0-d tensor has no axis: any ``dim`` raises
        ``IndexError``.
        """
        if dim is None:
            return self.shape
        if self.ndim == 0:
            raise IndexError(f"Dimension specified as {dim} but tensor has no dimensions")
        if not -self.ndim <= dim < self.ndim:
            raise IndexError(
                f"Dimension out of range (expected to be in range of [{-self.ndim}, "
                f"{self.ndim - 1}], but got {dim})"
            )
        return self.shape[dim]

    def stride(self, dim=None):
        """The strides, or the stride of axis ``dim``.

        A negative ``dim`` counts from the end. A ``dim`` outside ``[-ndim, ndim - 1]``
        raises ``IndexError``. A 0-d tensor has no axis: any ``dim`` raises
        ``IndexError``.
        """
        if dim is None:
            return self._strides
        if self.ndim == 0:
            raise IndexError(f"Dimension specified as {dim} but tensor has no dimensions")
        if not -self.ndim <= dim < self.ndim:
            raise IndexError(
                f"Dimension out of range (expected to be in range of [{-self.ndim}, "
                f"{self.ndim - 1}], but got {dim})"
            )
        return self._strides[dim]

    def storage_offset(self):
        """The storage position of the element at index ``(0, ..., 0)``."""
        return self._offset

    def numel(self):
        """The number of elements: the product of the sizes, which is 1 for a 0-d tensor."""
        return math.prod(self.shape)

    def item(self):
        """The one element of a one-element tensor, as a Python value.

        The tensor may have any number of axes. Any other number of elements raises
        ``RuntimeError``.
        """
        if self.numel() != 1:
            raise RuntimeError(
                f"a Tensor with {self.numel()} elements cannot be converted to Scalar"
            )
        return self._storage.device.read(self._storage.buffer, self._offset)

    def __bool__(self):
        """The truth of the one element. Any other number of elements raises ``RuntimeError``."""
        if self.numel() != 1:
            count = "no values" if self.numel() == 0 else "more than one value"
            raise RuntimeError(f"Boolean value of Tensor with {count} is ambiguous")
        return builtins.bool(self.item())

    def tolist(self):
        """The elements as nested lists of Python values, one level of nesting per axis.

        Entry ``[i0]...[ik]`` is the element at storage position
        ``offset + sum(i_d * strides[d])``. A 0-d tensor gives the bare value.
        """
        read, buffer = self._storage.device.read, self._storage.buffer

        def walk(d, position):
            if d == self.ndim:
                return read(buffer, position)
            stride = self._strides[d]
            return [walk(d + 1, position + i * stride) for i in range(self.shape[d])]

        return walk(0, self._offset)

    # ---- dyad-storage-and-strides (given) ----

    def __repr__(self):
        return _format_tensor(self)

    def dim(self):
        """The number of axes, as a method. PyTorch has both spellings."""
        return len(self.shape)

    def __len__(self):
        """The size of axis 0. A 0-d tensor raises ``TypeError``."""
        if self.ndim == 0:
            raise TypeError("len() of a 0-d tensor")
        return self.shape[0]

    # ---- dyad-index-views ----

    def _make_view(self, shape, strides, offset):
        """A tensor over the same storage with the given shape, strides, and offset.

        Its ``_base`` is the tensor that owns the storage: ``self`` when ``self`` owns
        it, else ``self._base``. Nothing is checked.
        """
        view = Tensor(self._storage, shape, strides, offset)
        view._base = self if self._base is None else self._base
        return view

    def __getitem__(self, index):
        """Basic indexing: ``self[index]`` as a view of the same storage.

        ``index`` is one item or a tuple of items, as ``_index_tuple`` reads it:
        integers and slices with a step of 1 or more. Raises ``IndexError`` for an
        integer out of range, for more items than axes, and for a float or any other
        object that is not an integer, and ``ValueError`` for a step below 1. A
        string raises ``TypeError``, as in PyTorch.

        Two kinds of index belong to later lessons. Each is one line of this function,
        ``raise NotImplementedError`` until its lesson replaces it with a call of the
        method it adds: an index that holds a list, a tuple, a Python bool, or a
        tensor other than a 0-d int64 tensor (lesson dyad-index-tensors), and an index
        that holds ``None`` or ``...`` (lesson dyad-index-newaxis). They are tested
        first, in that order.
        """
        index = _index_tuple(index)
        if _has_tensor_index(index):
            return self._getitem_tensors(index)  # dyad-index-tensors
        if any(item is None or item is Ellipsis for item in index):
            return self._getitem_new_axes(index)  # dyad-index-newaxis
        if len(index) > self.ndim:
            raise IndexError(f"too many indices for tensor of dimension {self.ndim}")
        shape, strides, offset = [], [], self._offset
        for d, item in enumerate(index):  # item d indexes axis d
            if isinstance(item, slice):
                if item.step is not None and item.step < 0:
                    raise ValueError("step must be greater than zero")
                start, stop, step = item.indices(self.shape[d])
                offset += start * self._strides[d]
                shape.append(len(range(start, stop, step)))
                strides.append(self._strides[d] * step)
            else:
                if isinstance(item, str):
                    raise TypeError("new(): invalid data type 'str'")
                try:
                    i = operator.index(item)
                except TypeError:
                    raise IndexError(
                        "only integers, slices (`:`), ellipsis (`...`), None and int64 or "
                        f"bool tensors are valid indices (got {type(item).__name__})"
                    ) from None
                size = self.shape[d]
                if not -size <= i < size:
                    raise IndexError(
                        f"index {i} is out of bounds for dimension {d} with size {size}"
                    )
                offset += (i % size) * self._strides[d]
        shape.extend(self.shape[len(index) :])
        strides.extend(self._strides[len(index) :])
        return self._make_view(shape, strides, offset)

    # ---- dyad-write-element ----

    @property
    def _version(self):
        """How many writes the storage has taken, through this tensor or any other one
        over it: the storage's ``_version``."""
        return self._storage._version

    def __setitem__(self, index, value):
        """``self[index] = value``: write through the view that ``index`` selects.

        ``index`` is read by ``_index_tuple``. When ``self[index]`` is a 0-d view and
        ``value`` is a Python number, the number is cast to the dtype and written to
        the storage at the view's offset, and the storage's ``_version`` goes up by
        1. An index that ``self[index]`` refuses raises the same error here, and a
        ``value`` that is not a tensor raises what ``_check_number(value, dtype,
        unpack=True)`` raises. Nothing is written then.

        Three other paths belong to later lessons. Each is one line of this function,
        ``raise NotImplementedError`` until its lesson replaces it: an index that holds
        a list, a tuple, a Python bool, or a tensor other than a 0-d int64 tensor
        (lesson dyad-index-put), which is tested before anything else; a tensor
        ``value`` (lesson dyad-inplace copies it into the view); and a number for a
        view that has axes (lesson dyad-inplace fills the view), which is tested after
        ``_check_number``.
        """
        index = _index_tuple(index)
        if _has_tensor_index(index):
            return self._setitem_tensors(index, value)  # dyad-index-put
        target = self[index]
        if isinstance(value, Tensor):
            return _copy_to(target, value)  # dyad-inplace
        _check_number(value, self.dtype, unpack=True)
        if target.ndim > 0:
            return target.fill_(value)  # dyad-inplace
        storage = self._storage
        storage.device.write(storage.buffer, target._offset, value)
        storage._version += 1

    # ---- dyad-index-newaxis ----

    def _getitem_new_axes(self, index):
        """``self[index]`` for a tuple of basic index items that holds ``None`` or ``...``.

        ``None`` adds an axis of size 1 at its place in the result. Its stride is the
        one PyTorch gives it: size times stride of the axis of ``self`` that the next
        integer or slice would index, or 1 when no axis is left. The first ``...``
        stands for every axis that no integer or slice of the index names, and a
        later ``...`` stands for none. Raises ``IndexError`` when the integers and
        slices outnumber the axes. The integers and slices themselves behave as in
        ``__getitem__``.
        """
        named = sum(1 for item in index if item is not None and item is not Ellipsis)
        if named > self.ndim:
            raise IndexError(f"too many indices for tensor of dimension {self.ndim}")
        # Widen self first, with one axis of size 1 per None. Every item then has an
        # axis of the widened view, and what is left to do is an index of integers and
        # slices: ":" for each None and for each axis that "..." covers.
        shape, strides, plain = [], [], []
        d = 0  # the next axis of self that an index item consumes
        expanded = False
        for item in index:
            if item is None:
                shape.append(1)
                strides.append(self.shape[d] * self._strides[d] if d < self.ndim else 1)
                plain.append(slice(None))
            elif item is Ellipsis:
                skipped = 0 if expanded else self.ndim - named
                shape.extend(self.shape[d : d + skipped])
                strides.extend(self._strides[d : d + skipped])
                plain.extend([slice(None)] * skipped)
                d += skipped
                expanded = True
            else:
                shape.append(self.shape[d])
                strides.append(self._strides[d])
                plain.append(item)
                d += 1
        shape.extend(self.shape[d:])
        strides.extend(self._strides[d:])
        return self._make_view(shape, strides, self._offset)[tuple(plain)]

    def __index__(self):
        """The element of a one-element int64 or bool tensor as a Python ``int``.

        Python calls this where it needs an integer, so with it a tensor works as an
        integer index, as a slice bound, and as a size. The tensor may have any
        number of axes. A float tensor, and any other number of elements, raises
        ``TypeError``.
        """
        if self.numel() != 1 or self.dtype.is_floating_point:
            raise TypeError(
                "only integer tensors of a single element can be converted to an index"
            )
        return int(self.item())

    # ---- dyad-permute-squeeze ----

    def permute(self, *dims):
        """Reorder the axes: axis ``k`` of the result is axis ``dims[k]`` of ``self``.

        Returns a view. ``dims`` is given as separate arguments or as one sequence, and
        a negative entry counts from the end. Raises ``RuntimeError`` unless ``dims``
        names every axis once, and ``IndexError`` for an entry out of range.
        """
        dims = _unpack(dims)
        if len(dims) != self.ndim:
            raise RuntimeError(
                "permute(): number of dimensions in the tensor input does not match the length "
                f"of the desired ordering of dimensions i.e. input.dim() = {self.ndim} is not "
                f"equal to len(dims) = {len(dims)}"
            )
        dims = [_normalize_dim(d, self.ndim) for d in dims]
        if len(set(dims)) != len(dims):
            raise RuntimeError("permute(): duplicate dims are not allowed.")
        return self._make_view(
            [self.shape[d] for d in dims], [self._strides[d] for d in dims], self._offset
        )

    def transpose(self, dim0, dim1):
        """Swap axes ``dim0`` and ``dim1``. Returns a view.

        Negative values count from the end. Out of range raises ``IndexError``. A 0-d
        tensor accepts 0 and -1.
        """
        dims = list(range(self.ndim))
        dim0, dim1 = _normalize_dim(dim0, self.ndim), _normalize_dim(dim1, self.ndim)
        if self.ndim > 0:
            dims[dim0], dims[dim1] = dim1, dim0
        return self.permute(dims)

    @property
    def mT(self):
        """The last two axes swapped, as a view.

        A 0-d tensor returns itself and a 1-d tensor raises ``RuntimeError``.
        """
        if self.ndim == 0:
            return self
        if self.ndim == 1:
            raise RuntimeError(
                "tensor.mT is only supported on matrices or batches of matrices. "
                f"Got {self.ndim}-D tensor."
            )
        return self.transpose(-2, -1)

    def squeeze(self, dim=None):
        """Drop axes of size 1: all of them, or those among ``dim``, which ``_unpack`` reads.

        Returns a view. A named axis whose size is not 1 is kept, without an error.
        Negative values count from the end. Out of range raises ``IndexError``, and an
        axis named twice raises ``RuntimeError``.
        """
        if dim is None:
            chosen = range(self.ndim)
        else:
            chosen = [_normalize_dim(d, self.ndim) for d in _unpack((dim,))]
            if len(set(chosen)) != len(chosen):
                raise RuntimeError("dim appears multiple times in the list of dims")
        keep = [d for d in range(self.ndim) if not (d in chosen and self.shape[d] == 1)]
        return self._make_view(
            [self.shape[d] for d in keep], [self._strides[d] for d in keep], self._offset
        )

    def unsqueeze(self, dim):
        """Insert an axis of size 1 at position ``dim`` of the result. Returns a view.

        ``dim`` runs from ``-(ndim + 1)`` to ``ndim``. Out of range raises
        ``IndexError``. The new axis has the stride PyTorch gives it.
        """
        dim = _normalize_dim(dim, self.ndim + 1)
        # Any stride would do for an axis of size 1. PyTorch picks the one that keeps
        # a contiguous tensor contiguous: the span of the axis that now follows it.
        stride = self.shape[dim] * self._strides[dim] if dim < self.ndim else 1
        return self._make_view(
            self.shape[:dim] + (1,) + self.shape[dim:],
            self._strides[:dim] + (stride,) + self._strides[dim:],
            self._offset,
        )

    # ---- dyad-factories (given) ----

    def _operand(self):
        """The record a kernel takes for this tensor."""
        return View(self._storage.buffer, self._offset, self.shape, self._strides)

    # ---- dyad-contiguity ----

    def is_contiguous(self):
        """Whether the tensor is laid out in row-major order, by PyTorch's test.

        Each stride must equal the product of the sizes to its right. Axes of size 1
        are skipped because their stride is never used, and a tensor with no elements
        is contiguous. The offset plays no part.
        """
        if self.numel() == 0:
            return True
        expected = 1
        for size, stride in zip(reversed(self.shape), reversed(self._strides)):
            if size == 1:
                continue
            if stride != expected:
                return False
            expected *= size
        return True

    def clone(self):
        """A copy of this tensor that owns its storage.

        The result has the shape, dtype, device, and elements of ``self``, over a new
        storage of exactly ``numel()`` cells: offset 0, contiguous strides, ``_base``
        ``None``. One call of the device's ``copy`` kernel moves the elements.
        """
        out = zeros(self.shape, dtype=self.dtype, device=self._storage.device)
        self._storage.device.copy(out._operand(), self._operand())
        return out

    def contiguous(self):
        """``self`` itself when it is already contiguous, otherwise ``clone()``."""
        return self if self.is_contiguous() else self.clone()

    # ---- dyad-as-strided ----

    def as_strided(self, size, stride, storage_offset=None):
        """A view of the storage with shape ``size``, strides ``stride``, and the given offset.

        ``size`` and ``stride`` are sequences of equal length. ``storage_offset`` is
        a position in the storage, not relative to ``self``, and ``None`` means the
        offset of ``self``. Nothing of the record of ``self`` is used beyond that.
        Raises ``RuntimeError`` when the lengths differ, when a stride, a size, or
        ``storage_offset`` is negative, and when the view has elements and its last
        one lies beyond the storage.
        """
        size, stride = tuple(size), tuple(stride)
        offset = self._offset if storage_offset is None else storage_offset
        if len(size) != len(stride):
            raise RuntimeError(
                f"mismatch in length of strides and shape: {len(stride)} and {len(size)}"
            )
        if any(s < 0 for s in stride):
            raise RuntimeError(
                "as_strided: Negative strides are not supported at the moment, "
                f"got strides: {list(stride)}"
            )
        if offset < 0:
            raise RuntimeError(f"Tensor: invalid storage offset {offset}")
        if any(n < 0 for n in size):
            raise RuntimeError(
                f"Storage size calculation overflowed with sizes={list(size)} and "
                f"strides={list(stride)}"
            )
        if math.prod(size) > 0:
            last = offset + sum((n - 1) * s for n, s in zip(size, stride))
            if last >= self._storage.size:
                raise RuntimeError(
                    f"setStorage: sizes {list(size)}, strides {list(stride)}, storage offset "
                    f"{offset} requiring a storage size of {last + 1} are out of bounds for "
                    f"storage of size {self._storage.size}"
                )
        return self._make_view(size, stride, offset)

    def diagonal(self, offset=0, dim1=0, dim2=1):
        """The diagonal of axes ``dim1`` and ``dim2``, as a view.

        Axes ``dim1`` and ``dim2`` are removed and the diagonal becomes the last axis
        of the result. Element ``k`` of it has index ``k`` on ``dim1`` and
        ``k + offset`` on ``dim2`` for ``offset >= 0``, and ``k - offset`` on ``dim1``
        and ``k`` on ``dim2`` for ``offset < 0``. An ``offset`` past the corner gives
        a diagonal of length 0 at the offset of ``self``. Out of range axes raise
        ``IndexError``, and ``dim1`` equal to ``dim2`` raises ``RuntimeError``.
        """
        dim1, dim2 = _normalize_dim(dim1, self.ndim), _normalize_dim(dim2, self.ndim)
        if dim1 == dim2:
            raise RuntimeError(f"diagonal dimensions cannot be identical {dim1}, {dim2}")
        rows, columns = self.shape[dim1], self.shape[dim2]
        start = self._offset
        if offset >= 0:
            length = max(min(rows, columns - offset), 0)
            start += offset * self._strides[dim2] if length else 0
        else:
            length = max(min(rows + offset, columns), 0)
            start -= offset * self._strides[dim1] if length else 0
        rest = [d for d in range(self.ndim) if d not in (dim1, dim2)]
        # One step along the diagonal is one step along each of the two axes.
        return self.as_strided(
            [self.shape[d] for d in rest] + [length],
            [self._strides[d] for d in rest] + [self._strides[dim1] + self._strides[dim2]],
            start,
        )

    def unfold(self, dim, size, step):
        """Sliding windows of ``size`` elements, ``step`` apart, along ``dim``, as a view.

        Axis ``dim`` of the result counts the windows that fit,
        ``(n - size) // step + 1`` for an axis of size ``n``, and a new last axis of
        size ``size`` runs inside a window. Raises ``RuntimeError`` when ``size``
        exceeds ``n`` or is negative and when ``step`` is below 1, and ``IndexError``
        for ``dim`` out of range. A 0-d tensor counts as one axis of size 1.
        """
        dim = _normalize_dim(dim, self.ndim)
        length = self.shape[dim] if self.ndim else 1
        if size < 0:
            raise RuntimeError(f"size is {size} but must be >= 0")
        if size > length:
            raise RuntimeError(
                f"maximum size for tensor at dimension {dim} is {length} but size is {size}"
            )
        if step <= 0:
            raise RuntimeError(f"step is {step} but must be > 0")
        if self.ndim == 0:
            return self.as_strided((size,), (1,))
        shape, strides = list(self.shape), list(self._strides)
        shape[dim] = (length - size) // step + 1
        strides[dim] = self._strides[dim] * step
        return self.as_strided(shape + [size], strides + [self._strides[dim]])

    # ---- dyad-expand-broadcast ----

    def expand(self, *sizes):
        """A view of ``self`` broadcast to ``sizes``: separate ints or one tuple or list.

        Shapes align from the right. An axis of size 1 takes any size of 0 or more,
        every other axis keeps its size, and ``-1`` stands for the size an axis has.
        Sizes beyond the axes of ``self`` are new leading axes, and ``-1`` is not
        allowed for one. An axis whose size changes gets stride 0, an axis whose size
        stays keeps its stride, and a new axis left at size 1 gets the stride PyTorch
        gives it. Raises ``RuntimeError`` for fewer sizes than axes, for a size that
        differs from an axis whose size is not 1, and for a negative size other than
        ``-1``.
        """
        sizes = _unpack(sizes)
        if len(sizes) < self.ndim:
            raise RuntimeError(
                f"expand: the number of sizes provided ({len(sizes)}) must be greater or equal "
                f"to the number of dimensions in the tensor ({self.ndim})"
            )
        shape, strides = [0] * len(sizes), [0] * len(sizes)
        for i in range(len(sizes) - 1, -1, -1):
            d = i - (len(sizes) - self.ndim)  # the axis of self under result axis i
            if d >= 0:
                size, stride = self.shape[d], self._strides[d]
            else:
                # A new leading axis starts as an unsqueezed axis of size 1.
                size = 1
                stride = shape[i + 1] * strides[i + 1] if i + 1 < len(sizes) else 0
            target = sizes[i]
            if target == -1:
                if d < 0:
                    raise RuntimeError(
                        "The expanded size of the tensor (-1) isn't allowed in a leading, "
                        f"non-existing dimension {i}"
                    )
                target = size
            if size != target:
                if size != 1 or target < 0:
                    raise RuntimeError(
                        f"The expanded size of the tensor ({target}) must match the existing "
                        f"size ({size}) at non-singleton dimension {i}.  Target sizes: "
                        f"{list(sizes)}.  Tensor sizes: {list(self.shape)}"
                    )
                size, stride = target, 0  # one stored element serves the whole axis
            shape[i], strides[i] = size, stride
        return self._make_view(shape, strides, self._offset)

    # ---- dyad-view-reshape ----

    def view(self, *shape):
        """The same elements in the same row-major order under ``shape``, as a view.

        ``shape`` is separate ints or one tuple or list, and one entry may be ``-1``:
        it is replaced by the size that makes the element counts agree. Raises
        ``RuntimeError`` when the shape does not hold ``numel()`` elements, and when
        no strides over this storage show the elements in that shape (PyTorch's rule).
        """
        shape = _infer_size(_unpack(shape), self.numel())
        strides = _view_strides(self.shape, self._strides, shape)
        if strides is None:
            raise RuntimeError(
                "view size is not compatible with input tensor's size and stride (at least one "
                "dimension spans across two contiguous subspaces). Use .reshape(...) instead."
            )
        return self._make_view(shape, strides, self._offset)

    def reshape(self, *shape):
        """What ``view(shape)`` returns when a view exists, and otherwise a copy.

        The copy is a new contiguous tensor of that shape that owns its storage. The
        errors for the shape are those of ``view``.
        """
        shape = _infer_size(_unpack(shape), self.numel())
        strides = _view_strides(self.shape, self._strides, shape)
        if strides is None:
            return Tensor(self.clone()._storage, shape)
        return self._make_view(shape, strides, self._offset)

    def flatten(self, start_dim=0, end_dim=-1):
        """Merge axes ``start_dim`` through ``end_dim`` into one, as ``reshape`` does.

        When the two name one axis, the result is ``self`` itself. A 0-d tensor gives
        shape ``(1,)``. Raises ``RuntimeError`` when ``start_dim`` comes after
        ``end_dim`` and ``IndexError`` for an axis out of range, which for a 0-d
        tensor is anything but 0 and -1.
        """
        start, end = _normalize_dim(start_dim, self.ndim), _normalize_dim(end_dim, self.ndim)
        if self.ndim == 0:
            return self.reshape(1)
        if start > end:
            raise RuntimeError("flatten() has invalid args: start_dim cannot come after end_dim")
        if start == end:
            return self
        merged = math.prod(self.shape[start : end + 1])
        return self.reshape(self.shape[:start] + (merged,) + self.shape[end + 1 :])

    def unflatten(self, dim, sizes):
        """Split axis ``dim`` into axes of the given ``sizes``, as a view.

        ``sizes`` is a tuple or a list with at least one entry, and one entry may be
        ``-1``. Raises ``RuntimeError`` for empty ``sizes`` (whatever ``dim`` is),
        when the sizes do not multiply to the size of the axis, and for a 0-d
        tensor, and ``IndexError`` for ``dim`` out of range.
        """
        sizes = tuple(sizes)
        if not sizes:
            raise RuntimeError("unflatten: sizes must be non-empty")
        if self.ndim == 0:
            raise RuntimeError("Dimension specified as 0 but tensor has no dimensions")
        dim = _normalize_dim(dim, self.ndim)
        try:
            sizes = _infer_size(sizes, self.shape[dim])
        except RuntimeError:
            raise RuntimeError(
                f"unflatten: Provided sizes {list(sizes)} don't multiply up to the size of dim "
                f"{dim} ({self.shape[dim]}) in the input tensor"
            ) from None
        return self.view(self.shape[:dim] + sizes + self.shape[dim + 1 :])

    # ---- dyad-dtypes ----

    def to(self, target):
        """This tensor with the dtype ``target``, or on the device ``target``.

        With the dtype of ``self``, the result is ``self`` itself. Another dtype gives
        a new contiguous tensor that owns its storage, with the shape and device of
        ``self`` and every element cast, in one call of the device's ``copy`` kernel.
        A ``target`` that is not a ``DType`` is a device name or ``Device`` object.
        That path is tested first and belongs to lesson dyad-devices: it is one line
        of this function, ``raise NotImplementedError`` until that lesson replaces it.
        """
        if not isinstance(target, DType):
            return self._to_device(target)  # dyad-devices
        if target is self.dtype:
            return self
        # The copy kernel casts to the dtype of its destination.
        out = zeros(self.shape, dtype=target, device=self._storage.device)
        self._storage.device.copy(out._operand(), self._operand())
        return out

    def float(self):
        """``to(float32)``."""
        return self.to(float32)

    def double(self):
        """``to(float64)``."""
        return self.to(float64)

    def long(self):
        """``to(int64)``."""
        return self.to(int64)

    def bool(self):
        """``to(bool)``."""
        return self.to(bool)

    # ---- dyad-elementwise ----

    def __add__(self, other):
        """``self + other``, for a tensor or a Python number, through ``_binary_op``."""
        return _binary_op("add", self, other)

    def __sub__(self, other):
        """``self - other``, through ``_binary_op``."""
        return _binary_op("sub", self, other)

    def __rsub__(self, other):
        """``other - self``, for a Python number on the left."""
        return _binary_op("sub", other, self)

    def __pow__(self, exponent):
        """``self ** exponent``, through ``_binary_op``.

        A negative Python int as the exponent of a tensor that is not floating point
        raises ``RuntimeError``.
        """
        if isinstance(exponent, int) and exponent < 0 and not self.dtype.is_floating_point:
            raise RuntimeError("Integers to negative integer powers are not allowed.")
        return _binary_op("pow", self, exponent)

    def __neg__(self):
        """``-self``, through ``_unary_op``.

        A bool tensor raises ``NotImplementedError`` with a message, as in PyTorch.
        It is a kind of ``RuntimeError``.
        """
        if self.dtype is bool:
            raise NotImplementedError(
                "Negation, the `-` operator, on a bool tensor is not supported. If you are "
                "trying to invert a mask, use the `~` or `logical_not()` operator instead."
            )
        return _unary_op("neg", self)

    def exp(self):
        """``e ** self`` elementwise. A tensor that is not floating point gives float32."""
        return _unary_op("exp", self, floating=True)

    # ---- dyad-elementwise (given) ----

    def __radd__(self, other):
        return _binary_op("add", other, self)

    def __mul__(self, other):
        return _binary_op("mul", self, other)

    def __rmul__(self, other):
        return _binary_op("mul", other, self)

    def __truediv__(self, other):
        return _binary_op("div", self, other)

    def __rtruediv__(self, other):
        return _binary_op("div", other, self)

    def __rpow__(self, base):
        return _binary_op("pow", base, self)

    def abs(self):
        if self.dtype is bool:
            raise NotImplementedError("abs is not implemented for bool tensors")
        return _unary_op("abs", self)

    def log(self):
        return _unary_op("log", self, floating=True)

    def sqrt(self):
        return _unary_op("sqrt", self, floating=True)

    def tanh(self):
        return _unary_op("tanh", self, floating=True)

    def maximum(self, other):
        return maximum(self, other)

    def minimum(self, other):
        return minimum(self, other)

    # ---- dyad-comparisons ----

    def __eq__(self, other):
        """``self == other`` elementwise, as a bool tensor, through ``_binary_op``."""
        return _binary_op("eq", self, other)

    def __lt__(self, other):
        """``self < other`` elementwise, as a bool tensor, through ``_binary_op``."""
        return _binary_op("lt", self, other)

    def logical_and(self, other):
        """Whether both elements are nonzero, as a bool tensor, through ``_binary_op``.

        ``other`` is a tensor, and anything else raises ``TypeError``. The operands
        may have any dtype.
        """
        if not isinstance(other, Tensor):
            raise TypeError("logical_and(): argument 'other' must be Tensor")
        return _binary_op("logical_and", self, other)

    def logical_not(self):
        """Whether each element is zero, as a new bool tensor with the shape of ``self``.

        ``self`` may have any dtype.
        """
        return _unary_op("logical_not", self.to(bool))

    def __and__(self, other):
        """``self & other``, through ``_mask_op``: logical on bools, bitwise on integers."""
        return _mask_op("logical_and", self, other)

    # ---- dyad-comparisons (given) ----

    def __ne__(self, other):
        return _binary_op("ne", self, other)

    def __le__(self, other):
        return _binary_op("le", self, other)

    def __gt__(self, other):
        return _binary_op("gt", self, other)

    def __ge__(self, other):
        return _binary_op("ge", self, other)

    def __hash__(self):
        return id(self)  # defining __eq__ would otherwise make tensors unhashable

    def logical_or(self, other):
        if not isinstance(other, Tensor):
            raise TypeError("logical_or(): argument 'other' must be Tensor")
        return _binary_op("logical_or", self, other)

    def logical_xor(self, other):
        if not isinstance(other, Tensor):
            raise TypeError("logical_xor(): argument 'other' must be Tensor")
        return _binary_op("logical_xor", self, other)

    def __rand__(self, other):
        return _mask_op("logical_and", other, self)

    def __or__(self, other):
        return _mask_op("logical_or", self, other)

    def __ror__(self, other):
        return _mask_op("logical_or", other, self)

    def __xor__(self, other):
        return _mask_op("logical_xor", self, other)

    def __rxor__(self, other):
        return _mask_op("logical_xor", other, self)

    def __invert__(self):
        return _mask_op("logical_not", self, self)

    # ---- dyad-masks ----

    def masked_fill(self, mask, value):
        """A new tensor with ``value`` where ``mask`` is true and the elements of ``self`` elsewhere.

        ``mask`` is a bool tensor, broadcast with ``self``: another dtype raises
        ``RuntimeError``. ``value`` is a Python scalar or a 0-d tensor, whose element
        is used: a tensor with one or more axes raises ``RuntimeError``. It is cast
        to the dtype of ``self``, which is the dtype of the result, and a number that
        ``_check_number(value, self.dtype)`` refuses raises as it does there.
        ``self`` does not change.
        """
        if mask.dtype is not bool:
            raise RuntimeError(
                f"masked_fill only supports boolean masks, but got dtype {mask.dtype.name}"
            )
        if isinstance(value, Tensor):
            if value.ndim != 0:
                raise RuntimeError(
                    "masked_fill only supports a 0-dimensional value tensor, but got tensor "
                    f"with {value.ndim} dimension(s)."
                )
            value = value.item()
        _check_number(value, self.dtype)
        value = tensor(value, dtype=self.dtype, device=self._storage.device)
        return where(mask, value, self)

    def nonzero(self):
        """The indices of the nonzero elements: an int64 tensor of shape ``(count, ndim)``.

        Row ``r`` is the index of the ``r``-th nonzero element in row-major order.
        A nan is nonzero and ``-0.0`` is zero. The result is a new contiguous tensor
        on the device of ``self``. No element is read with the device's ``read``.
        """
        flags = (self != 0)._storage.tolist()  # a new tensor: its storage is exactly its elements
        every_index = itertools.product(*map(range, self.shape))
        rows = [index for index, flag in zip(every_index, flags) if flag]
        flat = [i for index in rows for i in index]
        storage = Storage(self._storage.device, int64, values=flat)
        return Tensor(storage, (len(rows), self.ndim))

    # ---- dyad-inplace ----

    def add_(self, other):
        """Add ``other`` to ``self`` in place, through ``_inplace_op``. Returns ``self``."""
        return _inplace_op("add", self, other)

    def __iadd__(self, other):
        """The ``+=`` operator: ``add_(other)``.

        Python binds the name on the left to whatever this returns, so it returns
        ``self``.
        """
        return self.add_(other)

    def fill_(self, value):
        """Set every element to ``value``, cast to the dtype of ``self``. Returns ``self``.

        ``value`` is a Python bool, int, or float, or a 0-d tensor, whose element is
        used. A tensor with one or more axes raises ``RuntimeError``. A number that
        ``_check_number(value, self.dtype)`` refuses raises as it does there: a nan
        for an int64 ``self``, ``1e40`` for a float32 ``self``. The element of a
        tensor is checked only for an int64 ``self``. One call of the device's
        ``fill`` kernel writes, and then the storage's ``_version`` goes up by 1.
        With a number no overlap check is made: a tensor with a stride of 0 is
        filled like any other. With a tensor ``value``,
        ``_check_no_internal_overlap(self)`` is made first, because PyTorch's
        ``fill_`` with a tensor is a ``copy_`` of it.
        """
        if isinstance(value, Tensor):
            if value.ndim != 0:
                raise RuntimeError(
                    "fill_ only supports 0-dimension value tensor but got tensor with "
                    f"{value.ndim} dimensions."
                )
            _check_no_internal_overlap(self)
            value = value.item()
            if self.dtype is int64:
                _check_number(value, int64)
        else:
            _check_number(value, self.dtype)
        # PyTorch allows fill_ with a number on an expanded tensor: every write stores the
        # same value.
        self._storage.device.fill(self._operand(), value)
        self._storage._version += 1
        return self

    def zero_(self):
        """Set every element to 0: ``fill_(0)``. Returns ``self``."""
        return self.fill_(0)

    def copy_(self, src):
        """Copy the elements of ``src`` into ``self``. Returns ``self``.

        ``src`` is a tensor, or a Python bool, int, or float, which stands for the 0-d
        tensor ``tensor(src)`` on the device of ``self``. Anything else raises
        ``TypeError``, as in ``result_type``. ``src`` is broadcast to the shape of
        ``self`` and cast to its dtype, from any dtype to any dtype, in one call of
        the device's ``copy`` kernel. Then the storage's ``_version`` goes up by 1.
        Raises ``RuntimeError``, with nothing written and the version unchanged, when
        ``src`` does not broadcast to the shape of ``self``, when the two are on
        different devices, and when ``_check_no_internal_overlap(self)`` or
        ``_check_no_partial_overlap(self, src)`` refuses. The overlap check gets
        ``src`` as it was passed, before it is broadcast.
        """
        if not isinstance(src, Tensor):
            src = tensor(src, dtype=result_type(src), device=self._storage.device)
        device = _common_device(self, src)
        _check_no_internal_overlap(self)
        _check_no_partial_overlap(self, src)
        device.copy(self._operand(), src.expand(self.shape)._operand())
        self._storage._version += 1
        return self

    # ---- dyad-inplace (given) ----

    def sub_(self, other):
        return _inplace_op("sub", self, other)

    def mul_(self, other):
        return _inplace_op("mul", self, other)

    def div_(self, other):
        return _inplace_op("div", self, other)

    def __isub__(self, other):
        return self.sub_(other)

    def __imul__(self, other):
        return self.mul_(other)

    def __itruediv__(self, other):
        return self.div_(other)

    # ---- dyad-reductions ----

    def sum(self, dim=_NO_DIM, keepdim=_NO_DIM):
        """The sum over ``dim``, through ``_reduce``, which defines ``dim`` and ``keepdim``.

        A floating-point tensor keeps its dtype. A bool or int64 tensor is summed in
        int64. The sum of no elements is 0.
        """
        source = self if self.dtype.is_floating_point else self.to(int64)
        return _reduce("add", source, dim, keepdim, initial=0)

    def prod(self, dim=_NO_DIM, keepdim=_NO_DIM):
        """The product over the one axis ``dim``, or over every axis without ``dim``.

        The dtype rule is that of ``sum``. The product of no elements is 1. ``dim``
        is an int as ``_is_int`` reads it: ``None``, a bool, a tuple, a list, and a
        tensor with axes raise ``TypeError``, as in PyTorch.
        """
        if dim is not _NO_DIM and not _is_int(dim):
            raise TypeError(f"prod(): argument 'dim' must be int, not {type(dim).__name__}")
        source = self if self.dtype.is_floating_point else self.to(int64)
        return _reduce("mul", source, dim, keepdim, initial=1)

    def mean(self, dim=_NO_DIM, keepdim=_NO_DIM):
        """The mean over ``dim``: the sum divided by the number of elements folded into one.

        ``dim`` and ``keepdim`` are those of ``sum``. A tensor that is not floating
        point raises ``NotImplementedError`` with a message, as in PyTorch (a kind
        of ``RuntimeError``). The mean of no elements is nan.
        """
        if not self.dtype.is_floating_point:
            raise NotImplementedError(
                "mean(): could not infer output dtype. Input dtype must be either a floating "
                f"point or complex dtype. Got: {self.dtype.name}"
            )
        count = math.prod(self.shape[d] for d in _reduction_dims(dim, self.ndim))
        return self.sum(dim, keepdim) / count

    def amax(self, dim=(), keepdim=False):
        """The largest element over ``dim``, through ``_reduce`` without a starting value.

        The result has the dtype of ``self``. A nan among the elements folded into
        one is their maximum. A reduced axis of size 0 raises, as ``_reduce`` says.
        """
        return _reduce("maximum", self, dim, keepdim)

    def all(self, dim=None, keepdim=False):
        """Whether every element over ``dim`` is nonzero, as a bool tensor.

        ``dim`` and ``keepdim`` are those of ``_reduce``, with one exception: an empty
        tuple or list reduces nothing, and the result is ``self != 0`` whatever
        ``keepdim`` is. A tensor as ``dim`` must be 0-d and int64: any other tensor
        raises ``TypeError``. A nan is nonzero. Over no elements the answer is
        ``True``.
        """
        if isinstance(dim, Tensor) and not _is_int(dim):
            raise TypeError("all(): a tensor as 'dim' must be a 0-d int64 tensor")
        if isinstance(dim, (tuple, list)) and not dim:
            return self != 0  # unlike sum, all and any over an empty tuple reduce nothing
        return _reduce("logical_and", self.to(bool), dim, keepdim, initial=True)

    def any(self, dim=None, keepdim=False):
        """Whether some element over ``dim`` is nonzero, as a bool tensor.

        ``dim`` and ``keepdim`` are those of ``all``, the empty tuple and the
        ``TypeError`` included. Over no elements the answer is ``False``.
        """
        if isinstance(dim, Tensor) and not _is_int(dim):
            raise TypeError("any(): a tensor as 'dim' must be a 0-d int64 tensor")
        if isinstance(dim, (tuple, list)) and not dim:
            return self != 0
        return _reduce("logical_or", self.to(bool), dim, keepdim, initial=False)

    # ---- dyad-reductions (given) ----

    def amin(self, dim=(), keepdim=False):
        return _reduce("minimum", self, dim, keepdim)

    # ---- dyad-argmax ----

    def argmax(self, dim=None, keepdim=False):
        """The index of the largest element along the one axis ``dim``, as an int64 tensor.

        The result and the errors are those of ``_arg_reduce("maximum", self, dim,
        keepdim)``, after the checks of ``_check_arg_reduce("argmax", self, dim)``:
        a ``dim`` that is neither ``None`` nor an int raises ``TypeError``, and a
        bool tensor raises ``NotImplementedError`` with a message.
        """
        _check_arg_reduce("argmax", self, dim)
        return _arg_reduce("maximum", self, dim, keepdim)

    def argmin(self, dim=None, keepdim=False):
        """The index of the smallest element along the one axis ``dim``: ``argmax`` with
        ``"argmin"`` and ``"minimum"``, the same checks included."""
        _check_arg_reduce("argmin", self, dim)
        return _arg_reduce("minimum", self, dim, keepdim)

    def max(self, other=_NO_DIM, keepdim=_NO_DIM, *, dim=_NO_DIM):
        """The largest element, the largest along one axis and where it is, or the
        elementwise maximum with another tensor: PyTorch's three calls.

        ``max()`` is ``amax()``. ``max(other)`` with a tensor and nothing else is
        ``maximum(self, other)``. Every other call names one axis, as the first
        argument or as ``dim=``, with or without ``keepdim``, and returns
        ``MaxResult(values, indices)``: ``values`` is ``amax(dim, keepdim)`` and
        ``indices`` is what ``_arg_reduce("maximum", self, dim, keepdim)`` gives. A
        bool tensor is accepted. The axis is an int as ``_is_int`` reads it, so
        ``max(t, False)`` with a 0-d int64 tensor ``t`` reduces along an axis, while
        ``max(t)`` is the elementwise maximum.

        Raises ``TypeError`` for ``keepdim`` without an axis, for an axis given both
        ways, and for an axis that is ``None``, a bool, a float, a tuple, a list, or
        a tensor that is not 0-d int64.
        """
        if other is _NO_DIM and keepdim is _NO_DIM and dim is _NO_DIM:
            return self.amax()
        if isinstance(other, Tensor) and keepdim is _NO_DIM and dim is _NO_DIM:
            return maximum(self, other)
        if (other is _NO_DIM) == (dim is _NO_DIM):
            raise TypeError("max() takes one dim: as the first argument or as dim=")
        dim = other if dim is _NO_DIM else dim
        if not _is_int(dim):
            raise TypeError(f"max(): argument 'dim' must be int, not {type(dim).__name__}")
        keepdim = False if keepdim is _NO_DIM else keepdim
        return MaxResult(self.amax(dim, keepdim), _arg_reduce("maximum", self, dim, keepdim))

    def min(self, other=_NO_DIM, keepdim=_NO_DIM, *, dim=_NO_DIM):
        """The smallest element, the smallest along one axis and where it is, or the
        elementwise minimum with another tensor: ``max`` with ``amin``, ``minimum``,
        ``"minimum"``, and ``MinResult``."""
        if other is _NO_DIM and keepdim is _NO_DIM and dim is _NO_DIM:
            return self.amin()
        if isinstance(other, Tensor) and keepdim is _NO_DIM and dim is _NO_DIM:
            return minimum(self, other)
        if (other is _NO_DIM) == (dim is _NO_DIM):
            raise TypeError("min() takes one dim: as the first argument or as dim=")
        dim = other if dim is _NO_DIM else dim
        if not _is_int(dim):
            raise TypeError(f"min(): argument 'dim' must be int, not {type(dim).__name__}")
        keepdim = False if keepdim is _NO_DIM else keepdim
        return MinResult(self.amin(dim, keepdim), _arg_reduce("minimum", self, dim, keepdim))

    # ---- dyad-argmax (given) ----

    def isnan(self):
        """Whether each element is a nan, as a new bool tensor: one ``unary`` kernel call."""
        device = self._storage.device
        out = zeros(self.shape, dtype=bool, device=device)
        device.unary("isnan", out._operand(), self._operand())
        return out

    # ---- dyad-matmul ----

    def matmul(self, other):
        """``dd.matmul(self, other)``. Anything but a tensor as ``other`` raises ``TypeError``."""
        return matmul(self, other)

    def __matmul__(self, other):
        """``self @ other``: ``dd.matmul(self, other)`` for a tensor ``other``.

        For anything else it returns ``NotImplemented``, and Python raises
        ``TypeError``.
        """
        return matmul(self, other) if isinstance(other, Tensor) else NotImplemented

    # ---- dyad-index-tensors ----

    def _getitem_tensors(self, index):
        """``self[index]`` for a tuple ``index`` in which some item is an index tensor.

        An index tensor is an int64 tensor that is not 0-d. A bool mask, a Python
        bool, a list, and a tuple are index tensors too, and ``_split_index`` hands
        them to lesson dyad-index-masks. The other items are integers, slices,
        ``None``, and ``...``. Returns a new contiguous tensor that owns its
        storage, with the dtype and device of ``self`` and the shape of
        ``_index_positions`` of what ``_split_index`` returns. Its elements are
        gathered by one call of the device's ``take`` kernel. Errors are those of
        the two helpers.
        """
        device = self._storage.device
        source, indices = _split_index(self, index)
        positions = _index_positions(source, indices)
        out = zeros(positions.shape, dtype=self.dtype, device=device)
        device.take(out._operand(), self._storage.buffer, positions._operand())
        return out

    # ---- dyad-gather ----

    def gather(self, dim, index):
        """One element of ``self`` per element of the int64 tensor ``index``, picked along ``dim``.

        The result has the shape of ``index`` and the dtype and device of ``self``.
        For three axes and ``dim == 1`` it is ``out[i][j][k] = self[i][index[i][j][k]][k]``:
        the coordinate on axis ``dim`` comes from ``index``, and every other
        coordinate is the element's own. It is a new contiguous tensor that owns its
        storage, filled by one call of the ``take`` kernel with
        ``_positions_along(self, dim, index, "index")``. ``dim`` may be negative.
        An ``index`` with no elements gives a result with no elements whatever its
        dtype and its other sizes are: only ``dim`` and the device are checked.

        Raises ``TypeError`` for an ``index`` that is not a tensor
        (``_check_tensor``), ``IndexError`` for a ``dim`` out of range, and
        ``RuntimeError`` where ``_positions_along`` does and for an ``index`` on
        another device.
        """
        _check_tensor(index, "gather(): argument 'index'")
        device = _common_device(self, index)
        dim = _normalize_dim(dim, self.ndim)
        out = zeros(index.shape, dtype=self.dtype, device=device)
        if index.numel() > 0:
            positions = _positions_along(self, dim, index, "index")
            device.take(out._operand(), self._storage.buffer, positions._operand())
        return out

    def index_select(self, dim, index):
        """Whole slices of ``self`` along ``dim``, picked by the int64 tensor ``index``.

        ``index`` has one axis; a 0-d ``index`` is read as one element. The result
        is ``self`` with ``len(index)`` slices on axis ``dim``: slice ``i`` of the
        result is slice ``index[i]`` of ``self``, so ``x.index_select(1, i)`` holds
        the elements of ``x[:, i]``. It is a new contiguous tensor that owns its
        storage, never a view. ``dim`` may be negative. A 0-d ``self`` counts as
        one element: ``index`` must then hold exactly one 0, and the result is 0-d.

        Raises ``TypeError`` for an ``index`` that is not a tensor
        (``_check_tensor``), ``IndexError`` for a ``dim`` out of range and for an
        ``index`` with two or more axes, and
        ``RuntimeError`` when the dtype of ``index`` is not int64, for an ``index``
        on another device, and for a 0-d ``self`` with an ``index`` of another
        length than 1. An element outside ``[0, self.shape[dim])`` (a negative
        element does not wrap here) raises ``IndexError``, with one exception that
        PyTorch has: ``RuntimeError`` when ``self`` has two or more axes and ``dim``
        is axis 1 or ``self`` has no elements.
        """
        _check_tensor(index, "index_select(): argument 'index'")
        _common_device(self, index)
        dim = _normalize_dim(dim, self.ndim)
        if index.ndim > 1:
            raise IndexError("index_select(): Index is supposed to be a vector")
        if index.dtype is not int64:
            raise RuntimeError("index_select(): Expected dtype int64 for index")
        index = index.reshape(-1)
        if self.ndim == 0:
            if index.numel() != 1:
                raise RuntimeError("index_select(): Index to scalar can have only 1 value")
            _checked_index(index, 1, 0, IndexError)
            return self.clone()
        # PyTorch runs axis 1 and a tensor with no elements through kernels of their own.
        special = self.ndim > 1 and (dim == 1 or self.numel() == 0)
        index = _checked_index(index, self.shape[dim], dim, RuntimeError if special else IndexError)
        return self[(slice(None),) * dim + (index,)]

    # ---- dyad-index-put ----

    def _setitem_tensors(self, index, value):
        """``self[index] = value`` for a tuple ``index`` in which some item is an index tensor.

        ``value`` is a Python number or a tensor. A number is checked by
        ``_check_number(value, self.dtype, unpack=True)`` and becomes a 0-d tensor
        of the dtype of ``self`` on its device. A tensor loses its leading axes of
        size 1, all of them, as in PyTorch's assignment. The write is then
        ``_index_put(self, index, value, "put")``, which has the rest of the
        contract. Returns ``None``.
        """
        if isinstance(value, Tensor):
            while value.ndim > 0 and value.shape[0] == 1:
                value = value[0]
        else:
            _check_number(value, self.dtype, unpack=True)
            value = tensor(value, dtype=self.dtype, device=self._storage.device)
        _index_put(self, index, value, "put")

    def index_put_(self, indices, values, accumulate=False):
        """Write the tensor ``values`` at the cells that the index tensors ``indices`` select.

        ``indices`` is a tuple or a list of tensors, at least one and at most one
        per axis: the cells are those of ``self[tuple(indices)]``. ``values`` has
        the dtype of ``self`` and broadcasts to the shape of that result. With
        ``accumulate=False`` this is the write of ``self[tuple(indices)] = values``:
        where several index elements name one cell, one of their values stays.
        With ``accumulate=True`` each value is added to its cell, so a cell that
        is named several times takes every one of its values. This is
        ``_index_put`` with the kernel ``"put"`` or ``"put_add"``. Returns ``self``.

        Raises ``TypeError`` when ``indices`` is not a tuple or a list of tensors
        (``_check_tensor_list``), when ``values`` is not a tensor
        (``_check_tensor``), and when ``accumulate`` is not a bool, ``RuntimeError``
        for empty ``indices``, and what ``_index_put`` raises.
        """
        _check_tensor_list(indices, "index_put_(): argument 'indices'")
        _check_tensor(values, "index_put_(): argument 'values'")
        if not isinstance(accumulate, builtins.bool):
            raise TypeError("index_put_(): argument 'accumulate' must be bool")
        if not indices:
            raise RuntimeError("index_put_(): expected at least one index tensor")
        _index_put(self, tuple(indices), values, "put_add" if accumulate else "put")
        return self

    # ---- dyad-scatter ----

    def scatter_(self, dim, index, src):
        """Write ``src`` into ``self`` at the places ``index`` names along ``dim``, in place.

        For three axes and ``dim == 1``: ``self[i][index[i][j][k]][k] = src[i][j][k]``
        for every element of ``index``. ``src`` is a tensor or a Python number.
        Where two elements of ``index`` name one element of ``self``, one of the
        values stays. Returns ``self``. This is
        ``_scatter("put", self, dim, index, src)``, which has the rest of the contract.
        """
        return _scatter("put", self, dim, index, src)

    def scatter_add_(self, dim, index, src):
        """Like ``scatter_`` with a tensor ``src``, but each value is added to its element.

        An element of ``self`` that ``index`` names several times takes every one
        of those values. A ``src`` that is not a tensor raises ``TypeError``.
        Returns ``self``. This is ``_scatter("put_add", self, dim, index, src)``.
        """
        return _scatter("put_add", self, dim, index, src)

    def index_add_(self, dim, index, source):
        """Add the slices of ``source`` to slices of ``self`` along ``dim``, in place.

        For ``dim == 0`` it is ``self[index[i]] += source[i]`` for every ``i``.
        ``index`` is a 1-D int64 tensor with one element per slice of ``source``
        along ``dim``; a 0-d ``index`` is read as one element. ``source`` has the
        dtype of ``self``, and exactly its shape on every other axis: nothing
        broadcasts. A slice of ``self`` that ``index`` names several times takes
        every one of those slices of ``source``. The values are added by one call
        of the device's ``put_add`` kernel, with the positions of
        ``_positions_along`` for the index shaped along ``dim`` and expanded to the
        shape of ``source``. The storage's ``_version`` goes up by 1, and ``self``
        is returned. A 0-d ``self`` takes a 0-d ``source`` and counts as one
        element.

        ``_check_index_add(self, dim, index, source)`` makes PyTorch's checks of
        the arguments and returns ``dim`` in range. After it, raises
        ``RuntimeError`` for a tensor on another device and when
        ``_check_no_internal_overlap(self)`` or
        ``_check_no_overlap(self, index, source)`` refuses. For an element of
        ``index`` outside ``[0, self.shape[dim])`` PyTorch's kernels disagree and
        dyad follows them: ``RuntimeError`` when ``self`` has two or more axes and
        ``dim`` is the first or the last, and ``IndexError`` otherwise. Nothing is
        written when it raises.
        """
        dim = _check_index_add(self, dim, index, source)
        device = _common_device(self, index, source)
        _check_no_internal_overlap(self)
        _check_no_overlap(self, index, source)
        # A 0-d self with its 0-d source is one axis of one element.
        target = self.reshape(1) if self.ndim == 0 else self
        source = source.reshape(1) if source.ndim == 0 else source
        # Shape the index so that it runs along axis dim and broadcasts over the others.
        along = [1] * target.ndim
        along[dim] = index.numel()
        index = index.reshape(along).expand(source.shape)
        ends = target.ndim > 1 and dim in (0, target.ndim - 1)
        positions = _positions_along(
            target, dim, index, "source", RuntimeError if ends else IndexError
        )
        device.put_add(self._storage.buffer, positions._operand(), source._operand())
        self._storage._version += 1
        return self

    # ---- dyad-join-split ----

    def split(self, split_size, dim=0):
        """Consecutive pieces of ``self`` along ``dim``, as a tuple of views.

        With an int ``split_size``, every piece has that size on axis ``dim``
        except the last, which holds what is left. With a list or a tuple of ints,
        piece ``i`` has the size ``split_size[i]``. The pieces are in order, cover
        the axis exactly, and share the storage of ``self``: nothing is copied.
        With an int, an axis of size 0 gives one empty piece. An int, whether
        passed directly or as an entry of a list or tuple, is what ``_is_int``
        accepts.

        Raises ``RuntimeError`` for a 0-d tensor, for an int below 0, for 0 when the
        axis has elements, for a negative size in a list, and for sizes that do not
        sum to the size of the axis, ``IndexError`` for a ``dim`` out of range, and
        ``TypeError`` for a ``split_size`` that is neither an int nor a list or a
        tuple of ints (a bool, a float, a tensor with axes).
        """
        if self.ndim == 0:
            raise RuntimeError("split expects at least a 1-dimensional tensor")
        dim = _normalize_dim(dim, self.ndim)
        length = self.shape[dim]
        if _is_int(split_size):
            size = operator.index(split_size)
            if size < 0 or (size == 0 and length > 0):
                raise RuntimeError(
                    "split_size can only be 0 if dimension size is 0, but got dimension size "
                    f"of {length}"
                )
            sizes = [min(size, length - start) for start in range(0, length, max(size, 1))]
            sizes = sizes or [0]
        elif isinstance(split_size, (list, tuple)):
            sizes = []
            for size in split_size:
                if not _is_int(size):
                    raise TypeError(
                        "split(): argument 'split_size' must be int or tuple of ints, not "
                        f"{type(size).__name__}"
                    )
                sizes.append(operator.index(size))
            if any(size < 0 for size in sizes):
                raise RuntimeError(
                    "split_with_sizes expects split_sizes have only non-negative entries, but "
                    f"got split_sizes={sizes}"
                )
            if sum(sizes) != length:
                raise RuntimeError(
                    f"split_with_sizes expects split_sizes to sum exactly to {length} (input "
                    f"tensor's size at dimension {dim}), but got split_sizes={sizes}"
                )
        else:
            raise TypeError(
                "split(): argument 'split_size' must be int or tuple of ints, not "
                f"{type(split_size).__name__}"
            )
        pieces, start = [], 0
        for size in sizes:
            pieces.append(self[(slice(None),) * dim + (slice(start, start + size),)])
            start += size
        return tuple(pieces)

    def chunk(self, chunks, dim=0):
        """At most ``chunks`` consecutive pieces of ``self`` along ``dim``, as a tuple of views.

        For an axis of ``n`` elements every piece has the size ``ceil(n / chunks)``
        except the last, which holds what is left, so there can be fewer than
        ``chunks`` pieces. An axis of size 0 gives ``chunks`` empty pieces.

        Raises ``TypeError`` for a ``chunks`` that ``_is_int`` refuses,
        ``RuntimeError`` for a 0-d tensor and for ``chunks`` below 1, and
        ``IndexError`` for a ``dim`` out of range.
        """
        if not _is_int(chunks):
            raise TypeError(
                f"chunk(): argument 'chunks' must be int, not {type(chunks).__name__}"
            )
        chunks = operator.index(chunks)
        if self.ndim == 0:
            raise RuntimeError("chunk expects at least a 1-dimensional tensor")
        if chunks <= 0:
            raise RuntimeError(f"chunk expects `chunks` to be greater than 0, got: {chunks}")
        length = self.shape[_normalize_dim(dim, self.ndim)]
        if length == 0:
            return self.split([0] * chunks, dim)
        return self.split(-(-length // chunks), dim)

    def unbind(self, dim=0):
        """The slices of ``self`` along ``dim`` as a tuple of views, each with that axis removed.

        There are ``self.shape[dim]`` of them, in order. Raises ``IndexError`` for a
        0-d tensor and for a ``dim`` out of range.
        """
        if self.ndim == 0:
            raise IndexError("Dimension specified as 0 but tensor has no dimensions")
        dim = _normalize_dim(dim, self.ndim)
        return tuple(self[(slice(None),) * dim + (i,)] for i in range(self.shape[dim]))

    # ---- dyad-devices ----

    @property
    def device(self):
        """The device of the storage."""
        return self._storage.device

    def _to_device(self, target):
        """This tensor on ``target`` (a device name or ``Device``), or ``self`` if already there.

        Copies the elements of ``self`` in logical order into a fresh contiguous storage
        of ``numel()`` cells on the target device, with offset 0 and ``_base`` ``None``.
        Raises ``RuntimeError`` for an unknown device name and ``TypeError`` if the
        target device does not support ``self.dtype``.
        """
        target = _find_device(target)
        if target is self._storage.device:
            return self
        packed = self.contiguous()
        values = packed._storage.tolist()[packed._offset : packed._offset + packed.numel()]
        return Tensor(Storage(target, self.dtype, values=values), self.shape)

    # ---- dyad-forward-pass ----

    def logsumexp(self, dim, keepdim=False):
        """``log(sum(exp(self)))`` over ``dim``, computed so that it cannot overflow.

        ``dim`` is one axis or a tuple of axes and has no default. The result is
        ``top + log(sum(exp(self - top)))``, where ``top`` is the largest element
        along ``dim``: with it taken out, every exponent is at most 0. Where ``top``
        is infinite it is left in (0 is taken out), so that slice gives ``inf`` or
        ``-inf`` and not ``nan``. A tensor with no elements is computed without
        ``top``. A tensor that is not floating point is computed in float32. As in
        PyTorch, ``top`` is added in place to the logarithm of the sum, so an empty
        tuple, which reduces every axis and squeezes none, raises ``RuntimeError``
        without ``keepdim`` unless the tensor is 0-d.
        """
        x = self if self.dtype.is_floating_point else self.to(float32)
        if x.numel() == 0:
            return x.exp().sum(dim, keepdim).log()
        top = x.amax(dim, keepdim=True)
        top = top.masked_fill(top.abs() == math.inf, 0.0)
        total = (x - top).exp().sum(dim, keepdim)
        return total.log().add_(top if keepdim else top.squeeze(dim))


# =====================================================================================
# Module functions, in lesson order.
# =====================================================================================

# ---- dyad-from-nested-lists ----


def _flatten_nested(data):
    """``(shape, flat)`` for a number or for nested lists or tuples.

    ``shape`` is the shape of the nesting and ``flat`` holds the values in row-major
    order. Ragged nesting raises ``ValueError`` when two lists at one depth differ in
    length and ``TypeError`` when a number stands beside a list. A string as the first
    element of a list raises ``ValueError``: PyTorch reads it as one more level of
    nesting.
    """
    if not isinstance(data, (list, tuple)):
        return (), [data]
    inner, flat = None, []
    for position, child in enumerate(data):
        if position == 0 and isinstance(child, str):
            raise ValueError("too many dimensions 'str'")
        shape, values = _flatten_nested(child)
        if inner is None:
            inner = shape
        elif len(shape) != len(inner):
            raise TypeError("ragged nesting: an element is a number where a list is expected")
        elif shape != inner:
            raise ValueError(
                f"ragged nesting: element {position} has shape {shape}, element 0 has {inner}"
            )
        flat.extend(values)
    return (len(data), *(inner or ())), flat


def _scalar_dtype(value):
    """The dtype PyTorch gives a Python scalar: bool, int64, or the default float32.

    A value that is not a bool, an int, or a float raises ``TypeError``.
    """
    if isinstance(value, builtins.bool):
        return bool
    if isinstance(value, int):
        return int64
    if isinstance(value, float):
        return float32
    raise TypeError(f"expected a bool, an int, or a float, but got {type(value).__name__}")


def tensor(data, dtype=None, device=None):
    """A tensor from a number or from nested lists.

    The shape comes from the nesting and the elements are stored in row-major order.
    Without ``dtype``, all bools give bool, bools and ints give int64, and any float
    gives float32. An empty list gives float32. With ``dtype``, every value is cast to
    it. ``device`` is ``None``, a registered name, or a ``Device``. The result owns a
    new storage of exactly its elements, with contiguous strides and offset 0. Ragged
    nesting raises ``ValueError`` or ``TypeError``. When the dtype is int64, an int
    outside the range of int64 raises ``ValueError``, and a float that is a nan, an
    infinity, or outside that range raises ``RuntimeError``.
    """
    shape, flat = _flatten_nested(data)
    if dtype is None:
        dtype = max(map(_scalar_dtype, flat), key=lambda d: d.category, default=float32)
    if dtype is int64 and any(isinstance(v, int) and not -(2**63) <= v < 2**63 for v in flat):
        raise ValueError("Overflow when unpacking long long")
    if dtype is int64 and any(
        isinstance(v, float) and not -(2.0**63) <= v < 2.0**63 for v in flat
    ):
        raise RuntimeError("value cannot be converted to type int64 without overflow")
    return Tensor(Storage(_find_device(device), dtype, values=flat), shape)


# ---- dyad-factories ----


def zeros(*size, dtype=None, device=None):
    """A tensor of zeros with shape ``size``: separate ints or one tuple or list.

    The dtype is float32 unless ``dtype`` is given. ``device`` is ``None``, a
    registered name, or a ``Device``. The result owns a new storage of exactly its
    elements. A newly allocated buffer is already zero, so no kernel runs. A negative
    size raises ``RuntimeError``.
    """
    size = _unpack(size)
    if any(n < 0 for n in size):
        raise RuntimeError("zeros: Dimension size must be non-negative.")
    storage = Storage(_find_device(device), dtype or float32, size=math.prod(size))
    return Tensor(storage, size)


def full(size, fill_value, dtype=None, device=None):
    """A tensor of shape ``size`` with every element equal to ``fill_value``.

    ``size`` is a tuple or a list, and anything else raises ``TypeError``. Without
    ``dtype``, the dtype is that of the Python scalar ``fill_value``: bool, int64, or
    float32. With ``dtype``, the value is cast to it. A value that
    ``_check_number(fill_value, dtype)`` refuses raises as it does there: a nan for
    int64, ``1e40`` for float32. One call of the device's ``fill`` kernel sets the
    elements.
    """
    if not isinstance(size, (tuple, list)):
        raise TypeError("full(): argument 'size' must be tuple of ints")
    out = zeros(size, dtype=dtype or _scalar_dtype(fill_value), device=device)
    _check_number(fill_value, out.dtype)
    out._storage.device.fill(out._operand(), fill_value)
    return out


def ones(*size, dtype=None, device=None):
    """A tensor of ones. ``size``, ``dtype``, and ``device`` are those of ``zeros``.

    The elements are set as ``full`` sets them. A negative size raises ``RuntimeError``.
    """
    return full(_unpack(size), 1, dtype=dtype or float32, device=device)


def arange(start, end=None, step=None, dtype=None, device=None):
    """A 1-d tensor of ``start``, ``start + step``, ... up to but not including ``end``.

    ``arange(end)`` counts from 0, and ``step`` is 1 when it is not given. A ``step``
    without an ``end``, as in ``arange(6, step=2)``, raises ``TypeError``. ``step``
    may be negative. A step of 0 raises ``RuntimeError``, and so does an ``end`` on
    the wrong side of ``start`` for the sign of ``step``.

    There are ``ceil((end - start) / step)`` elements, with the division done
    once in double precision (a Python float), whatever the dtype of the result.

    Without ``dtype``, the dtype is int64 when ``start``, ``end``, and ``step`` are
    all ints and float32 otherwise. With a float ``dtype``, the elements are cast
    to it. With ``dtype=int64``, ``start`` and ``step`` are truncated to ints before
    the elements are computed, after the count is taken from the numbers as given.
    ``dtype=bool`` raises ``NotImplementedError`` with a message, as in PyTorch (a
    kind of ``RuntimeError``).
    """
    if end is None:
        if step is not None:
            raise TypeError("arange() received an invalid combination of arguments: step needs end")
        start, end = 0, start
    if step is None:
        step = 1
    if dtype is bool:
        raise NotImplementedError("\"arange_cpu\" not implemented for 'Bool'")
    if step == 0:
        raise RuntimeError("step must be nonzero")
    if (end - start) * step < 0:
        raise RuntimeError("upper bound and lower bound inconsistent with step sign")
    whole = all(isinstance(value, int) for value in (start, end, step))
    # PyTorch counts in double precision, which is a Python float. The count of an
    # integer range is done in integers, so that it is exact for any size.
    count = -((start - end) // step) if whole else math.ceil((end - start) / step)
    if dtype is None:
        dtype = int64 if whole else float32
    if dtype is int64:
        start, step = int(start), int(step)
    return tensor([start + i * step for i in range(count)], dtype=dtype, device=device)


# ---- dyad-expand-broadcast ----


def broadcast_shapes(*shapes):
    """The shape that all ``shapes`` broadcast to, as a tuple.

    Each shape is a tuple or a list of sizes, or one int, which stands for a shape
    with one axis. Shapes align from the right. On each axis the sizes must agree,
    except that a size of 1 (or a missing axis) stretches to match. No shapes give
    ``()``. Raises ``RuntimeError`` when two sizes on one axis differ and neither
    is 1. Sizes are 0 or more: the result for a negative size is not part of
    the contract.
    """
    shapes = [(shape,) if isinstance(shape, int) else tuple(shape) for shape in shapes]
    result = []
    for shape in shapes:
        ndim = max(len(result), len(shape))
        ours = [1] * (ndim - len(result)) + result
        theirs = [1] * (ndim - len(shape)) + list(shape)
        for i in range(ndim - 1, -1, -1):
            a, b = ours[i], theirs[i]
            if a == 1 and b < 0:
                raise ValueError("Attempting to broadcast a dimension with negative length!")
            if a != b and a != 1 and b != 1:
                raise RuntimeError(
                    f"The size of tensor a ({a}) must match the size of tensor b ({b}) at "
                    f"non-singleton dimension {i}"
                )
        result = [b if a == 1 else a for a, b in zip(ours, theirs)]
    return tuple(result)


def broadcast_to(input, size):
    """``input.expand(size)``. ``size`` is a tuple or a list: anything else raises ``TypeError``."""
    if not isinstance(size, (tuple, list)):
        raise TypeError(
            f"broadcast_to(): argument 'size' must be tuple of ints, not {type(size).__name__}"
        )
    return input.expand(size)


def broadcast_tensors(*tensors):
    """A tuple with one view per tensor, each expanded to the shape they all broadcast to.

    Raises ``RuntimeError`` when the shapes do not broadcast.
    """
    shape = broadcast_shapes(*[t.shape for t in tensors])
    return tuple(t.expand(shape) for t in tensors)


# ---- dyad-view-reshape ----


def _infer_size(shape, numel):
    """``shape`` as a tuple, with its one ``-1`` replaced so that it holds ``numel`` elements.

    Raises ``RuntimeError`` for two ``-1`` entries, for a size below ``-1``, for a
    ``-1`` that no whole size satisfies, for a ``-1`` beside sizes that multiply to
    0, and for a shape without ``-1`` whose sizes do not multiply to ``numel``.
    """
    shape = list(shape)
    known, unknown = 1, None
    for i, n in enumerate(shape):
        if n == -1:
            if unknown is not None:
                raise RuntimeError("only one dimension can be inferred")
            unknown = i
        elif n < 0:
            raise RuntimeError(f"invalid shape dimension {n} at index {i} of shape {shape}")
        else:
            known *= n
    if unknown is None:
        if known == numel:
            return tuple(shape)
    elif known == 0:
        raise RuntimeError(
            f"cannot reshape tensor of 0 elements into shape {shape} because the unspecified "
            "dimension size -1 can be any value and is ambiguous"
        )
    elif numel % known == 0:
        shape[unknown] = numel // known
        return tuple(shape)
    raise RuntimeError(f"shape '{shape}' is invalid for input of size {numel}")


def _view_strides(old_shape, old_strides, new_shape):
    """Strides that show the same elements under ``new_shape``, or ``None`` when a copy is needed.

    The two shapes hold the same number of elements. With the returned strides and
    the old offset, the row-major order of ``new_shape`` visits the cells that the
    row-major order of the old record visits, in the same order. The answer is the
    one PyTorch's ``computeStride`` gives, also for axes of size 1 and for a tensor
    with no elements.
    """
    # Walking from the last axis, the old axes fall into chunks. Inside a chunk each
    # stride equals the size times the stride of the axis to its right, so the chunk
    # is one evenly spaced run of elements in storage. New axes are then cut from that
    # run, also from the right. A chunk must be used up by new axes exactly: a new
    # axis can split a chunk but cannot span two.
    if math.prod(old_shape) == 0:
        same = tuple(old_shape) == tuple(new_shape)
        return tuple(old_strides) if same else _contiguous_strides(new_shape)
    if not old_shape:
        return (1,) * len(new_shape)  # a 0-d tensor viewed with axes of size 1
    new_strides = [0] * len(new_shape)
    v = len(new_shape) - 1  # the next new axis to place
    base = old_strides[-1]  # the spacing of the current chunk
    chunk_numel = view_numel = 1  # elements in the chunk, and covered by new axes so far
    for d in range(len(old_shape) - 1, -1, -1):
        chunk_numel *= old_shape[d]
        chunk_ends = d == 0 or (old_shape[d - 1] != 1 and old_strides[d - 1] != chunk_numel * base)
        if chunk_ends:
            while v >= 0 and (view_numel < chunk_numel or new_shape[v] == 1):
                new_strides[v] = view_numel * base
                view_numel *= new_shape[v]
                v -= 1
            if view_numel != chunk_numel:
                return None
            if d > 0:
                base = old_strides[d - 1]
                chunk_numel = view_numel = 1
    return tuple(new_strides) if v == -1 else None


# ---- dyad-dtypes ----


def _promote(a, b):
    """The wider of two dtypes: the higher category, then the larger item size."""
    return max(a, b, key=lambda d: (d.category, d.itemsize))


def result_type(*operands):
    """The dtype an operation on tensors and Python scalars computes in, by PyTorch's rule.

    Operands fall into three groups: tensors with at least one axis, 0-d tensors, and
    Python scalars. Each group is promoted on its own. A later group changes the
    result only when its category is higher (bool, then integer, then float): a float
    scalar turns an int64 tensor into float32, and it leaves a float32 tensor alone.
    There is at least one operand. A scalar that is not a bool, an int, or a float
    raises ``TypeError``.
    """
    groups = [None, None, None]
    for operand in operands:
        if isinstance(operand, Tensor):
            group, dtype = (0 if operand.ndim > 0 else 1), operand.dtype
        else:
            group, dtype = 2, _scalar_dtype(operand)
        groups[group] = dtype if groups[group] is None else _promote(groups[group], dtype)
    result = None
    for dtype in groups:
        if dtype is None:
            continue
        if result is None or dtype.category > result.category:
            result = dtype
    return result


# ---- dyad-elementwise (given) ----


def _common_device(*tensors):
    """The one device that all ``tensors`` live on.

    Raises ``RuntimeError`` when two tensors live on different devices, as in PyTorch.
    """
    device = tensors[0]._storage.device
    for t in tensors[1:]:
        if t._storage.device is not device:
            raise RuntimeError(
                "Expected all tensors to be on the same device, but found at least two "
                f"devices, {device.name} and {t._storage.device.name}!"
            )
    return device


def _is_bool(operand):
    """Whether an operand of an operator is a bool tensor or a Python bool."""
    return (
        operand.dtype is bool if isinstance(operand, Tensor) else isinstance(operand, builtins.bool)
    )


# ---- dyad-elementwise ----


def _unary_op(op, t, floating=False):
    """The result of the unary kernel operation ``op`` on the tensor ``t``.

    A new contiguous tensor with the shape, dtype, and device of ``t``, filled by one
    call of the device's ``unary`` kernel. With ``floating``, a ``t`` that is not
    floating point is cast to float32 first, and the result is float32.
    """
    if floating and not t.dtype.is_floating_point:
        t = t.to(float32)
    device = t._storage.device
    out = zeros(t.shape, dtype=t.dtype, device=device)
    device.unary(op, out._operand(), t._operand())
    return out


def _binary_op(op, a, b):
    """The result of the binary kernel operation ``op`` on ``a`` and ``b``.

    ``a`` and ``b`` are tensors or Python bools, ints, or floats, and at least one is
    a tensor. An operand of any other type makes the function return
    ``NotImplemented``. Both operands are cast to ``result_type(a, b)`` and broadcast
    to one shape. The result is a new contiguous tensor of that shape and dtype on
    the device of the operands, filled by one call of the device's ``binary`` kernel.

    ``div`` computes in float32 when the result type is not floating point. ``add``
    with the result type bool runs the kernel operation ``logical_or``. ``sub`` with
    a bool operand raises ``NotImplementedError`` with a message, and so does
    ``pow`` when the result type is bool and the exponent is a tensor: that is
    PyTorch's error, a kind of ``RuntimeError``. Shapes that do not broadcast and
    tensors on two devices raise ``RuntimeError``.

    An ``op`` in ``_COMPARISONS`` and an ``op`` in ``_LOGICAL`` each have a dtype
    rule of their own, tested right after the result type is known. They belong to
    lesson dyad-comparisons: each is one line of this function,
    ``raise NotImplementedError``, until that lesson replaces it.
    """
    if not all(isinstance(x, (Tensor, int, float)) for x in (a, b)):
        return NotImplemented
    dtype = out_dtype = result_type(a, b)
    if op in _COMPARISONS:
        out_dtype = bool  # dyad-comparisons
    if op in _LOGICAL:
        dtype = out_dtype = bool  # dyad-comparisons
    elif op == "div" and not dtype.is_floating_point:
        dtype = out_dtype = float32  # true division of integers gives the default float
    elif op == "sub" and any(_is_bool(x) for x in (a, b)):
        raise NotImplementedError(
            "Subtraction, the `-` operator, with a bool tensor is not supported. If you are "
            "trying to invert a mask, use the `~` or `logical_not()` operator instead."
        )
    elif op == "pow" and dtype is bool and isinstance(b, Tensor):
        raise NotImplementedError(
            "pow is not implemented for a bool base with a bool tensor exponent"
        )
    elif op == "add" and dtype is bool:
        op = "logical_or"  # bool + bool stays bool
    device = _common_device(*[x for x in (a, b) if isinstance(x, Tensor)])
    a, b = (
        x.to(dtype) if isinstance(x, Tensor) else tensor(x, dtype=dtype, device=device)
        for x in (a, b)
    )
    a, b = broadcast_tensors(a, b)
    out = zeros(a.shape, dtype=out_dtype, device=device)
    device.binary(op, out._operand(), a._operand(), b._operand())
    return out


# ---- dyad-elementwise (given) ----


def maximum(input, other):
    if not isinstance(other, Tensor):
        raise TypeError("maximum(): argument 'other' must be Tensor")
    return _binary_op("maximum", input, other)


def minimum(input, other):
    if not isinstance(other, Tensor):
        raise TypeError("minimum(): argument 'other' must be Tensor")
    return _binary_op("minimum", input, other)


# ---- dyad-comparisons ----


def _mask_op(op, a, b):
    """``&``, ``|``, ``^``, and ``~``: logical on bools and bitwise on integers.

    ``op`` is ``logical_and``, ``logical_or``, ``logical_xor``, or ``logical_not``,
    and ``logical_not`` uses only ``a``. Each operand is a tensor or a Python bool,
    int, or float, and at least one is a tensor. An operand of any other type makes
    the function return ``NotImplemented``. When ``result_type`` of the operands is
    bool, the result is that of the logical operation: a new bool tensor. When it
    is int64, the kernel operation is ``_BITWISE[op]`` and the result is a new int64
    tensor: ``b & 1`` for a bool tensor ``b`` is int64, as in PyTorch. When it is
    floating point, ``~`` raises ``TypeError`` and the other three raise
    ``NotImplementedError`` with a message, which is what PyTorch raises.
    """
    operands = (a,) if op == "logical_not" else (a, b)
    if not all(isinstance(x, (Tensor, int, float)) for x in operands):
        return NotImplemented
    dtype = result_type(*operands)
    if dtype.is_floating_point:
        if op == "logical_not":
            raise TypeError(
                "~ (operator.invert) is only implemented on integer and Boolean-type tensors"
            )
        raise NotImplementedError(f"{_BITWISE[op]} is not implemented for {dtype.name}")
    if dtype is int64:
        op = _BITWISE[op]
    return _unary_op(op, a) if len(operands) == 1 else _binary_op(op, a, b)


# ---- dyad-masks ----


def where(condition, input, other):
    """Elements of ``input`` where ``condition`` is true and of ``other`` elsewhere.

    ``condition`` is a bool tensor: another dtype raises ``RuntimeError``. ``input``
    and ``other`` are tensors or Python scalars. The three are broadcast to one shape.
    The result is a new contiguous tensor of that shape with the dtype
    ``result_type(input, other)``, on the device of the tensors, filled by one call
    of the device's ``where`` kernel. A scalar that ``_check_number`` refuses for the
    result dtype raises as it does there (``1e40`` beside a float32 tensor).
    """
    if condition.dtype is not bool:
        raise RuntimeError(
            "where expected condition to be a boolean tensor, but got a tensor with dtype "
            f"{condition.dtype.name}"
        )
    dtype = result_type(input, other)
    for x in (input, other):
        if not isinstance(x, Tensor):
            _check_number(x, dtype)
    device = _common_device(condition, *[x for x in (input, other) if isinstance(x, Tensor)])
    input, other = (
        x.to(dtype) if isinstance(x, Tensor) else tensor(x, dtype=dtype, device=device)
        for x in (input, other)
    )
    condition, input, other = broadcast_tensors(condition, input, other)
    out = zeros(condition.shape, dtype=dtype, device=device)
    device.where(out._operand(), condition._operand(), input._operand(), other._operand())
    return out


# ---- dyad-overlap ----


def _is_non_overlapping_and_dense(t):
    """Whether ``t`` is non-overlapping and dense, by PyTorch's test: ``True`` or ``False``.

    True when the elements of ``t`` are the ``numel()`` cells from its offset on, each
    cell under exactly one element. The answer comes from the shape and the strides
    alone, and axes of size 1 play no part in it. A tensor with no elements is dense
    whatever its strides are. No cell is visited.
    """
    if 0 in t.shape:
        return True
    expected = 1
    for stride, size in sorted((s, n) for n, s in zip(t.shape, t._strides) if n >= 2):
        if stride != expected:
            return False
        expected *= size
    return True


def _check_no_internal_overlap(t):
    """Raise ``RuntimeError`` when ``t`` is known to hold one cell under two elements.

    PyTorch knows it in one case: the tensor has elements, and an axis of size 2 or
    more has stride 0. Every other tensor passes and the function returns ``None``,
    also a tensor whose elements do share cells in some other way (overlapping
    windows). No cell is visited.
    """
    if 0 not in t.shape and any(s == 0 and n > 1 for n, s in zip(t.shape, t._strides)):
        raise RuntimeError(
            "unsupported operation: more than one element of the written-to tensor refers to a "
            "single memory location. Please clone() the tensor before performing the operation."
        )


def _check_no_partial_overlap(dst, src):
    """Raise ``RuntimeError`` when the input ``src`` partly overlaps the output ``dst``.

    This is PyTorch's decision. The function returns ``None`` when the two are over
    different storages, when either has no elements, and when either is not
    non-overlapping and dense. Otherwise each covers the block of ``numel()`` cells
    from its offset on. Two equal blocks pass when the strides tuples are equal and
    raise when they differ. Two different blocks raise when they share a cell. No
    cell is visited.
    """
    if dst is src or dst._storage is not src._storage or dst.numel() == 0 or src.numel() == 0:
        return
    if not (_is_non_overlapping_and_dense(dst) and _is_non_overlapping_and_dense(src)):
        return
    dst_end, src_end = dst._offset + dst.numel(), src._offset + src.numel()
    if dst._offset == src._offset and dst_end == src_end:
        partial = dst._strides != src._strides
    else:
        partial = dst._offset < src_end and src._offset < dst_end
    if partial:
        raise RuntimeError(
            "unsupported operation: some elements of the input tensor and the written-to tensor "
            "refer to a single memory location. Please clone() the tensor before performing the "
            "operation."
        )


# ---- dyad-inplace ----


def _inplace_op(op, t, other):
    """``t = op(t, other)`` computed in the cells of ``t``. Returns ``t`` itself.

    ``op`` is ``add``, ``sub``, ``mul``, or ``div``. ``other`` is a tensor or a Python
    bool, int, or float, and any other type raises ``TypeError``, as in
    ``result_type``. ``other`` is cast to the dtype of ``t`` and broadcast to its
    shape. One call of the device's ``binary`` kernel then writes the result, with
    the record of ``t`` as the destination and as the left operand, and the
    storage's ``_version`` goes up by 1. ``add`` on a bool ``t`` runs the kernel
    operation ``logical_or``.

    One case cannot be computed in the cells of ``t``: a result type that is allowed
    and is not the dtype of ``t`` (float64, for a float32 ``t``). PyTorch computes in
    the result type and casts the result. Here that is the out-of-place result of
    ``_binary_op(op, t, other)``, moved into ``t`` by one call of the ``copy`` kernel.

    Raises, with nothing written and the version unchanged: ``NotImplementedError``
    with a message when ``op`` is ``sub`` and an operand is bool, which is tested
    first and is PyTorch's error (a kind of ``RuntimeError``), and ``RuntimeError``
    when the result type has a higher category than the dtype of ``t`` (the result
    type is ``result_type(t, other)``, or float32 for ``div`` when that is not
    floating point), when the broadcast shape of the two is not the shape of ``t``,
    when the tensors are on two devices, and when ``_check_no_internal_overlap(t)``
    or ``_check_no_partial_overlap(t, other)`` refuses.
    """
    dtype = result_type(t, other)
    if op == "sub" and (t.dtype is bool or result_type(other) is bool):
        raise NotImplementedError(
            "Subtraction, the `-` operator, with a bool tensor is not supported. If you are "
            "trying to invert a mask, use the `~` or `logical_not()` operator instead."
        )
    if op == "div" and not dtype.is_floating_point:
        dtype = float32
    if dtype.category > t.dtype.category:
        raise RuntimeError(
            f"result type {dtype.name} can't be cast to the desired output type {t.dtype.name}"
        )
    if t.dtype is bool and op == "add":
        op = "logical_or"
    if isinstance(other, Tensor):
        device = _common_device(t, other)
        if broadcast_shapes(t.shape, other.shape) != t.shape:
            raise RuntimeError(
                f"output with shape {list(t.shape)} doesn't match the broadcast shape "
                f"{list(broadcast_shapes(t.shape, other.shape))}"
            )
        _check_no_partial_overlap(t, other)
    else:
        device = t._storage.device
        other = tensor(other, dtype=t.dtype, device=device)
    _check_no_internal_overlap(t)
    if dtype is t.dtype:
        other = other.to(dtype).expand(t.shape)
        device.binary(op, t._operand(), t._operand(), other._operand())
    else:
        device.copy(t._operand(), _binary_op(op, t, other)._operand())
    t._storage._version += 1
    return t


def _copy_to(dst, src):
    """Write the tensor ``src`` into the view ``dst``: what ``x[index] = src`` does.

    PyTorch's assignment is more lenient than ``copy_``, in three steps. When the two
    shapes are equal it is ``dst.copy_(src)``. Otherwise a 0-d ``src`` fills:
    ``dst.fill_(src)``. Otherwise the leading axes of size 1 are dropped from
    ``src``, the rest is expanded to the shape of ``dst``, and that view is what
    ``dst.copy_`` gets, so the overlap check sees the expanded tensor. Errors are
    those of ``expand``, ``copy_``, and ``fill_``.
    """
    if src.shape == dst.shape:
        return dst.copy_(src)
    if src.ndim == 0:
        return dst.fill_(src)
    while src.ndim > 0 and src.shape[0] == 1:
        src = src[0]
    return dst.copy_(src.expand(dst.shape))


# ---- dyad-reductions ----


def _reduction_dims(dim, ndim):
    """The axes that a reduction over ``dim`` folds, as a sorted tuple of ints in ``[0, ndim)``.

    ``dim`` is an int, a tuple or a list of ints, ``None``, or ``_NO_DIM``. ``None``,
    ``_NO_DIM``, and an empty tuple or list give every axis. A negative entry counts
    from the end. Raises ``IndexError`` for an entry out of range and
    ``RuntimeError`` for an axis named twice. With ``ndim`` 0 the entries 0 and -1
    are in range and the result is ``()``. An entry is an int by the rule of
    ``_unpack``: a float raises ``TypeError``, and a one-element integer tensor
    counts as an int.
    """
    if dim is None or dim is _NO_DIM:
        return tuple(range(ndim))
    dims = [_normalize_dim(d, ndim) for d in _unpack((dim,))]
    if not dims:
        return tuple(range(ndim))
    for d in dims:
        if dims.count(d) > 1:
            raise RuntimeError(f"dim {d} appears multiple times in the list of dims")
    return tuple(sorted(dims)) if ndim else ()


def _reduce(op, t, dim, keepdim, initial=None):
    """The reduction of ``t`` over ``dim`` by the kernel operation ``op``, as a new tensor.

    ``dim`` is what ``_reduction_dims`` takes. The result has the dtype and device of
    ``t`` and its shape without the reduced axes, or with each of them at size 1 when
    ``keepdim`` is true. It is contiguous and owns its storage. Each element is
    ``initial`` folded by ``op`` with every element of ``t`` whose index agrees with
    it on the axes that are not reduced. One call of the device's ``reduce`` kernel
    does all the folding.

    With ``initial=None`` (max and min) there is no start value: each element is the
    fold of its elements of ``t`` alone. A reduced axis of size 0 then raises
    ``IndexError``, or ``RuntimeError`` when ``dim`` is ``None`` or an empty tuple
    or list.

    ``keepdim=_NO_DIM`` stands for ``False``. Any other ``keepdim``, ``False``
    included, raises ``TypeError`` with ``dim=_NO_DIM``: PyTorch's ``sum``,
    ``prod``, and ``mean`` take ``keepdim`` only together with ``dim``.
    """
    if keepdim is _NO_DIM:
        keepdim = False
    elif dim is _NO_DIM:
        raise TypeError("keepdim needs dim: pass dim=None to reduce every axis")
    dims = _reduction_dims(dim, t.ndim)
    device = t._storage.device
    if initial is None:
        if any(t.shape[d] == 0 for d in dims):
            if dim is None or (isinstance(dim, (tuple, list)) and not dim):
                raise RuntimeError(
                    "Expected reduction dim to be specified for input.numel() == 0. "
                    "Specify the reduction dim with the 'dim' argument."
                )
            raise IndexError("Expected reduction dim to have non-zero size.")
        first = slice(0, 1) if keepdim else 0
        out = t[tuple(first if d in dims else slice(None) for d in range(t.ndim))].clone()
    else:
        shape = [1 if d in dims else n for d, n in enumerate(t.shape) if keepdim or d not in dims]
        out = full(shape, initial, dtype=t.dtype, device=device)
    dst = out
    if not keepdim:
        for d in dims:
            dst = dst.unsqueeze(d)
    device.reduce(op, dst.expand(t.shape)._operand(), t._operand())
    return out


# ---- dyad-argmax (given) ----

MaxResult = namedtuple("max", ["values", "indices"])
MinResult = namedtuple("min", ["values", "indices"])

# ---- dyad-argmax ----


def _check_arg_reduce(name, t, dim):
    """The argument checks that ``argmax`` and ``argmin`` share. ``name`` is the method's name.

    Raises ``TypeError`` when ``dim`` is neither ``None`` nor an int as ``_is_int``
    reads it, and ``NotImplementedError`` with a message that starts with ``name``
    when ``t`` is a bool tensor, which is what PyTorch raises. ``max(dim)`` and
    ``min(dim)`` accept a bool tensor and do not call this.
    """
    if dim is not None and not _is_int(dim):
        raise TypeError(f"{name}(): argument 'dim' must be int, not {type(dim).__name__}")
    if t.dtype is bool:
        raise NotImplementedError(f"{name}(): does not support bool input")


def _arg_reduce(op, t, dim, keepdim):
    """Where the largest (``op`` ``"maximum"``) or smallest (``"minimum"``) element is along ``dim``.

    Returns a new contiguous int64 tensor on the device of ``t``. With an int
    ``dim`` it has the shape of ``t`` without that axis, or with the axis at size 1
    when ``keepdim`` is true, and each element is an index along ``dim``. With
    ``dim=None`` the index counts the elements of ``t`` in row-major order: the
    result is 0-d, or has ``t.ndim`` axes of size 1 when ``keepdim`` is true. Among
    equal extremes the first index wins. A nan is the extreme of its elements for
    both operations, and the first nan wins. A 0-d ``t`` gives 0, for a ``dim`` of
    ``None``, 0, or -1.

    Raises ``IndexError`` for a ``dim`` out of range, for an axis ``dim`` of size 0,
    and for ``dim=None`` when ``t`` has no elements. No element is read on the host.
    The nans are found with ``Tensor.isnan``.
    """
    if dim is None:
        if t.numel() == 0:
            raise IndexError("Expected reduction dim to be specified for input.numel() == 0.")
        flat = _arg_reduce(op, t.reshape(-1), 0, False)
        return Tensor(flat._storage, (1,) * t.ndim) if keepdim else flat
    if t.ndim == 0:
        _normalize_dim(dim, 0)
        return zeros((), dtype=int64, device=t._storage.device)
    dim = _normalize_dim(dim, t.ndim)
    length = t.shape[dim]
    if length == 0:
        raise IndexError("Expected reduction dim to have non-zero size.")
    best = t.amax(dim, True) if op == "maximum" else t.amin(dim, True)
    hits = t == best
    if t.dtype.is_floating_point:
        hits = hits.logical_or(t.isnan())
    along = [1] * t.ndim
    along[dim] = length
    steps = arange(length, device=t._storage.device).view(along)
    return where(hits, steps, length).amin(dim, keepdim)


# ---- dyad-matmul (given) ----


def _check_tensor(value, name):
    """Raise ``TypeError`` unless ``value`` is a tensor. ``name`` says which argument it is."""
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be Tensor, not {type(value).__name__}")


# ---- dyad-matmul ----


def matmul(input, other):
    """The matrix product of two tensors, with PyTorch's cases.

    The last two axes of each operand are a matrix, ``(n, m)`` and ``(m, p)``, and
    the axes before them are batch axes, which broadcast. A 1-D ``input`` stands for
    one row ``(1, m)`` and a 1-D ``other`` for one column ``(m, 1)``. The result has
    the broadcast batch shape followed by ``n`` and ``p``, without the axis that was
    added for a 1-D operand. It is a new contiguous tensor that owns its storage,
    with the dtype of the operands, on their device.

    Raises ``TypeError`` for an operand that is not a tensor (``_check_tensor``),
    ``RuntimeError`` for a 0-d operand, for operands of two dtypes, for inner sizes that differ, for batch
    shapes that do not broadcast, and for operands on two devices, and
    ``NotImplementedError`` with a message for bool operands, which is what PyTorch
    raises. One call of the device's ``matmul`` kernel does the arithmetic, and no
    element is read on the host.
    """
    _check_tensor(input, "matmul(): argument 'input'")
    _check_tensor(other, "matmul(): argument 'other'")
    device = _common_device(input, other)
    if input.ndim == 0 or other.ndim == 0:
        raise RuntimeError(
            "both arguments to matmul need to be at least 1D, but they are "
            f"{input.ndim}D and {other.ndim}D"
        )
    if input.dtype is not other.dtype:
        raise RuntimeError(
            f"matmul: expected both tensors to have the same dtype, but got {input.dtype.name} "
            f"and {other.dtype.name}"
        )
    if input.dtype is bool:
        raise NotImplementedError("matmul is not implemented for bool tensors")
    a = input.unsqueeze(0) if input.ndim == 1 else input
    b = other.unsqueeze(-1) if other.ndim == 1 else other
    (n, m), (m2, p) = a.shape[-2:], b.shape[-2:]
    if m != m2:
        raise RuntimeError(f"mat1 and mat2 shapes cannot be multiplied ({n}x{m} and {m2}x{p})")
    batch = broadcast_shapes(a.shape[:-2], b.shape[:-2])
    count = math.prod(batch)
    a = a.expand(*batch, n, m).reshape(count, n, m)
    b = b.expand(*batch, m, p).reshape(count, m, p)
    # The result is allocated with its final shape (no axis for a 1-D operand) and the
    # kernel writes through a 3-D view of it.
    shape = batch + ((n,) if input.ndim > 1 else ()) + ((p,) if other.ndim > 1 else ())
    out = zeros(shape, dtype=input.dtype, device=device)
    device.matmul(out.view(count, n, p)._operand(), a._operand(), b._operand())
    return out


# ---- dyad-index-tensors ----


def _checked_index(index, size, dim, error, wrap=False):
    """Check the tensor ``index`` against an axis of ``size`` elements and return it in range.

    Returns an int64 tensor of the shape of ``index`` with every element in
    ``[0, size)``. With ``wrap`` an element ``i`` in ``[-size, 0)`` stands for
    ``i + size``, as in ``x[index]``. Without it a negative element is out of
    range, as in ``gather``. An ``index`` with no elements passes for any ``size``.

    Raises ``error(message)``, where ``error`` is an exception class, when the dtype
    of ``index`` is not int64 and when an element is out of range. ``dim`` is the
    number of the axis, for the message. At most two elements are read on the host.
    """
    if index.dtype is not int64:
        raise error("an index tensor must have dtype int64")
    if index.numel() == 0:
        return index
    low, high = index.amin().item(), index.amax().item()
    lowest = -size if wrap else 0
    if low < lowest or high >= size:
        bad = low if low < lowest else high
        raise error(f"index {bad} is out of bounds for dimension {dim} with size {size}")
    return where(index < 0, index + size, index) if low < 0 else index


def _axis_positions(size, stride, axis, ndim, device):
    """What an axis taken whole adds to a storage position, as an int64 tensor on ``device``.

    The values are ``0, stride, ..., (size - 1) * stride``. The shape has ``ndim``
    axes: ``size`` at ``axis`` and 1 everywhere else, so that the tensor broadcasts
    along that axis of a result with ``ndim`` axes.
    """
    shape = [1] * ndim
    shape[axis] = size
    return (arange(size, device=device) * stride).view(shape)


def _split_index(t, index):
    """Do the basic part of the index tuple ``index`` and line the tensor part up with it.

    Returns ``(source, indices)``. ``source`` is the view ``t[basic]``, where
    ``basic`` is ``index`` with ``:`` in place of each int64 index tensor. A 0-d
    int64 tensor is an integer. ``indices`` has one entry per axis of ``source``:
    the index tensor for that axis, as ``_checked_index`` returns it with
    ``wrap=True``, or ``None`` for an axis taken whole.

    An index in which ``_is_mask_or_list`` finds a bool mask, a Python bool, a
    list, or a tuple belongs to lesson dyad-index-masks. That is tested first and
    is one line of this function, ``raise NotImplementedError``, until that lesson
    replaces it.

    Raises ``IndexError`` for an index tensor that is neither int64 nor bool and
    for an element out of range, and ``RuntimeError`` for an index tensor on
    another device than ``t``. Errors of ``t[basic]`` are raised as they are.
    """
    if any(_is_mask_or_list(item) for item in index):
        t, index = _expand_masks(t, index)  # dyad-index-masks
    basic, tensors = [], []  # tensors[i]: the index tensor that item i of basic stands for
    for item in index:
        if isinstance(item, Tensor) and item.ndim == 0 and item.dtype is int64:
            item = item.item()  # PyTorch treats a 0-d index tensor as an integer
        if isinstance(item, Tensor):
            if item.dtype is not int64:
                raise IndexError("tensors used as indices must be long, int, byte or bool tensors")
            _common_device(t, item)
            basic.append(slice(None))
            tensors.append(item)
        else:
            basic.append(item)
            tensors.append(None)
    source = t[tuple(basic)]
    # Find the axis of the view that each ":" placeholder became.
    specified = sum(1 for item in basic if item is not None and item is not Ellipsis)
    indices = [None] * source.ndim
    axis, expanded = 0, False
    for item, ix in zip(basic, tensors):
        if item is Ellipsis:
            axis += 0 if expanded else t.ndim - specified
            expanded = True
        elif item is None or isinstance(item, slice):
            if ix is not None:
                indices[axis] = _checked_index(ix, source.shape[axis], axis, IndexError, wrap=True)
            axis += 1
        # An integer consumed an axis of t and left none in the view.
    return source, indices


def _index_positions(source, indices):
    """The storage positions of the elements that index tensors select, shaped like the result.

    ``source`` and ``indices`` are what ``_split_index`` returns. Returns an int64
    tensor on the device of ``source``. The index tensors broadcast to one shape.
    In the result that shape stands where the indexed axes of ``source`` were when
    those axes are adjacent, and comes first when an axis taken whole lies between
    two of them. The axes taken whole keep their order. Each element is the
    position, in the storage of ``source``, of the element of ``source`` that the
    result has at that index. With no index tensor among the entries the result
    has the shape of ``source``.

    Raises ``IndexError`` when the index tensors do not broadcast to one shape.
    """
    device = source._storage.device
    indexed = [d for d, ix in enumerate(indices) if ix is not None]
    try:
        index_shape = broadcast_shapes(*[indices[d].shape for d in indexed])
    except RuntimeError:
        shapes = ", ".join(str(list(indices[d].shape)) for d in indexed)
        raise IndexError(
            f"shape mismatch: indexing tensors could not be broadcast together with shapes {shapes}"
        ) from None
    adjacent = not indexed or indexed[-1] - indexed[0] + 1 == len(indexed)
    lead = indexed[0] if indexed and adjacent else 0  # the result axis where the index axes start
    whole = [d for d in range(source.ndim) if indices[d] is None]
    before, after = whole[:lead], whole[lead:]
    ndim = len(whole) + len(index_shape)
    positions = tensor(source._offset, dtype=int64, device=device)
    for d in indexed:
        term = indices[d] * source._strides[d]
        positions = positions + term.view(term.shape + (1,) * len(after))
    for axis, d in enumerate(before):
        positions = positions + _axis_positions(
            source.shape[d], source._strides[d], axis, ndim, device
        )
    for axis, d in enumerate(after, start=lead + len(index_shape)):
        positions = positions + _axis_positions(
            source.shape[d], source._strides[d], axis, ndim, device
        )
    return positions


# ---- dyad-index-tensors (given) ----


def _is_mask_or_list(item):
    """Whether an index item is one that lesson dyad-index-masks turns into index tensors.

    True for a list, a tuple, a Python bool, and a tensor of dtype bool.
    """
    return isinstance(item, (list, tuple, builtins.bool)) or (
        isinstance(item, Tensor) and item.dtype is bool
    )


# ---- dyad-index-masks ----


def _list_index(item, device):
    """The index tensor that a list or a tuple inside an index stands for, on ``device``.

    A sequence that holds bools and nothing else, at any depth, is a bool mask.
    Every other sequence is an int64 tensor: a float is truncated toward zero and a
    bool beside a number counts as 0 or 1, as in PyTorch. An empty sequence is an
    int64 tensor with no elements. Errors are those of ``tensor``: ragged nesting,
    and ``RuntimeError`` for a nan or an infinity.
    """
    values = tensor(item, device=device)
    if values.dtype is bool:
        return values
    return tensor(item, dtype=int64, device=device)


def _expand_masks(t, index):
    """Rewrite an index so that int64 tensors are the only index tensors left in it.

    Returns ``(view, items)``: a view of ``t`` and a tuple of index items that
    select from it what ``index`` selects from ``t``.

    - A list or a tuple is replaced by ``_list_index`` of it. When that is a mask,
      the next rule applies to it.
    - A bool mask with k axes covers k axes of ``t``, starting at the axis that an
      integer in its place would index. It is replaced by k int64 index tensors,
      one per axis it covers: the k columns of ``mask.nonzero()``.
    - A 0-d mask, or a Python bool, covers no axis. ``t`` gets a new axis of size 1
      at the place where the mask would start, and the mask counts as a mask of
      shape ``(1,)`` over that axis: ``x[True]`` has the elements of ``x[None]``
      and ``x[False]`` has none.
    - Every other item stays as it is.

    Raises ``IndexError`` when a size of a mask differs from the size of the axis
    it covers and when a mask covers more axes than ``t`` has left, and
    ``RuntimeError`` for a mask on another device than ``t``.
    """
    device = t._storage.device
    items = []
    for item in index:
        if isinstance(item, (list, tuple)):
            item = _list_index(item, device)
        elif isinstance(item, builtins.bool):
            item = tensor(item, device=device)
        items.append(item)

    def is_mask(item):
        return isinstance(item, Tensor) and item.dtype is bool

    def covered(item):  # the number of axes of t that an item indexes
        if item is None or item is Ellipsis:
            return 0
        return item.ndim if is_mask(item) else 1

    result, axis, expanded = [], 0, False
    for position, item in enumerate(items):
        if item is Ellipsis and not expanded:
            # The first "..." covers what the items after it leave over.
            axis = t.ndim - sum(covered(later) for later in items[position:])
            expanded = True
        if not is_mask(item):
            result.append(item)
            axis += covered(item)
            continue
        _common_device(t, item)
        if axis < 0 or axis + item.ndim > t.ndim:
            raise IndexError(f"too many indices for tensor of dimension {t.ndim}")
        if item.ndim == 0:
            t = t.unsqueeze(axis)
            item = item.reshape(1)
        for k in range(item.ndim):
            if item.shape[k] != t.shape[axis + k]:
                raise IndexError(
                    f"The shape of the mask {list(item.shape)} at index {k} does not match "
                    f"the shape of the indexed tensor {list(t.shape)} at index {axis + k}"
                )
        found = item.nonzero()
        result.extend(found[:, k] for k in range(item.ndim))
        axis += item.ndim
    return t, tuple(result)


# ---- dyad-gather ----


def _positions_along(t, dim, index, name, error=RuntimeError):
    """The storage positions that ``index`` selects along axis ``dim`` of ``t``.

    Returns an int64 tensor with the shape of ``index``, on the device of ``t``. Its
    element at ``(i0, ..., ik)`` is the position, in the storage of ``t``, of the
    element of ``t`` at those coordinates with the one on axis ``dim`` replaced by
    ``index[i0, ..., ik]``. ``dim`` is already in range. A 0-d ``t`` and a 0-d
    ``index`` each count as one axis of one element, as in PyTorch.

    Raises ``RuntimeError`` when ``index`` and ``t`` differ in the number of axes
    and when ``index`` is larger than ``t`` on an axis other than ``dim``. Raises
    ``error``, as ``_checked_index`` does without ``wrap``, when the dtype of
    ``index`` is not int64 or an element is outside ``[0, t.shape[dim])``.
    ``name`` is what the message calls ``index``.
    """
    shape = index.shape
    t = t.reshape(1) if t.ndim == 0 else t
    index = index.reshape(1) if index.ndim == 0 else index
    if index.ndim != t.ndim:
        raise RuntimeError("Index tensor must have the same number of dimensions as input tensor")
    for d in range(t.ndim):
        if d != dim and index.shape[d] > t.shape[d]:
            raise RuntimeError(
                f"Size does not match at dimension {d} expected {name} {list(index.shape)} to be "
                f"no larger than self {list(t.shape)} apart from dimension {dim}"
            )
    index = _checked_index(index, t.shape[dim], dim, error)
    device = t._storage.device
    positions = index * t._strides[dim] + t._offset
    for d in range(t.ndim):
        if d != dim:
            positions = positions + _axis_positions(
                index.shape[d], t._strides[d], d, t.ndim, device
            )
    return positions.reshape(shape)


# ---- dyad-index-put (given) ----


def _check_tensor_list(tensors, name):
    """Raise ``TypeError`` unless ``tensors`` is a list or a tuple that holds only tensors.

    ``name`` says which argument it is, for the message.
    """
    if not isinstance(tensors, (list, tuple)):
        raise TypeError(f"{name} must be tuple of Tensors, not {type(tensors).__name__}")
    for position, item in enumerate(tensors):
        _check_tensor(item, f"{name}: element {position}")


def _check_no_overlap(dst, *inputs):
    """Raise ``RuntimeError`` when a tensor of ``inputs`` shares cells with the output ``dst``.

    This is PyTorch's test for the writes through index tensors. It is
    ``_check_no_partial_overlap(dst, src)`` for each ``src``, and one case more: a
    ``src`` that covers exactly the block of ``dst`` with the same strides (``dst``
    itself, or a view equal to it) raises too. As there, a ``src`` over another
    storage passes, and so does a pair in which either tensor has no elements or
    is not non-overlapping and dense. No cell is visited.
    """
    for src in inputs:
        _check_no_partial_overlap(dst, src)
        if dst._storage is not src._storage or dst.numel() == 0 or src.numel() == 0:
            continue
        if not (_is_non_overlapping_and_dense(dst) and _is_non_overlapping_and_dense(src)):
            continue
        if dst._offset == src._offset and dst.numel() == src.numel():
            raise RuntimeError(
                "unsupported operation: some elements of the input tensor and the written-to "
                "tensor refer to a single memory location. Please clone() the tensor before "
                "performing the operation."
            )


# ---- dyad-index-put ----


def _index_put(t, index, value, kernel):
    """Write the tensor ``value`` into the cells of ``t`` that ``t[index]`` reads.

    ``index`` is a tuple with an index tensor in it, ``value`` is a tensor, and
    ``kernel`` is ``"put"`` or ``"put_add"``, the name of the device kernel that
    writes. The cells are the positions that ``_index_positions`` gives for what
    ``_split_index`` returns. ``value`` is broadcast to the shape of the positions
    and written by one kernel call, and the storage's ``_version`` goes up by 1.
    With ``"put"``, a cell that several index elements name ends up with one of
    their values. With ``"put_add"`` every value is added to its cell. Returns
    ``None``.

    Raises what the two helpers raise, and ``RuntimeError`` for a ``value`` of
    another dtype than ``t``, on another device, or of a shape that does not
    broadcast to the shape of the positions, and when ``_check_no_overlap``
    refuses ``value``, as it was passed, or an int64 tensor of ``index``. Nothing
    is written then. A ``t`` with a stride of 0 is written like any other.
    """
    source, indices = _split_index(t, index)
    positions = _index_positions(source, indices)
    if value.dtype is not t.dtype:
        raise RuntimeError(
            "Index put requires the source and destination dtypes match, got "
            f"{t.dtype.name} for the destination and {value.dtype.name} for the source."
        )
    device = _common_device(t, value)
    _check_no_overlap(
        t, value, *[item for item in index if isinstance(item, Tensor) and item.dtype is int64]
    )
    try:
        value = value.expand(positions.shape)
    except RuntimeError:
        raise RuntimeError(
            f"shape mismatch: value tensor of shape {list(value.shape)} cannot be broadcast "
            f"to indexing result of shape {list(positions.shape)}"
        ) from None
    getattr(device, kernel)(t._storage.buffer, positions._operand(), value._operand())
    t._storage._version += 1


# ---- dyad-scatter ----


def _scatter(kernel, t, dim, index, src):
    """The shared front end of ``scatter_`` and ``scatter_add_``, on the tensor ``t``.

    ``kernel`` is ``"put"`` or ``"put_add"``, the name of the device kernel that
    writes. ``index`` is an int64 tensor with as many axes as ``t``. ``src`` is a
    tensor of the dtype of ``t`` with as many axes as ``index`` and at least its
    size on each, of which the corner with the shape of ``index`` is used. With
    ``"put"`` it may also be a Python number, which stands for a tensor of that
    shape filled with it. The values go to
    ``_positions_along(t, dim, index, "index")`` in one kernel call. The storage's
    ``_version`` goes up by 1 and ``t`` is returned. A 0-d tensor counts as one
    axis of one element, for ``t``, ``index``, and ``src`` alike.

    An ``index`` with no elements writes nothing, and its dtype, its number of
    axes, and its sizes are then not checked. Everything else is: ``dim``, the
    devices, the dtype of ``src``, the overlap checks, and the version goes up.

    Raises, with nothing written:

    - ``TypeError`` for an ``index`` that is not a tensor (``_check_tensor``), for
      a ``src`` that is not a tensor with ``"put_add"``, and for a number that
      ``_check_number(src, t.dtype)`` refuses with its ``TypeError``.
    - ``IndexError`` for a ``dim`` out of range.
    - ``RuntimeError`` for a tensor on another device, for a tensor ``src`` of
      another dtype, when ``_check_no_internal_overlap(t)`` or
      ``_check_no_overlap(t, index, src)`` refuses, and where ``_check_number``
      and ``_positions_along`` do.
    - What ``_check_scatter_shapes(t, dim, index, src)`` raises for the shapes,
      once ``index`` has an axis and a number has become a tensor.
    """
    _check_tensor(index, "scatter(): argument 'index'")
    tensors = [t, index]
    if isinstance(src, Tensor):
        tensors.append(src)
    elif kernel == "put_add":
        raise TypeError(f"scatter_add_(): argument 'src' must be Tensor, not {type(src).__name__}")
    else:
        _check_number(src, t.dtype)
    device = _common_device(*tensors)
    dim = _normalize_dim(dim, t.ndim)
    if isinstance(src, Tensor) and src.dtype is not t.dtype:
        raise RuntimeError("scatter(): Expected self.dtype to be equal to src.dtype")
    _check_no_internal_overlap(t)
    _check_no_overlap(t, *tensors[1:])
    if index.numel() > 0:
        index = index.reshape(1) if index.ndim == 0 else index
        if not isinstance(src, Tensor):
            src = tensor(src, dtype=t.dtype, device=device).expand(index.shape)
        _check_scatter_shapes(t, dim, index, src)
        positions = _positions_along(t, dim, index, "index")
        src = src.reshape(1) if src.ndim == 0 else src
        src = src[tuple(slice(0, n) for n in index.shape)]
        getattr(device, kernel)(t._storage.buffer, positions._operand(), src._operand())
    t._storage._version += 1
    return t


# ---- dyad-scatter (given) ----


def _check_scatter_shapes(t, dim, index, src):
    """PyTorch's check of the shapes of a scatter into ``t`` along ``dim``.

    ``index`` has at least one axis and at least one element. A 0-d ``t`` and a 0-d
    ``src`` each count as one axis of one element. Raises ``RuntimeError`` when
    ``index`` has another number of axes than ``t`` or than ``src``, when it is
    larger than ``t`` on an axis other than ``dim``, and when it is larger than
    ``src`` on any axis. One case raises ``IndexError``, as in PyTorch: ``src`` has
    fewer axes than ``index`` and is large enough on the axes it has, so the check
    asks it for the size of an axis that it does not have.
    """
    if index.ndim != max(t.ndim, 1):
        raise RuntimeError("Index tensor must have the same number of dimensions as self tensor")
    fits = all(n <= m or d == dim for d, (n, m) in enumerate(zip(index.shape, t.shape or (1,))))
    for d in range(index.ndim if fits else 0):
        if 0 < src.ndim <= d:
            raise IndexError(
                f"Dimension out of range (expected to be in range of [{-src.ndim}, "
                f"{src.ndim - 1}], but got {d})"
            )
        if index.shape[d] > (src.shape[d] if src.ndim else 1):
            fits = False
            break
    if max(src.ndim, 1) != index.ndim:
        raise RuntimeError("Index tensor must have the same number of dimensions as src tensor")
    if not fits:
        raise RuntimeError(
            f"Expected index {list(index.shape)} to be no larger than self {list(t.shape)} "
            f"apart from dimension {dim} and to be no larger size than src {list(src.shape)}"
        )


def _check_index_add(t, dim, index, source):
    """PyTorch's checks of the arguments of ``t.index_add_(dim, index, source)``.

    Returns ``dim`` as an int in range. Raises:

    - ``TypeError`` when ``index`` or ``source`` is not a tensor, or ``dim`` not an
      int.
    - ``IndexError`` for a ``dim`` out of range, for an ``index`` with two or more
      axes, and for a 0-d ``source`` with an ``index`` of another length than 1.
    - ``RuntimeError`` when the dtype of ``index`` is not int64, and when
      ``source`` has another dtype than ``t``, fewer than ``dim + 1`` axes (unless
      ``dim`` is 0), another number of slices along ``dim`` than ``index`` has
      elements, or another shape than ``t`` off ``dim``. When ``t`` or ``source``
      is 0-d, the two whole shapes must be equal.
    """
    _check_tensor(index, "index_add_(): argument 'index'")
    _check_tensor(source, "index_add_(): argument 'source'")
    dim = _normalize_dim(dim, t.ndim)
    if index.ndim > 1:
        raise IndexError("index_add_(): Index is supposed to be a vector")
    if index.dtype is not int64:
        raise RuntimeError("index_add_(): Expected dtype int64 for index")
    if source.dtype is not t.dtype:
        raise RuntimeError(
            f"index_add_(): self ({t.dtype.name}) and source ({source.dtype.name}) must have "
            "the same scalar type"
        )
    if dim > 0 and dim >= source.ndim:
        raise RuntimeError(
            f"index_add_(): Indexing dim {dim} is out of bounds of the source tensor with dim "
            f"{source.ndim}"
        )
    if source.ndim == 0:
        if index.numel() != 1:
            raise IndexError("Dimension specified as 0 but tensor has no dimensions")
    elif index.numel() != source.shape[dim]:
        raise RuntimeError(
            f"index_add_(): Number of indices ({index.numel()}) should be equal to "
            f"source.size(dim): ({source.shape[dim]}), for dim: {dim}"
        )
    both = t.ndim > 0 and source.ndim > 0
    ours = t.shape[:dim] + t.shape[dim + 1 :] if both else t.shape
    theirs = source.shape[:dim] + source.shape[dim + 1 :] if both else source.shape
    if ours != theirs:
        raise RuntimeError(
            "source tensor shape must match self tensor shape, excluding the specified "
            f"dimension. Got self.shape = {list(t.shape)} source.shape = {list(source.shape)}"
        )
    return dim


# ---- dyad-join-split ----


def cat(tensors, dim=0):
    """Join the tensors of the list or tuple ``tensors`` along the existing axis ``dim``.

    All have the same number of axes, at least one, and the same sizes except on
    ``dim``. The result has the sum of their sizes on ``dim``, the dtype
    ``result_type(*tensors)``, and their device. It is a new contiguous tensor that
    owns its storage: each input is copied, and cast, into its part of the result
    by one call of the ``copy`` kernel. A tensor of shape ``(0,)`` is left out
    whatever the shapes of the others, though it counts for the dtype. ``dim`` may
    be negative. When every tensor has the shape ``(0,)``, so has the result, and
    ``dim`` is not checked against a range: ``cat([e, e], 5)`` has the shape
    ``(0,)`` for an ``e`` of that shape.

    Raises ``TypeError`` when ``tensors`` is not a list or a tuple of tensors
    (``_check_tensor_list``) and when ``_is_int`` refuses ``dim``, ``ValueError``
    for an empty list, ``IndexError`` for a ``dim`` out of range, and
    ``RuntimeError`` for a 0-d tensor, for tensors that differ in the number of
    axes or in a size off ``dim``, and for tensors on different devices.
    """
    _check_tensor_list(tensors, "cat(): argument 'tensors'")
    if not _is_int(dim):
        raise TypeError(f"cat(): argument 'dim' must be int, not {type(dim).__name__}")
    if not tensors:
        raise ValueError("cat(): expected a non-empty list of Tensors")
    for position, t in enumerate(tensors):
        if t.ndim == 0:
            raise RuntimeError(
                f"zero-dimensional tensor (at position {position}) cannot be concatenated"
            )
    device = _common_device(*tensors)
    dtype = result_type(*tensors)
    # PyTorch skips tensors of shape (0,) whatever the shape of the others.
    parts = [t for t in tensors if t.shape != (0,)]
    if not parts:
        return zeros(0, dtype=dtype, device=device)
    first = parts[0]
    dim = _normalize_dim(dim, first.ndim)
    for position, t in enumerate(parts):
        if t.ndim != first.ndim:
            raise RuntimeError(
                f"Tensors must have same number of dimensions: got {first.ndim} and {t.ndim}"
            )
        for d in range(first.ndim):
            if d != dim and t.shape[d] != first.shape[d]:
                raise RuntimeError(
                    f"Sizes of tensors must match except in dimension {dim}. Expected size "
                    f"{first.shape[d]} but got size {t.shape[d]} for tensor number {position} "
                    "in the list."
                )
    shape = list(first.shape)
    shape[dim] = sum(t.shape[dim] for t in parts)
    out = zeros(shape, dtype=dtype, device=device)
    start = 0
    for t in parts:
        stop = start + t.shape[dim]
        piece = out[(slice(None),) * dim + (slice(start, stop),)]
        device.copy(piece._operand(), t._operand())  # the kernel casts to the result dtype
        start = stop
    return out


def stack(tensors, dim=0):
    """Join the tensors of the list or tuple ``tensors``, all of one shape, along a new axis.

    The result has one axis more than the inputs: ``len(tensors)`` at ``dim``, with
    input ``i`` as slice ``i`` along it. For inputs with ``n`` axes ``dim`` is in
    ``[-(n + 1), n]``. The dtype, the device, and the copying are those of ``cat``.

    Raises ``TypeError`` when ``tensors`` is not a list or a tuple of tensors
    (``_check_tensor_list``) and when ``dim`` is not an int, ``RuntimeError`` for an
    empty list and for tensors whose shapes differ, and ``IndexError`` for a ``dim``
    out of range.
    """
    _check_tensor_list(tensors, "stack(): argument 'tensors'")
    if not tensors:
        raise RuntimeError("stack expects a non-empty TensorList")
    first = tensors[0]
    for position, t in enumerate(tensors):
        if t.shape != first.shape:
            raise RuntimeError(
                f"stack expects each tensor to be equal size, but got {list(first.shape)} at "
                f"entry 0 and {list(t.shape)} at entry {position}"
            )
    dim = _normalize_dim(dim, first.ndim + 1)
    return cat([t.unsqueeze(dim) for t in tensors], dim)


# ---- dyad-devices ----


def register_device(device):
    """Register ``device`` under ``device.name`` for ``dd.device`` and ``device=``, and return it."""
    _devices[device.name] = device
    return device


def device(name):
    """Return the registered ``Device`` for ``name`` (or ``name`` itself if already a ``Device``).

    Raises ``RuntimeError`` when ``name`` is not registered.
    """
    return _find_device(name)


# ---- dyad-devices (given) ----


def rand(*size, generator, dtype=None, device=None):
    """Uniform samples in [0, 1), drawn in row-major order from a ``random.Random``."""
    size = _unpack(size)
    values = [generator.random() for _ in range(math.prod(size))]
    return Tensor(Storage(_find_device(device), dtype or float32, values=values), size)


def randn(*size, generator, dtype=None, device=None):
    """Standard normal samples drawn in row-major order from ``generator``, a ``random.Random``."""
    size = _unpack(size)
    values = [generator.gauss(0.0, 1.0) for _ in range(math.prod(size))]
    return Tensor(Storage(_find_device(device), dtype or float32, values=values), size)


# ---- dyad-forward-pass ----


def rnn_language_model_logits(embedding, W, U, b, V, c, tokens, h0):
    """The logits of a tanh RNN language model at every step: shape ``(B, T, vocab)``.

    ``embedding`` is ``(vocab, D)``, ``W`` is ``(D, H)``, ``U`` is ``(H, H)``, ``b`` is
    ``(H,)``, ``V`` is ``(H, vocab)``, and ``c`` is ``(vocab,)``. ``tokens`` is int64 of
    shape ``(B, T)`` with ``T`` at least 1, and ``h0`` is ``(B, H)``. At step ``t``
    the input ``x`` holds the row of ``embedding`` for each token of ``tokens[:, t]``,
    the state becomes ``h = tanh(x @ W + h @ U + b)``, starting from ``h0``, and the
    logits of the step are ``h @ V + c``.
    """
    h = h0
    steps = []
    for step in range(tokens.shape[1]):
        x = embedding[tokens[:, step]]  # (B, D): one row of the table per token
        h = (x @ W + h @ U + b).tanh()
        steps.append(h @ V + c)
    return stack(steps, 1)


def rnn_language_model_loss(embedding, W, U, b, V, c, tokens, targets, h0):
    """The mean cross-entropy of the model's logits against ``targets``, as a 0-d tensor.

    The arguments are those of ``rnn_language_model_logits``, and ``targets`` is
    int64 of shape ``(B, T)``. The log-probabilities are the logits minus their
    ``logsumexp`` over the vocabulary axis. The loss is minus the mean, over all
    ``B * T`` positions, of the log-probability of the target token.
    """
    logits = rnn_language_model_logits(embedding, W, U, b, V, c, tokens, h0)
    log_probs = logits - logits.logsumexp(2, keepdim=True)
    picked = log_probs.gather(2, targets.unsqueeze(2))  # (B, T, 1)
    return -picked.mean()
