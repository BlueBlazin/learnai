"""Two devices for testing dyad, built only on the public device contract.

``OpaqueDevice`` hands out buffers that cannot be indexed, sliced, or iterated. Any
front-end code that touches a buffer directly fails on it, so a library that passes its
tests on this device keeps to the rule that only a device looks inside a buffer.

``CountingDevice`` wraps another device and counts every call: the kernels, and the
memory functions including single-element reads and writes. Cost tests use it.
"""

import weakref
from collections import Counter

import dyad as dd

MEMORY = ("allocate", "upload", "download", "read", "write")
KERNELS = ("fill", "copy", "unary", "binary", "where", "reduce", "matmul", "take", "put", "put_add")


class OpaqueBuffer:
    """A handle with no data in it. The device that made it knows what it stands for."""

    def _refuse(self, *args):
        raise TypeError(
            "a buffer was indexed, sliced, measured, or iterated outside its device. "
            "Only a device may look inside a buffer."
        )

    __getitem__ = __setitem__ = __iter__ = __len__ = _refuse

    def __repr__(self):
        return "<opaque buffer>"


class OpaqueDevice(dd.Device):
    """A device whose buffers are ``OpaqueBuffer`` handles.

    The real memory lives inside the device, keyed by handle, and the work is done by
    an inner device (the python device unless another is given). ``dtypes`` limits the
    dtypes the device accepts, to test a device that refuses one.
    """

    def __init__(self, name="opaque", dtypes=None, inner=None):
        self.name = name
        self._inner = inner or dd.PythonDevice()
        self.dtypes = tuple(dtypes) if dtypes is not None else self._inner.dtypes
        self._memory = weakref.WeakKeyDictionary()  # handle -> buffer of the inner device

    def _seal(self, buffer, dtype):
        if not self.supports(dtype):
            raise TypeError(f"the {self.name} device does not support {dtype.name}")
        handle = OpaqueBuffer()
        self._memory[handle] = buffer
        return handle

    def _open(self, operand):
        """The inner buffer behind a handle, or a ``View`` with its handle replaced by it."""
        if isinstance(operand, dd.View):
            return operand._replace(buffer=self._memory[operand.buffer])
        return self._memory[operand]

    def allocate(self, n, dtype):
        return self._seal(self._inner.allocate(n, dtype), dtype)

    def upload(self, values, dtype):
        return self._seal(self._inner.upload(values, dtype), dtype)

    def download(self, buffer):
        return self._inner.download(self._open(buffer))

    def read(self, buffer, position):
        return self._inner.read(self._open(buffer), position)

    def write(self, buffer, position, value):
        self._inner.write(self._open(buffer), position, value)

    def fill(self, dst, value):
        self._inner.fill(self._open(dst), value)

    def copy(self, dst, src):
        self._inner.copy(self._open(dst), self._open(src))

    def unary(self, op, dst, src):
        self._inner.unary(op, self._open(dst), self._open(src))

    def binary(self, op, dst, a, b):
        self._inner.binary(op, self._open(dst), self._open(a), self._open(b))

    def where(self, dst, condition, a, b):
        self._inner.where(self._open(dst), self._open(condition), self._open(a), self._open(b))

    def reduce(self, op, dst, src):
        self._inner.reduce(op, self._open(dst), self._open(src))

    def matmul(self, dst, a, b):
        self._inner.matmul(self._open(dst), self._open(a), self._open(b))

    def take(self, dst, src_buffer, positions):
        self._inner.take(self._open(dst), self._open(src_buffer), self._open(positions))

    def put(self, dst_buffer, positions, src):
        self._inner.put(self._open(dst_buffer), self._open(positions), self._open(src))

    def put_add(self, dst_buffer, positions, src):
        self._inner.put_add(self._open(dst_buffer), self._open(positions), self._open(src))


class CountingDevice(dd.Device):
    """A device that passes every call to an inner device and counts it in ``calls``.

    ``calls`` maps the name of a contract function to the number of times it ran since
    the last ``reset()``. ``calls["read"]`` and ``calls["write"]`` are the
    single-element reads and writes.
    """

    def __init__(self, name="counting", inner=None):
        self.name = name
        self.inner = inner or dd.PythonDevice()
        self.dtypes = self.inner.dtypes
        self.calls = Counter()

    def reset(self):
        self.calls.clear()

    def kernel_calls(self):
        """The calls of each kernel since the last reset, without the zero entries."""
        return {name: self.calls[name] for name in KERNELS if self.calls[name]}


def _counted(name):
    def method(self, *args):
        self.calls[name] += 1
        return getattr(self.inner, name)(*args)

    method.__name__ = name
    return method


for _name in MEMORY + KERNELS:
    setattr(CountingDevice, _name, _counted(_name))
