"""Differential tests: dyad against PyTorch.

One test class per lesson of the course, in lesson order. ``LESSONS`` maps each lesson
id to its class. A test that takes the ``device`` fixture runs on the python device and
on the opaque device of ``testing_devices``. Random cases are seeded.

The tests of a lesson use only what the library has at that lesson, so that the class
of a lesson and every class before it pass on that lesson's cut of the library.
``check_prefix.py`` runs that check for every lesson.

Result tensors are compared on shape, dtype, and values. Views are also compared on
strides, offset, contiguity, ``_base``, and whether they share the storage of the
tensor they came from.
"""

# ruff: noqa: B023
# The lambdas below close over loop variables on purpose: each is called at once, by
# `both`, before the loop moves on.

import itertools
import math
import operator
import random

import dyad as dd
import pytest
import testing_devices
import torch

TORCH = {dd.float32: torch.float32, dd.float64: torch.float64, dd.int64: torch.int64}
TORCH[dd.bool] = torch.bool
DTYPES = list(TORCH)
FLOATS = [dd.float32, dd.float64]

# Every axis has its own size, and a size of 1 appears in every position.
SHAPES = [(), (4,), (1,), (3, 5), (1, 5), (3, 1), (2, 3, 4), (1, 3, 4), (2, 1, 4), (2, 3, 1)]
SHAPES_4D = [(2, 3, 4, 5), (1, 3, 4, 5), (2, 3, 1, 5), (2, 3, 4, 1)]

DEVICES = ["python"]
if hasattr(dd, "register_device"):  # the library has reached lesson dyad-devices
    dd.register_device(testing_devices.OpaqueDevice())
    DEVICES.append("opaque")


@pytest.fixture(params=DEVICES)
def device(request):
    return request.param


# -------------------------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------------------------


def nest(flat, shape):
    """Nested lists of ``shape`` from a flat list in row-major order."""
    if not shape:
        return flat[0]
    step = len(flat) // shape[0] if shape[0] else 0
    return [nest(flat[i * step : (i + 1) * step], shape[1:]) for i in range(shape[0])]


def values(rng, n, dtype):
    if dtype is dd.bool:
        return [rng.random() < 0.5 for _ in range(n)]
    if dtype is dd.int64:
        return [rng.randint(-4, 4) for _ in range(n)]
    return [round(rng.uniform(-3, 3), 3) for _ in range(n)]


def raw(flat, shape, dtype=dd.float32, device="python", strides=None, offset=0):
    """A dyad tensor laid directly over a new storage that holds ``flat``."""
    storage = dd.Storage(dd._find_device(device), dtype, values=flat)
    return dd.Tensor(storage, shape, strides, offset)


def pair(rng, shape, dtype=dd.float32, device="python"):
    """A contiguous dyad tensor and a torch tensor with the same random elements.

    The dyad tensor is built on ``Storage`` and ``Tensor`` directly, so this works from
    lesson dyad-storage-and-strides on.
    """
    flat = values(rng, math.prod(shape), dtype)
    t = torch.tensor(flat, dtype=TORCH[dtype]).reshape(tuple(shape))
    return raw(flat, shape, dtype, device), t


def strided_pair(rng, shape, dtype=dd.float32, device="python"):
    """Like ``pair``, but the tensors are permuted, stepped views with a nonzero offset."""
    if not shape:
        return pair(rng, shape, dtype, device)
    order = list(range(len(shape)))
    rng.shuffle(order)
    big = [2 * shape[d] + 1 for d in order]
    d, t = pair(rng, big, dtype, device)
    steps = (slice(1, None, 2),) * len(shape)
    back = [order.index(axis) for axis in range(len(shape))]
    return d[steps].permute(*back), t[steps].permute(*back)


def layouts(rng, shape, dtype=dd.float32, device="python"):
    return [pair(rng, shape, dtype, device), strided_pair(rng, shape, dtype, device)]


def tolerance(dtype):
    return 0.0 if dtype.category < 2 else 2e-6 if dtype is dd.float32 else 1e-12


def close(a, b, tol):
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(map(close, a, b, [tol] * len(a)))
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        if math.isinf(a) or math.isinf(b):
            return a == b
        return abs(a - b) <= tol * max(1.0, abs(a), abs(b))
    return a == b


def check(d, t, exact=False):
    """dyad tensor ``d`` matches torch tensor ``t`` in shape, dtype, and values."""
    assert isinstance(d, dd.Tensor), f"expected a dyad tensor, got {type(d).__name__}"
    assert d.shape == tuple(t.shape), f"shape {d.shape}, torch has {tuple(t.shape)}"
    assert TORCH[d.dtype] == t.dtype, f"dtype {d.dtype}, torch has {t.dtype}"
    tol = 0.0 if exact else tolerance(d.dtype)
    assert close(d.tolist(), t.tolist(), tol), f"values {d.tolist()}, torch has {t.tolist()}"


def same_storage(a, b):
    if isinstance(a, dd.Tensor):
        return a._storage is b._storage
    return a.untyped_storage()._cdata == b.untyped_storage()._cdata


def check_view(d, t, root_d=None, root_t=None):
    """``check`` plus the layout: strides, offset, contiguity, ``_base``, shared storage."""
    check(d, t, exact=True)
    state = f"dyad shape {d.shape} strides {d.stride()} offset {d.storage_offset()}"
    assert d.stride() == tuple(t.stride()), f"{state}, torch strides {tuple(t.stride())}"
    assert d.storage_offset() == t.storage_offset(), f"{state}, torch {t.storage_offset()}"
    if hasattr(d, "is_contiguous"):
        assert d.is_contiguous() == t.is_contiguous(), f"{state}: contiguity differs"
    if root_d is not None:
        shared = same_storage(t, root_t)
        assert same_storage(d, root_d) == shared, f"{state}: torch shares storage: {shared}"
        if shared and d is not root_d:
            owner = root_d if root_d._base is None else root_d._base
            assert d._base is owner, "_base must be the tensor that owns the storage"


def fresh(d):
    """``d`` owns a storage of exactly its elements: it is a new contiguous tensor."""
    assert d._base is None and d.storage_offset() == 0
    assert d.stride() == dd._contiguous_strides(d.shape) and d._storage.size == d.numel()


def kind(error):
    for cls in (IndexError, ValueError, TypeError, RuntimeError):
        if isinstance(error, cls):
            return cls
    return Exception


def both(dyad_call, torch_call):
    """Run both. Return ``(d, t)``, or ``None`` when both raise the same kind of error."""
    torch_error = dyad_error = None
    try:
        t = torch_call()
    except Exception as error:  # noqa: BLE001
        torch_error = error
    try:
        d = dyad_call()
    except Exception as error:  # noqa: BLE001
        dyad_error = error
    if torch_error is not None:
        assert dyad_error is not None, f"torch raised {torch_error!r}, dyad returned a result"
        assert isinstance(dyad_error, kind(torch_error)), (
            f"torch raised {torch_error!r}, dyad raised {dyad_error!r}"
        )
        return None
    if dyad_error is not None:
        raise AssertionError(f"dyad raised {dyad_error!r}, torch returned a result") from dyad_error
    return d, t


def maybe(rng, value, p=0.3):
    return None if rng.random() < p else value


def random_index(rng, shape, new_axes=True):
    """A random basic index: integers and slices with steps, and with ``new_axes`` also
    ``None`` and ``...``."""
    items = []
    for n in shape:
        r = rng.random()
        if r < 0.3 and n > 0:
            items.append(rng.randint(-n, n - 1))
        elif r < 0.85:
            start = maybe(rng, rng.randint(-n - 1, n + 1))
            stop = maybe(rng, rng.randint(-n - 1, n + 1))
            items.append(slice(start, stop, maybe(rng, rng.randint(1, 3))))
        else:
            items.append(slice(None))
        if new_axes and rng.random() < 0.15:
            items.append(None)
    if rng.random() < 0.3:
        items = items[: rng.randint(0, len(items))]
    if new_axes and rng.random() < 0.3:
        i = rng.randint(0, len(items))
        j = rng.randint(i, len(items))
        items[i:j] = [Ellipsis]
    if len(items) == 1 and rng.random() < 0.5:
        return items[0]
    return tuple(items)


def factor(rng, n):
    """A random shape with ``n`` elements, sometimes with 1s and a -1."""
    shape = []
    while n > 1 and rng.random() < 0.8:
        divisors = [k for k in range(2, n + 1) if n % k == 0]
        k = rng.choice(divisors)
        shape.append(k)
        n //= k
    shape.append(n)
    for _ in range(rng.randint(0, 2)):
        shape.insert(rng.randint(0, len(shape)), 1)
    rng.shuffle(shape)
    if rng.random() < 0.3:
        shape[rng.randrange(len(shape))] = -1
    return shape


# View operations for random chains. Each takes (rng, dyad tensor) and returns a function
# that applies one operation to a dyad tensor or to a torch tensor.


def op_index_plain(rng, d):
    index = random_index(rng, d.shape, new_axes=False)
    return lambda x: x[index]


def op_index(rng, d):
    index = random_index(rng, d.shape)
    return lambda x: x[index]


def op_permute(rng, d):
    dims = list(range(d.ndim))
    rng.shuffle(dims)
    dims = [k - d.ndim if rng.random() < 0.3 else k for k in dims]
    return lambda x: x.permute(*dims)


def op_transpose(rng, d):
    i, j = (rng.randint(-d.ndim, d.ndim) for _ in range(2))
    return lambda x: x.transpose(i, j)


def op_mT(rng, d):
    return lambda x: x.mT


def op_squeeze(rng, d):
    r = rng.random()
    if r < 0.3:
        return lambda x: x.squeeze()
    if r < 0.8:
        dim = rng.randint(-d.ndim - 1, d.ndim)
        return lambda x: x.squeeze(dim)
    dims = tuple(rng.sample(range(d.ndim), rng.randint(0, d.ndim)))
    return lambda x: x.squeeze(dims) if dims else x.squeeze()


def op_unsqueeze(rng, d):
    dim = rng.randint(-d.ndim - 2, d.ndim + 1)
    return lambda x: x.unsqueeze(dim)


def op_contiguous(rng, d):
    return lambda x: x.contiguous()


def op_diagonal(rng, d):
    offset = rng.randint(-2, 2)
    dim1, dim2 = (rng.randint(-d.ndim, max(d.ndim - 1, 0)) for _ in range(2))
    return lambda x: x.diagonal(offset, dim1, dim2)


def op_unfold(rng, d):
    dim = rng.randint(-d.ndim, max(d.ndim - 1, 0))
    n = d.shape[dim] if d.ndim else 1
    size, step = rng.randint(0, n + 1), rng.randint(0, 3)
    return lambda x: x.unfold(dim, size, step)


def op_as_strided(rng, d):
    shape = [rng.randint(1, 3) for _ in range(rng.randint(0, 3))]
    strides = [rng.randint(0, 3) for _ in shape]
    offset = maybe(rng, rng.randint(0, 3))
    return lambda x: x.as_strided(shape, strides, offset)


def op_expand(rng, d):
    sizes = [rng.randint(2, 3) if n == 1 and rng.random() < 0.6 else n for n in d.shape]
    sizes = [-1 if rng.random() < 0.2 else n for n in sizes]
    sizes = [rng.randint(1, 2) for _ in range(rng.randint(0, 2))] + sizes
    if rng.random() < 0.1 and sizes:
        sizes[rng.randrange(len(sizes))] += 1
    return lambda x: x.expand(*sizes)


def op_view(rng, d):
    shape = factor(rng, d.numel())
    return lambda x: x.view(*shape)


def op_reshape(rng, d):
    shape = factor(rng, d.numel())
    return lambda x: x.reshape(shape)


def op_flatten(rng, d):
    i, j = (rng.randint(-d.ndim, max(d.ndim - 1, 0)) for _ in range(2))
    return lambda x: x.flatten(i, j)


def op_unflatten(rng, d):
    dim = rng.randint(-d.ndim, max(d.ndim - 1, 0))
    sizes = factor(rng, d.shape[dim] if d.ndim else 1)
    return lambda x: x.unflatten(dim, sizes)


OPS_INDEX_PLAIN = [op_index_plain]  # integers and slices: lesson dyad-index-views
OPS_INDEX = [op_index_plain, op_index]
OPS_PERMUTE = OPS_INDEX + [op_permute, op_transpose, op_mT, op_squeeze, op_unsqueeze]
OPS_CONTIGUOUS = OPS_PERMUTE + [op_contiguous]
OPS_AS_STRIDED = OPS_CONTIGUOUS + [op_diagonal, op_unfold, op_as_strided]
OPS_EXPAND = OPS_AS_STRIDED + [op_expand]
OPS_VIEW = OPS_EXPAND + [op_view, op_reshape, op_flatten, op_unflatten]


def run_chain(rng, ops, d, t, steps=6):
    """Apply random view operations to both tensors, comparing after every step.

    When PyTorch refuses an operation dyad must refuse it too, and the chain goes on
    from the tensor before it. Returns the last pair.
    """
    root_d, root_t = d, t
    for _ in range(steps):
        apply = rng.choice(ops)(rng, d)
        result = both(lambda: apply(d), lambda: apply(t))
        if result is None or result[1].numel() > 400:
            continue
        d, t = result
        if not same_storage(t, root_t):  # contiguous() or reshape() made a copy
            root_d, root_t = d, t
        check_view(d, t, root_d, root_t)
    return d, t


def chains(seed, ops, device, count=120):
    rng = random.Random(seed)
    for _ in range(count):
        shape = rng.choice(SHAPES + SHAPES_4D[:1])
        d, t = pair(rng, shape, rng.choice([dd.float32, dd.int64]), device)
        run_chain(rng, ops, d, t)


# -------------------------------------------------------------------------------------
# Lessons
# -------------------------------------------------------------------------------------


class TestL01DeviceMemory:
    lesson = "dyad-device-memory"

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_allocate_gives_zeros(self, dtype, device):
        dev = dd._find_device(device)
        for n in (0, 1, 5):
            assert dev.download(dev.allocate(n, dtype)) == torch.zeros(n, dtype=TORCH[dtype]).tolist()
        assert all(type(v) is dtype.python_type for v in dev.download(dev.allocate(3, dtype)))

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_upload_casts_and_download_returns_python_values(self, dtype, device):
        dev = dd._find_device(device)
        data = [1.7, -1.7, 0.0, 2, True, 0.1, False, -3]
        got = dev.download(dev.upload(data, dtype))
        want = torch.tensor(data, dtype=torch.float64).to(TORCH[dtype]).tolist()
        assert got == want and [type(v) for v in got] == [type(v) for v in want]
        assert dev.download(dev.upload([], dtype)) == []

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_read_and_write_one_element(self, dtype, device):
        dev = dd._find_device(device)
        buffer = dev.upload([0, 0, 0, 0], dtype)
        t = torch.zeros(4, dtype=TORCH[dtype])
        for position, value in [(2, 2.7), (0, -1.2), (3, True), (2, 0.1), (1, 5)]:
            dev.write(buffer, position, value)
            t[position] = value
            assert dev.read(buffer, position) == t[position].item()
            assert type(dev.read(buffer, position)) is dtype.python_type
        assert dev.download(buffer) == t.tolist()

    def test_float32_is_rounded_on_store(self, device):
        dev = dd._find_device(device)
        assert dev.read(dev.upload([0.1], dd.float32), 0) == torch.tensor([0.1]).item() != 0.1
        assert dev.read(dev.upload([0.1], dd.float64), 0) == 0.1

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_storage(self, dtype, device):
        dev = dd._find_device(device)
        zeros = dd.Storage(dev, dtype, size=3)
        assert zeros.tolist() == torch.zeros(3, dtype=TORCH[dtype]).tolist()
        assert (zeros.device, zeros.dtype, zeros.size, zeros._version) == (dev, dtype, 3, 0)
        data = [1.5, 0, -2, True]
        filled = dd.Storage(dev, dtype, values=data)
        assert filled.tolist() == torch.tensor(data, dtype=torch.float64).to(TORCH[dtype]).tolist()
        assert filled.size == 4 and filled._version == 0
        assert dd.Storage(dev, dtype).size == 0 and dd.Storage(dev, dtype).tolist() == []
        assert dd.Storage(dev, dtype, values=[]).size == 0

    def test_the_default_device_and_the_registry(self):
        python = dd._find_device(None)
        assert isinstance(python, dd.PythonDevice) and python is dd._find_device("python")
        assert python.name == "python" and repr(python) == "device(type='python')"
        assert all(python.supports(dtype) for dtype in DTYPES)
        with pytest.raises(RuntimeError):
            dd._find_device("nowhere")


class TestL02StorageAndStrides:
    lesson = "dyad-storage-and-strides"

    def test_a_tensor_is_a_record_over_a_storage(self, device):
        storage = dd.Storage(dd._find_device(device), dd.int64, values=list(range(24)))
        d, t = dd.Tensor(storage, [2, 3, 4]), torch.arange(24).view(2, 3, 4)
        check_view(d, t)
        assert d._storage is storage and d._base is None
        assert isinstance(d.shape, tuple) and isinstance(d.stride(), tuple)
        assert d.numel() == t.numel() and d.dim() == t.dim() == d.ndim
        for shape in [(), (0,), (3, 0, 2), (1, 1), (5,), (2, 0), (0, 0)]:
            assert dd._contiguous_strides(shape) == tuple(torch.zeros(shape).stride())

    def test_address_formula(self, device):
        """Tensors built directly with unusual strides and offsets read through the formula."""
        rng = random.Random(1)
        for _ in range(150):
            shape = rng.sample([1, 2, 3, 4], rng.randint(0, 3))
            strides = [rng.randint(0, 5) for _ in shape]
            offset = rng.randint(0, 5)
            size = offset + sum((n - 1) * s for n, s in zip(shape, strides)) + rng.randint(1, 3)
            flat = values(rng, size, dd.float32)
            storage = dd.Storage(dd._find_device(device), dd.float32, values=flat)
            d = dd.Tensor(storage, shape, strides, offset)
            t = torch.tensor(flat).as_strided(shape, strides, offset)
            check_view(d, t)
            assert d.size() == tuple(t.size()) and d.numel() == t.numel()
            for k in range(len(shape)):
                assert d.stride(k) == t.stride(k) and d.size(k - len(shape)) == t.size(k)

    def test_item_len_bool(self, device):
        d, t = pair(random.Random(2), (3, 5), device=device)
        assert len(d) == len(t) == 3
        for call in (lambda x: x.item(), lambda x: bool(x)):
            assert both(lambda: call(d), lambda: call(t)) is None
        one = raw([2.5], (1, 1), device=device)
        assert one.item() == 2.5 and bool(one) is True
        assert isinstance(raw([3], (1,), dd.int64, device).item(), int)
        assert raw([True], (1,), dd.bool, device).item() is True
        scalar, tscalar = raw([0.0], (), device=device), torch.tensor(0.0)
        assert bool(scalar) is bool(tscalar) is False
        assert both(lambda: len(scalar), lambda: len(tscalar)) is None

    def test_bool_messages_follow_pytorch(self):
        for data, shape in ([], (0,)), ([[], []], (2, 0)), ([1.0, 2.0], (2,)):
            with pytest.raises(RuntimeError) as torch_error:
                bool(torch.tensor(data))
            with pytest.raises(RuntimeError) as dyad_error:
                bool(raw([v for v in data if not isinstance(v, list)], shape))
            assert str(dyad_error.value) == str(torch_error.value)

    def test_size_and_stride_refuse_a_0d_tensor(self, device):
        d, t = raw([1], (), dd.int64, device), torch.tensor(1)
        for dim in (0, -1, 1):
            for name in ("size", "stride"):
                with pytest.raises(IndexError) as torch_error:
                    getattr(t, name)(dim)
                with pytest.raises(IndexError) as dyad_error:
                    getattr(d, name)(dim)
                assert str(dyad_error.value) == str(torch_error.value)
        assert d.size() == tuple(t.size()) == () and d.stride() == tuple(t.stride()) == ()

    def test_size_and_stride_of_an_axis_out_of_range(self, device):
        d, t = raw(list(range(6)), (2, 3), dd.int64, device), torch.arange(6).view(2, 3)
        for dim in range(-2, 2):
            assert d.size(dim) == t.size(dim) and d.stride(dim) == t.stride(dim)
        for dim in (2, -3, 7):
            for name in ("size", "stride"):
                with pytest.raises(IndexError) as torch_error:
                    getattr(t, name)(dim)
                with pytest.raises(IndexError) as dyad_error:
                    getattr(d, name)(dim)
                assert str(dyad_error.value) == str(torch_error.value)

    def test_repr_of_a_tensor_over_raw_storage(self):
        d = raw([0.0, 1.5, 2.0, -3.0, 9.0, 9.0], (2, 2), strides=(2, 1), offset=1)
        t = torch.tensor([0.0, 1.5, 2.0, -3.0, 9.0, 9.0]).as_strided((2, 2), (2, 1), 1)
        assert repr(d) == repr(t)


class TestL03FromNestedLists:
    lesson = "dyad-from-nested-lists"

    @pytest.mark.parametrize(
        "data",
        [3, 2.5, True, [1, 2, 3], [1.5, 2, -3], [True, False], [True, 2], [[1, 2], [3, 4]]]
        + [[[1.0], [2.0]], [], [[], []], [[[1, 2, 3]]], (1, 2), [(1.0, 2.0), (3.0, 4.0)]],
    )
    def test_tensor_from_nesting(self, data, device):
        d, t = dd.tensor(data, device=device), torch.tensor(data)
        check_view(d, t)
        assert d.numel() == t.numel() and d.dim() == t.dim() == d.ndim
        assert d._base is None
        fresh(d)

    @pytest.mark.parametrize(
        "data", [[[1, 2], [3]], [[1, 2], 3], [3, [1, 2]], [[[1], [2]], [3, 4]]]
    )
    def test_ragged_nesting_is_refused(self, data):
        assert both(lambda: dd.tensor(data), lambda: torch.tensor(data)) is None

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_explicit_dtype_casts(self, dtype, device):
        data = [[1.7, -1.7, 0.0], [2, True, 0.1]]
        check_view(
            dd.tensor(data, dtype=dtype, device=device), torch.tensor(data, dtype=TORCH[dtype])
        )

    def test_float32_is_rounded_on_store(self, device):
        assert dd.tensor([0.1], device=device).item() == torch.tensor([0.1]).item() != 0.1
        assert dd.tensor([0.1], dtype=dd.float64, device=device).item() == 0.1

    def test_item_and_bool_of_tensors_from_nesting(self, device):
        one = dd.tensor([[2.5]], device=device)
        assert one.item() == 2.5 and bool(one) is True
        assert isinstance(dd.tensor([3], device=device).item(), int)
        assert dd.tensor([True], device=device).item() is True
        for data in ([], [[], []], [1.0, 2.0]):
            with pytest.raises(RuntimeError) as torch_error:
                bool(torch.tensor(data))
            with pytest.raises(RuntimeError) as dyad_error:
                bool(dd.tensor(data))
            assert str(dyad_error.value) == str(torch_error.value)

    def test_scalar_dtype(self):
        for value in (True, 3, 2.5, -0.0, False):
            assert TORCH[dd._scalar_dtype(value)] == torch.tensor(value).dtype
        for value in ("a", None, [1], 1j):
            with pytest.raises(TypeError):
                dd._scalar_dtype(value)

    @pytest.mark.parametrize(
        "data", [2**63, [2**63], -(2**63) - 1, [True, 2**63], ["a"], ["a", 1], [1, "a"], "a"]
    )
    def test_error_types_follow_pytorch(self, data):
        with pytest.raises(Exception) as torch_error:
            torch.tensor(data)
        with pytest.raises(type(torch_error.value)) as dyad_error:
            dd.tensor(data)
        if type(torch_error.value) is ValueError:
            assert str(dyad_error.value) == str(torch_error.value)

    def test_the_ends_of_int64_and_large_floats(self):
        for data in (2**63 - 1, -(2**63), [1.0, 2**64]):
            check(dd.tensor(data), torch.tensor(data))
        check(dd.tensor(2**63, dtype=dd.bool), torch.tensor(2**63, dtype=torch.bool))
        assert both(
            lambda: dd.tensor(2**63, dtype=dd.int64),
            lambda: torch.tensor(2**63, dtype=torch.int64),
        ) is None

    @pytest.mark.parametrize(
        "data", [[1.5, 2, -3], [[1.0, 2.0], [3.0, 4.0]], [1, 20], [True, False], 2.5, [[]]]
    )
    def test_repr_follows_pytorch(self, data):
        assert repr(dd.tensor(data)) == repr(torch.tensor(data))


    @pytest.mark.parametrize(
        "data",
        [[[], [1, 2]], [[], 3], [[], [[1]]], [[[]], [[1]]], [[[], []], [[1], [2]]], [[], [1], [2, 3]]]
        + [[[], [[]]], [[[]], []]],
    )
    def test_ragged_data_after_an_empty_first_list_is_refused(self, data):
        """PyTorch takes the shape from the first element at each depth and, when that
        shape holds a 0, looks at nothing else: these all give an empty tensor there.
        dyad raises, so that data which is not a grid never becomes a tensor."""
        assert 0 in torch.tensor(data).shape
        with pytest.raises((ValueError, TypeError), match="ragged nesting"):
            dd.tensor(data)


class TestL04IndexViews:
    lesson = "dyad-index-views"

    def test_integer_indices_read_through_the_formula(self, device):
        """Integer indexing on tensors built directly with unusual strides and offsets."""
        rng = random.Random(1)
        for _ in range(150):
            shape = rng.sample([1, 2, 3, 4], rng.randint(0, 3))
            strides = [rng.randint(0, 5) for _ in shape]
            offset = rng.randint(0, 5)
            size = offset + sum((n - 1) * s for n, s in zip(shape, strides)) + rng.randint(1, 3)
            flat = values(rng, size, dd.float32)
            storage = dd.Storage(dd._find_device(device), dd.float32, values=flat)
            d = dd.Tensor(storage, shape, strides, offset)
            t = torch.tensor(flat).as_strided(shape, strides, offset)
            for _ in range(5):
                index = tuple(rng.randint(-n, n - 1) for n in shape)
                assert d[index].item() == t[index].item()
            if shape:
                bad = list(index)
                axis = rng.randrange(len(shape))
                bad[axis] = rng.choice([shape[axis], -shape[axis] - 1])
                assert both(lambda: d[tuple(bad)], lambda: t[tuple(bad)]) is None
                extra = (*index, 0)
                assert both(lambda: d[extra], lambda: t[extra]) is None

    def test_len_of_a_0d_view_is_refused(self, device):
        d, t = pair(random.Random(2), (3, 5), device=device)
        assert both(lambda: len(d[0, 0]), lambda: len(t[0, 0])) is None

    def test_random_index_chains(self, device):
        chains(20, OPS_INDEX_PLAIN, device, count=200)

    def test_base_is_the_root(self, device):
        d, t = pair(random.Random(21), (2, 3, 4), device=device)
        view = d[1][::2][:, 1:]
        assert view._base is d and d[0]._base is d and d._base is None
        check_view(view, t[1][::2][:, 1:], d, t)

    @pytest.mark.parametrize(
        "index",
        [(slice(None, None, -1),), (slice(None, None, 0),), (0, 0, 0, 0), (1.0,), (5,), (0, -4)]
        + [()],
    )
    def test_index_errors_and_edges(self, index, device):
        d, t = pair(random.Random(22), (2, 3, 4), device=device)
        result = both(lambda: d[index], lambda: t[index])
        if result:
            check_view(*result, d, t)

    def test_a_python_bool_index_is_refused(self, device):
        """PyTorch reads `x[True]` as a mask. dyad refuses it, so it never returns `x[1]`."""
        d, t = pair(random.Random(26), (3, 5), device=device)
        assert tuple(t[True].shape) == (1, 3, 5)
        for index in (True, False, (0, True), (True, 0)):
            with pytest.raises(IndexError, match="Python bool index is not supported in dyad"):
                d[index]

    @pytest.mark.parametrize("index", ["a", (0, "a"), 1.5, (0, 1.5), {}, (0, 0, "a")])
    def test_error_types_of_other_items_follow_pytorch(self, index, device):
        d, t = pair(random.Random(27), (3, 5), device=device)
        assert both(lambda: d[index], lambda: t[index]) is None

    def test_error_messages_name_the_axis(self, device):
        d, t = pair(random.Random(29), (3, 5), device=device)
        for index in [5, (0, 5), (-4,), (2, -6), (0, 0, 0)]:
            with pytest.raises(IndexError) as torch_error:
                t[index]
            with pytest.raises(IndexError) as dyad_error:
                d[index]
            assert str(dyad_error.value) == str(torch_error.value)

    def test_an_index_that_changes_nothing_still_makes_a_view(self, device):
        d, t = pair(random.Random(28), (2, 3, 4), device=device)
        for index in ((), slice(None), (slice(None), slice(None))):
            view, tview = d[index], t[index]
            assert tview is not t and view is not d and view._base is d
            check_view(view, tview, d, t)
        scalar, tscalar = raw([5.0], (), device=device), torch.tensor(5.0)
        assert tscalar[()]._base is tscalar and scalar[()]._base is scalar


class TestL05WriteElement:
    lesson = "dyad-write-element"

    def test_a_new_tensor_has_version_0(self, device):
        storage = dd.Storage(dd._find_device(device), dd.int64, values=list(range(24)))
        d = dd.Tensor(storage, [2, 3, 4])
        assert d._version == 0 and dd.tensor([1.0, 2.0], device=device)._version == 0
        storage._version = 5  # the count is the storage's: every tensor over it reads it
        assert d._version == d[1]._version == dd.Tensor(storage, (2,), (1,), 3)._version == 5

    def test_writing_one_element_through_a_view(self, device):
        d, t = pair(random.Random(23), (2, 3, 4), device=device)
        view, other = d[1, ::2], d[:, 2]
        tview, tother = t[1, ::2], t[:, 2]
        view[1, -1] = 7.5
        tview[1, -1] = 7.5
        check_view(d, t)
        check_view(view, tview, d, t)
        check_view(other, tother, d, t)
        assert d._version == t._version == 1 and d[0]._version == other._version == 1
        d, t = pair(random.Random(24), (3,), dd.int64, device)
        d[0], t[0] = 2.7, 2.7
        d[-1], t[-1] = True, True
        check_view(d, t)
        assert d._version == t._version == 2

    def test_writes_on_unusual_strides_and_offsets(self, device):
        rng = random.Random(25)
        for _ in range(60):
            shape = rng.sample([1, 2, 3, 4], rng.randint(0, 3))
            strides = [rng.randint(1, 5) for _ in shape]
            offset = rng.randint(0, 5)
            size = offset + sum((n - 1) * s for n, s in zip(shape, strides)) + rng.randint(1, 3)
            flat = values(rng, size, dd.float32)
            d = raw(flat, shape, device=device, strides=strides, offset=offset)
            t = torch.tensor(flat).as_strided(shape, strides, offset)
            where = tuple(rng.randint(-n, n - 1) for n in shape)
            d[where], t[where] = 8.25, 8.25
            check_view(d, t)
            assert d._storage.tolist() == t.as_strided((size,), (1,), 0).tolist()

    def test_a_refused_write_changes_nothing(self, device):
        d, t = pair(random.Random(26), (3, 5), device=device)
        before = d.tolist()
        for index in ((3, 0), (0, -6), (0, 0, 0), 1.5):
            assert both(lambda: d.__setitem__(index, 1.0), lambda: t.__setitem__(index, 1.0)) is None
        with pytest.raises(IndexError, match="Python bool index is not supported in dyad"):
            d[0, True] = 1.0
        assert d._version == 0 and d.tolist() == before


class TestL06IndexNewaxis:
    lesson = "dyad-index-newaxis"

    def test_random_index_chains(self, device):
        chains(20, OPS_INDEX, device, count=200)

    @pytest.mark.parametrize(
        "index",
        [(Ellipsis, 0, Ellipsis), (None, Ellipsis, None), (Ellipsis,), (None,), (None, None)]
        + [(0, None, 1), (Ellipsis, None), (None, 1, Ellipsis, slice(1, None, 2), None)]
        + [(0, 0, 0, None, 0), (None, 0, 0, 0, 0), (Ellipsis, 0, 0, 0, 0), (Ellipsis, Ellipsis)],
    )
    def test_index_errors_and_edges(self, index, device):
        d, t = pair(random.Random(22), (2, 3, 4), device=device)
        result = both(lambda: d[index], lambda: t[index])
        if result:
            check_view(*result, d, t)

    def test_the_stride_of_a_new_axis(self, device):
        """PyTorch adds the axis before it applies the items to its right."""
        d, t = pair(random.Random(30), (4, 6), device=device)
        for index in [(None, slice(1, 3)), (slice(None, None, 2), None, slice(1, None, 3))]:
            check_view(d[index], t[index], d, t)
        assert d[None, 1:3].stride() == (24, 6, 1) and d[::2, None, 1::3].stride() == (12, 6, 3)
        step, tstep = d[::2, ::3], t[::2, ::3]
        for index in [(None,), (0, None), (Ellipsis, None), (None, Ellipsis, None, 1)]:
            check_view(step[index], tstep[index], d, t)

    def test_error_messages_name_the_axis_of_the_result(self, device):
        d, t = pair(random.Random(29), (3, 5), device=device)
        for index in [(None, 5), (Ellipsis, None, 7), (None, 0, 9), (None, 0, 0, 0)]:
            with pytest.raises(IndexError) as torch_error:
                t[index]
            with pytest.raises(IndexError) as dyad_error:
                d[index]
            assert str(dyad_error.value) == str(torch_error.value)

    @pytest.mark.parametrize(
        "data", [1, -2, True, False, [1], [[2]], [True], [[[False]]], 1.0, [1.0], [1, 2], [[1, 2]]]
    )
    def test_index_dunder_follows_pytorch(self, data, device):
        """One element, int64 or bool, any number of axes; a float tensor never."""
        d, t = dd.tensor(data, device=device), torch.tensor(data)
        result = both(lambda: operator.index(d), lambda: operator.index(t))
        if result:
            assert result[0] == result[1] and type(result[0]) is int
            assert [10, 20, 30][d] == [10, 20, 30][t]
        else:
            with pytest.raises(TypeError, match="only integer tensors of a single element"):
                operator.index(d)
        empty = dd.tensor([], dtype=dd.int64, device=device)
        with pytest.raises(TypeError):
            operator.index(empty)

    def test_a_tensor_as_an_integer_or_a_slice_bound(self, device):
        d, t = pair(random.Random(25), (3, 5), device=device)
        check_view(d[dd.tensor(1, device=device)], t[torch.tensor(1)], d, t)
        check_view(d[0, dd.tensor(-2, device=device)], t[0, torch.tensor(-2)], d, t)
        # In a slice Python calls __index__, so any one-element integer tensor works.
        for data in (1, [1], [[2]], True):
            bound, tbound = dd.tensor(data, device=device), torch.tensor(data)
            check_view(d[bound:], t[tbound:], d, t)
            check_view(d[:, :bound], t[:, :tbound], d, t)
        for data in (1.0, [1, 2]):
            bound, tbound = dd.tensor(data, device=device), torch.tensor(data)
            assert both(lambda: d[bound:], lambda: t[tbound:]) is None
        assert dd._has_tensor_index((0, dd.tensor(1))) is False
        for data in ([1], True, 1.0, [[1]], [True]):
            assert dd._has_tensor_index((0, dd.tensor(data))) is True

    def test_a_python_bool_index_is_refused(self, device):
        d, _ = pair(random.Random(26), (3, 5), device=device)
        for index in ((Ellipsis, False), (None, True)):
            with pytest.raises(IndexError, match="Python bool index is not supported in dyad"):
                d[index]

    @pytest.mark.parametrize("index", [(None, "a"), (Ellipsis, 1.5), (None, {})])
    def test_error_types_of_other_items_follow_pytorch(self, index, device):
        d, t = pair(random.Random(27), (3, 5), device=device)
        assert both(lambda: d[index], lambda: t[index]) is None

    def test_an_index_that_changes_nothing_still_makes_a_view(self, device):
        d, t = pair(random.Random(28), (2, 3, 4), device=device)
        for index in (Ellipsis, (slice(None), Ellipsis)):
            view, tview = d[index], t[index]
            assert tview is not t and view is not d and view._base is d
            check_view(view, tview, d, t)
        scalar, tscalar = dd.tensor(5.0, device=device), torch.tensor(5.0)
        for index in (Ellipsis, ()):
            assert tscalar[index]._base is tscalar and scalar[index]._base is scalar

    def test_writing_one_element_through_an_index_with_new_axes(self, device):
        d, t = pair(random.Random(24), (2, 3), device=device)
        d[1, ..., -1], t[1, ..., -1] = 4.0, 4.0
        d[..., 0, 0], t[..., 0, 0] = -4.0, -4.0
        check_view(d, t)
        assert d._version == t._version == 2


class TestL07PermuteSqueeze:
    lesson = "dyad-permute-squeeze"

    def test_normalize_dim(self):
        assert dd._normalize_dim(0, 0) == dd._normalize_dim(-1, 0) == 0
        assert [dd._normalize_dim(dim, 3) for dim in (-3, -1, 0, 2)] == [0, 2, 0, 2]
        for dim, ndim in ((3, 3), (-4, 3), (1, 0), (-2, 0)):
            with pytest.raises(IndexError, match="Dimension out of range"):
                dd._normalize_dim(dim, ndim)

    @pytest.mark.parametrize("shape", SHAPES + SHAPES_4D)
    def test_every_permutation(self, shape, device):
        d, t = pair(random.Random(30), shape, device=device)
        for dims in itertools.permutations(range(len(shape))):
            check_view(d.permute(dims), t.permute(dims), d, t)
            if dims:
                check_view(d.permute(*dims), t.permute(*dims), d, t)
        assert both(lambda: d.permute(), lambda: t.permute()) is None
        for i, j in itertools.product(range(-len(shape), len(shape)), repeat=2):
            check_view(d.transpose(i, j), t.transpose(i, j), d, t)

    @pytest.mark.parametrize("shape", SHAPES + SHAPES_4D)
    def test_squeeze_unsqueeze_mT(self, shape, device):
        d, t = strided_pair(random.Random(31), shape, device=device)
        check_view(d.squeeze(), t.squeeze(), d, t)
        for dim in range(-len(shape) - 2, len(shape) + 2):
            for call in (lambda x: x.squeeze(dim), lambda x: x.unsqueeze(dim)):
                result = both(lambda: call(d), lambda: call(t))
                if result:
                    check_view(*result, d, t)
        result = both(lambda: d.mT, lambda: t.mT)
        if result:
            check_view(*result, d, t)

    def test_errors(self, device):
        d, t = pair(random.Random(32), (2, 3, 4), device=device)
        for call in (
            lambda x: x.permute(0, 1),
            lambda x: x.permute(0, 0, 1),
            lambda x: x.permute(0, 1, 3),
            lambda x: x.transpose(0, 3),
            lambda x: x.squeeze((0, 0)),
            lambda x: x[0, 0].mT,
        ):
            assert both(lambda: call(d), lambda: call(t)) is None

    def test_dims_are_ints(self, device):
        """A float among the dims raises TypeError, as in PyTorch, and so does a bool that
        comes first. PyTorch reads a bool after the first entry as 0 or 1."""
        d, t = pair(random.Random(34), (2, 3, 4), device=device)
        for call in (
            lambda x: x.permute(0.0, 1, 2),
            lambda x: x.permute((0, 1.0, 2)),
            lambda x: x.permute(0, 1, 2.0),
            lambda x: x.permute(True, 0, 2),
            lambda x: x.permute((True, 2, 0)),
            lambda x: x.permute("012"),
            lambda x: x.permute(None),
        ):
            with pytest.raises(TypeError):
                call(t)
            with pytest.raises(TypeError):
                call(d)
        check_view(d.permute((0, 2, True)), t.permute((0, 2, True)), d, t)
        check_view(d.permute(2, False, True), t.permute(2, False, True), d, t)
        assert dd._unpack((2, 3)) == dd._unpack(([2, 3],)) == (2, 3) and dd._unpack(((),)) == ()

    def test_random_chains(self, device):
        chains(33, OPS_PERMUTE, device)


class TestL08StridedLoop:
    lesson = "dyad-strided-loop"

    def test_strided_positions_is_the_address_formula(self):
        rng = random.Random(40)
        for _ in range(200):
            shape = [rng.randint(0, 4) for _ in range(rng.randint(0, 4))]
            strides = [rng.randint(0, 6) for _ in shape]
            offset = rng.randint(0, 9)
            expected = [
                offset + sum(i * s for i, s in zip(index, strides))
                for index in itertools.product(*map(range, shape))
            ]
            assert list(dd.strided_positions(dd.View(None, offset, shape, strides))) == expected

    def test_strided_positions_on_the_edges(self):
        view = dd.View
        assert list(dd.strided_positions(view(None, 7, (), ()))) == [7]
        assert list(dd.strided_positions(view(None, 7, (0,), (1,)))) == []
        assert list(dd.strided_positions(view(None, 7, (3, 0, 2), (4, 2, 1)))) == []
        assert list(dd.strided_positions(view(None, 2, (3,), (0,)))) == [2, 2, 2]
        assert list(dd.strided_positions(view(None, 1, (2, 2), (0, 0)))) == [1, 1, 1, 1]
        assert list(dd.strided_positions(view(None, 0, (2, 3), (0, 2)))) == [0, 2, 4, 0, 2, 4]
        assert list(dd.strided_positions(view(None, 0, (2, 1, 2), (5, 9, 1)))) == [0, 1, 5, 6]

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_fill_writes_only_the_cells_of_the_view(self, dtype, device):
        rng = random.Random(45)
        dev = dd._find_device(device)
        for _ in range(60):
            shape = [rng.randint(0, 3) for _ in range(rng.randint(0, 3))]
            strides = [rng.randint(0, 4) for _ in shape]
            offset = rng.randint(0, 4)
            size = offset + sum(max(n - 1, 0) * s for n, s in zip(shape, strides)) + rng.randint(1, 3)
            flat = values(rng, size, dtype)
            storage = dd.Storage(dev, dtype, values=flat)
            t = torch.tensor(flat, dtype=TORCH[dtype])
            value = rng.choice([2.7, -1, True, 0, 0.1])
            dev.fill(dd.View(storage.buffer, offset, tuple(shape), tuple(strides)), value)
            t.as_strided(shape, strides, offset).fill_(value)
            assert storage.tolist() == t.tolist()


class TestL09Factories:
    lesson = "dyad-factories"

    def test_factories(self, device):
        cases = [
            lambda m, **k: m.zeros(2, 3, **k),
            lambda m, **k: m.zeros((3, 1), **k),
            lambda m, **k: m.zeros([], **k),
            lambda m, **k: m.zeros(0, 3, **k),
            lambda m, **k: m.zeros(-1, **k),
            lambda m, **k: m.zeros(-2, -3, **k),  # the product of the sizes is positive
            lambda m, **k: m.zeros(-1, 0, **k),  # the product of the sizes is 0
            lambda m, **k: m.ones(-1, 0, **k),
            lambda m, **k: m.full((-2, -3), 1, **k),
            lambda m, **k: m.ones(4, **k),
            lambda m, **k: m.ones((2, 1, 3), **k),
            lambda m, **k: m.full((2, 3), 3, **k),
            lambda m, **k: m.full((2,), 3.5, **k),
            lambda m, **k: m.full((2,), True, **k),
            lambda m, **k: m.full((), 7, **k),
            lambda m, **k: m.full(2, 3, **k),
            lambda m, **k: m.arange(5, **k),
            lambda m, **k: m.arange(1, 4, **k),
            lambda m, **k: m.arange(1, 2.5, 0.5, **k),
            lambda m, **k: m.arange(5, 0, -2, **k),
            lambda m, **k: m.arange(0, 1, 0.1, **k),
            lambda m, **k: m.arange(0, 5, 2.0, **k),
            lambda m, **k: m.arange(2, 2, **k),
            lambda m, **k: m.arange(0, 5, 0, **k),
            lambda m, **k: m.arange(5, 0, **k),
            lambda m, **k: m.arange(2.5, 0, **k),  # the wrong side, with floats
            lambda m, **k: m.arange(0, 2.5, -0.5, **k),
            lambda m, **k: m.arange(6, step=2, **k),  # a step needs an end: TypeError
            lambda m, **k: m.arange(0, 6, step=2, **k),
        ]
        for case in cases:
            result = both(lambda: case(dd, device=device), lambda: case(torch))
            if result:
                check(*result)
                fresh(result[0])
        for dtype in DTYPES:
            check(dd.zeros(2, dtype=dtype, device=device), torch.zeros(2, dtype=TORCH[dtype]))
            check(dd.ones(2, dtype=dtype, device=device), torch.ones(2, dtype=TORCH[dtype]))
            full = dd.full((2,), 2.7, dtype=dtype, device=device)
            check(full, torch.full((2,), 2.7, dtype=TORCH[dtype]))
            if dtype is not dd.bool:
                check(dd.arange(3, dtype=dtype, device=device), torch.arange(3, dtype=TORCH[dtype]))

    def test_arange_counts_as_pytorch_counts(self, device):
        # ceil((end - start) / step) in double precision: 10 elements here, where a loop
        # that adds 0.1 until it reaches 1 makes 11.
        for args in [(0, 1, 0.1), (0, 2, 0.1), (1, 0, -0.1), (0, 0.3, 0.1), (1, 1.3, 0.1)]:
            for dtype in FLOATS:
                d = dd.arange(*args, dtype=dtype, device=device)
                check(d, torch.arange(*args, dtype=TORCH[dtype]))
        assert dd.arange(0, 1, 0.1).shape == (10,) and dd.arange(1, 1.3, 0.1).shape == (4,)
        rng = random.Random(44)
        for _ in range(300):
            step = rng.choice([0.1, 0.2, 0.3, 0.7, 0.25, 0.01, 1.5, 2, 3, round(rng.uniform(0.01, 2), 2)])
            start = rng.choice([0, 1, -3, round(rng.uniform(-5, 5), rng.randint(0, 2))])
            end = round(start + rng.randint(0, 40) * step, 2)
            if rng.random() < 0.3:
                start, end, step = end, start, -step
            for dtype in [None, dd.float32, dd.float64, dd.int64]:
                result = both(
                    lambda: dd.arange(start, end, step, dtype=dtype, device=device),
                    lambda: torch.arange(start, end, step, dtype=dtype and TORCH[dtype]),
                )
                if result:
                    check(*result)

    def test_arange_int64_from_floats_truncates_start_and_step(self, device):
        # PyTorch counts with the numbers as given and computes with truncated ones.
        d = dd.arange(0.5, 3, 0.7, dtype=dd.int64, device=device)
        assert d.tolist() == [0, 0, 0, 0]
        for args in [(0.5, 3, 0.7), (1.5, 6.2, 1.7), (-1.5, 6.2, 2.7), (6.9, -1.5, -2.7), (2.5,)]:
            d = dd.arange(*args, dtype=dd.int64, device=device)
            check(d, torch.arange(*args, dtype=torch.int64), exact=True)

    def test_arange_has_no_bool(self, device):
        # PyTorch raises NotImplementedError, which is a RuntimeError. dyad raises a plain
        # RuntimeError: in the course a NotImplementedError is a stub.
        for args in [(4,), (0,), (1, 3)]:
            with pytest.raises(NotImplementedError):
                torch.arange(*args, dtype=torch.bool)
            with pytest.raises(RuntimeError, match="not implemented for 'Bool'") as caught:
                dd.arange(*args, dtype=dd.bool, device=device)
            assert not isinstance(caught.value, NotImplementedError)

    def test_arange_step_needs_end(self):
        for call in [lambda m: m.arange(6, step=2), lambda m: m.arange(6, step=1)]:
            with pytest.raises(TypeError):
                call(torch)
            with pytest.raises(TypeError):
                call(dd)
        check(dd.arange(1, 6, step=2), torch.arange(1, 6, step=2))

    def test_sizes_are_ints(self, device):
        """A float or a bool among the sizes raises TypeError, as in PyTorch."""
        for call in (
            lambda m, **k: m.zeros(2.0, **k),
            lambda m, **k: m.zeros((2.0, 3), **k),
            lambda m, **k: m.zeros(2, 3.0, **k),
            lambda m, **k: m.zeros(True, **k),
            lambda m, **k: m.zeros("a", **k),
            lambda m, **k: m.zeros(None, **k),
            lambda m, **k: m.zeros(**k),
            lambda m, **k: m.ones(2.0, **k),
            lambda m, **k: m.ones((True, 2), **k),
            lambda m, **k: m.ones(**k),
            lambda m, **k: m.full((2.0,), 1, **k),
            lambda m, **k: m.full((2, 3.0), 1, **k),
        ):
            with pytest.raises(TypeError):
                call(torch)
            with pytest.raises(TypeError):
                call(dd, device=device)
        # PyTorch reads a bool after the first size as 0 or 1.
        check(dd.ones((2, True), device=device), torch.ones((2, True)))
        check(dd.zeros(2, True, device=device), torch.zeros(2, True))
        check(dd.full((2, False), 1, device=device), torch.full((2, False), 1))
        check(dd.zeros((), device=device), torch.zeros(()))
        check(dd.zeros([2, 3], device=device), torch.zeros([2, 3]))

    def test_the_operand_record(self, device):
        d = dd.arange(24, device=device)
        view = dd.Tensor(d._storage, (2, 3), (8, 2), 3)
        assert view._operand() == dd.View(d._storage.buffer, 3, (2, 3), (8, 2))


class TestL10Contiguity:
    lesson = "dyad-contiguity"

    def test_is_contiguous_and_copies(self, device):
        rng = random.Random(41)
        for _ in range(150):
            d, t = pair(rng, rng.choice(SHAPES + SHAPES_4D[:1]), rng.choice(DTYPES), device)
            d, t = run_chain(rng, OPS_PERMUTE, d, t, steps=3)
            assert d.is_contiguous() == t.is_contiguous()
            packed = d.contiguous()
            assert (packed is d) == (t.contiguous() is t), "contiguous() copies only when it must"
            check(packed, t.contiguous(), exact=True)
            assert packed.is_contiguous()
            copy = d.clone()
            check(copy, t, exact=True)
            fresh(copy)
            assert copy._storage is not d._storage

    def test_clone_does_not_share(self, device):
        d, t = pair(random.Random(42), (3, 5), device=device)
        copy = d.clone()
        copy[0, 0] = 99.0
        check(d, t, exact=True)

    def test_copy_kernel_walks_both_views_and_casts(self, device):
        rng = random.Random(46)
        dev = dd._find_device(device)
        for _ in range(80):
            source, target = rng.choice(DTYPES), rng.choice(DTYPES)
            shape = [rng.randint(0, 3) for _ in range(rng.randint(0, 3))]
            src, tsrc = strided_pair(rng, shape, source, device)
            big = [2 * n + 1 for n in shape]
            root, troot = pair(rng, big, target, device)
            steps = (slice(1, None, 2),) * len(shape)
            dst, tdst = root[steps], troot[steps]
            dev.copy(dst._operand(), src._operand())
            tdst.copy_(tsrc)
            check(root, troot, exact=True)
        # A source with stride 0 is read again and again.
        dst, tdst = pair(rng, (2, 3), device=device)
        one = dd.Tensor(dst._storage, (2, 3), (0, 0), 4)
        tone = tdst.as_strided((2, 3), (0, 0), 4).clone()
        fresh_d, fresh_t = dd.zeros(2, 3, device=device), torch.zeros(2, 3)
        dev.copy(fresh_d._operand(), one._operand())
        check(fresh_d, fresh_t.copy_(tone), exact=True)

    def test_random_chains(self, device):
        chains(43, OPS_CONTIGUOUS, device)


class TestL11AsStrided:
    lesson = "dyad-as-strided"

    def test_as_strided(self, device):
        d, t = pair(random.Random(50), (24,), device=device)
        for size, stride, offset in [((2, 2), (3, 1), 1), ((3, 4), (4, 1), None), ((), (), 5)]:
            check_view(d.as_strided(size, stride, offset), t.as_strided(size, stride, offset), d, t)
        check_view(d[3:].as_strided((2, 2), (3, 1)), t[3:].as_strided((2, 2), (3, 1)), d, t)
        for size, stride in [((2, 2), (-1, 1)), ((20, 20), (3, 1)), ((2,), (1, 1))]:
            assert (
                both(lambda: d.as_strided(size, stride), lambda: t.as_strided(size, stride)) is None
            )

    def test_as_strided_refuses_negative_sizes_and_offsets(self, device):
        d, t = pair(random.Random(54), (24,), device=device)
        for size, stride, offset, message in [
            ((2,), (1,), -1, "invalid storage offset -1"),
            ((0,), (1,), -1, "invalid storage offset -1"),
            ((), (), -3, "invalid storage offset -3"),
            ((-1,), (1,), 0, "Storage size calculation overflowed"),
            ((2, -1), (1, 1), 0, "Storage size calculation overflowed"),
            ((-2, -3), (1, 1), 0, "Storage size calculation overflowed"),
            ((-1,), (-1,), 0, "Negative strides"),
            ((2,), (-1,), -1, "Negative strides"),
            ((-1,), (1, 1), 0, "mismatch in length"),
        ]:
            with pytest.raises(RuntimeError, match=message):
                t.as_strided(size, stride, offset)
            with pytest.raises(RuntimeError, match=message):
                d.as_strided(size, stride, offset)
        # A size that is negative beside a size of 0: the product of the sizes is 0, and
        # dyad still refuses. (PyTorch 2.15 fails there with a SystemError.)
        with pytest.raises(RuntimeError):
            d.as_strided((-1, 0), (1, 1), 0)

    def test_unfold_refuses_a_negative_size(self, device):
        for shape in [(), (6,), (3, 5)]:
            d, t = pair(random.Random(55), shape, device=device)
            for size, step in [(-1, 1), (-2, 3), (-1, 0)]:
                with pytest.raises(RuntimeError, match=f"size is {size} but must be >= 0"):
                    t.unfold(0, size, step)
                with pytest.raises(RuntimeError, match=f"size is {size} but must be >= 0"):
                    d.unfold(0, size, step)
        d, t = pair(random.Random(55), (6,), device=device)
        assert both(lambda: d.unfold(3, -1, 1), lambda: t.unfold(3, -1, 1)) is None  # IndexError
        with pytest.raises(IndexError):
            d.unfold(3, -1, 1)

    @pytest.mark.parametrize("shape", [(2, 3), (3, 1), (2, 3, 4), (1, 3, 4), (2, 3, 4, 5)])
    def test_diagonal(self, shape, device):
        d, t = strided_pair(random.Random(51), shape, device=device)
        dims = range(-len(shape), len(shape))
        for offset, dim1, dim2 in itertools.product(range(-5, 6), dims, dims):
            result = both(
                lambda: d.diagonal(offset, dim1, dim2), lambda: t.diagonal(offset, dim1, dim2)
            )
            if result:
                check_view(*result, d, t)
        check_view(d.diagonal(), t.diagonal(), d, t)

    @pytest.mark.parametrize("shape", [(), (6,), (1,), (3, 5), (2, 3, 4), (2, 1, 4)])
    def test_unfold(self, shape, device):
        d, t = strided_pair(random.Random(52), shape, device=device)
        for dim in range(-max(len(shape), 1), max(len(shape), 1)):
            n = shape[dim] if shape else 1
            for size, step in itertools.product(range(n + 2), range(4)):
                result = both(lambda: d.unfold(dim, size, step), lambda: t.unfold(dim, size, step))
                if result:
                    check_view(*result, d, t)

    def test_gauntlet(self, device):
        chains(53, OPS_AS_STRIDED, device, count=250)


class TestL12ExpandBroadcast:
    lesson = "dyad-expand-broadcast"

    def test_broadcast_shapes(self):
        rng = random.Random(60)
        for _ in range(300):
            shapes = [
                tuple(rng.choice([0, 1, 1, 2, 3]) for _ in range(rng.randint(0, 3)))
                for _ in range(rng.randint(1, 3))
            ]
            result = both(
                lambda: dd.broadcast_shapes(*shapes), lambda: torch.broadcast_shapes(*shapes)
            )
            if result:
                assert result[0] == tuple(result[1])
        assert dd.broadcast_shapes((2, 1), 3, ()) == (2, 3)

    @pytest.mark.parametrize("shape", SHAPES)
    def test_expand(self, shape, device):
        rng = random.Random(61)
        d, t = strided_pair(rng, shape, device=device)
        for _ in range(40):
            apply = op_expand(rng, d)
            result = both(lambda: apply(d), lambda: apply(t))
            if result:
                check_view(*result, d, t)
        sizes = [2, *shape]
        check_view(d.expand(sizes), t.expand(sizes), d, t)
        check_view(dd.broadcast_to(d, sizes), torch.broadcast_to(t, sizes), d, t)

    def test_expand_errors(self, device):
        d, t = pair(random.Random(62), (2, 3, 4), device=device)
        for sizes in [(2, 3, 5), (3, 4), (-1, 2, 3, 4), (2, 3, -2), (4, 3, 4)]:
            assert both(lambda: d.expand(*sizes), lambda: t.expand(*sizes)) is None

    def test_broadcast_tensors(self, device):
        rng = random.Random(63)
        a, ta = pair(rng, (3, 1), device=device)
        b, tb = strided_pair(rng, (2, 1, 4), dd.int64, device)
        c, tc = pair(rng, (), device=device)
        for got, want, root, troot in zip(
            dd.broadcast_tensors(a, b, c),
            torch.broadcast_tensors(ta, tb, tc),
            (a, b, c),
            (ta, tb, tc),
        ):
            check_view(got, want, root, troot)
        bad, tbad = pair(rng, (5,), device=device)
        assert (
            both(
                lambda: dd.broadcast_tensors(a, bad, b),
                lambda: torch.broadcast_tensors(ta, tbad, tb),
            )
            is None
        )

    def test_a_negative_size_in_broadcast_shapes(self):
        """ValueError where the size meets only 1s, RuntimeError where it meets another size."""
        cases = [
            ((-1,),), (-1,), ((-2, 3),), ((1,), (-1,)), ((-1,), (2,)), ((-1,), (-1,)),
            ((2,), (-1,)), ((4, 2), (-3, 1)), ((1, 2), (-3, 1)), ((-1, 2), (3, 1)),
            ((3, -1), (3, 1)), ((4, 1), (3, -1)), ((4, 5), (3, -1)), ((0,), (-1,)),
            ((), (-1,)), ((2,), (1,), (-1,)), ((1,), (1,), (-4, 1)),
        ]  # fmt: skip
        for shapes in cases:
            with pytest.raises((ValueError, RuntimeError)) as torch_error:
                torch.broadcast_shapes(*shapes)
            with pytest.raises((ValueError, RuntimeError)) as dyad_error:
                dd.broadcast_shapes(*shapes)
            assert type(dyad_error.value) is type(torch_error.value), shapes
        rng = random.Random(65)
        for _ in range(300):
            shapes = [
                tuple(rng.choice([-2, -1, 0, 1, 1, 2, 3]) for _ in range(rng.randint(0, 3)))
                for _ in range(rng.randint(1, 3))
            ]
            result = both(
                lambda: dd.broadcast_shapes(*shapes), lambda: torch.broadcast_shapes(*shapes)
            )
            if result:
                assert result[0] == tuple(result[1])

    def test_broadcast_to_takes_a_tuple_or_a_list(self, device):
        d, t = pair(random.Random(66), (3,), device=device)
        for size in (3, None, 3.0, "3"):
            with pytest.raises(TypeError):
                torch.broadcast_to(t, size)
            with pytest.raises(TypeError):
                dd.broadcast_to(d, size)
        for size in ((3,), [2, 3], (2, -1), ()):
            result = both(lambda: dd.broadcast_to(d, size), lambda: torch.broadcast_to(t, size))
            if result:
                check_view(*result, d, t)

    def test_sizes_are_ints(self, device):
        """A float or a bool among the sizes raises TypeError, as in PyTorch."""
        d, t = pair(random.Random(67), (1, 3), device=device)
        for call in (
            lambda m, x: x.expand(2.0, 3),
            lambda m, x: x.expand((2.0, 3)),
            lambda m, x: x.expand(2, 3.0),
            lambda m, x: x.expand(True, 3),
            lambda m, x: x.expand((True, 3)),
            lambda m, x: x.expand(2, "3"),
            lambda m, x: x.expand(),
            lambda m, x: m.broadcast_to(x, (2.0, 3)),
        ):
            with pytest.raises(TypeError):
                call(torch, t)
            with pytest.raises(TypeError):
                call(dd, d)
        two, ttwo = dd.tensor(2, device=device), torch.tensor(2)
        check_view(d.expand(two, 3), t.expand(ttwo, 3), d, t)  # a 0-d int64 tensor is an int

    def test_random_chains(self, device):
        chains(64, OPS_EXPAND, device)


class TestL13ViewReshape:
    lesson = "dyad-view-reshape"

    def test_the_documented_cases(self, device):
        d, t = dd.arange(24, device=device), torch.arange(24)
        a, ta = d.view(2, 3, 4), t.view(2, 3, 4)
        swapped, tswapped = a.transpose(0, 1), ta.transpose(0, 1)
        check_view(swapped.view(3, 2, 2, 2), tswapped.view(3, 2, 2, 2), d, t)
        assert swapped.view(3, 2, 2, 2).stride() == (4, 12, 2, 1)
        stepped, tstepped = a[:, :, ::2], ta[:, :, ::2]
        check_view(stepped.view(6, 2), tstepped.view(6, 2), d, t)
        assert both(lambda: swapped.view(3, 8), lambda: tswapped.view(3, 8)) is None
        copy = swapped.reshape(3, 8)
        check(copy, tswapped.reshape(3, 8))
        fresh(copy)
        rows, trows = a[:, ::2, :], ta[:, ::2, :]
        assert both(lambda: rows.view(2, 8), lambda: trows.view(2, 8)) is None
        check_view(rows.view(2, 2, 2, 2), trows.view(2, 2, 2, 2), d, t)

    def test_view_rule_on_random_layouts(self, device):
        """On non-contiguous inputs ``view`` gives PyTorch's strides or both refuse."""
        rng = random.Random(70)
        refused = 0
        for _ in range(400):
            d, t = pair(rng, rng.choice(SHAPES + SHAPES_4D), device=device)
            d, t = run_chain(rng, OPS_EXPAND, d, t, steps=3)
            shape = factor(rng, d.numel())
            result = both(lambda: d.view(shape), lambda: t.view(shape))
            refused += result is None
            if result:
                check_view(*result, d, t)
            result = both(lambda: d.reshape(shape), lambda: t.reshape(shape))
            if result:
                check_view(*result, d, t)
                if not same_storage(result[1], t):
                    fresh(result[0])
        assert refused > 40

    def test_errors_and_edges(self, device):
        d, t = pair(random.Random(71), (2, 3, 4), device=device)
        for shape in [(5, 5), (-1, 5), (-1, -1), (-2, 12), (24, 1, -1), (1, 24), (-1,), ()]:
            for call in (lambda x: x.view(*shape), lambda x: x.reshape(*shape)):
                result = both(lambda: call(d), lambda: call(t))
                if result:
                    check_view(*result, d, t)
        zero, tzero = dd.zeros(0, 3, device=device), torch.zeros(0, 3)
        for shape in [(3, 0), (0, 3), (-1, 0), (0, 5, 2), (-1, 3), (0,)]:
            result = both(lambda: zero.view(shape), lambda: tzero.view(shape))
            if result:
                check_view(*result, zero, tzero)
        check_view(zero[:, ::2].view(0, 2), tzero[:, ::2].view(0, 2), zero, tzero)
        scalar, tscalar = pair(random.Random(72), (), device=device)
        check_view(scalar.view(1, 1), tscalar.view(1, 1), scalar, tscalar)
        check_view(scalar.view(1, 1).view(()), tscalar.view(1, 1).view(()), scalar, tscalar)
        check_view(scalar.reshape(-1), tscalar.reshape(-1), scalar, tscalar)

    @pytest.mark.parametrize("shape", SHAPES + SHAPES_4D)
    def test_flatten_unflatten(self, shape, device):
        rng = random.Random(73)
        for d, t in layouts(rng, shape, device=device):
            dims = range(-max(len(shape), 1), max(len(shape), 1))
            for i, j in itertools.product(dims, dims):
                result = both(lambda: d.flatten(i, j), lambda: t.flatten(i, j))
                if result:
                    check_view(*result, d, t)
                    assert (result[0] is d) == (result[1] is t)
            check_view(d.flatten(), t.flatten(), d, t)
            for _ in range(10):
                apply = op_unflatten(rng, d)
                result = both(lambda: apply(d), lambda: apply(t))
                if result:
                    check_view(*result, d, t)
        d, t = pair(rng, (2, 3, 4), device=device)
        assert both(lambda: d.unflatten(2, (3, 2)), lambda: t.unflatten(2, (3, 2))) is None

    def test_unflatten_refuses_empty_sizes(self, device):
        """No sizes raise RuntimeError, also on an axis of size 1 and before `dim` is checked."""
        d, t = pair(random.Random(74), (2, 1, 4), device=device)
        scalar, tscalar = pair(random.Random(74), (), device=device)
        for call in (
            lambda x: x.unflatten(1, ()),
            lambda x: x.unflatten(1, []),
            lambda x: x.unflatten(0, ()),
            lambda x: x.unflatten(-1, ()),
            lambda x: x.unflatten(5, ()),
        ):
            for mine, theirs in ((d, t), (scalar, tscalar)):
                with pytest.raises(RuntimeError, match="sizes must be non-empty"):
                    call(theirs)
                with pytest.raises(RuntimeError, match="sizes must be non-empty"):
                    call(mine)
        check_view(d.unflatten(1, (1,)), t.unflatten(1, (1,)), d, t)
        check_view(d.unflatten(1, (-1, 1)), t.unflatten(1, (-1, 1)), d, t)

    def test_flatten_checks_the_dims_of_a_0d_tensor(self, device):
        d, t = pair(random.Random(75), (), device=device)
        for dims in itertools.product(range(-3, 3), repeat=2):
            result = both(lambda: d.flatten(*dims), lambda: t.flatten(*dims))
            if result:
                check_view(*result, d, t)
        for dims in [(1, 0), (0, 1), (1, 1), (2, 0), (-2, 0)]:
            with pytest.raises(IndexError) as torch_error:
                t.flatten(*dims)
            with pytest.raises(IndexError) as dyad_error:
                d.flatten(*dims)
            assert str(dyad_error.value) == str(torch_error.value)

    def test_sizes_are_ints(self, device):
        """A float or a bool among the sizes raises TypeError, as in PyTorch."""
        d, t = pair(random.Random(76), (2, 3, 4), device=device)
        for call in (
            lambda x: x.view(2.0, 12),
            lambda x: x.view((2.0, 12)),
            lambda x: x.view(2, 12.0),
            lambda x: x.view(True, 24),
            lambda x: x.view((True, 24)),
            lambda x: x.view(),
            lambda x: x.view(None),
            lambda x: x.reshape(2.0, 12),
            lambda x: x.reshape((2.0, 12)),
            lambda x: x.reshape((True, 24)),
            lambda x: x.reshape(),
            lambda x: x.unflatten(0, (2.0, 1)),
        ):
            with pytest.raises(TypeError):
                call(t)
            with pytest.raises(TypeError):
                call(d)
        two, ttwo = dd.tensor(2, device=device), torch.tensor(2)
        check_view(d.view(two, 12), t.view(ttwo, 12), d, t)  # a 0-d int64 tensor is an int
        # PyTorch reads a bool after the first size as 0 or 1.
        check_view(d.view(24, True), t.view(24, True), d, t)
        check_view(d.reshape((24, True)), t.reshape((24, True)), d, t)

    def test_gauntlet(self, device):
        chains(74, OPS_VIEW, device, count=250)


def scalar_or_tensor_operands(rng, device):
    """Operands for promotion tests: tensors of every dtype with and without axes, and scalars."""
    operands = []
    for dtype in DTYPES:
        operands.append(pair(rng, (3,), dtype, device))
        operands.append(pair(rng, (), dtype, device))
    return operands + [(True, True), (2, 2), (1.5, 1.5)]


class TestL14Dtypes:
    lesson = "dyad-dtypes"

    def test_dtype_objects(self):
        assert [d.itemsize for d in DTYPES] == [4, 8, 8, 1]
        assert [d.typecode for d in DTYPES] == ["f", "d", "q", "B"]
        assert dd.float32.is_floating_point and not dd.int64.is_floating_point

    @pytest.mark.parametrize("source", DTYPES)
    @pytest.mark.parametrize("target", DTYPES)
    def test_to(self, source, target, device):
        rng = random.Random(80)
        for d, t in layouts(rng, (3, 5), source, device) + [pair(rng, (), source, device)]:
            got = d.to(target)
            check(got, t.to(TORCH[target]), exact=True)
            assert (got is d) == (source is target)
            if source is not target:
                fresh(got)
        d, t = dd.tensor([-1.7, 2.9, 0.0, 0.4], dtype=source, device=device), None
        t = torch.tensor([-1.7, 2.9, 0.0, 0.4], dtype=TORCH[source])
        check(d.float(), t.float(), exact=True)
        check(d.double(), t.double(), exact=True)
        check(d.long(), t.long(), exact=True)
        check(d.bool(), t.bool(), exact=True)

    def test_float32_rounds_on_store(self, device):
        d = dd.tensor([0.1, 1 / 3], dtype=dd.float64, device=device)
        t = torch.tensor([0.1, 1 / 3], dtype=torch.float64)
        check(d.float(), t.float(), exact=True)
        check(d.float().double(), t.float().double(), exact=True)
        assert d.float().double().tolist() != d.tolist()

    def test_result_type(self, device):
        operands = scalar_or_tensor_operands(random.Random(81), device)
        for (a, ta), (b, tb) in itertools.product(operands, repeat=2):
            assert TORCH[dd.result_type(a, b)] == torch.result_type(ta, tb), (ta, tb)
        a, b, c = operands[4][0], operands[1][0], 1.5  # int64 (3,), 0-d float32, float
        assert dd.result_type(a, b, c) is dd.float32 and dd.result_type(a) is dd.int64


ARITHMETIC = ["add", "sub", "mul", "div", "pow", "maximum", "minimum"]
COMPARISONS = ["eq", "ne", "lt", "le", "gt", "ge", "logical_and", "logical_or", "logical_xor"]
BINARY = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "div": lambda a, b: a / b,
    "pow": lambda a, b: a**b,
    "eq": lambda a, b: a == b,
    "ne": lambda a, b: a != b,
    "lt": lambda a, b: a < b,
    "le": lambda a, b: a <= b,
    "gt": lambda a, b: a > b,
    "ge": lambda a, b: a >= b,
    "maximum": lambda a, b: a.maximum(b),
    "minimum": lambda a, b: a.minimum(b),
    "logical_and": lambda a, b: a.logical_and(b),
    "logical_or": lambda a, b: a.logical_or(b),
    "logical_xor": lambda a, b: a.logical_xor(b),
}
UNARY = {
    "neg": lambda a: -a,
    "abs": lambda a: a.abs(),
    "exp": lambda a: a.exp(),
    "log": lambda a: a.log(),
    "sqrt": lambda a: a.sqrt(),
    "tanh": lambda a: a.tanh(),
    "logical_not": lambda a: a.logical_not(),
}
BROADCASTS = [
    ((3, 4), (3, 4)),
    ((2, 3, 4), (4,)),
    ((3, 1), (1, 4)),
    ((2, 1, 4), (3, 1)),
    ((), (3,)),
]
BROADCASTS += [((1,), (2, 3, 1)), ((), ()), ((0, 3), (1,)), ((2, 3), (3, 2))]


def result_ok(result):
    if result:
        check(*result)
        fresh(result[0])


EDGES = [0.0, -0.0, 1.0, -1.0, 1000.0, -1000.0, float("inf"), float("-inf"), float("nan"), 0.5]


def broadcasting(op, device):
    rng = random.Random(91)
    for left, right in BROADCASTS:
        if 0 in left:
            (a, ta), (b, tb) = (
                (dd.zeros(left, device=device), torch.zeros(left)),
                pair(rng, right, device=device),
            )
        else:
            (a, ta), (b, tb) = (
                strided_pair(rng, left, device=device),
                strided_pair(rng, right, dd.int64, device),
            )
        result_ok(both(lambda: op(a, b), lambda: op(ta, tb)))
        result_ok(both(lambda: op(b, a), lambda: op(tb, ta)))


def scalars_and_reflected(op, device):
    rng = random.Random(92)
    for dtype in DTYPES:
        for a, ta in layouts(rng, (3, 5), dtype, device) + [pair(rng, (), dtype, device)]:
            for scalar in (2, 1.5, True, -1, 0, 0.0):
                result_ok(both(lambda: op(a, scalar), lambda: op(ta, scalar)))
                result_ok(both(lambda: op(scalar, a), lambda: op(scalar, ta)))


def unary(op, device):
    rng = random.Random(94)
    for dtype in DTYPES:
        for a, ta in layouts(rng, (2, 3, 4), dtype, device) + [pair(rng, (), dtype, device)]:
            result_ok(both(lambda: op(a), lambda: op(ta)))


class TestL15Elementwise:
    lesson = "dyad-elementwise"

    @pytest.mark.parametrize("name", ARITHMETIC)
    def test_binary_dtypes_and_layouts(self, name, device):
        op = BINARY[name]
        rng = random.Random(90)
        for left, right in itertools.product(DTYPES, repeat=2):
            for (a, ta), (b, tb) in zip(
                layouts(rng, (2, 1, 4), left, device), layouts(rng, (3, 1), right, device)
            ):
                result_ok(both(lambda: op(a, b), lambda: op(ta, tb)))

    @pytest.mark.parametrize("name", ["add", "mul", "maximum"])
    def test_broadcasting(self, name, device):
        broadcasting(BINARY[name], device)

    @pytest.mark.parametrize("name", ["add", "sub", "mul", "div", "pow"])
    def test_scalars_and_reflected_operands(self, name, device):
        scalars_and_reflected(BINARY[name], device)

    def test_zero_dim_tensors_do_not_widen(self, device):
        for (a, ta), (b, tb) in itertools.product(
            scalar_or_tensor_operands(random.Random(93), device), repeat=2
        ):
            if isinstance(a, dd.Tensor) or isinstance(b, dd.Tensor):
                result_ok(both(lambda: a + b, lambda: ta + tb))
                result_ok(both(lambda: a / b, lambda: ta / tb))

    @pytest.mark.parametrize("name", ["neg", "abs", "exp", "log", "sqrt", "tanh"])
    def test_unary(self, name, device):
        unary(UNARY[name], device)

    def test_edges_of_the_domain(self, device):
        for dtype in FLOATS:
            a, ta = (
                dd.tensor(EDGES, dtype=dtype, device=device),
                torch.tensor(EDGES, dtype=TORCH[dtype]),
            )
            for name in ("neg", "abs", "exp", "log", "sqrt", "tanh"):
                op = UNARY[name]
                result_ok(both(lambda: op(a), lambda: op(ta)))
            b, tb = a.view(-1, 1), ta.view(-1, 1)
            for name in ("add", "sub", "mul", "div", "maximum", "minimum", "pow"):
                op = BINARY[name]
                result_ok(both(lambda: op(a, b), lambda: op(ta, tb)))
        i, ti = dd.tensor([0, 1, -1, 2, -2], device=device), torch.tensor([0, 1, -1, 2, -2])
        result_ok(both(lambda: i / 0, lambda: ti / 0))
        result_ok(both(lambda: i**-1, lambda: ti**-1))
        result_ok(both(lambda: i ** i.view(-1, 1), lambda: ti ** ti.view(-1, 1)))
        result_ok(both(lambda: 2**i, lambda: 2**ti))

    def test_int64_overflow_wraps(self, device):
        """An int64 result out of range wraps around modulo 2**64, as PyTorch's does."""
        big = [2**62, -(2**62), 3, -(2**63), 2**63 - 1]
        a, ta = dd.tensor(big, device=device), torch.tensor(big)
        e, te = dd.tensor([64, 41, 63, 2, 3], device=device), torch.tensor([64, 41, 63, 2, 3])
        for op in (
            lambda x, y: x + x,
            lambda x, y: x * 4,
            lambda x, y: x * x,
            lambda x, y: x - x.view(-1, 1),
            lambda x, y: x + 1,
            lambda x, y: 1 - x,
            lambda x, y: -x,
            lambda x, y: x.abs(),
            lambda x, y: x**3,
            lambda x, y: (x * 0 + 3) ** y,
            lambda x, y: 2**y,
            lambda x, y: (x * 0 - 3) ** y,
        ):
            d, t = op(a, e), op(ta, te)
            check(d, t, exact=True)
        assert (a + a).tolist()[0] == -(2**63)
        assert dd._wrap_int64(2**63) == -(2**63) and dd._wrap_int64(-(2**63) - 1) == 2**63 - 1
        assert dd._wrap_int64(5) == 5 and dd._wrap_int64(3 * 2**64 - 7) == -7

    def test_bool_plus_python_bool_stays_bool(self, device):
        b, tb = dd.tensor([True, False], device=device), torch.tensor([True, False])
        for op in (lambda x: x + True, lambda x: True + x, lambda x: x + x, lambda x: x + False):
            check(op(b), op(tb))
            check(op(b).long(), op(tb).long())

    def test_other_operand_types(self, device):
        a, ta = pair(random.Random(96), (4,), device=device)
        assert both(lambda: a + [1.0, 2.0, 3.0, 4.0], lambda: ta + [1.0, 2.0, 3.0, 4.0]) is None
        assert both(lambda: a.maximum(2.0), lambda: ta.maximum(2.0)) is None
        assert both(lambda: dd.minimum(a, 2.0), lambda: torch.minimum(ta, 2.0)) is None

    def test_shape_mismatch(self, device):
        rng = random.Random(98)
        (a, ta), (b, tb) = pair(rng, (2, 3), device=device), pair(rng, (3, 2), device=device)
        for name in ARITHMETIC:
            op = BINARY[name]
            assert both(lambda: op(a, b), lambda: op(ta, tb)) is None

    def test_kernels_take_any_layout(self, device):
        """The two kernels called directly: every operand is walked by its own strides."""
        rng = random.Random(99)
        dev = dd._find_device(device)
        (a, ta), (b, tb) = strided_pair(rng, (3, 4), device=device), pair(rng, (4,), device=device)
        root, troot = pair(rng, (7, 9), device=device)
        out, tout = root[1::2, 1::2], troot[1::2, 1::2]
        dev.binary("sub", out._operand(), a._operand(), b.expand(3, 4)._operand())
        tout.copy_(ta - tb)
        check(root, troot)
        dev.unary("neg", out._operand(), a._operand())
        tout.copy_(-ta)
        check(root, troot)
        dev.binary("mul", out._operand(), out._operand(), a._operand())  # dst is also an input
        tout.mul_(ta)
        check(root, troot)


class TestL16Comparisons:
    lesson = "dyad-comparisons"

    @pytest.mark.parametrize("name", COMPARISONS)
    def test_binary_dtypes_and_layouts(self, name, device):
        op = BINARY[name]
        rng = random.Random(90)
        for left, right in itertools.product(DTYPES, repeat=2):
            for (a, ta), (b, tb) in zip(
                layouts(rng, (2, 1, 4), left, device), layouts(rng, (3, 1), right, device)
            ):
                result_ok(both(lambda: op(a, b), lambda: op(ta, tb)))

    @pytest.mark.parametrize("name", ["lt", "logical_or"])
    def test_broadcasting(self, name, device):
        broadcasting(BINARY[name], device)

    @pytest.mark.parametrize("name", ["eq", "ne", "lt", "le", "gt", "ge"])
    def test_scalars_and_reflected_operands(self, name, device):
        scalars_and_reflected(BINARY[name], device)

    @pytest.mark.parametrize("name", ["logical_not"])
    def test_unary(self, name, device):
        unary(UNARY[name], device)

    def test_edges_of_the_domain(self, device):
        for dtype in FLOATS:
            a, ta = (
                dd.tensor(EDGES, dtype=dtype, device=device),
                torch.tensor(EDGES, dtype=TORCH[dtype]),
            )
            result_ok(both(lambda: a.logical_not(), lambda: ta.logical_not()))
            b, tb = a.view(-1, 1), ta.view(-1, 1)
            for name in COMPARISONS:
                op = BINARY[name]
                result_ok(both(lambda: op(a, b), lambda: op(ta, tb)))

    def test_masks(self, device):
        rng = random.Random(95)
        (a, ta), (b, tb) = (
            pair(rng, (3, 5), dd.bool, device),
            strided_pair(rng, (3, 5), dd.bool, device),
        )
        for op in (lambda x, y: x & y, lambda x, y: x | y, lambda x, y: x ^ y, lambda x, y: ~x):
            result_ok(both(lambda: op(a, b), lambda: op(ta, tb)))
        f, tf = pair(rng, (3, 5), device=device)
        assert both(lambda: f & f, lambda: tf & tf) is None
        # A Python bool on either side of a bool tensor, as in PyTorch.
        for flag in (True, False):
            for op in (
                lambda x, y: x & y,
                lambda x, y: y & x,
                lambda x, y: x | y,
                lambda x, y: y | x,
                lambda x, y: x ^ y,
                lambda x, y: y ^ x,
            ):
                result_ok(both(lambda: op(a, flag), lambda: op(ta, flag)))
                result_ok(both(lambda: op(b, flag), lambda: op(tb, flag)))
        # dyad has no bitwise operators on integers: an int operand raises (PyTorch computes).
        for other in (1, 2.0, f, None):
            for op in (lambda x, y: x & y, lambda x, y: x | y, lambda x, y: x ^ y):
                with pytest.raises((RuntimeError, TypeError)):
                    op(a, other)
        with pytest.raises(RuntimeError):
            _ = 1 & a
        with pytest.raises(RuntimeError):
            _ = ~f

    def test_logical_methods_take_a_tensor(self, device):
        a, ta = pair(random.Random(96), (4,), device=device)
        for name in ("logical_and", "logical_or", "logical_xor"):
            for other in (2, 2.5, True, None, [1.0, 0.0, 1.0, 0.0]):
                with pytest.raises(TypeError):
                    getattr(ta, name)(other)
                with pytest.raises(TypeError):
                    getattr(a, name)(other)

    def test_other_operand_types(self, device):
        a, ta = pair(random.Random(96), (4,), device=device)
        assert (a == None) is False and (a == "x") is False
        assert (a != None) is True
        assert {a: 1}[a] == 1
        assert both(lambda: a < [1.0, 2.0, 3.0, 4.0], lambda: ta < [1.0, 2.0, 3.0, 4.0]) is None

    def test_shape_mismatch(self, device):
        rng = random.Random(98)
        (a, ta), (b, tb) = pair(rng, (2, 3), device=device), pair(rng, (3, 2), device=device)
        for name in COMPARISONS:
            op = BINARY[name]
            assert both(lambda: op(a, b), lambda: op(ta, tb)) is None


class TestL17Masks:
    lesson = "dyad-masks"

    def test_where(self, device):
        rng = random.Random(97)
        operands = scalar_or_tensor_operands(rng, device)
        operands += [
            strided_pair(rng, (2, 1, 3), dd.float32, device),
            strided_pair(rng, (4, 1), dd.int64, device),
        ]
        c, tc = strided_pair(rng, (4, 3), dd.bool, device)
        for (a, ta), (b, tb) in itertools.product(operands, repeat=2):
            result_ok(both(lambda: dd.where(c, a, b), lambda: torch.where(tc, ta, tb)))
        a, ta = operands[0]
        assert both(lambda: dd.where(a, a, a), lambda: torch.where(ta, ta, ta)) is None
        bad, tbad = pair(rng, (5,), dd.bool, device)
        assert both(lambda: dd.where(bad, a, a), lambda: torch.where(tbad, ta, ta)) is None

    def test_where_kernel_takes_any_layout(self, device):
        rng = random.Random(89)
        dev = dd._find_device(device)
        (a, ta), (b, tb) = strided_pair(rng, (3, 4), device=device), pair(rng, (4,), device=device)
        c, tc = strided_pair(rng, (3, 4), dd.bool, device)
        root, troot = pair(rng, (7, 9), device=device)
        out, tout = root[1::2, 1::2], troot[1::2, 1::2]
        dev.where(out._operand(), c._operand(), a._operand(), b.expand(3, 4)._operand())
        tout.copy_(torch.where(tc, ta, tb))
        check(root, troot)

    def test_masked_fill_and_nonzero(self, device):
        rng = random.Random(139)
        for shape in SHAPES:
            for dtype in DTYPES:
                d, t = strided_pair(rng, shape, dtype, device)
                mask, tmask = strided_pair(rng, shape, dd.bool, device)
                for value in (-1.0, 2.7, 3, True):
                    result_ok((d.masked_fill(mask, value), t.masked_fill(tmask, value)))
                result_ok((d.nonzero(), t.nonzero()))
        d, t = pair(rng, (2, 3), device=device)
        (row, trow), (wide, twide) = (
            pair(rng, (3,), dd.bool, device),
            pair(rng, (2, 2, 3), dd.bool, device),
        )
        result_ok((d.masked_fill(row, 9), t.masked_fill(trow, 9)))
        result_ok((d.masked_fill(wide, 9), t.masked_fill(twide, 9)))
        assert both(lambda: d.masked_fill(d, 1.0), lambda: t.masked_fill(t, 1.0)) is None
        # A value tensor must be 0-d: one element with an axis is refused too.
        for data in (5.0, [5.0], [[5.0]], [5.0, 6.0, 7.0]):
            value, tvalue = dd.tensor(data, device=device), torch.tensor(data)
            result = both(lambda: d.masked_fill(row, value), lambda: t.masked_fill(trow, tvalue))
            assert (result is None) == (tvalue.dim() > 0)
            result_ok(result)
        result_ok((dd.zeros(3, device=device).nonzero(), torch.zeros(3).nonzero()))


INPLACE = {
    "add_": lambda a, b: a.add_(b),
    "sub_": lambda a, b: a.sub_(b),
    "mul_": lambda a, b: a.mul_(b),
    "div_": lambda a, b: a.div_(b),
    "copy_": lambda a, b: a.copy_(b),
    "iadd": lambda a, b: a.__iadd__(b),
    "isub": lambda a, b: a.__isub__(b),
    "imul": lambda a, b: a.__imul__(b),
    "itruediv": lambda a, b: a.__itruediv__(b),
}


def inplace_ok(result, d, t, root_d, root_t):
    """An in-place call returned its receiver, and the storage and version match PyTorch's."""
    if result:
        assert result[0] is d and result[1] is t
        check(d, t)
        check(root_d, root_t)
    assert root_d._version == root_t._version


class TestL18Overlap:
    lesson = "dyad-overlap"

    def layouts_of_one_storage(self, rng, device):
        """Random views of one storage, as (dyad, torch) pairs: slices, steps, permutations,
        expanded axes, and overlapping windows."""
        root, troot = pair(rng, (6, 6), device=device)
        views = []
        for _ in range(4):
            if rng.random() < 0.5:
                # A dense block of nine cells, or a row of them, read in either order.
                k = rng.randint(0, 27)
                d, t = root.view(36)[k : k + 9], troot.view(36)[k : k + 9]
                if rng.random() < 0.8:
                    d, t = d.view(3, 3), t.view(3, 3)
                    if rng.random() < 0.4:
                        d, t = d.mT, t.mT
                views.append((d, t))
                continue
            i, j = rng.randint(0, 3), rng.randint(0, 3)
            step = rng.choice([1, 1, 2])
            index = (slice(i, i + 3 * step, step), slice(j, j + 3))
            if step == 2:
                index = (slice(i % 2, i % 2 + 6, 2), slice(j, j + 3))
            d, t = root[index], troot[index]
            kind = rng.random()
            if kind < 0.25:
                d, t = d.permute(1, 0), t.permute(1, 0)
            elif kind < 0.4:
                d, t = d[:1].expand(3, 3), t[:1].expand(3, 3)
            elif kind < 0.5:
                d, t = d[:, :1].expand(3, 4), t[:, :1].expand(3, 4)
            elif kind < 0.6:
                d, t = d[0].unfold(0, 2, 1), t[0].unfold(0, 2, 1)
            elif kind < 0.65:
                d, t = d[1, 1], t[1, 1]
            views.append((d, t))
        return views

    def test_non_overlapping_and_dense(self, device):
        """True exactly when the elements fill one block of storage, each cell once."""
        rng = random.Random(170)
        seen = set()
        for _ in range(200):
            views = self.layouts_of_one_storage(rng, device)
            for d, _ in views:
                cells = list(dd.strided_positions(d._operand()))
                dense = len(set(cells)) == len(cells) == max(cells) - min(cells) + 1
                assert dd._is_non_overlapping_and_dense(d) is dense, (d.shape, d.stride())
                seen.add(dense)
        assert seen == {True, False}

    def test_a_tensor_with_no_elements_is_dense(self, device):
        """PyTorch calls every tensor with no elements contiguous, and so dense."""
        storage = dd.zeros(20, device=device)._storage
        for shape, strides in [((0, 3), (5, 1)), ((0, 3), (5, 2)), ((0, 3), (0, 0)), ((3, 0), (0, 5)), ((0,), (0,))]:
            d = dd.Tensor(storage, shape, strides)
            t = torch.zeros(20).as_strided(shape, strides)
            assert torch._debug_has_internal_overlap(t) == 0  # 0 is "no overlap"
            assert dd._is_non_overlapping_and_dense(d) is True
            assert dd._check_no_internal_overlap(d) is None
            other = dd.Tensor(storage, (2, 3), (3, 1))
            assert dd._check_no_partial_overlap(d, other) is None
            assert dd._check_no_partial_overlap(other, d) is None

    def test_internal_overlap_is_what_pytorch_refuses(self, device):
        rng = random.Random(171)
        refused = 0
        for _ in range(200):
            views = self.layouts_of_one_storage(rng, device)
            for d, t in views:
                expected = torch._debug_has_internal_overlap(t) == 1
                result = both(
                    lambda: dd._check_no_internal_overlap(d),
                    lambda: t.add_(1) if expected else t.clone(),
                )
                assert (result is None) == expected, (d.shape, d.stride())
                refused += expected
        assert refused > 20

    def test_partial_overlap_is_what_pytorch_refuses(self, device):
        rng = random.Random(172)
        refused = allowed = 0
        for _ in range(200):
            views = self.layouts_of_one_storage(rng, device)
            for (a, ta), (b, tb) in itertools.permutations(views, 2):
                if a.shape != b.shape or torch._debug_has_internal_overlap(ta) == 1:
                    continue
                try:
                    ta.clone().copy_(tb)  # the shapes agree
                    ta.copy_(tb)
                    wanted = False
                except RuntimeError:
                    wanted = True
                try:
                    dd._check_no_partial_overlap(a, b)
                    got = False
                except RuntimeError:
                    got = True
                assert got is wanted, (a.shape, a.stride(), a.storage_offset(), b.stride())
                refused += wanted
                allowed += not wanted
            for a, _ in views:
                assert dd._check_no_partial_overlap(a, a) is None
                other = pair(rng, tuple(a.shape), device=device)[0]
                assert dd._check_no_partial_overlap(a, other) is None  # another storage
        assert refused > 20 and allowed > 20


class TestL19Inplace:
    lesson = "dyad-inplace"

    @pytest.mark.parametrize("name", INPLACE)
    def test_dtypes_layouts_and_versions(self, name, device):
        op = INPLACE[name]
        rng = random.Random(100)
        for left, right in itertools.product(DTYPES, repeat=2):
            for source_shape in [(3, 4), (4,), (1,), ()]:
                root, troot = pair(rng, (7, 9), left, device)
                d, t = root[1::2, 1::2].mT, troot[1::2, 1::2].mT  # shape (4, 3) -> use (3, 4)
                d, t = d.mT, t.mT
                b, tb = strided_pair(rng, source_shape, right, device)
                inplace_ok(both(lambda: op(d, b), lambda: op(t, tb)), d, t, root, troot)
            if name != "copy_":
                for scalar in (2, 1.5, True):
                    d, t = pair(rng, (3, 4), left, device)
                    inplace_ok(both(lambda: op(d, scalar), lambda: op(t, scalar)), d, t, d, t)

    def test_augmented_operators_keep_the_tensor(self, device):
        d, t = pair(random.Random(101), (3, 4), device=device)
        other, tother = pair(random.Random(108), (4,), device=device)
        alias, view = d, d[1]
        d += 1
        d -= other
        d *= 3
        d /= 2
        t += 1
        t -= tother
        t *= 3
        t /= 2
        assert d is alias
        check(d, t)
        assert d._version == t._version == view._version == 4

    def test_fill_and_zero(self, device):
        rng = random.Random(102)
        for dtype in DTYPES:
            root, troot = pair(rng, (5, 7), dtype, device)
            d, t = root[::2, 1::3], troot[::2, 1::3]
            for value in (2.7, 3, True):
                inplace_ok(both(lambda: d.fill_(value), lambda: t.fill_(value)), d, t, root, troot)
            inplace_ok(both(lambda: d.zero_(), lambda: t.zero_()), d, t, root, troot)
            scalar, tscalar = dd.tensor(3, device=device), torch.tensor(3)
            inplace_ok(both(lambda: d.fill_(scalar), lambda: t.fill_(tscalar)), d, t, root, troot)
            assert both(lambda: d.fill_(root[0]), lambda: t.fill_(troot[0])) is None

    def test_shape_and_cast_refusals(self, device):
        rng = random.Random(103)
        (d, t), (wide, twide) = pair(rng, (3,), device=device), pair(rng, (2, 3), device=device)
        (i, ti), (b, tb) = pair(rng, (3,), dd.int64, device), pair(rng, (3,), dd.bool, device)
        for op in INPLACE.values():
            assert both(lambda: op(d, wide), lambda: op(t, twide)) is None
        for target, ttarget, other in [(i, ti, 1.5), (i, ti, d), (b, tb, 1), (b, tb, i)]:
            tother = {id(d): t, id(i): ti}.get(id(other), other)
            for name in ("add_", "sub_", "mul_", "div_"):
                op = INPLACE[name]
                inplace_ok(
                    both(lambda: op(target, other), lambda: op(ttarget, tother)),
                    target,
                    ttarget,
                    target,
                    ttarget,
                )
        assert both(lambda: i.div_(2), lambda: ti.div_(2)) is None
        assert both(lambda: b.sub_(b), lambda: tb.sub_(tb)) is None
        inplace_ok(both(lambda: b.add_(b), lambda: tb.add_(tb)), b, tb, b, tb)

    def test_writes_to_expanded_tensors(self, device):
        """PyTorch refuses add_ and copy_ on a tensor with stride 0, and allows fill_."""
        calls = [
            lambda x, y: x.add_(1),
            lambda x, y: x.mul_(y),
            lambda x, y: x.copy_(y),
            lambda x, y: x.__setitem__(slice(None), y),
            lambda x, y: x.fill_(1),
            lambda x, y: x.zero_(),
            lambda x, y: x.__setitem__(0, 1.0),
            lambda x, y: x.__setitem__((0, 1), 1.0),
        ]
        for call in calls:
            for sizes in [(2, 3), (1, 3)]:
                (base, tbase), (y, ty) = (
                    pair(random.Random(104), (3,), device=device),
                    pair(random.Random(105), (3,), device=device),
                )
                d, t = base.expand(*sizes), tbase.expand(*sizes)
                both(lambda: call(d, y), lambda: call(t, ty))
                check(base, tbase)
                assert base._version == tbase._version
        windows, twindows = (
            dd.arange(6.0, device=device).unfold(0, 3, 1),
            torch.arange(6.0).unfold(0, 3, 1),
        )
        check(windows.add_(1), twindows.add_(1))

    def test_partial_overlap(self, device):
        """An input that partly overlaps the output is refused exactly when PyTorch refuses it."""
        rng = random.Random(106)
        refused = 0
        for _ in range(300):
            root, troot = pair(rng, (6, 6), device=device)
            views = []
            for _ in range(2):
                i, j = rng.randint(0, 3), rng.randint(0, 3)
                step = rng.choice([1, 1, 1, 2])
                index = (slice(i, i + 3 * step, step), slice(j, j + 3))
                if step == 2:
                    index = (slice(i % 2, i % 2 + 6, 2), slice(j, j + 3))
                d, t = root[index], troot[index]
                views.append((d.mT, t.mT) if rng.random() < 0.3 else (d, t))
            (a, ta), (b, tb) = views
            if rng.random() < 0.2:
                a, ta, b, tb = root, troot, root.mT, troot.mT
            op = INPLACE[rng.choice(["add_", "mul_", "copy_"])]
            result = both(lambda: op(a, b), lambda: op(ta, tb))
            refused += result is None
            cells_a, cells_b = (set(dd.strided_positions(v._operand())) for v in (a, b))
            same = a.stride() == b.stride() and a.storage_offset() == b.storage_offset()
            if result and (cells_a.isdisjoint(cells_b) or same):
                # Where both libraries let an overlap through, the values depend on the
                # order of the loop, which PyTorch does not define.
                check(root, troot)
            assert root._version == troot._version
        assert 30 < refused < 270
        x, tx = dd.arange(6.0, device=device), torch.arange(6.0)
        for call in (
            lambda v: v[1:].add_(v[:-1]),
            lambda v: v[1:].copy_(v[:-1]),
            lambda v: v.__setitem__(slice(1, None), v[:-1]),
            lambda v: v.add_(v),
            lambda v: v.copy_(v[:]),
            lambda v: v[::2].add_(v[1::2]),
        ):
            both(lambda: call(x), lambda: call(tx))
            check(x, tx)

    def test_assignment_expands_the_value(self, device):
        """`x[index] = value` drops leading size-1 axes of the value and expands it before
        `copy_`, so the overlap check sees the expanded tensor; a 0-d value fills."""

        def dfull(value, *shape):
            return dd.full(shape, value, device=device)

        def tfull(value, *shape):
            return torch.full(shape, value)


        def store(x, index, value):
            x[index] = value
            return x

        every = slice(None)
        calls = [
            lambda m, x, v: store(x, every, x[0]),
            lambda m, x, v: store(v, every, v[2]),
            lambda m, x, v: store(x, slice(0, 1), x[0]),
            lambda m, x, v: store(x, slice(1, None), x[0]),
            lambda m, x, v: store(x, (every, slice(1, None)), x[:, :1]),
            lambda m, x, v: store(x, 0, x[:1]),
            lambda m, x, v: store(x, 0, m(1.0, 1, 4)),
            lambda m, x, v: store(x, 0, m(1.0, 1, 1, 4)),
            lambda m, x, v: store(x, (0, 0), m(1.0, 1, 1)),
            lambda m, x, v: store(x, (0, 0), m(1.0, 1)),
            lambda m, x, v: store(x, (every, slice(0, 1)), m(1.0, 1, 3, 1)),
            lambda m, x, v: store(x, every, m(1.0, 1)),
            lambda m, x, v: store(x, every, x[1, 2]),
            lambda m, x, v: store(x, every, x),
            lambda m, x, v: store(x[0].expand(2, 4), 0, v[2]),
            # Refused: the shapes are equal, so nothing is expanded and copy_ checks as usual.
            lambda m, x, v: store(x, slice(1, None), x[:-1]),
            lambda m, x, v: store(v, slice(1, None), v[:-1]),
            lambda m, x, v: store(x[0].expand(2, 4), every, m(1.0, 4)),
            lambda m, x, v: store(x[0].expand(2, 4), every, m(1.0, 2, 4)),
            # Refused: a 0-d tensor fills, and fill_ with a tensor checks internal overlap.
            lambda m, x, v: store(x[0].expand(2, 4), every, v[2]),
            lambda m, x, v: x[0].expand(2, 4).fill_(v[2]),
            # Refused: the value does not expand to the view.
            lambda m, x, v: store(x, 0, m(1.0, 2, 4)),
            lambda m, x, v: store(x, 0, m(1.0, 3)),
        ]
        for number, call in enumerate(calls):
            x, v = dd.arange(12.0, device=device).view(3, 4), dd.arange(6.0, device=device)
            tx, tv = torch.arange(12.0).view(3, 4), torch.arange(6.0)
            result = both(lambda: call(dfull, x, v), lambda: call(tfull, tx, tv))
            assert (result is None) == (number >= 15), number
            check(x, tx, exact=True)
            check(v, tv, exact=True)
            assert (x._version, v._version) == (tx._version, tv._version), number

    def test_copy_checks_the_source_before_it_is_broadcast(self, device):
        def dfull(value, *shape):
            return dd.full(shape, value, device=device)

        def tfull(value, *shape):
            return torch.full(shape, value)

        for call in (
            lambda m, x, v: v.copy_(v[2]),
            lambda m, x, v: v.add_(v[2]),
            lambda m, x, v: x.copy_(x[0]),
            lambda m, x, v: x[0:1].copy_(x[0]),
            lambda m, x, v: x[0].copy_(x[0:1]),
            lambda m, x, v: x[0].copy_(m(1.0, 1, 4)),
            lambda m, x, v: x[0].expand(2, 4).copy_(3),
        ):
            x, v = dd.arange(12.0, device=device).view(3, 4), dd.arange(6.0, device=device)
            tx, tv = torch.arange(12.0).view(3, 4), torch.arange(6.0)
            assert both(lambda: call(dfull, x, v), lambda: call(tfull, tx, tv)) is None
            check(x, tx, exact=True)
            assert (x._version, v._version) == (0, 0)

    def test_copy_takes_a_number(self, device):
        rng = random.Random(109)
        for dtype in DTYPES:
            for value in (3, 2.5, True, 0, -1.5):
                root, troot = pair(rng, (5, 7), dtype, device)
                d, t = root[::2, 1::3], troot[::2, 1::3]
                inplace_ok(both(lambda: d.copy_(value), lambda: t.copy_(value)), d, t, root, troot)
        d, t = pair(rng, (3,), device=device)
        for value in (None, [1.0, 2.0, 3.0], "a"):
            with pytest.raises(TypeError):
                t.copy_(value)
            with pytest.raises(TypeError):
                d.copy_(value)
        assert d._version == 0

    def test_float32_with_a_float64_operand_is_computed_in_float64(self, device):
        """PyTorch computes in the result type and casts the result: the values are equal
        to the last bit, which casting the operand first does not give."""
        rng = random.Random(114)
        differs = 0
        for name in ("add_", "sub_", "mul_", "div_"):
            op = INPLACE[name]
            for _ in range(20):
                flat = [rng.uniform(-3, 3) for _ in range(12)]
                other = [rng.uniform(0.1, 3) for _ in range(12)]
                d, t = dd.tensor(flat, device=device), torch.tensor(flat)
                b, tb = (
                    dd.tensor(other, dtype=dd.float64, device=device),
                    torch.tensor(other, dtype=torch.float64),
                )
                cast_first = BINARY[name[:-1]](d, b.float()).tolist()
                assert op(d, b) is d and d.dtype is dd.float32
                check(d, op(t, tb), exact=True)
                differs += cast_first != d.tolist()
                assert d._version == 1
        assert differs > 5

    def test_fill_refuses_a_float_that_int64_cannot_hold(self, device):
        d, t = dd.tensor([1, 2], device=device), torch.tensor([1, 2])
        for value in (float("nan"), float("inf"), -float("inf"), 1e30, -1e30, 2.0**63):
            with pytest.raises(RuntimeError):
                t.fill_(value)
            with pytest.raises(RuntimeError):
                d.fill_(value)
        with pytest.raises(OverflowError):
            t.fill_(2**70)
        with pytest.raises(OverflowError):
            d.fill_(2**70)
        assert d.tolist() == [1, 2] and d._version == 0
        check(d.fill_(-(2.0**63)), t.fill_(-(2.0**63)))
        b, tb = dd.tensor([True, False], device=device), torch.tensor([True, False])
        check(b.fill_(float("nan")), tb.fill_(float("nan")))
        f, tf = dd.tensor([1.0, 2.0], device=device), torch.tensor([1.0, 2.0])
        check(f.fill_(float("inf")), tf.fill_(float("inf")))

    def test_tensors_with_no_elements_take_any_write(self, device):
        """A tensor with no elements has no overlap, whatever its strides are."""

        def dfull(value, *shape):
            return dd.full(shape, value, device=device)

        def tfull(value, *shape):
            return torch.full(shape, value)

        for call in (
            lambda m, x: x.add_(1),
            lambda m, x: x.mul_(m(0.0, 3)),
            lambda m, x: x.copy_(m(0.0, 0, 3)),
            lambda m, x: x.fill_(2),
            lambda m, x: x.__setitem__(slice(None), m(0.0, 3)),
        ):
            d, t = dd.zeros(1, 1, device=device).expand(0, 3), torch.zeros(1, 1).expand(0, 3)
            both(lambda: call(dfull, d), lambda: call(tfull, t))
            assert d._version == t._version == 1
        d, t = dd.zeros(1, 1, device=device).expand(3, 0), torch.zeros(1, 1).expand(3, 0)
        check(d.add_(1), t.add_(1))

    def test_int64_overflow_wraps_in_place(self, device):
        d, t = dd.tensor([2**62, 5], device=device), torch.tensor([2**62, 5])
        check(d.add_(d.clone()), t.add_(t.clone()), exact=True)
        check(d.mul_(8), t.mul_(8), exact=True)
        check(d.sub_(2**62), t.sub_(2**62), exact=True)

    def test_setitem_with_slices(self, device):
        rng = random.Random(107)
        for _ in range(200):
            dtype = rng.choice(DTYPES)
            root, troot = pair(rng, rng.choice(SHAPES[1:] + SHAPES_4D[:1]), dtype, device)
            index = random_index(rng, root.shape)
            target = troot[index]
            if rng.random() < 0.3:
                value = tvalue = rng.choice([2, 1.5, True])
            else:
                shape = target.shape[rng.randint(0, target.ndim) :]
                shape = tuple(1 if rng.random() < 0.2 else n for n in shape)
                value, tvalue = pair(rng, shape, rng.choice(DTYPES), device)

            def store(x, v):
                x[index] = v
                return x

            both(lambda: store(root, value), lambda: store(troot, tvalue))
            check(root, troot)
            assert root._version == troot._version


REDUCTIONS = {
    "sum": lambda x, *a, **k: x.sum(*a, **k),
    "mean": lambda x, *a, **k: x.mean(*a, **k),
    "amax": lambda x, *a, **k: x.amax(*a, **k),
    "amin": lambda x, *a, **k: x.amin(*a, **k),
    "all": lambda x, *a, **k: x.all(*a, **k),
    "any": lambda x, *a, **k: x.any(*a, **k),
}
PROD = {"prod": lambda x, *a, **k: x.prod(*a, **k)}
SINGLE_DIM = {
    "argmax": lambda x, *a, **k: x.argmax(*a, **k),
    "argmin": lambda x, *a, **k: x.argmin(*a, **k),
    "max": lambda x, *a, **k: x.max(*a, **k),
    "min": lambda x, *a, **k: x.min(*a, **k),
}


def reduced_ok(result):
    if not result:
        return
    d, t = result
    if isinstance(d, tuple):
        assert type(d).__name__ == type(t).__name__ and d._fields == ("values", "indices")
        result_ok((d.values, t.values))
        result_ok((d.indices, t.indices))
    else:
        result_ok(result)


def one_dim_reductions(op, dtype, device):
    rng = random.Random(111)
    for shape in SHAPES + SHAPES_4D[:1]:
        for d, t in layouts(rng, shape, dtype, device):
            reduced_ok(both(lambda: op(d), lambda: op(t)))
            for dim, keepdim in itertools.product(
                range(-len(shape) - 1, len(shape) + 1), (False, True)
            ):
                reduced_ok(both(lambda: op(d, dim, keepdim), lambda: op(t, dim, keepdim)))
    assert both(lambda: op(d, (0, 1)), lambda: op(t, (0, 1))) is None


class TestL20Reductions:
    lesson = "dyad-reductions"

    @pytest.mark.parametrize("name", REDUCTIONS)
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_dims_and_keepdim(self, name, dtype, device):
        op = REDUCTIONS[name]
        rng = random.Random(110)
        for shape in SHAPES + SHAPES_4D[:1]:
            d, t = strided_pair(rng, shape, dtype, device)
            reduced_ok(both(lambda: op(d), lambda: op(t)))
            axes = range(-len(shape), len(shape))
            dims = [*axes, *itertools.combinations(axes, 2), tuple(range(len(shape))), ()]
            for dim, keepdim in itertools.product(dims, (False, True)):
                reduced_ok(both(lambda: op(d, dim, keepdim), lambda: op(t, dim, keepdim)))
                reduced_ok(
                    both(
                        lambda: op(d, dim=dim, keepdim=keepdim),
                        lambda: op(t, dim=dim, keepdim=keepdim),
                    )
                )

    @pytest.mark.parametrize("name", PROD)
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_one_dim_reductions(self, name, dtype, device):
        one_dim_reductions(PROD[name], dtype, device)

    def test_nan(self, device):
        nan = float("nan")
        data = [[1.0, nan, 3.0], [nan, 1.0, nan], [1.0, 2.0, 3.0]]
        d, t = dd.tensor(data, device=device), torch.tensor(data)
        for name in ("amax", "amin", "sum", "mean"):
            reduced_ok(both(lambda: REDUCTIONS[name](d, 1), lambda: REDUCTIONS[name](t, 1)))
        reduced_ok(both(lambda: d.prod(1), lambda: t.prod(1)))

    def test_empty_and_errors(self, device):
        d, t = dd.zeros(0, 3, device=device), torch.zeros(0, 3)
        for op in [*REDUCTIONS.values(), *PROD.values()]:
            reduced_ok(both(lambda: op(d), lambda: op(t)))
            for dim in (0, 1):
                reduced_ok(both(lambda: op(d, dim), lambda: op(t, dim)))
        d, t = pair(random.Random(112), (2, 3, 4), device=device)
        for op in REDUCTIONS.values():
            for dim in [(0, 0), 3, (0, -3), -4]:
                assert both(lambda: op(d, dim), lambda: op(t, dim)) is None

    def test_amax_of_no_elements(self, device):
        d, t = dd.zeros(0, 3, device=device), torch.zeros(0, 3)
        for name in ("amax", "amin"):
            for args in [((),), ([],), (None,), ()]:
                with pytest.raises(RuntimeError):
                    getattr(t, name)(*args)
                with pytest.raises(RuntimeError):
                    getattr(d, name)(*args)
            for dim in (0, (0,), [0], (0, 1), -2):
                with pytest.raises(IndexError):
                    getattr(t, name)(dim)
                with pytest.raises(IndexError):
                    getattr(d, name)(dim)
            for dim in (1, (1,), [-1]):
                reduced_ok((getattr(d, name)(dim), getattr(t, name)(dim)))

    def test_keepdim_needs_a_dim_in_sum_prod_mean(self, device):
        d, t = pair(random.Random(115), (2, 3), device=device)
        for name in ("sum", "prod", "mean"):
            with pytest.raises(TypeError):
                getattr(t, name)(keepdim=True)
            with pytest.raises(TypeError):
                getattr(d, name)(keepdim=True)
            reduced_ok((getattr(d, name)(), getattr(t, name)()))
        for name in ("sum", "mean", "amax", "amin", "all", "any"):
            for args, kwargs in [((None,), {}), ((None, True), {}), ((), {"dim": None, "keepdim": True})]:
                result = getattr(d, name)(*args, **kwargs), getattr(t, name)(*args, **kwargs)
                reduced_ok(result)
        for name in ("amax", "amin", "all", "any"):
            reduced_ok((getattr(d, name)(keepdim=True), getattr(t, name)(keepdim=True)))
        for args, kwargs in [((None,), {}), ((None, True), {}), ((), {"dim": None}), (((),), {}), (([0],), {})]:
            assert both(lambda: d.prod(*args, **kwargs), lambda: t.prod(*args, **kwargs)) is None
            with pytest.raises(TypeError):
                d.prod(*args, **kwargs)

    def test_dim_is_an_integer(self, device):
        d, t = pair(random.Random(116), (2, 3), device=device)
        one, tone = dd.tensor(1, device=device), torch.tensor(1)
        zero, tzero = dd.tensor(0, device=device), torch.tensor(0)
        for name in ("sum", "prod", "mean", "amax", "amin", "all", "any"):
            for dim in (1.0, True, False, "a"):
                with pytest.raises(TypeError):
                    getattr(t, name)(dim)
                with pytest.raises(TypeError):
                    getattr(d, name)(dim)
            reduced_ok((getattr(d, name)(one), getattr(t, name)(tone)))
            if name != "prod":
                for dim in ((True,), (1.0,)):
                    with pytest.raises(TypeError):
                        getattr(t, name)(dim)
                    with pytest.raises(TypeError):
                        getattr(d, name)(dim)
                reduced_ok((getattr(d, name)((zero, 1)), getattr(t, name)((tzero, 1))))

    def test_int64_sums_and_products_wrap(self, device):
        data = [[2**62, 2**62, 2**62], [2**62, 4, 3]]
        d, t = dd.tensor(data, device=device), torch.tensor(data)
        for args in [(), (0,), (1,)]:
            check(d.sum(*args), t.sum(*args), exact=True)
            check(d.prod(*args), t.prod(*args), exact=True)
        big = [2**24 + 1, 3, -(2**53) - 1]
        d, t = dd.tensor(big, device=device), torch.tensor(big)
        check(d.amax(), t.amax(), exact=True)
        check(d.amin(), t.amin(), exact=True)

    def test_float32_sum_accumulates_in_float32(self, device):
        d = dd.tensor([16777216.0, 1.0, 1.0, 1.0], device=device)
        assert d.sum().item() == 16777216.0 and d.double().sum().item() == 16777219.0

    def test_reduce_kernel_folds_into_a_stride_0_destination(self, device):
        rng = random.Random(113)
        dev = dd._find_device(device)
        d, t = strided_pair(rng, (3, 4), dd.float64, device)
        out = dd.zeros(3, 1, dtype=dd.float64, device=device)
        dev.reduce("add", out.expand(3, 4)._operand(), d._operand())
        check(out, t.sum(1, keepdim=True))
        out = dd.full((1, 4), 1.0, dtype=dd.float64, device=device)
        dev.reduce("mul", out.expand(3, 4)._operand(), d._operand())
        check(out, t.prod(0, keepdim=True))


class TestL21Argmax:
    lesson = "dyad-argmax"

    @pytest.mark.parametrize("name", SINGLE_DIM)
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_one_dim_reductions(self, name, dtype, device):
        one_dim_reductions(SINGLE_DIM[name], dtype, device)

    def test_ties_take_the_first_index(self, device):
        data = [[1, 3, 3, 0], [2, 2, 2, 2], [0, -1, -1, 0]]
        d, t = dd.tensor(data, device=device), torch.tensor(data)
        for view, tview in [(d, t), (d.mT, t.mT), (d[:, ::2], t[:, ::2])]:
            for dim in (None, 0, 1):
                check(view.argmax(dim), tview.argmax(dim))
                check(view.argmin(dim), tview.argmin(dim))

    def test_nan(self, device):
        nan = float("nan")
        data = [[1.0, nan, 3.0], [nan, 1.0, nan], [1.0, 2.0, 3.0]]
        d, t = dd.tensor(data, device=device), torch.tensor(data)
        for name in ("argmax", "argmin", "max", "min"):
            reduced_ok(both(lambda: SINGLE_DIM[name](d, 1), lambda: SINGLE_DIM[name](t, 1)))
            reduced_ok(both(lambda: SINGLE_DIM[name](d), lambda: SINGLE_DIM[name](t)))

    def test_empty_and_errors(self, device):
        d, t = dd.zeros(0, 3, device=device), torch.zeros(0, 3)
        for op in SINGLE_DIM.values():
            reduced_ok(both(lambda: op(d), lambda: op(t)))
            for dim in (0, 1):
                reduced_ok(both(lambda: op(d, dim), lambda: op(t, dim)))
        d, t = pair(random.Random(112), (2, 3, 4), device=device)
        assert both(lambda: d.max(keepdim=True), lambda: t.max(keepdim=True)) is None
        reduced_ok((d.argmax(keepdim=True), t.argmax(keepdim=True)))
        reduced_ok((d.mT.argmin(keepdim=True), t.mT.argmin(keepdim=True)))

    def test_results_are_named_tuples(self, device):
        d, t = pair(random.Random(114), (3, 4), device=device)
        for got, want in [(d.max(1), t.max(1)), (d.min(0, True), t.min(0, True))]:
            assert type(got).__name__ == type(want).__name__ and len(got) == 2
            values, indices = got
            check(values, want.values)
            check(indices, want.indices)


MATMUL_SHAPES = [
    ((3,), (3,)),
    ((2, 3), (3,)),
    ((3,), (3, 4)),
    ((2, 3), (3, 4)),
    ((5, 2, 3), (5, 3, 4)),
]
MATMUL_SHAPES += [
    ((5, 1, 2, 3), (4, 3, 6)),
    ((3,), (5, 3, 4)),
    ((5, 2, 3), (3,)),
    ((2, 3), (5, 3, 4)),
]
MATMUL_SHAPES += [((5, 2, 3), (3, 4)), ((1, 2, 3), (5, 3, 1)), ((1, 1), (1, 1)), ((1,), (1,))]
MATMUL_SHAPES += [((2, 1, 3), (3, 1)), ((4, 1, 2, 3), (1, 5, 3, 2))]
MATMUL_BAD = [
    ((3,), (4,)),
    ((2, 3), (4, 2)),
    ((2, 3), (4,)),
    ((2,), (4, 3)),
    ((5, 2, 3), (5, 4, 2)),
]
MATMUL_BAD += [((5, 2, 3), (4, 3, 2)), ((5, 2, 3), (4,)), ((), (3,)), ((3,), ())]


class TestL22Matmul:
    lesson = "dyad-matmul"

    def test_int64_overflow_wraps(self, device):
        data = [[2**62, 3], [5, -(2**62)]]
        d, t = dd.tensor(data, device=device), torch.tensor(data)
        check(d @ d, t @ t, exact=True)

    @pytest.mark.parametrize("shapes", MATMUL_SHAPES)
    def test_cases(self, shapes, device):
        rng = random.Random(120)
        for dtype in (dd.float32, dd.float64, dd.int64):
            contiguous = [pair(rng, shape, dtype, device) for shape in shapes]
            strided = [strided_pair(rng, shape, dtype, device) for shape in shapes]
            for (a, ta), (b, tb) in (contiguous, strided, (contiguous[0], strided[1])):
                result_ok((a @ b, ta @ tb))
                result_ok((a.matmul(b), ta.matmul(tb)))
                result_ok((dd.matmul(a, b), torch.matmul(ta, tb)))

    def test_expanded_operands(self, device):
        rng = random.Random(121)
        (a, ta), (b, tb) = pair(rng, (1, 3), device=device), pair(rng, (3, 1), device=device)
        result_ok((a.expand(5, 2, 3) @ b.expand(3, 4), ta.expand(5, 2, 3) @ tb.expand(3, 4)))
        result_ok((a.expand(2, 3) @ b.expand(5, 3, 4), ta.expand(2, 3) @ tb.expand(5, 3, 4)))

    def test_empty(self, device):
        for left, right in [
            ((0, 3), (3, 2)),
            ((2, 0), (0, 3)),
            ((0, 2, 3), (3, 4)),
            ((2, 3), (3, 0)),
        ]:
            a, ta = dd.zeros(left, device=device), torch.zeros(left)
            b, tb = dd.zeros(right, device=device), torch.zeros(right)
            result_ok((a @ b, ta @ tb))

    @pytest.mark.parametrize("shapes", MATMUL_BAD)
    def test_shape_errors(self, shapes, device):
        rng = random.Random(122)
        (a, ta), (b, tb) = (pair(rng, shape, device=device) for shape in shapes)
        assert both(lambda: a @ b, lambda: ta @ tb) is None

    def test_dtype_errors(self, device):
        rng = random.Random(123)
        for left, right in [(dd.int64, dd.float32), (dd.float32, dd.float64), (dd.bool, dd.bool)]:
            (a, ta), (b, tb) = pair(rng, (2, 3), left, device), pair(rng, (3,), right, device)
            assert both(lambda: a @ b, lambda: ta @ tb) is None
        assert both(lambda: a @ [1.0, 2.0, 3.0], lambda: ta @ [1.0, 2.0, 3.0]) is None


def index_tensor_pair(rng, shape, n, device):
    data = nest([rng.randint(-n, n - 1) for _ in range(math.prod(shape))], shape)
    if len(shape) == 1 and rng.random() < 0.25:
        return data, data  # a plain list is an index tensor too
    return dd.tensor(data, dtype=dd.int64, device=device), torch.tensor(data, dtype=torch.int64)


def random_tensor_index(rng, shape, device):
    """A random index with int64 tensors or bool masks, mixed with basic items.

    Returns the dyad index and the torch index.
    """
    common = rng.choice([(), (2,), (3,), (2, 1), (1, 3), (2, 3)])
    use_mask = rng.random() < 0.3
    d_items, t_items, axis, tensors = [], [], 0, 0
    while axis < len(shape):
        n = shape[axis]
        r = rng.random()
        if r < 0.45 and not use_mask:
            sub = tuple(
                1 if rng.random() < 0.3 else k for k in common[rng.randint(0, len(common)) :]
            )
            d_ix, t_ix = index_tensor_pair(rng, sub, n, device)
            d_items.append(d_ix)
            t_items.append(t_ix)
            tensors += 1
        elif r < 0.45 and tensors == 0:
            span = rng.randint(1, min(2, len(shape) - axis))
            mask_shape = shape[axis : axis + span]
            flags = nest([rng.random() < 0.5 for _ in range(math.prod(mask_shape))], mask_shape)
            d_items.append(dd.tensor(flags, dtype=dd.bool, device=device))
            t_items.append(torch.tensor(flags, dtype=torch.bool))
            tensors += 1
            axis += span - 1
        elif r < 0.6:
            item = rng.randint(-n, n - 1)
            d_items.append(item)
            t_items.append(item)
        else:
            item = slice(maybe(rng, rng.randint(0, n)), None, maybe(rng, rng.randint(1, 2)))
            d_items.append(item)
            t_items.append(item)
        if rng.random() < 0.1:
            d_items.append(None)
            t_items.append(None)
        axis += 1
    if tensors == 0:
        return random_tensor_index(rng, shape, device)
    if rng.random() < 0.3:
        cut = rng.randint(1, len(d_items))
        if any(not isinstance(item, (int, slice, type(None))) for item in d_items[:cut]):
            d_items, t_items = d_items[:cut], t_items[:cut]
            if rng.random() < 0.5:
                d_items.append(Ellipsis)
                t_items.append(Ellipsis)
    return tuple(d_items), tuple(t_items)


def indexed_ok(result, d, t):
    """Indexing with tensors returns a new tensor, except that a 0-d index acts as an integer."""
    if result and same_storage(result[1], t):
        check_view(*result, d, t)
    else:
        result_ok(result)


class TestL23IndexTensors:
    lesson = "dyad-index-tensors"

    def test_which_tensors_are_index_tensors(self, device):
        """A 0-d int64 tensor is an integer; a one-element tensor with axes is an index tensor."""
        d, t = pair(random.Random(129), (3, 5), device=device)
        for data in (1, [1], [[1]], [1, 2]):
            index, tindex = dd.tensor(data, device=device), torch.tensor(data)
            check(d[index], t[tindex])
            check(d[0, index], t[0, tindex])
            assert same_storage(d[index], d) == same_storage(t[tindex], t)
        for data in (1.0, [1.0]):
            index, tindex = dd.tensor(data, device=device), torch.tensor(data)
            assert both(lambda: d[index], lambda: t[tindex]) is None
        with pytest.raises(IndexError, match="0-d bool mask"):
            d[dd.tensor(True, device=device)]
        with pytest.raises(IndexError, match="Python bool index is not supported in dyad"):
            d[True, [0, 1]]

    def test_result_axes(self, device):
        d, t = strided_pair(random.Random(130), (2, 3, 4), device=device)
        i, ti = dd.tensor([0, 2], device=device), torch.tensor([0, 2])
        j, tj = dd.tensor([[1], [0], [3]], device=device), torch.tensor([[1], [0], [3]])
        one, tone = dd.tensor(1, device=device), torch.tensor(1)
        for index, tindex in [
            ((slice(None), i), (slice(None), ti)),
            (
                (i[:1], slice(None), j),
                (ti[:1], slice(None), tj),
            ),  # separated by a slice: axes first
            ((slice(None), i, j), (slice(None), ti, tj)),  # adjacent: axes in place
            ((one,), (tone,)),
            ((0, slice(None), j), (0, slice(None), tj)),
            ((slice(None), [0, 1]), (slice(None), [0, 1])),
            (([0, 1], [1, 2]), ([0, 1], [1, 2])),
            ((Ellipsis, i), (Ellipsis, ti)),
            ((None, i[:1]), (None, ti[:1])),
            ((i[:1], None, slice(None), j), (ti[:1], None, slice(None), tj)),
            ((slice(None), i, None, j), (slice(None), ti, None, tj)),
            ((i[:1], 0, j), (ti[:1], 0, tj)),
            ((one, slice(None), [0, 1]), (tone, slice(None), [0, 1])),
            ((slice(None), []), (slice(None), [])),
            ((slice(None), [True, False, True]), (slice(None), [True, False, True])),
        ]:
            indexed_ok((d[index], t[tindex]), d, t)

    def test_random_get(self, device):
        rng = random.Random(131)
        for _ in range(300):
            dtype = rng.choice(DTYPES)
            d, t = strided_pair(
                rng, rng.choice([(4,), (3, 5), (2, 3, 4), (1, 3, 4), (2, 3, 4, 5)]), dtype, device
            )
            index, tindex = random_tensor_index(rng, d.shape, device)
            indexed_ok(both(lambda: d[index], lambda: t[tindex]), d, t)

    def test_masks(self, device):
        rng = random.Random(132)
        d, t = strided_pair(rng, (2, 3, 4), device=device)
        result_ok((d[d > 0], t[t > 0]))
        result_ok((d[d > 99], t[t > 99]))
        result_ok((d.mT[d.mT > 0], t.mT[t.mT > 0]))
        row, trow = pair(rng, (3,), dd.bool, device)
        result_ok((d[:, row], t[:, trow]))
        result_ok((d[0][row, 1:], t[0][trow, 1:]))
        assert both(lambda: d[row], lambda: t[trow]) is None

    def test_errors(self, device):
        d, t = pair(random.Random(133), (2, 3, 4), device=device)

        def tensors(data, dtype=dd.int64):
            return dd.tensor(data, dtype=dtype, device=device), torch.tensor(
                data, dtype=TORCH[dtype]
            )

        (three, tthree), (low, tlow), (real, treal) = (
            tensors([3]),
            tensors([-4]),
            tensors([0.0], dd.float32),
        )
        (pairs, tpairs), (triple, ttriple) = tensors([0, 1]), tensors([0, 1, 2])
        for index, tindex in [
            ((slice(None), three), (slice(None), tthree)),
            ((slice(None), low), (slice(None), tlow)),
            ((real,), (treal,)),
            ((pairs, triple), (tpairs, ttriple)),
            ((pairs, pairs, pairs, pairs), (tpairs, tpairs, tpairs, tpairs)),
        ]:
            assert both(lambda: d[index], lambda: t[tindex]) is None

    def test_a_tuple_inside_the_index_is_an_index_tensor(self, device):
        """`x[(0, 1),]` picks rows 0 and 1, as `x[[0, 1],]` does; `x[0, 1]` is two integers."""
        d, t = strided_pair(random.Random(128), (3, 4), device=device)
        for index in [
            ((0, 1),),
            ((0, 1), (1, 2)),
            (0, (1, 2)),
            (slice(None), (0, 1)),
            ((0, 1), slice(None)),
            ((),),
            ((True, False, True),),
            (((0, 1), (1, 0)),),
            ((2, -1), None, slice(1, None)),
            (Ellipsis, (3, 0, 0)),
            ((5,),),
            ((0, (1,)),),
        ]:
            result = both(lambda: d[index], lambda: t[index])
            if result:
                result_ok(result)
                assert not same_storage(result[1], t) and result[0]._storage is not d._storage
        assert dd._has_tensor_index(((0, 1),)) and dd._has_tensor_index((0, ()))
        assert not dd._has_tensor_index((0, 1)) and not dd._has_tensor_index((slice(None), None))
        check_view(d[(0, 1)], t[(0, 1)], d, t)  # the index itself is a tuple: two integers


class TestL24Gather:
    lesson = "dyad-gather"

    def test_gather(self, device):
        rng = random.Random(136)
        for shape in [(4,), (3, 5), (2, 3, 4), (1, 3, 4)]:
            for dtype in DTYPES:
                d, t = strided_pair(rng, shape, dtype, device)
                for dim in range(-len(shape), len(shape)):
                    index_shape = [rng.randint(1, n) for n in shape]
                    index_shape[dim] = rng.randint(1, 6)
                    data = nest(
                        [rng.randrange(shape[dim]) for _ in range(math.prod(index_shape))],
                        index_shape,
                    )
                    index, tindex = strided_pair(rng, index_shape, dd.int64, device)
                    index, tindex = index.clone(), tindex.clone()
                    index.copy_(dd.tensor(data, device=device))
                    tindex.copy_(torch.tensor(data))
                    result_ok((d.gather(dim, index), t.gather(dim, tindex)))
                    result_ok(
                        (d.gather(dim, index.mT.mT), t.gather(dim, tindex.mT.mT))
                        if len(shape) > 1
                        else None
                    )
        d, t = pair(rng, (2, 3), device=device)
        for data, dtype in [
            ([[3]], dd.int64),
            ([[-1]], dd.int64),
            ([1], dd.int64),
            ([[0], [0], [0]], dd.int64),
            ([[0.0]], dd.float32),
        ]:
            index, tindex = (
                dd.tensor(data, dtype=dtype, device=device),
                torch.tensor(data, dtype=TORCH[dtype]),
            )
            assert both(lambda: d.gather(1, index), lambda: t.gather(1, tindex)) is None

    def test_index_select(self, device):
        rng = random.Random(138)
        for shape in [(4,), (3, 5), (2, 3, 4), (1, 3, 4)]:
            for dtype in (dd.float32, dd.int64):
                for dim in range(-len(shape), len(shape)):
                    d, t = strided_pair(rng, shape, dtype, device)
                    picks = [rng.randrange(shape[dim]) for _ in range(5)]
                    index, tindex = dd.tensor(picks, device=device), torch.tensor(picks)
                    result_ok((d.index_select(dim, index), t.index_select(dim, tindex)))
        d, t = pair(rng, (2, 3), device=device)

        def tensors(data, dtype=dd.int64):
            return dd.tensor(data, dtype=dtype, device=device), torch.tensor(
                data, dtype=TORCH[dtype]
            )

        (grid, tgrid), (far, tfar), (one, tone) = tensors([[0, 1], [2, 0]]), tensors([3]), tensors(1)
        result_ok((d.index_select(0, one), t.index_select(0, tone)))
        assert both(lambda: d.index_select(1, grid), lambda: t.index_select(1, tgrid)) is None
        assert both(lambda: d.index_select(1, far), lambda: t.index_select(1, tfar)) is None
        assert both(lambda: d.index_select(2, one), lambda: t.index_select(2, tone)) is None


class TestL25IndexPut:
    lesson = "dyad-index-put"

    def test_a_python_bool_index_is_refused(self, device):
        d, _ = pair(random.Random(129), (3, 5), device=device)
        with pytest.raises(IndexError, match="Python bool index is not supported in dyad"):
            d[[0, 1], True] = 1.0
        assert d._version == 0

    def test_random_set(self, device):
        rng = random.Random(134)
        for _ in range(200):
            dtype = rng.choice(DTYPES)
            d, t = strided_pair(
                rng, rng.choice([(4,), (3, 5), (2, 3, 4), (2, 3, 4, 5)]), dtype, device
            )
            index, tindex = random_tensor_index(rng, d.shape, device)
            value = rng.choice([2, 1.5, True, -3])
            version = d._version

            def store(x, i):
                x[i] = value
                return x

            if both(lambda: store(d, index), lambda: store(t, tindex)):
                check(d, t)
                assert d._version == version + 1

    def test_set_with_tensor_values(self, device):
        rng = random.Random(135)
        for shape in [(5,), (4, 3), (2, 5, 3)]:
            for dtype in DTYPES:
                d, t = strided_pair(rng, shape, dtype, device)
                axis = rng.randrange(len(shape))
                picks = rng.sample(range(shape[axis]), 2)
                index = (slice(None),) * axis + (dd.tensor(picks, device=device),)
                tindex = (slice(None),) * axis + (torch.tensor(picks),)
                target = t[tindex].shape
                for value_shape in (target, target[1:], ()):
                    value, tvalue = pair(rng, value_shape, dtype, device)
                    d[index], t[tindex] = value, tvalue
                    check(d, t)
                mask, tmask = pair(rng, shape, dd.bool, device)
                value, tvalue = pair(rng, (int(tmask.sum()),), dtype, device)
                d[mask], t[tmask] = value, tvalue
                check(d, t)

                def store(x, i, v):
                    x[i] = v
                    return x

                wrong, twrong = pair(rng, (7,), dtype, device)
                assert (
                    both(lambda: store(d, index, wrong), lambda: store(t, tindex, twrong)) is None
                )
                other = dd.int64 if dtype is not dd.int64 else dd.float32
                cast, tcast = pair(rng, (), other, device)
                assert both(lambda: store(d, index, cast), lambda: store(t, tindex, tcast)) is None

    def test_repeated_index_keeps_the_last_write(self, device):
        d, t = dd.zeros(3, device=device), torch.zeros(3)
        d[dd.tensor([0, 0, 1], device=device)] = dd.tensor([1.0, 2.0, 3.0], device=device)
        t[torch.tensor([0, 0, 1])] = torch.tensor([1.0, 2.0, 3.0])
        check(d, t)

    @pytest.mark.parametrize("method", ["scatter_", "scatter_add_"])
    def test_scatter(self, method, device):
        rng = random.Random(137)
        for shape in [(4,), (3, 5), (2, 3, 4)]:
            for dtype in (dd.float32, dd.float64, dd.int64):
                for dim in range(len(shape)):
                    root, troot = pair(rng, [2 * n for n in shape], dtype, device)
                    d, t = (
                        root[(slice(1, None, 2),) * len(shape)],
                        troot[(slice(1, None, 2),) * len(shape)],
                    )
                    index_shape = list(shape)
                    index_shape[dim] = 2 if method == "scatter_" else 5
                    order = [
                        rng.sample(range(shape[dim]), 2)
                        if method == "scatter_"
                        else [rng.randrange(shape[dim]) for _ in range(5)]
                        for _ in range(math.prod(shape) // shape[dim])
                    ]
                    columns = dd.tensor(order, device=device).view(
                        [n for k, n in enumerate(index_shape) if k != dim] + [-1]
                    )
                    tcolumns = torch.tensor(order).view(
                        [n for k, n in enumerate(index_shape) if k != dim] + [-1]
                    )
                    moved = [k for k in range(len(shape)) if k != dim]
                    back = [(moved + [dim]).index(k) for k in range(len(shape))]
                    index, tindex = columns.permute(back), tcolumns.permute(back)
                    src, tsrc = strided_pair(rng, [n + 1 for n in index_shape], dtype, device)
                    got = getattr(d, method)(dim, index, src)
                    want = getattr(t, method)(dim, tindex, tsrc)
                    assert got is d
                    check(root, troot)
                    check(got, want)
                    assert root._version == troot._version == 1
                    if method == "scatter_":
                        check(d.scatter_(dim, index, 5), t.scatter_(dim, tindex, 5))
        d, t = dd.zeros(2, 3, device=device), torch.zeros(2, 3)

        def tensors(data, dtype=dd.int64):
            return dd.tensor(data, dtype=dtype, device=device), torch.tensor(
                data, dtype=TORCH[dtype]
            )

        (index, tindex), (src, tsrc) = tensors([[0, 1], [2, 0]]), tensors([[1.0, 2.0]], dd.float32)
        (far, tfar), (ints, tints) = tensors([[3]]), tensors([[1, 2], [3, 4]])
        for i, ti, s, ts in [
            (index, tindex, src, tsrc),
            (far, tfar, src, tsrc),
            (index, tindex, ints, tints),
        ]:
            assert (
                both(lambda: getattr(d, method)(1, i, s), lambda: getattr(t, method)(1, ti, ts))
                is None
            )

    def test_put_add_wraps_int64(self, device):
        d, t = dd.tensor([2**62, 1], device=device), torch.tensor([2**62, 1])
        index, tindex = dd.tensor([0, 0, 1], device=device), torch.tensor([0, 0, 1])
        source, tsource = dd.tensor([2**62, 2**62, 7], device=device), torch.tensor([2**62, 2**62, 7])
        check(d.index_add_(0, index, source), t.index_add_(0, tindex, tsource), exact=True)

    def test_scatter_add_accumulates(self, device):
        d, t = dd.zeros(2, 3, device=device), torch.zeros(2, 3)
        index, src = [[0, 0], [1, 1]], [[1.0, 2.0], [3.0, 4.0]]
        d.scatter_add_(1, dd.tensor(index, device=device), dd.tensor(src, device=device))
        check(d, t.scatter_add_(1, torch.tensor(index), torch.tensor(src)))
        assert d.tolist() == [[3.0, 0.0, 0.0], [0.0, 7.0, 0.0]]

    def test_index_select_and_index_add(self, device):
        rng = random.Random(138)
        for shape in [(4,), (3, 5), (2, 3, 4), (1, 3, 4)]:
            for dtype in (dd.float32, dd.int64):
                for dim in range(-len(shape), len(shape)):
                    d, t = strided_pair(rng, shape, dtype, device)
                    picks = [rng.randrange(shape[dim]) for _ in range(5)]
                    index, tindex = dd.tensor(picks, device=device), torch.tensor(picks)
                    result_ok((d.index_select(dim, index), t.index_select(dim, tindex)))
                    source_shape = list(shape)
                    source_shape[dim] = 5
                    source, tsource = strided_pair(rng, source_shape, dtype, device)
                    version = d._version
                    assert d.index_add_(dim, index, source) is d
                    check(d, t.index_add_(dim, tindex, tsource))
                    assert d._version == version + 1
        d, t = pair(rng, (2, 3), device=device)

        def tensors(data, dtype=dd.int64):
            return dd.tensor(data, dtype=dtype, device=device), torch.tensor(
                data, dtype=TORCH[dtype]
            )

        (grid, tgrid), (far, tfar), (zero, tzero) = (
            tensors([[0, 1], [2, 0]]),
            tensors([3]),
            tensors([0, 0]),
        )
        (one, tone) = tensors(1)
        result_ok((d.index_select(0, one), t.index_select(0, tone)))
        assert both(lambda: d.index_select(1, grid), lambda: t.index_select(1, tgrid)) is None
        assert both(lambda: d.index_select(1, far), lambda: t.index_select(1, tfar)) is None
        (wide, twide), (ints, tints) = (
            pair(rng, (2, 3), device=device),
            pair(rng, (2, 2), dd.int64, device),
        )
        assert (
            both(lambda: d.index_add_(1, zero, wide), lambda: t.index_add_(1, tzero, twide)) is None
        )
        assert (
            both(lambda: d.index_add_(1, zero, ints), lambda: t.index_add_(1, tzero, tints)) is None
        )
        (two, ttwo), (low, tlow) = pair(rng, (2, 1), device=device), tensors([-1])
        assert both(lambda: d.index_add_(1, far, two), lambda: t.index_add_(1, tfar, ttwo)) is None
        assert both(lambda: d.index_add_(1, low, two), lambda: t.index_add_(1, tlow, ttwo)) is None
        assert both(lambda: d.index_add_(0, far, two), lambda: t.index_add_(0, tfar, ttwo)) is None

    def test_scatter_into_an_expanded_tensor_is_refused(self, device):
        d, t = dd.zeros(1, device=device).expand(3), torch.zeros(1).expand(3)
        index, tindex = dd.tensor([0, 1, 0], device=device), torch.tensor([0, 1, 0])
        src, tsrc = dd.ones(3, device=device), torch.ones(3)
        for call in (
            lambda x, i, s: x.scatter_(0, i, s),
            lambda x, i, s: x.scatter_add_(0, i, s),
            lambda x, i, s: x.index_add_(0, i, s),
        ):
            assert both(lambda: call(d, index, src), lambda: call(t, tindex, tsrc)) is None

    def test_a_tuple_inside_the_index_is_an_index_tensor(self, device):
        rng = random.Random(127)
        for index, value_shape in [
            (((0, 1),), (4,)),
            (((0, 2), (1, 3)), ()),
            ((slice(None), (0, 1)), (3, 2)),
            (((True, False, True),), (2, 4)),
            (((),), ()),
        ]:
            d, t = strided_pair(rng, (3, 4), device=device)
            value, tvalue = pair(rng, value_shape, device=device)
            d[index], t[index] = value, tvalue
            check(d, t)
            d[index], t[index] = 2.5, 2.5
            check(d, t)
            assert d._version == 2
        d, t = pair(rng, (3, 4), device=device)
        d[(0, 1)], t[(0, 1)] = 9.0, 9.0  # the index itself is a tuple: one element
        check(d, t)


class TestL26JoinSplit:
    lesson = "dyad-join-split"

    def test_cat_and_stack(self, device):
        rng = random.Random(140)
        for shape in SHAPES[1:] + SHAPES_4D[:1]:
            for dim in range(-len(shape), len(shape)):
                pairs = []
                for dtype in rng.sample(DTYPES, 3):
                    part = list(shape)
                    part[dim] = rng.randint(0, 3)
                    pairs.append(
                        strided_pair(rng, part, dtype, device)
                        if part[dim]
                        else (
                            dd.zeros(part, dtype=dtype, device=device),
                            torch.zeros(part, dtype=TORCH[dtype]),
                        )
                    )
                result_ok(
                    (dd.cat([d for d, _ in pairs], dim), torch.cat([t for _, t in pairs], dim))
                )
            for dim in range(-len(shape) - 1, len(shape) + 1):
                pairs = [strided_pair(rng, shape, dtype, device) for dtype in rng.sample(DTYPES, 2)]
                result_ok(
                    (dd.stack([d for d, _ in pairs], dim), torch.stack([t for _, t in pairs], dim))
                )
        scalars = [pair(rng, (), device=device) for _ in range(3)]
        result_ok((dd.stack([d for d, _ in scalars]), torch.stack([t for _, t in scalars])))
        ((d, t),) = [pair(rng, (2, 3), device=device)]
        result_ok((dd.cat((d,), -1), torch.cat((t,), -1)))
        result_ok((dd.cat([d, d]), torch.cat([t, t])))
        assert dd.cat([d, d])._version == 0

    def test_join_errors(self, device):
        rng = random.Random(141)
        (a, ta), (b, tb), (c, tc) = (
            pair(rng, (2, 3), device=device),
            pair(rng, (4, 3), device=device),
            pair(rng, (3,), device=device),
        )
        (s, ts), (e, te) = (
            pair(rng, (), device=device),
            (dd.zeros(0, device=device), torch.zeros(0)),
        )
        result_ok((dd.cat([a, e]), torch.cat([ta, te])))
        for call in (
            lambda m, x, y, z, w: m.cat([x, y], 1),
            lambda m, x, y, z, w: m.cat([x, z]),
            lambda m, x, y, z, w: m.cat([]),
            lambda m, x, y, z, w: m.cat([w, w]),
            lambda m, x, y, z, w: m.cat([x, x], 2),
            lambda m, x, y, z, w: m.stack([x, y]),
            lambda m, x, y, z, w: m.stack([x, x], 3),
            lambda m, x, y, z, w: m.stack([]),
        ):
            assert both(lambda: call(dd, a, b, c, s), lambda: call(torch, ta, tb, tc, ts)) is None

    def test_split_chunk_unbind_are_views(self, device):
        rng = random.Random(142)
        cases = [(), (5, 2), (1, 5), (7,), (2, 3, 4), (0, 2)]
        for shape in cases:
            d, t = (
                strided_pair(rng, shape, device=device)
                if 0 not in shape
                else (dd.zeros(shape, device=device), torch.zeros(shape))
            )
            calls = [lambda x, dim: x.unbind(dim)]
            calls += [lambda x, dim, n=n: x.split(n, dim) for n in range(9)]
            calls += [lambda x, dim, n=n: x.chunk(n, dim) for n in range(9)]
            calls += [
                lambda x, dim, s=s: x.split(s, dim) for s in ([1, 4], [2, 0, 3], [1, 3], [7], [])
            ]
            for call in calls:
                for dim in range(-max(len(shape), 1), max(len(shape), 1)):
                    result = both(lambda: call(d, dim), lambda: call(t, dim))
                    if result:
                        assert isinstance(result[0], tuple) and len(result[0]) == len(result[1])
                        for piece, tpiece in zip(*result):
                            check_view(piece, tpiece, d, t)
            if shape and 0 not in shape:
                assert len(d.split(1)) == len(d.unbind()) == shape[0]


class TestL27Devices:
    lesson = "dyad-devices"

    def test_registry(self):
        assert dd.device("python").name == "python" and "python" in repr(dd.device("python"))
        assert dd.device("opaque") is dd.zeros(1, device="opaque").device
        with pytest.raises(RuntimeError):
            dd.device("nowhere")
        with pytest.raises(RuntimeError):
            dd.zeros(2, device="nowhere")
        extra = dd.register_device(testing_devices.CountingDevice(name="extra"))
        assert dd.device("extra") is extra and dd.ones(2, device=extra).device is extra

    def test_seeded_random_factories(self, device):
        a = dd.rand(2, 3, generator=random.Random(5), device=device)
        b = dd.rand((2, 3), generator=random.Random(5), device=device)
        assert a.tolist() == b.tolist() and a.shape == (2, 3) and a.dtype is dd.float32
        assert all(0 <= v < 1 for row in a.tolist() for v in row)
        n = dd.randn(500, generator=random.Random(6), dtype=dd.float64, device=device)
        assert n.dtype is dd.float64 and abs(sum(n.tolist()) / 500) < 0.2
        with pytest.raises(TypeError):
            dd.rand(2.0, generator=random.Random(0))

    def test_factories_take_a_device(self, device):
        g = random.Random(0)
        made = [
            dd.tensor([1, 2], device=device),
            dd.zeros(2, device=device),
            dd.ones(2, device=device),
        ]
        made += [dd.full((2,), 3, device=device), dd.arange(3, device=device)]
        made += [dd.rand(2, generator=g, device=device), dd.randn(2, generator=g, device=device)]
        for t in made:
            assert t.device is dd.device(device)
        assert dd.zeros(2).device is dd.device("python")

    def test_results_stay_on_the_device(self, device):
        rng = random.Random(150)
        (a, _), (b, _) = pair(rng, (3, 4), device=device), pair(rng, (4,), device=device)
        index = dd.tensor([0, 2], device=device)
        results = [a + b, a + 1, -a, a.exp(), a > b, dd.where(a > 0, a, b), a.sum(0), a.argmax(1)]
        results += [
            a @ b,
            a[index],
            a[a > 0],
            a.nonzero(),
            dd.cat([a, a]),
            dd.stack([b, b]),
            a.clone(),
        ]
        results += [
            a.long(),
            a.mT.reshape(12),
            a.masked_fill(a > 0, 1.0),
            a.index_select(0, index),
            a.max(1).indices,
        ]
        for result in results:
            assert result.device is dd.device(device)

    def test_to_device_copies_through_a_flat_list(self):
        d, t = strided_pair(random.Random(151), (2, 3, 4), dd.int64)
        moved = d.to("opaque")
        check(moved, t, exact=True)
        fresh(moved)
        assert moved.device is dd.device("opaque") and moved._storage is not d._storage
        assert d.to("python") is d and moved.to(dd.device("opaque")) is moved
        back = moved.mT.to("python")
        check(back, t.mT, exact=True)
        moved[0, 0, 0] = 99
        check(d, t, exact=True)
        part = dd.arange(10, device="python")[2:5].to("opaque")
        assert part.tolist() == [2, 3, 4] and part._storage.size == 3

    def test_mixing_devices_is_an_error(self):
        a, b = dd.ones(2, 2), dd.ones(2, 2, device="opaque")
        mask, index = dd.tensor([True, False], device="opaque"), dd.tensor([0, 1], device="opaque")
        for call in (
            lambda: a + b,
            lambda: b * a,
            lambda: a < b,
            lambda: a.maximum(b),
            lambda: dd.where(mask, a, a),
            lambda: dd.where(a > 0, a, b),
            lambda: a.add_(b),
            lambda: a.copy_(b),
            lambda: a.__setitem__(0, b[0]),
            lambda: a @ b,
            lambda: a[index],
            lambda: a[mask],
            lambda: a.__setitem__(index, 1.0),
            lambda: a.gather(0, b.long()),
            lambda: a.scatter_(0, b.long(), a),
            lambda: a.index_select(0, index),
            lambda: a.index_add_(0, index, a),
            lambda: a.masked_fill(mask, 1.0),
            lambda: dd.cat([a, b]),
            lambda: dd.stack([a, b]),
        ):
            with pytest.raises(RuntimeError, match="same device"):
                call()

    def test_a_device_refuses_a_dtype(self):
        small = dd.register_device(
            testing_devices.OpaqueDevice("no-float64", dtypes=[dd.float32, dd.int64, dd.bool])
        )
        x = dd.ones(2, device=small)
        assert (x + 1).dtype is dd.float32
        for call in (
            lambda: dd.zeros(2, dtype=dd.float64, device=small),
            lambda: dd.tensor([1.0], dtype=dd.float64, device="no-float64"),
            lambda: x.double(),
            lambda: x.to(dd.float64),
            lambda: dd.ones(2, dtype=dd.float64).to(small),
        ):
            with pytest.raises(TypeError, match="float64"):
                call()

    def test_opaque_buffers_cannot_be_read_from_outside(self):
        buffer = dd.arange(4, device="opaque")._storage.buffer
        for touch in (
            lambda: buffer[0],
            lambda: buffer[1:],
            lambda: list(buffer),
            lambda: len(buffer),
        ):
            with pytest.raises(TypeError):
                touch()
        with pytest.raises(TypeError):
            buffer[0] = 1

    def test_kernel_calls(self):
        """Views cost nothing, and an operation on contiguous operands is one kernel call."""
        counting = dd.register_device(testing_devices.CountingDevice())
        g = random.Random(152)
        a, b = (
            dd.rand(3, 4, generator=g, device=counting),
            dd.rand(3, 4, generator=g, device=counting),
        )
        row = dd.rand(4, generator=g, device=counting)
        index = dd.tensor([[0], [2]], device=counting)

        def cost(call):
            counting.reset()
            call()
            calls = dict(counting.calls)
            calls.pop("allocate", None)
            return calls

        views = [
            lambda: a.permute(1, 0),
            lambda: a.mT,
            lambda: a[1:, ::2],
            lambda: a[None, 0, ...],
            lambda: a.unsqueeze(0).squeeze(0),
            lambda: row.expand(3, 4),
            lambda: dd.broadcast_tensors(a, row),
            lambda: a.view(2, 6),
            lambda: a.reshape(-1),
            lambda: a.flatten(),
            lambda: a.diagonal(),
            lambda: a.unfold(1, 2, 1),
            lambda: a.as_strided((2, 2), (4, 1)),
            lambda: a.contiguous(),
            lambda: a.split(2),
            lambda: a.chunk(2, 1),
            lambda: a.unbind(),
            lambda: a.to(dd.float32),
            lambda: (a.shape, a.stride(), a.is_contiguous(), a.numel()),
        ]
        for view in views:
            assert cost(view) == {}, "a view operation must not touch memory"
        assert cost(lambda: a + b) == {"binary": 1}
        assert cost(lambda: a * b.mT.mT) == {"binary": 1}
        assert cost(lambda: a < b) == {"binary": 1}
        assert cost(lambda: a + row) == {"binary": 1}, (
            "broadcasting is done with strides, not copies"
        )
        assert cost(lambda: a.exp()) == {"unary": 1}
        assert cost(lambda: -a) == {"unary": 1}
        assert cost(lambda: a.add_(b)) == {"binary": 1}
        assert cost(lambda: dd.where(a > b, a, b)) == {"binary": 1, "where": 1}
        assert cost(lambda: a.clone()) == {"copy": 1}
        assert cost(lambda: a.mT.contiguous()) == {"copy": 1}
        assert cost(lambda: a.mT.reshape(12)) == {"copy": 1}
        assert cost(lambda: a.long()) == {"copy": 1}
        assert cost(lambda: a.copy_(b)) == {"copy": 1}
        assert cost(lambda: a.fill_(1.0)) == {"fill": 1}
        assert cost(lambda: dd.full((2, 3), 2.0, device=counting)) == {"fill": 1}
        assert cost(lambda: dd.zeros(2, 3, device=counting)) == {}
        assert cost(lambda: a.sum()) == {"fill": 1, "reduce": 1}
        assert cost(lambda: a.sum(1, keepdim=True)) == {"fill": 1, "reduce": 1}
        assert cost(lambda: a.amax(0)) == {"copy": 1, "reduce": 1}
        assert cost(lambda: a @ b.mT) == {"matmul": 1}
        assert cost(lambda: a @ row) == {"matmul": 1}
        assert cost(lambda: dd.cat([a, b])) == {"copy": 2}
        assert cost(lambda: a.__setitem__((0, 1), 5.0)) == {"write": 1}
        assert cost(lambda: a[0, 1].item()) == {"read": 1}
        assert cost(lambda: a.tolist())["read"] == 12
        gathered = cost(lambda: a.gather(1, index.expand(2, 3)))
        assert gathered["take"] == 1 and "read" in gathered and "download" not in gathered
        assert cost(lambda: a[a > 0])["download"] == 1


def torch_rnn_language_model_logits(embedding, W, U, b, V, c, tokens, h0):
    """The model of ``dd.rnn_language_model_logits``, written in PyTorch."""
    h = h0
    steps = []
    for step in range(tokens.shape[1]):
        x = embedding[tokens[:, step]]  # (B, D): one row of the table per token
        h = (x @ W + h @ U + b).tanh()
        steps.append(h @ V + c)
    return torch.stack(steps, 1)  # (B, T, vocab)


def torch_rnn_language_model_loss(embedding, W, U, b, V, c, tokens, targets, h0):
    """The mean cross-entropy of that model, with PyTorch's own ``cross_entropy``."""
    logits = torch_rnn_language_model_logits(embedding, W, U, b, V, c, tokens, h0)
    return torch.nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten())


def rnn_inputs(seed, B, T, D, H, vocab, scale=1.0):
    """Seeded weights and data for the RNN language model, as nested lists."""
    rng = random.Random(seed)

    def normal(*shape):
        return nest([rng.gauss(0.0, scale) for _ in range(math.prod(shape))], shape)

    weights = [
        normal(vocab, D),
        normal(D, H),
        normal(H, H),
        normal(H),
        normal(H, vocab),
        normal(vocab),
    ]
    tokens = nest([rng.randrange(vocab) for _ in range(B * T)], (B, T))
    targets = nest([rng.randrange(vocab) for _ in range(B * T)], (B, T))
    return weights, tokens, targets, normal(B, H)


class TestL28ForwardPass:
    lesson = "dyad-forward-pass"

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_logsumexp(self, dtype, device):
        rng = random.Random(161)
        for shape in SHAPES + SHAPES_4D[:1]:
            d, t = strided_pair(rng, shape, dtype, device)
            axes = range(-len(shape), len(shape))
            dims = [*axes, *itertools.combinations(axes, 2), tuple(range(len(shape))), (), 0, -1]
            for dim, keepdim in itertools.product(dims, (False, True)):
                result_ok(both(lambda: d.logsumexp(dim, keepdim), lambda: t.logsumexp(dim, keepdim)))
        assert both(lambda: d.logsumexp(), lambda: t.logsumexp()) is None

    def test_logsumexp_does_not_overflow(self, device):
        inf, nan = float("inf"), float("nan")
        data = [[1000.0, 1000.0, 999.0], [-1000.0, -1001.0, -1000.0], [-inf, -inf, -inf]]
        data += [[inf, 1.0, -inf], [nan, 1.0, 2.0], [-inf, 0.0, 700.0], [89.0, 88.0, 0.0]]
        for dtype in FLOATS:
            d, t = dd.tensor(data, dtype=dtype, device=device), torch.tensor(data, dtype=TORCH[dtype])
            for dim in (0, 1, (0, 1)):
                result_ok((d.logsumexp(dim), t.logsumexp(dim)))
                result_ok((d.logsumexp(dim, keepdim=True), t.logsumexp(dim, keepdim=True)))
        assert d.logsumexp(1).tolist()[0] == t.logsumexp(1).tolist()[0] != inf
        empty, tempty = dd.zeros(2, 0, device=device), torch.zeros(2, 0)
        for dim in (0, 1):
            result_ok((empty.logsumexp(dim), tempty.logsumexp(dim)))

    @pytest.mark.parametrize("dtype, tol", [(dd.float64, 1e-12), (dd.float32, 1e-5)])
    @pytest.mark.parametrize("scale", [1.0, 30.0])
    def test_rnn_language_model(self, dtype, tol, scale, device):
        weights, tokens, targets, h0 = rnn_inputs(160, B=4, T=8, D=10, H=16, vocab=12, scale=scale)
        arguments = [dd.tensor(w, dtype=dtype, device=device) for w in weights]
        tensors = [torch.tensor(w, dtype=TORCH[dtype]) for w in weights]
        d_tokens, d_targets = dd.tensor(tokens, device=device), dd.tensor(targets, device=device)
        d_h0, t_h0 = dd.tensor(h0, dtype=dtype, device=device), torch.tensor(h0, dtype=TORCH[dtype])
        logits = dd.rnn_language_model_logits(*arguments, d_tokens, d_h0)
        want_logits = torch_rnn_language_model_logits(*tensors, torch.tensor(tokens), t_h0)
        assert logits.shape == (4, 8, 12) and logits.dtype is dtype
        # A small logit is a sum of large terms, so the error is measured against the largest.
        error = (torch.tensor(logits.tolist(), dtype=TORCH[dtype]) - want_logits).abs().max()
        assert error.item() <= tol * max(1.0, want_logits.abs().max().item())
        loss = dd.rnn_language_model_loss(*arguments, d_tokens, d_targets, d_h0)
        want = torch_rnn_language_model_loss(
            *tensors, torch.tensor(tokens), torch.tensor(targets), t_h0
        )
        assert loss.shape == () and loss.dtype is dtype and loss.device is dd.device(device)
        assert math.isfinite(loss.item())
        assert abs(loss.item() - want.item()) <= tol * max(1.0, abs(want.item()))

    def test_one_step_and_one_sequence(self, device):
        weights, tokens, targets, h0 = rnn_inputs(162, B=1, T=1, D=3, H=2, vocab=5)
        arguments = [dd.tensor(w, dtype=dd.float64, device=device) for w in weights]
        tensors = [torch.tensor(w, dtype=torch.float64) for w in weights]
        loss = dd.rnn_language_model_loss(
            *arguments,
            dd.tensor(tokens, device=device),
            dd.tensor(targets, device=device),
            dd.tensor(h0, dtype=dd.float64, device=device),
        )
        want = torch_rnn_language_model_loss(
            *tensors,
            torch.tensor(tokens),
            torch.tensor(targets),
            torch.tensor(h0, dtype=torch.float64),
        )
        assert loss.shape == () and abs(loss.item() - want.item()) <= 1e-12


LESSONS = {
    cls.lesson: cls
    for cls in (
        TestL01DeviceMemory,
        TestL02StorageAndStrides,
        TestL03FromNestedLists,
        TestL04IndexViews,
        TestL05WriteElement,
        TestL06IndexNewaxis,
        TestL07PermuteSqueeze,
        TestL08StridedLoop,
        TestL09Factories,
        TestL10Contiguity,
        TestL11AsStrided,
        TestL12ExpandBroadcast,
        TestL13ViewReshape,
        TestL14Dtypes,
        TestL15Elementwise,
        TestL16Comparisons,
        TestL17Masks,
        TestL18Overlap,
        TestL19Inplace,
        TestL20Reductions,
        TestL21Argmax,
        TestL22Matmul,
        TestL23IndexTensors,
        TestL24Gather,
        TestL25IndexPut,
        TestL26JoinSplit,
        TestL27Devices,
        TestL28ForwardPass,
    )
}
