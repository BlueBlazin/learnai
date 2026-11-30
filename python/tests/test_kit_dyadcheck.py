"""learnai.kit.dyadcheck: a tensor library compared with PyTorch, with messages that
name the rule. The library under test is libraries/dyad/dyad.py, and copies of it with
one planted bug each."""

from __future__ import annotations

import random
import types

import pytest
import torch
from conftest import REPO_ROOT

from learnai.judge.errors import CheckFailure
from learnai.kit import dyadcheck as dc

SOURCE = (REPO_ROOT / "libraries" / "dyad" / "dyad.py").read_text(encoding="utf-8")


def library(old: str | None = None, new: str = "") -> types.ModuleType:
    """The reference library, or a copy with ``old`` replaced by ``new``."""
    source = SOURCE
    if old is not None:
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    module = types.ModuleType("dyad_under_test")
    exec(compile(source, "dyad_under_test.py", "exec"), module.__dict__)  # noqa: S102
    return module


@pytest.fixture(scope="module")
def dd() -> types.ModuleType:
    return library()


def failure(call) -> CheckFailure:
    with pytest.raises(CheckFailure) as caught:
        call()
    return caught.value


def test_pair_builds_the_same_tensor_twice(dd):
    d, t = dc.pair(dd, dc.nest(list(range(6)), (2, 3)), "int64")
    assert d.tolist() == t.tolist() == [[0, 1, 2], [3, 4, 5]]
    assert d.dtype is dd.int64 and t.dtype == torch.int64
    dc.check(d, t, "tensor(...)", dd=dd)
    dc.check_view(d, t, "tensor(...)")
    dc.check_fresh(d, "tensor(...)")


def test_random_and_strided_pairs_match_torch(dd):
    rng = random.Random(3)
    for dtype in dc.DTYPES:
        d, t = dc.random_pair(dd, rng, (2, 1, 3), dtype)
        dc.check_view(d, t, f"a random {dtype} tensor")
        d, t = dc.strided_pair(dd, rng, (2, 1, 3), dtype)
        dc.check_view(d, t, f"a strided {dtype} tensor")
        assert d.storage_offset() > 0 and not d.is_contiguous()
    d, t = dc.strided_pair(dd, rng, ())
    assert d.shape == ()


def test_random_pair_keeps_a_shape_with_a_zero(dd):
    rng = random.Random(5)
    for shape in [(0,), (0, 3), (2, 0), (2, 0, 4)]:
        for dtype in dc.DTYPES:
            d, t = dc.random_pair(dd, rng, shape, dtype)
            assert tuple(d.shape) == tuple(t.shape) == shape
            assert d.tolist() == t.tolist()
            dc.check_view(d, t, f"an empty tensor of shape {shape}")
            dc.check_fresh(d)
    d, t = dc.random_pair(dd, rng, (0, 3), device=dc.opaque_device(dd))
    assert tuple(d.shape) == (0, 3) and d._storage.device.name == "opaque"


def test_pairs_take_the_values_from_draw(dd):
    def eighths(rng, n, dtype):
        return [rng.randint(-24, 24) / 8 for _ in range(n)]

    rng = random.Random(6)
    for build in (dc.random_pair, dc.strided_pair):
        d, t = build(dd, rng, (3, 1, 4), "float32", None, eighths)
        dc.check(d, t, exact=True)
        assert all(value * 8 == int(value * 8) for value in t.reshape(-1).tolist())
    d, t = dc.strided_pair(dd, rng, (3, 4), draw=eighths)
    assert not t.is_contiguous() and t.storage_offset() > 0
    dc.check_view(d, t)
    d, t = dc.strided_pair(dd, rng, (), "float64", draw=eighths)
    assert d.item() == t.item() and d.item() * 8 == int(d.item() * 8)


def test_raw_pair_lays_a_tensor_over_flat_storage(dd):
    d, t = dc.raw_pair(dd, list(range(12)), (2, 2), (4, -0 + 3), offset=1, dtype="int64")
    assert d.tolist() == t.tolist() == [[1, 4], [5, 8]]
    dc.check_view(d, t, "Tensor(storage, (2, 2), (4, 3), 1)")


def test_a_strides_failure_names_the_rule_and_shows_the_state():
    # permute that reorders the shape and leaves the strides alone.
    broken = library(
        "return self._make_view(\n            [self.shape[d] for d in dims], [self._strides[d] for d in dims], self._offset",
        "return self._make_view(\n            [self.shape[d] for d in dims], self._strides, self._offset",
    )
    d, t = dc.pair(broken, dc.nest([0.0] * 24, (2, 3, 4)))
    error = failure(
        lambda: dc.check_view(
            d.permute(1, 0, 2), t.permute(1, 0, 2), "permute(1, 0, 2)", root=(d, t),
            rule="permute reorders strides the same way it reorders shape",
        )
    )  # fmt: skip
    assert error.message == (
        "strides after permute(1, 0, 2): expected (4, 12, 1), got (12, 4, 1); "
        "permute reorders strides the same way it reorders shape"
    )
    assert "dyad   shape (3, 2, 4), strides (12, 4, 1), offset 0" in error.detail
    assert "torch  shape (3, 2, 4), strides (4, 12, 1), offset 0, not contiguous" in error.detail


def test_shape_dtype_and_value_failures(dd):
    d, t = dc.pair(dd, [[1.0, 2.0], [3.0, 4.0]])
    error = failure(lambda: dc.check(d, t.reshape(4), "reshape(4)"))
    assert error.message.startswith("shape after reshape(4): expected (4,), got (2, 2); ")
    error = failure(lambda: dc.check(d, t.double(), "double()"))
    assert error.message.startswith("dtype after double(): expected float64, got float32; ")
    error = failure(lambda: dc.check(d, t + torch.tensor([[0.0, 0.0], [0.5, 0.0]]), "x + 0"))
    assert error.message.startswith("values at index (1, 0) after x + 0: expected 3.5, got 3.0; ")
    assert "expected\n  [[1.0, 2.0], [3.5, 4.0]]\ngot\n  [[1.0, 2.0], [3.0, 4.0]]" in error.detail
    error = failure(lambda: dc.check([[1.0]], t, "tolist()", dd=dd))
    assert error.message.startswith(
        "type of the result after tolist(): expected a Tensor, got list"
    )
    # A bool where torch has an int is a different value, as in the library's own tests.
    b, _ = dc.pair(dd, [True, False], "bool")
    assert "dtype after" in failure(lambda: dc.check(b, torch.tensor([1, 0]), "x")).message


def test_float_values_are_compared_within_the_dtypes_tolerance(dd):
    d, t = dc.pair(dd, [1.0, 2.0], "float32")
    dc.check(d, t * (1 + 1e-7), "x")
    assert (
        "values at index (0,)"
        in failure(lambda: dc.check(d, t * (1 + 1e-7), "x", exact=True)).message
    )
    assert "values at index (0,)" in failure(lambda: dc.check(d, t * (1 + 1e-4), "x")).message
    nan = float("nan")
    d, t = dc.pair(dd, [nan, float("inf")])
    dc.check(d, t, "x")


def test_offset_storage_and_base_failures(dd):
    d, t = dc.pair(dd, dc.nest(list(range(12)), (3, 4)), "int64")
    dc.check_view(d[1:], t[1:], "x[1:]", root=(d, t))
    wrong = dd.Tensor(d._storage, (2, 4), (4, 1), 0)
    error = failure(lambda: dc.check_view(wrong, t[:2].clone()[0:2], "x[:2]", root=(d, t)))
    assert error.message.startswith(
        "shared storage after x[:2]: expected a new storage, got a view"
    )
    copy = d[1:].clone()
    error = failure(lambda: dc.check_view(copy, t[1:], "x[1:]", root=(d, t)))
    assert error.message.startswith("offset after x[1:]: expected 4, got 0; ")
    view = dd.Tensor(d._storage, (2, 4), (4, 1), 4)  # shares storage, `_base` not set
    error = failure(lambda: dc.check_view(view, t[1:], "x[1:]", root=(d, t)))
    assert error.message.startswith(
        "`_base` after x[1:]: expected the tensor that owns the storage, got None"
    )
    # The tensor itself where torch returns a new view: `_base` cannot be compared, so the
    # object is. Where torch also returns the tensor itself, that is right.
    error = failure(lambda: dc.check_view(d, t[...], "x[...]", root=(d, t)))
    assert error.message.startswith(
        "the result after x[...]: expected a new tensor object, got the tensor the operation "
        "was applied to (`result is x`); an operation that returns a view returns a new"
    )
    dc.check_view(d, t.contiguous(), "x.contiguous()", root=(d, t))
    error = failure(lambda: dc.check_view(d.contiguous(), t.t().contiguous().t(), "y", root=(d, t)))
    assert error.message.startswith("strides after y: expected (1, 3), got (4, 1); ")
    # A layout that reads outside the storage is a failure of the check, not a crash.
    outside = dd.Tensor(d._storage, (3, 4), (4, 1), 4)
    error = failure(lambda: dc.check(outside, t, "x"))
    assert error.message.startswith("values after x: reading them raised IndexError")
    error = failure(lambda: dc.check_fresh(d[1:], "clone()"))
    assert (
        "expected a new tensor that owns its storage" in error.message
        and "`_base` set" in error.message
    )


def test_a_stub_of_is_contiguous_counts_as_not_there_yet(dd):
    # Lesson 4's starter has `is_contiguous` as a stub. The cases of lessons 1 to 3 must
    # judge such a file as they judge a file without the method.
    stubbed = library(
        "        if self.numel() == 0:\n            return True\n        expected = 1\n",
        "        raise NotImplementedError\n        expected = 1\n",
    )
    d, t = dc.pair(stubbed, dc.nest(list(range(12)), (3, 4)), "int64")
    with pytest.raises(NotImplementedError):
        d.is_contiguous()
    assert dc.contiguity(d) is None and dc.contiguity(dd.tensor([1, 2])) is True
    assert dc.describe(d) == "shape (3, 4), strides (4, 1), offset 0"
    dc.check_view(d[1:], t[1:], "x[1:]", root=(d, t))
    dc.check_view(d.permute(1, 0), t.permute(1, 0), "x.permute(1, 0)", root=(d, t))
    dc.check_fresh(d, "tensor(...)")
    # The rest is still compared, and the state line is still readable.
    error = failure(lambda: dc.check_view(d[1:], t[2:], "x[2:]", root=(d, t)))
    assert error.message.startswith("shape after x[2:]: expected (1, 4), got (2, 4); ")
    assert "dyad   shape (2, 4), strides (4, 1), offset 4\n" in error.detail
    error = failure(lambda: dc.check_fresh(d[1:], "clone()"))
    assert "got shape (2, 4), strides (4, 1), offset 4, storage of 12 elements" in error.message
    # Any other error from the method is not swallowed by the comparison.
    broken = library(
        "        if self.numel() == 0:\n            return True\n        expected = 1\n",
        "        raise ZeroDivisionError\n        expected = 1\n",
    )
    d, t = dc.pair(broken, [1, 2], "int64")
    with pytest.raises(ZeroDivisionError):
        dc.check_view(d, t, "tensor(...)")


def test_check_new_view_wants_a_new_object_with_the_root_as_base(dd):
    d, _ = dc.pair(dd, dc.nest(list(range(12)), (3, 4)), "int64")
    view = d[1:]
    dc.check_new_view(d[...], d, "x[...]")
    dc.check_new_view(view[...], view, "x[1:][...]")
    error = failure(lambda: dc.check_new_view(view, view, "x[1:][...]"))
    assert error.message.startswith(
        "the result after x[1:][...]: expected a new tensor object, got the tensor the "
        "operation was applied to"
    )
    parent = dd.Tensor(d._storage, (2, 4), (4, 1), 4)
    parent._base = view  # the parent view, not the root
    error = failure(lambda: dc.check_new_view(parent, view, "x[1:][...]"))
    assert error.message.startswith("`_base` after x[1:][...]: expected the tensor that owns")
    error = failure(lambda: dc.check_new_view(d.clone(), d, "x[...]"))
    assert error.message.startswith("shared storage after x[...]: expected a view")


def test_both_returns_results_or_none_when_both_raise(dd):
    d, t = dc.pair(dd, [[1.0, 2.0]])
    got = dc.both(lambda: d.permute(1, 0), lambda: t.permute(1, 0), "permute(1, 0)")
    assert got is not None and got[0].shape == (2, 1)
    assert dc.both(lambda: d.permute(0, 0), lambda: t.permute(0, 0), "permute(0, 0)") is None
    dc.check_raises(lambda: d.permute(0, 0), lambda: t.permute(0, 0), "permute(0, 0)")
    with pytest.raises(AssertionError, match="PyTorch does not raise here"):
        dc.check_raises(lambda: d.permute(1, 0), lambda: t.permute(1, 0), "permute(1, 0)")


def test_both_fails_when_only_one_raises_or_the_kinds_differ(dd):
    d, t = dc.pair(dd, [[1.0, 2.0]])
    error = failure(lambda: dc.both(lambda: d, lambda: t.permute(0, 0), "permute(0, 0)"))
    assert error.message.startswith("permute(0, 0): expected RuntimeError, got a result; ")
    assert "PyTorch raises RuntimeError" in error.detail

    def raises(kind):
        raise kind("no")

    error = failure(lambda: dc.both(lambda: raises(IndexError), lambda: t.permute(0, 0), "p"))
    assert error.message.startswith("p: expected RuntimeError, got IndexError; ")
    error = failure(lambda: dc.both(lambda: raises(ValueError), lambda: t, "p"))
    assert error.message.startswith("p: expected a result, got ValueError; ")


def test_a_stub_is_told_from_the_not_implemented_error_of_pytorch(dd):
    """A stub is `raise NotImplementedError` with no message. PyTorch's own
    NotImplementedError has one, and a library may raise it as PyTorch does."""
    d, t = dc.pair(dd, [[True, False]], "bool")

    def stub():
        raise NotImplementedError

    def raises(kind):
        raise kind("argmax(): does not support bool input")

    assert dc.is_stub(NotImplementedError()) and not dc.is_stub(NotImplementedError("no"))
    assert not dc.is_stub(RuntimeError()) and dc.error_kind(NotImplementedError("no")) is RuntimeError
    # A stub is never the right error, although NotImplementedError is a RuntimeError.
    with pytest.raises(NotImplementedError):
        dc.both(stub, lambda: t.argmax(), "argmax()")
    with pytest.raises(NotImplementedError):
        dc.check_raises(stub, lambda: t.permute(0, 0), "permute(0, 0)")
    with pytest.raises(NotImplementedError):
        dc.both(stub, lambda: t, "x")
    # With a message it is an error like any other, and of the kind RuntimeError.
    with pytest.raises(NotImplementedError, match="does not support bool"):
        t.argmax()
    assert dc.both(lambda: raises(NotImplementedError), lambda: t.argmax(), "argmax()") is None
    assert dc.both(lambda: raises(RuntimeError), lambda: t.argmax(), "argmax()") is None
    assert dc.both(lambda: raises(NotImplementedError), lambda: t.permute(0, 0), "p") is None
    assert dc.both(lambda: d.argmax(), lambda: t.argmax(), "argmax()") is None
    dc.check_raises(lambda: d @ d.mT, lambda: t @ t.mT, "x @ x.mT")
    error = failure(lambda: dc.both(lambda: raises(TypeError), lambda: t.argmax(), "argmax()"))
    assert error.message.startswith("argmax(): expected RuntimeError, got TypeError; ")
    error = failure(lambda: dc.both(lambda: raises(NotImplementedError), lambda: t, "x"))
    assert error.message.startswith("x: expected a result, got NotImplementedError; ")
    assert "dyad raises NotImplementedError: argmax(): does not support bool input" in error.detail
    error = failure(lambda: dc.both(lambda: raises(NotImplementedError), lambda: t[5], "x[5]"))
    assert error.message.startswith("x[5]: expected IndexError, got NotImplementedError; ")


def test_the_testing_devices_are_built_on_the_library_under_test(dd):
    module = dc.devices(dd)
    assert dc.devices(dd) is module
    assert issubclass(module.OpaqueDevice, dd.Device)
    other = library()
    assert dc.devices(other) is not module
    assert issubclass(dc.devices(other).OpaqueDevice, other.Device)
    assert not issubclass(dc.devices(other).OpaqueDevice, dd.Device)
    assert "read" in module.MEMORY and "matmul" in module.KERNELS


def test_the_opaque_device_refuses_a_front_end_that_touches_a_buffer(dd):
    opaque = dc.opaque_device(dd)
    d, t = dc.pair(dd, [[1.0, 2.0], [3.0, 4.0]], device=opaque)
    dc.check_view(d.permute(1, 0), t.permute(1, 0), "permute(1, 0)", root=(d, t))
    dc.check(d + d, t + t, "x + x")
    with pytest.raises(TypeError, match="Only a device may look inside a buffer"):
        d._storage.buffer[0]
    # A library whose item() indexes the buffer itself works on python and fails here.
    broken = library(
        "return self._storage.device.read(self._storage.buffer, self._offset)",
        "return self._storage.buffer[self._offset]",
    )
    assert broken.tensor(2.0).item() == 2.0
    with pytest.raises(TypeError, match="Only a device may look inside a buffer"):
        broken.tensor(2.0, device=dc.opaque_device(broken)).item()


def test_the_counting_device_counts_kernel_calls(dd):
    counting = dc.counting_device(dd)
    d, _ = dc.pair(dd, [[1.0, 2.0], [3.0, 4.0]], device=counting)
    counting.reset()
    d.permute(1, 0)
    dc.check_calls(counting, {}, "permute(1, 0)")
    d + d
    dc.check_calls(counting, {"binary": 1}, "x + x")
    counting.reset()
    d.tolist()
    error = failure(lambda: dc.check_calls(counting, {}, "tolist()", rule="one download"))
    assert (
        error.message == "device calls during tolist(): expected {}, got {'read': 4}; one download"
    )
