"""Checks for lessons of the ``dyad`` chain: a learner's tensor library against PyTorch.

Every function takes the library under test as its first argument, ``dd``: in a lesson's
``tests.py`` that is ``ctx.solution``. The helpers build the same tensor in ``dd`` and in
torch, run the same operation on both, and compare the results on values and on
metadata (shape, dtype, strides, offset, contiguity, whether storage is shared, and
``_base``). A failure names the rule that the result breaks and shows the state::

    strides after permute(1, 0, 2): expected (4, 12, 1), got (12, 4, 1); permute
    reorders strides the same way it reorders shape

    from learnai.kit import dyadcheck as dc

    @case("permute reorders shape and strides", public=True)
    def permute(ctx):
        dd = ctx.solution
        d, t = dc.pair(dd, dc.nest(list(range(24)), (2, 3, 4)))
        dc.check_view(
            d.permute(1, 0, 2), t.permute(1, 0, 2), "permute(1, 0, 2)", root=(d, t),
            rule="permute reorders strides the same way it reorders shape",
        )

The opaque and counting devices of ``libraries/dyad/testing_devices.py`` are built on
the learner's own ``Device`` class by ``devices(dd)``.

The helpers follow ``libraries/dyad/test_dyad.py``, the tests of the reference library.
Importing this module imports torch. Import it at the top of ``tests.py``, so that the
import happens while the tests are loaded and not inside a case's time limit.
"""

from __future__ import annotations

import math
import random
import sys
import types
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch

from learnai.judge.errors import CheckFailure

#: dyad's dtypes by name; each has the same name in torch.
DTYPES = ("float32", "float64", "int64", "bool")

#: The rule a result breaks, per compared property, when the test gives none.
RULES = {
    "type": "the result is a Tensor of the library",
    "shape": "the result has the shape PyTorch gives",
    "dtype": "the result has the dtype PyTorch gives",
    "values": "element (i0, ..., ik) is read at offset + sum(i_d * strides[d])",
    "strides": "strides are counted in elements and follow the operation, as in PyTorch",
    "offset": "the offset is the storage position of the view's first element",
    "contiguity": "a tensor is contiguous when its elements lie in storage in row-major order",
    "storage": "a view shares the storage of the tensor it came from; a copy has its own",
    "base": "`_base` is the tensor the storage was first made for (the root), not the parent view",
    "object": (
        "an operation that returns a view returns a new tensor object, also when the view "
        "has the offset, shape, and strides of the tensor it came from"
    ),
    "fresh": "a new tensor owns a storage of exactly its elements, in row-major order",
    "error": "an operation fails where PyTorch fails, with the same kind of error",
}


def torch_dtype(dtype: Any) -> Any:
    """The torch dtype for a dyad dtype, or for its name."""
    name = dtype if isinstance(dtype, str) else dtype.name
    if name not in DTYPES:
        raise ValueError(f"not a dyad dtype: {name!r}")
    return getattr(torch, name)


def dyad_dtype(dd: Any, dtype: Any) -> Any:
    """The library's dtype object for a name (or the object itself)."""
    return getattr(dd, dtype) if isinstance(dtype, str) else dtype


# -- building the same tensor twice ------------------------------------------------------


def nest(flat: Sequence[Any], shape: Sequence[int]) -> Any:
    """Nested lists of ``shape`` from a flat list in row-major order."""
    flat = list(flat)
    if not shape:
        return flat[0]
    step = len(flat) // shape[0] if shape[0] else 0
    return [nest(flat[i * step : (i + 1) * step], shape[1:]) for i in range(shape[0])]


def values(rng: random.Random, n: int, dtype: Any = "float32") -> list[Any]:
    """``n`` random elements of a dtype: bools, small integers, or floats with 3 decimals."""
    name = dtype if isinstance(dtype, str) else dtype.name
    if name == "bool":
        return [rng.random() < 0.5 for _ in range(n)]
    if name == "int64":
        return [rng.randint(-4, 4) for _ in range(n)]
    return [round(rng.uniform(-3, 3), 3) for _ in range(n)]


def pair(dd: Any, data: Any, dtype: Any = "float32", device: Any = None) -> tuple[Any, Any]:
    """``dd.tensor(data)`` and ``torch.tensor(data)`` with the same elements and dtype."""
    d = dd.tensor(data, dtype=dyad_dtype(dd, dtype), device=device)
    return d, torch.tensor(data, dtype=torch_dtype(dtype))


def random_pair(
    dd: Any,
    rng: random.Random,
    shape: Sequence[int],
    dtype: Any = "float32",
    device: Any = None,
    draw: Callable[[random.Random, int, Any], list[Any]] | None = None,
) -> tuple[Any, Any]:
    """A contiguous tensor of ``shape`` with random elements, in ``dd`` and in torch.

    ``draw(rng, n, dtype)`` returns the ``n`` elements; the default is ``values``. A
    lesson whose results depend on the values (sums that must be exact, say) passes
    its own. A shape with a 0 in it gives a tensor of that shape with no elements:
    nested lists cannot say ``(0, 3)``, so the record is laid over an empty storage.
    """
    shape = tuple(shape)
    if 0 in shape:
        t = torch.zeros(shape, dtype=torch_dtype(dtype))
        return raw_pair(dd, [], shape, tuple(t.stride()), 0, dtype, device)[0], t
    flat = (draw or values)(rng, math.prod(shape), dtype)
    return pair(dd, nest(flat, shape), dtype, device)


def strided_pair(
    dd: Any,
    rng: random.Random,
    shape: Sequence[int],
    dtype: Any = "float32",
    device: Any = None,
    draw: Callable[[random.Random, int, Any], list[Any]] | None = None,
) -> tuple[Any, Any]:
    """Like ``random_pair``, but both are permuted, stepped views with a nonzero offset.

    Needs slicing and ``permute`` in the library (lesson ``dyad-permute-squeeze`` on).
    ``draw`` is that of ``random_pair``.
    """
    if not shape:
        return random_pair(dd, rng, shape, dtype, device, draw)
    order = list(range(len(shape)))
    rng.shuffle(order)
    big = [2 * shape[axis] + 1 for axis in order]
    d, t = random_pair(dd, rng, big, dtype, device, draw)
    steps = (slice(1, None, 2),) * len(shape)
    back = [order.index(axis) for axis in range(len(shape))]
    return d[steps].permute(*back), t[steps].permute(*back)


def raw_pair(
    dd: Any,
    flat: Sequence[Any],
    shape: Sequence[int],
    strides: Sequence[int],
    offset: int = 0,
    dtype: Any = "float32",
    device: Any = None,
) -> tuple[Any, Any]:
    """A tensor laid directly over the flat list ``flat`` with the given strides and offset.

    The library's side is ``dd.Tensor(dd.Storage(...), shape, strides, offset)``; torch's
    is ``torch.tensor(flat).as_strided(shape, strides, offset)``. It needs nothing of the
    library but ``Storage`` and ``Tensor``, so it works from the first lesson.
    """
    spec = device if device is not None else "python"
    target = dd._find_device(spec) if isinstance(spec, str) else spec
    storage = dd.Storage(target, dyad_dtype(dd, dtype), values=list(flat))
    d = dd.Tensor(storage, tuple(shape), tuple(strides), offset)
    t = torch.tensor(list(flat), dtype=torch_dtype(dtype))
    return d, t.as_strided(tuple(shape), tuple(strides), offset)


# -- comparing -------------------------------------------------------------------------


def tolerance(dtype: Any) -> float:
    """The relative tolerance for values of a dtype: exact unless floating point."""
    name = dtype if isinstance(dtype, str) else dtype.name
    return {"float32": 2e-6, "float64": 1e-12}.get(name, 0.0)


def _same(a: Any, b: Any, tol: float) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        if math.isinf(a) or math.isinf(b):
            return a == b
        return abs(a - b) <= tol * max(1.0, abs(a), abs(b))
    return a == b


def _difference(got: Any, want: Any, tol: float, at: tuple[int, ...] = ()) -> tuple | None:
    """The first place two nested lists differ: ``(index, got, expected)``, or None."""
    if isinstance(want, list):
        if not isinstance(got, list) or len(got) != len(want):
            return at, got, want
        for i, (g, w) in enumerate(zip(got, want, strict=True)):
            found = _difference(g, w, tol, (*at, i))
            if found is not None:
                return found
        return None
    return None if _same(got, want, tol) else (at, got, want)


def contiguity(x: Any) -> bool | None:
    """``x.is_contiguous()``, or None when the library does not have the method yet.

    "Not yet" is a missing method and also one that is a stub (``is_stub``): the stub
    of the lesson that writes ``is_contiguous``. The cases of the lessons before it
    then compare everything but contiguity, as they did before the stub was put into
    the file.
    """
    if not hasattr(x, "is_contiguous"):
        return None
    try:
        return bool(x.is_contiguous())
    except NotImplementedError as error:
        if not is_stub(error):
            raise
        return None


def describe(x: Any) -> str:
    """One line of state for a dyad or torch tensor: shape, strides, offset, contiguity."""
    try:
        parts = [f"shape {tuple(x.shape)}", f"strides {tuple(x.stride())}"]
        parts.append(f"offset {x.storage_offset()}")
        contiguous = contiguity(x)
        if contiguous is not None:
            parts.append("contiguous" if contiguous else "not contiguous")
        return ", ".join(parts)
    except Exception as exc:  # noqa: BLE001 - a half-built library may fail anywhere
        return f"(state not readable: {type(exc).__name__}: {exc})"


def _fail(prop: str, what: str, expected: Any, got: Any, rule: str | None, d: Any, t: Any) -> None:
    label = {
        "storage": "shared storage", "base": "`_base`", "type": "type of the result",
        "object": "the result",
    }.get(prop, prop)  # fmt: skip
    message = f"{label} after {what}: expected {expected}, got {got}; {rule or RULES[prop]}"
    detail = f"{what}\n  dyad   {describe(d)}\n  torch  {describe(t)}\n"
    raise CheckFailure(message, detail)


def _check_kind(d: Any, t: Any, what: str, dd: Any, rule: str | None) -> str:
    """Type, shape, and dtype. Returns the name of the dtype."""
    if dd is not None and not isinstance(d, dd.Tensor):
        _fail("type", what, "a Tensor", type(d).__name__, rule, d, t)
    if not all(hasattr(d, name) for name in ("shape", "dtype", "tolist")):
        _fail("type", what, "a Tensor", type(d).__name__, rule, d, t)
    if tuple(d.shape) != tuple(t.shape):
        _fail("shape", what, tuple(t.shape), tuple(d.shape), rule, d, t)
    name = getattr(d.dtype, "name", repr(d.dtype))
    if name not in DTYPES or torch_dtype(name) != t.dtype:
        _fail("dtype", what, str(t.dtype).removeprefix("torch."), name, rule, d, t)
    return name


def _check_values(d: Any, t: Any, what: str, tol: float, rule: str | None) -> None:
    state = f"{what}\n  dyad   {describe(d)}\n  torch  {describe(t)}\n"
    try:
        got = d.tolist()
    except NotImplementedError as error:
        if is_stub(error):
            raise
        raise CheckFailure(
            f"values after {what}: reading them raised NotImplementedError: {error}; "
            f"{rule or RULES['values']}",
            state,
        ) from error
    except Exception as error:  # a wrong layout reads outside the storage
        raise CheckFailure(
            f"values after {what}: reading them raised {type(error).__name__}: {error}; "
            f"{rule or RULES['values']}",
            state,
        ) from error
    found = _difference(got, t.tolist(), tol)
    if found is not None:
        at, got_item, want = found
        where = f"values at index {at}" if at else "value"
        raise CheckFailure(
            f"{where} after {what}: expected {want!r}, got {got_item!r}; {rule or RULES['values']}",
            f"{state}expected\n  {t.tolist()}\ngot\n  {got}\n",
        )


def check(d: Any, t: Any, what: str = "the operation", *, dd: Any = None, exact: bool = False,
          rule: str | None = None) -> None:  # fmt: skip
    """The dyad tensor ``d`` matches the torch tensor ``t`` in shape, dtype, and values.

    ``what`` names the operation in the message (``"permute(1, 0, 2)"``). ``rule``
    replaces the default sentence about the rule that was broken. Floats are compared
    with ``tolerance`` of the dtype, or exactly with ``exact=True``. ``dd``, when
    given, also requires ``d`` to be a ``dd.Tensor``.
    """
    name = _check_kind(d, t, what, dd, rule)
    _check_values(d, t, what, 0.0 if exact else tolerance(name), rule)


def same_storage(a: Any, b: Any) -> bool:
    """Whether two tensors of one library (both dyad, or both torch) share storage."""
    if hasattr(a, "_storage"):
        return a._storage is b._storage
    return a.untyped_storage()._cdata == b.untyped_storage()._cdata


def check_view(
    d: Any,
    t: Any,
    what: str = "the operation",
    *,
    root: tuple[Any, Any] | None = None,
    dd: Any = None,
    rule: str | None = None,
) -> None:
    """``check`` with exact values, plus the layout: strides, offset, and contiguity.

    The order is shape, dtype, strides, offset, contiguity, values, then storage.
    Contiguity is compared when the library has ``is_contiguous`` (``contiguity``).

    ``root=(root_d, root_t)``: the tensors the operation was applied to. Then ``d``
    must share storage with ``root_d`` exactly when torch's result shares it, and when
    it does, ``d._base`` must be the tensor that owns the storage. When torch returns
    a new object and not ``root_t`` itself, ``d`` must not be ``root_d`` itself.
    """
    _check_kind(d, t, what, dd, rule)
    # The layout first: with wrong strides or a wrong offset the values are wrong too,
    # and the layout is the mistake to report.
    if tuple(d.stride()) != tuple(t.stride()):
        _fail("strides", what, tuple(t.stride()), tuple(d.stride()), rule, d, t)
    if d.storage_offset() != t.storage_offset():
        _fail("offset", what, t.storage_offset(), d.storage_offset(), rule, d, t)
    contiguous = contiguity(d)
    if contiguous is not None and contiguous != t.is_contiguous():
        _fail("contiguity", what, t.is_contiguous(), contiguous, rule, d, t)
    _check_values(d, t, what, 0.0, rule)
    if root is None:
        return
    root_d, root_t = root
    shared = same_storage(t, root_t)
    if same_storage(d, root_d) != shared:
        expected = "a view of the same storage" if shared else "a new storage"
        got = "a new storage" if shared else "a view of the same storage"
        _fail("storage", what, expected, got, rule, d, t)
    if d is root_d:
        if t is not root_t:
            got = "the tensor the operation was applied to (`result is x`)"
            _fail("object", what, "a new tensor object", got, None, d, t)
    elif shared:
        owner = root_d if root_d._base is None else root_d._base
        if d._base is not owner:
            got = "None" if d._base is None else "another tensor"
            _fail("base", what, "the tensor that owns the storage", got, rule, d, t)


def check_new_view(d: Any, source: Any, what: str = "the operation") -> None:
    """``d`` is a new tensor object over the storage of ``source``, with the root as ``_base``.

    ``source`` is the dyad tensor the operation was applied to. Use it where PyTorch
    returns a new view although nothing in the record changes: ``x[...]``,
    ``x.transpose(1, 1)``, a ``squeeze`` that removes nothing.
    """
    state = f"{what}\n  dyad   {describe(d)}\n"
    if d is source:
        raise CheckFailure(
            f"the result after {what}: expected a new tensor object, got the tensor the "
            f"operation was applied to (`result is x`); {RULES['object']}",
            state,
        )
    if getattr(d, "_storage", None) is not source._storage:
        raise CheckFailure(
            f"shared storage after {what}: expected a view of the same storage, got a new "
            f"storage; {RULES['storage']}",
            state,
        )
    owner = source if source._base is None else source._base
    if d._base is not owner:
        got = "None" if d._base is None else "another tensor"
        raise CheckFailure(
            f"`_base` after {what}: expected the tensor that owns the storage, got {got}; "
            f"{RULES['base']}",
            state,
        )


def check_fresh(d: Any, what: str = "the operation", rule: str | None = None) -> None:
    """``d`` owns a storage of exactly its elements: a new contiguous tensor, not a view."""
    ok = d._base is None and d.storage_offset() == 0 and d._storage.size == d.numel()
    if ok and contiguity(d) is False:
        ok = False
    if not ok:
        state = f"{describe(d)}, storage of {d._storage.size} elements"
        state += ", `_base` set" if d._base is not None else ""
        raise CheckFailure(
            f"result of {what}: expected a new tensor that owns its storage, got {state}; "
            f"{rule or RULES['fresh']}",
            f"{what}\n  dyad   {state}\n",
        )


# -- errors ----------------------------------------------------------------------------

_KINDS = (IndexError, ValueError, TypeError, RuntimeError)


def is_stub(error: BaseException) -> bool:
    """Whether ``error`` is the stub of a function not written yet.

    A stub is ``raise NotImplementedError`` with nothing after it: the generated
    starters and the hand-off lines of a chain have no other form. PyTorch raises
    ``NotImplementedError`` too, always with a message (``argmax(): does not support
    bool input``), and a library that raises what PyTorch raises gives a message as
    well. So a ``NotImplementedError`` with no arguments is a stub, and one with a
    message is an error like any other.
    """
    return isinstance(error, NotImplementedError) and not error.args


def error_kind(error: BaseException) -> type:
    """The class errors are compared by: Index, Value, Type, or RuntimeError; else Exception.

    ``NotImplementedError`` is a ``RuntimeError`` in Python, and it is compared as
    one: where PyTorch raises either, the library may raise either.
    """
    for cls in _KINDS:
        if isinstance(error, cls):
            return cls
    return Exception


def both(
    dyad_call: Callable[[], Any],
    torch_call: Callable[[], Any],
    what: str = "the operation",
    rule: str | None = None,
) -> tuple[Any, Any] | None:
    """Run both calls. Return ``(d, t)``, or None when both raise the same kind of error.

    Fails when only one of them raises, or when they raise different kinds
    (``error_kind``). A stub in the library (``is_stub``: a ``NotImplementedError``
    with no message) is never an answer and is raised as it is. A
    ``NotImplementedError`` with a message is an error like any other: it matches a
    ``RuntimeError`` of PyTorch, of which PyTorch's own ``NotImplementedError`` is one.
    """
    torch_error = dyad_error = None
    d = t = None
    try:
        t = torch_call()
    except Exception as error:  # noqa: BLE001
        torch_error = error
    try:
        d = dyad_call()
    except Exception as error:
        if is_stub(error):
            raise
        dyad_error = error
    because = rule or RULES["error"]
    if torch_error is not None:
        wanted = error_kind(torch_error).__name__
        text = f"PyTorch raises {wanted}: {' '.join(str(torch_error).split())[:200]}"
        if dyad_error is None:
            raise CheckFailure(
                f"{what}: expected {wanted}, got a result; {because}", f"{what}\n  {text}\n"
            )
        if not isinstance(dyad_error, error_kind(torch_error)):
            got = f"{type(dyad_error).__name__}: {dyad_error}"
            raise CheckFailure(
                f"{what}: expected {wanted}, got {type(dyad_error).__name__}; {because}",
                f"{what}\n  {text}\n  dyad raises {got}\n",
            )
        return None
    if dyad_error is not None:
        got = f"{type(dyad_error).__name__}: {dyad_error}"
        raise CheckFailure(
            f"{what}: expected a result, got {type(dyad_error).__name__}; {because}",
            f"{what}\n  PyTorch returns a result\n  dyad raises {got}\n",
        ) from dyad_error
    return d, t


def check_raises(
    dyad_call: Callable[[], Any],
    torch_call: Callable[[], Any],
    what: str = "the operation",
    rule: str | None = None,
) -> None:
    """Both calls raise, and the same kind of error. A test of an error condition."""
    try:
        torch_call()
    except Exception:  # noqa: BLE001, S110
        pass
    else:
        raise AssertionError(f"{what}: PyTorch does not raise here; the test is wrong")
    both(dyad_call, torch_call, what, rule)


# -- the testing devices ---------------------------------------------------------------

_DEVICES: dict[int, tuple[Any, types.ModuleType]] = {}


def _testing_devices_path() -> Path:
    from learnai import assets
    from learnai.judge.context import current_or_none
    from learnai.problem import find_root

    roots = []
    ctx = current_or_none()
    if ctx is not None:
        roots.append(assets.root_of(ctx.problem.path))
    roots += [find_root(), Path(__file__).resolve().parents[4]]
    for root in roots:
        path = root / "libraries" / "dyad" / "testing_devices.py"
        if path.is_file():
            return path
    raise FileNotFoundError("libraries/dyad/testing_devices.py was not found in the content root")


def devices(dd: Any) -> types.ModuleType:
    """``libraries/dyad/testing_devices.py`` built on the library ``dd``.

    The module has ``OpaqueDevice`` (buffers that cannot be indexed outside the
    device), ``CountingDevice`` (counts every call of the device contract in
    ``.calls``), and the name lists ``MEMORY`` and ``KERNELS``. Both devices subclass
    ``dd.Device`` and do their work on a ``dd.PythonDevice``, so they test the
    learner's front end and kernels together. One module is built per library.
    """
    cached = _DEVICES.get(id(dd))
    if cached is not None and cached[0] is dd:
        return cached[1]
    path = _testing_devices_path()
    module = types.ModuleType("learnai_dyad_testing_devices")
    module.__file__ = str(path)
    missing = object()
    previous = sys.modules.get("dyad", missing)
    sys.modules["dyad"] = dd  # the file says `import dyad as dd`
    try:
        exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), module.__dict__)  # noqa: S102
    finally:
        if previous is missing:
            sys.modules.pop("dyad", None)
        else:
            sys.modules["dyad"] = previous  # type: ignore[assignment]
    _DEVICES[id(dd)] = (dd, module)
    return module


def opaque_device(dd: Any, name: str = "opaque", dtypes: Any = None) -> Any:
    """A device whose buffers refuse indexing, slicing, ``len``, and iteration.

    Pass it as ``device=`` to the library's constructors. A front end that reads or
    writes a buffer itself, instead of asking the device, fails on it with a
    ``TypeError`` that says so.
    """
    return devices(dd).OpaqueDevice(name=name, dtypes=dtypes)


def counting_device(dd: Any, name: str = "counting", inner: Any = None) -> Any:
    """A device that counts every contract call in ``.calls`` (a ``Counter``).

    ``.reset()`` clears the counts; ``.kernel_calls()`` gives the nonzero kernel
    counts as a dict. ``calls["read"]`` and ``calls["write"]`` are single-element
    reads and writes, the sign of a Python loop in the front end.
    """
    return devices(dd).CountingDevice(name=name, inner=inner)


def check_calls(device: Any, expected: dict[str, int], what: str = "the operation",
                rule: str | None = None) -> None:  # fmt: skip
    """The counting device ran exactly the kernel calls ``expected`` since its last reset,
    and no single-element reads or writes beyond those ``expected`` lists."""
    got = dict(device.kernel_calls())
    for name in ("read", "write"):
        if device.calls[name]:
            got[name] = device.calls[name]
    if got != expected:
        because = rule or "the front end computes metadata and hands every loop to a kernel"
        raise CheckFailure(
            f"device calls during {what}: expected {expected}, got {got}; {because}",
            f"{what}\n  all calls  {dict(device.calls)}\n",
        )
