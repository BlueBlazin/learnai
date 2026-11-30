"""Tests for dyad-devices, a lesson of the chain `dyad` (the devices group).

Covers device registration and lookup, Tensor.device, cross-device Tensor.to / _to_device,
unsupported dtype refusal in Storage.__init__, mixed-device RuntimeError in _common_device,
whole-library execution on opaque buffers, and kernel-call cost on a counting device.

Which case is written for which mutant:
    register_device_returns_none            worked_example, registry_and_factories
    to_device_returns_same_storage          worked_example, to_device_views_and_dtypes
    to_device_copies_whole_storage          worked_example, to_device_views_and_dtypes
    to_device_ignores_strides               worked_example, to_device_views_and_dtypes
    to_device_always_copies_same_device     worked_example, to_device_views_and_dtypes, kernel_calls_views_and_ops
    to_device_indexes_buffer                worked_example, opaque_buffer_whole_library
    to_device_uses_element_reads            to_device_views_and_dtypes, kernel_calls_views_and_ops
    storage_ignores_unsupported_dtype       worked_example, unsupported_dtype_refusal
    common_device_allows_mixing             mixing_devices_raises
    to_dtype_allocates_on_default           results_stay_on_device
"""

import random

import torch

from learnai.judge import case, check
from learnai.kit import dyadcheck as dc

DTYPES = ("float32", "float64", "int64", "bool")

REGISTRY = (
    "register_device(dev) stores dev under dev.name in _devices and returns dev; "
    "dd.device(name) returns the registered device and raises RuntimeError if unknown"
)
TO_DEVICE = (
    "to(device) returns self when already on that device; otherwise it packs with "
    "contiguous(), slices [offset : offset + numel] from _storage.tolist(), and uploads "
    "into a fresh storage of numel() cells on the target device"
)
DTYPE_REFUSAL = (
    "Storage.__init__ checks device.supports(dtype) and raises TypeError when false"
)
MIXING = (
    "_common_device raises RuntimeError whenever two tensors live on different devices"
)
STAY_ON_DEVICE = "every operation allocates its result on the device of its inputs"
OPAQUE_RULE = (
    "the front end never indexes, slices, measures, or iterates a buffer directly; "
    "all buffer access goes through the Device contract"
)
COST_VIEWS = "a view or same-device to() operation makes zero calls to the device"
COST_KERNELS = (
    "contiguous operations make the expected kernel calls with no extra copies "
    "and no single-element host reads or writes"
)


def _register_temp(ctx, dd, dev):
    """Register `dev` via dd.register_device and remove it when the case finishes."""
    name = dev.name
    had = name in dd._devices
    prev = dd._devices.get(name)

    def cleanup():
        if had:
            dd._devices[name] = prev
        else:
            dd._devices.pop(name, None)

    ctx.defer(cleanup)
    ret = dd.register_device(dev)
    check.that(
        ret is dev,
        f"register_device({name!r}) returned {ret!r}, expected the device itself; {REGISTRY}",
    )
    return dev


def _make_no_float64_python_device(dd, name="no-float64-py"):
    """A PythonDevice subclass that omits float64 from dtypes without guarding allocate() itself.

    Because PythonDevice.allocate and upload do not check supports(dtype), this tests that
    Storage.__init__ itself enforces device.supports(dtype).
    """

    class _RestrictedPythonDevice(dd.PythonDevice):
        dtypes = (dd.float32, dd.int64, dd.bool)

        def __init__(self, dev_name):
            self.name = dev_name

    return _RestrictedPythonDevice(name)


@case("the statement's examples: register_device, to(device) on offset and transposed views, and dtype refusal", public=True)
def worked_example(ctx):
    dd = ctx.solution
    opaque = dc.opaque_device(dd, name="opaque-ex")
    ret = _register_temp(ctx, dd, opaque)
    check.that(
        ret is opaque,
        f"register_device(opaque) returned {ret!r}, expected the device itself; {REGISTRY}",
    )
    check.that(
        dd.device("opaque-ex") is opaque,
        f"dd.device('opaque-ex') did not return the registered device; {REGISTRY}",
    )

    x = dd.arange(10)
    v = x[2:5]
    moved = v.to("opaque-ex")
    dc.check(moved, torch.arange(10)[2:5], "dd.arange(10)[2:5].to('opaque-ex')", dd=dd, exact=True, rule=TO_DEVICE)
    dc.check_fresh(moved, "dd.arange(10)[2:5].to('opaque-ex')", TO_DEVICE)
    check.that(
        moved.device is opaque and moved._storage is not v._storage,
        f"moved.device is {moved.device!r} (expected {opaque!r}) or shared storage; {TO_DEVICE}",
    )
    check.that(
        moved.to("opaque-ex") is moved,
        f"moved.to('opaque-ex') returned a new object instead of moved itself; {TO_DEVICE}",
    )

    m = dd.arange(6).view(2, 3).mT
    mt = m.to("opaque-ex")
    dc.check(mt, torch.arange(6).view(2, 3).mT, "m.mT.to('opaque-ex')", dd=dd, exact=True, rule=TO_DEVICE)
    dc.check_fresh(mt, "m.mT.to('opaque-ex')", TO_DEVICE)
    check.that(mt.stride() == (2, 1) and mt.is_contiguous(), f"m.mT.to('opaque-ex') should be contiguous with strides (2, 1), got {mt.stride()}; {TO_DEVICE}")

    small = _register_temp(ctx, dd, _make_no_float64_python_device(dd, "small-ex"))
    ones = dd.ones(2, device=small)
    check.that((ones + 1).dtype is dd.float32, f"(ones + 1).dtype on float32-only device should be float32; {DTYPE_REFUSAL}")
    check.raises(
        TypeError,
        lambda: dd.ones(2, dtype=dd.float64).to(small),
        label="dd.ones(2, dtype=dd.float64).to(small)",
    )


@case("device registry, unknown device errors, and device= on all factories", public=True)
def registry_and_factories(ctx):
    dd = ctx.solution
    py = dd.device("python")
    check.that(py.name == "python" and "python" in repr(py), f"dd.device('python') has name={py.name!r}, repr={py!r}; {REGISTRY}")
    check.that(dd.zeros(2).device is py, f"default device of dd.zeros(2) should be python, got {dd.zeros(2).device!r}; {REGISTRY}")

    opaque = _register_temp(ctx, dd, dc.opaque_device(dd, name="opaque-reg"))
    extra = _register_temp(ctx, dd, dc.counting_device(dd, name="extra-reg"))
    check.that(extra.name == "extra-reg" and dd.device("extra-reg") is extra, f"register_device did not register and return 'extra-reg'; {REGISTRY}")
    check.that(dd.device(extra) is extra, f"dd.device(Device) should return the Device itself; {REGISTRY}")
    check.that(dd.ones(2, device=extra).device is extra, f"dd.ones(2, device=extra).device should be extra; {REGISTRY}")
    check.that(dd.device("opaque-reg") is dd.zeros(1, device="opaque-reg").device, f"dd.zeros(1, device='opaque-reg').device should match dd.device('opaque-reg'); {REGISTRY}")

    check.raises(RuntimeError, lambda: dd.device("nowhere"), label="dd.device('nowhere')")
    check.raises(RuntimeError, lambda: dd.zeros(2, device="nowhere"), label="dd.zeros(2, device='nowhere')")
    check.raises(RuntimeError, lambda: dd.ones(2).to("nowhere"), label="dd.ones(2).to('nowhere')")

    for dev_spec in ("python", "opaque-reg", opaque):
        target = dd.device(dev_spec)
        g = random.Random(0)
        made = [
            dd.tensor([1, 2], device=dev_spec),
            dd.zeros(2, device=dev_spec),
            dd.ones(2, device=dev_spec),
            dd.full((2,), 3, device=dev_spec),
            dd.arange(3, device=dev_spec),
            dd.rand(2, generator=g, device=dev_spec),
            dd.randn(2, generator=g, device=dev_spec),
        ]
        for t in made:
            check.that(t.device is target, f"factory with device={dev_spec!r} returned tensor on {t.device!r}; {REGISTRY}")

    # Verify given rand and randn work on opaque too.
    a = dd.rand(2, 3, generator=random.Random(5), device="opaque-reg")
    b = dd.rand((2, 3), generator=random.Random(5), device="opaque-reg")
    check.that(a.tolist() == b.tolist() and a.shape == (2, 3) and a.dtype is dd.float32, "dd.rand shape/values/dtype check failed")
    check.that(all(0 <= v < 1 for row in a.tolist() for v in row), "dd.rand values must lie in [0, 1)")
    n = dd.randn(200, generator=random.Random(6), dtype=dd.float64, device="opaque-reg")
    check.that(n.dtype is dd.float64 and abs(sum(n.tolist()) / 200) < 0.3, "dd.randn float64 check failed")
    check.raises(TypeError, lambda: dd.rand(2.0, generator=random.Random(0)), label="dd.rand(2.0, ...)")


@case("to(device) copies strided, offset, 0-d, and empty views without aliasing, and is a no-op on the same device", public=True)
def to_device_views_and_dtypes(ctx):
    dd = ctx.solution
    opaque = _register_temp(ctx, dd, dc.opaque_device(dd, name="opaque-mv"))
    rng = random.Random(ctx.seed)

    for dtype in DTYPES:
        d, t = dc.strided_pair(dd, rng, (2, 3, 4), dtype)
        moved = d.to("opaque-mv")
        dc.check(moved, t, f"strided {dtype} .to('opaque-mv')", dd=dd, exact=True, rule=TO_DEVICE)
        dc.check_fresh(moved, f"strided {dtype} .to('opaque-mv')", TO_DEVICE)
        check.that(moved.device is opaque and moved._storage is not d._storage, f"moved tensor must own fresh storage on opaque; {TO_DEVICE}")
        check.that(d.to("python") is d, f"d.to('python') on python tensor must return self; {TO_DEVICE}")
        check.that(moved.to(opaque) is moved, f"moved.to(opaque) on opaque tensor must return self; {TO_DEVICE}")
        check.that(moved.to("opaque-mv") is moved, f"moved.to('opaque-mv') on opaque tensor must return self; {TO_DEVICE}")

        back = moved.mT.to("python")
        dc.check(back, t.mT, f"moved.mT.to('python') ({dtype})", dd=dd, exact=True, rule=TO_DEVICE)
        dc.check_fresh(back, f"moved.mT.to('python') ({dtype})", TO_DEVICE)
        check.that(back.device is dd.device("python"), f"back.device should be python, got {back.device!r}; {TO_DEVICE}")

    # Mutating moved copy must not affect original.
    d, t = dc.strided_pair(dd, rng, (2, 3, 4), "int64")
    moved = d.to(opaque)
    moved[0, 0, 0] = 999
    dc.check(d, t, "original tensor after writing moved[0, 0, 0] = 999", dd=dd, exact=True, rule=TO_DEVICE)

    # Contiguous slice with nonzero offset must only copy its numel() cells.
    part = dd.arange(10, device="python")[2:5].to("opaque-mv")
    check.that(
        part.tolist() == [2, 3, 4] and part._storage.size == 3 and part.storage_offset() == 0,
        f"dd.arange(10)[2:5].to('opaque-mv'): expected [2, 3, 4] in 3-cell storage at offset 0, "
        f"got {part.tolist()} in {part._storage.size}-cell storage at offset {part.storage_offset()}; {TO_DEVICE}",
    )

    # Call the _to_device helper directly on an offset slice, a same-device tensor, and a transposed view.
    direct = dd.arange(10, device="python")[2:5]._to_device("opaque-mv")
    check.that(
        isinstance(direct, dd.Tensor) and direct.tolist() == [2, 3, 4] and direct._storage.size == 3 and direct.device is opaque,
        f"dd.arange(10)[2:5]._to_device('opaque-mv'): expected [2, 3, 4] in 3-cell storage on opaque, got {direct!r}; {TO_DEVICE}",
    )
    check.that(
        direct._to_device(opaque) is direct,
        f"direct._to_device(opaque) should return self when already on opaque; {TO_DEVICE}",
    )
    direct_back = dd.arange(6, device=opaque).view(2, 3).mT._to_device("python")
    dc.check(direct_back, torch.arange(6).view(2, 3).mT, "m.mT._to_device('python')", dd=dd, exact=True, rule=TO_DEVICE)
    dc.check_fresh(direct_back, "m.mT._to_device('python')", TO_DEVICE)

    # 0-d view with nonzero offset.
    s0 = dd.arange(10)[7].to("opaque-mv")
    check.that(
        s0.shape == () and s0.item() == 7 and s0._storage.size == 1 and s0.device is opaque,
        f"0-d offset view .to('opaque-mv'): expected scalar 7 in 1-cell storage on opaque; {TO_DEVICE}",
    )

    # Empty tensor with non-trivial shape must preserve shape (0, 3) and (2, 0, 3).
    for shape in [(0,), (0, 3), (2, 0, 3)]:
        e = dd.zeros(shape, dtype=dd.float32, device="python")
        em = e.to("opaque-mv")
        check.that(
            em.shape == shape and em._storage.size == 0 and em.device is opaque,
            f"empty tensor {shape} .to('opaque-mv'): expected shape {shape} and 0-cell storage on opaque, "
            f"got shape {em.shape}, size {em._storage.size}, device {em.device!r}; {TO_DEVICE}",
        )


@case("Storage.__init__ refuses dtypes that a device does not support", public=True)
def unsupported_dtype_refusal(ctx):
    dd = ctx.solution
    # First: a PythonDevice subclass whose allocate/upload do NOT guard dtypes themselves,
    # so Storage.__init__ must enforce device.supports(dtype).
    small_py = _register_temp(ctx, dd, _make_no_float64_python_device(dd, "no-f64-py"))
    # Second: an OpaqueDevice without float64.
    small_op = _register_temp(
        ctx,
        dd,
        dc.opaque_device(dd, name="no-f64-opaque", dtypes=[dd.float32, dd.int64, dd.bool]),
    )
    for dev in (small_py, small_op):
        x = dd.ones(2, device=dev)
        check.that((x + 1).dtype is dd.float32, f"x + 1 on {dev.name} should stay float32; {DTYPE_REFUSAL}")
        for label, call in [
            (f"Storage({dev.name}, float64, size=2)", lambda d=dev: dd.Storage(d, dd.float64, size=2)),
            (f"Storage({dev.name}, float64, values=[1.0])", lambda d=dev: dd.Storage(d, dd.float64, values=[1.0])),
            (f"zeros(2, float64, device={dev.name})", lambda d=dev: dd.zeros(2, dtype=dd.float64, device=d)),
            (f"tensor([1.0], float64, device={dev.name!r})", lambda n=dev.name: dd.tensor([1.0], dtype=dd.float64, device=n)),
            (f"x.double() on {dev.name}", lambda t=x: t.double()),
            (f"x.to(float64) on {dev.name}", lambda t=x: t.to(dd.float64)),
            (f"ones(2, float64).to({dev.name})", lambda d=dev: dd.ones(2, dtype=dd.float64).to(d)),
        ]:
            check.raises(TypeError, call, label=label)


@case("mixing tensors on two devices raises RuntimeError across all operations", public=True)
def mixing_devices_raises(ctx):
    dd = ctx.solution
    _register_temp(ctx, dd, dc.opaque_device(dd, name="opaque-mix"))
    a = dd.ones(2, 2)
    b = dd.ones(2, 2, device="opaque-mix")
    mask = dd.tensor([True, False], device="opaque-mix")
    index = dd.tensor([0, 1], device="opaque-mix")

    calls = [
        ("a + b", lambda: a + b),
        ("b * a", lambda: b * a),
        ("a < b", lambda: a < b),
        ("a.maximum(b)", lambda: a.maximum(b)),
        ("dd.where(mask_other, a, a)", lambda: dd.where(mask, a, a)),
        ("dd.where(a > 0, a, b)", lambda: dd.where(a > 0, a, b)),
        ("a.add_(b)", lambda: a.add_(b)),
        ("a.copy_(b)", lambda: a.copy_(b)),
        ("a[0] = b[0]", lambda: a.__setitem__(0, b[0])),
        ("a @ b", lambda: a @ b),
        ("a[index_other]", lambda: a[index]),
        ("a[mask_other]", lambda: a[mask]),
        ("a[index_other] = 1.0", lambda: a.__setitem__(index, 1.0)),
        ("a.gather(0, b.long())", lambda: a.gather(0, b.long())),
        ("a.scatter_(0, b.long(), a)", lambda: a.scatter_(0, b.long(), a)),
        ("a.index_select(0, index_other)", lambda: a.index_select(0, index)),
        ("a.index_add_(0, index_other, a)", lambda: a.index_add_(0, index, a)),
        ("a.masked_fill(mask_other, 1.0)", lambda: a.masked_fill(mask, 1.0)),
        ("dd.cat([a, b])", lambda: dd.cat([a, b])),
        ("dd.stack([a, b])", lambda: dd.stack([a, b])),
    ]
    for label, call in calls:
        try:
            call()
        except NotImplementedError as err:
            if dc.is_stub(err):
                raise
            check.that(False, f"{label}: raised NotImplementedError instead of RuntimeError; {MIXING}")
        except RuntimeError:
            continue
        except Exception as err:  # noqa: BLE001
            check.that(False, f"{label}: raised {type(err).__name__}, expected RuntimeError; {MIXING}")
        else:
            check.that(False, f"{label}: expected RuntimeError for tensors on different devices, got a result; {MIXING}")


@case("every operation allocates its result on the device of its inputs")
def results_stay_on_device(ctx):
    dd = ctx.solution
    _register_temp(ctx, dd, dc.counting_device(dd, name="counting-stay"))
    _register_temp(ctx, dd, dc.opaque_device(dd, name="opaque-stay"))
    rng = random.Random(ctx.seed)
    for dev_name in ("python", "counting-stay", "opaque-stay"):
        target = dd.device(dev_name)
        a, ta = dc.random_pair(dd, rng, (3, 4), "float32", device=dev_name)
        b, tb = dc.random_pair(dd, rng, (4,), "float32", device=dev_name)
        idx, tidx = dc.pair(dd, [0, 2], "int64", device=dev_name)
        ops = [
            ("a + b", a + b, ta + tb),
            ("a + 1", a + 1, ta + 1),
            ("-a", -a, -ta),
            ("a.exp()", a.exp(), ta.exp()),
            ("a > b", a > b, ta > tb),
            ("dd.where(a > 0, a, b)", dd.where(a > 0, a, b), torch.where(ta > 0, ta, tb)),
            ("a.sum(0)", a.sum(0), ta.sum(0)),
            ("a.argmax(1)", a.argmax(1), ta.argmax(1)),
            ("a @ b", a @ b, ta @ tb),
            ("a[idx]", a[idx], ta[tidx]),
            ("a[a > 0]", a[a > 0], ta[ta > 0]),
            ("a.nonzero()", a.nonzero(), ta.nonzero()),
            ("dd.cat([a, a])", dd.cat([a, a]), torch.cat([ta, ta])),
            ("dd.stack([b, b])", dd.stack([b, b]), torch.stack([tb, tb])),
            ("a.clone()", a.clone(), ta.clone()),
            ("a.long()", a.long(), ta.long()),
            ("a.to(float64)", a.to(dd.float64), ta.to(torch.float64)),
            ("a.mT.reshape(12)", a.mT.reshape(12), ta.mT.reshape(12)),
            ("a.masked_fill(a > 0, 1.0)", a.masked_fill(a > 0, 1.0), ta.masked_fill(ta > 0, 1.0)),
            ("a.index_select(0, idx)", a.index_select(0, idx), ta.index_select(0, tidx)),
            ("a.max(1).indices", a.max(1).indices, ta.max(1).indices),
        ]
        for label, got, want in ops:
            check.that(
                got.device is target,
                f"{label} on {dev_name}: result is on {got.device!r}, expected {target!r}; {STAY_ON_DEVICE}",
            )
            dc.check(got, want, f"{label} on {dev_name}", dd=dd, rule=STAY_ON_DEVICE)


@case("whole-library audit on an opaque-buffer device: no front-end code touches a buffer")
def opaque_buffer_whole_library(ctx):
    dd = ctx.solution
    opaque = _register_temp(ctx, dd, dc.opaque_device(dd, name="opaque-audit"))
    # Confirm OpaqueBuffer itself refuses every direct buffer touch.
    buf = dd.arange(4, device="opaque-audit")._storage.buffer
    for label, touch in [
        ("buf[0]", lambda: buf[0]),
        ("buf[1:]", lambda: buf[1:]),
        ("list(buf)", lambda: list(buf)),
        ("len(buf)", lambda: len(buf)),
    ]:
        check.raises(TypeError, touch, label=label)
    check.raises(TypeError, lambda: buf.__setitem__(0, 1), label="buf[0] = 1")

    rng = random.Random(ctx.seed)
    a, ta = dc.strided_pair(dd, rng, (2, 3, 4), "float32", device=opaque)
    b, tb = dc.strided_pair(dd, rng, (3, 4), "float32", device=opaque)
    c, tc = dc.strided_pair(dd, rng, (2, 4, 5), "float32", device=opaque)

    # Views, broadcasting, elementwise, comparisons, masks, reductions, argmax, matmul.
    dc.check_view(a.permute(2, 0, 1), ta.permute(2, 0, 1), "a.permute(2, 0, 1) on opaque", root=(a, ta), dd=dd, rule=OPAQUE_RULE)
    dc.check_view(a.unfold(2, 2, 1), ta.unfold(2, 2, 1), "a.unfold(2, 2, 1) on opaque", root=(a, ta), dd=dd, rule=OPAQUE_RULE)
    dc.check(a + b, ta + tb, "a + b on opaque", dd=dd, rule=OPAQUE_RULE)
    dc.check((a * 2.0 - b).tanh(), (ta * 2.0 - tb).tanh(), "(a * 2 - b).tanh() on opaque", dd=dd, rule=OPAQUE_RULE)
    dc.check(dd.where(a > 0, a, -b), torch.where(ta > 0, ta, -tb), "dd.where on opaque", dd=dd, rule=OPAQUE_RULE)
    dc.check(a.sum((0, 2), keepdim=True), ta.sum((0, 2), keepdim=True), "a.sum on opaque", dd=dd, rule=OPAQUE_RULE)
    dc.check(a.amax(1), ta.amax(1), "a.amax on opaque", dd=dd, rule=OPAQUE_RULE)
    dc.check(a.argmax(2), ta.argmax(2), "a.argmax on opaque", dd=dd, exact=True, rule=OPAQUE_RULE)
    dc.check(a @ c, ta @ tc, "a @ c on opaque", dd=dd, rule=OPAQUE_RULE)

    # Indexing, gather, scatter_add_, index_put_, index_add_, cat, stack, split, to(device).
    idx, tidx = dc.pair(dd, [[[0, 3], [2, 1], [1, 0]], [[3, 2], [0, 1], [2, 3]]], "int64", device=opaque)
    dc.check(a.gather(2, idx), ta.gather(2, tidx), "a.gather on opaque", dd=dd, exact=True, rule=OPAQUE_RULE)

    dst = dd.zeros(2, 3, 4, device=opaque)
    tdst = torch.zeros(2, 3, 4)
    src = dd.ones(2, 3, 2, device=opaque)
    tsrc = torch.ones(2, 3, 2)
    dst.scatter_add_(2, idx, src)
    tdst.scatter_add_(2, tidx, tsrc)
    dc.check(dst, tdst, "dst.scatter_add_ on opaque", dd=dd, exact=True, rule=OPAQUE_RULE)

    row_idx, trow_idx = dc.pair(dd, [0, 1, 0], "int64", device=opaque)
    add_src, tadd_src = dc.random_pair(dd, rng, (3, 3, 4), "float32", device=opaque)
    dst.index_add_(0, row_idx, add_src)
    tdst.index_add_(0, trow_idx, tadd_src)
    dc.check(dst, tdst, "dst.index_add_ on opaque", dd=dd, rule=OPAQUE_RULE)

    dst.index_put_((dd.tensor([1, 1], device=opaque),), dd.ones(2, 3, 4, device=opaque), accumulate=True)
    tdst.index_put_((torch.tensor([1, 1]),), torch.ones(2, 3, 4), accumulate=True)
    dc.check(dst, tdst, "dst.index_put_ on opaque", dd=dd, rule=OPAQUE_RULE)

    cat_d = dd.cat([a, dst], dim=1)
    cat_t = torch.cat([ta, tdst], dim=1)
    dc.check(cat_d, cat_t, "dd.cat on opaque", dd=dd, rule=OPAQUE_RULE)
    dc.check(cat_d.to("python"), cat_t, "opaque -> python transfer", dd=dd, rule=OPAQUE_RULE)


@case("on a counting device: views make 0 calls, ops make exact kernel calls, and to(device) downloads once")
def kernel_calls_views_and_ops(ctx):
    dd = ctx.solution
    counting = _register_temp(ctx, dd, dc.counting_device(dd, name="counting-cost"))
    g = random.Random(ctx.seed)
    a = dd.rand(3, 4, generator=g, device=counting)
    b = dd.rand(3, 4, generator=g, device=counting)
    row = dd.rand(4, generator=g, device=counting)
    index = dd.tensor([[0], [2]], device=counting)

    def all_non_alloc(call):
        counting.reset()
        call()
        calls = dict(counting.calls)
        calls.pop("allocate", None)
        return calls

    # 1. View and no-op operations must make zero device calls of any kind.
    views = [
        ("a.permute(1, 0)", lambda: a.permute(1, 0)),
        ("a.mT", lambda: a.mT),
        ("a[1:, ::2]", lambda: a[1:, ::2]),
        ("a[None, 0, ...]", lambda: a[None, 0, ...]),
        ("a.unsqueeze(0).squeeze(0)", lambda: a.unsqueeze(0).squeeze(0)),
        ("row.expand(3, 4)", lambda: row.expand(3, 4)),
        ("dd.broadcast_tensors(a, row)", lambda: dd.broadcast_tensors(a, row)),
        ("a.view(2, 6)", lambda: a.view(2, 6)),
        ("a.reshape(-1)", lambda: a.reshape(-1)),
        ("a.flatten()", lambda: a.flatten()),
        ("a.diagonal()", lambda: a.diagonal()),
        ("a.unfold(1, 2, 1)", lambda: a.unfold(1, 2, 1)),
        ("a.as_strided((2, 2), (4, 1))", lambda: a.as_strided((2, 2), (4, 1))),
        ("a.contiguous()", lambda: a.contiguous()),
        ("a.split(2)", lambda: a.split(2)),
        ("a.chunk(2, 1)", lambda: a.chunk(2, 1)),
        ("a.unbind()", lambda: a.unbind()),
        ("a.to(dd.float32)", lambda: a.to(dd.float32)),
        ("a.to(counting)", lambda: a.to(counting)),
        ("a.to('counting-cost')", lambda: a.to("counting-cost")),
        ("metadata reads", lambda: (a.shape, a.stride(), a.is_contiguous(), a.numel(), a.device)),
    ]
    for label, call in views:
        counting.reset()
        call()
        got = {k: v for k, v in counting.calls.items() if v}
        check.that(not got, f"device calls during {label}: expected none, got {got}; {COST_VIEWS}")

    # 2. Exact single-kernel operations (no host read/write/download).
    exact_ops = [
        ("a + b", lambda: a + b, {"binary": 1}),
        ("a * b.mT.mT", lambda: a * b.mT.mT, {"binary": 1}),
        ("a < b", lambda: a < b, {"binary": 1}),
        ("a + row (broadcast)", lambda: a + row, {"binary": 1}),
        ("a.exp()", lambda: a.exp(), {"unary": 1}),
        ("-a", lambda: -a, {"unary": 1}),
        ("a.add_(b)", lambda: a.add_(b), {"binary": 1}),
        ("dd.where(a > b, a, b)", lambda: dd.where(a > b, a, b), {"binary": 1, "where": 1}),
        ("a.clone()", lambda: a.clone(), {"copy": 1}),
        ("a.mT.contiguous()", lambda: a.mT.contiguous(), {"copy": 1}),
        ("a.mT.reshape(12)", lambda: a.mT.reshape(12), {"copy": 1}),
        ("a.long()", lambda: a.long(), {"copy": 1}),
        ("a.copy_(b)", lambda: a.copy_(b), {"copy": 1}),
        ("a.fill_(1.0)", lambda: a.fill_(1.0), {"fill": 1}),
        ("dd.full((2, 3), 2.0)", lambda: dd.full((2, 3), 2.0, device=counting), {"fill": 1}),
        ("dd.zeros(2, 3)", lambda: dd.zeros(2, 3, device=counting), {}),
        ("a @ b.mT", lambda: a @ b.mT, {"matmul": 1}),
        ("a @ row", lambda: a @ row, {"matmul": 1}),
        ("dd.cat([a, b])", lambda: dd.cat([a, b]), {"copy": 2}),
        ("a[0, 1] = 5.0", lambda: a.__setitem__((0, 1), 5.0), {"write": 1}),
        ("a[0, 1].item()", lambda: a[0, 1].item(), {"read": 1}),
    ]
    for label, call, want in exact_ops:
        counting.reset()
        call()
        dc.check_calls(counting, want, label, COST_KERNELS)
        check.that(
            counting.calls["download"] == 0,
            f"unexpected download during {label}: got {dict(counting.calls)}; {COST_KERNELS}",
        )

    # 3. Reductions: 1 reduce kernel, at most 1 init kernel (fill or copy), 0 host reads/writes/downloads.
    for label, call in [
        ("a.sum()", lambda: a.sum()),
        ("a.sum(1, keepdim=True)", lambda: a.sum(1, keepdim=True)),
        ("a.amax(0)", lambda: a.amax(0)),
    ]:
        calls = all_non_alloc(call)
        host = {k: calls.get(k, 0) for k in ("read", "write", "download")}
        other = {k: v for k, v in calls.items() if k not in ("reduce", "fill", "copy")}
        check.that(
            calls.get("reduce", 0) == 1 and calls.get("fill", 0) + calls.get("copy", 0) <= 1 and not other and not any(host.values()),
            f"device calls during {label}: expected 1 reduce (and at most 1 fill/copy), got {calls}; {COST_KERNELS}",
        )

    # 4. to(device) cost: 1 download and 0 single-element reads (plus 1 copy only if non-contiguous),
    # and 1 upload (no allocate / per-element writes) on the destination device.
    calls_contig = all_non_alloc(lambda: a.to("python"))
    check.that(
        calls_contig == {"download": 1},
        f"device calls during contiguous a.to('python'): expected {{'download': 1}}, got {calls_contig}; {TO_DEVICE}",
    )
    calls_noncontig = all_non_alloc(lambda: a.mT.to("python"))
    check.that(
        calls_noncontig == {"copy": 1, "download": 1},
        f"device calls during non-contiguous a.mT.to('python'): expected {{'copy': 1, 'download': 1}}, got {calls_noncontig}; {TO_DEVICE}",
    )
    host_src = dd.arange(6)
    counting.reset()
    uploaded = host_src.to(counting)
    upload_calls = {k: v for k, v in counting.calls.items() if v}
    check.that(
        upload_calls == {"upload": 1},
        f"device calls during dd.arange(6).to(counting): expected {{'upload': 1}}, got {upload_calls}; {TO_DEVICE}",
    )
    dc.check(uploaded, torch.arange(6), "dd.arange(6).to(counting)", dd=dd, exact=True, rule=TO_DEVICE)

    # 5. tolist, gather, and boolean-mask indexing.
    tolist_calls = all_non_alloc(lambda: a.tolist())
    check.that(
        tolist_calls.get("read", 0) == 12 or tolist_calls.get("download", 0) == 1,
        f"a.tolist() on (3, 4) should read 12 elements or download once, got {tolist_calls}; {COST_KERNELS}",
    )
    gathered = all_non_alloc(lambda: a.gather(1, index.expand(2, 3)))
    check.that(
        gathered.get("take", 0) == 1 and "download" not in gathered,
        f"a.gather calls: expected take=1 and no download, got {gathered}; {COST_KERNELS}",
    )
    masked = all_non_alloc(lambda: a[a > 0])
    check.that(
        masked.get("download", 0) == 1,
        f"a[a > 0] calls: expected 1 download (from nonzero), got {masked}; {COST_KERNELS}",
    )


@case("seeded random cross-device transfers across shapes, strided views, and dtypes")
def random_to_device_roundtrips(ctx):
    dd = ctx.solution
    op1 = _register_temp(ctx, dd, dc.opaque_device(dd, name="opaque-r1"))
    op2 = _register_temp(ctx, dd, dc.opaque_device(dd, name="opaque-r2"))
    rng = random.Random(ctx.seed)
    shapes = [(), (1,), (5,), (2, 3), (1, 4), (2, 1, 3), (0, 3), (2, 0, 3)]
    for _ in range(25):
        shape = rng.choice(shapes)
        dtype = rng.choice(DTYPES)
        if 0 in shape or not shape:
            d, t = dc.random_pair(dd, rng, shape, dtype)
        elif rng.random() < 0.6:
            d, t = dc.strided_pair(dd, rng, shape, dtype)
        else:
            d, t = dc.random_pair(dd, rng, shape, dtype)
            if shape[0] >= 2:
                d, t = d[1:], t[1:]  # contiguous view with nonzero offset
        m1 = d.to("opaque-r1")
        dc.check(m1, t, f"random {dtype} {shape} -> opaque-r1", dd=dd, exact=True, rule=TO_DEVICE)
        dc.check_fresh(m1, f"random {dtype} {shape} -> opaque-r1", TO_DEVICE)
        check.that(m1.device is op1, f"expected device opaque-r1, got {m1.device!r}; {TO_DEVICE}")
        m2 = m1.to(op2)
        dc.check(m2, t, f"random {dtype} {shape} opaque-r1 -> opaque-r2", dd=dd, exact=True, rule=TO_DEVICE)
        dc.check_fresh(m2, f"random {dtype} {shape} opaque-r1 -> opaque-r2", TO_DEVICE)
        check.that(m2.device is op2, f"expected device opaque-r2, got {m2.device!r}; {TO_DEVICE}")
        check.that(m2.to(op2) is m2, f"same-device to() must return self; {TO_DEVICE}")
