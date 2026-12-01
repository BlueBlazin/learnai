"""Tests for nabla-no-grad-detach, a lesson of the chain `nabla`."""

import numpy as np
import torch

import dyad as dd
from learnai.judge import case, check


def _assert_grad_close(got_grad, expected_torch, label, *, rtol=1e-9, atol=1e-9):
    """Compare a leaf's nabla.Tensor .grad against a torch.Tensor .grad."""
    check.that(got_grad is not None, f"{label}: expected a Tensor gradient, got None")
    check.equal(got_grad.shape, tuple(expected_torch.shape), label=f"{label} shape")
    got_arr = np.asarray(got_grad.tolist(), dtype=np.float64)
    exp_arr = expected_torch.detach().cpu().numpy().astype(np.float64)
    check.allclose(got_arr, exp_arr, rtol=rtol, atol=atol, label=label)


@case("verification table: no_grad, enable_grad, detach, and requires_grad_", public=True)
def worked_verification_table(ctx):
    nb = ctx.solution

    # 1. Nested no_grad and enable_grad.
    x = nb.tensor([1.0, 2.0], dtype=dd.float64, requires_grad=True)
    check.that(nb.is_grad_enabled() is True, "grad mode must start enabled")
    with nb.no_grad():
        check.that(nb.is_grad_enabled() is False, "is_grad_enabled must be False inside no_grad")
        y = x * 3.0 + 1.0
        check.that(
            y.requires_grad is False and y.grad_fn is None,
            "ops inside no_grad must produce requires_grad=False and grad_fn=None",
        )
        with nb.enable_grad():
            check.that(nb.is_grad_enabled() is True, "is_grad_enabled must be True inside enable_grad")
            z = x * 2.0
            check.that(
                z.requires_grad is True and z.grad_fn is not None,
                "ops inside nested enable_grad must record grad_fn",
            )
        check.that(
            nb.is_grad_enabled() is False,
            "exiting enable_grad inside no_grad must restore is_grad_enabled() to False",
        )
    check.that(nb.is_grad_enabled() is True, "exiting outer no_grad must restore True")

    # 2. detach() cuts gradient flow and shares storage.
    a = nb.tensor([2.0, 3.0], dtype=dd.float64, requires_grad=True)
    b = a * 2.0
    d = b.detach()
    check.that(d is not b, "detach() must return a new Tensor object")
    check.that(
        d.is_leaf is True and d.requires_grad is False and d.grad_fn is None,
        "detached tensor must be a leaf with requires_grad=False and grad_fn=None",
    )
    check.that(
        d.data._storage is b.data._storage,
        "detach() must share underlying storage with zero copy (d.data._storage is b.data._storage)",
    )
    (a * d).sum().backward()

    at = torch.tensor([2.0, 3.0], dtype=torch.float64, requires_grad=True)
    bt = at * 2.0
    (at * bt.detach()).sum().backward()
    _assert_grad_close(a.grad, at.grad, "a.grad for (a * (2a).detach()).sum()")

    # 3. requires_grad_ rules.
    leaf = nb.tensor([1.0, 2.0], dtype=dd.float64)
    check.that(leaf.requires_grad_(True) is leaf, "requires_grad_ must return self")
    check.that(leaf.requires_grad is True, "leaf.requires_grad must be True after requires_grad_(True)")
    non_leaf = leaf * 2.0
    check.that(
        non_leaf.requires_grad_(True) is non_leaf,
        "non_leaf.requires_grad_(True) is a no-op returning self",
    )
    check.raises(RuntimeError, non_leaf.requires_grad_, False, label="non_leaf.requires_grad_(False)")
    int_t = nb.tensor([1, 2], dtype=dd.int64)
    check.raises(RuntimeError, int_t.requires_grad_, True, label="int64.requires_grad_(True)")


@case("deeply nested no_grad, enable_grad, and set_grad_enabled restore prior state", public=True)
def nested_grad_modes(ctx):
    nb = ctx.solution
    x = nb.tensor([1.0, -2.0, 3.0], dtype=dd.float64, requires_grad=True)

    # Nested no_grad inside no_grad: exiting inner must NOT re-enable grad!
    with nb.no_grad():
        with nb.no_grad():
            check.that(nb.is_grad_enabled() is False, "inner no_grad must be False")
        check.that(
            nb.is_grad_enabled() is False,
            "exiting inner no_grad inside outer no_grad must keep is_grad_enabled() False",
        )
        y = x + 1.0
        check.that(
            y.requires_grad is False and y.grad_fn is None,
            "ops after inner no_grad exit inside outer no_grad must not track grad",
        )
    check.that(nb.is_grad_enabled() is True, "exiting both no_grad blocks must restore True")

    # set_grad_enabled with bool and truthy/falsy ints.
    with nb.set_grad_enabled(0):
        check.that(nb.is_grad_enabled() is False, "set_grad_enabled(0) must disable grad")
        with nb.set_grad_enabled(1):
            check.that(nb.is_grad_enabled() is True, "set_grad_enabled(1) must enable grad")
            w = x * 4.0
            check.that(w.requires_grad is True and w.grad_fn is not None, "set_grad_enabled(1) tracks")
        check.that(nb.is_grad_enabled() is False, "exiting inner set_grad_enabled(1) restores False")
    check.that(nb.is_grad_enabled() is True, "exiting outer set_grad_enabled(0) restores True")


@case("exceptions inside no_grad, enable_grad, and set_grad_enabled always restore _grad_enabled", public=True)
def exception_safety(ctx):
    nb = ctx.solution

    def _boom_no_grad():
        with nb.no_grad():
            check.that(nb.is_grad_enabled() is False, "inside no_grad before raise")
            raise ValueError("boom")

    check.raises(ValueError, _boom_no_grad, label="exception inside no_grad")
    check.that(
        nb.is_grad_enabled() is True,
        "exception inside no_grad must still restore is_grad_enabled() to True",
    )

    def _boom_nested_enable():
        with nb.no_grad():
            try:
                with nb.enable_grad():
                    check.that(nb.is_grad_enabled() is True, "inside nested enable_grad before raise")
                    raise KeyError("nested boom")
            except KeyError:
                check.that(
                    nb.is_grad_enabled() is False,
                    "exception inside nested enable_grad must restore enclosing False state",
                )
                raise

    check.raises(KeyError, _boom_nested_enable, label="exception inside nested enable_grad")
    check.that(
        nb.is_grad_enabled() is True,
        "after unwinding nested blocks, is_grad_enabled() must be True",
    )


@case("detach shares storage/version on views, preserves original, and stops gradient flow", public=True)
def detach_views_and_graph_cut(ctx):
    nb = ctx.solution

    # Non-contiguous view detached: preserves shape, strides, offset, and shared storage + version.
    base = nb.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=dd.float64, requires_grad=True)
    transposed = base.transpose(0, 1)  # shape (3, 2), strides (1, 3)
    d = transposed.detach()
    check.that(d is not transposed, "detach on view must return a new Tensor")
    # Even when requires_grad=False, detach() must return a distinct Tensor sharing storage.
    plain = nb.tensor([1.0, 2.0, 3.0], dtype=dd.float64, requires_grad=False)
    d_plain = plain.detach()
    check.that(
        d_plain is not plain and d_plain.data._storage is plain.data._storage,
        "detach() on a requires_grad=False tensor must return a new Tensor sharing _storage",
    )
    check.equal(d.shape, transposed.shape, label="detached view shape")
    check.equal(d.stride(), transposed.stride(), label="detached view strides")
    check.equal(d.data.storage_offset(), transposed.data.storage_offset(), label="detached view offset")
    check.that(
        d.data._storage is base.data._storage,
        "detached view must share storage with original tensor",
    )
    check.that(
        transposed.requires_grad is True and transposed.grad_fn is not None,
        "detach() must not mutate the original tensor's requires_grad or grad_fn",
    )

    # Mutating through detached data updates shared storage and bumps _version on both.
    v_before = transposed.data._version
    d.data.add_(10.0)
    check.that(
        transposed.data._version == v_before + 1 and d.data._version == v_before + 1,
        "in-place write on detached.data must bump shared storage _version on both tensors",
    )
    check.allclose(
        np.asarray(transposed.tolist(), dtype=np.float64),
        np.asarray([[11.0, 14.0], [12.0, 15.0], [13.0, 16.0]], dtype=np.float64),
        rtol=1e-9,
        atol=1e-9,
        label="shared storage values visible through original view",
    )

    # Multi-path expression with one detached branch and one live branch.
    x_v = [[1.5, -2.0, 0.5], [2.0, 1.0, -1.5]]
    w_v = [[0.5, 1.5, -1.0], [-0.5, 2.0, 0.25]]
    x = nb.tensor(x_v, dtype=dd.float64, requires_grad=True)
    w = nb.tensor(w_v, dtype=dd.float64, requires_grad=True)
    h = x * w
    loss = (h.detach() * x + h * 2.0).sum()
    loss.backward()

    xt = torch.tensor(x_v, dtype=torch.float64, requires_grad=True)
    wt = torch.tensor(w_v, dtype=torch.float64, requires_grad=True)
    ht = xt * wt
    (ht.detach() * xt + ht * 2.0).sum().backward()
    _assert_grad_close(x.grad, xt.grad, "multi-path detached x.grad")
    _assert_grad_close(w.grad, wt.grad, "multi-path detached w.grad")


@case("requires_grad_ in-place toggling, default argument, and error rules match PyTorch 2.15")
def requires_grad_inplace_rules(ctx):
    nb = ctx.solution

    # Float64 and float32 leaves toggle cleanly and return self.
    for dt in (dd.float64, dd.float32):
        leaf = nb.tensor([[1.0, -2.0, 3.0], [0.5, 1.5, -0.5]], dtype=dt)
        check.that(leaf.requires_grad is False, "default leaf requires_grad is False")
        ret1 = leaf.requires_grad_()  # default requires_grad=True
        check.that(ret1 is leaf and leaf.requires_grad is True, "requires_grad_() enables in place")
        ret2 = leaf.requires_grad_(False)
        check.that(ret2 is leaf and leaf.requires_grad is False, "requires_grad_(False) disables in place")
        ret3 = leaf.requires_grad_(True)
        check.that(ret3 is leaf and leaf.requires_grad is True, "requires_grad_(True) re-enables in place")

    # Truthy/falsy ints must be coerced to strict bools.
    coerce_leaf = nb.tensor([1.0, 2.0], dtype=dd.float64)
    coerce_leaf.requires_grad_(1)
    check.that(
        coerce_leaf.requires_grad is True,
        f"requires_grad_(1) must coerce to bool True, got {coerce_leaf.requires_grad!r}",
    )
    coerce_leaf.requires_grad_(0)
    check.that(
        coerce_leaf.requires_grad is False,
        f"requires_grad_(0) must coerce to bool False, got {coerce_leaf.requires_grad!r}",
    )

    # After enabling, backward computes exact gradients; after disabling, ops stop recording.
    p = nb.tensor([2.0, -3.0, 4.0], dtype=dd.float64)
    p.requires_grad_(True)
    (p * p * 0.5).sum().backward()
    pt = torch.tensor([2.0, -3.0, 4.0], dtype=torch.float64, requires_grad=True)
    (pt * pt * 0.5).sum().backward()
    _assert_grad_close(p.grad, pt.grad, "leaf enabled via requires_grad_(True)")

    p.requires_grad_(False)
    out = p * 3.0
    check.that(
        out.requires_grad is False and out.grad_fn is None,
        "after requires_grad_(False), ops on leaf must not track gradients",
    )

    # Non-leaf: requires_grad_(False) raises RuntimeError; requires_grad_(True) is a no-op.
    a = nb.tensor([1.0, 2.0], dtype=dd.float64, requires_grad=True)
    b = a + 1.0
    check.that(b.requires_grad_(True) is b, "non-leaf requires_grad_(True) must return self")
    try:
        b.requires_grad_(False)
        check.that(False, "non-leaf requires_grad_(False) must raise RuntimeError")
    except RuntimeError as exc:
        check.that(
            "leaf" in str(exc).lower(),
            f"non-leaf requires_grad_(False) error should mention leaf, got: {exc}",
        )

    # Non-floating dtypes (int64, bool): True raises RuntimeError, False is a no-op returning self.
    for data, dt in [([1, 2, 3], dd.int64), ([True, False], dd.bool)]:
        t = nb.tensor(data, dtype=dt)
        check.that(t.requires_grad_(False) is t, f"{dt} requires_grad_(False) must be a no-op")
        try:
            t.requires_grad_(True)
            check.that(False, f"{dt} requires_grad_(True) must raise RuntimeError")
        except RuntimeError as exc:
            check.that(
                "floating" in str(exc).lower(),
                f"{dt} requires_grad_(True) error should mention floating point, got: {exc}",
            )


@case("realistic no_grad parameter update and truncated-BPTT detached hidden state")
def no_grad_update_and_detached_state(ctx):
    nb = ctx.solution
    w_v = [[0.4, -0.3], [0.2, 0.5], [-0.1, 0.6]]
    x1_v = [[1.0, -0.5, 0.25], [0.5, 1.0, -0.75]]
    x2_v = [[-0.5, 0.8, 0.1], [0.3, -0.4, 0.9]]

    w = nb.tensor(w_v, dtype=dd.float64, requires_grad=True)
    x1 = nb.tensor(x1_v, dtype=dd.float64)
    x2 = nb.tensor(x2_v, dtype=dd.float64)

    # Step 1 forward + backward, then SGD update inside no_grad.
    h1 = (x1 @ w).tanh()
    (h1 * h1).sum().backward()

    wt = torch.tensor(w_v, dtype=torch.float64, requires_grad=True)
    x1t = torch.tensor(x1_v, dtype=torch.float64)
    x2t = torch.tensor(x2_v, dtype=torch.float64)
    h1t = (x1t @ wt).tanh()
    (h1t * h1t).sum().backward()
    _assert_grad_close(w.grad, wt.grad, "step 1 w.grad")

    with nb.no_grad():
        updated = w - w.grad * 0.1
        check.that(
            updated.requires_grad is False and updated.grad_fn is None,
            "arithmetic inside no_grad update must not build a graph",
        )
        w.data.copy_(updated.data)
        w.grad = None

    with torch.no_grad():
        wt.sub_(wt.grad * 0.1)
        wt.grad = None

    # Step 2 carries h1.detach() across the chunk boundary (truncated BPTT).
    h2 = (h1.detach() + x2 @ w).tanh()
    (h2 * h2).sum().backward()

    h2t = (h1t.detach() + x2t @ wt).tanh()
    (h2t * h2t).sum().backward()
    _assert_grad_close(w.grad, wt.grad, "step 2 w.grad with detached h1")
