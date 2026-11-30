"""Tests for dyad-forward-pass, the capstone milestone of the chain `dyad`.

Compares Tensor.logsumexp, rnn_language_model_logits, and rnn_language_model_loss
against PyTorch 2.15 (including torch.nn.functional.cross_entropy) on both the
python device and an opaque-buffer device.

Which case is written for which mutant:
    logsumexp_naive_no_shift      worked_example, logsumexp_extreme_and_empty, rnn_float64_and_float32_scales
    logsumexp_no_inf_guard        worked_example, logsumexp_extreme_and_empty
    logsumexp_no_float_cast       logsumexp_dtypes_and_dims
    logsumexp_adds_out_of_place   logsumexp_dtypes_and_dims
    logsumexp_no_empty_branch     logsumexp_extreme_and_empty
    rnn_forgets_tanh              worked_example, rnn_single_step_and_batch
    rnn_drops_recurrent_state     worked_example, rnn_distinct_axes_and_nonzero_h0
    rnn_stacks_wrong_dim          worked_example, rnn_single_step_and_batch
    rnn_loss_wrong_sign           worked_example, rnn_single_step_and_batch
    rnn_loss_wrong_lse_dim        worked_example, rnn_single_step_and_batch
    rnn_loss_uses_sum_not_mean    worked_example, rnn_single_step_and_batch
"""

import itertools
import math
import random

import torch

from learnai.judge import case, check
from learnai.kit import dyadcheck as dc

DTYPES = ("float32", "float64", "int64", "bool")
FLOATS = ("float32", "float64")

LSE_RULE = (
    "logsumexp computes top + log(sum(exp(x - top))) with non-floats cast to float32, "
    "infinite top entries masked to 0, empty tensors computed without top, and top added in place"
)
RNN_LOGITS_RULE = (
    "rnn_language_model_logits embeds tokens[:, t], updates h = tanh(x @ W + h @ U + b), "
    "projects h @ V + c, and stacks all T steps along axis 1 to shape (B, T, vocab)"
)
RNN_LOSS_RULE = (
    "rnn_language_model_loss computes log_probs = logits - logits.logsumexp(2, keepdim=True), "
    "gathers target log-probabilities along axis 2, and returns -picked.mean() as a 0-d tensor"
)


def _register_temp(ctx, dd, dev):
    name = dev.name
    had = name in dd._devices
    prev = dd._devices.get(name)

    def cleanup():
        if had:
            dd._devices[name] = prev
        else:
            dd._devices.pop(name, None)

    ctx.defer(cleanup)
    return dd.register_device(dev)


def _torch_rnn_logits(embedding, W, U, b, V, c, tokens, h0):
    h = h0
    steps = []
    for step in range(tokens.shape[1]):
        x = embedding[tokens[:, step]]
        h = (x @ W + h @ U + b).tanh()
        steps.append(h @ V + c)
    return torch.stack(steps, 1)


def _torch_rnn_loss(embedding, W, U, b, V, c, tokens, targets, h0):
    logits = _torch_rnn_logits(embedding, W, U, b, V, c, tokens, h0)
    return torch.nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten())


def _rnn_inputs(seed, B, T, D, H, vocab, scale=1.0):
    rng = random.Random(seed)

    def normal(*shape):
        return dc.nest([rng.gauss(0.0, scale) for _ in range(math.prod(shape))], shape)

    weights = [
        normal(vocab, D),
        normal(D, H),
        normal(H, H),
        normal(H),
        normal(H, vocab),
        normal(vocab),
    ]
    tokens = dc.nest([rng.randrange(vocab) for _ in range(B * T)], (B, T))
    targets = dc.nest([rng.randrange(vocab) for _ in range(B * T)], (B, T))
    return weights, tokens, targets, normal(B, H)


def _check_rnn(dd, weights, tokens, targets, h0, dtype_name, tol, device=None, label=""):
    d_dtype = dc.dyad_dtype(dd, dtype_name)
    t_dtype = dc.torch_dtype(dtype_name)
    target_dev = dd.device("python") if device is None else dd.device(device)

    d_weights = [dd.tensor(w, dtype=d_dtype, device=device) for w in weights]
    t_weights = [torch.tensor(w, dtype=t_dtype) for w in weights]
    d_tokens = dd.tensor(tokens, device=device)
    d_targets = dd.tensor(targets, device=device)
    d_h0 = dd.tensor(h0, dtype=d_dtype, device=device)
    t_tokens = torch.tensor(tokens)
    t_targets = torch.tensor(targets)
    t_h0 = torch.tensor(h0, dtype=t_dtype)

    logits = dd.rnn_language_model_logits(*d_weights, d_tokens, d_h0)
    want_logits = _torch_rnn_logits(*t_weights, t_tokens, t_h0)

    check.that(
        isinstance(logits, dd.Tensor),
        f"{label} logits: expected a dd.Tensor, got {type(logits).__name__}; {RNN_LOGITS_RULE}",
    )
    check.that(
        tuple(logits.shape) == tuple(want_logits.shape),
        f"{label} logits shape: expected {tuple(want_logits.shape)}, got {tuple(logits.shape)}; {RNN_LOGITS_RULE}",
    )
    check.that(
        logits.dtype is d_dtype,
        f"{label} logits dtype: expected {dtype_name}, got {logits.dtype.name}; {RNN_LOGITS_RULE}",
    )
    check.that(
        logits.device is target_dev,
        f"{label} logits device: expected {target_dev!r}, got {logits.device!r}; {RNN_LOGITS_RULE}",
    )
    got_logits_t = torch.tensor(logits.tolist(), dtype=t_dtype)
    check.that(
        bool(torch.isfinite(got_logits_t).all()),
        f"{label} logits contain non-finite values (NaN or inf); {RNN_LOGITS_RULE}",
    )
    max_err = (got_logits_t - want_logits).abs().max().item()
    limit = tol * max(1.0, want_logits.abs().max().item())
    check.that(
        max_err <= limit,
        f"{label} logits max abs error {max_err:.3e} exceeds limit {limit:.3e} "
        f"(tol={tol}, max|want|={want_logits.abs().max().item():.4g}); {RNN_LOGITS_RULE}",
    )

    loss = dd.rnn_language_model_loss(*d_weights, d_tokens, d_targets, d_h0)
    want_loss = _torch_rnn_loss(*t_weights, t_tokens, t_targets, t_h0)
    check.that(
        isinstance(loss, dd.Tensor) and tuple(loss.shape) == (),
        f"{label} loss: expected 0-d dd.Tensor, got shape {getattr(loss, 'shape', type(loss).__name__)}; {RNN_LOSS_RULE}",
    )
    check.that(
        loss.dtype is d_dtype and loss.device is target_dev,
        f"{label} loss dtype/device: expected ({dtype_name}, {target_dev!r}), "
        f"got ({loss.dtype.name}, {loss.device!r}); {RNN_LOSS_RULE}",
    )
    got_val = loss.item()
    want_val = want_loss.item()
    check.that(
        math.isfinite(got_val),
        f"{label} loss is not finite: got {got_val!r}, expected {want_val!r}; {RNN_LOSS_RULE}",
    )
    loss_err = abs(got_val - want_val)
    loss_limit = tol * max(1.0, abs(want_val))
    check.that(
        loss_err <= loss_limit,
        f"{label} loss mismatch: got {got_val!r}, expected {want_val!r} "
        f"(error {loss_err:.3e} > limit {loss_limit:.3e}); {RNN_LOSS_RULE}",
    )
    return logits, loss


@case("the statement's examples: stable logsumexp and the 2-step RNN forward pass", public=True)
def worked_example(ctx):
    dd = ctx.solution
    inf = float("inf")
    s_data = [[1.0, 2.0, 3.0], [1000.0, 1000.0, 999.0]]
    ds, ts = dc.pair(dd, s_data, "float64")
    dc.check(ds.logsumexp(1), ts.logsumexp(1), "s.logsumexp(1)", dd=dd, rule=LSE_RULE)

    e_data = [[inf, 1.0, -inf], [-inf, -inf, -inf]]
    de, te = dc.pair(dd, e_data, "float64")
    dc.check(de.logsumexp(1), te.logsumexp(1), "edge.logsumexp(1)", dd=dd, rule=LSE_RULE)

    weights = [
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, -1.0, 0.5]],
        [[0.5, -0.5], [1.0, 0.5], [-0.5, 1.0]],
        [[0.5, 0.0], [0.0, -0.5]],
        [0.1, -0.1],
        [[1.0, 0.0, -1.0, 0.5], [0.0, 1.0, 0.5, -0.5]],
        [0.0, 0.2, -0.2, 0.1],
    ]
    tokens = [[0, 3]]
    targets = [[1, 2]]
    h0 = [[0.0, 0.0]]
    _check_rnn(dd, weights, tokens, targets, h0, "float64", 1e-12, label="worked example RNN")


@case("logsumexp across all four dtypes, strided and 0-d views, negative and tuple dims, and errors", public=True)
def logsumexp_dtypes_and_dims(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    shapes = [(), (4,), (2, 3), (1, 3), (2, 3, 4)]
    for dtype in DTYPES:
        for shape in shapes:
            d, t = dc.strided_pair(dd, rng, shape, dtype)
            axes = list(range(-len(shape), len(shape)))
            dims = [*axes, *itertools.combinations(axes, 2), tuple(range(len(shape))), (), 0, -1]
            # Deduplicate while preserving order.
            seen = []
            for dim in dims:
                if dim not in seen:
                    seen.append(dim)
            for dim in seen:
                for keepdim in (False, True):
                    what = f"logsumexp({dim!r}, keepdim={keepdim}) on {dtype} {shape}"
                    res = dc.both(
                        lambda d=d, dim=dim, kd=keepdim: d.logsumexp(dim, kd),
                        lambda t=t, dim=dim, kd=keepdim: t.logsumexp(dim, kd),
                        what,
                        LSE_RULE,
                    )
                    if res is not None:
                        dc.check(res[0], res[1], what, dd=dd, rule=LSE_RULE)
        # Missing required dim argument raises TypeError.
        d1, t1 = dc.random_pair(dd, rng, (2, 3), dtype)
        dc.check_raises(
            lambda d1=d1: d1.logsumexp(),
            lambda t1=t1: t1.logsumexp(),
            f"logsumexp() with no dim ({dtype})",
            "dim is required in logsumexp and has no default",
        )
        # Out-of-range and duplicate dims match PyTorch errors.
        dc.check_raises(
            lambda d1=d1: d1.logsumexp(3),
            lambda t1=t1: t1.logsumexp(3),
            f"logsumexp(3) on 2-d ({dtype})",
            LSE_RULE,
        )
        dc.check_raises(
            lambda d1=d1: d1.logsumexp((0, 0)),
            lambda t1=t1: t1.logsumexp((0, 0)),
            f"logsumexp((0, 0)) ({dtype})",
            LSE_RULE,
        )


@case("logsumexp on extreme magnitudes, infinities, NaN, and empty tensors", public=True)
def logsumexp_extreme_and_empty(ctx):
    dd = ctx.solution
    inf, nan = float("inf"), float("nan")
    data = [
        [1000.0, 1000.0, 999.0],
        [-1000.0, -1001.0, -1000.0],
        [-inf, -inf, -inf],
        [inf, 1.0, -inf],
        [nan, 1.0, 2.0],
        [-inf, 0.0, 700.0],
        [89.0, 88.0, 0.0],
    ]
    for dtype in FLOATS:
        d, t = dc.pair(dd, data, dtype)
        for dim in (0, 1, (0, 1)):
            for keepdim in (False, True):
                what = f"extreme {dtype} logsumexp({dim!r}, keepdim={keepdim})"
                dc.check(d.logsumexp(dim, keepdim), t.logsumexp(dim, keepdim), what, dd=dd, rule=LSE_RULE)
        row0 = d.logsumexp(1).tolist()[0]
        check.that(
            math.isfinite(row0),
            f"logsumexp([1000, 1000, 999]) in {dtype} overflowed to {row0!r}; {LSE_RULE}",
        )

        # Empty tensors: (2, 0) and (0,).
        for shape in [(2, 0), (0,)]:
            de, te = dc.random_pair(dd, random.Random(0), shape, dtype)
            for dim in (*range(len(shape)), ()):
                for keepdim in (False, True):
                    what = f"empty {dtype} {shape} logsumexp({dim!r}, keepdim={keepdim})"
                    res = dc.both(
                        lambda de=de, dim=dim, kd=keepdim: de.logsumexp(dim, kd),
                        lambda te=te, dim=dim, kd=keepdim: te.logsumexp(dim, kd),
                        what,
                        LSE_RULE,
                    )
                    if res is not None:
                        dc.check(res[0], res[1], what, dd=dd, rule=LSE_RULE)

    # Large-magnitude int64 inputs must be cast to float32 before subtracting top;
    # otherwise int64 subtraction wraps around and exp overflows to inf.
    d_big, t_big = dc.pair(dd, [-(2**62) - 10, 2**62], "int64")
    dc.check(
        d_big.logsumexp(0),
        t_big.logsumexp(0),
        "large-magnitude int64 logsumexp(0)",
        dd=dd,
        rule=LSE_RULE,
    )


@case("RNN forward pass and loss at B=1, T=1 and on a small distinct-axis batch", public=True)
def rnn_single_step_and_batch(ctx):
    dd = ctx.solution
    weights, tokens, targets, h0 = _rnn_inputs(162, B=1, T=1, D=3, H=2, vocab=5)
    _check_rnn(dd, weights, tokens, targets, h0, "float64", 1e-12, label="B=1, T=1 float64")
    _check_rnn(dd, weights, tokens, targets, h0, "float32", 1e-5, label="B=1, T=1 float32")

    weights2, tokens2, targets2, h02 = _rnn_inputs(ctx.seed, B=2, T=3, D=4, H=5, vocab=6, scale=1.0)
    _check_rnn(dd, weights2, tokens2, targets2, h02, "float64", 1e-12, label="B=2, T=3 float64")
    _check_rnn(dd, weights2, tokens2, targets2, h02, "float32", 1e-5, label="B=2, T=3 float32")


@case("RNN forward pass and loss in float64 and float32 at small and large weight scales (scale=1.0, 30.0)")
def rnn_float64_and_float32_scales(ctx):
    dd = ctx.solution
    for scale in (1.0, 30.0):
        weights, tokens, targets, h0 = _rnn_inputs(160, B=4, T=8, D=10, H=16, vocab=12, scale=scale)
        for dtype_name, tol in (("float64", 1e-12), ("float32", 1e-5)):
            _check_rnn(
                dd,
                weights,
                tokens,
                targets,
                h0,
                dtype_name,
                tol,
                label=f"python {dtype_name} scale={scale}",
            )


@case("logsumexp and RNN forward pass on an opaque-buffer device (float64 and float32, scale=1.0 and 30.0)")
def rnn_and_logsumexp_opaque_device(ctx):
    dd = ctx.solution
    opaque = _register_temp(ctx, dd, dc.opaque_device(dd, name="opaque-fp"))
    rng = random.Random(ctx.seed)

    # logsumexp on opaque device: strided, extreme, empty, all dtypes.
    for dtype in DTYPES:
        d, t = dc.strided_pair(dd, rng, (2, 3, 4), dtype, device=opaque)
        what = f"opaque {dtype} logsumexp((0, 2), True)"
        res = dc.both(
            lambda d=d: d.logsumexp((0, 2), keepdim=True),
            lambda t=t: t.logsumexp((0, 2), keepdim=True),
            what,
            LSE_RULE,
        )
        check.that(res is not None, f"{what}: expected a result")
        got, want = res
        check.that(got.device is opaque, f"logsumexp result on opaque moved to {got.device!r}")
        dc.check(got, want, what, dd=dd, rule=LSE_RULE)

    inf = float("inf")
    d_ext, t_ext = dc.pair(dd, [[1000.0, 999.0, -inf], [-inf, -inf, -inf], [inf, 0.0, -inf]], "float64", device=opaque)
    dc.check(d_ext.logsumexp(1), t_ext.logsumexp(1), "opaque extreme logsumexp", dd=dd, rule=LSE_RULE)
    d_emp, t_emp = dc.random_pair(dd, rng, (2, 0), "float32", device=opaque)
    emp_res = dc.both(
        lambda: d_emp.logsumexp(1),
        lambda: t_emp.logsumexp(1),
        "opaque empty logsumexp",
        LSE_RULE,
    )
    check.that(emp_res is not None, "opaque empty logsumexp: expected a result")
    dc.check(emp_res[0], emp_res[1], "opaque empty logsumexp", dd=dd, rule=LSE_RULE)

    # Full RNN on opaque device.
    for scale in (1.0, 30.0):
        weights, tokens, targets, h0 = _rnn_inputs(160, B=4, T=8, D=10, H=16, vocab=12, scale=scale)
        for dtype_name, tol in (("float64", 1e-12), ("float32", 1e-5)):
            _check_rnn(
                dd,
                weights,
                tokens,
                targets,
                h0,
                dtype_name,
                tol,
                device=opaque,
                label=f"opaque {dtype_name} scale={scale}",
            )

    w1, tok1, tgt1, h1 = _rnn_inputs(162, B=1, T=1, D=3, H=2, vocab=5)
    _check_rnn(dd, w1, tok1, tgt1, h1, "float64", 1e-12, device=opaque, label="opaque B=1, T=1")


@case("RNN with distinct axes, nonzero initial state at T=1, and batch-replication invariance of mean loss")
def rnn_distinct_axes_and_nonzero_h0(ctx):
    dd = ctx.solution
    # T=1 with nonzero h0 exposes dropping h @ U even on a single step.
    w1, tok1, tgt1, h01 = _rnn_inputs(ctx.seed + 1, B=3, T=1, D=4, H=5, vocab=7, scale=1.5)
    _check_rnn(dd, w1, tok1, tgt1, h01, "float64", 1e-12, label="T=1 nonzero h0")

    # Distinct B, T, D, H, vocab.
    w2, tok2, tgt2, h02 = _rnn_inputs(ctx.seed + 2, B=3, T=5, D=4, H=7, vocab=9, scale=1.2)
    _, loss_single = _check_rnn(dd, w2, tok2, tgt2, h02, "float64", 1e-12, label="distinct axes (3,5,4,7,9)")

    # Repeating every sequence in the batch must leave mean cross-entropy unchanged.
    _, loss_doubled = _check_rnn(
        dd, w2, tok2 + tok2, tgt2 + tgt2, h02 + h02, "float64", 1e-12, label="doubled batch"
    )
    check.that(
        abs(loss_single.item() - loss_doubled.item()) <= 1e-12,
        f"doubling the batch changed mean loss from {loss_single.item()!r} to {loss_doubled.item()!r}; {RNN_LOSS_RULE}",
    )


@case("seeded random sweep of logsumexp on 4-D and varied strided tensors")
def random_logsumexp_sweep(ctx):
    dd = ctx.solution
    rng = random.Random(ctx.seed)
    shapes = [(), (5,), (2, 4), (3, 1), (2, 1, 3), (2, 3, 1, 2)]
    for _ in range(25):
        shape = rng.choice(shapes)
        dtype = rng.choice(DTYPES)
        d, t = dc.strided_pair(dd, rng, shape, dtype)
        if not shape:
            dim = rng.choice([0, -1, ()])
        else:
            mode = rng.choice(["single", "pair", "all", "empty"])
            if mode == "single":
                dim = rng.randrange(-len(shape), len(shape))
            elif mode == "pair" and len(shape) >= 2:
                dim = tuple(rng.sample(range(-len(shape), len(shape)), 2))
            elif mode == "all":
                dim = tuple(range(len(shape)))
            else:
                dim = ()
        keepdim = rng.choice([False, True])
        what = f"random {dtype} {shape} logsumexp({dim!r}, keepdim={keepdim})"
        res = dc.both(
            lambda d=d, dim=dim, kd=keepdim: d.logsumexp(dim, kd),
            lambda t=t, dim=dim, kd=keepdim: t.logsumexp(dim, kd),
            what,
            LSE_RULE,
        )
        if res is not None:
            dc.check(res[0], res[1], what, dd=dd, rule=LSE_RULE)
