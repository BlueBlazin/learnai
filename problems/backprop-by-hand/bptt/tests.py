"""Tests for bptt, a lesson of the chain `backprop`.

Compares `rnn_forward`, `rnn_backward`, and `rnn_loss_and_grads` against both central
finite differences (via the learner's own `numeric_grad`) and `torch.autograd` in
float64, keeping every `cache` strictly opaque.

Which case is written for which mutant:
    overwrites_weight_grads     worked_example, unrolled_shapes_and_dh_last, loss_and_grads_end_to_end
    drops_dh_next_path          worked_example, unrolled_shapes_and_dh_last, loss_and_grads_end_to_end
    drops_dh_out_path           worked_example, unrolled_shapes_and_dh_last, loss_and_grads_end_to_end
    forward_time_order          worked_example, unrolled_shapes_and_dh_last
    ignores_dh_last             unrolled_shapes_and_dh_last
    sum_not_mean_grad           worked_example, loss_and_grads_end_to_end
    missing_dlogits_shape_check validation_errors
    missing_tokens_validation   validation_errors
    uses_autograd               forbidden_source guard on every case
"""

import numpy as np
import torch
import torch.nn.functional as F

from learnai.judge import case, check

RTOL = 1e-10
ATOL = 1e-10
GRAD_TOL = 1e-7
PARAM_KEYS = ("E", "W", "U", "b", "V", "c")


def _torch_f64(arr, requires_grad=False):
    return torch.tensor(
        np.asarray(arr, dtype=np.float64), dtype=torch.float64, requires_grad=requires_grad
    )


def _rand_params(rng, vocab, D, H):
    return {
        "E": rng.normal(0.0, 0.35, size=(vocab, D)),
        "W": rng.normal(0.0, 0.35, size=(D, H)),
        "U": rng.normal(0.0, 0.35, size=(H, H)),
        "b": rng.normal(0.0, 0.2, size=(H,)),
        "V": rng.normal(0.0, 0.35, size=(H, vocab)),
        "c": rng.normal(0.0, 0.2, size=(vocab,)),
    }


def _torch_rnn_forward(tokens_np, h0_t, params_t):
    _B, T = tokens_np.shape
    tokens_t = torch.tensor(tokens_np, dtype=torch.long)
    h = h0_t
    logits_steps = []
    for step in range(T):
        x = params_t["E"][tokens_t[:, step]]
        h = torch.tanh(x @ params_t["W"] + h @ params_t["U"] + params_t["b"])
        logits_steps.append(h @ params_t["V"] + params_t["c"])
    return torch.stack(logits_steps, dim=1), h


def _check_f64(arr, shape, label):
    check.that(
        isinstance(arr, np.ndarray) and arr.dtype == np.float64,
        f"{label}: expected float64 ndarray, got {type(arr).__name__} "
        f"(dtype={getattr(arr, 'dtype', None)})",
    )
    check.shape(arr, shape, label=label)


def _check_numeric(bp, f, x, analytic, label):
    num = bp.numeric_grad(f, x, h=1e-5)
    check.shape(analytic, x.shape, label=label)
    err = bp.rel_error(analytic, num)
    check.that(
        err <= GRAD_TOL,
        f"{label}: central-difference check failed with rel_error={err:.3e} > {GRAD_TOL:.0e}",
    )


def _check_grads_dict(grads, params, label):
    check.that(
        isinstance(grads, dict) and set(grads.keys()) == set(PARAM_KEYS),
        f"{label}: expected dict with keys {PARAM_KEYS}, got {sorted(grads.keys()) if isinstance(grads, dict) else type(grads).__name__}",
    )
    for k in PARAM_KEYS:
        _check_f64(grads[k], np.asarray(params[k]).shape, f"{label}[{k!r}]")


@case("worked example: B=2, T=3, vocab=4, D=2, H=3 with repeated tokens", public=True)
def worked_example(ctx):
    bp = ctx.solution
    tokens = np.array([[1, 2, 1], [0, 1, 3]], dtype=np.int64)
    targets = np.array([[2, 1, 0], [1, 3, 2]], dtype=np.int64)
    h0 = np.zeros((2, 3), dtype=np.float64)
    params = {
        "E": np.array([[0.24, -0.24], [0.33, -0.69], [0.83, -0.10], [0.27, 0.39]]),
        "W": np.array([[0.12, 0.09, -0.67], [-0.09, -0.27, 0.00]]),
        "U": np.array([[-1.35, -0.78, -0.15], [0.13, -0.10, -0.55], [-0.30, -0.21, -1.53]]),
        "b": np.array([0.1, -0.2, 0.0]),
        "V": np.array([[-0.39, -0.38, -0.34, 0.16], [-0.57, 0.22, 0.16, 0.22], [0.13, 0.53, 1.00, -0.10]]),
        "c": np.array([0.0, 0.1, -0.1, 0.2]),
    }

    loss, grads, h_last = bp.rnn_loss_and_grads(tokens, targets, h0, params)
    check.that(isinstance(loss, float), f"loss: expected Python float, got {type(loss).__name__}")
    _check_f64(h_last, (2, 3), "h_last")
    _check_grads_dict(grads, params, "worked_example grads")

    # PyTorch float64 oracle
    params_t = {k: _torch_f64(v, True) for k, v in params.items()}
    logits_t, h_last_t = _torch_rnn_forward(tokens, _torch_f64(h0), params_t)
    loss_t = F.cross_entropy(
        logits_t.reshape(-1, 4), torch.tensor(targets, dtype=torch.long).reshape(-1), reduction="mean"
    )
    loss_t.backward()

    check.allclose(np.array(loss), np.array(loss_t.item()), rtol=RTOL, atol=ATOL, label="worked loss")
    check.allclose(h_last, h_last_t.detach().numpy(), rtol=RTOL, atol=ATOL, label="worked h_last")
    for k in PARAM_KEYS:
        check.allclose(
            grads[k], params_t[k].grad.numpy(), rtol=RTOL, atol=ATOL, label=f"worked grads[{k!r}]"
        )

    # Central finite differences via learner's numeric_grad
    for k in PARAM_KEYS:
        def f_param(z, name=k):
            p2 = dict(params)
            p2[name] = z
            return bp.rnn_loss_and_grads(tokens, targets, h0, p2)[0]

        _check_numeric(bp, f_param, params[k], grads[k], f"worked numeric grads[{k!r}]")


@case("rnn_forward and rnn_backward across T=1, T>1, B=1, B>1, dh_last, and cache reuse", public=True)
def unrolled_shapes_and_dh_last(ctx):
    bp = ctx.solution
    rng = ctx.rng
    configs = [
        (1, 1, 7, 4, 5, "none"),
        (1, 5, 7, 4, 5, "none"),
        (3, 1, 9, 5, 6, "nonzero"),
        (3, 4, 8, 5, 6, "zeros"),
        (2, 4, 6, 5, 4, "nonzero"),
    ]
    for B, T, vocab, D, H, dh_mode in configs:
        params = _rand_params(rng, vocab, D, H)
        tokens = rng.integers(0, vocab, size=(B, T), dtype=np.int64)
        tokens[0, 0] = 1
        if T > 1:
            tokens[0, -1] = 1
        if B > 1:
            tokens[1, 0] = 1
        h0 = rng.normal(size=(B, H))
        dlogits = rng.normal(size=(B, T, vocab))
        if dh_mode == "none":
            dh_last = None
        elif dh_mode == "zeros":
            dh_last = np.zeros((B, H), dtype=np.float64)
        else:
            dh_last = rng.normal(size=(B, H))

        logits, h_last, cache = bp.rnn_forward(tokens, h0, params)
        _check_f64(logits, (B, T, vocab), f"logits {(B, T)}")
        _check_f64(h_last, (B, H), f"h_last {(B, T)}")

        grads_raw, dh0_raw = bp.rnn_backward(dlogits, cache, dh_last=dh_last)
        _check_grads_dict(grads_raw, params, f"grads {(B, T)}")
        _check_f64(dh0_raw, (B, H), f"dh0 {(B, T)}")

        grads = {k: v.copy() for k, v in grads_raw.items()}
        dh0 = dh0_raw.copy()

        # Calling rnn_backward a second time with scaled inputs must not mutate cache
        dh_last_2 = None if dh_last is None else 2.0 * dh_last
        grads2, dh0_2 = bp.rnn_backward(2.0 * dlogits, cache, dh_last=dh_last_2)
        check.allclose(dh0_2, 2.0 * dh0, rtol=RTOL, atol=ATOL, label=f"cache reuse dh0 {(B, T)}")
        for k in PARAM_KEYS:
            check.allclose(
                grads2[k], 2.0 * grads[k], rtol=RTOL, atol=ATOL, label=f"cache reuse grads[{k!r}] {(B, T)}"
            )

        # PyTorch float64 oracle
        params_t = {k: _torch_f64(v, True) for k, v in params.items()}
        h0_t = _torch_f64(h0, True)
        logits_t, h_last_t = _torch_rnn_forward(tokens, h0_t, params_t)
        obj_t = (logits_t * _torch_f64(dlogits)).sum()
        if dh_last is not None:
            obj_t = obj_t + (h_last_t * _torch_f64(dh_last)).sum()
        obj_t.backward()

        check.allclose(logits, logits_t.detach().numpy(), rtol=RTOL, atol=ATOL, label=f"logits vs torch {(B, T)}")
        check.allclose(h_last, h_last_t.detach().numpy(), rtol=RTOL, atol=ATOL, label=f"h_last vs torch {(B, T)}")
        check.allclose(dh0, h0_t.grad.numpy(), rtol=RTOL, atol=ATOL, label=f"dh0 vs torch {(B, T)} ({dh_mode})")
        for k in PARAM_KEYS:
            check.allclose(
                grads[k],
                params_t[k].grad.numpy(),
                rtol=RTOL,
                atol=ATOL,
                label=f"grads[{k!r}] vs torch {(B, T)} ({dh_mode})",
            )

        # Central finite differences on h0 and U
        def scalar_obj(p_dict, h_init, tokens=tokens, dlogits=dlogits, dh_last=dh_last):
            lg, hl, _ = bp.rnn_forward(tokens, h_init, p_dict)
            val = float(np.sum(lg * dlogits))
            if dh_last is not None:
                val += float(np.sum(hl * dh_last))
            return val

        _check_numeric(
            bp, lambda z, p=params: scalar_obj(p, z), h0, dh0, f"numeric dh0 {(B, T)}"
        )
        _check_numeric(
            bp,
            lambda z, p=params, h_init=h0: scalar_obj({**p, "U": z}, h_init),
            params["U"],
            grads["U"],
            f"numeric grads['U'] {(B, T)}",
        )


@case("rnn_loss_and_grads end-to-end across (B=1,T=1), (B=1,T=6), and (B=3,T=5)", public=True)
def loss_and_grads_end_to_end(ctx):
    bp = ctx.solution
    rng = ctx.rng
    vocab, D, H = 9, 4, 6
    for B, T in [(1, 1), (1, 6), (3, 5)]:
        params = _rand_params(rng, vocab, D, H)
        tokens = rng.integers(0, vocab, size=(B, T), dtype=np.int64)
        targets = rng.integers(0, vocab, size=(B, T), dtype=np.int64)
        tokens[0, 0] = 2
        if T > 1:
            tokens[0, -1] = 2
        h0 = rng.normal(size=(B, H))

        loss, grads, h_last = bp.rnn_loss_and_grads(tokens, targets, h0, params)
        check.that(isinstance(loss, float), f"loss {(B, T)}: expected float, got {type(loss).__name__}")
        _check_f64(h_last, (B, H), f"h_last {(B, T)}")
        _check_grads_dict(grads, params, f"loss_and_grads {(B, T)}")

        params_t = {k: _torch_f64(v, True) for k, v in params.items()}
        logits_t, h_last_t = _torch_rnn_forward(tokens, _torch_f64(h0), params_t)
        loss_t = F.cross_entropy(
            logits_t.reshape(-1, vocab),
            torch.tensor(targets, dtype=torch.long).reshape(-1),
            reduction="mean",
        )
        loss_t.backward()

        check.allclose(np.array(loss), np.array(loss_t.item()), rtol=RTOL, atol=ATOL, label=f"loss {(B, T)}")
        check.allclose(h_last, h_last_t.detach().numpy(), rtol=RTOL, atol=ATOL, label=f"h_last {(B, T)}")
        for k in PARAM_KEYS:
            check.allclose(
                grads[k], params_t[k].grad.numpy(), rtol=RTOL, atol=ATOL, label=f"grads[{k!r}] {(B, T)}"
            )

        for k in ("E", "W", "U", "V"):
            def f_param(z, name=k, params=params, tokens=tokens, targets=targets, h0=h0):
                p2 = dict(params)
                p2[name] = z
                return bp.rnn_loss_and_grads(tokens, targets, h0, p2)[0]

            _check_numeric(bp, f_param, params[k], grads[k], f"numeric {k} {(B, T)}")


@case("ValueError on empty, non-2D, non-integer tokens or mismatched dlogits/dh_last/targets", public=True)
def validation_errors(ctx):
    bp = ctx.solution
    vocab, D, H = 5, 3, 4
    params = _rand_params(ctx.rng, vocab, D, H)
    h0 = np.zeros((2, H), dtype=np.float64)
    tokens = np.array([[0, 1, 2], [2, 3, 4]], dtype=np.int64)
    targets = np.array([[1, 2, 3], [3, 4, 0]], dtype=np.int64)

    # rnn_forward errors
    check.raises(ValueError, bp.rnn_forward, np.zeros((0, 3), dtype=np.int64), np.zeros((0, H)), params, label="empty B=0")
    check.raises(ValueError, bp.rnn_forward, np.zeros((2, 0), dtype=np.int64), h0, params, label="empty T=0")
    check.raises(ValueError, bp.rnn_forward, np.array([0, 1, 2], dtype=np.int64), h0, params, label="1-D tokens")
    check.raises(ValueError, bp.rnn_forward, np.zeros((2, 3, 1), dtype=np.int64), h0, params, label="3-D tokens")
    check.raises(ValueError, bp.rnn_forward, np.array([[0.0, 1.0], [1.0, 2.0]]), h0, params, label="float tokens")
    check.raises(ValueError, bp.rnn_forward, np.array([[True, False], [False, True]]), h0, params, label="bool tokens")
    check.raises(ValueError, bp.rnn_forward, np.array([[0, 5], [1, 2]], dtype=np.int64), h0, params, label="token >= vocab")
    check.raises(ValueError, bp.rnn_forward, np.array([[0, -1], [1, 2]], dtype=np.int64), h0, params, label="negative token")
    check.raises(ValueError, bp.rnn_forward, tokens, np.zeros((3, H)), params, label="h0 batch mismatch")

    # rnn_backward errors
    _, _, cache = bp.rnn_forward(tokens, h0, params)
    check.raises(ValueError, bp.rnn_backward, np.ones((2, 2, vocab)), cache, label="dlogits T mismatch")
    check.raises(ValueError, bp.rnn_backward, np.ones((2, 3, vocab + 1)), cache, label="dlogits vocab mismatch")
    check.raises(ValueError, bp.rnn_backward, np.ones((1, 3, vocab)), cache, label="dlogits broadcastable B")
    check.raises(
        ValueError, bp.rnn_backward, np.ones((2, 3, vocab)), cache, np.ones((2, H + 1)), label="dh_last H mismatch"
    )
    check.raises(
        ValueError, bp.rnn_backward, np.ones((2, 3, vocab)), cache, np.ones((1, H)), label="dh_last broadcastable B"
    )
    check.raises(
        ValueError, bp.rnn_backward, np.ones((2, 3, vocab)), cache, np.ones((H,)), label="dh_last broadcastable 1-D (H,)"
    )

    # rnn_loss_and_grads target errors
    check.raises(
        ValueError, bp.rnn_loss_and_grads, tokens, np.array([[0, 5, 1], [1, 2, 3]]), h0, params, label="target >= vocab"
    )
    check.raises(
        ValueError, bp.rnn_loss_and_grads, tokens, targets[:, :2], h0, params, label="targets T mismatch"
    )
    check.raises(
        ValueError,
        bp.rnn_loss_and_grads,
        tokens,
        np.array([[1.0, 2.0, 3.0], [3.0, 4.0, 0.0]]),
        h0,
        params,
        label="float targets",
    )
    check.raises(
        ValueError,
        bp.rnn_loss_and_grads,
        tokens,
        np.array([[True, False, True], [False, True, False]]),
        h0,
        params,
        label="bool targets",
    )


@case("int32 tokens/targets and float32/Python-list params promote to float64")
def dtypes_and_arraylike_inputs(ctx):
    bp = ctx.solution
    vocab, D, H, B = 5, 3, 4, 2
    params64 = _rand_params(ctx.rng, vocab, D, H)
    tokens64 = np.array([[1, 0, 1], [2, 1, 4]], dtype=np.int64)
    targets64 = np.array([[0, 1, 2], [1, 4, 3]], dtype=np.int64)
    h0_64 = ctx.rng.normal(size=(B, H))

    params_t = {k: _torch_f64(v, True) for k, v in params64.items()}
    logits_t, h_last_t = _torch_rnn_forward(tokens64, _torch_f64(h0_64), params_t)
    loss_t = F.cross_entropy(
        logits_t.reshape(-1, vocab),
        torch.tensor(targets64, dtype=torch.long).reshape(-1),
        reduction="mean",
    )
    loss_t.backward()

    variants = [
        (
            "int32 + float32",
            tokens64.astype(np.int32),
            targets64.astype(np.int32),
            h0_64.astype(np.float32),
            {k: v.astype(np.float32) for k, v in params64.items()},
            1e-6,
        ),
        (
            "uint8 + Python lists",
            tokens64.astype(np.uint8),
            targets64.astype(np.uint8),
            h0_64.tolist(),
            {k: v.tolist() for k, v in params64.items()},
            RTOL,
        ),
    ]
    for tag, t_in, y_in, h_in, p_in, tol in variants:
        loss, grads, h_last = bp.rnn_loss_and_grads(t_in, y_in, h_in, p_in)
        check.that(isinstance(loss, float), f"loss ({tag}): expected float")
        _check_f64(h_last, (B, H), f"h_last ({tag})")
        _check_grads_dict(grads, params64, f"grads ({tag})")
        check.allclose(np.array(loss), np.array(loss_t.item()), rtol=tol, atol=tol, label=f"loss ({tag})")
        check.allclose(h_last, h_last_t.detach().numpy(), rtol=tol, atol=tol, label=f"h_last ({tag})")
        for k in PARAM_KEYS:
            check.allclose(grads[k], params_t[k].grad.numpy(), rtol=tol, atol=tol, label=f"grads[{k!r}] ({tag})")


@case("random unrolled sequences match torch.autograd and numeric_grad")
def random_bptt_vs_torch_and_numeric(ctx):
    bp = ctx.solution
    shape_pool = [(2, 3, 6, 3, 4), (3, 4, 7, 4, 5), (1, 5, 5, 3, 4), (2, 4, 6, 5, 3)]

    def prop(rng):
        B, T, vocab, D, H = shape_pool[int(rng.integers(0, len(shape_pool)))]
        params = _rand_params(rng, vocab, D, H)
        tokens = rng.integers(0, vocab, size=(B, T), dtype=np.int64)
        tokens[0, 0] = tokens[0, -1]
        h0 = rng.normal(scale=0.5, size=(B, H))
        dlogits = rng.normal(size=(B, T, vocab))
        use_dh_last = bool(rng.integers(0, 2))
        dh_last = rng.normal(size=(B, H)) if use_dh_last else None

        logits, h_last, cache = bp.rnn_forward(tokens, h0, params)
        grads, dh0 = bp.rnn_backward(dlogits, cache, dh_last=dh_last)

        params_t = {k: _torch_f64(v, True) for k, v in params.items()}
        h0_t = _torch_f64(h0, True)
        logits_t, h_last_t = _torch_rnn_forward(tokens, h0_t, params_t)
        obj_t = (logits_t * _torch_f64(dlogits)).sum()
        if dh_last is not None:
            obj_t = obj_t + (h_last_t * _torch_f64(dh_last)).sum()
        obj_t.backward()

        check.allclose(logits, logits_t.detach().numpy(), rtol=RTOL, atol=ATOL, label="random logits")
        check.allclose(h_last, h_last_t.detach().numpy(), rtol=RTOL, atol=ATOL, label="random h_last")
        check.allclose(dh0, h0_t.grad.numpy(), rtol=RTOL, atol=ATOL, label="random dh0")
        for k in PARAM_KEYS:
            check.allclose(grads[k], params_t[k].grad.numpy(), rtol=RTOL, atol=ATOL, label=f"random grads[{k!r}]")

        def obj_u(z):
            p2 = dict(params)
            p2["U"] = z
            lg, hl, _ = bp.rnn_forward(tokens, h0, p2)
            v = float(np.sum(lg * dlogits))
            if dh_last is not None:
                v += float(np.sum(hl * dh_last))
            return v

        _check_numeric(bp, obj_u, params["U"], grads["U"], "random numeric U")

    check.forall(prop, trials=6)
