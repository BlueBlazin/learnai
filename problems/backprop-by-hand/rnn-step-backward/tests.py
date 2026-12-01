"""Tests for rnn-step-backward, a lesson of the chain `backprop`.

Compares `embedding_forward`/`backward` and `rnn_step_forward`/`backward` against both
central finite differences (via the learner's own `numeric_grad`) and `torch.autograd`
in float64, keeping every `cache` strictly opaque.

Which case is written for which mutant:
    fancy_index_plus_equals     worked_example, embedding_repeated_and_ranks, rnn_step_distinct_shapes_and_repeats
    dU_uses_h_next              worked_example, rnn_step_distinct_shapes_and_repeats
    dh_prev_untransposed_U      worked_example, rnn_step_distinct_shapes_and_repeats
    dW_wrong_transpose          worked_example, rnn_step_distinct_shapes_and_repeats
    db_averaged_not_summed      worked_example, rnn_step_distinct_shapes_and_repeats
    forgets_tanh_backward       worked_example, zero_and_saturated_regimes
    missing_token_validation    validation_errors
    missing_shape_check         validation_errors
    uses_autograd               forbidden_source guard on every case
"""

import numpy as np
import torch

from learnai.judge import case, check

RTOL = 1e-10
ATOL = 1e-10
GRAD_TOL = 1e-7


def _torch_f64(arr, requires_grad=False):
    return torch.tensor(
        np.asarray(arr, dtype=np.float64), dtype=torch.float64, requires_grad=requires_grad
    )


def _check_numeric(bp, f, x, analytic, label):
    num = bp.numeric_grad(f, x, h=1e-5)
    check.shape(analytic, x.shape, label=label)
    err = bp.rel_error(analytic, num)
    check.that(
        err <= GRAD_TOL,
        f"{label}: central-difference check failed with rel_error={err:.3e} > {GRAD_TOL:.0e}",
    )


def _check_f64(arr, shape, label):
    check.that(
        isinstance(arr, np.ndarray) and arr.dtype == np.float64,
        f"{label}: expected float64 ndarray, got {type(arr).__name__} "
        f"(dtype={getattr(arr, 'dtype', None)})",
    )
    check.shape(arr, shape, label=label)


@case("worked example: vocab=4, D=2, H=3, B=3 with repeated token 1 and unused rows", public=True)
def worked_example(ctx):
    bp = ctx.solution
    E = np.array([[0.5, -0.5], [1.0, 0.5], [-0.5, 1.0], [0.2, -0.8]], dtype=np.float64)
    tokens_t = np.array([1, 0, 1], dtype=np.int64)
    h_prev = np.array([[0.2, -0.4, 0.1], [0.0, 0.5, -0.3], [-0.2, 0.1, 0.4]], dtype=np.float64)
    W = np.array([[0.5, -0.5, 1.0], [1.0, 0.5, -0.5]], dtype=np.float64)
    U = np.array([[0.4, -0.2, 0.1], [0.0, 0.5, -0.3], [-0.1, 0.3, 0.6]], dtype=np.float64)
    b = np.array([0.1, -0.2, 0.3], dtype=np.float64)
    dh_next = np.array([[1.0, -0.5, 0.25], [0.5, 1.0, -0.5], [-0.5, 0.25, 1.0]], dtype=np.float64)

    # 1. Standalone embedding lookup and scatter-add
    x, emb_cache = bp.embedding_forward(tokens_t, E)
    _check_f64(x, (3, 2), "embedding_forward out")
    dx_probe = np.array([[2.0, 1.0], [5.0, -1.0], [3.0, 4.0]], dtype=np.float64)
    dE_probe = bp.embedding_backward(dx_probe, emb_cache)
    _check_f64(dE_probe, E.shape, "embedding_backward dE")
    check.allclose(
        dE_probe[1],
        np.array([5.0, 5.0]),
        rtol=RTOL,
        atol=ATOL,
        label="embedding_backward repeated token 1 must sum both rows (use np.add.at)",
    )
    check.equal(dE_probe[2].tolist(), [0.0, 0.0], label="embedding_backward unused row 2")
    check.equal(dE_probe[3].tolist(), [0.0, 0.0], label="embedding_backward unused row 3")

    # 2. Full RNN step forward and backward
    h_next, step_cache = bp.rnn_step_forward(tokens_t, h_prev, E, W, U, b)
    _check_f64(h_next, (3, 3), "rnn_step_forward h_next")
    dh_prev, dE, dW, dU, db = bp.rnn_step_backward(dh_next, step_cache)
    _check_f64(dh_prev, h_prev.shape, "rnn_step_backward dh_prev")
    _check_f64(dE, E.shape, "rnn_step_backward dE")
    _check_f64(dW, W.shape, "rnn_step_backward dW")
    _check_f64(dU, U.shape, "rnn_step_backward dU")
    _check_f64(db, b.shape, "rnn_step_backward db")

    # Unused vocab rows must be zero
    check.allclose(dE[2], np.zeros(2), rtol=0.0, atol=0.0, label="rnn_step dE unused row 2")
    check.allclose(dE[3], np.zeros(2), rtol=0.0, atol=0.0, label="rnn_step dE unused row 3")

    # PyTorch float64 oracle
    Et, ht = _torch_f64(E, True), _torch_f64(h_prev, True)
    Wt, Ut, bt = _torch_f64(W, True), _torch_f64(U, True), _torch_f64(b, True)
    out_t = torch.tanh(Et[torch.tensor(tokens_t, dtype=torch.long)] @ Wt + ht @ Ut + bt)
    (out_t * _torch_f64(dh_next)).sum().backward()

    check.allclose(h_next, out_t.detach().numpy(), rtol=RTOL, atol=ATOL, label="h_next vs torch")
    check.allclose(dh_prev, ht.grad.numpy(), rtol=RTOL, atol=ATOL, label="dh_prev vs torch")
    check.allclose(dE, Et.grad.numpy(), rtol=RTOL, atol=ATOL, label="dE vs torch")
    check.allclose(dW, Wt.grad.numpy(), rtol=RTOL, atol=ATOL, label="dW vs torch")
    check.allclose(dU, Ut.grad.numpy(), rtol=RTOL, atol=ATOL, label="dU vs torch")
    check.allclose(db, bt.grad.numpy(), rtol=RTOL, atol=ATOL, label="db vs torch")

    # Central finite differences via learner's numeric_grad
    _check_numeric(
        bp, lambda z: float(np.sum(bp.rnn_step_forward(tokens_t, z, E, W, U, b)[0] * dh_next)), h_prev, dh_prev, "numeric dh_prev"
    )
    _check_numeric(
        bp, lambda z: float(np.sum(bp.rnn_step_forward(tokens_t, h_prev, z, W, U, b)[0] * dh_next)), E, dE, "numeric dE"
    )
    _check_numeric(
        bp, lambda z: float(np.sum(bp.rnn_step_forward(tokens_t, h_prev, E, z, U, b)[0] * dh_next)), W, dW, "numeric dW"
    )
    _check_numeric(
        bp, lambda z: float(np.sum(bp.rnn_step_forward(tokens_t, h_prev, E, W, z, b)[0] * dh_next)), U, dU, "numeric dU"
    )
    _check_numeric(
        bp, lambda z: float(np.sum(bp.rnn_step_forward(tokens_t, h_prev, E, W, U, z)[0] * dh_next)), b, db, "numeric db"
    )


@case("embedding handles repeated IDs, 0-d/1-D/2-D/empty ranks, unused rows, and cache reuse", public=True)
def embedding_repeated_and_ranks(ctx):
    bp = ctx.solution
    rng = ctx.rng
    E = rng.normal(size=(7, 5)).astype(np.float64)

    # 1-D with triple repeat [2, 0, 2, 2]
    tok_1d = np.array([2, 0, 2, 2], dtype=np.int64)
    dx_1d = rng.normal(size=(4, 5)).astype(np.float64)
    out_1d, c_1d = bp.embedding_forward(tok_1d, E)
    dE_1d_raw = bp.embedding_backward(dx_1d, c_1d)
    _check_f64(out_1d, (4, 5), "1-D embedding out")
    _check_f64(dE_1d_raw, E.shape, "1-D embedding dE")
    dE_1d = dE_1d_raw.copy()

    # Reuse cache twice
    dE_1d_again = bp.embedding_backward(2.0 * dx_1d, c_1d)
    check.allclose(
        dE_1d_again, 2.0 * dE_1d, rtol=RTOL, atol=ATOL, label="embedding_backward cache reuse"
    )

    Et = _torch_f64(E, True)
    out_t = Et[torch.tensor(tok_1d, dtype=torch.long)]
    (out_t * _torch_f64(dx_1d)).sum().backward()
    check.allclose(out_1d, out_t.detach().numpy(), rtol=RTOL, atol=ATOL, label="1-D embedding out")
    check.allclose(dE_1d, Et.grad.numpy(), rtol=RTOL, atol=ATOL, label="1-D embedding dE (repeated IDs)")
    for unused in (1, 3, 4, 5, 6):
        check.allclose(
            dE_1d[unused], np.zeros(5), rtol=0.0, atol=0.0, label=f"1-D unused row {unused}"
        )

    # 2-D (B, T) with repeated IDs
    tok_2d = np.array([[2, 4, 2], [0, 2, 4]], dtype=np.int64)
    dx_2d = rng.normal(size=(2, 3, 5)).astype(np.float64)
    out_2d, c_2d = bp.embedding_forward(tok_2d, E)
    dE_2d = bp.embedding_backward(dx_2d, c_2d)
    _check_f64(out_2d, (2, 3, 5), "2-D embedding out")
    _check_f64(dE_2d, E.shape, "2-D embedding dE")
    _check_numeric(
        bp, lambda z: float(np.sum(bp.embedding_forward(tok_2d, z)[0] * dx_2d)), E, dE_2d, "2-D numeric dE"
    )
    Et2 = _torch_f64(E, True)
    (Et2[torch.tensor(tok_2d, dtype=torch.long)] * _torch_f64(dx_2d)).sum().backward()
    check.allclose(dE_2d, Et2.grad.numpy(), rtol=RTOL, atol=ATOL, label="2-D embedding dE vs torch")

    # 0-d scalar token
    tok_0d = np.array(3, dtype=np.int64)
    dx_0d = rng.normal(size=(5,)).astype(np.float64)
    out_0d, c_0d = bp.embedding_forward(tok_0d, E)
    dE_0d = bp.embedding_backward(dx_0d, c_0d)
    _check_f64(out_0d, (5,), "0-d embedding out")
    _check_f64(dE_0d, E.shape, "0-d embedding dE")
    check.allclose(out_0d, E[3], rtol=RTOL, atol=ATOL, label="0-d embedding out")
    check.allclose(dE_0d[3], dx_0d, rtol=RTOL, atol=ATOL, label="0-d embedding dE row 3")
    check.allclose(np.delete(dE_0d, 3, axis=0), np.zeros((6, 5)), rtol=0.0, atol=0.0, label="0-d other rows")

    # Empty tokens (0,) and (2, 0)
    for empty_shape in [(0,), (2, 0)]:
        tok_empty = np.zeros(empty_shape, dtype=np.int64)
        out_e, c_e = bp.embedding_forward(tok_empty, E)
        _check_f64(out_e, (*empty_shape, 5), f"empty embedding out {empty_shape}")
        dE_e = bp.embedding_backward(np.zeros((*empty_shape, 5), dtype=np.float64), c_e)
        _check_f64(dE_e, E.shape, f"empty embedding dE {empty_shape}")
        check.allclose(dE_e, np.zeros_like(E), rtol=0.0, atol=0.0, label=f"empty dE {empty_shape}")


@case("rnn_step distinct shapes (B=1, B=4 repeated, D>H) and cache reuse", public=True)
def rnn_step_distinct_shapes_and_repeats(ctx):
    bp = ctx.solution
    rng = ctx.rng
    configs = [
        ([3], 8, 5, 7),
        ([2, 0, 2, 2], 8, 5, 7),
        ([0, 0], 4, 6, 3),
    ]
    for tokens_list, vocab, D, H in configs:
        B = len(tokens_list)
        tokens_t = np.array(tokens_list, dtype=np.int64)
        h_prev = rng.normal(scale=0.5, size=(B, H))
        E = rng.normal(scale=0.5, size=(vocab, D))
        W = rng.normal(scale=0.4, size=(D, H))
        U = rng.normal(scale=0.4, size=(H, H))
        b = rng.normal(scale=0.3, size=(H,))
        dh_next = rng.normal(size=(B, H))

        h_next, cache = bp.rnn_step_forward(tokens_t, h_prev, E, W, U, b)
        dh_prev_r, dE_r, dW_r, dU_r, db_r = bp.rnn_step_backward(dh_next, cache)
        _check_f64(h_next, (B, H), f"h_next {(vocab, D, H, B)}")
        dh_prev, dE, dW, dU, db = (
            dh_prev_r.copy(),
            dE_r.copy(),
            dW_r.copy(),
            dU_r.copy(),
            db_r.copy(),
        )

        # Cache reuse: second backward with scaled dh_next must scale every gradient by 2.5
        dh_prev2, dE2, dW2, dU2, db2 = bp.rnn_step_backward(2.5 * dh_next, cache)
        check.allclose(dh_prev2, 2.5 * dh_prev, rtol=RTOL, atol=ATOL, label="cache reuse dh_prev")
        check.allclose(dE2, 2.5 * dE, rtol=RTOL, atol=ATOL, label="cache reuse dE")
        check.allclose(dW2, 2.5 * dW, rtol=RTOL, atol=ATOL, label="cache reuse dW")
        check.allclose(dU2, 2.5 * dU, rtol=RTOL, atol=ATOL, label="cache reuse dU")
        check.allclose(db2, 2.5 * db, rtol=RTOL, atol=ATOL, label="cache reuse db")

        # PyTorch float64 oracle
        Et, ht = _torch_f64(E, True), _torch_f64(h_prev, True)
        Wt, Ut, bt = _torch_f64(W, True), _torch_f64(U, True), _torch_f64(b, True)
        out_t = torch.tanh(Et[torch.tensor(tokens_t, dtype=torch.long)] @ Wt + ht @ Ut + bt)
        (out_t * _torch_f64(dh_next)).sum().backward()

        check.allclose(h_next, out_t.detach().numpy(), rtol=RTOL, atol=ATOL, label="h_next vs torch")
        check.allclose(dh_prev, ht.grad.numpy(), rtol=RTOL, atol=ATOL, label="dh_prev vs torch")
        check.allclose(dE, Et.grad.numpy(), rtol=RTOL, atol=ATOL, label="dE vs torch")
        check.allclose(dW, Wt.grad.numpy(), rtol=RTOL, atol=ATOL, label="dW vs torch")
        check.allclose(dU, Ut.grad.numpy(), rtol=RTOL, atol=ATOL, label="dU vs torch")
        check.allclose(db, bt.grad.numpy(), rtol=RTOL, atol=ATOL, label="db vs torch")

        # Central finite differences
        _check_numeric(
            bp,
            lambda z, tt=tokens_t, E=E, W=W, U=U, b=b, dn=dh_next: float(
                np.sum(bp.rnn_step_forward(tt, z, E, W, U, b)[0] * dn)
            ),
            h_prev,
            dh_prev,
            f"numeric dh_prev B={B}",
        )
        _check_numeric(
            bp,
            lambda z, tt=tokens_t, hp=h_prev, E=E, W=W, b=b, dn=dh_next: float(
                np.sum(bp.rnn_step_forward(tt, hp, E, W, z, b)[0] * dn)
            ),
            U,
            dU,
            f"numeric dU B={B}",
        )
        _check_numeric(
            bp,
            lambda z, tt=tokens_t, hp=h_prev, W=W, U=U, b=b, dn=dh_next: float(
                np.sum(bp.rnn_step_forward(tt, hp, z, W, U, b)[0] * dn)
            ),
            E,
            dE,
            f"numeric dE B={B}",
        )


@case("ValueError on invalid token dtypes, out-of-range IDs, and shape mismatches", public=True)
def validation_errors(ctx):
    bp = ctx.solution
    E = np.ones((5, 3), dtype=np.float64)
    h_prev = np.ones((2, 4), dtype=np.float64)
    W = np.ones((3, 4), dtype=np.float64)
    U = np.ones((4, 4), dtype=np.float64)
    b = np.ones((4,), dtype=np.float64)
    tok = np.array([0, 1], dtype=np.int64)

    # embedding_forward errors
    check.raises(ValueError, bp.embedding_forward, tok, np.ones((5,)), label="embedding 1-D E")
    check.raises(ValueError, bp.embedding_forward, tok, np.ones((5, 3, 1)), label="embedding 3-D E")
    check.raises(ValueError, bp.embedding_forward, np.array([0, 5]), E, label="embedding token >= vocab")
    check.raises(ValueError, bp.embedding_forward, np.array([-1, 0]), E, label="embedding negative token")
    check.raises(ValueError, bp.embedding_forward, np.array([0.0, 1.0]), E, label="embedding float tokens")
    check.raises(ValueError, bp.embedding_forward, np.array([True, False]), E, label="embedding bool tokens")

    # embedding_backward shape error
    _, emb_cache = bp.embedding_forward(tok, E)
    check.raises(ValueError, bp.embedding_backward, np.ones((2, 4)), emb_cache, label="embedding_backward bad D")
    check.raises(ValueError, bp.embedding_backward, np.ones((1, 3)), emb_cache, label="embedding_backward broadcastable B")

    # rnn_step_forward errors
    check.raises(ValueError, bp.rnn_step_forward, np.array([[0, 1]]), h_prev, E, W, U, b, label="rnn_step 2-D tokens_t")
    check.raises(ValueError, bp.rnn_step_forward, np.array([0.0, 1.0]), h_prev, E, W, U, b, label="rnn_step float tokens_t")
    check.raises(ValueError, bp.rnn_step_forward, np.array([True, False]), h_prev, E, W, U, b, label="rnn_step bool tokens_t")
    check.raises(ValueError, bp.rnn_step_forward, np.array([0, -1]), h_prev, E, W, U, b, label="rnn_step negative token")
    check.raises(ValueError, bp.rnn_step_forward, tok, np.ones((3, 4)), E, W, U, b, label="rnn_step h_prev batch mismatch")
    check.raises(ValueError, bp.rnn_step_forward, tok, np.ones((1, 4)), E, W, U, b, label="rnn_step broadcastable h_prev (1, H)")
    check.raises(ValueError, bp.rnn_step_forward, tok, np.ones((2, 4, 1)), E, W, U, b, label="rnn_step 3-D h_prev")
    check.raises(ValueError, bp.rnn_step_forward, tok, h_prev, E, np.ones((4, 4)), U, b, label="rnn_step W input dim mismatch")
    check.raises(ValueError, bp.rnn_step_forward, tok, h_prev, E, W, np.ones((4, 5)), b, label="rnn_step non-square U")
    check.raises(ValueError, bp.rnn_step_forward, tok, h_prev, E, W, U, np.ones((1,)), label="rnn_step broadcastable b (1,)")
    check.raises(ValueError, bp.rnn_step_forward, tok, h_prev, E, W, U, np.ones((1, 4)), label="rnn_step 2-D b")

    # rnn_step_backward shape error
    _, step_cache = bp.rnn_step_forward(tok, h_prev, E, W, U, b)
    check.raises(ValueError, bp.rnn_step_backward, np.ones((2, 5)), step_cache, label="rnn_step_backward bad H")
    check.raises(ValueError, bp.rnn_step_backward, np.ones((1, 4)), step_cache, label="rnn_step_backward broadcastable (1, H)")


@case("int32/uint8 tokens and float32/Python-list arrays promote to float64")
def dtypes_and_arraylike_inputs(ctx):
    bp = ctx.solution
    E64 = np.array([[0.5, -0.5], [1.0, 0.5], [-0.5, 1.0]], dtype=np.float64)
    h64 = np.array([[0.2, -0.4, 0.1], [-0.2, 0.1, 0.4]], dtype=np.float64)
    W64 = np.array([[0.5, -0.5, 1.0], [1.0, 0.5, -0.5]], dtype=np.float64)
    U64 = np.array([[0.4, -0.2, 0.1], [0.0, 0.5, -0.3], [-0.1, 0.3, 0.6]], dtype=np.float64)
    b64 = np.array([0.1, -0.2, 0.3], dtype=np.float64)
    dh64 = np.array([[1.0, -0.5, 0.25], [-0.5, 0.25, 1.0]], dtype=np.float64)
    tok64 = np.array([1, 1], dtype=np.int64)

    Et, ht = _torch_f64(E64, True), _torch_f64(h64, True)
    Wt, Ut, bt = _torch_f64(W64, True), _torch_f64(U64, True), _torch_f64(b64, True)
    out_t = torch.tanh(Et[torch.tensor(tok64, dtype=torch.long)] @ Wt + ht @ Ut + bt)
    (out_t * _torch_f64(dh64)).sum().backward()

    variants = [
        (
            "int32 + float32",
            tok64.astype(np.int32),
            h64.astype(np.float32),
            E64.astype(np.float32),
            W64.astype(np.float32),
            U64.astype(np.float32),
            b64.astype(np.float32),
            dh64.astype(np.float32),
            1e-6,
        ),
        (
            "uint8 + Python lists",
            tok64.astype(np.uint8),
            h64.tolist(),
            E64.tolist(),
            W64.tolist(),
            U64.tolist(),
            b64.tolist(),
            dh64.tolist(),
            RTOL,
        ),
    ]
    for tag, t_in, h_in, E_in, W_in, U_in, b_in, dh_in, tol in variants:
        h_next, cache = bp.rnn_step_forward(t_in, h_in, E_in, W_in, U_in, b_in)
        dh_prev, dE, dW, dU, db = bp.rnn_step_backward(dh_in, cache)
        _check_f64(h_next, h64.shape, f"h_next ({tag})")
        _check_f64(dh_prev, h64.shape, f"dh_prev ({tag})")
        _check_f64(dE, E64.shape, f"dE ({tag})")
        _check_f64(dW, W64.shape, f"dW ({tag})")
        _check_f64(dU, U64.shape, f"dU ({tag})")
        _check_f64(db, b64.shape, f"db ({tag})")
        check.allclose(h_next, out_t.detach().numpy(), rtol=tol, atol=tol, label=f"h_next ({tag})")
        check.allclose(dh_prev, ht.grad.numpy(), rtol=tol, atol=tol, label=f"dh_prev ({tag})")
        check.allclose(dE, Et.grad.numpy(), rtol=tol, atol=tol, label=f"dE ({tag})")
        check.allclose(dW, Wt.grad.numpy(), rtol=tol, atol=tol, label=f"dW ({tag})")
        check.allclose(dU, Ut.grad.numpy(), rtol=tol, atol=tol, label=f"dU ({tag})")
        check.allclose(db, bt.grad.numpy(), rtol=tol, atol=tol, label=f"db ({tag})")


@case("zero upstream gradient and saturated tanh pre-activations")
def zero_and_saturated_regimes(ctx):
    bp = ctx.solution
    rng = ctx.rng
    B, vocab, D, H = 3, 6, 4, 5
    tokens_t = np.array([2, 2, 4], dtype=np.int64)
    h_prev = np.zeros((B, H), dtype=np.float64)
    E = rng.normal(scale=4.0, size=(vocab, D))
    W = rng.normal(scale=2.0, size=(D, H))
    U = rng.normal(scale=1.5, size=(H, H))
    b = np.array([6.0, -6.0, 0.0, 5.0, -5.0], dtype=np.float64)

    h_next, cache = bp.rnn_step_forward(tokens_t, h_prev, E, W, U, b)

    # Zero upstream gradient -> all gradients must be identically zero
    dh_prev0, dE0, dW0, dU0, db0 = bp.rnn_step_backward(np.zeros((B, H)), cache)
    check.allclose(dh_prev0, np.zeros_like(h_prev), rtol=0.0, atol=0.0, label="zero dh_next -> dh_prev")
    check.allclose(dE0, np.zeros_like(E), rtol=0.0, atol=0.0, label="zero dh_next -> dE")
    check.allclose(dW0, np.zeros_like(W), rtol=0.0, atol=0.0, label="zero dh_next -> dW")
    check.allclose(dU0, np.zeros_like(U), rtol=0.0, atol=0.0, label="zero dh_next -> dU")
    check.allclose(db0, np.zeros_like(b), rtol=0.0, atol=0.0, label="zero dh_next -> db")

    # Non-zero upstream on saturated tanh
    dh_next = rng.normal(size=(B, H))
    dh_prev, dE, dW, dU, db = bp.rnn_step_backward(dh_next, cache)
    Et, ht = _torch_f64(E, True), _torch_f64(h_prev, True)
    Wt, Ut, bt = _torch_f64(W, True), _torch_f64(U, True), _torch_f64(b, True)
    out_t = torch.tanh(Et[torch.tensor(tokens_t, dtype=torch.long)] @ Wt + ht @ Ut + bt)
    (out_t * _torch_f64(dh_next)).sum().backward()
    check.allclose(h_next, out_t.detach().numpy(), rtol=RTOL, atol=ATOL, label="saturated h_next")
    check.allclose(dh_prev, ht.grad.numpy(), rtol=RTOL, atol=ATOL, label="saturated dh_prev")
    check.allclose(dE, Et.grad.numpy(), rtol=RTOL, atol=ATOL, label="saturated dE")
    check.allclose(dW, Wt.grad.numpy(), rtol=RTOL, atol=ATOL, label="saturated dW")
    check.allclose(dU, Ut.grad.numpy(), rtol=RTOL, atol=ATOL, label="saturated dU")
    check.allclose(db, bt.grad.numpy(), rtol=RTOL, atol=ATOL, label="saturated db")


@case("random shapes with repeated tokens match torch.autograd and numeric_grad")
def random_rnn_steps_vs_torch_and_numeric(ctx):
    bp = ctx.solution
    shape_pool = [(6, 3, 4, 3), (7, 5, 3, 4), (5, 2, 6, 2), (8, 4, 5, 3)]

    def prop(rng):
        vocab, D, H, B = shape_pool[int(rng.integers(0, len(shape_pool)))]
        tokens_t = rng.integers(0, vocab, size=(B,), dtype=np.int64)
        # Force a repeat when B >= 2
        if B >= 2:
            tokens_t[-1] = tokens_t[0]
        h_prev = rng.normal(scale=0.5, size=(B, H))
        E = rng.normal(scale=0.5, size=(vocab, D))
        W = rng.normal(scale=0.4, size=(D, H))
        U = rng.normal(scale=0.4, size=(H, H))
        b = rng.normal(scale=0.3, size=(H,))
        dh_next = rng.normal(size=(B, H))

        h_next, cache = bp.rnn_step_forward(tokens_t, h_prev, E, W, U, b)
        dh_prev, dE, dW, dU, db = bp.rnn_step_backward(dh_next, cache)

        Et, ht = _torch_f64(E, True), _torch_f64(h_prev, True)
        Wt, Ut, bt = _torch_f64(W, True), _torch_f64(U, True), _torch_f64(b, True)
        out_t = torch.tanh(Et[torch.tensor(tokens_t, dtype=torch.long)] @ Wt + ht @ Ut + bt)
        (out_t * _torch_f64(dh_next)).sum().backward()

        check.allclose(h_next, out_t.detach().numpy(), rtol=RTOL, atol=ATOL, label="random h_next")
        check.allclose(dh_prev, ht.grad.numpy(), rtol=RTOL, atol=ATOL, label="random dh_prev")
        check.allclose(dE, Et.grad.numpy(), rtol=RTOL, atol=ATOL, label="random dE")
        check.allclose(dW, Wt.grad.numpy(), rtol=RTOL, atol=ATOL, label="random dW")
        check.allclose(dU, Ut.grad.numpy(), rtol=RTOL, atol=ATOL, label="random dU")
        check.allclose(db, bt.grad.numpy(), rtol=RTOL, atol=ATOL, label="random db")

        _check_numeric(
            bp,
            lambda z: float(np.sum(bp.rnn_step_forward(tokens_t, h_prev, z, W, U, b)[0] * dh_next)),
            E,
            dE,
            "random numeric dE",
        )

    check.forall(prop, trials=8)
