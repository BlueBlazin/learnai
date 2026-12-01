"""Tests for gradient-norms-and-clipping, a lesson of the chain `backprop`.

Compares `global_grad_norm`, `clip_grad_norm`, and `rnn_state_grad_norms` against
`torch.nn.utils.clip_grad_norm_` and `torch.autograd` in float64, verifying overflow
safety, direction preservation, non-mutation, and the vanishing/exploding regimes.

Which case is written for which mutant:
    per_array_clipping          worked_example, clip_matches_pytorch_and_preserves_direction
    overflows_on_huge_grads     global_norm_edges_and_overflow
    mutates_input_grads         worked_example, clip_matches_pytorch_and_preserves_direction
    skips_eps_in_denominator    clip_matches_pytorch_and_preserves_direction
    elementwise_value_clip      worked_example, clip_matches_pytorch_and_preserves_direction
    reversed_norms_order        worked_example, state_grad_norms_vs_torch_and_regimes
    off_by_one_norms_length     worked_example, state_grad_norms_vs_torch_and_regimes
    missing_validation          validation_errors
    uses_autograd               forbidden_source guard on every case
"""

import numpy as np
import torch

from learnai.judge import case, check

CLIP_RTOL = 1e-12
CLIP_ATOL = 1e-12
RNN_RTOL = 1e-10
RNN_ATOL = 1e-10


def _torch_f64(arr, requires_grad=False):
    return torch.tensor(
        np.asarray(arr, dtype=np.float64), dtype=torch.float64, requires_grad=requires_grad
    )


def _check_f64(arr, shape, label):
    check.that(
        isinstance(arr, np.ndarray) and arr.dtype == np.float64,
        f"{label}: expected float64 ndarray, got {type(arr).__name__} "
        f"(dtype={getattr(arr, 'dtype', None)})",
    )
    check.shape(arr, shape, label=label)


def _orthogonal_matrix(rng, n):
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    return q.astype(np.float64)


def _torch_state_norms(tokens, h0, E, W, U, b, dh_last):
    T = tokens.shape[1]
    Et, Wt, Ut, bt = _torch_f64(E), _torch_f64(W), _torch_f64(U), _torch_f64(b)
    h = _torch_f64(h0, requires_grad=True)
    states = [h]
    for step in range(T):
        x = Et[torch.tensor(tokens[:, step], dtype=torch.long)]
        h = torch.tanh(x @ Wt + h @ Ut + bt)
        h.retain_grad()
        states.append(h)
    (states[-1] * _torch_f64(dh_last)).sum().backward()
    return np.array([torch.linalg.vector_norm(s.grad).item() for s in reversed(states)], dtype=np.float64)


def _torch_clip(grads, max_norm):
    torch_params = []
    for k, g in grads.items():
        p = torch.zeros_like(_torch_f64(g), requires_grad=True)
        p.grad = _torch_f64(g).clone()
        torch_params.append((k, p))
    total = torch.nn.utils.clip_grad_norm_([p for _, p in torch_params], max_norm)
    return {k: p.grad.numpy() for k, p in torch_params}, total.item()


@case("worked example: global clipping and 3-step vanishing vs exploding norms", public=True)
def worked_example(ctx):
    bp = ctx.solution
    # Part 1: clip_grad_norm
    grads = {
        "W": np.array([[3.0, 0.0], [0.0, 0.0]], dtype=np.float64),
        "b": np.array([0.0, 4.0], dtype=np.float64),
    }
    grads_orig = {k: v.copy() for k, v in grads.items()}
    clipped, total_norm = bp.clip_grad_norm(grads, max_norm=2.0)

    check.that(
        isinstance(total_norm, float),
        f"total_norm: expected Python float, got {type(total_norm).__name__}",
    )
    check.allclose(np.array(total_norm), np.array(5.0), rtol=CLIP_RTOL, atol=CLIP_ATOL, label="worked total_norm")

    pt_clipped, pt_total = _torch_clip(grads_orig, 2.0)
    check.allclose(np.array(total_norm), np.array(pt_total), rtol=CLIP_RTOL, atol=CLIP_ATOL, label="worked total vs torch")
    for k, g in grads.items():
        _check_f64(clipped[k], g.shape, f"worked clipped[{k!r}]")
        check.allclose(clipped[k], pt_clipped[k], rtol=CLIP_RTOL, atol=CLIP_ATOL, label=f"worked clipped[{k!r}]")
        check.allclose(g, grads_orig[k], rtol=0.0, atol=0.0, label=f"caller grads[{k!r}] must not be mutated")

    # Part 2: 3-step state gradient norms
    E = np.array([[0.5, -0.5], [1.0, 0.0], [-0.5, 0.5]], dtype=np.float64)
    W = np.array([[0.5, -0.5], [0.5, 0.5]], dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    tokens = np.array([[0, 1, 2]], dtype=np.int64)
    h0 = np.zeros((1, 2), dtype=np.float64)
    dh_last = np.array([[1.0, 0.0]], dtype=np.float64)

    for tag, U in [
        ("small U", np.array([[0.0, 0.5], [-0.5, 0.0]], dtype=np.float64)),
        ("large U", np.array([[0.0, 2.5], [-2.5, 0.0]], dtype=np.float64)),
    ]:
        norms = bp.rnn_state_grad_norms(tokens, h0, E, W, U, b, dh_last)
        _check_f64(norms, (4,), f"worked norms ({tag})")
        expected = _torch_state_norms(tokens, h0, E, W, U, b, dh_last)
        check.allclose(norms, expected, rtol=RNN_RTOL, atol=RNN_ATOL, label=f"worked norms ({tag})")


@case("global_grad_norm handles empty dicts, empty arrays, zeros, and 1e200 overflow safety", public=True)
def global_norm_edges_and_overflow(ctx):
    bp = ctx.solution
    # Empty dict
    n_empty = bp.global_grad_norm({})
    check.that(isinstance(n_empty, float), f"empty dict norm: expected float, got {type(n_empty).__name__}")
    check.equal(n_empty, 0.0, label="empty dict norm")

    # Empty arrays only
    n_empty_arr = bp.global_grad_norm({"a": np.zeros((0, 3)), "b": np.zeros((0,))})
    check.equal(n_empty_arr, 0.0, label="empty arrays norm")

    # All zeros
    n_zero = bp.global_grad_norm({"a": np.zeros((2, 3)), "b": np.zeros((4,))})
    check.equal(n_zero, 0.0, label="all-zero norm")

    # Mix of empty and non-empty
    n_mix = bp.global_grad_norm({"empty": np.zeros((0, 2)), "a": np.array([3.0, 0.0]), "b": np.array([[0.0, 4.0]])})
    check.allclose(np.array(n_mix), np.array(5.0), rtol=CLIP_RTOL, atol=CLIP_ATOL, label="mixed norm")

    # Overflow safety on exploding 1e200 values
    huge = {"a": np.array([3e200], dtype=np.float64), "b": np.array([4e200], dtype=np.float64)}
    n_huge = bp.global_grad_norm(huge)
    check.that(
        np.isfinite(n_huge),
        f"global_grad_norm on 1e200 overflowed to {n_huge!r}; rescale by max(|flat|) before squaring",
    )
    check.allclose(np.array(n_huge), np.array(5e200), rtol=CLIP_RTOL, atol=0.0, label="1e200 global_grad_norm")

    # Non-finite values: +inf and -inf must return +inf (not nan from inf/inf), nan must return nan
    n_pos_inf = bp.global_grad_norm({"a": np.array([np.inf, 1.0], dtype=np.float64)})
    check.that(
        isinstance(n_pos_inf, float) and np.isposinf(n_pos_inf),
        f"global_grad_norm on +inf must return +inf float, got {n_pos_inf!r}",
    )
    n_neg_inf = bp.global_grad_norm({"a": np.array([-np.inf, 2.0], dtype=np.float64)})
    check.that(
        isinstance(n_neg_inf, float) and np.isposinf(n_neg_inf),
        f"global_grad_norm on -inf must return +inf float, got {n_neg_inf!r}",
    )
    n_nan = bp.global_grad_norm({"a": np.array([np.nan, 1.0], dtype=np.float64)})
    check.that(
        isinstance(n_nan, float) and np.isnan(n_nan),
        f"global_grad_norm on nan must return nan float, got {n_nan!r}",
    )


@case("clip_grad_norm matches PyTorch across regimes, custom eps, non-mutation, and direction", public=True)
def clip_matches_pytorch_and_preserves_direction(ctx):
    bp = ctx.solution
    rng = ctx.rng
    regimes = [
        (0.0, 1.0),   # zero gradients
        (0.2, 5.0),   # strictly below max_norm
        (1.0, 1.0),   # equal to max_norm (tests PyTorch eps in denominator)
        (10.0, 1.0),  # above max_norm
        (5.0, 0.0),   # max_norm == 0
    ]
    for scale, max_norm in regimes:
        raw = {
            "W": rng.normal(size=(3, 5)),
            "U": rng.normal(size=(5, 5)),
            "b": rng.normal(size=(5,)),
        }
        base_norm = float(np.sqrt(sum(float(np.sum(v * v)) for v in raw.values())))
        grads = {k: v * (scale / base_norm) for k, v in raw.items()}
        grads_copy = {k: v.copy() for k, v in grads.items()}

        clipped, total_norm = bp.clip_grad_norm(grads, max_norm)
        check.that(clipped is not grads, "clip_grad_norm must return a new dict, not mutate/return grads")
        for k, g in grads.items():
            check.that(clipped[k] is not g, f"clipped[{k!r}] must be a new array, not alias grads[{k!r}]")
            check.allclose(g, grads_copy[k], rtol=0.0, atol=0.0, label=f"caller grads[{k!r}] mutated")

        pt_clipped, pt_total = _torch_clip(grads_copy, max_norm)
        check.allclose(
            np.array(total_norm),
            np.array(pt_total),
            rtol=CLIP_RTOL,
            atol=CLIP_ATOL,
            label=f"total_norm (scale={scale}, max_norm={max_norm})",
        )
        for k, g in grads.items():
            _check_f64(clipped[k], g.shape, f"clipped[{k!r}]")
            check.allclose(
                clipped[k],
                pt_clipped[k],
                rtol=CLIP_RTOL,
                atol=CLIP_ATOL,
                label=f"clipped[{k!r}] vs torch (scale={scale}, max_norm={max_norm})",
            )

    # Custom eps check
    g_eps = {"a": np.array([3.0, 4.0], dtype=np.float64)}
    c_eps, t_eps = bp.clip_grad_norm(g_eps, max_norm=5.0, eps=0.5)
    expected_coef = 5.0 / (5.0 + 0.5)
    check.allclose(np.array(t_eps), np.array(5.0), rtol=CLIP_RTOL, atol=CLIP_ATOL, label="custom eps total_norm")
    check.allclose(c_eps["a"], g_eps["a"] * expected_coef, rtol=CLIP_RTOL, atol=CLIP_ATOL, label="custom eps clipped")

    # Boundary where max_norm - eps < total_norm < max_norm: PyTorch still scales by max_norm / (total_norm + eps)
    g_near = {"a": np.array([4.8, 0.0], dtype=np.float64)}
    c_near, t_near = bp.clip_grad_norm(g_near, max_norm=5.0, eps=0.5)
    expected_near_coef = 5.0 / (4.8 + 0.5)
    check.allclose(np.array(t_near), np.array(4.8), rtol=CLIP_RTOL, atol=CLIP_ATOL, label="near-boundary total_norm")
    check.allclose(
        c_near["a"],
        g_near["a"] * expected_near_coef,
        rtol=CLIP_RTOL,
        atol=CLIP_ATOL,
        label="near-boundary clipped (total_norm < max_norm but total_norm + eps > max_norm)",
    )

    # Direction preservation vs per-array clipping and elementwise clipping
    g_dir = {"a": np.array([6.0, 0.0], dtype=np.float64), "b": np.array([0.0, 8.0], dtype=np.float64)}
    c_dir, _ = bp.clip_grad_norm(g_dir, max_norm=2.0)
    ratio_before = float(np.linalg.norm(g_dir["a"]) / np.linalg.norm(g_dir["b"]))
    ratio_after = float(np.linalg.norm(c_dir["a"]) / np.linalg.norm(c_dir["b"]))
    check.allclose(
        np.array(ratio_after),
        np.array(ratio_before),
        rtol=CLIP_RTOL,
        atol=CLIP_ATOL,
        label="global clipping must preserve norm ratio across arrays (not per-array or elementwise)",
    )


@case("rnn_state_grad_norms matches PyTorch exactly and shows vanishing vs exploding over 50 steps", public=True)
def state_grad_norms_vs_torch_and_regimes(ctx):
    bp = ctx.solution
    rng = ctx.rng
    B, T, vocab, D, H = 2, 6, 8, 4, 5
    tokens = rng.integers(0, vocab, size=(B, T), dtype=np.int64)
    h0 = rng.normal(size=(B, H))
    E = rng.normal(size=(vocab, D))
    W = rng.normal(size=(D, H))
    U = rng.normal(size=(H, H))
    b = rng.normal(size=(H,))
    dh_last = rng.normal(size=(B, H))

    norms = bp.rnn_state_grad_norms(tokens, h0, E, W, U, b, dh_last)
    _check_f64(norms, (T + 1,), "rnn_state_grad_norms")
    expected = _torch_state_norms(tokens, h0, E, W, U, b, dh_last)
    check.allclose(norms, expected, rtol=RNN_RTOL, atol=RNN_ATOL, label="rnn_state_grad_norms vs torch")

    # 50-step vanishing (0.5, 1.0) vs exploding (3.0) regimes
    H_big, D_big, vocab_big, T_big = 32, 8, 12, 50
    Q = _orthogonal_matrix(rng, H_big)
    E_b = rng.normal(0.0, 0.3, size=(vocab_big, D_big))
    W_b = rng.normal(0.0, 0.3, size=(D_big, H_big))
    b_b = np.zeros(H_big, dtype=np.float64)
    toks_b = rng.integers(0, vocab_big, size=(1, T_big), dtype=np.int64)
    h0_b = np.zeros((1, H_big), dtype=np.float64)
    dh_b = rng.normal(size=(1, H_big))
    dh_b /= np.linalg.norm(dh_b)

    n_small = bp.rnn_state_grad_norms(toks_b, h0_b, E_b, W_b, 0.5 * Q, b_b, dh_b)
    n_unit = bp.rnn_state_grad_norms(toks_b, h0_b, E_b, W_b, 1.0 * Q, b_b, dh_b)
    n_large = bp.rnn_state_grad_norms(toks_b, h0_b, E_b, W_b, 3.0 * Q, b_b, dh_b)

    check.allclose(np.array(n_small[0]), np.array(1.0), rtol=CLIP_RTOL, atol=CLIP_ATOL, label="norms[0] == ||dh_last||")
    check.that(
        n_small[-1] < 1e-12,
        f"scale=0.5 after 50 steps should vanish below 1e-12, got {n_small[-1]:.3e}",
    )
    check.that(
        n_unit[-1] < 1e-2,
        f"scale=1.0 with tanh saturation after 50 steps should vanish below 1e-2, got {n_unit[-1]:.3e}",
    )
    check.that(
        n_large[-1] > 100.0,
        f"scale=3.0 after 50 steps should explode above 100.0, got {n_large[-1]:.3e}",
    )


@case("ValueError on negative max_norm, non-positive eps, or invalid RNN inputs", public=True)
def validation_errors(ctx):
    bp = ctx.solution
    grads = {"a": np.array([3.0, 4.0], dtype=np.float64)}
    check.raises(ValueError, bp.clip_grad_norm, grads, -1.0, label="negative max_norm")
    check.raises(ValueError, bp.clip_grad_norm, grads, 1.0, 0.0, label="eps == 0")
    check.raises(ValueError, bp.clip_grad_norm, grads, 1.0, -1e-6, label="negative eps")

    E = np.ones((5, 3), dtype=np.float64)
    W = np.ones((3, 4), dtype=np.float64)
    U = np.ones((4, 4), dtype=np.float64)
    b = np.ones((4,), dtype=np.float64)
    h0 = np.ones((2, 4), dtype=np.float64)
    dh_last = np.ones((2, 4), dtype=np.float64)
    tok = np.array([[0, 1, 2], [2, 3, 4]], dtype=np.int64)

    check.raises(ValueError, bp.rnn_state_grad_norms, np.zeros((0, 3), dtype=np.int64), np.zeros((0, 4)), E, W, U, b, np.zeros((0, 4)), label="empty B=0")
    check.raises(ValueError, bp.rnn_state_grad_norms, np.zeros((2, 0), dtype=np.int64), h0, E, W, U, b, dh_last, label="empty T=0")
    check.raises(ValueError, bp.rnn_state_grad_norms, np.array([0, 1], dtype=np.int64), h0, E, W, U, b, dh_last, label="1-D tokens")
    check.raises(ValueError, bp.rnn_state_grad_norms, np.array([[0.0, 1.0], [1.0, 2.0]]), h0, E, W, U, b, dh_last, label="float tokens")
    check.raises(ValueError, bp.rnn_state_grad_norms, np.array([[True, False], [False, True]]), h0, E, W, U, b, dh_last, label="bool tokens")
    check.raises(ValueError, bp.rnn_state_grad_norms, np.array([[0, 5], [1, 2]], dtype=np.int64), h0, E, W, U, b, dh_last, label="token >= vocab")
    check.raises(ValueError, bp.rnn_state_grad_norms, tok, h0, E, W, U, b, np.ones((2, 5)), label="dh_last shape mismatch")
    check.raises(ValueError, bp.rnn_state_grad_norms, tok, h0, E, W, U, b, np.ones((1, 4)), label="dh_last broadcastable shape")


@case("float32/Python-list arrays and int32 tokens promote to float64")
def dtypes_and_arraylike_inputs(ctx):
    bp = ctx.solution
    g_list = {"a": [[3.0, 0.0]], "b": [0.0, 4.0]}
    g_f32 = {"a": np.array([[3.0, 0.0]], dtype=np.float32), "b": np.array([0.0, 4.0], dtype=np.float32)}
    for tag, g_in in [("Python lists", g_list), ("float32 arrays", g_f32)]:
        n = bp.global_grad_norm(g_in)
        check.that(isinstance(n, float), f"global_grad_norm ({tag}): expected float")
        check.allclose(np.array(n), np.array(5.0), rtol=CLIP_RTOL, atol=CLIP_ATOL, label=f"norm ({tag})")
        clipped, total = bp.clip_grad_norm(g_in, max_norm=2.0)
        check.allclose(np.array(total), np.array(5.0), rtol=CLIP_RTOL, atol=CLIP_ATOL, label=f"clip total ({tag})")
        _check_f64(clipped["a"], (1, 2), f"clipped['a'] ({tag})")
        _check_f64(clipped["b"], (2,), f"clipped['b'] ({tag})")

    E64 = np.array([[0.5, -0.5], [1.0, 0.0], [-0.5, 0.5]], dtype=np.float64)
    W64 = np.array([[0.5, -0.5], [0.5, 0.5]], dtype=np.float64)
    U64 = np.array([[0.0, 0.5], [-0.5, 0.0]], dtype=np.float64)
    b64 = np.zeros(2, dtype=np.float64)
    h0_64 = np.zeros((1, 2), dtype=np.float64)
    dh64 = np.array([[1.0, 0.0]], dtype=np.float64)
    tok64 = np.array([[0, 1, 2]], dtype=np.int64)
    expected = _torch_state_norms(tok64, h0_64, E64, W64, U64, b64, dh64)

    norms_f32 = bp.rnn_state_grad_norms(
        tok64.astype(np.int32),
        h0_64.astype(np.float32),
        E64.astype(np.float32),
        W64.astype(np.float32),
        U64.astype(np.float32),
        b64.astype(np.float32),
        dh64.astype(np.float32),
    )
    _check_f64(norms_f32, (4,), "norms (int32 + float32)")
    check.allclose(norms_f32, expected, rtol=1e-6, atol=1e-6, label="norms (int32 + float32)")


@case("random gradient dicts and RNN configs match PyTorch")
def random_clip_and_norms_property(ctx):
    bp = ctx.solution
    shape_pool = [(2, 4, 6, 3, 5), (3, 5, 7, 4, 4), (1, 7, 5, 3, 6)]

    def prop(rng):
        grads = {
            "E": rng.normal(scale=2.0, size=(5, 3)),
            "W": rng.normal(scale=2.0, size=(3, 4)),
            "b": rng.normal(scale=2.0, size=(4,)),
        }
        max_norm = float(rng.uniform(0.1, 15.0))
        clipped, total = bp.clip_grad_norm(grads, max_norm)
        pt_clipped, pt_total = _torch_clip(grads, max_norm)
        check.allclose(np.array(total), np.array(pt_total), rtol=CLIP_RTOL, atol=CLIP_ATOL, label="random total_norm")
        for k in grads:
            check.allclose(clipped[k], pt_clipped[k], rtol=CLIP_RTOL, atol=CLIP_ATOL, label=f"random clipped[{k!r}]")
        clipped_norm = bp.global_grad_norm(clipped)
        check.that(
            clipped_norm <= max_norm + 1e-12,
            f"clipped global norm {clipped_norm} exceeded max_norm {max_norm}",
        )

        B, T, vocab, D, H = shape_pool[int(rng.integers(0, len(shape_pool)))]
        tokens = rng.integers(0, vocab, size=(B, T), dtype=np.int64)
        h0 = rng.normal(size=(B, H))
        E = rng.normal(scale=0.5, size=(vocab, D))
        W = rng.normal(scale=0.5, size=(D, H))
        U = rng.normal(scale=0.6, size=(H, H))
        b = rng.normal(scale=0.2, size=(H,))
        dh_last = rng.normal(size=(B, H))
        norms = bp.rnn_state_grad_norms(tokens, h0, E, W, U, b, dh_last)
        expected = _torch_state_norms(tokens, h0, E, W, U, b, dh_last)
        check.allclose(norms, expected, rtol=RNN_RTOL, atol=RNN_ATOL, label="random state norms")

    check.forall(prop, trials=8)
