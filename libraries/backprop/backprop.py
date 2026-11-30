"""backprop: manual backpropagation for an RNN language model in NumPy float64.

Every floating-point computation runs in ``numpy.float64`` so central finite-difference
gradient checks achieve relative errors below ``1e-8`` at step size ``h = 1e-5``.
No autodiff framework is used anywhere in the library.

The RNN language model follows the same parameter convention as ``dyad-forward-pass``:
a dict ``params`` with keys ``"E"`` ``(vocab, D)``, ``"W"`` ``(D, H)``, ``"U"``
``(H, H)``, ``"b"`` ``(H,)``, ``"V"`` ``(H, vocab)``, and ``"c"`` ``(vocab,)``.
At step ``t``, the token embedding is ``x_t = E[tokens[:, t]]``, the hidden state is
``h_t = tanh(x_t @ W + h_{t-1} @ U + b)``, and the logits are ``h_t @ V + c``.

The code stands in lesson order, with a dashed comment banner naming each lesson's id.
"""

import numpy as np

# ---- gradient-checker ----


def numeric_grad(f, x, h=1e-5):
    """Central-difference gradient of scalar function ``f`` at array ``x``.

    ``f`` maps a float64 ``np.ndarray`` of shape ``x.shape`` to a real scalar. ``x`` is
    converted to float64 without mutating the caller's array. ``h`` is the positive
    finite-difference step size.

    Returns a float64 ``np.ndarray`` of shape ``x.shape`` whose entry at multi-index
    ``idx`` is ``(f(x + h * e_idx) - f(x - h * e_idx)) / (2 * h)``. Raises
    ``ValueError`` when ``h <= 0``.
    """
    if h <= 0:
        raise ValueError(f"h must be positive, got {h}")
    x_arr = np.array(x, dtype=np.float64, copy=True)
    grad = np.zeros_like(x_arr, dtype=np.float64)
    for idx in np.ndindex(x_arr.shape):
        orig = x_arr[idx]
        x_arr[idx] = orig + h
        f_plus = float(f(x_arr.copy()))
        x_arr[idx] = orig - h
        f_minus = float(f(x_arr.copy()))
        x_arr[idx] = orig
        grad[idx] = (f_plus - f_minus) / (2.0 * h)
    return grad


def rel_error(analytic, numeric, eps=1e-8):
    """Relative error between two arrays of the same shape in the max (L-infinity) norm.

    Computes ``max(|a - n|) / max(max(|a|), max(|n|), eps)`` in float64 across all
    elements, or ``0.0`` when the arrays have zero elements. Raises ``ValueError`` when
    the shapes differ or ``eps <= 0``.
    """
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")
    a = np.asarray(analytic, dtype=np.float64)
    n = np.asarray(numeric, dtype=np.float64)
    if a.shape != n.shape:
        raise ValueError(f"shape mismatch: analytic {a.shape} vs numeric {n.shape}")
    if a.size == 0:
        return 0.0
    max_diff = float(np.max(np.abs(a - n)))
    scale = max(float(np.max(np.abs(a))), float(np.max(np.abs(n))), float(eps))
    return max_diff / scale


def check_grad(f, x, analytic_grad, h=1e-5, tol=1e-6, eps=1e-8):
    """Compare ``analytic_grad`` against ``numeric_grad(f, x, h=h)``.

    Returns ``(passed, error)`` where ``error`` is ``rel_error(analytic_grad, numeric,
    eps=eps)`` and ``passed`` is ``bool(error <= tol)``. Raises ``ValueError`` on
    invalid ``h``, ``eps``, or mismatched shapes.
    """
    numeric = numeric_grad(f, x, h=h)
    error = rel_error(analytic_grad, numeric, eps=eps)
    return bool(error <= tol), error


# ---- affine-tanh-backward ----


def affine_forward(x, W, b):
    """Batched affine transformation ``out = x @ W + b``.

    ``x`` has shape ``(B, D)``, ``W`` has shape ``(D, H)``, and ``b`` has shape ``(H,)``.
    Returns ``(out, cache)`` where ``out`` is a float64 array of shape ``(B, H)`` and
    ``cache`` is an opaque object for ``affine_backward``. Raises ``ValueError`` on
    incompatible shapes.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    W_arr = np.asarray(W, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    if x_arr.ndim != 2 or W_arr.ndim != 2 or b_arr.ndim != 1:
        raise ValueError(
            f"expected x (B, D), W (D, H), b (H,); got {x_arr.shape}, {W_arr.shape}, {b_arr.shape}"
        )
    if x_arr.shape[1] != W_arr.shape[0] or W_arr.shape[1] != b_arr.shape[0]:
        raise ValueError(
            f"incompatible shapes: x {x_arr.shape}, W {W_arr.shape}, b {b_arr.shape}"
        )
    out = x_arr @ W_arr + b_arr
    return out, (x_arr, W_arr)


def affine_backward(dout, cache):
    """Backward pass for ``affine_forward``.

    ``dout`` has shape ``(B, H)`` and ``cache`` is the value returned by
    ``affine_forward``. Returns ``(dx, dW, db)`` as float64 arrays with the shapes of
    ``x``, ``W``, and ``b``. Raises ``ValueError`` if ``dout`` has the wrong shape.
    """
    x_arr, W_arr = cache
    dout_arr = np.asarray(dout, dtype=np.float64)
    expected = (x_arr.shape[0], W_arr.shape[1])
    if dout_arr.shape != expected:
        raise ValueError(f"expected dout shape {expected}, got {dout_arr.shape}")
    dx = dout_arr @ W_arr.T
    dW = x_arr.T @ dout_arr
    db = np.sum(dout_arr, axis=0)
    return dx, dW, db


def tanh_forward(x):
    """Elementwise hyperbolic tangent ``out = tanh(x)``.

    ``x`` is any float64-convertible array. Returns ``(out, cache)`` where ``out`` has
    shape ``x.shape`` and dtype float64, and ``cache`` is passed to ``tanh_backward``.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    out = np.tanh(x_arr)
    return out, out


def tanh_backward(dout, cache):
    """Backward pass for ``tanh_forward``.

    ``dout`` has the same shape as the forward input and ``cache`` is the value returned
    by ``tanh_forward``. Returns ``dx`` as a float64 array of shape ``dout.shape``.
    Raises ``ValueError`` on shape mismatch.
    """
    out = cache
    dout_arr = np.asarray(dout, dtype=np.float64)
    if dout_arr.shape != out.shape:
        raise ValueError(f"expected dout shape {out.shape}, got {dout_arr.shape}")
    return dout_arr * (1.0 - out * out)


def affine_tanh_forward(x, W, b):
    """Batched affine layer followed by ``tanh``: ``h = tanh(x @ W + b)``.

    ``x`` is ``(B, D)``, ``W`` is ``(D, H)``, and ``b`` is ``(H,)``. Returns
    ``(h, cache)`` where ``h`` is float64 of shape ``(B, H)`` and ``cache`` is passed to
    ``affine_tanh_backward``.
    """
    pre, aff_cache = affine_forward(x, W, b)
    h, act_cache = tanh_forward(pre)
    return h, (aff_cache, act_cache)


def affine_tanh_backward(dh, cache):
    """Backward pass for ``affine_tanh_forward``.

    ``dh`` has shape ``(B, H)`` and ``cache`` is returned by ``affine_tanh_forward``.
    Returns ``(dx, dW, db)`` as float64 arrays matching ``x``, ``W``, and ``b``.
    """
    aff_cache, act_cache = cache
    dpre = tanh_backward(dh, act_cache)
    return affine_backward(dpre, aff_cache)


# ---- softmax-xent-backward ----


def softmax(logits):
    """Numerically stable softmax along the last axis.

    ``logits`` has at least one dimension and a non-empty last axis. Returns a float64
    array of shape ``logits.shape`` whose entries along ``axis=-1`` are non-negative and
    sum to 1. Raises ``ValueError`` on 0-d or empty-last-axis input.
    """
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim < 1 or z.shape[-1] == 0:
        raise ValueError(f"logits must have ndim >= 1 and non-empty last axis, got {z.shape}")
    shifted = z - np.max(z, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=-1, keepdims=True)


def log_softmax(logits):
    """Numerically stable log-softmax along the last axis.

    ``logits`` has at least one dimension and a non-empty last axis. Returns a float64
    array of shape ``logits.shape`` equal to ``logits - logsumexp(logits, axis=-1)``.
    Raises ``ValueError`` on 0-d or empty-last-axis input.
    """
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim < 1 or z.shape[-1] == 0:
        raise ValueError(f"logits must have ndim >= 1 and non-empty last axis, got {z.shape}")
    shifted = z - np.max(z, axis=-1, keepdims=True)
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - lse


def softmax_cross_entropy_forward(logits, targets):
    """Mean cross-entropy loss from unnormalized logits and integer class targets.

    ``logits`` has shape ``(*leading, V)`` with ``logits.ndim >= 1`` and ``V >= 1``.
    ``targets`` is an integer array of shape ``(*leading)`` with at least one element and
    all entries in ``[0, V)``. Returns ``(loss, cache)`` where ``loss`` is a Python
    ``float`` equal to the mean negative log-probability over all positions and ``cache``
    is passed to ``softmax_cross_entropy_backward``. Raises ``ValueError`` on invalid
    shapes, non-integer targets, empty targets, or out-of-range class indices.
    """
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim < 1 or z.shape[-1] == 0:
        raise ValueError(f"logits must have ndim >= 1 and non-empty last axis, got {z.shape}")
    t_raw = np.asarray(targets)
    if not np.issubdtype(t_raw.dtype, np.integer):
        raise ValueError(f"targets must have integer dtype, got {t_raw.dtype}")
    t = t_raw.astype(np.int64, copy=False)
    if t.shape != z.shape[:-1] or t.size == 0:
        raise ValueError(
            f"expected non-empty targets of shape {z.shape[:-1]}, got {t.shape}"
        )
    vocab = z.shape[-1]
    if np.any((t < 0) | (t >= vocab)):
        raise ValueError(f"target indices out of range [0, {vocab})")

    flat_z = z.reshape(-1, vocab)
    flat_t = t.reshape(-1)
    n = flat_t.shape[0]
    log_probs = log_softmax(flat_z)
    loss = float(-np.mean(log_probs[np.arange(n), flat_t]))
    probs = np.exp(log_probs)
    return loss, (probs, flat_t, z.shape)


def softmax_cross_entropy_backward(cache, dloss=1.0):
    """Backward pass for ``softmax_cross_entropy_forward``.

    ``cache`` is returned by ``softmax_cross_entropy_forward`` and ``dloss`` is the
    upstream scalar gradient (default ``1.0``). Returns ``dlogits`` as a float64 array
    with the original ``logits.shape``.
    """
    probs, flat_t, shape = cache
    n = flat_t.shape[0]
    dlogits = probs.copy()
    dlogits[np.arange(n), flat_t] -= 1.0
    dlogits *= float(dloss) / n
    return dlogits.reshape(shape)


# ---- rnn-step-backward ----


def embedding_forward(tokens, E):
    """Row lookup into embedding matrix ``E`` of shape ``(vocab, D)``.

    ``tokens`` is an integer array of any shape ``(...)`` with entries in ``[0, vocab)``.
    Returns ``(out, cache)`` where ``out`` is float64 of shape ``(*tokens.shape, D)`` and
    ``cache`` is passed to ``embedding_backward``. Raises ``ValueError`` on invalid
    shapes, non-integer tokens, or out-of-range token indices.
    """
    E_arr = np.asarray(E, dtype=np.float64)
    if E_arr.ndim != 2:
        raise ValueError(f"E must be 2-D (vocab, D), got {E_arr.shape}")
    t_raw = np.asarray(tokens)
    if not np.issubdtype(t_raw.dtype, np.integer):
        raise ValueError(f"tokens must have integer dtype, got {t_raw.dtype}")
    t = t_raw.astype(np.int64, copy=False)
    vocab = E_arr.shape[0]
    if t.size > 0 and np.any((t < 0) | (t >= vocab)):
        raise ValueError(f"token indices out of range [0, {vocab})")
    out = E_arr[t]
    return out, (t, E_arr.shape)


def embedding_backward(dx, cache):
    """Backward pass for ``embedding_forward``, accumulating repeated token indices.

    ``dx`` has shape ``(*tokens.shape, D)`` and ``cache`` is returned by
    ``embedding_forward``. Returns ``dE`` as a float64 array of shape ``(vocab, D)``.
    Raises ``ValueError`` on shape mismatch.
    """
    tokens, E_shape = cache
    dx_arr = np.asarray(dx, dtype=np.float64)
    expected = (*tokens.shape, E_shape[1])
    if dx_arr.shape != expected:
        raise ValueError(f"expected dx shape {expected}, got {dx_arr.shape}")
    dE = np.zeros(E_shape, dtype=np.float64)
    np.add.at(dE, tokens, dx_arr)
    return dE


def rnn_step_forward(tokens_t, h_prev, E, W, U, b):
    """One step of a tanh RNN with embedding lookup: ``h = tanh(E[tokens_t] @ W + h_prev @ U + b)``.

    ``tokens_t`` is a 1-D integer array of shape ``(B,)``, ``h_prev`` is ``(B, H)``,
    ``E`` is ``(vocab, D)``, ``W`` is ``(D, H)``, ``U`` is ``(H, H)``, and ``b`` is
    ``(H,)``. Returns ``(h_next, cache)`` where ``h_next`` is float64 of shape ``(B, H)``
    and ``cache`` is passed to ``rnn_step_backward``. Raises ``ValueError`` on
    incompatible shapes or out-of-range tokens.
    """
    t_raw = np.asarray(tokens_t)
    if t_raw.ndim != 1:
        raise ValueError(f"tokens_t must be 1-D (B,), got {t_raw.shape}")
    h_arr = np.asarray(h_prev, dtype=np.float64)
    W_arr = np.asarray(W, dtype=np.float64)
    U_arr = np.asarray(U, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    x, emb_cache = embedding_forward(t_raw, E)
    B, D = x.shape
    if h_arr.ndim != 2 or W_arr.ndim != 2 or U_arr.ndim != 2 or b_arr.ndim != 1:
        raise ValueError(
            f"unexpected ndims: h_prev {h_arr.shape}, W {W_arr.shape}, U {U_arr.shape}, b {b_arr.shape}"
        )
    H = h_arr.shape[1]
    if (
        h_arr.shape != (B, H)
        or W_arr.shape != (D, H)
        or U_arr.shape != (H, H)
        or b_arr.shape != (H,)
    ):
        raise ValueError(
            f"incompatible shapes: x {x.shape}, h_prev {h_arr.shape}, "
            f"W {W_arr.shape}, U {U_arr.shape}, b {b_arr.shape}"
        )
    pre = x @ W_arr + h_arr @ U_arr + b_arr
    h_next, act_cache = tanh_forward(pre)
    return h_next, (x, h_arr, W_arr, U_arr, emb_cache, act_cache)


def rnn_step_backward(dh_next, cache):
    """Backward pass for ``rnn_step_forward``.

    ``dh_next`` has shape ``(B, H)`` and ``cache`` is returned by ``rnn_step_forward``.
    Returns ``(dh_prev, dE, dW, dU, db)`` as float64 arrays matching the shapes of
    ``h_prev``, ``E``, ``W``, ``U``, and ``b``.
    """
    x, h_prev, W, U, emb_cache, act_cache = cache
    da = tanh_backward(dh_next, act_cache)
    db = np.sum(da, axis=0)
    dW = x.T @ da
    dU = h_prev.T @ da
    dx = da @ W.T
    dE = embedding_backward(dx, emb_cache)
    dh_prev = da @ U.T
    return dh_prev, dE, dW, dU, db


# ---- bptt ----


def rnn_forward(tokens, h0, params):
    """Unrolled forward pass of the tanh RNN language model over ``T`` steps.

    ``tokens`` is a 2-D integer array of shape ``(B, T)`` with ``B >= 1`` and ``T >= 1``.
    ``h0`` is float64 of shape ``(B, H)``. ``params`` is a dict with keys ``"E"``
    ``(vocab, D)``, ``"W"`` ``(D, H)``, ``"U"`` ``(H, H)``, ``"b"`` ``(H,)``, ``"V"``
    ``(H, vocab)``, and ``"c"`` ``(vocab,)``.

    Returns ``(logits, h_last, cache)`` where ``logits`` is float64 of shape
    ``(B, T, vocab)``, ``h_last`` is float64 of shape ``(B, H)``, and ``cache`` is passed
    to ``rnn_backward``. Raises ``ValueError`` on invalid shapes or empty sequences.
    """
    t_raw = np.asarray(tokens)
    if not np.issubdtype(t_raw.dtype, np.integer):
        raise ValueError(f"tokens must have integer dtype, got {t_raw.dtype}")
    t_arr = t_raw.astype(np.int64, copy=False)
    if t_arr.ndim != 2 or t_arr.shape[0] == 0 or t_arr.shape[1] == 0:
        raise ValueError(f"tokens must be non-empty 2-D (B, T), got {t_arr.shape}")

    E = np.asarray(params["E"], dtype=np.float64)
    W = np.asarray(params["W"], dtype=np.float64)
    U = np.asarray(params["U"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    V = np.asarray(params["V"], dtype=np.float64)
    c = np.asarray(params["c"], dtype=np.float64)

    h = np.asarray(h0, dtype=np.float64)
    T = t_arr.shape[1]
    logits_steps = []
    step_caches = []
    out_caches = []
    for step in range(T):
        h, step_cache = rnn_step_forward(t_arr[:, step], h, E, W, U, b)
        logits_t, out_cache = affine_forward(h, V, c)
        logits_steps.append(logits_t)
        step_caches.append(step_cache)
        out_caches.append(out_cache)

    logits = np.stack(logits_steps, axis=1)
    param_shapes = {k: np.asarray(params[k], dtype=np.float64).shape for k in ("E", "W", "U", "b", "V", "c")}
    cache = (step_caches, out_caches, param_shapes, logits.shape, h.shape)
    return logits, h, cache


def rnn_backward(dlogits, cache, dh_last=None):
    """Backpropagation through time for ``rnn_forward``.

    ``dlogits`` has shape ``(B, T, vocab)``, ``cache`` is returned by ``rnn_forward``,
    and optional ``dh_last`` has shape ``(B, H)`` (defaults to zeros). Returns
    ``(grads, dh0)`` where ``grads`` is a dict with keys ``"E"``, ``"W"``, ``"U"``,
    ``"b"``, ``"V"``, ``"c"`` matching ``params`` shapes, and ``dh0`` is float64 of shape
    ``(B, H)``. Raises ``ValueError`` on shape mismatch.
    """
    step_caches, out_caches, param_shapes, logits_shape, h_shape = cache
    dlogits_arr = np.asarray(dlogits, dtype=np.float64)
    if dlogits_arr.shape != logits_shape:
        raise ValueError(f"expected dlogits shape {logits_shape}, got {dlogits_arr.shape}")
    if dh_last is None:
        dh_next = np.zeros(h_shape, dtype=np.float64)
    else:
        dh_next = np.asarray(dh_last, dtype=np.float64)
        if dh_next.shape != h_shape:
            raise ValueError(f"expected dh_last shape {h_shape}, got {dh_next.shape}")

    grads = {k: np.zeros(shape, dtype=np.float64) for k, shape in param_shapes.items()}
    T = logits_shape[1]
    for step in range(T - 1, -1, -1):
        dh_out, dV_t, dc_t = affine_backward(dlogits_arr[:, step], out_caches[step])
        grads["V"] += dV_t
        grads["c"] += dc_t
        dh_total = dh_out + dh_next
        dh_next, dE_t, dW_t, dU_t, db_t = rnn_step_backward(dh_total, step_caches[step])
        grads["E"] += dE_t
        grads["W"] += dW_t
        grads["U"] += dU_t
        grads["b"] += db_t
    return grads, dh_next


def rnn_loss_and_grads(tokens, targets, h0, params):
    """Mean cross-entropy loss, parameter gradients, and final hidden state of the RNN.

    ``tokens`` and ``targets`` are 2-D integer arrays of shape ``(B, T)``, ``h0`` is
    float64 ``(B, H)``, and ``params`` is the parameter dict of ``rnn_forward``. Returns
    ``(loss, grads, h_last)`` where ``loss`` is a Python ``float``, ``grads`` is a dict
    with the same keys and shapes as ``params``, and ``h_last`` is float64 ``(B, H)``.
    """
    logits, h_last, rnn_cache = rnn_forward(tokens, h0, params)
    loss, loss_cache = softmax_cross_entropy_forward(logits, targets)
    dlogits = softmax_cross_entropy_backward(loss_cache)
    grads, _ = rnn_backward(dlogits, rnn_cache)
    return loss, grads, h_last


# ---- gradient-norms-and-clipping ----


def global_grad_norm(grads):
    """Global L2 norm across all arrays in dict ``grads``.

    Computes ``sqrt(sum_k ||grads[k]||_2^2)`` in float64 without intermediate overflow,
    returning ``0.0`` when ``grads`` is empty or all arrays have zero elements.
    """
    parts = [np.asarray(g, dtype=np.float64).ravel() for g in grads.values()]
    parts = [p for p in parts if p.size > 0]
    if not parts:
        return 0.0
    flat = np.concatenate(parts)
    scale = float(np.max(np.abs(flat)))
    if scale == 0.0 or not np.isfinite(scale):
        return scale
    scaled = flat / scale
    return float(scale * np.sqrt(np.sum(scaled * scaled)))


def clip_grad_norm(grads, max_norm, eps=1e-6):
    """Clip a dict of gradients by their global L2 norm, matching PyTorch's formula.

    Computes ``total_norm = global_grad_norm(grads)`` and scales every gradient by
    ``min(max_norm / (total_norm + eps), 1.0)`` without mutating ``grads``. Returns
    ``(clipped_grads, total_norm)`` where ``clipped_grads`` is a new dict of float64
    arrays and ``total_norm`` is the pre-clipping global L2 norm as a Python ``float``.
    Raises ``ValueError`` if ``max_norm < 0`` or ``eps <= 0``.
    """
    max_norm = float(max_norm)
    if max_norm < 0.0:
        raise ValueError(f"max_norm must be non-negative, got {max_norm}")
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}")
    total_norm = global_grad_norm(grads)
    clip_coef = min(max_norm / (total_norm + eps), 1.0)
    clipped = {k: np.asarray(g, dtype=np.float64) * clip_coef for k, g in grads.items()}
    return clipped, total_norm


def rnn_state_grad_norms(tokens, h0, E, W, U, b, dh_last):
    """L2 norm of the backpropagated hidden-state gradient ``0..T`` steps back.

    Unrolls ``rnn_step_forward`` over ``tokens`` of shape ``(B, T)`` starting from ``h0``
    of shape ``(B, H)``, then runs ``rnn_step_backward`` from step ``T - 1`` down to
    ``0`` starting from ``dh_last`` of shape ``(B, H)`` with zero intermediate output
    gradients. Returns a float64 1-D array ``norms`` of shape ``(T + 1,)`` where
    ``norms[k]`` is ``||dh_{T-k}||_2`` (so ``norms[0] == ||dh_last||_2`` and
    ``norms[T] == ||dh_0||_2``). Raises ``ValueError`` on invalid shapes.
    """
    t_raw = np.asarray(tokens)
    if not np.issubdtype(t_raw.dtype, np.integer):
        raise ValueError(f"tokens must have integer dtype, got {t_raw.dtype}")
    t_arr = t_raw.astype(np.int64, copy=False)
    if t_arr.ndim != 2 or t_arr.shape[0] == 0 or t_arr.shape[1] == 0:
        raise ValueError(f"tokens must be non-empty 2-D (B, T), got {t_arr.shape}")

    h = np.asarray(h0, dtype=np.float64)
    dh = np.asarray(dh_last, dtype=np.float64)
    if dh.shape != h.shape:
        raise ValueError(f"expected dh_last shape {h.shape}, got {dh.shape}")

    T = t_arr.shape[1]
    caches = []
    for step in range(T):
        h, cache = rnn_step_forward(t_arr[:, step], h, E, W, U, b)
        caches.append(cache)

    norms = np.empty(T + 1, dtype=np.float64)
    norms[0] = float(np.linalg.norm(dh))
    for step in range(T - 1, -1, -1):
        dh, _, _, _, _ = rnn_step_backward(dh, caches[step])
        norms[T - step] = float(np.linalg.norm(dh))
    return norms


# ---- rnn-memorize (given) ----


def init_rnn_params(vocab_size, embed_dim, hidden_dim, rng):
    """Initialize RNN language-model parameters in float64 using ``rng``.

    ``rng`` is a ``numpy.random.Generator``. Returns a dict with keys ``"E"``
    ``(vocab_size, embed_dim)``, ``"W"`` ``(embed_dim, hidden_dim)``, ``"U"``
    ``(hidden_dim, hidden_dim)``, ``"b"`` ``(hidden_dim,)``, ``"V"``
    ``(hidden_dim, vocab_size)``, and ``"c"`` ``(vocab_size,)``.
    """
    return {
        "E": rng.normal(0.0, 1.0 / np.sqrt(embed_dim), size=(vocab_size, embed_dim)).astype(
            np.float64
        ),
        "W": rng.normal(0.0, 1.0 / np.sqrt(embed_dim), size=(embed_dim, hidden_dim)).astype(
            np.float64
        ),
        "U": rng.normal(0.0, 1.0 / np.sqrt(hidden_dim), size=(hidden_dim, hidden_dim)).astype(
            np.float64
        ),
        "b": np.zeros(hidden_dim, dtype=np.float64),
        "V": rng.normal(0.0, 1.0 / np.sqrt(hidden_dim), size=(hidden_dim, vocab_size)).astype(
            np.float64
        ),
        "c": np.zeros(vocab_size, dtype=np.float64),
    }


# ---- rnn-memorize ----


class Adam:
    """Adam optimizer matching ``torch.optim.Adam`` (without weight decay or AMSGrad).

    Holds a dict ``params`` of float64 arrays and updates each array in place on
    ``step(grads)``.
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        """Initialize Adam state for ``params``.

        ``params`` is a dict mapping names to float64 arrays. ``lr >= 0``,
        ``0 <= betas[0] < 1``, ``0 <= betas[1] < 1``, and ``eps > 0``; raises
        ``ValueError`` otherwise.
        """
        beta1, beta2 = float(betas[0]), float(betas[1])
        if lr < 0.0:
            raise ValueError(f"lr must be non-negative, got {lr}")
        if not (0.0 <= beta1 < 1.0 and 0.0 <= beta2 < 1.0):
            raise ValueError(f"betas must be in [0, 1), got {betas}")
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}")
        self.params = params
        self.lr = float(lr)
        self.betas = (beta1, beta2)
        self.eps = float(eps)
        self.t = 0
        self.m = {k: np.zeros_like(v, dtype=np.float64) for k, v in params.items()}
        self.v = {k: np.zeros_like(v, dtype=np.float64) for k, v in params.items()}

    def step(self, grads):
        """Apply one bias-corrected Adam update in place to every array in ``self.params``.

        ``grads`` is a dict containing float64 gradients for every key in ``self.params``
        with matching shapes. Raises ``ValueError`` on shape mismatch.
        """
        self.t += 1
        beta1, beta2 = self.betas
        bc1 = 1.0 - beta1**self.t
        bc2 = 1.0 - beta2**self.t
        for name, param in self.params.items():
            g = np.asarray(grads[name], dtype=np.float64)
            if g.shape != param.shape:
                raise ValueError(
                    f"grad shape mismatch for {name!r}: expected {param.shape}, got {g.shape}"
                )
            self.m[name] = beta1 * self.m[name] + (1.0 - beta1) * g
            self.v[name] = beta2 * self.v[name] + (1.0 - beta2) * (g * g)
            m_hat = self.m[name] / bc1
            v_hat = self.v[name] / bc2
            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def train_rnn(
    params,
    tokens,
    targets,
    *,
    steps,
    lr=1e-2,
    max_grad_norm=5.0,
    betas=(0.9, 0.999),
    eps=1e-8,
):
    """Train the RNN language model for ``steps`` Adam updates on ``(tokens, targets)``.

    Copies ``params`` to float64 before training so the caller's arrays are untouched.
    At each step starts from a zero initial hidden state, computes loss and gradients via
    ``rnn_loss_and_grads``, optionally clips gradients with ``clip_grad_norm`` when
    ``max_grad_norm is not None``, and applies one ``Adam`` step.

    Returns ``(trained_params, losses)`` where ``losses`` is a list of ``steps`` Python
    floats recording the pre-update loss at each step. Raises ``ValueError`` if
    ``steps < 0``.
    """
    if steps < 0:
        raise ValueError(f"steps must be non-negative, got {steps}")
    trained = {k: np.array(v, dtype=np.float64, copy=True) for k, v in params.items()}
    t_arr = np.asarray(tokens)
    if t_arr.ndim != 2 or t_arr.shape[0] == 0 or t_arr.shape[1] == 0:
        raise ValueError(f"tokens must be non-empty 2-D (B, T), got {t_arr.shape}")
    B = t_arr.shape[0]
    H = trained["U"].shape[0]
    optimizer = Adam(trained, lr=lr, betas=betas, eps=eps)
    losses = []
    for _ in range(steps):
        h0 = np.zeros((B, H), dtype=np.float64)
        loss, grads, _ = rnn_loss_and_grads(tokens, targets, h0, trained)
        losses.append(loss)
        if max_grad_norm is not None:
            grads, _ = clip_grad_norm(grads, max_grad_norm)
        optimizer.step(grads)
    return trained, losses


def greedy_generate(params, start_token, length, h0=None):
    """Autoregressively generate a token sequence of total length ``length`` by argmax.

    Starts from ``start_token`` (an integer in ``[0, vocab)``) and initial hidden state
    ``h0`` of shape ``(1, H)`` (defaults to zeros). Returns a ``list[int]`` of length
    ``length`` whose first element is ``int(start_token)`` and each subsequent element is
    the argmax token predicted from the previous token and hidden state. Raises
    ``ValueError`` if ``length < 1``, ``start_token`` is out of range, or ``h0`` has the
    wrong shape.
    """
    if length < 1:
        raise ValueError(f"length must be at least 1, got {length}")
    E = np.asarray(params["E"], dtype=np.float64)
    W = np.asarray(params["W"], dtype=np.float64)
    U = np.asarray(params["U"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    V = np.asarray(params["V"], dtype=np.float64)
    c = np.asarray(params["c"], dtype=np.float64)

    vocab = E.shape[0]
    H = U.shape[0]
    tok = int(start_token)
    if tok < 0 or tok >= vocab:
        raise ValueError(f"start_token {tok} out of range [0, {vocab})")

    if h0 is None:
        h = np.zeros((1, H), dtype=np.float64)
    else:
        h = np.asarray(h0, dtype=np.float64)
        if h.shape != (1, H):
            raise ValueError(f"expected h0 shape (1, {H}), got {h.shape}")

    generated = [tok]
    for _ in range(length - 1):
        h, _ = rnn_step_forward(np.array([tok], dtype=np.int64), h, E, W, U, b)
        logits, _ = affine_forward(h, V, c)
        tok = int(np.argmax(logits[0]))
        generated.append(tok)
    return generated


# ---- lstm-step-backward ----


def sigmoid(x):
    """Numerically stable elementwise logistic sigmoid ``1 / (1 + exp(-x))`` in float64."""
    x_arr = np.asarray(x, dtype=np.float64)
    z = np.exp(-np.abs(x_arr))
    return np.where(x_arr >= 0.0, 1.0 / (1.0 + z), z / (1.0 + z))


def lstm_step_forward(x, h_prev, c_prev, W_x, W_h, b):
    """One step of an LSTM cell with PyTorch's ``[i, f, g, o]`` gate ordering.

    ``x`` is ``(B, D)``, ``h_prev`` and ``c_prev`` are ``(B, H)``, ``W_x`` is
    ``(D, 4*H)``, ``W_h`` is ``(H, 4*H)``, and ``b`` is ``(4*H,)``. Computes
    ``gates = x @ W_x + h_prev @ W_h + b``, splits into ``(a_i, a_f, a_g, a_o)``,
    applies ``i, f, o = sigmoid(...)`` and ``g = tanh(...)``, then
    ``c_next = f * c_prev + i * g`` and ``h_next = o * tanh(c_next)``.

    Returns ``(h_next, c_next, cache)`` with float64 outputs of shape ``(B, H)`` and
    opaque ``cache`` for ``lstm_step_backward``. Raises ``ValueError`` on incompatible
    shapes.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    h_arr = np.asarray(h_prev, dtype=np.float64)
    c_arr = np.asarray(c_prev, dtype=np.float64)
    Wx_arr = np.asarray(W_x, dtype=np.float64)
    Wh_arr = np.asarray(W_h, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    if (
        x_arr.ndim != 2
        or h_arr.ndim != 2
        or c_arr.ndim != 2
        or Wx_arr.ndim != 2
        or Wh_arr.ndim != 2
        or b_arr.ndim != 1
    ):
        raise ValueError(
            f"unexpected ndims: x {x_arr.shape}, h_prev {h_arr.shape}, c_prev {c_arr.shape}, "
            f"W_x {Wx_arr.shape}, W_h {Wh_arr.shape}, b {b_arr.shape}"
        )
    B, D = x_arr.shape
    H = h_arr.shape[1]
    if (
        h_arr.shape != (B, H)
        or c_arr.shape != (B, H)
        or Wx_arr.shape != (D, 4 * H)
        or Wh_arr.shape != (H, 4 * H)
        or b_arr.shape != (4 * H,)
    ):
        raise ValueError(
            f"incompatible shapes: x {x_arr.shape}, h_prev {h_arr.shape}, c_prev {c_arr.shape}, "
            f"W_x {Wx_arr.shape}, W_h {Wh_arr.shape}, b {b_arr.shape}"
        )
    gates = x_arr @ Wx_arr + h_arr @ Wh_arr + b_arr
    a_i, a_f, a_g, a_o = np.split(gates, 4, axis=1)
    i = sigmoid(a_i)
    f = sigmoid(a_f)
    g = np.tanh(a_g)
    o = sigmoid(a_o)
    c_next = f * c_arr + i * g
    tanh_c = np.tanh(c_next)
    h_next = o * tanh_c
    cache = (x_arr, h_arr, c_arr, Wx_arr, Wh_arr, i, f, g, o, tanh_c)
    return h_next, c_next, cache


def lstm_step_backward(dh_next, dc_next, cache):
    """Backward pass for ``lstm_step_forward``.

    ``dh_next`` and ``dc_next`` have shape ``(B, H)`` and ``cache`` is returned by
    ``lstm_step_forward``. Returns ``(dx, dh_prev, dc_prev, dW_x, dW_h, db)`` as float64
    arrays matching the shapes of ``x``, ``h_prev``, ``c_prev``, ``W_x``, ``W_h``, and
    ``b``. Raises ``ValueError`` on shape mismatch.
    """
    x, h_prev, c_prev, W_x, W_h, i, f, g, o, tanh_c = cache
    dh_arr = np.asarray(dh_next, dtype=np.float64)
    dc_arr = np.asarray(dc_next, dtype=np.float64)
    if dh_arr.shape != h_prev.shape or dc_arr.shape != c_prev.shape:
        raise ValueError(
            f"expected dh_next and dc_next of shape {h_prev.shape}, "
            f"got {dh_arr.shape} and {dc_arr.shape}"
        )
    do = dh_arr * tanh_c
    dc_total = dc_arr + dh_arr * o * (1.0 - tanh_c * tanh_c)
    dc_prev = dc_total * f
    df = dc_total * c_prev
    di = dc_total * g
    dg = dc_total * i

    da_i = di * i * (1.0 - i)
    da_f = df * f * (1.0 - f)
    da_g = dg * (1.0 - g * g)
    da_o = do * o * (1.0 - o)
    dgates = np.concatenate([da_i, da_f, da_g, da_o], axis=1)

    dx = dgates @ W_x.T
    dh_prev = dgates @ W_h.T
    dW_x = x.T @ dgates
    dW_h = h_prev.T @ dgates
    db = np.sum(dgates, axis=0)
    return dx, dh_prev, dc_prev, dW_x, dW_h, db


def lstm_state_grad_norms(xs, h0, c0, W_x, W_h, b, dh_last, dc_last):
    """L2 norms of backpropagated hidden and cell gradients ``0..T`` steps back.

    Unrolls ``lstm_step_forward`` over ``xs`` of shape ``(B, T, D)`` with ``B >= 1`` and
    ``T >= 1``, starting from ``(h0, c0)`` of shape ``(B, H)``, then runs
    ``lstm_step_backward`` from step ``T - 1`` down to ``0`` starting from
    ``(dh_last, dc_last)``. Returns ``(h_norms, c_norms)``, each a float64 1-D array of
    shape ``(T + 1,)`` recording ``||dh||_2`` and ``||dc||_2`` after ``k = 0..T``
    backward steps (so ``h_norms[0] == ||dh_last||_2``, ``c_norms[0] == ||dc_last||_2``,
    ``h_norms[T] == ||dh_0||_2``, and ``c_norms[T] == ||dc_0||_2``). Raises
    ``ValueError`` on invalid shapes.
    """
    xs_arr = np.asarray(xs, dtype=np.float64)
    if xs_arr.ndim != 3 or xs_arr.shape[0] == 0 or xs_arr.shape[1] == 0:
        raise ValueError(f"xs must be non-empty 3-D (B, T, D), got {xs_arr.shape}")
    h = np.asarray(h0, dtype=np.float64)
    c = np.asarray(c0, dtype=np.float64)
    dh = np.asarray(dh_last, dtype=np.float64)
    dc = np.asarray(dc_last, dtype=np.float64)
    if dh.shape != h.shape or dc.shape != c.shape:
        raise ValueError(
            f"expected dh_last and dc_last of shape {h.shape}, got {dh.shape} and {dc.shape}"
        )

    T = xs_arr.shape[1]
    caches = []
    for step in range(T):
        h, c, cache = lstm_step_forward(xs_arr[:, step], h, c, W_x, W_h, b)
        caches.append(cache)

    h_norms = np.empty(T + 1, dtype=np.float64)
    c_norms = np.empty(T + 1, dtype=np.float64)
    h_norms[0] = float(np.linalg.norm(dh))
    c_norms[0] = float(np.linalg.norm(dc))
    for step in range(T - 1, -1, -1):
        _, dh, dc, _, _, _ = lstm_step_backward(dh, dc, caches[step])
        h_norms[T - step] = float(np.linalg.norm(dh))
        c_norms[T - step] = float(np.linalg.norm(dc))
    return h_norms, c_norms
