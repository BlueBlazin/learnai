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
    raise NotImplementedError


def rel_error(analytic, numeric, eps=1e-8):
    """Relative error between two arrays of the same shape in the max (L-infinity) norm.

    Computes ``max(|a - n|) / max(max(|a|), max(|n|), eps)`` in float64 across all
    elements, or ``0.0`` when the arrays have zero elements. Raises ``ValueError`` when
    the shapes differ or ``eps <= 0``.
    """
    raise NotImplementedError


def check_grad(f, x, analytic_grad, h=1e-5, tol=1e-6, eps=1e-8):
    """Compare ``analytic_grad`` against ``numeric_grad(f, x, h=h)``.

    Returns ``(passed, error)`` where ``error`` is ``rel_error(analytic_grad, numeric,
    eps=eps)`` and ``passed`` is ``bool(error <= tol)``. Raises ``ValueError`` on
    invalid ``h``, ``eps``, or mismatched shapes.
    """
    raise NotImplementedError
