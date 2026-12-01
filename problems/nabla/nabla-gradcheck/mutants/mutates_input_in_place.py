# BUG: numerical_grad mutates caller input data in place and fails to restore it cleanly.
# ruff: noqa: F821


def numerical_grad(func, inputs, eps=1e-6):
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")
    in_tuple = (inputs,) if isinstance(inputs, Tensor) else tuple(inputs)
    results = []
    for idx, inp in enumerate(in_tuple):
        if not isinstance(inp, Tensor) or not inp.requires_grad:
            results.append(None)
            continue
        if inp.dtype is not dd.float64:
            raise ValueError(f"numerical_grad requires float64 inputs, got {inp.dtype}")
        base_flat = inp.data.clone().reshape(-1).tolist()
        n = len(base_flat)
        grad_flat = [0.0] * n
        for k in range(n):
            plus_flat = list(base_flat)
            plus_flat[k] += eps
            minus_flat = list(base_flat)
            minus_flat[k] -= eps

            inp.data = dd.tensor(plus_flat, dtype=dd.float64, device=inp.device).reshape(inp.shape)
            f_plus = func(*in_tuple)
            inp.data = dd.tensor(minus_flat, dtype=dd.float64, device=inp.device).reshape(inp.shape)
            f_minus = func(*in_tuple)
            if f_plus.numel() != 1 or f_minus.numel() != 1:
                raise ValueError("numerical_grad expects a scalar (1-element) output")
            grad_flat[k] = (f_plus.item() - f_minus.item()) / (2.0 * eps)
        results.append(
            dd.tensor(grad_flat, dtype=dd.float64, device=inp.device).reshape(inp.shape)
        )
    return tuple(results)
