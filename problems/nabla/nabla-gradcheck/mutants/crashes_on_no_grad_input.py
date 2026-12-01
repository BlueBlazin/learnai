# BUG: numerical_grad differentiates requires_grad=False inputs instead of returning None for them.
# ruff: noqa: F821


def numerical_grad(func, inputs, eps=1e-6):
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")
    in_tuple = (inputs,) if isinstance(inputs, Tensor) else tuple(inputs)
    results = []
    for idx, inp in enumerate(in_tuple):
        if not isinstance(inp, Tensor):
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

            args_plus = list(in_tuple)
            args_plus[idx] = Tensor(
                dd.tensor(plus_flat, dtype=dd.float64, device=inp.device).reshape(inp.shape),
                requires_grad=False,
            )
            args_minus = list(in_tuple)
            args_minus[idx] = Tensor(
                dd.tensor(minus_flat, dtype=dd.float64, device=inp.device).reshape(inp.shape),
                requires_grad=False,
            )
            f_plus = func(*args_plus)
            f_minus = func(*args_minus)
            if f_plus.numel() != 1 or f_minus.numel() != 1:
                raise ValueError("numerical_grad expects a scalar (1-element) output")
            grad_flat[k] = (f_plus.item() - f_minus.item()) / (2.0 * eps)
        results.append(
            dd.tensor(grad_flat, dtype=dd.float64, device=inp.device).reshape(inp.shape)
        )
    return tuple(results)
