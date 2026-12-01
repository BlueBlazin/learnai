## The idea

An analytical backward pass computes vector-Jacobian products via hand-coded derivative rules. Finite differences verify those rules using only the forward pass.

Expanding $f(x + \varepsilon e_k)$ and $f(x - \varepsilon e_k)$ in Taylor series around $x$:

$$
f(x \pm \varepsilon e_k) = f(x) \pm \varepsilon \frac{\partial f}{\partial x_k} + \frac{\varepsilon^2}{2} \frac{\partial^2 f}{\partial x_k^2} \pm \frac{\varepsilon^3}{6} \frac{\partial^3 f}{\partial x_k^3} + O(\varepsilon^4) .
$$

Subtracting the two series cancels both $f(x)$ and the quadratic $\varepsilon^2$ term, leaving

$$
\frac{f(x + \varepsilon e_k) - f(x - \varepsilon e_k)}{2\varepsilon} = \frac{\partial f}{\partial x_k} + O(\varepsilon^2) .
$$

In `dd.float64` ($\varepsilon_{\text{mach}} \approx 2.2 \times 10^{-16}$), choosing $\varepsilon = 10^{-6}$ balances truncation error ($O(\varepsilon^2) \approx 10^{-12}$) against floating-point cancellation ($O(\varepsilon_{\text{mach}} / \varepsilon) \approx 10^{-10}$), giving roughly 10 accurate digits.

For a multi-element output $y$ of $m$ elements, `gradcheck` sweeps the $m$ standard basis vectors $e_0, \dots, e_{m-1}$. Each basis vector isolates one row of the Jacobian $J$: `target.backward(e_j)` computes $e_j^\top J$ analytically, and `numerical_grad` on `y.flat[j]` computes the same row numerically. Running every analytical pass on fresh cloned leaf tensors prevents `.grad` accumulation across passes and leaves caller tensors untouched.

## Reference solution (Python)

```python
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
```

```python
def gradcheck(func, inputs, eps=1e-6, atol=1e-5, rtol=1e-3, raise_exception=True):
    in_tuple = (inputs,) if isinstance(inputs, Tensor) else tuple(inputs)
    probe = func(*[
        Tensor(t.data.clone(), requires_grad=False) if isinstance(t, Tensor) else t
        for t in in_tuple
    ])
    out_list = (probe,) if isinstance(probe, Tensor) else tuple(probe)

    for out_idx, out_sample in enumerate(out_list):
        if not isinstance(out_sample, Tensor) or not out_sample.dtype.is_floating_point:
            continue
        m = out_sample.numel()
        for elem_idx in range(m):
            fresh = [
                Tensor(t.data.clone(), requires_grad=t.requires_grad)
                if isinstance(t, Tensor)
                else t
                for t in in_tuple
            ]
            res = func(*fresh)
            target = res if isinstance(res, Tensor) else res[out_idx]
            if not target.requires_grad:
                analytic = tuple(
                    dd.zeros(t.shape, dtype=dd.float64, device=t.device)
                    if isinstance(t, Tensor) and t.requires_grad
                    else None
                    for t in fresh
                )
            else:
                if m == 1:
                    target.backward()
                else:
                    basis = [0.0] * m
                    basis[elem_idx] = 1.0
                    seed = Tensor(
                        dd.tensor(basis, dtype=dd.float64, device=out_sample.device).reshape(
                            out_sample.shape
                        ),
                        requires_grad=False,
                    )
                    target.backward(seed)
                analytic = tuple(
                    (
                        t.grad.data
                        if t.grad is not None
                        else dd.zeros(t.shape, dtype=dd.float64, device=t.device)
                    )
                    if isinstance(t, Tensor) and t.requires_grad
                    else None
                    for t in fresh
                )

            def _elem_scalar(*args, _oi=out_idx, _ei=elem_idx):
                r = func(*args)
                t = r if isinstance(r, Tensor) else r[_oi]
                return Tensor(
                    dd.tensor(t.data.reshape(-1)[_ei].item(), dtype=dd.float64, device=t.device),
                    requires_grad=False,
                )

            numeric = numerical_grad(_elem_scalar, in_tuple, eps=eps)
            for inp_idx, (a_dd, n_dd) in enumerate(zip(analytic, numeric)):
                if a_dd is None or n_dd is None:
                    continue
                a_vals = a_dd.reshape(-1).tolist()
                n_vals = n_dd.reshape(-1).tolist()
                for pos, (av, nv) in enumerate(zip(a_vals, n_vals)):
                    diff = abs(av - nv)
                    if math.isnan(diff) or diff > atol + rtol * abs(nv):
                        if raise_exception:
                            raise AssertionError(
                                f"gradcheck failed for input {inp_idx} at flat index {pos} "
                                f"(output {out_idx}[{elem_idx}]): analytic={av}, numeric={nv}, "
                                f"diff={diff}"
                            )
                        return False
    return True
```

Notice two subtle safeguards:

- When `target.requires_grad` is `False`, `analytic` is filled with zeros instead of skipping the output. If a broken op accidentally drops `grad_fn` on a non-constant output, `numeric` is non-zero and `gradcheck` catches it.
- Checking `math.isnan(diff)` explicitly is required because in Python `float("nan") > threshold` evaluates to `False`, which would silently accept `NaN` analytical gradients.

## Common mistakes

- **One-sided finite differences** (`one_sided_difference`): computing `(f(x + eps) - f(x)) / eps` leaves an $O(\varepsilon)$ error term that fails on curved functions at `eps = 1e-3`.
- **Missing the factor of 2** (`missing_factor_two`): dividing `(f(x + eps) - f(x - eps))` by `eps` instead of `2 * eps` doubles every numerical gradient.
- **Mutating caller input data in place** (`mutates_input_in_place`): perturbing `inp.data` directly corrupts the caller's tensors (and breaks when the same tensor appears twice in `inputs`).
- **Differentiating `requires_grad=False` inputs** (`crashes_on_no_grad_input`): failing to return `None` for non-grad inputs breaks mixed-input calls and fails when no input requires grad.
- **Checking only the first input** (`checks_only_first_input`): returning early after verifying input `0` lets bugs in later inputs' backward formulas slip through.
- **Forgetting to isolate `.grad` across calls** (`forgets_grad_isolation`): running `backward()` directly on caller tensors mixes pre-existing `.grad` values and accumulates across output basis passes.
- **Ignoring `atol` and `rtol`** (`ignores_tolerance`): hardcoding a loose threshold accepts subtle backward discrepancies that violate the caller's requested tolerance.
- **Accepting float32 inputs** (`accepts_float32`): running finite differences in float32 produces large cancellation noise that makes gradient checks unreliable.
- **Importing a forbidden library** (`uses_torch`): violates the module constraint against NumPy, PyTorch, and other autodiff libraries.

## Complexity

For total differentiated input elements $N$ and total floating-point output elements $M$, `gradcheck` runs $M$ backward passes (one per output element) and $2 N M$ forward evaluations for central differences (or $2 N$ forward evaluations per scalar output element), so runtime is $O(N M)$ forward passes plus $O(M)$ backward passes. That is why `gradcheck` is always run on small test tensors.

## In the wild

PyTorch's gradient checker lives in `torch/autograd/gradcheck.py` (`gradcheck`, `_get_numerical_jacobian`, `_compute_analytical_jacobian_rows`, and `_fast_gradcheck`).

- **The same.** Default `gradcheck` uses the exact same default tolerances (`eps=1e-6, atol=1e-5, rtol=1e-3`, `raise_exception=True`), requires float64 inputs for reliable precision, checks every entry of the Jacobian by sweeping standard basis vectors through reverse-mode VJPs (`_compute_analytical_jacobian_rows`), and compares analytical and numerical entries with `atol + rtol * |numeric|`.
- **Different.** PyTorch's `gradcheck` also supports complex Wirtinger derivatives, forward-mode AD verification (`check_forward_ad=True`), batched `vmap` grad checks, and a `fast_mode=True` path (`_fast_gradcheck`) that checks random directional projections $v^\top J u$ using one backward VJP $v^\top J$ and one directional finite difference $J u$ in $O(1)$ forward/backward calls instead of building the full $M \times N$ Jacobian.
