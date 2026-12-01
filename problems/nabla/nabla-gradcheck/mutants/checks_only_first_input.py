# BUG: gradcheck stops after checking only the first differentiated input.
# ruff: noqa: F821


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
                                f"gradcheck failed for input {inp_idx} at flat index {pos}"
                            )
                        return False
                break
    return True
