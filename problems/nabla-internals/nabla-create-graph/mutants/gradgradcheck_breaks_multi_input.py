# BUG: gradgradcheck checks `if not diff_inputs:` instead of `len(diff_inputs) != n_diff`, failing on multi-input functions.
# ruff: noqa: F821


def gradgradcheck(func, inputs, eps=1e-6, atol=1e-5, rtol=1e-3, raise_exception=True):
    in_tuple = (inputs,) if isinstance(inputs, Tensor) else tuple(inputs)

    def grad_sum(*args):
        target_args = list(args)
        diff_inputs = [a for a in target_args if isinstance(a, Tensor) and a.requires_grad]
        if not diff_inputs:
            copies = [
                Tensor(a.data.clone(), requires_grad=orig.requires_grad)
                if isinstance(a, Tensor)
                else a
                for a, orig in zip(args, in_tuple)
            ]
            req = [c for c in copies if isinstance(c, Tensor) and c.requires_grad]
            y = func(*copies)
            gs = grad(y, req, create_graph=False)
            return gs if len(gs) > 1 else gs[0]
        y = func(*target_args)
        gs = grad(y, diff_inputs, create_graph=True)
        return gs if len(gs) > 1 else gs[0]

    return gradcheck(
        grad_sum,
        in_tuple,
        eps=eps,
        atol=atol,
        rtol=rtol,
        raise_exception=raise_exception,
    )
