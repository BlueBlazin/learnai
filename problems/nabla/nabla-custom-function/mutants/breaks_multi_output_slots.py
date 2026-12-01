# BUG: Function.apply hardcodes output_nr=0 and leaves num_inputs=1, breaking multi-output custom Functions.
# ruff: noqa: F821


class Function:
    @classmethod
    def apply(cls, *args):
        global _grad_enabled
        need_grad = _grad_enabled and any(isinstance(a, Tensor) and a.requires_grad for a in args)
        node = CustomFunctionNode(cls, None, args, num_outputs=1)
        ctx = FunctionContext(node)
        node._ctx = ctx
        prev = _grad_enabled
        _grad_enabled = False
        try:
            raw_out = cls.forward(ctx, *args)
        finally:
            _grad_enabled = prev
        multi = isinstance(raw_out, tuple)
        outputs = raw_out if multi else (raw_out,)
        wrapped = []
        for item in outputs:
            if isinstance(item, Tensor):
                if need_grad and item.dtype.is_floating_point:
                    wrapped.append(Tensor(item.data, requires_grad=True, grad_fn=node, output_nr=0))
                else:
                    wrapped.append(Tensor(item.data, requires_grad=False))
            else:
                wrapped.append(item)
        return tuple(wrapped) if multi else wrapped[0]
