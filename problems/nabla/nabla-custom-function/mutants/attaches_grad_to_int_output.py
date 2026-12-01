# BUG: Function.apply attaches grad_fn and requires_grad=True even to non-floating (int64/bool) Tensor outputs.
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
        node.num_inputs = len(outputs)
        wrapped = []
        for idx, item in enumerate(outputs):
            if isinstance(item, Tensor):
                if need_grad:
                    wrapped.append(Tensor(item.data, requires_grad=True, grad_fn=node, output_nr=idx))
                else:
                    wrapped.append(Tensor(item.data, requires_grad=False))
            else:
                wrapped.append(item)
        return tuple(wrapped) if multi else wrapped[0]
