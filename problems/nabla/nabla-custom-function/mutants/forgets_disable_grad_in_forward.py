# BUG: Function.apply forgets to disable _grad_enabled while running cls.forward, leaking internal graph nodes.
# ruff: noqa: F821


class Function:
    @classmethod
    def apply(cls, *args):
        need_grad = _grad_enabled and any(isinstance(a, Tensor) and a.requires_grad for a in args)
        node = CustomFunctionNode(cls, None, args, num_outputs=1)
        ctx = FunctionContext(node)
        node._ctx = ctx
        raw_out = cls.forward(ctx, *args)
        multi = isinstance(raw_out, tuple)
        outputs = raw_out if multi else (raw_out,)
        node.num_inputs = len(outputs)
        wrapped = []
        for idx, item in enumerate(outputs):
            if isinstance(item, Tensor):
                if need_grad and item.dtype.is_floating_point:
                    wrapped.append(Tensor(item.data, requires_grad=True, grad_fn=node, output_nr=idx))
                else:
                    wrapped.append(Tensor(item.data, requires_grad=False))
            else:
                wrapped.append(item)
        return tuple(wrapped) if multi else wrapped[0]
