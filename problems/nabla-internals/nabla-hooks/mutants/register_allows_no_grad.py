# BUG: register_hook does not reject a tensor with requires_grad=False.
# ruff: noqa: F821


class Tensor:
    def register_hook(self, hook):
        edge = _make_edge(self)
        if edge.function is None:
            return HookHandle([], hook)
        hook_list = edge.function._hooks.setdefault(edge.input_nr, [])
        handle = HookHandle(hook_list, hook)
        hook_list.append(handle)
        return handle
