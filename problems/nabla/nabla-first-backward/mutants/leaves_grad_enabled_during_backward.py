# BUG: Engine._run_chain leaves _grad_enabled=True during backward, attaching grad_fn to leaf .grad.
# ruff: noqa: F821
class Engine:
    @staticmethod
    def _run_chain(root, grad):
        root_edge = _make_edge(root)
        if root_edge.function is None:
            return
        stack = [(root_edge.function, grad)]
        while stack:
            node, g = stack.pop()
            if g is None:
                continue
            if isinstance(node, AccumulateGrad):
                node.apply(g)
                continue
            grads_in = node.apply(g)
            for edge, g_in in zip(node.next_edges, grads_in):
                if edge.function is not None and g_in is not None:
                    stack.append((edge.function, g_in))
