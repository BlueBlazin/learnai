# BUG: Engine.backward still dispatches to Engine._run_topo instead of Engine._run_ready_queue.


class Engine:
    @staticmethod
    def backward(
        roots,
        grad_outputs,
        retain_graph=False,
        create_graph=False,
        inputs=None,
        accumulate_grad=True,
    ):
        return Engine._run_topo(roots, grad_outputs)
