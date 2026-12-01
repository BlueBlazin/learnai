# BUG: Engine.backward stays on _run_chain instead of calling _run_topo.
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
        return Engine._run_chain(roots[0], grad_outputs[0])
