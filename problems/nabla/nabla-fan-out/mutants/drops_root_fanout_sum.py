# BUG: Engine._run_topo overwrites root buffer slots instead of summing when the same root appears twice.
# ruff: noqa: F821
class Engine:
    @staticmethod
    def _run_topo(roots, grad_outputs):
        global _grad_enabled
        prev = _grad_enabled
        _grad_enabled = False
        try:
            root_edges = [_make_edge(r) for r in roots]
            root_nodes = [e.function for e in root_edges if e.function is not None]
            order = topo_sort(root_nodes)
            buffers = {node: [None] * node.num_inputs for node in order}
            for edge, g in zip(root_edges, grad_outputs):
                if edge.function is None or g is None:
                    continue
                buffers[edge.function][edge.input_nr] = g
            for node in order:
                slots = buffers[node]
                if all(g is None for g in slots):
                    continue
                grads_out = node.apply(*slots)
                for i, (edge, g_in) in enumerate(zip(node.next_edges, grads_out)):
                    if edge.function is None or g_in is None:
                        continue
                    if i < len(node.input_metadata):
                        expected = node.input_metadata[i].shape
                        if g_in.shape != expected:
                            raise NotImplementedError
                    dst_slots = buffers[edge.function]
                    slot = edge.input_nr
                    dst_slots[slot] = g_in if dst_slots[slot] is None else dst_slots[slot] + g_in
        finally:
            _grad_enabled = prev
