# BUG: Engine._run_topo skips sum_to_size on broadcast shape mismatches and forwards the larger gradient directly.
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
                slots = buffers[edge.function]
                slot = edge.input_nr
                slots[slot] = g if slots[slot] is None else slots[slot] + g
            for node in order:
                slots = buffers[node]
                if all(g is None for g in slots):
                    continue
                grads_out = node.apply(*slots)
                for edge, g_in in zip(node.next_edges, grads_out):
                    if edge.function is None or g_in is None:
                        continue
                    dst_slots = buffers[edge.function]
                    slot = edge.input_nr
                    dst_slots[slot] = g_in if dst_slots[slot] is None else dst_slots[slot] + g_in
        finally:
            _grad_enabled = prev
