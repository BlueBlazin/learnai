# BUG: Engine._run_ready_queue raises RuntimeError on any node with _freed=True, breaking stateless nodes like AddBackward on a second pass.
# ruff: noqa: F821


class Engine:
    @staticmethod
    def _run_ready_queue(
        roots,
        grad_outputs,
        retain_graph=False,
        create_graph=False,
        inputs=None,
        accumulate_grad=True,
    ):
        global _grad_enabled
        prev = _grad_enabled
        _grad_enabled = bool(create_graph)
        try:
            if inputs is not None:
                raise NotImplementedError  # nabla-grad-function
            root_edges = [_make_edge(r) for r in roots]
            root_nodes = [e.function for e in root_edges if e.function is not None]
            deps = compute_dependencies(root_nodes)
            buffers = {}
            for edge, g in zip(root_edges, grad_outputs):
                node = edge.function
                if node is None or g is None:
                    continue
                if node not in buffers:
                    buffers[node] = InputBuffer(node.num_inputs)
                buffers[node].add(edge.input_nr, g)

            ready = ReadyQueue()
            for node, count in deps.items():
                if count == 0 and node in buffers:
                    ready.push(node)

            while ready:
                node = ready.pop()
                buf = buffers.pop(node, None)
                if buf is None:
                    continue
                slots = list(buf.to_tuple())
                if node._hooks:
                    for slot_idx, handles in node._hooks.items():
                        if handles and slot_idx < len(slots) and slots[slot_idx] is not None:
                            raise NotImplementedError  # nabla-hooks
                if all(g is None for g in slots):
                    for edge in node.next_edges:
                        child = edge.function
                        if child is None:
                            continue
                        deps[child] -= 1
                        if deps[child] == 0:
                            buffers.setdefault(child, InputBuffer(child.num_inputs))
                            ready.push(child)
                    continue
                if isinstance(node, AccumulateGrad):
                    if accumulate_grad:
                        node.apply(slots[0])
                    continue
                if node._freed:
                    raise RuntimeError(
                        "Trying to backward through the graph a second time "
                        "(or directly access saved tensors after they have already been freed)."
                    )
                grads_out = node.apply(*slots)
                if not retain_graph and hasattr(node, "release_variables"):
                    node.release_variables()
                for i, edge in enumerate(node.next_edges):
                    child = edge.function
                    if child is None:
                        continue
                    g_in = grads_out[i] if i < len(grads_out) else None
                    if g_in is not None:
                        if i < len(node.input_metadata):
                            expected = node.input_metadata[i].shape
                            if g_in.shape != expected:
                                g_in = sum_to_size(g_in, expected)
                        if child not in buffers:
                            buffers[child] = InputBuffer(child.num_inputs)
                        buffers[child].add(edge.input_nr, g_in)
                    deps[child] -= 1
                    if deps[child] == 0:
                        if child not in buffers:
                            buffers[child] = InputBuffer(child.num_inputs)
                        ready.push(child)
        finally:
            _grad_enabled = prev
