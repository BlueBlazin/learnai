# BUG: Engine._run_ready_queue only targets leaf _grad_accumulator nodes, failing on non-leaf inputs.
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
            root_edges = [_make_edge(r) for r in roots]
            root_nodes = [e.function for e in root_edges if e.function is not None]

            target_map = None
            needed = None
            captured = {}
            if inputs is not None:
                target_map = {}
                target_nodes = set()
                for idx, inp in enumerate(inputs):
                    node = inp._grad_accumulator if inp.is_leaf else None
                    if node is not None:
                        target_map.setdefault((node, 0), []).append(idx)
                        target_nodes.add(node)
                needed = _needed_nodes(root_nodes, target_nodes)

            deps = compute_dependencies(root_nodes, needed=needed)
            buffers = {}
            for edge, g in zip(root_edges, grad_outputs):
                node = edge.function
                if node is None or g is None:
                    continue
                if needed is not None and node not in needed:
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

                if target_map is not None:
                    for slot_idx, g_slot in enumerate(slots):
                        key = (node, slot_idx)
                        if key in target_map and g_slot is not None:
                            for idx in target_map[key]:
                                captured[idx] = g_slot

                if all(g is None for g in slots):
                    for edge in node.next_edges:
                        child = edge.function
                        if child is None or (needed is not None and child not in needed):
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

                if needed is not None and not any(
                    e.function is not None and e.function in needed for e in node.next_edges
                ):
                    continue

                grads_out = node.apply(*slots)
                if not retain_graph and hasattr(node, "release_variables"):
                    node.release_variables()

                for i, edge in enumerate(node.next_edges):
                    child = edge.function
                    if child is None:
                        continue
                    if needed is not None and child not in needed:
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
                        if child in buffers:
                            ready.push(child)
                        else:
                            buffers[child] = InputBuffer(child.num_inputs)
                            ready.push(child)
        finally:
            _grad_enabled = prev
        return captured if inputs is not None else None
