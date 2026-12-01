# BUG: topo_sort returns post_order without reversing, running inputs before consumers.
def topo_sort(roots):
    visited = set()
    post_order = []
    for root in roots:
        if root is None or root in visited:
            continue
        stack = [(root, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                post_order.append(node)
                continue
            if node in visited:
                continue
            visited.add(node)
            stack.append((node, True))
            for edge in node.next_edges:
                if edge.function is not None and edge.function not in visited:
                    stack.append((edge.function, False))
    return post_order
