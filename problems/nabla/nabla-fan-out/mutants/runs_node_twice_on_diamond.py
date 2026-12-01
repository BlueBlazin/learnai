# BUG: topo_sort forgets the second visited check on pop, emitting shared diamond nodes twice.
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
            visited.add(node)
            stack.append((node, True))
            for edge in node.next_edges:
                if edge.function is not None and edge.function not in visited:
                    stack.append((edge.function, False))
    post_order.reverse()
    return post_order
