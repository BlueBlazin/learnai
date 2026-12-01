# BUG: _needed_nodes returns all reachable nodes without pruning branches that cannot reach target_nodes.


def _needed_nodes(roots, target_nodes):
    reachable = set()
    stack = []
    for root in roots:
        if root is not None and root not in reachable:
            reachable.add(root)
            stack.append(root)
    while stack:
        node = stack.pop()
        for edge in node.next_edges:
            child = edge.function
            if child is not None and child not in reachable:
                reachable.add(child)
                stack.append(child)
    return reachable
