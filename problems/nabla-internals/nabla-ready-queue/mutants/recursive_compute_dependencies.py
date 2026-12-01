# BUG: compute_dependencies uses recursion instead of an explicit stack, hitting RecursionError on a 10,000-node chain.


def compute_dependencies(roots, needed=None):
    deps = {}
    visited = set()

    def _visit(node):
        for edge in node.next_edges:
            child = edge.function
            if child is None:
                continue
            if needed is not None and child not in needed:
                continue
            deps[child] = deps.get(child, 0) + 1
            if child not in visited:
                visited.add(child)
                _visit(child)

    for root in roots:
        if root is None:
            continue
        if needed is not None and root not in needed:
            continue
        if root not in visited:
            visited.add(root)
            deps.setdefault(root, 0)
            _visit(root)
    return deps
