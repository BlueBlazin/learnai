# BUG: compute_dependencies re-expands already-visited nodes on a diamond, over-counting incoming edges and stalling backward.


def compute_dependencies(roots, needed=None):
    deps = {}
    stack = []
    for root in roots:
        if root is None:
            continue
        if needed is not None and root not in needed:
            continue
        deps.setdefault(root, 0)
        stack.append(root)
    while stack:
        node = stack.pop()
        for edge in node.next_edges:
            child = edge.function
            if child is None:
                continue
            if needed is not None and child not in needed:
                continue
            deps[child] = deps.get(child, 0) + 1
            stack.append(child)
    return deps
