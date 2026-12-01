# BUG: topo_sort uses Python recursion instead of an iterative stack, overflowing on deep graphs.
def topo_sort(roots):
    visited = set()
    post_order = []

    def dfs(node):
        if node is None or node in visited:
            return
        visited.add(node)
        for edge in node.next_edges:
            if edge.function is not None:
                dfs(edge.function)
        post_order.append(node)

    for root in roots:
        dfs(root)
    post_order.reverse()
    return post_order
