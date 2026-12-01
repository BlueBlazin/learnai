# BUG: Node.saved_tensors skips the storage version counter check, allowing stale saved tensors.


class Node:
    @property
    def saved_tensors(self):
        if self._freed:
            raise RuntimeError(
                "Trying to backward through the graph a second time "
                "(or directly access saved tensors after they have already been freed). "
                "Specify retain_graph=True if you need to backward through the graph a second time."
            )
        return tuple(t for t, _ in self._saved)
