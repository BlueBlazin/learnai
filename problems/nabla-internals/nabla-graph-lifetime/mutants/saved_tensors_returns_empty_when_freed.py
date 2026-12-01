# BUG: Node.saved_tensors returns () after release_variables() instead of raising RuntimeError.


class Node:
    @property
    def saved_tensors(self):
        if self._freed:
            return ()
        return tuple(t for t, _ in self._saved)
