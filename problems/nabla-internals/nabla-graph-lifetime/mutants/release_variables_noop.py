# BUG: Node.release_variables is a no-op, leaving saved tensors alive so a second backward silently passes.


class Node:
    def release_variables(self):
        pass
