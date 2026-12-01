# BUG: Node.release_variables sets _freed=True without clearing self._saved to (), leaking tensor references.


class Node:
    def release_variables(self):
        self._freed = True
