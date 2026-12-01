# BUG: CopyBackward drops src's gradient instead of routing grad to src.
# ruff: noqa: F821


class CopyBackward:
    def apply(self, grad):
        return (
            zeros_like(grad) if self.next_edges[0].function is not None else None,
            None,
        )
