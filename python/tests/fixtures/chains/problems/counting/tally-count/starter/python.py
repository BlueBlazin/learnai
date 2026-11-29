"""tally: a tiny library of counted numbers, the fixture chain of the judge's tests."""

# ---- tally-count (given) ----

LIMIT = 1000


class Tally:
    """A list of numbers."""

    # ---- tally-count ----

    def __init__(self, values=()):
        """Keep a copy of ``values``."""
        raise NotImplementedError

    def count(self):
        """How many values there are."""
        raise NotImplementedError

    def summary(self, mean=False):
        """The values as text, with ``mean`` followed by their mean."""
        raise NotImplementedError


# ---- tally-count ----


def tally(*values):
    """A ``Tally`` of the arguments, or of one list."""
    raise NotImplementedError
