"""tally: a tiny library of counted numbers, the fixture chain of the judge's tests."""

import math

# ---- tally-count (given) ----

LIMIT = 1000


class Tally:
    """A list of numbers."""

    # ---- tally-count ----

    def __init__(self, values=()):
        """Keep a copy of ``values``."""
        self.values = list(values)

    def count(self):
        """How many values there are."""
        return len(self.values)

    def summary(self, mean=False):
        """The values as text, with ``mean`` followed by their mean."""
        text = " ".join(map(str, self.values))
        if mean:
            raise NotImplementedError  # tally-mean
        return text

    # ---- tally-total ----

    def total(self):
        """The sum of the values, exactly rounded."""
        return math.fsum(self.values)

    # ---- tally-mean ----

    def mean(self):
        """The mean of the values."""
        raise NotImplementedError


# ---- tally-count ----


def tally(*values):
    """A ``Tally`` of the arguments, or of one list."""
    if len(values) == 1 and isinstance(values[0], (list, tuple)):  # tally-total
        values = values[0]
    return Tally(values)


# ---- tally-mean ----

EMPTY_MEAN = 0.0


# The one place that divides.
def mean(values):
    """The mean of a list; ``EMPTY_MEAN`` for an empty one."""
    raise NotImplementedError
