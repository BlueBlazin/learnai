# BUG: subtracts the total, not the mean.
import tally


def spread(values):
    return max(values) - tally.tally(values).total()
