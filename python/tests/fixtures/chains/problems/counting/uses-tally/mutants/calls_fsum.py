# BUG: calls the forbidden math.fsum itself.
import math


def spread(values):
    return max(values) - math.fsum(values) / len(values)
