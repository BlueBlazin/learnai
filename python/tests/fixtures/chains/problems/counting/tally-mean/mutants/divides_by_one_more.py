# BUG: the mean divides by one more than the count.
import math


def mean(values):
    return math.fsum(values) / (len(values) + 1) if values else EMPTY_MEAN
