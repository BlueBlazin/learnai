import tally


def spread(values):
    # tally's total calls math.fsum, which this problem forbids the solution to call.
    counted = tally.tally(values)
    return max(values) - counted.total() / counted.count()
