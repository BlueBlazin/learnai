# BUG: the wider dtype is chosen by item size before category, so int64 beside float32 gives int64.
def _promote(a, b):
    return max(a, b, key=lambda d: (d.itemsize, d.category))
