# BUG: tally does not unpack one list.
def tally(*values):
    return Tally(values)
