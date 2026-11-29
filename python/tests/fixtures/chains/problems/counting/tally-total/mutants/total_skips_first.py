# BUG: total leaves out the first value.
import math


class Tally:
    def total(self):
        return math.fsum(self.values[1:])
