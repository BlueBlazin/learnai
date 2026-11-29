# BUG: count is one too many.
class Tally:
    def count(self):
        return len(self.values) + 1
