# BUG: is_reachable returns True when src == dst instead of requiring a non-empty directed path.


class ReachabilityMap:
    def is_reachable(self, src: str, dst: str) -> bool:
        if src == dst:
            return True
        return dst in self._descendants.get(src, frozenset())
