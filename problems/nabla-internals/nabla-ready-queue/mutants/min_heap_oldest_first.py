# BUG: ReadyQueue pops the lowest sequence_nr (oldest node) first instead of the highest (newest node).
import heapq


class ReadyQueue:
    def push(self, node):
        heapq.heappush(self._heap, (node.sequence_nr, self._tie, node))
        self._tie += 1
