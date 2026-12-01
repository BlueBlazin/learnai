# BUG: Module.to converts p.data but forgets to convert existing p.grad.


class Module:
    def to(self, target):
        for p in self.parameters():
            p.data = p.data.to(target)
        return self
