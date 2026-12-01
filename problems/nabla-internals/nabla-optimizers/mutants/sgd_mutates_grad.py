# BUG: mutates p.grad.data in place when adding weight decay in SGD.step().
# ruff: noqa: F821


class SGD:
    def step(self):
        with no_grad():
            for p in self.params:
                if p.grad is None:
                    continue
                d_p = p.grad.data
                if self.weight_decay != 0.0:
                    d_p.add_(p.data * self.weight_decay)
                if self.momentum != 0.0:
                    buf = self.buffers.get(p)
                    if buf is None:
                        buf = d_p.clone()
                        self.buffers[p] = buf
                    else:
                        buf.mul_(self.momentum).add_(d_p)
                    d_p = buf
                p.data.sub_(d_p * self.lr)
