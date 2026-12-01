# BUG: uses EMA momentum buf = mu * buf + (1 - mu) * d_p instead of PyTorch's undampened momentum.
# ruff: noqa: F821


class SGD:
    def step(self):
        with no_grad():
            for p in self.params:
                if p.grad is None:
                    continue
                d_p = p.grad.data
                if self.weight_decay != 0.0:
                    d_p = d_p + p.data * self.weight_decay
                if self.momentum != 0.0:
                    buf = self.buffers.get(p)
                    if buf is None:
                        buf = d_p * (1.0 - self.momentum)
                        self.buffers[p] = buf
                    else:
                        buf.mul_(self.momentum).add_(d_p * (1.0 - self.momentum))
                    d_p = buf
                p.data.sub_(d_p * self.lr)
