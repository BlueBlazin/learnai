# BUG: applies decoupled AdamW weight decay instead of PyTorch Adam's coupled L2 weight decay.
# ruff: noqa: F821


class Adam:
    def step(self):
        beta1, beta2 = self.betas
        with no_grad():
            for p in self.params:
                if p.grad is None:
                    continue
                if self.weight_decay != 0.0:
                    p.data.mul_(1.0 - self.lr * self.weight_decay)
                g = p.grad.data
                st = self.state.get(p)
                if st is None:
                    st = {
                        "step": 0,
                        "m": dd.zeros(p.shape, dtype=p.dtype, device=p.device),
                        "v": dd.zeros(p.shape, dtype=p.dtype, device=p.device),
                    }
                    self.state[p] = st
                st["step"] += 1
                t = st["step"]
                st["m"].mul_(beta1).add_(g * (1.0 - beta1))
                st["v"].mul_(beta2).add_((g * g) * (1.0 - beta2))
                bc1 = 1.0 - beta1**t
                bc2 = 1.0 - beta2**t
                step_size = self.lr / bc1
                denom = (st["v"] / bc2).sqrt() + self.eps
                p.data.sub_((st["m"] / denom) * step_size)
