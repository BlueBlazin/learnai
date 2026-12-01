# BUG: omits bias correction (1 - beta1**t and 1 - beta2**t) in Adam.step().
# ruff: noqa: F821


class Adam:
    def step(self):
        beta1, beta2 = self.betas
        with no_grad():
            for p in self.params:
                if p.grad is None:
                    continue
                g = p.grad.data
                if self.weight_decay != 0.0:
                    g = g + p.data * self.weight_decay
                st = self.state.get(p)
                if st is None:
                    st = {
                        "step": 0,
                        "m": dd.zeros(p.shape, dtype=p.dtype, device=p.device),
                        "v": dd.zeros(p.shape, dtype=p.dtype, device=p.device),
                    }
                    self.state[p] = st
                st["step"] += 1
                st["m"].mul_(beta1).add_(g * (1.0 - beta1))
                st["v"].mul_(beta2).add_((g * g) * (1.0 - beta2))
                denom = st["v"].sqrt() + self.eps
                p.data.sub_((st["m"] / denom) * self.lr)
