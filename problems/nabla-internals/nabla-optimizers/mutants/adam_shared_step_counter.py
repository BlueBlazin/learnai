# BUG: shares one global step counter across all parameters instead of tracking a per-parameter step count.
# ruff: noqa: F821


class Adam:
    def step(self):
        beta1, beta2 = self.betas
        self._global_step = getattr(self, "_global_step", 0) + 1
        t = self._global_step
        bc1 = 1.0 - beta1**t
        bc2 = 1.0 - beta2**t
        step_size = self.lr / bc1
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
                st["m"].mul_(beta1).add_(g * (1.0 - beta1))
                st["v"].mul_(beta2).add_((g * g) * (1.0 - beta2))
                denom = (st["v"] / bc2).sqrt() + self.eps
                p.data.sub_((st["m"] / denom) * step_size)
