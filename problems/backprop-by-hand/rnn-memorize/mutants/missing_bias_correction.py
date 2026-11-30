# BUG: Adam.step omits the 1 - beta**t bias correction terms, using raw m and v.
import numpy as np


class Adam:
    def step(self, grads):
        self.t += 1
        beta1, beta2 = self.betas
        for name, param in self.params.items():
            g = np.asarray(grads[name], dtype=np.float64)
            if g.shape != param.shape:
                raise ValueError(
                    f"grad shape mismatch for {name!r}: expected {param.shape}, got {g.shape}"
                )
            self.m[name] = beta1 * self.m[name] + (1.0 - beta1) * g
            self.v[name] = beta2 * self.v[name] + (1.0 - beta2) * (g * g)
            param -= self.lr * self.m[name] / (np.sqrt(self.v[name]) + self.eps)
