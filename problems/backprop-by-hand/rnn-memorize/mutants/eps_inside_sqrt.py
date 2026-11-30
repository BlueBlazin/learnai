# BUG: Adam.step puts eps inside the square root (sqrt(v_hat + eps)) instead of sqrt(v_hat) + eps.
import numpy as np


class Adam:
    def step(self, grads):
        self.t += 1
        beta1, beta2 = self.betas
        bc1 = 1.0 - beta1**self.t
        bc2 = 1.0 - beta2**self.t
        for name, param in self.params.items():
            g = np.asarray(grads[name], dtype=np.float64)
            if g.shape != param.shape:
                raise ValueError(
                    f"grad shape mismatch for {name!r}: expected {param.shape}, got {g.shape}"
                )
            self.m[name] = beta1 * self.m[name] + (1.0 - beta1) * g
            self.v[name] = beta2 * self.v[name] + (1.0 - beta2) * (g * g)
            m_hat = self.m[name] / bc1
            v_hat = self.v[name] / bc2
            param -= self.lr * m_hat / np.sqrt(v_hat + self.eps)
