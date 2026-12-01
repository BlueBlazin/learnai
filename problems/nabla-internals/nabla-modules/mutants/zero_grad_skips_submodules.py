# BUG: Module.zero_grad only clears direct _parameters and misses submodule parameters.


class Module:
    def zero_grad(self):
        for p in self._parameters.values():
            if p is not None:
                p.grad = None
