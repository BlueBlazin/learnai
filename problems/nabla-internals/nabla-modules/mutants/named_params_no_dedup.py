# BUG: Module.named_parameters yields tied/shared Parameters multiple times without deduplication.


class Module:
    def named_parameters(self, prefix="", _seen=None):
        for name, param in self._parameters.items():
            if param is not None:
                yield (f"{prefix}{name}" if prefix else name), param
        for name, mod in self._modules.items():
            if mod is not None:
                sub = f"{prefix}{name}." if prefix else f"{name}."
                yield from mod.named_parameters(prefix=sub)
