# BUG: Module.named_parameters omits the dotted module name prefix on nested submodules.


class Module:
    def named_parameters(self, prefix="", _seen=None):
        if _seen is None:
            _seen = set()
        for name, param in self._parameters.items():
            if param is not None and param not in _seen:
                _seen.add(param)
                yield name, param
        for mod in self._modules.values():
            if mod is not None:
                yield from mod.named_parameters(prefix="", _seen=_seen)
