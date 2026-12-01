# BUG: Module.__setattr__ allows overwriting a registered Parameter with a plain Tensor instead of raising TypeError.
# ruff: noqa: F821


class Module:
    def __setattr__(self, name, value):
        params = self.__dict__.get("_parameters")
        mods = self.__dict__.get("_modules")
        if isinstance(value, Parameter):
            if params is None:
                raise AttributeError("cannot assign parameters before Module.__init__() call")
            params[name] = value
            mods.pop(name, None)
        elif isinstance(value, Module):
            if mods is None:
                raise AttributeError("cannot assign module before Module.__init__() call")
            mods[name] = value
            params.pop(name, None)
        else:
            if params is not None:
                params.pop(name, None)
            if mods is not None:
                mods.pop(name, None)
        super().__setattr__(name, value)
