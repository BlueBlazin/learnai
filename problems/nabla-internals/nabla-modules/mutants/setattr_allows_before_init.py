# BUG: Module.__setattr__ silently ignores missing _parameters/_modules instead of raising AttributeError before super().__init__().
# ruff: noqa: F821


class Module:
    def __setattr__(self, name, value):
        params = self.__dict__.get("_parameters")
        mods = self.__dict__.get("_modules")
        if params is not None and mods is not None:
            if isinstance(value, Parameter):
                params[name] = value
                mods.pop(name, None)
            elif isinstance(value, Module):
                mods[name] = value
                params.pop(name, None)
            else:
                if name in params:
                    if value is not None:
                        raise TypeError("Parameter or None expected")
                    params[name] = None
                if name in mods:
                    if value is not None:
                        raise TypeError("Module or None expected")
                    mods[name] = None
        super().__setattr__(name, value)
