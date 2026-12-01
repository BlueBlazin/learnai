# BUG: HookHandle.remove() is a no-op and never unregisters the hook.


class HookHandle:
    def __init__(self, hook_list, hook):
        self._hook_list = hook_list
        self.hook = hook

    def remove(self):
        pass
