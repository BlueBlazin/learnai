# BUG: register_device stores the device in _devices but returns None instead of the device.
# ruff: noqa: F821


def register_device(device):
    _devices[device.name] = device
