# BUG: WebGPUDevice.dtypes includes dd.float64, which WGSL 1.0 does not support.
# ruff: noqa: F821


class WebGPUDevice(dd.Device):
    dtypes = (dd.float32, dd.float64, dd.int64, dd.bool)
