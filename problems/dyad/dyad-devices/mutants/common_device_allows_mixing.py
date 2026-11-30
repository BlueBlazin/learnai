# BUG: _common_device returns the first tensor's device without checking that all tensors live on it.


def _common_device(*tensors):
    return tensors[0]._storage.device
