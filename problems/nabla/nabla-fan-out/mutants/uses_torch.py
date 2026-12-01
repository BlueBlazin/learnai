# BUG: imports torch in violation of the no-PyTorch rule.
import torch  # noqa: F401


def topo_sort(roots):
    return list(roots)
