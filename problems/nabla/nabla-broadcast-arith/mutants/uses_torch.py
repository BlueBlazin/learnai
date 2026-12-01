# BUG: imports torch, violating the forbidden_source rule.
import torch  # noqa: F401
