# BUG: from_fx handles torch.matmul but fails on operator.matmul (the @ operator).
import operator
from typing import Any

import torch

_FX_BINARY_FUNCS: dict[Any, str] = {
    operator.add: "add",
    torch.add: "add",
    operator.sub: "sub",
    torch.sub: "sub",
    operator.mul: "mul",
    torch.mul: "mul",
    operator.truediv: "div",
    torch.div: "div",
    operator.pow: "pow",
    torch.pow: "pow",
    operator.gt: "gt",
    torch.gt: "gt",
    operator.lt: "lt",
    torch.lt: "lt",
    operator.eq: "eq",
    torch.eq: "eq",
    torch.matmul: "matmul",
    torch.bmm: "matmul",
    torch.mm: "matmul",
}
