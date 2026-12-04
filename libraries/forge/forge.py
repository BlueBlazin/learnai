"""forge: a standalone mini-ML-compiler library.

Compiles PyTorch (torch.fx) modules and typed SSA graphs through shape
inference, optimization passes, view folding, symbolic shape guards,
min-cut partitioning, cycle-free fusion, static arena memory planning,
budgeted rematerialization, affine index lowering, and WGSL WebGPU
compute shader codegen.
"""

from __future__ import annotations

import ast
import math
import operator
import re
import struct
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import wgpu
from torch import nn

# ---- Lesson 10: forge-ssa-ir ------------------------------------------------

DTYPE_SIZES: dict[str, int] = {
    "float32": 4,
    "int64": 8,
    "bool": 1,
}

DTYPE_TO_NP: dict[str, Any] = {
    "float32": np.float32,
    "int64": np.int64,
    "bool": np.bool_,
}

UNARY_OPS: frozenset[str] = frozenset(
    {"neg", "exp", "log", "sqrt", "rsqrt", "silu", "relu", "tanh"}
)
BINARY_OPS: frozenset[str] = frozenset(
    {"add", "sub", "mul", "div", "pow", "gt", "lt", "eq"}
)
TERNARY_OPS: frozenset[str] = frozenset({"where"})
REDUCE_OPS: frozenset[str] = frozenset({"sum", "amax"})
VIEW_OPS: frozenset[str] = frozenset({"reshape", "permute", "slice", "expand"})
ELEMENTWISE_OPS: frozenset[str] = UNARY_OPS | BINARY_OPS | TERNARY_OPS
ALL_OPS: frozenset[str] = (
    ELEMENTWISE_OPS
    | REDUCE_OPS
    | VIEW_OPS
    | frozenset({"input", "const", "matmul", "contiguous"})
)


class GraphError(ValueError):
    """Raised when an SSA graph is structurally invalid."""


def contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    """Return C-order contiguous strides for ``shape``."""
    if not shape:
        return ()
    strides = [1] * len(shape)
    running = 1
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = running
        running *= shape[i]
    return tuple(strides)


@dataclass(frozen=True)
class TensorType:
    """Static shape, strides, and dtype of a tensor value in the IR."""

    shape: tuple[int, ...]
    strides: tuple[int, ...]
    dtype: str = "float32"

    @classmethod
    def contiguous(cls, shape: tuple[int, ...], dtype: str = "float32") -> TensorType:
        """Create a contiguous ``TensorType`` with the given shape and dtype."""
        shape_t = tuple(int(d) for d in shape)
        return cls(shape=shape_t, strides=contiguous_strides(shape_t), dtype=dtype)

    @property
    def numel(self) -> int:
        """Total number of elements."""
        return math.prod(self.shape) if self.shape else 1

    @property
    def nbytes(self) -> int:
        """Total byte size assuming contiguous storage of ``numel`` elements."""
        return self.numel * DTYPE_SIZES[self.dtype]

    @property
    def is_contiguous(self) -> bool:
        """Whether the strides describe a row-major contiguous layout."""
        if self.numel == 0:
            return True
        expected = 1
        for size, stride in zip(reversed(self.shape), reversed(self.strides)):
            if size == 1:
                continue
            if stride != expected:
                return False
            expected *= size
        return True


@dataclass
class Node:
    """A single SSA value definition inside a ``Graph``."""

    name: str
    op: str
    inputs: tuple[str, ...] = ()
    attrs: dict[str, Any] = field(default_factory=dict)
    type: TensorType | None = None


class Graph:
    """Typed Static Single Assignment (SSA) computation graph."""

    def __init__(self) -> None:
        self.nodes: dict[str, Node] = {}
        self.inputs: list[str] = []
        self.outputs: list[str] = []

    def node(self, name: str) -> Node:
        """Return the ``Node`` named ``name`` or raise ``GraphError``."""
        if name not in self.nodes:
            raise GraphError(f"unknown node {name!r}")
        return self.nodes[name]

    def __contains__(self, name: str) -> bool:
        return name in self.nodes

    def __len__(self) -> int:
        return len(self.nodes)

    def clone(self) -> Graph:
        """Return a deep copy of this graph's structure and node attributes."""
        out = Graph()
        for name, n in self.nodes.items():
            attrs_copy: dict[str, Any] = {}
            for k, v in n.attrs.items():
                attrs_copy[k] = v.copy() if isinstance(v, np.ndarray) else v
            out.nodes[name] = Node(
                name=n.name,
                op=n.op,
                inputs=tuple(n.inputs),
                attrs=attrs_copy,
                type=n.type,
            )
        out.inputs = list(self.inputs)
        out.outputs = list(self.outputs)
        return out

    def add_input(
        self,
        name: str,
        shape: tuple[int, ...] | None = None,
        dtype: str = "float32",
        *,
        is_weight: bool = False,
    ) -> Node:
        """Add an input placeholder node to the graph.

        Args:
            name: Unique SSA node name.
            shape: Optional concrete shape tuple for the input tensor.
            dtype: Element dtype name (``"float32"``, ``"int64"``, or ``"bool"``).
            is_weight: Whether this input holds an immutable model weight or buffer.

        Returns:
            The newly created ``Node``.

        Raises:
            GraphError: If ``name`` already exists in the graph or ``dtype`` is unknown.
        """
        if name in self.nodes:
            raise GraphError(f"duplicate node name {name!r}")
        if dtype not in DTYPE_SIZES:
            raise GraphError(f"unknown dtype {dtype!r}")
        ttype = TensorType.contiguous(shape, dtype) if shape is not None else None
        node = Node(name=name, op="input", inputs=(), attrs={"is_weight": is_weight}, type=ttype)
        self.nodes[name] = node
        self.inputs.append(name)
        return node

    def add_const(
        self,
        name: str,
        value: Any,
        dtype: str | None = None,
    ) -> Node:
        """Add a constant tensor or scalar node to the graph.

        Args:
            name: Unique SSA node name.
            value: Python scalar, nested list, or NumPy array.
            dtype: Optional explicit IR dtype; inferred from ``value`` if omitted.

        Returns:
            The newly created ``Node`` with ``attrs["value"]`` as a NumPy array.

        Raises:
            GraphError: If ``name`` already exists or ``dtype`` is unsupported.
        """
        if name in self.nodes:
            raise GraphError(f"duplicate node name {name!r}")
        if dtype is None:
            if isinstance(value, (bool, np.bool_)):
                dtype = "bool"
            elif isinstance(value, (int, np.integer)):
                dtype = "int64"
            elif isinstance(value, np.ndarray):
                if value.dtype == np.bool_:
                    dtype = "bool"
                elif np.issubdtype(value.dtype, np.integer):
                    dtype = "int64"
                else:
                    dtype = "float32"
            else:
                dtype = "float32"
        if dtype not in DTYPE_TO_NP:
            raise GraphError(f"unknown dtype {dtype!r}")
        arr = np.ascontiguousarray(np.asarray(value, dtype=DTYPE_TO_NP[dtype]))
        ttype = TensorType.contiguous(arr.shape, dtype)
        node = Node(name=name, op="const", inputs=(), attrs={"value": arr}, type=ttype)
        self.nodes[name] = node
        return node

    def add_node(
        self,
        name: str,
        op: str,
        inputs: tuple[str, ...] | list[str] = (),
        attrs: dict[str, Any] | None = None,
        type: TensorType | None = None,
    ) -> Node:
        """Add an operation node to the graph.

        Args:
            name: Unique SSA node name.
            op: Operation name from ``ALL_OPS``.
            inputs: Ordered tuple or list of producer node names.
            attrs: Optional dictionary of operation attributes.
            type: Optional ``TensorType`` annotation.

        Returns:
            The newly created ``Node``.

        Raises:
            GraphError: If ``name`` already exists or ``op`` is not in ``ALL_OPS``.
        """
        if name in self.nodes:
            raise GraphError(f"duplicate node name {name!r}")
        if op not in ALL_OPS:
            raise GraphError(f"unknown op {op!r}")
        node = Node(
            name=name,
            op=op,
            inputs=tuple(inputs),
            attrs=dict(attrs) if attrs is not None else {},
            type=type,
        )
        self.nodes[name] = node
        return node

    def set_outputs(self, names: list[str] | tuple[str, ...]) -> None:
        """Set the ordered list of graph output node names.

        Args:
            names: Sequence of existing node names in the graph.

        Raises:
            GraphError: If any name does not exist in the graph.
        """
        out = list(names)
        for name in out:
            if name not in self.nodes:
                raise GraphError(f"unknown output node {name!r}")
        self.outputs = out

    def users(self, name: str) -> list[str]:
        """Return the names of all nodes that consume ``name`` as an input.

        Args:
            name: Existing node name in the graph.

        Returns:
            List of consumer node names in graph insertion order (no duplicates).

        Raises:
            GraphError: If ``name`` is not in the graph.
        """
        if name not in self.nodes:
            raise GraphError(f"unknown node {name!r}")
        return [n.name for n in self.nodes.values() if name in n.inputs]

    def topo_sort(self) -> list[str]:
        """Return all node names in a valid deterministic topological order.

        Returns:
            List of every node name in ``self.nodes`` such that each producer
            precedes all of its consumers.

        Raises:
            GraphError: If any node references an unknown input or the graph
                contains a cycle.
        """
        indegree: dict[str, int] = {name: 0 for name in self.nodes}
        consumers: dict[str, list[str]] = {name: [] for name in self.nodes}
        for name, node in self.nodes.items():
            seen: set[str] = set()
            for inp in node.inputs:
                if inp not in self.nodes:
                    raise GraphError(f"node {name!r} references unknown input {inp!r}")
                if inp not in seen:
                    seen.add(inp)
                    indegree[name] += 1
                    consumers[inp].append(name)
        queue: deque[str] = deque(name for name, deg in indegree.items() if deg == 0)
        order: list[str] = []
        while queue:
            cur = queue.popleft()
            order.append(cur)
            for nxt in consumers[cur]:
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    queue.append(nxt)
        if len(order) != len(self.nodes):
            raise GraphError("graph contains a cycle")
        return order

    def validate(self) -> None:
        """Validate graph structure, ops, references, outputs, and acyclicity.

        Raises:
            GraphError: If any op is unknown, any input or output reference is
                missing, or the graph contains a cycle.
        """
        for name, node in self.nodes.items():
            if node.name != name:
                raise GraphError(f"node key {name!r} does not match node.name {node.name!r}")
            if node.op not in ALL_OPS:
                raise GraphError(f"node {name!r} has unknown op {node.op!r}")
        for out in self.outputs:
            if out not in self.nodes:
                raise GraphError(f"unknown output node {out!r}")
        self.topo_sort()


def eval_graph(graph: Graph, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
    """Execute ``graph`` with the NumPy reference interpreter.

    Args:
        graph: Validated SSA graph to execute.
        inputs: Mapping from input node name to NumPy array.

    Returns:
        List of NumPy arrays corresponding to ``graph.outputs`` in order.

    Raises:
        GraphError: If the graph is invalid or a required input is missing.
    """
    graph.validate()
    order = graph.topo_sort()
    env: dict[str, np.ndarray] = {}
    dtype_order = {np.dtype(np.bool_): 0, np.dtype(np.int64): 1, np.dtype(np.float32): 2}

    def _promote_pair(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ra = dtype_order.get(a.dtype, 2)
        rb = dtype_order.get(b.dtype, 2)
        target = [np.bool_, np.int64, np.float32][max(ra, rb)]
        return a.astype(target, copy=False), b.astype(target, copy=False)

    for name in order:
        node = graph.nodes[name]
        op = node.op
        if op == "input":
            if name not in inputs:
                raise GraphError(f"missing runtime input {name!r}")
            arr = np.asarray(inputs[name])
            if node.type is not None:
                arr = arr.astype(DTYPE_TO_NP[node.type.dtype], copy=False)
            env[name] = arr
        elif op == "const":
            env[name] = np.asarray(node.attrs["value"])
        elif op in UNARY_OPS:
            x = env[node.inputs[0]]
            if op == "neg":
                env[name] = -x
            elif op == "exp":
                env[name] = np.exp(x.astype(np.float32))
            elif op == "log":
                env[name] = np.log(x.astype(np.float32))
            elif op == "sqrt":
                env[name] = np.sqrt(x.astype(np.float32))
            elif op == "rsqrt":
                env[name] = (np.float32(1.0) / np.sqrt(x.astype(np.float32))).astype(np.float32)
            elif op == "silu":
                xf = x.astype(np.float32)
                env[name] = (xf / (np.float32(1.0) + np.exp(-xf))).astype(np.float32)
            elif op == "relu":
                env[name] = np.maximum(x, np.zeros((), dtype=x.dtype))
            elif op == "tanh":
                env[name] = np.tanh(x.astype(np.float32))
        elif op in BINARY_OPS:
            a, b = env[node.inputs[0]], env[node.inputs[1]]
            if op == "div":
                env[name] = (a.astype(np.float32) / b.astype(np.float32)).astype(np.float32)
            elif op == "pow":
                ap, bp = _promote_pair(a, b)
                if ap.dtype == np.float32:
                    env[name] = np.power(ap, bp).astype(np.float32)
                else:
                    env[name] = np.power(ap, bp)
            elif op in ("gt", "lt", "eq"):
                ap, bp = _promote_pair(a, b)
                if op == "gt":
                    env[name] = np.greater(ap, bp)
                elif op == "lt":
                    env[name] = np.less(ap, bp)
                else:
                    env[name] = np.equal(ap, bp)
            else:
                ap, bp = _promote_pair(a, b)
                if op == "add":
                    env[name] = ap + bp
                elif op == "sub":
                    env[name] = ap - bp
                elif op == "mul":
                    env[name] = ap * bp
        elif op == "where":
            cond = env[node.inputs[0]].astype(np.bool_)
            ap, bp = _promote_pair(env[node.inputs[1]], env[node.inputs[2]])
            env[name] = np.where(cond, ap, bp)
        elif op in REDUCE_OPS:
            x = env[node.inputs[0]]
            dim = node.attrs.get("dim", None)
            keepdim = bool(node.attrs.get("keepdim", False))
            if op == "sum":
                out_dtype = np.float32 if x.dtype == np.float32 else np.int64
                env[name] = np.sum(x, axis=dim, keepdims=keepdim, dtype=out_dtype)
            else:
                env[name] = np.max(x, axis=dim, keepdims=keepdim)
        elif op == "matmul":
            a = env[node.inputs[0]].astype(np.float32)
            b = env[node.inputs[1]].astype(np.float32)
            env[name] = np.matmul(a, b).astype(np.float32)
        elif op == "reshape":
            env[name] = env[node.inputs[0]].reshape(node.attrs["shape"])
        elif op == "permute":
            env[name] = np.transpose(env[node.inputs[0]], node.attrs["dims"])
        elif op == "slice":
            x = env[node.inputs[0]]
            slices = tuple(
                slice(s, e, st)
                for s, e, st in zip(
                    node.attrs["starts"], node.attrs["stops"], node.attrs["steps"]
                )
            )
            env[name] = x[slices]
        elif op == "expand":
            x = env[node.inputs[0]]
            raw = list(node.attrs["shape"])
            pad = len(raw) - x.ndim
            resolved = [
                x.shape[i - pad] if d == -1 else d for i, d in enumerate(raw)
            ]
            env[name] = np.broadcast_to(x, tuple(resolved))
        elif op == "contiguous":
            env[name] = np.ascontiguousarray(env[node.inputs[0]])
        else:
            raise GraphError(f"unsupported op {op!r}")
    return [np.asarray(env[out]) for out in graph.outputs]


# ---- Lesson 20: forge-fx-lower ----------------------------------------------

_FX_UNARY_FUNCS: dict[Any, str] = {
    operator.neg: "neg",
    torch.neg: "neg",
    torch.exp: "exp",
    torch.log: "log",
    torch.sqrt: "sqrt",
    torch.rsqrt: "rsqrt",
    torch.relu: "relu",
    F.relu: "relu",
    torch.tanh: "tanh",
    F.tanh: "tanh",
    F.silu: "silu",
}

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
    operator.matmul: "matmul",
    torch.matmul: "matmul",
    torch.bmm: "matmul",
    torch.mm: "matmul",
}


def _torch_dtype_to_str(dtype: torch.dtype) -> str:
    """Convert a PyTorch dtype to its forge IR dtype string."""
    if dtype == torch.bool:
        return "bool"
    if dtype in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8):
        return "int64"
    return "float32"


def _lower_fx_linear(
    graph: Graph,
    weights: dict[str, np.ndarray],
    name: str,
    x_name: str,
    module: nn.Linear,
    target: str,
) -> tuple[str, tuple[int, ...]]:
    """Lower an ``nn.Linear`` leaf module into weight inputs, permute, matmul, and bias add.

    Args:
        graph: Destination SSA graph.
        weights: Dictionary populated with contiguous NumPy weight arrays.
        name: Base SSA name for the lowered output.
        x_name: SSA node name of the activation input.
        module: The ``nn.Linear`` module instance.
        target: Dotted FX module path used to derive unique weight names.

    Returns:
        Tuple ``(output_node_name, output_shape)`` where ``output_shape`` is the
        concrete shape of the linear layer output.
    """
    w_name = f"{target}.weight"
    w_arr = np.ascontiguousarray(module.weight.detach().cpu().numpy().astype(np.float32))
    if w_name not in graph:
        graph.add_input(w_name, shape=w_arr.shape, dtype="float32", is_weight=True)
        weights[w_name] = w_arr
    wt_name = f"{name}_wt"
    graph.add_node(wt_name, "permute", (w_name,), {"dims": (1, 0)})
    x_node = graph.node(x_name)
    in_shape = x_node.type.shape if x_node.type is not None else ()
    out_features = w_arr.shape[0]
    out_shape = (*in_shape[:-1], out_features) if in_shape else (out_features,)
    mm_name = f"{name}_mm" if module.bias is not None else name
    graph.add_node(
        mm_name, "matmul", (x_name, wt_name), {}, TensorType.contiguous(out_shape, "float32")
    )
    if module.bias is None:
        return mm_name, out_shape
    b_name = f"{target}.bias"
    b_arr = np.ascontiguousarray(module.bias.detach().cpu().numpy().astype(np.float32))
    if b_name not in graph:
        graph.add_input(b_name, shape=b_arr.shape, dtype="float32", is_weight=True)
        weights[b_name] = b_arr
    graph.add_node(
        name, "add", (mm_name, b_name), {}, TensorType.contiguous(out_shape, "float32")
    )
    return name, out_shape


def _lower_fx_softmax(
    graph: Graph,
    name: str,
    x_name: str,
    x_shape: tuple[int, ...],
    dim: int,
) -> tuple[str, tuple[int, ...]]:
    """Decompose softmax along ``dim`` into ``amax``, ``sub``, ``exp``, ``sum``, and ``div``.

    Args:
        graph: Destination SSA graph.
        name: SSA name for the final softmax output node.
        x_name: SSA node name of the input tensor.
        x_shape: Concrete shape of the input tensor.
        dim: Axis along which to compute softmax (negative indices allowed).

    Returns:
        Tuple ``(output_node_name, output_shape)``.
    """
    ndim = len(x_shape)
    norm_dim = dim if dim >= 0 else ndim + dim
    red_shape = tuple(1 if i == norm_dim else d for i, d in enumerate(x_shape))
    max_name = f"{name}_max"
    sub_name = f"{name}_sub"
    exp_name = f"{name}_exp"
    sum_name = f"{name}_sum"
    graph.add_node(
        max_name,
        "amax",
        (x_name,),
        {"dim": norm_dim, "keepdim": True},
        TensorType.contiguous(red_shape, "float32"),
    )
    graph.add_node(
        sub_name, "sub", (x_name, max_name), {}, TensorType.contiguous(x_shape, "float32")
    )
    graph.add_node(
        exp_name, "exp", (sub_name,), {}, TensorType.contiguous(x_shape, "float32")
    )
    graph.add_node(
        sum_name,
        "sum",
        (exp_name,),
        {"dim": norm_dim, "keepdim": True},
        TensorType.contiguous(red_shape, "float32"),
    )
    graph.add_node(
        name, "div", (exp_name, sum_name), {}, TensorType.contiguous(x_shape, "float32")
    )
    return name, x_shape


def _lower_fx_getitem(
    graph: Graph,
    name: str,
    src_name: str,
    src_shape: tuple[int, ...],
    src_dtype: str,
    index: Any,
) -> tuple[str, tuple[int, ...]]:
    """Lower tensor ``operator.getitem`` slicing and ``None`` unsqueeze to IR ops.

    Args:
        graph: Destination SSA graph.
        name: SSA name for the output node.
        src_name: SSA node name of the indexed tensor.
        src_shape: Concrete shape of the source tensor.
        src_dtype: Dtype string of the source tensor.
        index: Slice, int, ``None``, or tuple of those passed to ``getitem``.

    Returns:
        Tuple ``(output_node_name, output_shape)``.
    """
    idx_tuple = index if isinstance(index, tuple) else (index,)
    # Expand Ellipsis if present
    non_none = sum(1 for item in idx_tuple if item is not None and item is not Ellipsis)
    expanded: list[Any] = []
    for item in idx_tuple:
        if item is Ellipsis:
            expanded.extend([slice(None)] * (len(src_shape) - non_none))
        else:
            expanded.append(item)
    while sum(1 for item in expanded if item is not None) < len(src_shape):
        expanded.append(slice(None))

    starts: list[int] = []
    stops: list[int] = []
    steps: list[int] = []
    sliced_shape: list[int] = []
    final_shape: list[int] = []
    need_slice = False
    need_reshape = False
    src_axis = 0

    for item in expanded:
        if item is None:
            final_shape.append(1)
            need_reshape = True
        elif isinstance(item, int):
            dim_size = src_shape[src_axis]
            pos = item if item >= 0 else dim_size + item
            starts.append(pos)
            stops.append(pos + 1)
            steps.append(1)
            sliced_shape.append(1)
            need_slice = True
            need_reshape = True
            src_axis += 1
        elif isinstance(item, slice):
            dim_size = src_shape[src_axis]
            st, sp, step = item.indices(dim_size)
            starts.append(st)
            stops.append(sp)
            steps.append(step)
            length = max(0, (sp - st + step - 1) // step)
            sliced_shape.append(length)
            final_shape.append(length)
            if st != 0 or sp != dim_size or step != 1:
                need_slice = True
            src_axis += 1
        else:
            raise GraphError(f"unsupported getitem index {item!r}")

    cur = src_name
    if need_slice:
        sl_name = f"{name}_slice" if need_reshape else name
        graph.add_node(
            sl_name,
            "slice",
            (cur,),
            {"starts": tuple(starts), "stops": tuple(stops), "steps": tuple(steps)},
            TensorType.contiguous(tuple(sliced_shape), src_dtype),
        )
        cur = sl_name
    if need_reshape:
        graph.add_node(
            name,
            "reshape",
            (cur,),
            {"shape": tuple(final_shape)},
            TensorType.contiguous(tuple(final_shape), src_dtype),
        )
        cur = name
    if not need_slice and not need_reshape:
        graph.add_node(
            name,
            "reshape",
            (cur,),
            {"shape": tuple(final_shape)},
            TensorType.contiguous(tuple(final_shape), src_dtype),
        )
        cur = name
    return cur, tuple(final_shape)


def from_fx(
    module: nn.Module,
    example_inputs: torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor],
) -> tuple[Graph, dict[str, np.ndarray]]:
    """Trace a PyTorch ``nn.Module`` with ``torch.fx`` and lower it to a forge ``Graph``.

    Args:
        module: Traceable PyTorch ``nn.Module``.
        example_inputs: Single example ``torch.Tensor`` or sequence matching
            ``module.forward`` positional arguments.

    Returns:
        Tuple ``(graph, weights)`` where ``graph`` is the lowered SSA graph
        (with parameter/buffer inputs flagged ``is_weight=True``) and
        ``weights`` maps each weight input name to a contiguous NumPy array.

    Raises:
        GraphError: If an unsupported FX opcode, function, method, or module
            is encountered.
    """
    if isinstance(example_inputs, torch.Tensor):
        examples = (example_inputs,)
    else:
        examples = tuple(example_inputs)

    traced = torch.fx.symbolic_trace(module)
    graph = Graph()
    weights: dict[str, np.ndarray] = {}
    node_map: dict[str, str] = {}
    shapes: dict[str, tuple[int, ...]] = {}
    dtypes: dict[str, str] = {}
    # Maps FX node name -> concrete tuple/int for getattr(..., 'shape') & getitem unpacking
    shape_tuples: dict[str, tuple[int, ...]] = {}
    shape_refs: dict[str, tuple[tuple[str, int] | int, ...]] = {}
    dim_values: dict[str, int] = {}
    dim_refs: dict[str, tuple[str, int] | int] = {}
    const_counter = 0
    placeholder_idx = 0

    def _next_const(val: Any, dtype: str | None = None) -> str:
        nonlocal const_counter
        cname = f"_c{const_counter}"
        const_counter += 1
        cnode = graph.add_const(cname, val, dtype=dtype)
        shapes[cname] = cnode.type.shape if cnode.type is not None else ()
        dtypes[cname] = cnode.type.dtype if cnode.type is not None else "float32"
        return cname

    def _as_node(arg: Any) -> str:
        if isinstance(arg, torch.fx.Node):
            if arg.name in dim_values:
                return _next_const(dim_values[arg.name], dtype="int64")
            return node_map[arg.name]
        return _next_const(arg)

    def _resolve_dim(arg: Any) -> tuple[int, tuple[str, int] | int]:
        if isinstance(arg, torch.fx.Node):
            return dim_values[arg.name], dim_refs[arg.name]
        return int(arg), int(arg)

    def _broadcast_shape(sa: tuple[int, ...], sb: tuple[int, ...]) -> tuple[int, ...]:
        na, nb = len(sa), len(sb)
        n = max(na, nb)
        pa = (1,) * (n - na) + sa
        pb = (1,) * (n - nb) + sb
        return tuple(max(a, b) for a, b in zip(pa, pb))

    def _broadcast_refs(
        ra: tuple[tuple[str, int] | int, ...],
        sa: tuple[int, ...],
        rb: tuple[tuple[str, int] | int, ...],
        sb: tuple[int, ...],
    ) -> tuple[tuple[str, int] | int, ...]:
        n = max(len(sa), len(sb))
        pa = (1,) * (n - len(sa)) + sa
        pb = (1,) * (n - len(sb)) + sb
        pra: tuple[tuple[str, int] | int, ...] = (1,) * (n - len(ra)) + ra
        prb: tuple[tuple[str, int] | int, ...] = (1,) * (n - len(rb)) + rb
        out: list[tuple[str, int] | int] = []
        for da, db, r_a, r_b in zip(pa, pb, pra, prb):
            if da == 1 and db != 1:
                out.append(r_b)
            elif db == 1 and da != 1:
                out.append(r_a)
            else:
                out.append(r_a if isinstance(r_a, tuple) else r_b)
        return tuple(out)

    def _matmul_shape(sa: tuple[int, ...], sb: tuple[int, ...]) -> tuple[int, ...]:
        if len(sa) == 2 and len(sb) == 2:
            return (sa[0], sb[1])
        batch = _broadcast_shape(sa[:-2], sb[:-2])
        return (*batch, sa[-2], sb[-1])

    def _reduce_shape(
        shape: tuple[int, ...], dim: int | tuple[int, ...] | None, keepdim: bool
    ) -> tuple[int, ...]:
        if dim is None:
            return (1,) * len(shape) if keepdim else ()
        dims = (dim,) if isinstance(dim, int) else tuple(dim)
        norm = {d if d >= 0 else len(shape) + d for d in dims}
        out = []
        for i, d in enumerate(shape):
            if i in norm:
                if keepdim:
                    out.append(1)
            else:
                out.append(d)
        return tuple(out)

    def _resolve_target_shape(
        in_shape: tuple[int, ...], raw_args: tuple[Any, ...]
    ) -> tuple[tuple[int, ...], tuple[tuple[str, int] | int, ...]]:
        if len(raw_args) == 1 and isinstance(raw_args[0], (tuple, list)):
            items = tuple(raw_args[0])
        else:
            items = raw_args
        vals: list[int] = []
        refs: list[tuple[str, int] | int] = []
        for item in items:
            v, r = _resolve_dim(item)
            vals.append(v)
            refs.append(r)
        if -1 in vals:
            known = math.prod(d for d in vals if d != -1)
            inferred = math.prod(in_shape) // known
            idx = vals.index(-1)
            vals[idx] = inferred
            refs[idx] = -1
        return tuple(vals), tuple(refs)

    for fx_node in traced.graph.nodes:
        op = fx_node.op
        target = fx_node.target
        name = fx_node.name

        if op == "placeholder":
            ex = examples[placeholder_idx]
            placeholder_idx += 1
            sh = tuple(int(d) for d in ex.shape)
            dt = _torch_dtype_to_str(ex.dtype)
            graph.add_input(name, shape=sh, dtype=dt, is_weight=False)
            node_map[name] = name
            shapes[name] = sh
            dtypes[name] = dt
            shape_refs[name] = tuple((name, i) for i in range(len(sh)))

        elif op == "get_attr":
            attr_val: Any = traced
            for part in str(target).split("."):
                attr_val = getattr(attr_val, part)
            dt = _torch_dtype_to_str(attr_val.dtype)
            arr = np.ascontiguousarray(attr_val.detach().cpu().numpy().astype(DTYPE_TO_NP[dt]))
            w_name = str(target)
            if w_name not in graph:
                graph.add_input(w_name, shape=arr.shape, dtype=dt, is_weight=True)
                weights[w_name] = arr
            node_map[name] = w_name
            shapes[w_name] = arr.shape
            dtypes[w_name] = dt
            shapes[name] = arr.shape
            dtypes[name] = dt
            shape_refs[name] = tuple(int(d) for d in arr.shape)

        elif op == "call_module":
            submod = traced.get_submodule(str(target))
            x_name = _as_node(fx_node.args[0])
            if isinstance(submod, nn.Linear):
                out_name, out_sh = _lower_fx_linear(graph, weights, name, x_name, submod, str(target))
                node_map[name] = out_name
                shapes[out_name] = out_sh
                shapes[name] = out_sh
                dtypes[out_name] = "float32"
                dtypes[name] = "float32"
                in_refs = shape_refs.get(fx_node.args[0].name, ())
                shape_refs[name] = (*in_refs[:-1], out_sh[-1]) if in_refs else out_sh
            elif isinstance(submod, (nn.SiLU, nn.ReLU, nn.Tanh)):
                uop = {nn.SiLU: "silu", nn.ReLU: "relu", nn.Tanh: "tanh"}[type(submod)]
                in_sh = shapes[x_name]
                graph.add_node(name, uop, (x_name,), {}, TensorType.contiguous(in_sh, "float32"))
                node_map[name] = name
                shapes[name] = in_sh
                dtypes[name] = "float32"
                shape_refs[name] = shape_refs.get(fx_node.args[0].name, in_sh)
            elif isinstance(submod, nn.Identity):
                node_map[name] = x_name
                shapes[name] = shapes[x_name]
                dtypes[name] = dtypes[x_name]
                shape_refs[name] = shape_refs.get(fx_node.args[0].name, shapes[x_name])
            else:
                raise GraphError(f"unsupported FX leaf module {type(submod).__name__}")

        elif op == "call_function":
            if target is getattr:
                src_fx, attr_name = fx_node.args
                if attr_name == "shape":
                    shape_tuples[name] = shapes[node_map[src_fx.name]]
                    shape_refs[name] = shape_refs.get(src_fx.name, shape_tuples[name])
                elif attr_name == "T":
                    src = node_map[src_fx.name]
                    in_sh = shapes[src]
                    dims = tuple(reversed(range(len(in_sh))))
                    out_sh = tuple(in_sh[d] for d in dims)
                    graph.add_node(
                        name, "permute", (src,), {"dims": dims},
                        TensorType.contiguous(out_sh, dtypes[src]),
                    )
                    node_map[name] = name
                    shapes[name] = out_sh
                    dtypes[name] = dtypes[src]
                    in_r = shape_refs.get(src_fx.name, in_sh)
                    shape_refs[name] = tuple(in_r[d] for d in dims)
                else:
                    raise GraphError(f"unsupported getattr({attr_name!r})")

            elif target is operator.getitem:
                src_fx, idx = fx_node.args
                if src_fx.name in shape_tuples:
                    dim_values[name] = shape_tuples[src_fx.name][idx]
                    dim_refs[name] = shape_refs[src_fx.name][idx]
                else:
                    src = node_map[src_fx.name]
                    out_name, out_sh = _lower_fx_getitem(
                        graph, name, src, shapes[src], dtypes[src], idx
                    )
                    node_map[name] = out_name
                    shapes[out_name] = out_sh
                    shapes[name] = out_sh
                    dtypes[out_name] = dtypes[src]
                    dtypes[name] = dtypes[src]
                    shape_refs[name] = out_sh

            elif target in (F.softmax, torch.softmax):
                x_name = _as_node(fx_node.args[0])
                dim = fx_node.kwargs.get("dim", fx_node.args[1] if len(fx_node.args) > 1 else -1)
                out_name, out_sh = _lower_fx_softmax(graph, name, x_name, shapes[x_name], int(dim))
                node_map[name] = out_name
                shapes[out_name] = out_sh
                shapes[name] = out_sh
                dtypes[out_name] = "float32"
                dtypes[name] = "float32"
                shape_refs[name] = shape_refs.get(fx_node.args[0].name, out_sh)

            elif target in _FX_UNARY_FUNCS:
                uop = _FX_UNARY_FUNCS[target]
                x_name = _as_node(fx_node.args[0])
                in_sh = shapes[x_name]
                dt = dtypes[x_name] if uop in ("neg", "relu") else "float32"
                graph.add_node(name, uop, (x_name,), {}, TensorType.contiguous(in_sh, dt))
                node_map[name] = name
                shapes[name] = in_sh
                dtypes[name] = dt
                shape_refs[name] = shape_refs.get(fx_node.args[0].name, in_sh)

            elif target in _FX_BINARY_FUNCS:
                bop = _FX_BINARY_FUNCS[target]
                a_name = _as_node(fx_node.args[0])
                b_name = _as_node(fx_node.args[1])
                sa, sb = shapes[a_name], shapes[b_name]
                if bop == "matmul":
                    out_sh = _matmul_shape(sa, sb)
                    dt = "float32"
                else:
                    out_sh = _broadcast_shape(sa, sb)
                    if bop in ("gt", "lt", "eq"):
                        dt = "bool"
                    elif bop == "div":
                        dt = "float32"
                    else:
                        dt = "float32" if "float32" in (dtypes[a_name], dtypes[b_name]) else dtypes[a_name]
                graph.add_node(
                    name, bop, (a_name, b_name), {}, TensorType.contiguous(out_sh, dt)
                )
                node_map[name] = name
                shapes[name] = out_sh
                dtypes[name] = dt
                ra = (
                    shape_refs.get(fx_node.args[0].name, sa)
                    if isinstance(fx_node.args[0], torch.fx.Node)
                    else sa
                )
                rb = (
                    shape_refs.get(fx_node.args[1].name, sb)
                    if isinstance(fx_node.args[1], torch.fx.Node)
                    else sb
                )
                if bop == "matmul":
                    b_refs = _broadcast_refs(ra[:-2], sa[:-2], rb[:-2], sb[:-2])
                    shape_refs[name] = (*b_refs, ra[-2], rb[-1])
                else:
                    shape_refs[name] = _broadcast_refs(ra, sa, rb, sb)

            elif target is torch.where:
                c_name = _as_node(fx_node.args[0])
                a_name = _as_node(fx_node.args[1])
                b_name = _as_node(fx_node.args[2])
                out_sh = _broadcast_shape(
                    shapes[c_name], _broadcast_shape(shapes[a_name], shapes[b_name])
                )
                dt = "float32" if "float32" in (dtypes[a_name], dtypes[b_name]) else dtypes[a_name]
                graph.add_node(
                    name, "where", (c_name, a_name, b_name), {}, TensorType.contiguous(out_sh, dt)
                )
                node_map[name] = name
                shapes[name] = out_sh
                dtypes[name] = dt
                rc = (
                    shape_refs.get(fx_node.args[0].name, shapes[c_name])
                    if isinstance(fx_node.args[0], torch.fx.Node)
                    else shapes[c_name]
                )
                ra = (
                    shape_refs.get(fx_node.args[1].name, shapes[a_name])
                    if isinstance(fx_node.args[1], torch.fx.Node)
                    else shapes[a_name]
                )
                rb = (
                    shape_refs.get(fx_node.args[2].name, shapes[b_name])
                    if isinstance(fx_node.args[2], torch.fx.Node)
                    else shapes[b_name]
                )
                ab_sh = _broadcast_shape(shapes[a_name], shapes[b_name])
                ab_r = _broadcast_refs(ra, shapes[a_name], rb, shapes[b_name])
                shape_refs[name] = _broadcast_refs(rc, shapes[c_name], ab_r, ab_sh)

            elif target in (torch.sum, torch.amax):
                rop = "sum" if target is torch.sum else "amax"
                x_name = _as_node(fx_node.args[0])
                dim = fx_node.kwargs.get("dim", fx_node.args[1] if len(fx_node.args) > 1 else None)
                keepdim = bool(
                    fx_node.kwargs.get("keepdim", fx_node.args[2] if len(fx_node.args) > 2 else False)
                )
                out_sh = _reduce_shape(shapes[x_name], dim, keepdim)
                dt = dtypes[x_name]
                graph.add_node(
                    name,
                    rop,
                    (x_name,),
                    {"dim": dim, "keepdim": keepdim},
                    TensorType.contiguous(out_sh, dt),
                )
                node_map[name] = name
                shapes[name] = out_sh
                dtypes[name] = dt
                shape_refs[name] = out_sh

            elif target is torch.mean:
                x_name = _as_node(fx_node.args[0])
                dim = fx_node.kwargs.get("dim", fx_node.args[1] if len(fx_node.args) > 1 else None)
                keepdim = bool(
                    fx_node.kwargs.get("keepdim", fx_node.args[2] if len(fx_node.args) > 2 else False)
                )
                in_sh = shapes[x_name]
                out_sh = _reduce_shape(in_sh, dim, keepdim)
                denom = math.prod(in_sh) // max(1, math.prod(out_sh))
                sum_name = f"{name}_sum"
                graph.add_node(
                    sum_name,
                    "sum",
                    (x_name,),
                    {"dim": dim, "keepdim": keepdim},
                    TensorType.contiguous(out_sh, "float32"),
                )
                c_denom = _next_const(float(denom), dtype="float32")
                graph.add_node(
                    name, "div", (sum_name, c_denom), {}, TensorType.contiguous(out_sh, "float32")
                )
                node_map[name] = name
                shapes[name] = out_sh
                dtypes[name] = "float32"
                shape_refs[name] = out_sh

            elif target is torch.transpose:
                x_name = _as_node(fx_node.args[0])
                in_sh = shapes[x_name]
                ndim = len(in_sh)
                d0 = int(fx_node.args[1]) % ndim
                d1 = int(fx_node.args[2]) % ndim
                dims = list(range(ndim))
                dims[d0], dims[d1] = dims[d1], dims[d0]
                out_sh = tuple(in_sh[d] for d in dims)
                graph.add_node(
                    name, "permute", (x_name,), {"dims": tuple(dims)},
                    TensorType.contiguous(out_sh, dtypes[x_name]),
                )
                node_map[name] = name
                shapes[name] = out_sh
                dtypes[name] = dtypes[x_name]
                in_r = shape_refs.get(fx_node.args[0].name, in_sh)
                shape_refs[name] = tuple(in_r[d] for d in dims)

            elif target is torch.permute:
                x_name = _as_node(fx_node.args[0])
                in_sh = shapes[x_name]
                raw_dims = fx_node.args[1]
                dims = tuple(int(d) % len(in_sh) for d in raw_dims)
                out_sh = tuple(in_sh[d] for d in dims)
                graph.add_node(
                    name, "permute", (x_name,), {"dims": dims},
                    TensorType.contiguous(out_sh, dtypes[x_name]),
                )
                node_map[name] = name
                shapes[name] = out_sh
                dtypes[name] = dtypes[x_name]
                in_r = shape_refs.get(fx_node.args[0].name, in_sh)
                shape_refs[name] = tuple(in_r[d] for d in dims)

            elif target is torch.reshape:
                x_name = _as_node(fx_node.args[0])
                in_sh = shapes[x_name]
                out_sh, sym_sh = _resolve_target_shape(in_sh, (fx_node.args[1],))
                attrs: dict[str, Any] = {"shape": out_sh}
                if any(isinstance(r, tuple) for r in sym_sh):
                    attrs["sym_shape"] = sym_sh
                graph.add_node(
                    name, "reshape", (x_name,), attrs,
                    TensorType.contiguous(out_sh, dtypes[x_name]),
                )
                node_map[name] = name
                shapes[name] = out_sh
                dtypes[name] = dtypes[x_name]
                shape_refs[name] = sym_sh

            elif target is torch.narrow:
                x_name = _as_node(fx_node.args[0])
                in_sh = shapes[x_name]
                ndim = len(in_sh)
                dim = int(fx_node.args[1]) % ndim
                start_v, _ = _resolve_dim(fx_node.args[2])
                len_v, len_r = _resolve_dim(fx_node.args[3])
                starts = [0] * ndim
                stops = list(in_sh)
                steps = [1] * ndim
                sym_stops: list[tuple[str, int] | int] = list(
                    shape_refs.get(fx_node.args[0].name, in_sh)
                )
                starts[dim] = start_v
                stops[dim] = start_v + len_v
                if start_v == 0 and isinstance(len_r, tuple):
                    sym_stops[dim] = len_r
                else:
                    sym_stops[dim] = start_v + len_v
                out_sh = tuple(stops[i] - starts[i] for i in range(ndim))
                attrs = {
                    "starts": tuple(starts),
                    "stops": tuple(stops),
                    "steps": tuple(steps),
                }
                if any(isinstance(r, tuple) for r in sym_stops):
                    attrs["sym_stops"] = tuple(sym_stops)
                graph.add_node(
                    name, "slice", (x_name,), attrs,
                    TensorType.contiguous(out_sh, dtypes[x_name]),
                )
                node_map[name] = name
                shapes[name] = out_sh
                dtypes[name] = dtypes[x_name]
                shape_refs[name] = tuple(sym_stops)

            elif target is F.linear:
                x_name = _as_node(fx_node.args[0])
                w_name = _as_node(fx_node.args[1])
                wt_name = f"{name}_wt"
                graph.add_node(wt_name, "permute", (w_name,), {"dims": (1, 0)})
                in_sh = shapes[x_name]
                w_sh = shapes[w_name]
                out_sh = (*in_sh[:-1], w_sh[0])
                has_bias = len(fx_node.args) > 2 and fx_node.args[2] is not None
                mm_name = f"{name}_mm" if has_bias else name
                graph.add_node(
                    mm_name, "matmul", (x_name, wt_name), {},
                    TensorType.contiguous(out_sh, "float32"),
                )
                if has_bias:
                    b_name = _as_node(fx_node.args[2])
                    graph.add_node(
                        name, "add", (mm_name, b_name), {},
                        TensorType.contiguous(out_sh, "float32"),
                    )
                node_map[name] = name
                shapes[name] = out_sh
                dtypes[name] = "float32"
                shape_refs[name] = out_sh

            else:
                raise GraphError(f"unsupported FX call_function {target!r}")

        elif op == "call_method":
            method = str(target)
            src_fx = fx_node.args[0]
            x_name = _as_node(src_fx)
            in_sh = shapes[x_name]
            in_dt = dtypes[x_name]

            if method in ("pow", "add", "sub", "mul", "div"):
                b_name = _as_node(fx_node.args[1])
                out_sh = _broadcast_shape(in_sh, shapes[b_name])
                dt = "float32" if method == "div" or "float32" in (in_dt, dtypes[b_name]) else in_dt
                graph.add_node(
                    name, method, (x_name, b_name), {}, TensorType.contiguous(out_sh, dt)
                )
                node_map[name] = name
                shapes[name] = out_sh
                dtypes[name] = dt
                ra = shape_refs.get(src_fx.name, in_sh)
                rb = (
                    shape_refs.get(fx_node.args[1].name, shapes[b_name])
                    if isinstance(fx_node.args[1], torch.fx.Node)
                    else shapes[b_name]
                )
                shape_refs[name] = _broadcast_refs(ra, in_sh, rb, shapes[b_name])

            elif method in UNARY_OPS:
                dt = in_dt if method in ("neg", "relu") else "float32"
                graph.add_node(name, method, (x_name,), {}, TensorType.contiguous(in_sh, dt))
                node_map[name] = name
                shapes[name] = in_sh
                dtypes[name] = dt
                shape_refs[name] = shape_refs.get(src_fx.name, in_sh)

            elif method in ("sum", "amax"):
                dim = fx_node.kwargs.get("dim", fx_node.args[1] if len(fx_node.args) > 1 else None)
                keepdim = bool(
                    fx_node.kwargs.get("keepdim", fx_node.args[2] if len(fx_node.args) > 2 else False)
                )
                out_sh = _reduce_shape(in_sh, dim, keepdim)
                graph.add_node(
                    name,
                    method,
                    (x_name,),
                    {"dim": dim, "keepdim": keepdim},
                    TensorType.contiguous(out_sh, in_dt),
                )
                node_map[name] = name
                shapes[name] = out_sh
                dtypes[name] = in_dt
                shape_refs[name] = out_sh

            elif method == "mean":
                dim = fx_node.kwargs.get("dim", fx_node.args[1] if len(fx_node.args) > 1 else None)
                keepdim = bool(
                    fx_node.kwargs.get("keepdim", fx_node.args[2] if len(fx_node.args) > 2 else False)
                )
                out_sh = _reduce_shape(in_sh, dim, keepdim)
                denom = math.prod(in_sh) // max(1, math.prod(out_sh))
                sum_name = f"{name}_sum"
                graph.add_node(
                    sum_name,
                    "sum",
                    (x_name,),
                    {"dim": dim, "keepdim": keepdim},
                    TensorType.contiguous(out_sh, "float32"),
                )
                c_denom = _next_const(float(denom), dtype="float32")
                graph.add_node(
                    name, "div", (sum_name, c_denom), {}, TensorType.contiguous(out_sh, "float32")
                )
                node_map[name] = name
                shapes[name] = out_sh
                dtypes[name] = "float32"
                shape_refs[name] = out_sh

            elif method in ("view", "reshape"):
                out_sh, sym_sh = _resolve_target_shape(in_sh, fx_node.args[1:])
                attrs = {"shape": out_sh}
                if any(isinstance(r, tuple) for r in sym_sh):
                    attrs["sym_shape"] = sym_sh
                graph.add_node(
                    name, "reshape", (x_name,), attrs, TensorType.contiguous(out_sh, in_dt)
                )
                node_map[name] = name
                shapes[name] = out_sh
                dtypes[name] = in_dt
                shape_refs[name] = sym_sh

            elif method == "transpose":
                ndim = len(in_sh)
                d0 = int(fx_node.args[1]) % ndim
                d1 = int(fx_node.args[2]) % ndim
                dims = list(range(ndim))
                dims[d0], dims[d1] = dims[d1], dims[d0]
                out_sh = tuple(in_sh[d] for d in dims)
                graph.add_node(
                    name, "permute", (x_name,), {"dims": tuple(dims)},
                    TensorType.contiguous(out_sh, in_dt),
                )
                node_map[name] = name
                shapes[name] = out_sh
                dtypes[name] = in_dt
                in_r = shape_refs.get(src_fx.name, in_sh)
                shape_refs[name] = tuple(in_r[d] for d in dims)

            elif method == "permute":
                raw_dims = (
                    fx_node.args[1]
                    if len(fx_node.args) == 2 and isinstance(fx_node.args[1], (tuple, list))
                    else fx_node.args[1:]
                )
                dims = tuple(int(d) % len(in_sh) for d in raw_dims)
                out_sh = tuple(in_sh[d] for d in dims)
                graph.add_node(
                    name, "permute", (x_name,), {"dims": dims},
                    TensorType.contiguous(out_sh, in_dt),
                )
                node_map[name] = name
                shapes[name] = out_sh
                dtypes[name] = in_dt
                in_r = shape_refs.get(src_fx.name, in_sh)
                shape_refs[name] = tuple(in_r[d] for d in dims)

            elif method == "expand":
                raw = (
                    tuple(fx_node.args[1])
                    if len(fx_node.args) == 2 and isinstance(fx_node.args[1], (tuple, list))
                    else fx_node.args[1:]
                )
                vals: list[int] = []
                refs: list[tuple[str, int] | int] = []
                pad = len(raw) - len(in_sh)
                in_r = shape_refs.get(src_fx.name, in_sh)
                for i, item in enumerate(raw):
                    v, r = _resolve_dim(item)
                    if v == -1:
                        vals.append(in_sh[i - pad])
                        refs.append(in_r[i - pad])
                    else:
                        vals.append(v)
                        refs.append(r)
                out_sh = tuple(vals)
                attrs = {"shape": out_sh}
                if any(isinstance(r, tuple) for r in refs):
                    attrs["sym_shape"] = tuple(refs)
                graph.add_node(
                    name, "expand", (x_name,), attrs, TensorType.contiguous(out_sh, in_dt)
                )
                node_map[name] = name
                shapes[name] = out_sh
                dtypes[name] = in_dt
                shape_refs[name] = tuple(refs)

            elif method == "contiguous":
                graph.add_node(
                    name, "contiguous", (x_name,), {}, TensorType.contiguous(in_sh, in_dt)
                )
                node_map[name] = name
                shapes[name] = in_sh
                dtypes[name] = in_dt
                shape_refs[name] = shape_refs.get(src_fx.name, in_sh)

            elif method == "narrow":
                ndim = len(in_sh)
                dim = int(fx_node.args[1]) % ndim
                start_v, _ = _resolve_dim(fx_node.args[2])
                len_v, len_r = _resolve_dim(fx_node.args[3])
                starts = [0] * ndim
                stops = list(in_sh)
                steps = [1] * ndim
                sym_stops = list(shape_refs.get(src_fx.name, in_sh))
                starts[dim] = start_v
                stops[dim] = start_v + len_v
                if start_v == 0 and isinstance(len_r, tuple):
                    sym_stops[dim] = len_r
                else:
                    sym_stops[dim] = start_v + len_v
                out_sh = tuple(stops[i] - starts[i] for i in range(ndim))
                attrs = {
                    "starts": tuple(starts),
                    "stops": tuple(stops),
                    "steps": tuple(steps),
                }
                if any(isinstance(r, tuple) for r in sym_stops):
                    attrs["sym_stops"] = tuple(sym_stops)
                graph.add_node(
                    name, "slice", (x_name,), attrs, TensorType.contiguous(out_sh, in_dt)
                )
                node_map[name] = name
                shapes[name] = out_sh
                dtypes[name] = in_dt
                shape_refs[name] = tuple(sym_stops)

            elif method == "unsqueeze":
                d = int(fx_node.args[1])
                norm = d if d >= 0 else len(in_sh) + 1 + d
                out_sh = (*in_sh[:norm], 1, *in_sh[norm:])
                in_r = shape_refs.get(src_fx.name, in_sh)
                sym_sh = (*in_r[:norm], 1, *in_r[norm:])
                attrs = {"shape": out_sh}
                if any(isinstance(r, tuple) for r in sym_sh):
                    attrs["sym_shape"] = sym_sh
                graph.add_node(
                    name, "reshape", (x_name,), attrs, TensorType.contiguous(out_sh, in_dt)
                )
                node_map[name] = name
                shapes[name] = out_sh
                dtypes[name] = in_dt
                shape_refs[name] = sym_sh

            elif method == "size":
                if len(fx_node.args) == 1:
                    shape_tuples[name] = in_sh
                    shape_refs[name] = shape_refs.get(src_fx.name, in_sh)
                else:
                    d = int(fx_node.args[1])
                    dim_values[name] = in_sh[d]
                    dim_refs[name] = shape_refs.get(src_fx.name, in_sh)[d]

            else:
                raise GraphError(f"unsupported FX call_method {method!r}")

        elif op == "output":
            ret = fx_node.args[0]
            if isinstance(ret, (tuple, list)):
                graph.set_outputs([node_map[item.name] for item in ret])
            else:
                graph.set_outputs([node_map[ret.name]])

        else:
            raise GraphError(f"unsupported FX opcode {op!r}")

    return graph, weights


# ---- Lesson 30: forge-shape-inference ---------------------------------------

class ShapeError(GraphError):
    """Raised when tensor shapes, ranks, strides, or dtypes are incompatible."""


_DTYPE_RANK: dict[str, int] = {"bool": 0, "int64": 1, "float32": 2}
_RANK_TO_DTYPE: tuple[str, ...] = ("bool", "int64", "float32")


def promote_dtype(a: str, b: str) -> str:
    """Return the promoted IR dtype for a binary operation on ``a`` and ``b``.

    Follows the total order ``bool < int64 < float32``.

    Args:
        a: First IR dtype string.
        b: Second IR dtype string.

    Returns:
        Promoted IR dtype string.

    Raises:
        ShapeError: If either dtype string is unknown.
    """
    if a not in _DTYPE_RANK or b not in _DTYPE_RANK:
        raise ShapeError(f"unknown dtype in promotion: {a!r}, {b!r}")
    return _RANK_TO_DTYPE[max(_DTYPE_RANK[a], _DTYPE_RANK[b])]


def broadcast_shapes(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    """Compute the NumPy/PyTorch broadcast output shape for ``a`` and ``b``.

    Args:
        a: First tensor shape tuple.
        b: Second tensor shape tuple.

    Returns:
        Broadcasted shape tuple.

    Raises:
        ShapeError: If any aligned dimension pair is incompatible.
    """
    n = max(len(a), len(b))
    pa = (1,) * (n - len(a)) + a
    pb = (1,) * (n - len(b)) + b
    out: list[int] = []
    for da, db in zip(pa, pb):
        if da == db:
            out.append(da)
        elif da == 1:
            out.append(db)
        elif db == 1:
            out.append(da)
        else:
            raise ShapeError(f"cannot broadcast shapes {a} and {b}")
    return tuple(out)


def infer_matmul_shape(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    """Infer the output shape of 2D or batched ``matmul(a, b)``.

    Args:
        a: Shape of left-hand operand (rank >= 1).
        b: Shape of right-hand operand (rank >= 1).

    Returns:
        Result shape tuple matching PyTorch ``torch.matmul`` semantics.

    Raises:
        ShapeError: If either operand is 0-D or contracting dimensions mismatch.
    """
    if len(a) == 0 or len(b) == 0:
        raise ShapeError(f"matmul requires rank >= 1, got {a} and {b}")
    if len(a) == 1 and len(b) == 1:
        if a[0] != b[0]:
            raise ShapeError(f"matmul contraction mismatch: {a} vs {b}")
        return ()
    if len(a) == 1:
        if a[0] != b[-2]:
            raise ShapeError(f"matmul contraction mismatch: {a} vs {b}")
        return (*b[:-2], b[-1])
    if len(b) == 1:
        if a[-1] != b[0]:
            raise ShapeError(f"matmul contraction mismatch: {a} vs {b}")
        return a[:-1]
    if a[-1] != b[-2]:
        raise ShapeError(f"matmul contraction mismatch: {a} vs {b}")
    batch = broadcast_shapes(a[:-2], b[:-2])
    return (*batch, a[-2], b[-1])


def infer_reduce_shape(
    shape: tuple[int, ...],
    dim: int | tuple[int, ...] | None,
    keepdim: bool,
) -> tuple[int, ...]:
    """Infer the output shape of a reduction over ``dim``.

    Args:
        shape: Input tensor shape.
        dim: Axis index, tuple of axis indices, or ``None`` to reduce all axes.
        keepdim: Whether reduced axes remain with size 1.

    Returns:
        Reduced shape tuple.

    Raises:
        ShapeError: If any axis is out of range or duplicated.
    """
    ndim = len(shape)
    if dim is None:
        return (1,) * ndim if keepdim else ()
    raw = (dim,) if isinstance(dim, int) else tuple(dim)
    norm_list: list[int] = []
    for d in raw:
        nd = d if d >= 0 else ndim + d
        if nd < 0 or nd >= ndim:
            raise ShapeError(f"reduction dim {d} out of range for rank {ndim}")
        if nd in norm_list:
            raise ShapeError(f"duplicate reduction dim {d}")
        norm_list.append(nd)
    norm = set(norm_list)
    out: list[int] = []
    for i, s in enumerate(shape):
        if i in norm:
            if keepdim:
                out.append(1)
        else:
            out.append(s)
    return tuple(out)


def infer_view_type(in_type: TensorType, op: str, attrs: dict[str, Any]) -> TensorType:
    """Infer output ``TensorType`` (including exact strides) for a view operation.

    Args:
        in_type: Input ``TensorType``.
        op: One of ``"reshape"``, ``"permute"``, ``"slice"``, ``"expand"``.
        attrs: Operation attribute dictionary.

    Returns:
        Inferred ``TensorType`` with propagated shape, strides, and dtype.

    Raises:
        ShapeError: If the view parameters are incompatible with ``in_type``.
    """
    shape = in_type.shape
    strides = in_type.strides
    dtype = in_type.dtype

    if op == "reshape":
        raw = list(attrs["shape"])
        neg_indices = [i for i, d in enumerate(raw) if d < 0]
        if len(neg_indices) > 1 or any(d < -1 for d in raw):
            raise ShapeError(f"invalid reshape target {tuple(raw)}")
        in_numel = in_type.numel
        if neg_indices:
            known = math.prod(d for d in raw if d != -1)
            if known == 0 or in_numel % known != 0:
                raise ShapeError(f"cannot reshape {shape} to {tuple(raw)}")
            raw[neg_indices[0]] = in_numel // known
        target = tuple(int(d) for d in raw)
        if math.prod(target) != in_numel:
            raise ShapeError(f"cannot reshape {shape} ({in_numel}) to {target}")
        return TensorType.contiguous(target, dtype)

    if op == "permute":
        raw_dims = attrs["dims"]
        ndim = len(shape)
        if len(raw_dims) != ndim:
            raise ShapeError(f"permute dims {raw_dims} do not match rank {ndim}")
        dims = tuple(d if d >= 0 else ndim + d for d in raw_dims)
        if sorted(dims) != list(range(ndim)):
            raise ShapeError(f"permute dims {raw_dims} are not a valid permutation")
        return TensorType(
            shape=tuple(shape[d] for d in dims),
            strides=tuple(strides[d] for d in dims),
            dtype=dtype,
        )

    if op == "slice":
        starts = attrs["starts"]
        stops = attrs["stops"]
        steps = attrs["steps"]
        ndim = len(shape)
        if not (len(starts) == len(stops) == len(steps) == ndim):
            raise ShapeError(f"slice spec rank mismatch for shape {shape}")
        out_shape: list[int] = []
        out_strides: list[int] = []
        for dim_sz, st, sp, step, stride in zip(shape, starts, stops, steps, strides):
            if step <= 0:
                raise ShapeError(f"slice step must be positive, got {step}")
            s_norm, e_norm, step_norm = slice(st, sp, step).indices(dim_sz)
            length = max(0, (e_norm - s_norm + step_norm - 1) // step_norm)
            out_shape.append(length)
            out_strides.append(stride * step_norm)
        return TensorType(tuple(out_shape), tuple(out_strides), dtype)

    if op == "expand":
        raw = tuple(attrs["shape"])
        if len(raw) < len(shape):
            raise ShapeError(f"expand target {raw} has lower rank than {shape}")
        pad = len(raw) - len(shape)
        out_shape = []
        out_strides = []
        for i, target_d in enumerate(raw):
            if i < pad:
                if target_d < 0:
                    raise ShapeError(f"cannot use -1 for prepended expand dim in {raw}")
                out_shape.append(int(target_d))
                out_strides.append(0)
            else:
                src_d = shape[i - pad]
                src_st = strides[i - pad]
                if target_d < -1:
                    raise ShapeError(f"invalid expand dim {target_d} in {raw}")
                if target_d == -1 or target_d == src_d:
                    out_shape.append(src_d)
                    out_strides.append(src_st)
                elif src_d == 1:
                    out_shape.append(int(target_d))
                    out_strides.append(0)
                else:
                    raise ShapeError(f"cannot expand dim {src_d} to {target_d}")
        return TensorType(tuple(out_shape), tuple(out_strides), dtype)

    raise ShapeError(f"unsupported view op {op!r}")


def infer_types(graph: Graph) -> Graph:
    """Propagate ``TensorType`` (shape, strides, dtype) to every node in ``graph``.

    Args:
        graph: SSA graph whose ``input`` nodes carry ``TensorType`` annotations.

    Returns:
        The same ``graph`` instance with every node's ``type`` field populated.

    Raises:
        ShapeError: If any input lacks a type or any operation has invalid
            operand shapes, ranks, or dtypes.
    """
    graph.validate()
    for name in graph.topo_sort():
        node = graph.nodes[name]
        op = node.op
        if op == "input":
            if node.type is None:
                raise ShapeError(f"input node {name!r} has no TensorType")
        elif op == "const":
            if node.type is None:
                arr = np.asarray(node.attrs["value"])
                dt = (
                    "bool"
                    if arr.dtype == np.bool_
                    else "int64"
                    if np.issubdtype(arr.dtype, np.integer)
                    else "float32"
                )
                node.type = TensorType.contiguous(arr.shape, dt)
        elif op in UNARY_OPS:
            in_t = graph.nodes[node.inputs[0]].type
            assert in_t is not None
            dt = in_t.dtype if op in ("neg", "relu") else "float32"
            node.type = TensorType.contiguous(in_t.shape, dt)
        elif op in BINARY_OPS:
            ta = graph.nodes[node.inputs[0]].type
            tb = graph.nodes[node.inputs[1]].type
            assert ta is not None and tb is not None
            out_shape = broadcast_shapes(ta.shape, tb.shape)
            if op in ("gt", "lt", "eq"):
                dt = "bool"
            elif op == "div":
                dt = "float32"
            else:
                dt = promote_dtype(ta.dtype, tb.dtype)
            node.type = TensorType.contiguous(out_shape, dt)
        elif op == "where":
            tc = graph.nodes[node.inputs[0]].type
            ta = graph.nodes[node.inputs[1]].type
            tb = graph.nodes[node.inputs[2]].type
            assert tc is not None and ta is not None and tb is not None
            if tc.dtype != "bool":
                raise ShapeError(f"where condition must be bool, got {tc.dtype!r}")
            out_shape = broadcast_shapes(tc.shape, broadcast_shapes(ta.shape, tb.shape))
            node.type = TensorType.contiguous(out_shape, promote_dtype(ta.dtype, tb.dtype))
        elif op in REDUCE_OPS:
            in_t = graph.nodes[node.inputs[0]].type
            assert in_t is not None
            dim = node.attrs.get("dim", None)
            keepdim = bool(node.attrs.get("keepdim", False))
            out_shape = infer_reduce_shape(in_t.shape, dim, keepdim)
            out_dt = "int64" if (op == "sum" and in_t.dtype == "bool") else in_t.dtype
            node.type = TensorType.contiguous(out_shape, out_dt)
        elif op == "matmul":
            ta = graph.nodes[node.inputs[0]].type
            tb = graph.nodes[node.inputs[1]].type
            assert ta is not None and tb is not None
            out_shape = infer_matmul_shape(ta.shape, tb.shape)
            node.type = TensorType.contiguous(out_shape, "float32")
        elif op in VIEW_OPS:
            in_t = graph.nodes[node.inputs[0]].type
            assert in_t is not None
            node.type = infer_view_type(in_t, op, node.attrs)
        elif op == "contiguous":
            in_t = graph.nodes[node.inputs[0]].type
            assert in_t is not None
            node.type = TensorType.contiguous(in_t.shape, in_t.dtype)
        else:
            raise ShapeError(f"unsupported op {op!r}")
    return graph


# ---- Lesson 40: forge-dce-cse -----------------------------------------------

COMMUTATIVE_OPS: frozenset[str] = frozenset({"add", "mul", "eq"})


def _const_key(node: Node) -> tuple[str, tuple[int, ...], bytes]:
    """Return a hashable key uniquely identifying a constant node's value."""
    arr = np.ascontiguousarray(np.asarray(node.attrs["value"]))
    return (str(arr.dtype), arr.shape, arr.tobytes())


def replace_all_uses(graph: Graph, old: str, new: str) -> None:
    """Rewrite every input and graph output reference from ``old`` to ``new``.

    Args:
        graph: SSA graph to update in place.
        old: Existing producer node name to replace.
        new: Replacement producer node name.

    Raises:
        GraphError: If ``old`` or ``new`` is not in ``graph``.
    """
    if old not in graph or new not in graph:
        raise GraphError(f"cannot replace {old!r} with {new!r}: node missing")
    for node in graph.nodes.values():
        if old in node.inputs:
            node.inputs = tuple(new if inp == old else inp for inp in node.inputs)
    graph.outputs = [new if out == old else out for out in graph.outputs]


def eliminate_dead_code(graph: Graph) -> Graph:
    """Return a new graph with all unreachable compute, constant, and weight nodes removed.

    Non-weight runtime input placeholders are always preserved so the graph's
    input signature remains stable.

    Args:
        graph: Input SSA graph.

    Returns:
        New ``Graph`` containing only live nodes and non-weight inputs.
    """
    graph.validate()
    live: set[str] = set()
    stack = list(graph.outputs)
    while stack:
        cur = stack.pop()
        if cur in live:
            continue
        live.add(cur)
        for inp in graph.nodes[cur].inputs:
            if inp not in live:
                stack.append(inp)

    out = Graph()
    for name, node in graph.nodes.items():
        keep = name in live or (node.op == "input" and not node.attrs.get("is_weight", False))
        if not keep:
            continue
        attrs_copy = {
            k: v.copy() if isinstance(v, np.ndarray) else v for k, v in node.attrs.items()
        }
        out.nodes[name] = Node(
            name=node.name,
            op=node.op,
            inputs=tuple(node.inputs),
            attrs=attrs_copy,
            type=node.type,
        )
        if node.op == "input":
            out.inputs.append(name)
    out.outputs = list(graph.outputs)
    return out


def _cse_key(node: Node) -> tuple[Any, ...] | None:
    """Return a canonical value-numbering key for ``node``, or ``None`` if unmergeable.

    Commutative operations canonicalize operand order so ``add(a, b)`` and
    ``add(b, a)`` share the same key.

    Args:
        node: SSA node whose inputs have already been remapped.

    Returns:
        Hashable tuple key, or ``None`` for ``input`` nodes.
    """
    if node.op == "input":
        return None
    if node.op == "const":
        return ("const", _const_key(node))
    inputs = tuple(sorted(node.inputs)) if node.op in COMMUTATIVE_OPS else tuple(node.inputs)
    semantic_keys = ("dim", "keepdim", "shape", "dims", "starts", "stops", "steps")
    attrs_items = tuple(
        (k, tuple(v) if isinstance(v, list) else v)
        for k in semantic_keys
        if k in node.attrs
        for v in (node.attrs[k],)
    )
    return (node.op, inputs, attrs_items)


def eliminate_common_subexpressions(graph: Graph) -> Graph:
    """Return a new graph with redundant identical computations merged via value numbering.

    Args:
        graph: Input SSA graph.

    Returns:
        New ``Graph`` where duplicate expressions share a single producer node.
    """
    out = graph.clone()
    seen: dict[tuple[Any, ...], str] = {}
    remap: dict[str, str] = {}
    for name in out.topo_sort():
        node = out.nodes[name]
        node.inputs = tuple(remap.get(inp, inp) for inp in node.inputs)
        key = _cse_key(node)
        if key is None:
            continue
        if key in seen:
            remap[name] = seen[key]
        else:
            seen[key] = name
    out.outputs = [remap.get(o, o) for o in out.outputs]
    return eliminate_dead_code(out)


# ---- Lesson 50: forge-algebraic-simplify ------------------------------------

def _is_scalar_const(node: Node, value: float) -> bool:
    """Return whether ``node`` is a scalar constant equal to ``value``."""
    if node.op != "const":
        return False
    arr = np.asarray(node.attrs["value"])
    if arr.size != 1:
        return False
    v = arr.reshape(-1)[0]
    if isinstance(v, (bool, np.bool_)):
        return False
    return bool(np.isfinite(v) and float(v) == float(value))


def _eval_single_node_via_graph(node: Node, const_inputs: dict[str, np.ndarray]) -> np.ndarray:
    """Evaluate one node whose inputs are all concrete constants using ``eval_graph``."""
    sub = Graph()
    for inp in dict.fromkeys(node.inputs):
        sub.add_const(inp, const_inputs[inp])
    attrs_copy = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in node.attrs.items()}
    sub.add_node(node.name, node.op, node.inputs, attrs_copy, node.type)
    sub.set_outputs([node.name])
    return eval_graph(sub, {})[0]


def fold_constants(graph: Graph) -> Graph:
    """Evaluate subgraphs whose inputs are all constants and replace them with ``const`` nodes.

    Args:
        graph: Input SSA graph.

    Returns:
        New ``Graph`` with constant subgraphs folded and dead intermediates removed.
    """
    out = graph.clone()
    const_vals: dict[str, np.ndarray] = {}
    for name in out.topo_sort():
        node = out.nodes[name]
        if node.op == "const":
            const_vals[name] = np.asarray(node.attrs["value"])
        elif node.op != "input" and node.inputs and all(inp in const_vals for inp in node.inputs):
            val = _eval_single_node_via_graph(node, const_vals)
            dt = (
                "bool"
                if val.dtype == np.bool_
                else "int64"
                if np.issubdtype(val.dtype, np.integer)
                else "float32"
            )
            arr = np.ascontiguousarray(val.astype(DTYPE_TO_NP[dt], copy=False))
            out.nodes[name] = Node(
                name=name,
                op="const",
                inputs=(),
                attrs={"value": arr},
                type=TensorType.contiguous(arr.shape, dt),
            )
            const_vals[name] = arr
    return eliminate_dead_code(out)


def _simplify_once(graph: Graph, *, assume_finite: bool = False) -> tuple[Graph, bool]:
    """Run a single algebraic simplification sweep over ``graph``.

    Args:
        graph: Input SSA graph (types should be inferred).
        assume_finite: When ``True``, enables IEEE-unsafe finite-only rewrites
            such as ``x * 0 -> 0`` and ``x - x -> 0``.

    Returns:
        Tuple ``(new_graph, changed)`` indicating whether any rewrite fired.
    """
    out = graph.clone()
    changed = False

    def _same_shape_dtype(a_name: str, b_name: str) -> bool:
        ta = out.nodes[a_name].type
        tb = out.nodes[b_name].type
        if ta is None or tb is None:
            return True
        return ta.shape == tb.shape and ta.dtype == tb.dtype

    for name in out.topo_sort():
        if name not in out.nodes:
            continue
        node = out.nodes[name]
        op = node.op

        if op == "add":
            a, b = node.inputs
            if _is_scalar_const(out.nodes[b], 0.0) and _same_shape_dtype(a, name):
                replace_all_uses(out, name, a)
                changed = True
            elif _is_scalar_const(out.nodes[a], 0.0) and _same_shape_dtype(b, name):
                replace_all_uses(out, name, b)
                changed = True

        elif op == "sub":
            a, b = node.inputs
            if _is_scalar_const(out.nodes[b], 0.0) and _same_shape_dtype(a, name):
                replace_all_uses(out, name, a)
                changed = True
            elif assume_finite and a == b and node.type is not None:
                arr = np.zeros(node.type.shape, dtype=DTYPE_TO_NP[node.type.dtype])
                out.nodes[name] = Node(name, "const", (), {"value": arr}, node.type)
                changed = True

        elif op == "mul":
            a, b = node.inputs
            if _is_scalar_const(out.nodes[b], 1.0) and _same_shape_dtype(a, name):
                replace_all_uses(out, name, a)
                changed = True
            elif _is_scalar_const(out.nodes[a], 1.0) and _same_shape_dtype(b, name):
                replace_all_uses(out, name, b)
                changed = True
            elif assume_finite and (
                _is_scalar_const(out.nodes[a], 0.0) or _is_scalar_const(out.nodes[b], 0.0)
            ) and node.type is not None:
                arr = np.zeros(node.type.shape, dtype=DTYPE_TO_NP[node.type.dtype])
                out.nodes[name] = Node(name, "const", (), {"value": arr}, node.type)
                changed = True

        elif op in ("div", "pow"):
            a, b = node.inputs
            if _is_scalar_const(out.nodes[b], 1.0) and _same_shape_dtype(a, name):
                replace_all_uses(out, name, a)
                changed = True

        elif op == "neg":
            src = out.nodes[node.inputs[0]]
            if src.op == "neg":
                replace_all_uses(out, name, src.inputs[0])
                changed = True

        elif op == "reshape":
            src = out.nodes[node.inputs[0]]
            if src.type is not None and node.type is not None and src.type.shape == node.type.shape:
                replace_all_uses(out, name, src.name)
                changed = True
            elif src.op == "reshape":
                node.inputs = src.inputs
                changed = True

        elif op == "permute":
            src = out.nodes[node.inputs[0]]
            dims = tuple(node.attrs["dims"])
            if dims == tuple(range(len(dims))):
                replace_all_uses(out, name, src.name)
                changed = True
            elif src.op == "permute":
                src_dims = tuple(src.attrs["dims"])
                composed = tuple(src_dims[d] for d in dims)
                node.inputs = src.inputs
                node.attrs["dims"] = composed
                changed = True

        elif op == "expand":
            src = out.nodes[node.inputs[0]]
            if src.type is not None and node.type is not None and src.type.shape == node.type.shape:
                replace_all_uses(out, name, src.name)
                changed = True

        elif op == "contiguous":
            src = out.nodes[node.inputs[0]]
            if src.op == "contiguous":
                replace_all_uses(out, name, src.name)
                changed = True

    return eliminate_dead_code(out), changed


def simplify_algebra(
    graph: Graph,
    *,
    assume_finite: bool = False,
    max_iters: int = 16,
) -> Graph:
    """Iteratively run constant folding, algebraic rewrites, CSE, and DCE to fixed point.

    Args:
        graph: Input SSA graph.
        assume_finite: When ``True``, allows finite-only folds ``x * 0 -> 0``
            and ``x - x -> 0`` (disabled by default to preserve IEEE NaN/Inf).
        max_iters: Maximum fixed-point iterations.

    Returns:
        Simplified ``Graph`` semantically equivalent to ``graph``.
    """
    cur = graph.clone()
    if all(cur.nodes[inp].type is not None for inp in cur.inputs):
        cur = infer_types(cur)
    for _ in range(max_iters):
        before_sig = [
            (n.name, n.op, n.inputs) for n in cur.nodes.values()
        ]
        cur = fold_constants(cur)
        cur, changed = _simplify_once(cur, assume_finite=assume_finite)
        cur = eliminate_common_subexpressions(cur)
        if all(cur.nodes[inp].type is not None for inp in cur.inputs):
            cur = infer_types(cur)
        after_sig = [
            (n.name, n.op, n.inputs) for n in cur.nodes.values()
        ]
        if not changed and after_sig == before_sig:
            break
    return cur


# ---- Lesson 60: forge-view-folding ------------------------------------------

@dataclass(frozen=True)
class ViewDescriptor:
    """Zero-copy strided view over an underlying flat storage buffer."""

    offset: int
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    dtype: str = "float32"

    @classmethod
    def contiguous(cls, shape: tuple[int, ...], dtype: str = "float32") -> ViewDescriptor:
        """Create a zero-offset contiguous ``ViewDescriptor`` for ``shape``."""
        sh = tuple(int(d) for d in shape)
        return cls(offset=0, shape=sh, strides=contiguous_strides(sh), dtype=dtype)

    @property
    def numel(self) -> int:
        """Total number of logical elements addressed by this view."""
        return math.prod(self.shape) if self.shape else 1

    def is_contiguous(self) -> bool:
        """Return whether this view traverses storage in unit-stride row-major order.

        Returns:
            ``True`` if row-major contiguous (ignoring size-1 axes or empty views),
            ``False`` otherwise.
        """
        if self.numel == 0:
            return True
        expected = 1
        for size, stride in zip(reversed(self.shape), reversed(self.strides)):
            if size == 1:
                continue
            if stride != expected:
                return False
            expected *= size
        return True

    def coalesce_axes(self) -> ViewDescriptor:
        """Drop size-1 axes and merge adjacent axes that are contiguous in storage.

        Returns:
            A simplified ``ViewDescriptor`` representing the same flat element
            sequence with minimal rank.
        """
        if self.numel == 0:
            return ViewDescriptor(self.offset, (0,), (1,), self.dtype)
        if not self.shape:
            return self
        dims: list[tuple[int, int]] = []
        for size, stride in zip(self.shape, self.strides):
            if size == 1:
                continue
            if dims and dims[-1][1] == size * stride:
                prev_sz, _ = dims[-1]
                dims[-1] = (prev_sz * size, stride)
            else:
                dims.append((size, stride))
        if not dims:
            return ViewDescriptor(self.offset, (1,), (1,), self.dtype)
        return ViewDescriptor(
            offset=self.offset,
            shape=tuple(s for s, _ in dims),
            strides=tuple(st for _, st in dims),
            dtype=self.dtype,
        )

    def compose_permute(self, dims: tuple[int, ...]) -> ViewDescriptor:
        """Compose a dimension permutation onto this view without copying data.

        Args:
            dims: Permutation of ``range(len(self.shape))``.

        Returns:
            Composed ``ViewDescriptor``.

        Raises:
            ShapeError: If ``dims`` is not a valid permutation for this view.
        """
        ndim = len(self.shape)
        if len(dims) != ndim:
            raise ShapeError(f"permute dims {dims} mismatch rank {ndim}")
        norm = tuple(d if d >= 0 else ndim + d for d in dims)
        if sorted(norm) != list(range(ndim)):
            raise ShapeError(f"invalid permute dims {dims}")
        return ViewDescriptor(
            offset=self.offset,
            shape=tuple(self.shape[d] for d in norm),
            strides=tuple(self.strides[d] for d in norm),
            dtype=self.dtype,
        )

    def compose_slice(
        self,
        starts: tuple[int, ...],
        stops: tuple[int, ...],
        steps: tuple[int, ...],
    ) -> ViewDescriptor:
        """Compose a multi-axis slice onto this view without copying data.

        Args:
            starts: Per-axis start indices.
            stops: Per-axis stop indices.
            steps: Per-axis positive step values.

        Returns:
            Composed ``ViewDescriptor`` with updated offset, shape, and strides.

        Raises:
            ShapeError: If ranks mismatch or any step is non-positive.
        """
        ndim = len(self.shape)
        if not (len(starts) == len(stops) == len(steps) == ndim):
            raise ShapeError(f"slice rank mismatch for view shape {self.shape}")
        offset = self.offset
        new_shape: list[int] = []
        new_strides: list[int] = []
        for size, stride, st, sp, step in zip(self.shape, self.strides, starts, stops, steps):
            if step <= 0:
                raise ShapeError(f"slice step must be positive, got {step}")
            s_norm, e_norm, step_norm = slice(st, sp, step).indices(size)
            length = max(0, (e_norm - s_norm + step_norm - 1) // step_norm)
            offset += s_norm * stride
            new_shape.append(length)
            new_strides.append(stride * step_norm)
        return ViewDescriptor(offset, tuple(new_shape), tuple(new_strides), self.dtype)

    def compose_expand(self, target_shape: tuple[int, ...]) -> ViewDescriptor:
        """Compose a broadcast expansion onto this view using stride-0 axes.

        Args:
            target_shape: Target expanded shape (``-1`` keeps existing axis size).

        Returns:
            Composed ``ViewDescriptor`` with stride 0 on expanded/prepended axes.

        Raises:
            ShapeError: If ``target_shape`` cannot expand from ``self.shape``.
        """
        if len(target_shape) < len(self.shape):
            raise ShapeError(f"cannot expand {self.shape} to lower rank {target_shape}")
        pad = len(target_shape) - len(self.shape)
        new_shape: list[int] = []
        new_strides: list[int] = []
        for i, td in enumerate(target_shape):
            if i < pad:
                if td < 0:
                    raise ShapeError(f"invalid -1 in prepended expand dim {target_shape}")
                new_shape.append(int(td))
                new_strides.append(0)
            else:
                sd = self.shape[i - pad]
                st = self.strides[i - pad]
                if td < -1:
                    raise ShapeError(f"invalid expand dim {td} in {target_shape}")
                if td == -1 or td == sd:
                    new_shape.append(sd)
                    new_strides.append(st)
                elif sd == 1:
                    new_shape.append(int(td))
                    new_strides.append(0)
                else:
                    raise ShapeError(f"cannot expand axis {sd} to {td}")
        return ViewDescriptor(self.offset, tuple(new_shape), tuple(new_strides), self.dtype)

    def try_compose_reshape(self, target_shape: tuple[int, ...]) -> ViewDescriptor | None:
        """Attempt to express ``reshape(target_shape)`` as a zero-copy strided view.

        Args:
            target_shape: Target shape tuple (may include one ``-1``).

        Returns:
            A composed ``ViewDescriptor`` if the reshape is valid without copying,
            or ``None`` if it crosses a non-contiguous stride boundary.

        Raises:
            ShapeError: If ``target_shape`` has an incompatible element count.
        """
        raw = list(target_shape)
        neg = [i for i, d in enumerate(raw) if d < 0]
        if len(neg) > 1 or any(d < -1 for d in raw):
            raise ShapeError(f"invalid reshape target {target_shape}")
        if neg:
            known = math.prod(d for d in raw if d != -1)
            if known == 0 or self.numel % known != 0:
                raise ShapeError(f"cannot reshape {self.shape} to {target_shape}")
            raw[neg[0]] = self.numel // known
        new_shape = tuple(int(d) for d in raw)
        if math.prod(new_shape) != self.numel:
            raise ShapeError(f"cannot reshape {self.shape} to {new_shape}")
        if self.numel == 0:
            return ViewDescriptor(self.offset, new_shape, contiguous_strides(new_shape), self.dtype)
        if not new_shape:
            return ViewDescriptor(self.offset, (), (), self.dtype)

        coalesced = self.coalesce_axes()
        chunks = list(zip(coalesced.shape, coalesced.strides))
        # Special case: all-ones view coalesced to (1, 1)
        if self.numel == 1:
            return ViewDescriptor(self.offset, new_shape, (1,) * len(new_shape), self.dtype)

        new_strides = [0] * len(new_shape)
        c_idx = 0
        c_rem, c_stride = chunks[0]
        group: list[int] = []

        for i, dim in enumerate(new_shape):
            if dim == 1:
                continue
            if c_idx >= len(chunks) or c_rem % dim != 0:
                return None
            group.append(i)
            c_rem //= dim
            if c_rem == 1:
                st = c_stride
                for idx in reversed(group):
                    new_strides[idx] = st
                    st *= new_shape[idx]
                group = []
                c_idx += 1
                if c_idx < len(chunks):
                    c_rem, c_stride = chunks[c_idx]

        if group or c_idx != len(chunks):
            return None

        # Assign valid strides to size-1 axes (conventionally trailing product)
        last_stride = 1
        for i in range(len(new_shape) - 1, -1, -1):
            if new_shape[i] == 1:
                new_strides[i] = last_stride
            else:
                last_stride = new_strides[i] * new_shape[i]
        return ViewDescriptor(self.offset, new_shape, tuple(new_strides), self.dtype)


def fold_views(graph: Graph) -> Graph:
    """Fold view chains into ``ViewDescriptor`` metadata with minimal ``contiguous`` copies.

    Redundant ``contiguous`` nodes on already-contiguous zero-offset views are
    removed. A ``contiguous`` copy node is inserted before any ``reshape`` that
    cannot be expressed as a zero-copy view. Every node in the returned graph
    carries ``attrs["view"]`` and ``attrs["view_root"]``.

    Args:
        graph: Typed SSA graph.

    Returns:
        New ``Graph`` with folded view metadata and minimal ``contiguous`` nodes.
    """
    src = infer_types(graph.clone())
    out = Graph()
    remap: dict[str, str] = {}
    views: dict[str, ViewDescriptor] = {}
    roots: dict[str, str] = {}
    copy_counter = 0

    for name in src.topo_sort():
        node = src.nodes[name]
        op = node.op
        mapped_inputs = tuple(remap.get(inp, inp) for inp in node.inputs)
        attrs = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in node.attrs.items()}

        if op == "input":
            assert node.type is not None
            vd = ViewDescriptor.contiguous(node.type.shape, node.type.dtype)
            attrs["view"] = vd
            attrs["view_root"] = name
            out.nodes[name] = Node(name, op, (), attrs, node.type)
            out.inputs.append(name)
            views[name] = vd
            roots[name] = name

        elif op == "const":
            assert node.type is not None
            vd = ViewDescriptor.contiguous(node.type.shape, node.type.dtype)
            attrs["view"] = vd
            attrs["view_root"] = name
            out.nodes[name] = Node(name, op, (), attrs, node.type)
            views[name] = vd
            roots[name] = name

        elif op == "contiguous":
            inp = mapped_inputs[0]
            in_view = views[inp]
            if in_view.is_contiguous() and in_view.offset == 0:
                remap[name] = inp
            else:
                assert node.type is not None
                vd = ViewDescriptor.contiguous(node.type.shape, node.type.dtype)
                attrs["view"] = vd
                attrs["view_root"] = name
                attrs["source_view"] = in_view
                attrs["source_root"] = roots[inp]
                out.nodes[name] = Node(name, "contiguous", (inp,), attrs, node.type)
                views[name] = vd
                roots[name] = name

        elif op in VIEW_OPS:
            inp = mapped_inputs[0]
            in_view = views[inp]
            in_root = roots[inp]
            if op == "permute":
                vd = in_view.compose_permute(tuple(attrs["dims"]))
                attrs["view"] = vd
                attrs["view_root"] = in_root
                out.nodes[name] = Node(
                    name, op, (inp,), attrs, TensorType(vd.shape, vd.strides, vd.dtype)
                )
                views[name] = vd
                roots[name] = in_root
            elif op == "slice":
                vd = in_view.compose_slice(
                    tuple(attrs["starts"]), tuple(attrs["stops"]), tuple(attrs["steps"])
                )
                attrs["view"] = vd
                attrs["view_root"] = in_root
                out.nodes[name] = Node(
                    name, op, (inp,), attrs, TensorType(vd.shape, vd.strides, vd.dtype)
                )
                views[name] = vd
                roots[name] = in_root
            elif op == "expand":
                vd = in_view.compose_expand(tuple(attrs["shape"]))
                attrs["view"] = vd
                attrs["view_root"] = in_root
                out.nodes[name] = Node(
                    name, op, (inp,), attrs, TensorType(vd.shape, vd.strides, vd.dtype)
                )
                views[name] = vd
                roots[name] = in_root
            elif op == "reshape":
                composed = in_view.try_compose_reshape(tuple(attrs["shape"]))
                if composed is not None:
                    attrs["view"] = composed
                    attrs["view_root"] = in_root
                    out.nodes[name] = Node(
                        name,
                        op,
                        (inp,),
                        attrs,
                        TensorType(composed.shape, composed.strides, composed.dtype),
                    )
                    views[name] = composed
                    roots[name] = in_root
                else:
                    copy_name = f"{name}_contig_{copy_counter}"
                    while copy_name in out.nodes or copy_name in src.nodes:
                        copy_counter += 1
                        copy_name = f"{name}_contig_{copy_counter}"
                    copy_counter += 1
                    copy_vd = ViewDescriptor.contiguous(in_view.shape, in_view.dtype)
                    copy_type = TensorType.contiguous(in_view.shape, in_view.dtype)
                    out.nodes[copy_name] = Node(
                        copy_name,
                        "contiguous",
                        (inp,),
                        {
                            "view": copy_vd,
                            "view_root": copy_name,
                            "source_view": in_view,
                            "source_root": in_root,
                        },
                        copy_type,
                    )
                    views[copy_name] = copy_vd
                    roots[copy_name] = copy_name
                    reshaped = copy_vd.try_compose_reshape(tuple(attrs["shape"]))
                    assert reshaped is not None
                    attrs["view"] = reshaped
                    attrs["view_root"] = copy_name
                    out.nodes[name] = Node(
                        name,
                        op,
                        (copy_name,),
                        attrs,
                        TensorType(reshaped.shape, reshaped.strides, reshaped.dtype),
                    )
                    views[name] = reshaped
                    roots[name] = copy_name

        else:
            assert node.type is not None
            vd = ViewDescriptor.contiguous(node.type.shape, node.type.dtype)
            attrs["view"] = vd
            attrs["view_root"] = name
            out.nodes[name] = Node(name, op, mapped_inputs, attrs, node.type)
            views[name] = vd
            roots[name] = name

    out.outputs = [remap.get(o, o) for o in src.outputs]
    return out


# ---- Lesson 70: forge-symbolic-shapes ---------------------------------------

@dataclass(frozen=True)
class Guard:
    """Runtime shape constraint recorded during symbolic shape propagation."""

    expr: str
    symbol: str
    op: str
    value: int
    rhs_symbol: str | None = None

    def check(self, bindings: dict[str, int]) -> bool:
        """Evaluate this guard against concrete symbol-to-integer ``bindings``."""
        if self.symbol not in bindings:
            return False
        if self.rhs_symbol is not None and self.rhs_symbol not in bindings:
            return False
        lhs = bindings[self.symbol]
        rhs = bindings[self.rhs_symbol] if self.rhs_symbol is not None else self.value
        if self.op == "==":
            return lhs == rhs
        if self.op == ">=":
            return lhs >= rhs
        if self.op == "<=":
            return lhs <= rhs
        if self.op == "!=":
            return lhs != rhs
        raise ShapeError(f"unsupported guard op {self.op!r}")


@dataclass(frozen=True)
class SymDim:
    """Linear symbolic dimension expression ``coeff * symbol + const``.

    When ``symbol`` is ``None`` (or ``coeff == 0``), represents the concrete
    integer ``const``.
    """

    symbol: str | None = None
    coeff: int = 1
    const: int = 0

    @classmethod
    def concrete(cls, value: int) -> SymDim:
        """Construct a concrete integer ``SymDim``."""
        return cls(symbol=None, coeff=0, const=int(value))

    @property
    def is_concrete(self) -> bool:
        """Whether this dimension has no symbolic variable."""
        return self.symbol is None or self.coeff == 0

    def eval(self, bindings: dict[str, int]) -> int:
        """Evaluate this dimension expression using ``bindings``.

        Args:
            bindings: Mapping from symbol name to concrete integer extent.

        Returns:
            Concrete integer dimension value.

        Raises:
            ShapeError: If the symbol is missing from ``bindings``.
        """
        if self.is_concrete:
            return self.const
        assert self.symbol is not None
        if self.symbol not in bindings:
            raise ShapeError(f"missing binding for symbol {self.symbol!r}")
        return self.coeff * bindings[self.symbol] + self.const

    def __add__(self, other: int | SymDim) -> SymDim:
        """Add an integer offset or a compatible ``SymDim`` to this dimension.

        Raises:
            ShapeError: If adding two non-concrete dimensions with distinct symbols.
        """
        if isinstance(other, int):
            return SymDim(self.symbol, self.coeff, self.const + other)
        if self.is_concrete:
            return SymDim(other.symbol, other.coeff, self.const + other.const)
        if other.is_concrete:
            return SymDim(self.symbol, self.coeff, self.const + other.const)
        if self.symbol == other.symbol:
            new_coeff = self.coeff + other.coeff
            if new_coeff == 0:
                return SymDim.concrete(self.const + other.const)
            return SymDim(self.symbol, new_coeff, self.const + other.const)
        raise ShapeError(f"cannot add distinct symbolic dims {self} and {other}")

    def __mul__(self, factor: int) -> SymDim:
        """Scale this dimension by an integer ``factor``.

        Raises:
            ShapeError: If ``factor`` is not an ``int``.
        """
        if not isinstance(factor, int):
            raise ShapeError(f"SymDim can only be scaled by int, got {type(factor).__name__}")
        if factor == 0 or self.is_concrete:
            return SymDim.concrete(self.const * factor)
        return SymDim(self.symbol, self.coeff * factor, self.const * factor)

    def __str__(self) -> str:
        if self.is_concrete:
            return str(self.const)
        base = self.symbol if self.coeff == 1 else f"{self.coeff}*{self.symbol}"
        if self.const == 0:
            return str(base)
        return f"{base} + {self.const}" if self.const > 0 else f"{base} - {-self.const}"


class ShapeEnv:
    """Symbolic shape environment implementing PyTorch's 0/1 specialization guards."""

    def __init__(self) -> None:
        self.guards: list[Guard] = []
        self.hints: dict[str, int] = {}
        self._guard_keys: set[tuple[str, str, int, str | None]] = set()

    def _add_guard(
        self, symbol: str, op: str, value: int, rhs_symbol: str | None = None
    ) -> None:
        key = (symbol, op, value, rhs_symbol)
        if key in self._guard_keys:
            return
        self._guard_keys.add(key)
        rhs = rhs_symbol if rhs_symbol is not None else str(value)
        self.guards.append(Guard(f"{symbol} {op} {rhs}", symbol, op, value, rhs_symbol))

    def bind_dim(self, name: str, val: int) -> int | SymDim:
        """Bind a runtime dimension ``val`` under PyTorch's 0/1 specialization rule.

        Values ``0`` and ``1`` specialize to concrete ``int`` with equality
        guards (``name == 0`` or ``name == 1``). Values ``>= 2`` return a
        symbolic ``SymDim(name, 1, 0)`` guarded by ``name >= 2``.

        Args:
            name: Symbol name for this dimension.
            val: Concrete example integer extent.

        Returns:
            Concrete ``0`` or ``1``, or ``SymDim(name, 1, 0)``.

        Raises:
            ShapeError: If ``val < 0``.
        """
        if val < 0:
            raise ShapeError(f"negative dimension {val} for {name!r}")
        self.hints[name] = int(val)
        if val == 0:
            self._add_guard(name, "==", 0)
            return 0
        if val == 1:
            self._add_guard(name, "==", 1)
            return 1
        self._add_guard(name, ">=", 2)
        return SymDim(symbol=name, coeff=1, const=0)

    def bind_shape(self, prefix: str, shape: tuple[int, ...]) -> tuple[int | SymDim, ...]:
        """Bind every axis of ``shape`` using symbol names ``f"{prefix}_{i}"``.

        Args:
            prefix: Input tensor name prefix.
            shape: Concrete example shape tuple.

        Returns:
            Tuple of concrete ``int`` (0 or 1) and ``SymDim`` entries.
        """
        return tuple(self.bind_dim(f"{prefix}_{i}", d) for i, d in enumerate(shape))

    def require_equal(self, a: int | SymDim, b: int | SymDim) -> int | SymDim:
        """Assert two concrete or symbolic dimensions are equal and record any needed guard.

        Args:
            a: First dimension (``int`` or ``SymDim``).
            b: Second dimension (``int`` or ``SymDim``).

        Returns:
            Unified dimension (concrete ``int`` if either side is concrete).

        Raises:
            ShapeError: If the two dimensions have incompatible example values.
        """
        a_conc = a if isinstance(a, int) else (a.const if a.is_concrete else None)
        b_conc = b if isinstance(b, int) else (b.const if b.is_concrete else None)
        if a_conc is not None and b_conc is not None:
            if a_conc != b_conc:
                raise ShapeError(f"dimension mismatch: {a_conc} != {b_conc}")
            return a_conc
        if a_conc is not None and isinstance(b, SymDim):
            val = b.eval(self.hints)
            if val != a_conc:
                raise ShapeError(f"symbolic dim {b}={val} != {a_conc}")
            if b.symbol is not None and b.coeff == 1 and b.const == 0:
                self._add_guard(b.symbol, "==", a_conc)
            return a_conc
        if b_conc is not None and isinstance(a, SymDim):
            return self.require_equal(b, a)
        assert isinstance(a, SymDim) and isinstance(b, SymDim)
        if a == b:
            return a
        va, vb = a.eval(self.hints), b.eval(self.hints)
        if va != vb:
            raise ShapeError(f"symbolic dim mismatch: {a}={va} vs {b}={vb}")
        if (
            a.symbol is not None
            and b.symbol is not None
            and a.coeff == 1
            and b.coeff == 1
            and a.const == 0
            and b.const == 0
        ):
            self._add_guard(a.symbol, "==", 0, rhs_symbol=b.symbol)
        return a


def infer_symbolic_shapes(
    graph: Graph,
    env: ShapeEnv,
) -> dict[str, tuple[int | SymDim, ...]]:
    """Propagate symbolic shapes through ``graph``, recording guards in ``env``.

    Runtime inputs (``is_weight=False``) are bound via ``env.bind_shape``;
    immutable weights and constants keep concrete integer shapes.

    Args:
        graph: Typed SSA graph.
        env: ``ShapeEnv`` collecting specialization and equality guards.

    Returns:
        Mapping from node name to its symbolic shape tuple.

    Raises:
        ShapeError: If shapes are incompatible.
    """
    graph.validate()
    sym_shapes: dict[str, tuple[int | SymDim, ...]] = {}

    def _hint(d: int | SymDim) -> int:
        return d if isinstance(d, int) else d.eval(env.hints)

    def _broadcast_sym(
        sa: tuple[int | SymDim, ...], sb: tuple[int | SymDim, ...]
    ) -> tuple[int | SymDim, ...]:
        n = max(len(sa), len(sb))
        pa: tuple[int | SymDim, ...] = (1,) * (n - len(sa)) + sa
        pb: tuple[int | SymDim, ...] = (1,) * (n - len(sb)) + sb
        out: list[int | SymDim] = []
        for da, db in zip(pa, pb):
            if da == 1:
                out.append(db)
            elif db == 1:
                out.append(da)
            else:
                out.append(env.require_equal(da, db))
        return tuple(out)

    for name in graph.topo_sort():
        node = graph.nodes[name]
        op = node.op
        if op == "input":
            if node.type is None:
                raise ShapeError(f"input {name!r} has no TensorType")
            if node.attrs.get("is_weight", False):
                sym_shapes[name] = node.type.shape
            else:
                sym_shapes[name] = env.bind_shape(name, node.type.shape)
        elif op == "const":
            assert node.type is not None
            sym_shapes[name] = node.type.shape
        elif op in UNARY_OPS or op == "contiguous":
            sym_shapes[name] = sym_shapes[node.inputs[0]]
        elif op in BINARY_OPS:
            sym_shapes[name] = _broadcast_sym(
                sym_shapes[node.inputs[0]], sym_shapes[node.inputs[1]]
            )
        elif op == "where":
            s0 = _broadcast_sym(sym_shapes[node.inputs[1]], sym_shapes[node.inputs[2]])
            sym_shapes[name] = _broadcast_sym(sym_shapes[node.inputs[0]], s0)
        elif op in REDUCE_OPS:
            in_s = sym_shapes[node.inputs[0]]
            dim = node.attrs.get("dim", None)
            keepdim = bool(node.attrs.get("keepdim", False))
            if dim is None:
                sym_shapes[name] = (1,) * len(in_s) if keepdim else ()
            else:
                dims = (dim,) if isinstance(dim, int) else tuple(dim)
                norm = {d if d >= 0 else len(in_s) + d for d in dims}
                out_s: list[int | SymDim] = []
                for i, d in enumerate(in_s):
                    if i in norm:
                        if keepdim:
                            out_s.append(1)
                    else:
                        out_s.append(d)
                sym_shapes[name] = tuple(out_s)
        elif op == "matmul":
            sa, sb = sym_shapes[node.inputs[0]], sym_shapes[node.inputs[1]]
            env.require_equal(sa[-1], sb[-2])
            batch = _broadcast_sym(sa[:-2], sb[:-2])
            sym_shapes[name] = (*batch, sa[-2], sb[-1])
        elif op == "permute":
            in_s = sym_shapes[node.inputs[0]]
            dims = tuple(node.attrs["dims"])
            sym_shapes[name] = tuple(in_s[d] for d in dims)
        elif op in ("reshape", "expand"):
            in_s = sym_shapes[node.inputs[0]]
            sym_spec = node.attrs.get("sym_shape")
            if sym_spec is not None:
                resolved: list[int | SymDim] = []
                for item in sym_spec:
                    if isinstance(item, tuple):
                        inp_name, axis = item
                        resolved.append(sym_shapes[inp_name][axis])
                    elif item == -1:
                        resolved.append(-1)
                    else:
                        resolved.append(int(item))
                if -1 in resolved:
                    idx = resolved.index(-1)
                    in_numel = math.prod(_hint(d) for d in in_s)
                    known = math.prod(_hint(d) for d in resolved if d != -1)
                    resolved[idx] = in_numel // known
                sym_shapes[name] = tuple(resolved)
            else:
                assert node.type is not None
                # Match single symbolic axis if concrete shape matches hints
                target = list(node.type.shape)
                out_s2: list[int | SymDim] = []
                sym_pool = [d for d in in_s if isinstance(d, SymDim)]
                used_syms: set[str] = set()
                for td in target:
                    matched: int | SymDim = td
                    for sd in sym_pool:
                        if sd.symbol not in used_syms and _hint(sd) == td:
                            matched = sd
                            if sd.symbol is not None:
                                used_syms.add(sd.symbol)
                            break
                    out_s2.append(matched)
                sym_shapes[name] = tuple(out_s2)
        elif op == "slice":
            in_s = sym_shapes[node.inputs[0]]
            sym_stops = node.attrs.get("sym_stops")
            if sym_stops is not None:
                starts = node.attrs["starts"]
                steps = node.attrs["steps"]
                out_sl: list[int | SymDim] = []
                for st, sp_item, step in zip(starts, sym_stops, steps):
                    if isinstance(sp_item, tuple) and st == 0 and step == 1:
                        inp_name, axis = sp_item
                        out_sl.append(sym_shapes[inp_name][axis])
                    else:
                        sp_v = (
                            _hint(sym_shapes[sp_item[0]][sp_item[1]])
                            if isinstance(sp_item, tuple)
                            else int(sp_item)
                        )
                        out_sl.append(max(0, (sp_v - st + step - 1) // step))
                sym_shapes[name] = tuple(out_sl)
            else:
                assert node.type is not None
                sym_shapes[name] = node.type.shape
        else:
            assert node.type is not None
            sym_shapes[name] = node.type.shape
    return sym_shapes


def check_guards(
    guards: list[Guard],
    runtime_shapes: dict[str, int] | dict[str, tuple[int, ...]],
) -> bool:
    """Return ``True`` if every guard in ``guards`` holds for ``runtime_shapes``.

    Args:
        guards: List of ``Guard`` objects recorded by ``ShapeEnv``.
        runtime_shapes: Either a flat mapping ``{symbol: int}`` or a tensor
            shape mapping ``{input_name: shape_tuple}`` (expanded to
            ``f"{input_name}_{i}": dim``).

    Returns:
        ``True`` if all guards pass, ``False`` otherwise.
    """
    bindings: dict[str, int] = {}
    for k, v in runtime_shapes.items():
        if isinstance(v, (tuple, list)):
            for i, d in enumerate(v):
                bindings[f"{k}_{i}"] = int(d)
        else:
            bindings[k] = int(v)
    return all(g.check(bindings) for g in guards)


# ---- Lesson 80: forge-mincut-partition --------------------------------------

def edmonds_karp(
    capacities: dict[str, dict[str, float]],
    source: str,
    sink: str,
) -> tuple[float, set[str]]:
    """Compute maximum s-t flow and the minimum-cut source side via Edmonds-Karp.

    Args:
        capacities: Adjacency map ``capacities[u][v] = cap`` with non-negative
            capacities (``math.inf`` allowed).
        source: Source vertex name.
        sink: Sink vertex name.

    Returns:
        Tuple ``(max_flow, source_side)`` where ``source_side`` is the set of
        vertices reachable from ``source`` in the final residual graph.
    """
    residual: dict[str, dict[str, float]] = {}
    for u, nbrs in capacities.items():
        residual.setdefault(u, {})
        for v, cap in nbrs.items():
            residual.setdefault(v, {})
            residual[u][v] = residual[u].get(v, 0.0) + float(cap)
            residual[v].setdefault(u, 0.0)
    residual.setdefault(source, {})
    residual.setdefault(sink, {})

    total_flow = 0.0
    while True:
        parent: dict[str, str | None] = {source: None}
        queue: deque[str] = deque([source])
        while queue and sink not in parent:
            u = queue.popleft()
            for v, cap in residual[u].items():
                if v not in parent and cap > 0.0:
                    parent[v] = u
                    queue.append(v)
        if sink not in parent:
            break
        bottleneck = math.inf
        cur = sink
        while cur != source:
            prev = parent[cur]
            assert prev is not None
            bottleneck = min(bottleneck, residual[prev][cur])
            cur = prev
        if math.isinf(bottleneck):
            total_flow = math.inf
            break
        cur = sink
        while cur != source:
            prev = parent[cur]
            assert prev is not None
            residual[prev][cur] -= bottleneck
            residual[cur][prev] += bottleneck
            cur = prev
        total_flow += bottleneck

    reachable: set[str] = {source}
    queue = deque([source])
    while queue:
        u = queue.popleft()
        for v, cap in residual[u].items():
            if v not in reachable and cap > 0.0:
                reachable.add(v)
                queue.append(v)
    return total_flow, reachable


def _find_tangent_closure(graph: Graph, tangent_inputs: set[str]) -> set[str]:
    """Return all nodes reachable forward from ``tangent_inputs`` in ``graph``.

    Args:
        graph: Joint forward-backward SSA graph.
        tangent_inputs: Set of gradient/tangent input node names.

    Returns:
        Set of node names that depend on any tangent input and must run in backward.
    """
    closure: set[str] = set(tangent_inputs)
    for name in graph.topo_sort():
        if name in closure:
            continue
        if any(inp in closure for inp in graph.nodes[name].inputs):
            closure.add(name)
    return closure


def _node_save_cost(node: Node) -> float:
    """Return the min-cut edge weight for saving ``node`` across the fwd/bwd boundary.

    Args:
        node: Typed SSA node in the joint graph.

    Returns:
        ``0.0`` for immutable weight inputs and ``const`` nodes, ``math.inf`` for
        zero-copy view ops (always recomputed) and untyped nodes, or
        ``float(node.type.nbytes)`` for activation tensors.
    """
    if node.op == "input" and node.attrs.get("is_weight", False):
        return 0.0
    if node.op == "const":
        return 0.0
    if node.op in VIEW_OPS:
        return math.inf
    if node.type is None:
        return math.inf
    return float(node.type.nbytes)


def _build_partition_flow_graph(
    graph: Graph,
    fwd_inputs: set[str],
    tangent_closure: set[str],
    banned_ops: tuple[str, ...] | set[str],
) -> dict[str, dict[str, float]]:
    """Construct the AOTAutograd split-node flow network for min-cut partitioning.

    Args:
        graph: Typed joint forward-backward graph.
        fwd_inputs: Set of forward input node names.
        tangent_closure: Set of backward-only nodes depending on tangents.
        banned_ops: Op names whose computation cannot be recomputed in backward.

    Returns:
        Directed capacity map with ``"__source__"`` and ``"__sink__"`` vertices.
    """
    source = "__source__"
    sink = "__sink__"
    caps: dict[str, dict[str, float]] = {source: {}, sink: {}}
    banned = set(banned_ops)
    fwd_outputs = {o for o in graph.outputs if o not in tangent_closure}

    def _add_edge(u: str, v: str, cap: float) -> None:
        caps.setdefault(u, {})
        caps.setdefault(v, {})
        caps[u][v] = max(caps[u].get(v, 0.0), cap) if math.isinf(cap) else caps[u].get(v, 0.0) + cap

    for name, node in graph.nodes.items():
        u_in = f"{name}__in"
        u_out = f"{name}__out"
        caps.setdefault(u_in, {})
        caps.setdefault(u_out, {})
        if name in tangent_closure:
            _add_edge(u_in, sink, math.inf)
        else:
            if (
                name in fwd_inputs
                or node.op == "input"
                or node.op == "const"
                or node.op in banned
                or name in fwd_outputs
            ):
                _add_edge(source, u_in, math.inf)
            _add_edge(u_in, u_out, _node_save_cost(node))

    for name, node in graph.nodes.items():
        v_in = f"{name}__in"
        for inp in node.inputs:
            _add_edge(f"{inp}__out", v_in, math.inf)

    return caps


def mincut_partition(
    joint_graph: Graph,
    fwd_inputs: list[str] | set[str],
    tangent_inputs: list[str] | set[str],
    banned_ops: tuple[str, ...] = ("matmul",),
) -> tuple[Graph, Graph, list[str]]:
    """Partition a joint forward-backward graph into ``(fwd_graph, bwd_graph, saved_names)``.

    Uses the AOTAutograd split-node flow graph and Edmonds-Karp max-flow to
    minimize total saved activation bytes while never recomputing ``banned_ops``
    and always recomputing zero-copy views.

    Args:
        joint_graph: Typed joint forward-backward SSA graph.
        fwd_inputs: Forward input node names (activations and weights).
        tangent_inputs: Gradient input node names entering the backward pass.
        banned_ops: Operation names forbidden from recomputation in backward.

    Returns:
        Tuple ``(fwd_graph, bwd_graph, saved_names)`` where ``fwd_graph``
        outputs the forward outputs followed by ``saved_names``, and
        ``bwd_graph`` takes ``saved_names`` and ``tangent_inputs`` to produce
        the backward outputs (recomputing any non-saved forward intermediates).
    """
    typed = infer_types(joint_graph.clone())
    fwd_in_set = set(fwd_inputs)
    tan_in_set = set(tangent_inputs)
    tangent_closure = _find_tangent_closure(typed, tan_in_set)
    caps = _build_partition_flow_graph(typed, fwd_in_set, tangent_closure, banned_ops)
    _, source_side = edmonds_karp(caps, "__source__", "__sink__")

    order = typed.topo_sort()
    fwd_outs = [o for o in typed.outputs if o not in tangent_closure]
    bwd_outs = [o for o in typed.outputs if o in tangent_closure]

    # Cut nodes: X_in is in source_side, X_out is NOT in source_side
    cut_candidates = {
        name
        for name in order
        if name not in tangent_closure
        and f"{name}__in" in source_side
        and f"{name}__out" not in source_side
    }

    # Build backward graph by walking backward from bwd_outs, stopping at saved cuts or tangents
    bwd_needed: set[str] = set()
    bwd_saved_used: set[str] = set()
    stack = list(bwd_outs)
    while stack:
        cur = stack.pop()
        if cur in bwd_needed or cur in bwd_saved_used:
            continue
        if cur in cut_candidates and cur not in tan_in_set:
            bwd_saved_used.add(cur)
            continue
        bwd_needed.add(cur)
        stack.extend(typed.nodes[cur].inputs)

    saved_names = [name for name in order if name in bwd_saved_used]

    # Forward graph computes fwd_outs + saved_names (all non-tangent nodes)
    fwd_graph = Graph()
    for name in order:
        if name in tangent_closure:
            continue
        node = typed.nodes[name]
        attrs = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in node.attrs.items()}
        if node.op == "input":
            fwd_graph.nodes[name] = Node(name, "input", (), attrs, node.type)
            fwd_graph.inputs.append(name)
        else:
            fwd_graph.nodes[name] = Node(name, node.op, tuple(node.inputs), attrs, node.type)
    fwd_graph.set_outputs([*fwd_outs, *saved_names])
    fwd_graph = eliminate_dead_code(fwd_graph)

    # Backward graph takes saved_names + tangent_inputs as inputs and recomputes non-saved nodes
    bwd_graph = Graph()
    for name in saved_names:
        src_node = typed.nodes[name]
        assert src_node.type is not None
        bwd_graph.add_input(
            name,
            shape=src_node.type.shape,
            dtype=src_node.type.dtype,
            is_weight=bool(src_node.attrs.get("is_weight", False)),
        )
    for name in order:
        if name in tan_in_set and name not in bwd_graph:
            src_node = typed.nodes[name]
            assert src_node.type is not None
            bwd_graph.add_input(
                name,
                shape=src_node.type.shape,
                dtype=src_node.type.dtype,
                is_weight=False,
            )
    for name in order:
        if name not in bwd_needed or name in bwd_graph:
            continue
        node = typed.nodes[name]
        attrs = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in node.attrs.items()}
        if node.op == "input":
            bwd_graph.nodes[name] = Node(name, "input", (), attrs, node.type)
            bwd_graph.inputs.append(name)
        else:
            bwd_graph.nodes[name] = Node(name, node.op, tuple(node.inputs), attrs, node.type)
    bwd_graph.set_outputs(bwd_outs)
    bwd_graph = eliminate_dead_code(bwd_graph)

    return fwd_graph, bwd_graph, saved_names


# ---- Lesson 90: forge-fusion-legality ---------------------------------------

class ReachabilityMap:
    """Transitive closure over a directed acyclic graph for fast reachability queries."""

    def __init__(
        self,
        nodes: list[str],
        ancestors_map: dict[str, frozenset[str]],
        descendants_map: dict[str, frozenset[str]],
    ) -> None:
        self.nodes = list(nodes)
        self._ancestors = ancestors_map
        self._descendants = descendants_map

    @classmethod
    def from_graph(cls, graph: Graph) -> ReachabilityMap:
        """Build a ``ReachabilityMap`` from an SSA ``Graph``.

        Args:
            graph: Validated SSA DAG.

        Returns:
            ``ReachabilityMap`` supporting O(1) reachability queries.
        """
        order = graph.topo_sort()
        anc: dict[str, set[str]] = {n: set() for n in order}
        for n in order:
            for inp in graph.nodes[n].inputs:
                anc[n].add(inp)
                anc[n].update(anc[inp])
        desc: dict[str, set[str]] = {n: set() for n in order}
        for n in reversed(order):
            for a in anc[n]:
                desc[a].add(n)
        return cls(
            order,
            {k: frozenset(v) for k, v in anc.items()},
            {k: frozenset(v) for k, v in desc.items()},
        )

    def is_reachable(self, src: str, dst: str) -> bool:
        """Return ``True`` if there is a non-empty directed path from ``src`` to ``dst``.

        Args:
            src: Source node name.
            dst: Destination node name.

        Returns:
            ``True`` iff ``dst`` is strictly reachable from ``src``.
        """
        return dst in self._descendants.get(src, frozenset())

    def ancestors(self, node: str) -> frozenset[str]:
        """Return all strict ancestor nodes that can reach ``node``."""
        return self._ancestors.get(node, frozenset())

    def descendants(self, node: str) -> frozenset[str]:
        """Return all strict descendant nodes reachable from ``node``."""
        return self._descendants.get(node, frozenset())


def can_fuse_clusters(
    graph: Graph,
    cluster_a: set[str],
    cluster_b: set[str],
    reach: ReachabilityMap | None = None,
) -> bool:
    """Check the OpenXLA/TorchInductor acyclicity rule for merging ``cluster_a`` and ``cluster_b``.

    Merging ``cluster_a`` and ``cluster_b`` into one atomic cluster ``U`` is
    legal iff no external node ``X not in U`` lies on a directed path
    ``u ->+ X ->+ v`` with ``u, v in U``.

    Args:
        graph: Validated SSA DAG.
        cluster_a: First non-empty set of node names.
        cluster_b: Second non-empty set of node names.
        reach: Optional precomputed ``ReachabilityMap`` for ``graph``.

    Returns:
        ``True`` if fusing ``cluster_a`` and ``cluster_b`` creates no cycle,
        ``False`` otherwise.
    """
    rmap = reach if reach is not None else ReachabilityMap.from_graph(graph)
    union = set(cluster_a) | set(cluster_b)
    reach_from_u: set[str] = set()
    reach_to_u: set[str] = set()
    for u in union:
        reach_from_u.update(rmap.descendants(u))
        reach_to_u.update(rmap.ancestors(u))
    between = (reach_from_u & reach_to_u) - union
    return len(between) == 0


def check_partition_acyclic(graph: Graph, clusters: list[set[str]]) -> bool:
    """Return ``True`` iff the quotient graph obtained by contracting ``clusters`` is a DAG.

    Args:
        graph: Validated SSA DAG.
        clusters: List of disjoint node sets partitioning a subset of ``graph``.
            Any node not listed in ``clusters`` is treated as a singleton cluster.

    Returns:
        ``True`` if the contracted cluster graph has no directed cycles.
    """
    node_to_cid: dict[str, int] = {}
    for cid, cl in enumerate(clusters):
        for n in cl:
            node_to_cid[n] = cid
    next_cid = len(clusters)
    for n in graph.nodes:
        if n not in node_to_cid:
            node_to_cid[n] = next_cid
            next_cid += 1

    indeg = [0] * next_cid
    adj: list[set[int]] = [set() for _ in range(next_cid)]
    for name, node in graph.nodes.items():
        dst = node_to_cid[name]
        for inp in node.inputs:
            src = node_to_cid[inp]
            if src != dst and dst not in adj[src]:
                adj[src].add(dst)
                indeg[dst] += 1

    queue: deque[int] = deque(i for i, d in enumerate(indeg) if d == 0)
    visited = 0
    while queue:
        cur = queue.popleft()
        visited += 1
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)
    return visited == next_cid


# ---- Lesson 100: forge-elementwise-fusion -----------------------------------

@dataclass
class FusedKernel:
    """A single fused compute kernel executing a subgraph of SSA nodes."""

    name: str
    kind: str  # "elementwise" | "reduction" | "matmul" | "contiguous"
    nodes: tuple[str, ...]
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    output_shape: tuple[int, ...]
    node_map: dict[str, Node] = field(default_factory=dict)
    input_views: dict[str, ViewDescriptor] = field(default_factory=dict)
    input_roots: dict[str, str] = field(default_factory=dict)
    weight_inputs: frozenset[str] = frozenset()


@dataclass
class KernelPlan:
    """An ordered sequence of ``FusedKernel``s implementing a ``Graph``."""

    graph: Graph
    kernels: list[FusedKernel]
    outputs: list[str]


def _resolve_operand_view(graph: Graph, name: str) -> tuple[str, ViewDescriptor]:
    """Return ``(root_buffer_name, ViewDescriptor)`` for any node in a view-folded graph."""
    node = graph.nodes[name]
    if "view" in node.attrs and "view_root" in node.attrs:
        return str(node.attrs["view_root"]), node.attrs["view"]
    cur = name
    while graph.nodes[cur].op in VIEW_OPS:
        cur = graph.nodes[cur].inputs[0]
    assert node.type is not None
    return cur, ViewDescriptor(0, node.type.shape, node.type.strides, node.type.dtype)


def _toposort_clusters(graph: Graph, clusters: list[set[str]]) -> list[set[str]]:
    """Order ``clusters`` in a valid topological order respecting all graph data edges.

    Args:
        graph: Validated SSA DAG.
        clusters: Acyclic list of disjoint compute-node clusters.

    Returns:
        Topologically sorted list of clusters.

    Raises:
        GraphError: If the cluster quotient graph contains a cycle.
    """
    node_to_cid: dict[str, int] = {}
    for cid, cl in enumerate(clusters):
        for n in cl:
            node_to_cid[n] = cid
    # Propagate through zero-copy view nodes so dependencies across views are preserved
    order = graph.topo_sort()
    root_cid: dict[str, int | None] = {}
    for n in order:
        if n in node_to_cid:
            root_cid[n] = node_to_cid[n]
        elif graph.nodes[n].op in VIEW_OPS:
            root_cid[n] = root_cid.get(graph.nodes[n].inputs[0])
        else:
            root_cid[n] = None

    num = len(clusters)
    indeg = [0] * num
    adj: list[list[int]] = [[] for _ in range(num)]
    seen_edges: set[tuple[int, int]] = set()
    for cid, cl in enumerate(clusters):
        for n in cl:
            for inp in graph.nodes[n].inputs:
                src = root_cid.get(inp)
                if src is not None and src != cid and (src, cid) not in seen_edges:
                    seen_edges.add((src, cid))
                    adj[src].append(cid)
                    indeg[cid] += 1

    queue: deque[int] = deque(i for i in range(num) if indeg[i] == 0)
    result: list[set[str]] = []
    while queue:
        cur = queue.popleft()
        result.append(clusters[cur])
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)
    if len(result) != num:
        raise GraphError("fused cluster partition contains a cycle")
    return result


def _build_kernel_from_cluster(
    graph: Graph,
    cluster_nodes: list[str],
    all_clusters: list[set[str]],
    name: str,
    kind: str,
) -> FusedKernel:
    """Package a topologically ordered cluster of nodes into a ``FusedKernel``.

    Args:
        graph: View-folded typed SSA graph.
        cluster_nodes: Ordered node names belonging to this kernel.
        all_clusters: All clusters in the plan (used to identify live-out values).
        name: Kernel identifier.
        kind: Kernel kind (``"elementwise"``, ``"reduction"``, ``"matmul"``, or
            ``"contiguous"``).

    Returns:
        Fully populated ``FusedKernel``.
    """
    node_set = set(cluster_nodes)
    graph_out_roots = {_resolve_operand_view(graph, o)[0] for o in graph.outputs}
    # Determine which nodes in this cluster are consumed outside this cluster
    outside_users: set[str] = set()
    for n, node in graph.nodes.items():
        if n in node_set:
            continue
        if node.op in VIEW_OPS:
            continue
        for inp in node.inputs:
            root, _ = _resolve_operand_view(graph, inp)
            if root in node_set:
                outside_users.add(root)
            if inp in node_set:
                outside_users.add(inp)

    outputs = tuple(
        n for n in cluster_nodes if n in outside_users or n in graph_out_roots or n in graph.outputs
    )
    if not outputs:
        outputs = (cluster_nodes[-1],)

    input_roots: dict[str, str] = {}
    input_views: dict[str, ViewDescriptor] = {}
    unique_inputs: list[str] = []
    weight_inputs: set[str] = set()
    node_map: dict[str, Node] = {}

    for n in cluster_nodes:
        nd = graph.nodes[n]
        node_map[n] = nd
        for inp in nd.inputs:
            if inp in node_set:
                continue
            inp_node = graph.nodes[inp]
            if inp_node.op == "const":
                node_map[inp] = inp_node
                continue
            root, vd = _resolve_operand_view(graph, inp)
            input_roots[inp] = root
            input_views[inp] = vd
            node_map[inp] = inp_node
            node_map[root] = graph.nodes[root]
            if root not in unique_inputs:
                unique_inputs.append(root)
            if graph.nodes[root].attrs.get("is_weight", False):
                weight_inputs.add(root)

    # Choose iteration output shape
    out_node = graph.nodes[outputs[-1]]
    assert out_node.type is not None
    out_shape = out_node.type.shape
    if kind == "reduction":
        # For reduction kernels, output_shape is the largest output shape or reduction output
        out_shape = max(
            (graph.nodes[o].type.shape for o in outputs if graph.nodes[o].type is not None),
            key=lambda s: math.prod(s) if s else 1,
        )

    return FusedKernel(
        name=name,
        kind=kind,
        nodes=tuple(cluster_nodes),
        inputs=tuple(unique_inputs),
        outputs=outputs,
        output_shape=out_shape,
        node_map=node_map,
        input_views=input_views,
        input_roots=input_roots,
        weight_inputs=frozenset(weight_inputs),
    )


def eval_plan(plan: KernelPlan, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
    """Execute a ``KernelPlan`` kernel-by-kernel using the reference NumPy evaluator.

    Args:
        plan: Scheduled or fused ``KernelPlan``.
        inputs: Mapping from input node name (runtime inputs and weights) to
            NumPy arrays.

    Returns:
        List of output NumPy arrays matching ``plan.outputs``.
    """
    graph = plan.graph
    env: dict[str, np.ndarray] = {}
    for inp_name in graph.inputs:
        if inp_name not in inputs:
            raise GraphError(f"missing input {inp_name!r}")
        arr = np.asarray(inputs[inp_name])
        nd = graph.nodes[inp_name]
        if nd.type is not None:
            arr = arr.astype(DTYPE_TO_NP[nd.type.dtype], copy=False)
        env[inp_name] = arr
    for n, nd in graph.nodes.items():
        if nd.op == "const":
            env[n] = np.asarray(nd.attrs["value"])

    def _ensure_views(target_name: str) -> None:
        if target_name in env:
            return
        nd = graph.nodes[target_name]
        if nd.op not in VIEW_OPS:
            raise GraphError(f"missing value {target_name!r} before kernel execution")
        _ensure_views(nd.inputs[0])
        env[target_name] = _eval_single_node_via_graph(nd, {nd.inputs[0]: env[nd.inputs[0]]})

    for kernel in plan.kernels:
        for n in kernel.nodes:
            nd = graph.nodes[n]
            for inp in nd.inputs:
                _ensure_views(inp)
            sub_inputs = {inp: env[inp] for inp in nd.inputs}
            env[n] = _eval_single_node_via_graph(nd, sub_inputs)

    for out in plan.outputs:
        _ensure_views(out)
    return [np.asarray(env[out]) for out in plan.outputs]


def _materialize_view_outputs(graph: Graph) -> Graph:
    """Insert a trailing ``contiguous`` node if any graph output is a non-contiguous view."""
    out = graph.clone()
    new_outputs: list[str] = []
    for i, o in enumerate(out.outputs):
        nd = out.nodes[o]
        if nd.op in VIEW_OPS:
            vd = nd.attrs.get("view")
            root = nd.attrs.get("view_root")
            if vd is not None and (not vd.is_contiguous() or vd.offset != 0):
                cname = f"{o}_out_contig_{i}"
                assert nd.type is not None
                out.add_node(
                    cname,
                    "contiguous",
                    (o,),
                    {
                        "view": ViewDescriptor.contiguous(nd.type.shape, nd.type.dtype),
                        "view_root": cname,
                        "source_view": vd,
                        "source_root": root,
                    },
                    TensorType.contiguous(nd.type.shape, nd.type.dtype),
                )
                new_outputs.append(cname)
                continue
        new_outputs.append(o)
    out.outputs = new_outputs
    return out


def _plan_from_clusters(
    graph: Graph,
    clusters: list[set[str]],
    kinds: list[str],
) -> KernelPlan:
    """Convert raw node clusters + kinds into a topologically ordered ``KernelPlan``."""
    order_index = {n: i for i, n in enumerate(graph.topo_sort())}
    kind_by_first = {min(cl, key=order_index.__getitem__): k for cl, k in zip(clusters, kinds)}
    sorted_clusters = _toposort_clusters(graph, clusters)
    kernels: list[FusedKernel] = []
    for idx, cl in enumerate(sorted_clusters):
        ordered_nodes = sorted(cl, key=order_index.__getitem__)
        kind = kind_by_first[ordered_nodes[0]]
        kernels.append(
            _build_kernel_from_cluster(
                graph, ordered_nodes, sorted_clusters, f"k{idx}_{kind}", kind
            )
        )
    return KernelPlan(graph=graph, kernels=kernels, outputs=list(graph.outputs))


def fuse_elementwise(graph: Graph) -> KernelPlan:
    """Fuse elementwise operations vertically (producer-consumer) and horizontally (siblings).

    Merges elementwise clusters that share identical output shapes without
    introducing cycles into the quotient cluster DAG. Non-elementwise compute
    ops (``matmul``, reductions, ``contiguous``) remain in singleton kernels;
    zero-copy view ops are folded into kernel input views.

    Args:
        graph: Typed SSA graph.

    Returns:
        A ``KernelPlan`` with fused elementwise kernels.
    """
    g = _materialize_view_outputs(fold_views(graph))
    order = g.topo_sort()
    clusters: list[set[str]] = []
    kinds: list[str] = []
    shapes: list[tuple[int, ...]] = []

    for name in order:
        node = g.nodes[name]
        if node.op in ("input", "const") or node.op in VIEW_OPS:
            continue
        assert node.type is not None
        clusters.append({name})
        if node.op in ELEMENTWISE_OPS:
            kinds.append("elementwise")
        elif node.op in REDUCE_OPS:
            kinds.append("reduction")
        elif node.op == "matmul":
            kinds.append("matmul")
        else:
            kinds.append("contiguous")
        shapes.append(node.type.shape)

    def _cluster_inputs(cl: set[str]) -> set[str]:
        res: set[str] = set()
        for n in cl:
            for inp in g.nodes[n].inputs:
                if inp in cl or g.nodes[inp].op == "const":
                    continue
                root, _ = _resolve_operand_view(g, inp)
                res.add(root)
        return res

    # Vertical fusion: producer -> consumer elementwise of same shape
    changed = True
    while changed:
        changed = False
        node_to_cid = {n: i for i, cl in enumerate(clusters) for n in cl}
        for ci in range(len(clusters)):
            if kinds[ci] != "elementwise":
                continue
            # Look for an elementwise producer cluster feeding ci
            for n in list(clusters[ci]):
                for inp in g.nodes[n].inputs:
                    root, _ = _resolve_operand_view(g, inp)
                    pi = node_to_cid.get(root)
                    if pi is None or pi == ci:
                        continue
                    if kinds[pi] != "elementwise" or shapes[pi] != shapes[ci]:
                        continue
                    merged = clusters[pi] | clusters[ci]
                    trial = [
                        merged if k == min(pi, ci) else cl
                        for k, cl in enumerate(clusters)
                        if k != max(pi, ci)
                    ]
                    if check_partition_acyclic(g, trial):
                        lo, hi = min(pi, ci), max(pi, ci)
                        clusters[lo] = merged
                        del clusters[hi]
                        del kinds[hi]
                        del shapes[hi]
                        changed = True
                        break
                if changed:
                    break
            if changed:
                break

    # Horizontal multi-output fusion: sibling elementwise clusters with same shape & shared input
    changed = True
    while changed:
        changed = False
        for i in range(len(clusters)):
            if kinds[i] != "elementwise":
                continue
            in_i = _cluster_inputs(clusters[i])
            for j in range(i + 1, len(clusters)):
                if kinds[j] != "elementwise" or shapes[i] != shapes[j]:
                    continue
                if not (in_i & _cluster_inputs(clusters[j])):
                    continue
                merged = clusters[i] | clusters[j]
                trial = [merged if k == i else cl for k, cl in enumerate(clusters) if k != j]
                if check_partition_acyclic(g, trial):
                    clusters[i] = merged
                    del clusters[j]
                    del kinds[j]
                    del shapes[j]
                    changed = True
                    break
            if changed:
                break

    return _plan_from_clusters(g, clusters, kinds)


# ---- Lesson 110: forge-reduction-fusion -------------------------------------

def _reduction_axis_info(
    in_shape: tuple[int, ...],
    dim: int | tuple[int, ...] | None,
) -> tuple[int, int, int] | None:
    """Return ``(outer_size, reduce_size, inner_size)`` for a single-axis or full reduction."""
    if dim is None:
        return (1, math.prod(in_shape) if in_shape else 1, 1)
    if isinstance(dim, tuple):
        if len(dim) != 1:
            return None
        axis = dim[0]
    else:
        axis = dim
    axis = axis if axis >= 0 else len(in_shape) + axis
    outer = math.prod(in_shape[:axis]) if axis > 0 else 1
    red = in_shape[axis]
    inner = math.prod(in_shape[axis + 1 :]) if axis + 1 < len(in_shape) else 1
    return (outer, red, inner)


def _reduction_outer_shape(graph: Graph, reduce_name: str) -> tuple[int, ...]:
    """Return the output shape of a reduction node ``reduce_name``.

    Args:
        graph: Typed SSA graph.
        reduce_name: Name of a reduction node (``sum`` or ``amax``).

    Returns:
        Concrete output shape tuple of the reduction.
    """
    node = graph.nodes[reduce_name]
    assert node.type is not None
    return node.type.shape


def _can_fuse_into_reduction(
    graph: Graph,
    red_cluster: set[str],
    cand_cluster: set[str],
    role: str,
) -> bool:
    """Check shape and op compatibility for fusing ``cand_cluster`` into ``red_cluster``.

    Args:
        graph: View-folded typed SSA graph.
        red_cluster: Existing reduction cluster containing exactly one reduce op.
        cand_cluster: Candidate elementwise cluster.
        role: One of ``"prologue"``, ``"scalar_epilogue"``, or ``"row_epilogue"``.

    Returns:
        ``True`` if shapes and single-reduction constraints permit fusion.
    """
    red_nodes = [n for n in red_cluster if graph.nodes[n].op in REDUCE_OPS]
    if len(red_nodes) != 1:
        return False
    if any(graph.nodes[n].op not in ELEMENTWISE_OPS for n in cand_cluster):
        return False
    red_node = graph.nodes[red_nodes[0]]
    in_node = graph.nodes[red_node.inputs[0]]
    assert in_node.type is not None and red_node.type is not None
    red_in_shape = in_node.type.shape
    red_out_shape = red_node.type.shape
    cand_shapes = {
        graph.nodes[n].type.shape for n in cand_cluster if graph.nodes[n].type is not None
    }
    if len(cand_shapes) != 1:
        return False
    cand_shape = next(iter(cand_shapes))
    if role == "prologue":
        return cand_shape == red_in_shape
    if role == "scalar_epilogue":
        return cand_shape == red_out_shape
    if role == "row_epilogue":
        # Only fuse broadcast row epilogue when reduction is along the last axis
        axis_info = _reduction_axis_info(red_in_shape, red_node.attrs.get("dim", None))
        if axis_info is None or axis_info[2] != 1:
            return False
        return cand_shape == red_in_shape
    return False


def fuse_reductions(graph: Graph) -> KernelPlan:
    """Fuse elementwise prologues and epilogues into reduction kernels.

    Starting from elementwise fusion, merges:
    1. Elementwise prologues matching the reduction input shape (e.g., ``x * x``
       or ``exp(scores - max)``).
    2. Scalar elementwise epilogues matching the reduction output shape (e.g.,
       ``rsqrt(sum / C + eps)``).
    3. Full-row broadcast elementwise epilogues consuming the reduction output
       on the last axis (e.g., ``x * rsqrt * weight`` in RMSNorm or
       ``exp / sum`` in Softmax).

    Two dependent reductions are never fused into one kernel.

    Args:
        graph: Typed SSA graph.

    Returns:
        A ``KernelPlan`` with fused reduction and elementwise kernels.
    """
    base = fuse_elementwise(graph)
    g = base.graph
    clusters = [set(k.nodes) for k in base.kernels]
    kinds = [k.kind for k in base.kernels]

    def _try_merge(ri: int, ci: int, role: str) -> bool:
        if not _can_fuse_into_reduction(g, clusters[ri], clusters[ci], role):
            return False
        merged = clusters[ri] | clusters[ci]
        trial = [
            merged if k == min(ri, ci) else cl
            for k, cl in enumerate(clusters)
            if k != max(ri, ci)
        ]
        if not check_partition_acyclic(g, trial):
            return False
        lo, hi = min(ri, ci), max(ri, ci)
        clusters[lo] = merged
        kinds[lo] = "reduction"
        del clusters[hi]
        del kinds[hi]
        return True

    changed = True
    while changed:
        changed = False
        node_to_cid = {n: i for i, cl in enumerate(clusters) for n in cl}
        # Pass 1: Fuse prologues feeding reduction input
        for ri in range(len(clusters)):
            if kinds[ri] != "reduction":
                continue
            for n in list(clusters[ri]):
                if g.nodes[n].op not in REDUCE_OPS and g.nodes[n].op not in ELEMENTWISE_OPS:
                    continue
                for inp in g.nodes[n].inputs:
                    root, _ = _resolve_operand_view(g, inp)
                    pi = node_to_cid.get(root)
                    if pi is None or pi == ri or kinds[pi] != "elementwise":
                        continue
                    if _try_merge(ri, pi, "prologue"):
                        changed = True
                        break
                if changed:
                    break
            if changed:
                break
        if changed:
            continue

        # Pass 2: Fuse scalar epilogues consuming reduction cluster output
        for ri in range(len(clusters)):
            if kinds[ri] != "reduction":
                continue
            for ci in range(len(clusters)):
                if ci == ri or kinds[ci] != "elementwise":
                    continue
                feeds_ci = any(
                    _resolve_operand_view(g, inp)[0] in clusters[ri]
                    for n in clusters[ci]
                    for inp in g.nodes[n].inputs
                    if g.nodes[inp].op != "const"
                )
                if feeds_ci and _try_merge(ri, ci, "scalar_epilogue"):
                    changed = True
                    break
            if changed:
                break
        if changed:
            continue

        # Pass 3: Fuse full-row broadcast epilogue consuming reduction scalar output
        for ri in range(len(clusters)):
            if kinds[ri] != "reduction":
                continue
            for ci in range(len(clusters)):
                if ci == ri or kinds[ci] != "elementwise":
                    continue
                feeds_ci = any(
                    _resolve_operand_view(g, inp)[0] in clusters[ri]
                    for n in clusters[ci]
                    for inp in g.nodes[n].inputs
                    if g.nodes[inp].op != "const"
                )
                if feeds_ci and _try_merge(ri, ci, "row_epilogue"):
                    changed = True
                    break
            if changed:
                break

    return _plan_from_clusters(g, clusters, kinds)


# ---- Lesson 120: forge-matmul-epilogue --------------------------------------

def _can_fuse_matmul_epilogue(
    graph: Graph,
    mm_cluster: set[str],
    cand_cluster: set[str],
) -> bool:
    """Check whether ``cand_cluster`` can fuse as an elementwise epilogue onto ``mm_cluster``.

    Args:
        graph: View-folded typed SSA graph.
        mm_cluster: Existing matmul cluster (must contain exactly one ``matmul``).
        cand_cluster: Candidate elementwise cluster.

    Returns:
        ``True`` if ``cand_cluster`` consists solely of elementwise ops sharing
        the matmul output shape and directly consumes ``mm_cluster``.
    """
    mm_nodes = [n for n in mm_cluster if graph.nodes[n].op == "matmul"]
    if len(mm_nodes) != 1:
        return False
    if any(graph.nodes[n].op not in ELEMENTWISE_OPS for n in cand_cluster):
        return False
    mm_type = graph.nodes[mm_nodes[0]].type
    assert mm_type is not None
    cand_shapes = {
        graph.nodes[n].type.shape for n in cand_cluster if graph.nodes[n].type is not None
    }
    if cand_shapes != {mm_type.shape}:
        return False
    consumes_mm = any(
        _resolve_operand_view(graph, inp)[0] in mm_cluster
        for n in cand_cluster
        for inp in graph.nodes[n].inputs
        if graph.nodes[inp].op != "const"
    )
    return consumes_mm


def fuse_matmul_epilogues(graph: Graph) -> KernelPlan:
    """Fuse elementwise epilogues (bias, scale, activation, residual add) onto ``matmul`` kernels.

    Keeps ``matmul -> matmul`` strictly unfused and preserves quotient DAG
    acyclicity. Also fuses independent ``contiguous`` copy kernels that share
    identical output shape when legal.

    Args:
        graph: Typed SSA graph.

    Returns:
        A ``KernelPlan`` with matmul epilogue, reduction, and elementwise fusion.
    """
    base = fuse_reductions(graph)
    g = base.graph
    clusters = [set(k.nodes) for k in base.kernels]
    kinds = [k.kind for k in base.kernels]

    changed = True
    while changed:
        changed = False
        for mi in range(len(clusters)):
            if kinds[mi] != "matmul":
                continue
            for ci in range(len(clusters)):
                if ci == mi or kinds[ci] != "elementwise":
                    continue
                if not _can_fuse_matmul_epilogue(g, clusters[mi], clusters[ci]):
                    continue
                merged = clusters[mi] | clusters[ci]
                trial = [
                    merged if k == min(mi, ci) else cl
                    for k, cl in enumerate(clusters)
                    if k != max(mi, ci)
                ]
                if check_partition_acyclic(g, trial):
                    lo, hi = min(mi, ci), max(mi, ci)
                    clusters[lo] = merged
                    kinds[lo] = "matmul"
                    del clusters[hi]
                    del kinds[hi]
                    changed = True
                    break
            if changed:
                break

    # Fuse independent same-shape contiguous copy kernels into one multi-output copy
    changed = True
    while changed:
        changed = False
        for i in range(len(clusters)):
            if kinds[i] != "contiguous":
                continue
            sh_i = g.nodes[next(iter(clusters[i]))].type.shape  # type: ignore[union-attr]
            for j in range(i + 1, len(clusters)):
                if kinds[j] != "contiguous":
                    continue
                sh_j = g.nodes[next(iter(clusters[j]))].type.shape  # type: ignore[union-attr]
                if sh_i != sh_j:
                    continue
                merged = clusters[i] | clusters[j]
                trial = [merged if k == i else cl for k, cl in enumerate(clusters) if k != j]
                if check_partition_acyclic(g, trial):
                    clusters[i] = merged
                    del clusters[j]
                    del kinds[j]
                    changed = True
                    break
            if changed:
                break

    return _plan_from_clusters(g, clusters, kinds)


def build_fused_plan(graph: Graph) -> KernelPlan:
    """Run the full fusion pipeline (elementwise + reduction + matmul epilogue) and schedule.

    Args:
        graph: Typed SSA graph.

    Returns:
        Fused and memory-aware scheduled ``KernelPlan``.
    """
    return schedule_kernels(fuse_matmul_epilogues(graph))


def schedule_kernels(plan: KernelPlan) -> KernelPlan:
    """Reorder ``plan.kernels`` into a valid topological schedule minimizing peak live bytes.

    Uses a greedy ready-list heuristic that prefers ready kernels yielding the
    lowest net live-memory delta (output bytes minus newly freed input bytes).

    Args:
        plan: Input ``KernelPlan``.

    Returns:
        New ``KernelPlan`` with reordered kernels preserving exact semantics.
    """
    kernels = list(plan.kernels)
    n = len(kernels)
    if n <= 1:
        return KernelPlan(plan.graph, kernels, list(plan.outputs))

    graph = plan.graph
    producer_of: dict[str, int] = {}
    for idx, k in enumerate(kernels):
        for out in k.outputs:
            producer_of[out] = idx

    indeg = [0] * n
    deps: list[set[int]] = [set() for _ in range(n)]
    consumers: list[list[int]] = [[] for _ in range(n)]
    remaining_uses: dict[str, int] = {}
    out_roots = {_resolve_operand_view(graph, o)[0] for o in plan.outputs}

    for idx, k in enumerate(kernels):
        for inp in k.inputs:
            if inp in k.weight_inputs:
                continue
            remaining_uses[inp] = remaining_uses.get(inp, 0) + 1
            p = producer_of.get(inp)
            if p is not None and p != idx and p not in deps[idx]:
                deps[idx].add(p)
                consumers[p].append(idx)
                indeg[idx] += 1

    def _buf_bytes(name: str) -> int:
        nd = graph.nodes[name]
        return nd.type.nbytes if nd.type is not None else 0

    ready = [i for i in range(n) if indeg[i] == 0]
    scheduled: list[FusedKernel] = []

    while ready:
        best_pos = 0
        best_key: tuple[int, int, int] | None = None
        for pos, idx in enumerate(ready):
            k = kernels[idx]
            alloc_b = sum(_buf_bytes(o) for o in k.outputs)
            freed_b = sum(
                _buf_bytes(inp)
                for inp in k.inputs
                if inp not in k.weight_inputs
                and inp not in out_roots
                and remaining_uses.get(inp, 0) == 1
            )
            key = (alloc_b - freed_b, -freed_b, idx)
            if best_key is None or key < best_key:
                best_key = key
                best_pos = pos

        chosen = ready.pop(best_pos)
        k = kernels[chosen]
        scheduled.append(k)
        for inp in k.inputs:
            if inp in remaining_uses:
                remaining_uses[inp] -= 1
        for nxt in consumers[chosen]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)

    return KernelPlan(graph=graph, kernels=scheduled, outputs=list(plan.outputs))


# ---- Lesson 130: forge-liveness ---------------------------------------------

@dataclass(frozen=True)
class LiveInterval:
    """Closed lifetime interval ``[birth, death]`` of a runtime activation buffer."""

    name: str
    birth: int
    death: int
    nbytes: int
    root: str


def resolve_buffer_root(graph: Graph, name: str) -> str:
    """Follow zero-copy view ops from ``name`` to its root materialized buffer name.

    Args:
        graph: SSA graph.
        name: Node name to resolve.

    Returns:
        Name of the underlying materialized root buffer.
    """
    cur = name
    while True:
        node = graph.nodes[cur]
        if "view_root" in node.attrs:
            return str(node.attrs["view_root"])
        if node.op in VIEW_OPS:
            cur = node.inputs[0]
        else:
            return cur


def compute_liveness(plan: KernelPlan) -> list[LiveInterval]:
    """Compute exact closed ``[birth, death]`` intervals for every activation buffer in ``plan``.

    Immutable weights (``is_weight=True``) and constants are excluded from the
    activation arena. Zero-copy view aliases extend the lifetime of their root
    buffer, and graph outputs remain live through ``len(plan.kernels)``.

    Args:
        plan: Scheduled ``KernelPlan``.

    Returns:
        List of ``LiveInterval`` objects sorted by ``(birth, name)``.
    """
    graph = plan.graph
    num_steps = len(plan.kernels)
    birth: dict[str, int] = {}
    death: dict[str, int] = {}

    # Runtime (non-weight) graph inputs are live entering step 0
    for inp in graph.inputs:
        node = graph.nodes[inp]
        if node.attrs.get("is_weight", False):
            continue
        birth[inp] = 0
        death[inp] = 0

    for step, kernel in enumerate(plan.kernels):
        for inp in kernel.inputs:
            root = resolve_buffer_root(graph, inp)
            if graph.nodes[root].attrs.get("is_weight", False) or graph.nodes[root].op == "const":
                continue
            birth.setdefault(root, 0)
            death[root] = max(death.get(root, step), step)
        for out in kernel.outputs:
            root = resolve_buffer_root(graph, out)
            birth.setdefault(root, step)
            death[root] = max(death.get(root, step), step)

    for out in plan.outputs:
        root = resolve_buffer_root(graph, out)
        if graph.nodes[root].attrs.get("is_weight", False) or graph.nodes[root].op == "const":
            continue
        birth.setdefault(root, 0)
        death[root] = num_steps

    intervals: list[LiveInterval] = []
    for name in sorted(birth, key=lambda k: (birth[k], k)):
        nd = graph.nodes[name]
        nbytes = nd.type.nbytes if nd.type is not None else 0
        intervals.append(
            LiveInterval(
                name=name,
                birth=birth[name],
                death=death[name],
                nbytes=nbytes,
                root=name,
            )
        )
    return intervals


def peak_live_bytes(intervals: list[LiveInterval]) -> int:
    """Return the maximum sum of concurrently live buffer bytes across all execution steps.

    Args:
        intervals: Liveness intervals returned by ``compute_liveness``.

    Returns:
        Peak simultaneous live bytes (0 if ``intervals`` is empty).
    """
    if not intervals:
        return 0
    max_step = max(iv.death for iv in intervals)
    peak = 0
    for t in range(max_step + 1):
        live = sum(iv.nbytes for iv in intervals if iv.birth <= t <= iv.death)
        peak = max(peak, live)
    return peak


# ---- Lesson 140: forge-memory-planner ---------------------------------------

@dataclass(frozen=True)
class ArenaPlan:
    """Static byte-offset assignment inside a single pre-allocated arena buffer."""

    total_bytes: int
    offsets: dict[str, int]
    align: int = 256
    naive_bytes: int = 0


def align_up(nbytes: int, align: int = 256) -> int:
    """Round ``nbytes`` up to the nearest multiple of ``align``.

    Args:
        nbytes: Non-negative byte count.
        align: Positive power-of-two alignment boundary in bytes.

    Returns:
        Smallest multiple of ``align`` that is ``>= nbytes`` (0 for ``nbytes == 0``).

    Raises:
        ValueError: If ``nbytes < 0`` or ``align <= 0``.
    """
    if nbytes < 0 or align <= 0:
        raise ValueError(f"invalid align_up({nbytes}, {align})")
    if nbytes == 0:
        return 0
    return ((nbytes + align - 1) // align) * align


def intervals_overlap(a: LiveInterval, b: LiveInterval) -> bool:
    """Return ``True`` if closed intervals ``[a.birth, a.death]`` and ``[b.birth, b.death]`` meet.

    Args:
        a: First liveness interval.
        b: Second liveness interval.

    Returns:
        ``True`` iff the two buffers are live at some common step.
    """
    return a.birth <= b.death and b.birth <= a.death


def plan_arena(liveness: list[LiveInterval], align: int = 256) -> ArenaPlan:
    """Assign non-overlapping aligned arena offsets via decreasing-size best-fit allocation.

    Implements OpenXLA's ``GlobalDecreasingSizeBestFitHeap`` heuristic: buffers
    are sorted by descending aligned byte size and placed into the smallest
    free gap among concurrently live placed buffers.

    Args:
        liveness: List of ``LiveInterval`` objects from ``compute_liveness``.
        align: Byte alignment required for every buffer offset (default 256).

    Returns:
        ``ArenaPlan`` containing ``total_bytes``, ``offsets``, ``align``, and
        ``naive_bytes`` (the sum of aligned sizes without reuse).
    """
    sizes = {iv.name: align_up(max(iv.nbytes, 4), align) for iv in liveness}
    naive_bytes = sum(sizes.values())
    ordered = sorted(
        liveness,
        key=lambda iv: (-sizes[iv.name], -(iv.death - iv.birth), iv.birth, iv.name),
    )

    placed: list[tuple[LiveInterval, int, int]] = []
    offsets: dict[str, int] = {}

    for iv in ordered:
        size = sizes[iv.name]
        busy = sorted(
            (off, off + sz)
            for other, off, sz in placed
            if intervals_overlap(iv, other)
        )
        # Merge overlapping occupied byte ranges
        merged: list[tuple[int, int]] = []
        for s, e in busy:
            if merged and s <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))

        best_off: int | None = None
        best_gap: int | None = None
        cursor = 0
        for s, e in merged:
            gap = s - cursor
            if gap >= size and (best_gap is None or gap < best_gap):
                best_gap = gap
                best_off = cursor
            cursor = max(cursor, e)
        if best_off is None:
            best_off = cursor

        offsets[iv.name] = best_off
        placed.append((iv, best_off, size))

    total_bytes = max((offsets[iv.name] + sizes[iv.name] for iv in liveness), default=0)
    return ArenaPlan(
        total_bytes=total_bytes,
        offsets=offsets,
        align=align,
        naive_bytes=naive_bytes,
    )


def verify_arena_plan(liveness: list[LiveInterval], plan: ArenaPlan) -> bool:
    """Verify alignment, bounds, and zero byte overlap across all concurrently live buffers.

    Args:
        liveness: Liveness intervals used to build ``plan``.
        plan: Candidate ``ArenaPlan`` to validate.

    Returns:
        ``True`` if ``plan`` is completely valid and overlap-free, ``False`` otherwise.
    """
    ranges: list[tuple[LiveInterval, int, int]] = []
    for iv in liveness:
        if iv.name not in plan.offsets:
            return False
        off = plan.offsets[iv.name]
        sz = align_up(max(iv.nbytes, 4), plan.align)
        if off < 0 or off % plan.align != 0 or off + sz > plan.total_bytes:
            return False
        ranges.append((iv, off, off + sz))
    for i in range(len(ranges)):
        iv_a, s_a, e_a = ranges[i]
        for j in range(i + 1, len(ranges)):
            iv_b, s_b, e_b = ranges[j]
            if intervals_overlap(iv_a, iv_b) and s_a < e_b and s_b < e_a:
                return False
    return True


# ---- Lesson 150: forge-rematerialization ------------------------------------

class MemoryBudgetError(GraphError):
    """Raised when no valid rematerialization schedule fits within the memory budget."""


@dataclass(frozen=True)
class RematStep:
    """A single action in a budgeted rematerialization execution schedule."""

    action: str  # "compute" | "free"
    name: str


def estimate_op_flops(node: Node, graph: Graph) -> int:
    """Estimate floating-point work for computing ``node`` (used to prioritize rematerialization).

    Args:
        node: Typed SSA node.
        graph: Enclosing typed SSA graph.

    Returns:
        Non-negative integer FLOP estimate.
    """
    if node.op in ("input", "const") or node.op in VIEW_OPS:
        return 0
    assert node.type is not None
    if node.op == "matmul":
        ta = graph.nodes[node.inputs[0]].type
        tb = graph.nodes[node.inputs[1]].type
        assert ta is not None and tb is not None
        k = ta.shape[-1]
        return 2 * node.type.numel * k
    if node.op in REDUCE_OPS:
        in_t = graph.nodes[node.inputs[0]].type
        assert in_t is not None
        return in_t.numel
    if node.op in ("exp", "log", "sqrt", "rsqrt", "silu", "tanh", "pow"):
        return 4 * node.type.numel
    return node.type.numel


def verify_remat_schedule(
    graph: Graph,
    schedule: list[RematStep],
    memory_budget_bytes: int,
) -> tuple[int, int]:
    """Simulate ``schedule`` and verify dependencies, outputs, and ``memory_budget_bytes``.

    Args:
        graph: Typed SSA graph.
        schedule: Ordered list of ``RematStep`` compute/free actions.
        memory_budget_bytes: Maximum permitted simultaneous activation bytes.

    Returns:
        Tuple ``(peak_bytes, total_flops)`` achieved by the schedule.

    Raises:
        MemoryBudgetError: If peak live memory exceeds ``memory_budget_bytes``.
        GraphError: If an input is missing at compute time, an unknown node is
            referenced, or any graph output is not live at the end.
    """
    typed = infer_types(graph.clone())
    live: set[str] = set()
    live_bytes = 0
    for inp in typed.inputs:
        nd = typed.nodes[inp]
        if nd.attrs.get("is_weight", False):
            live.add(inp)
        else:
            live.add(inp)
            live_bytes += nd.type.nbytes if nd.type is not None else 0
    for n, nd in typed.nodes.items():
        if nd.op == "const":
            live.add(n)

    peak = live_bytes
    if peak > memory_budget_bytes:
        raise MemoryBudgetError(
            f"initial inputs require {peak} bytes, exceeding budget {memory_budget_bytes}"
        )

    total_flops = 0
    for step in schedule:
        if step.name not in typed.nodes:
            raise GraphError(f"unknown node {step.name!r} in remat schedule")
        nd = typed.nodes[step.name]
        if step.action == "compute":
            for inp in nd.inputs:
                if inp not in live:
                    raise GraphError(
                        f"cannot compute {step.name!r}: input {inp!r} is not currently live"
                    )
            if step.name not in live:
                live.add(step.name)
                if nd.op not in VIEW_OPS and nd.op != "const" and not nd.attrs.get("is_weight"):
                    live_bytes += nd.type.nbytes if nd.type is not None else 0
            total_flops += estimate_op_flops(nd, typed)
            peak = max(peak, live_bytes)
            if live_bytes > memory_budget_bytes:
                raise MemoryBudgetError(
                    f"computing {step.name!r} reached {live_bytes} bytes > {memory_budget_bytes}"
                )
        elif step.action == "free":
            if step.name not in live:
                raise GraphError(f"cannot free {step.name!r}: not currently live")
            live.remove(step.name)
            if nd.op not in VIEW_OPS and nd.op != "const" and not nd.attrs.get("is_weight"):
                live_bytes -= nd.type.nbytes if nd.type is not None else 0
        else:
            raise GraphError(f"unknown remat action {step.action!r}")

    for out in typed.outputs:
        if out not in live:
            raise GraphError(f"graph output {out!r} is not live at end of schedule")
    return peak, total_flops


def eval_remat_schedule(
    graph: Graph,
    schedule: list[RematStep],
    inputs: dict[str, np.ndarray],
) -> list[np.ndarray]:
    """Execute a rematerialization schedule step-by-step and return graph outputs.

    Args:
        graph: Typed SSA graph.
        schedule: Validated list of ``RematStep`` actions.
        inputs: Mapping from input names to NumPy arrays.

    Returns:
        List of output NumPy arrays matching ``graph.outputs``.
    """
    env: dict[str, np.ndarray] = {}
    for inp in graph.inputs:
        env[inp] = np.asarray(inputs[inp])
    for n, nd in graph.nodes.items():
        if nd.op == "const":
            env[n] = np.asarray(nd.attrs["value"])

    for step in schedule:
        if step.action == "compute":
            nd = graph.nodes[step.name]
            sub_in = {inp: env[inp] for inp in nd.inputs}
            env[step.name] = _eval_single_node_via_graph(nd, sub_in)
        elif step.action == "free":
            env.pop(step.name, None)
        else:
            raise GraphError(f"unknown remat action {step.action!r}")
    return [np.asarray(env[o]) for o in graph.outputs]


def schedule_with_budget(graph: Graph, memory_budget_bytes: int) -> list[RematStep]:
    """Construct a rematerialization schedule whose peak live bytes stay within budget.

    Evicts cheap, large recomputable intermediates when allocating a new tensor
    would exceed ``memory_budget_bytes``, and recomputes them on demand before
    later consumers.

    Args:
        graph: Typed SSA graph.
        memory_budget_bytes: Hard upper bound on simultaneous live activation bytes.

    Returns:
        List of ``RematStep`` actions verified against ``memory_budget_bytes``.

    Raises:
        MemoryBudgetError: If even minimal live state cannot fit in the budget.
    """
    typed = infer_types(graph.clone())
    order = typed.topo_sort()
    permanent: set[str] = set()
    live: set[str] = set()
    live_bytes = 0

    for inp in typed.inputs:
        nd = typed.nodes[inp]
        permanent.add(inp)
        live.add(inp)
        if not nd.attrs.get("is_weight", False):
            live_bytes += nd.type.nbytes if nd.type is not None else 0
    for n, nd in typed.nodes.items():
        if nd.op == "const":
            permanent.add(n)
            live.add(n)

    if live_bytes > memory_budget_bytes:
        raise MemoryBudgetError(
            f"graph inputs require {live_bytes} bytes, exceeding budget {memory_budget_bytes}"
        )

    def _nbytes(name: str) -> int:
        nd = typed.nodes[name]
        if nd.op in VIEW_OPS or nd.op == "const" or nd.attrs.get("is_weight", False):
            return 0
        return nd.type.nbytes if nd.type is not None else 0

    def _recompute_cost(name: str, current_live: set[str]) -> int:
        visited: set[str] = set()
        cost = 0
        stack = [name]
        while stack:
            cur = stack.pop()
            if cur in visited or (cur in current_live and cur != name):
                continue
            visited.add(cur)
            nd = typed.nodes[cur]
            cost += max(1, estimate_op_flops(nd, typed))
            for inp in nd.inputs:
                if inp not in current_live:
                    stack.append(inp)
        return cost

    # Target sequence: compute every non-permanent node needed for outputs in topo order
    schedule: list[RematStep] = []
    targets = [n for n in order if n not in permanent]
    out_set = set(typed.outputs)

    # Precompute ancestor sets for dead-tensor detection
    ancestors: dict[str, set[str]] = {n: set() for n in order}
    for n in order:
        for inp in typed.nodes[n].inputs:
            ancestors[n].add(inp)
            ancestors[n].update(ancestors[inp])

    def _needed_later(from_idx: int) -> set[str]:
        needed = set(out_set)
        for j in range(from_idx, len(targets)):
            t = targets[j]
            needed.add(t)
            needed.update(ancestors[t])
        return needed

    def _free_dead(pinned: set[str], future_needed: set[str]) -> None:
        nonlocal live_bytes
        for v in list(live):
            if v in permanent or v in pinned or v in future_needed:
                continue
            live.remove(v)
            live_bytes -= _nbytes(v)
            schedule.append(RematStep("free", v))

    def _ensure_live(
        name: str,
        pinned: set[str],
        future_needed: set[str],
        depth: int = 0,
    ) -> None:
        nonlocal live_bytes
        if name in live:
            return
        if depth > len(order) * 4:
            raise MemoryBudgetError(
                f"rematerialization cannot fit {name!r} inside {memory_budget_bytes} bytes"
            )
        nd = typed.nodes[name]
        req_inputs = list(dict.fromkeys(nd.inputs))
        # Ensure each operand is live, pinning already-ready operands of this node
        local_pinned = set(pinned)
        for inp in req_inputs:
            _ensure_live(inp, local_pinned, future_needed | set(req_inputs), depth + 1)
            local_pinned.add(inp)

        need = _nbytes(name)
        _free_dead(local_pinned, future_needed | {name})

        while live_bytes + need > memory_budget_bytes:
            candidates = [
                v for v in live if v not in permanent and v not in local_pinned and _nbytes(v) > 0
            ]
            if not candidates:
                raise MemoryBudgetError(
                    f"node {name!r} ({need} B) cannot fit in {memory_budget_bytes} B "
                    f"(pinned live={live_bytes} B)"
                )
            # Prefer non-outputs, then lowest recompute-cost per byte freed
            victim = min(
                candidates,
                key=lambda v: (
                    1 if v in out_set else 0,
                    _recompute_cost(v, live) / max(1, _nbytes(v)),
                    -_nbytes(v),
                    v,
                ),
            )
            live.remove(victim)
            live_bytes -= _nbytes(victim)
            schedule.append(RematStep("free", victim))

        # Re-verify direct inputs are still live (pinned guarantees this)
        live.add(name)
        live_bytes += need
        schedule.append(RematStep("compute", name))

    for idx, target in enumerate(targets):
        future = _needed_later(idx + 1)
        _ensure_live(target, set(), future | {target})
        _free_dead(set(), future)

    # Ensure every graph output is live at completion
    out_pinned: set[str] = set()
    for out in typed.outputs:
        _ensure_live(out, out_pinned, out_set)
        out_pinned.add(out)
    _free_dead(out_set, out_set)

    verify_remat_schedule(typed, schedule, memory_budget_bytes)
    return schedule


# ---- Lesson 160: forge-index-lowering ---------------------------------------

def lower_broadcast_view(
    src_view: ViewDescriptor,
    target_shape: tuple[int, ...],
) -> ViewDescriptor:
    """Align ``src_view`` onto an iteration domain ``target_shape`` using stride-0 broadcasts.

    Args:
        src_view: Source tensor's folded ``ViewDescriptor``.
        target_shape: Target elementwise output shape to broadcast against.

    Returns:
        ``ViewDescriptor`` with ``shape == target_shape`` and stride 0 on all
        broadcasted axes.

    Raises:
        ShapeError: If ``src_view.shape`` cannot broadcast to ``target_shape``.
    """
    if src_view.shape == target_shape:
        return src_view
    return src_view.compose_expand(target_shape)


def lower_index_expr(view: ViewDescriptor, linear_var: str = "idx") -> str:
    """Emit a simplified WGSL ``u32`` storage index expression for ``view``.

    Coalesces contiguous axes, drops size-1 and stride-0 broadcast axes,
    collapses contiguous views to ``linear_var`` (plus offset if nonzero), and
    emits ``ModularIndexing``-style ``/`` and ``%`` expressions for strided or
    permuted layouts.

    Args:
        view: Folded ``ViewDescriptor`` to index.
        linear_var: WGSL ``u32`` variable name for the flattened output index.

    Returns:
        WGSL ``u32`` integer expression string.
    """
    if view.numel <= 1 or not view.shape:
        return f"{view.offset}u"
    if view.is_contiguous():
        return linear_var if view.offset == 0 else f"({view.offset}u + {linear_var})"

    c = view.coalesce_axes()
    if c.is_contiguous():
        return linear_var if c.offset == 0 else f"({c.offset}u + {linear_var})"

    ndim = len(c.shape)
    tails = [1] * ndim
    running = 1
    for d in range(ndim - 1, -1, -1):
        tails[d] = running
        running *= c.shape[d]

    heads = [1] * ndim
    running = 1
    for d in range(ndim):
        heads[d] = running
        running *= c.shape[d]

    terms: list[str] = []
    if c.offset != 0:
        terms.append(f"{c.offset}u")

    for d in range(ndim):
        size = c.shape[d]
        stride = c.strides[d]
        if size <= 1 or stride == 0:
            continue
        head = heads[d]
        tail = tails[d]
        if head == 1 and tail == 1:
            coord = linear_var
        elif head == 1:
            coord = f"({linear_var} / {tail}u)"
        elif tail == 1:
            coord = f"({linear_var} % {size}u)"
        else:
            coord = f"(({linear_var} / {tail}u) % {size}u)"
        if stride == 1:
            terms.append(coord)
        else:
            terms.append(f"({coord} * {stride}u)")

    if not terms:
        return "0u"
    return " + ".join(terms)


def eval_index_expr(expr: str, idx: int, linear_var: str = "idx") -> int:
    """Safely evaluate a lowered WGSL ``u32`` index expression at integer ``idx``.

    Args:
        expr: WGSL integer expression returned by ``lower_index_expr``.
        idx: Non-negative flattened linear index.
        linear_var: Variable name used in ``expr``.

    Returns:
        Evaluated non-negative integer storage element offset.

    Raises:
        ValueError: If ``expr`` contains unsupported syntax or operations.
    """
    py_expr = re.sub(r"\b(\d+)u\b", r"\1", expr).replace("/", "//")
    try:
        tree = ast.parse(py_expr, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"invalid index expression {expr!r}") from exc

    def _eval(node: ast.AST) -> int:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, int)
            and not isinstance(node.value, bool)
        ):
            return int(node.value)
        if isinstance(node, ast.Name) and node.id == linear_var:
            return int(idx)
        if isinstance(node, ast.BinOp):
            lv = _eval(node.left)
            rv = _eval(node.right)
            if isinstance(node.op, ast.Add):
                return lv + rv
            if isinstance(node.op, ast.Sub):
                return lv - rv
            if isinstance(node.op, ast.Mult):
                return lv * rv
            if isinstance(node.op, ast.FloorDiv):
                return lv // rv
            if isinstance(node.op, ast.Mod):
                return lv % rv
        raise ValueError(f"unsupported index AST node: {ast.dump(node)}")

    return _eval(tree)


# ---- Lesson 170: forge-wgsl-elementwise -------------------------------------

_WGSL_WORKGROUP_SIZE: int = 256

_WGSL_MATH_HELPERS: str = """fn forge_silu(x: f32) -> f32 {
    return x / (1.0 + exp(-x));
}
fn forge_relu(x: f32) -> f32 {
    return max(x, 0.0);
}
fn forge_rsqrt(x: f32) -> f32 {
    return inverseSqrt(x);
}
fn forge_tanh(x: f32) -> f32 {
    return tanh(clamp(x, -20.0, 20.0));
}
fn forge_pow(a: f32, b: f32) -> f32 {
    if (b == 2.0) { return a * a; }
    if (b == 3.0) { return a * a * a; }
    return pow(a, b);
}
"""

_WGPU_DEVICE_CACHE: list[Any] = []


def get_wgpu_device() -> Any:
    """Return a shared ``wgpu.GPUDevice`` configured for compute shaders."""
    if not _WGPU_DEVICE_CACHE:
        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        if adapter is None:
            raise RuntimeError("no WebGPU adapter available")
        _WGPU_DEVICE_CACHE.append(adapter.request_device_sync())
    return _WGPU_DEVICE_CACHE[0]


def _create_forge_layouts(device: Any) -> tuple[Any, Any]:
    """Create the shared 3-binding ``(bind_group_layout, pipeline_layout)`` for forge shaders."""
    bgl = device.create_bind_group_layout(
        entries=[
            {
                "binding": 0,
                "visibility": wgpu.ShaderStage.COMPUTE,
                "buffer": {"type": wgpu.BufferBindingType.storage},
            },
            {
                "binding": 1,
                "visibility": wgpu.ShaderStage.COMPUTE,
                "buffer": {"type": wgpu.BufferBindingType.read_only_storage},
            },
            {
                "binding": 2,
                "visibility": wgpu.ShaderStage.COMPUTE,
                "buffer": {"type": wgpu.BufferBindingType.uniform},
            },
        ]
    )
    pl = device.create_pipeline_layout(bind_group_layouts=[bgl])
    return bgl, pl


def _wgsl_f32_literal(val: float) -> str:
    """Format a Python float as a valid WGSL ``f32`` literal."""
    if math.isnan(val):
        return "0.0"
    if math.isinf(val):
        return "3.4028234e38" if val > 0 else "-3.4028234e38"
    s = f"{float(val):.8g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s


def _pad_uniform_u32s(values: list[int]) -> bytes:
    """Pack a list of ``u32`` integers padded to a multiple of 4 words (16 bytes)."""
    padded = list(values)
    while len(padded) % 4 != 0 or len(padded) == 0:
        padded.append(0)
    return struct.pack(f"<{len(padded)}I", *(v & 0xFFFFFFFF for v in padded))


def _view_axis_plan(
    view: ViewDescriptor,
    target_shape: tuple[int, ...],
) -> tuple[str, list[tuple[int, int, int]]]:
    """Classify an aligned view into ``contiguous``, ``scalar``, or ``strided`` axis triples.

    Returns ``(mode, axes)`` where each axis triple is ``(tail_div, dim_mod, stride)``
    with ``dim_mod == 0`` for the outermost surviving axis (meaning skip modulo).
    Because the structural mode and surviving axis indices depend only on
    0/1 broadcast specialization, dynamic extents never alter the shader text.
    """
    aligned = lower_broadcast_view(view, target_shape)
    if aligned.numel <= 1 or not aligned.shape or all(st == 0 for st in aligned.strides):
        return ("scalar", [])
    if aligned.is_contiguous():
        return ("contiguous", [])
    ndim = len(aligned.shape)
    tails = [1] * ndim
    running = 1
    for d in range(ndim - 1, -1, -1):
        tails[d] = running
        running *= aligned.shape[d]
    heads = [1] * ndim
    running = 1
    for d in range(ndim):
        heads[d] = running
        running *= aligned.shape[d]
    axes: list[tuple[int, int, int]] = []
    for d in range(ndim):
        if aligned.shape[d] <= 1 or aligned.strides[d] == 0:
            continue
        mod_val = 0 if heads[d] == 1 else aligned.shape[d]
        axes.append((tails[d], mod_val, aligned.strides[d]))
    if not axes:
        return ("scalar", [])
    return ("strided", axes)


def _dynamic_view_wgsl(
    buf_name: str,
    prefix: str,
    mode: str,
    n_axes: int,
    linear_var: str,
    fields: list[str],
) -> str:
    """Emit a WGSL storage read expression using uniform fields appended to ``fields``."""
    off_field = f"{prefix}_off"
    fields.append(off_field)
    if mode == "scalar":
        return f"{buf_name}[params.{off_field}]"
    if mode == "contiguous":
        return f"{buf_name}[params.{off_field} + {linear_var}]"
    terms = [f"params.{off_field}"]
    for k in range(n_axes):
        d_f = f"{prefix}_d{k}"
        m_f = f"{prefix}_m{k}"
        s_f = f"{prefix}_s{k}"
        fields.extend([d_f, m_f, s_f])
        terms.append(f"((({linear_var} / params.{d_f}) % params.{m_f}) * params.{s_f})")
    return f"{buf_name}[{' + '.join(terms)}]"


def _pack_dynamic_view_u32s(
    base_elem_off: int,
    view: ViewDescriptor,
    target_shape: tuple[int, ...],
) -> list[int]:
    """Pack uniform ``u32`` words matching ``_dynamic_view_wgsl`` for ``view``."""
    mode, axes = _view_axis_plan(view, target_shape)
    aligned = lower_broadcast_view(view, target_shape)
    words = [base_elem_off + aligned.offset]
    if mode == "strided":
        for tail_div, dim_mod, stride in axes:
            # When dim_mod == 0 (outermost axis), use a large modulus that preserves quotient
            mod_u = dim_mod if dim_mod > 0 else 0x7FFFFFFF
            words.extend([tail_div, mod_u, stride])
    return words


def _params_struct_wgsl(fields: list[str]) -> str:
    """Emit a 16-byte-aligned WGSL ``Params`` struct with flat ``u32`` fields."""
    padded = list(fields)
    pad_idx = 0
    while len(padded) % 4 != 0 or len(padded) == 0:
        padded.append(f"_pad{pad_idx}")
        pad_idx += 1
    lines = ["struct Params {"]
    for f_name in padded:
        lines.append(f"    {f_name}: u32,")
    lines.append("};")
    return "\n".join(lines)


def _wgsl_op_expr(node: Node, expr_map: dict[str, str]) -> str:
    """Emit the WGSL RHS expression computing SSA ``node`` from ``expr_map``.

    Args:
        node: Elementwise or ``contiguous`` SSA node.
        expr_map: Mapping from producer SSA node name to WGSL variable/expression.

    Returns:
        WGSL expression string (type ``f32`` or ``bool`` for comparisons).

    Raises:
        GraphError: If ``node.op`` is not supported in WGSL scalar codegen.
    """
    op = node.op
    if op == "contiguous":
        return expr_map[node.inputs[0]]
    if op in UNARY_OPS:
        x = expr_map[node.inputs[0]]
        if op == "neg":
            return f"(-({x}))"
        if op == "exp":
            return f"exp({x})"
        if op == "log":
            return f"log({x})"
        if op == "sqrt":
            return f"sqrt({x})"
        if op == "rsqrt":
            return f"forge_rsqrt({x})"
        if op == "silu":
            return f"forge_silu({x})"
        if op == "relu":
            return f"forge_relu({x})"
        if op == "tanh":
            return f"forge_tanh({x})"
    if op in BINARY_OPS:
        a = expr_map[node.inputs[0]]
        b = expr_map[node.inputs[1]]
        if op == "add":
            return f"({a} + {b})"
        if op == "sub":
            return f"({a} - {b})"
        if op == "mul":
            return f"({a} * {b})"
        if op == "div":
            return f"({a} / {b})"
        if op == "pow":
            return f"forge_pow({a}, {b})"
        if op == "gt":
            return f"({a} > {b})"
        if op == "lt":
            return f"({a} < {b})"
        if op == "eq":
            return f"({a} == {b})"
    if op == "where":
        c = expr_map[node.inputs[0]]
        a = expr_map[node.inputs[1]]
        b = expr_map[node.inputs[2]]
        return f"select({b}, {a}, {c})"
    raise GraphError(f"unsupported WGSL elementwise op {op!r}")


def _ordered_external_operands(kernel: FusedKernel) -> list[str]:
    """Return external non-const operand names referenced by ``kernel.nodes`` in deterministic order."""
    node_set = set(kernel.nodes)
    seen: list[str] = []
    for n in kernel.nodes:
        nd = kernel.node_map[n]
        for inp in nd.inputs:
            if inp in node_set:
                continue
            if kernel.node_map[inp].op == "const":
                continue
            if inp not in seen:
                seen.append(inp)
    return seen


def emit_elementwise_wgsl(
    kernel: FusedKernel,
    offsets: dict[str, int] | None = None,
) -> str:
    """Generate a single WGSL compute shader for a fused elementwise or copy ``FusedKernel``.

    Uses the single-arena binding layout (``binding(0)`` read-write ``arena``,
    ``binding(1)`` read-only ``weights``, ``binding(2)`` 16-byte-aligned
    ``params`` uniform struct). Runtime offsets and dynamic strides are passed
    via ``params`` so shaders remain reusable across shapes and arena offsets.

    Args:
        kernel: Fused elementwise or contiguous-copy ``FusedKernel``.
        offsets: Optional arena byte-offset map (validated if provided).

    Returns:
        Complete WGSL shader source string.
    """
    if offsets is not None:
        for out in kernel.outputs:
            if out not in offsets:
                raise GraphError(f"missing output offset for {out!r}")

    fields: list[str] = ["numel"]
    ext_ops = _ordered_external_operands(kernel)
    expr_map: dict[str, str] = {}
    body: list[str] = []

    for i, op_name in enumerate(ext_ops):
        root = kernel.input_roots[op_name]
        buf = "weights" if root in kernel.weight_inputs else "arena"
        vd = kernel.input_views[op_name]
        mode, axes = _view_axis_plan(vd, kernel.output_shape)
        read_expr = _dynamic_view_wgsl(buf, f"in{i}", mode, len(axes), "idx", fields)
        op_node = kernel.node_map[op_name]
        vname = f"v_in_{i}"
        if op_node.type is not None and op_node.type.dtype == "bool":
            body.append(f"    let {vname}: bool = ({read_expr} != 0.0);")
        else:
            body.append(f"    let {vname}: f32 = {read_expr};")
        expr_map[op_name] = vname

    for n, nd in kernel.node_map.items():
        if nd.op == "const":
            arr = np.asarray(nd.attrs["value"])
            if nd.type is not None and nd.type.dtype == "bool":
                expr_map[n] = "true" if bool(arr.reshape(-1)[0]) else "false"
            else:
                expr_map[n] = _wgsl_f32_literal(float(arr.reshape(-1)[0]))

    for idx_n, n in enumerate(kernel.nodes):
        nd = kernel.node_map[n]
        rhs = _wgsl_op_expr(nd, expr_map)
        vname = f"t_{idx_n}"
        wtype = "bool" if (nd.type is not None and nd.type.dtype == "bool") else "f32"
        body.append(f"    let {vname}: {wtype} = {rhs};")
        expr_map[n] = vname

    for oi, out_name in enumerate(kernel.outputs):
        f_out = f"out{oi}_off"
        fields.append(f_out)
        nd = kernel.node_map[out_name]
        val_expr = expr_map[out_name]
        if nd.type is not None and nd.type.dtype == "bool":
            val_expr = f"select(0.0, 1.0, {val_expr})"
        body.append(f"    arena[params.{f_out} + idx] = {val_expr};")

    params_struct = _params_struct_wgsl(fields)
    lines = [
        params_struct,
        "",
        "@group(0) @binding(0) var<storage, read_write> arena: array<f32>;",
        "@group(0) @binding(1) var<storage, read> weights: array<f32>;",
        "@group(0) @binding(2) var<uniform> params: Params;",
        "",
        _WGSL_MATH_HELPERS,
        f"@compute @workgroup_size({_WGSL_WORKGROUP_SIZE})",
        "fn main(@builtin(global_invocation_id) gid: vec3<u32>) {",
        "    let idx: u32 = gid.x;",
        "    if (idx >= params.numel) { return; }",
        *body,
        "}",
    ]
    return "\n".join(lines) + "\n"


def pack_elementwise_params(
    kernel: FusedKernel,
    arena_offsets: dict[str, int],
    weight_offsets: dict[str, int] | None = None,
) -> tuple[bytes, tuple[int, int, int]]:
    """Pack uniform ``Params`` bytes and compute workgroup grid for an elementwise kernel.

    Args:
        kernel: Fused elementwise or contiguous-copy ``FusedKernel``.
        arena_offsets: Byte offsets of activation buffers in ``arena``.
        weight_offsets: Byte offsets of immutable weight buffers in ``weights``.

    Returns:
        Tuple ``(params_bytes, (gx, gy, gz))``.
    """
    w_offs = weight_offsets or {}
    numel = math.prod(kernel.output_shape) if kernel.output_shape else 1
    words: list[int] = [numel]
    for op_name in _ordered_external_operands(kernel):
        root = kernel.input_roots[op_name]
        byte_off = w_offs[root] if root in kernel.weight_inputs else arena_offsets[root]
        words.extend(
            _pack_dynamic_view_u32s(byte_off // 4, kernel.input_views[op_name], kernel.output_shape)
        )
    for out_name in kernel.outputs:
        words.append(arena_offsets[out_name] // 4)
    gx = max(1, (numel + _WGSL_WORKGROUP_SIZE - 1) // _WGSL_WORKGROUP_SIZE)
    return _pad_uniform_u32s(words), (gx, 1, 1)


def run_wgsl_kernel(
    wgsl: str,
    arena_data: np.ndarray,
    weights_data: np.ndarray,
    params_bytes: bytes,
    workgroups: tuple[int, int, int],
) -> np.ndarray:
    """Compile and execute a single forge WGSL kernel on WebGPU and return updated ``arena_data``.

    Args:
        wgsl: WGSL compute shader source using bindings 0 (arena), 1 (weights), 2 (params).
        arena_data: Contiguous 1D ``float32`` NumPy array representing the arena buffer.
        weights_data: Contiguous 1D ``float32`` NumPy array representing the weights buffer.
        params_bytes: 16-byte-aligned uniform parameter buffer bytes.
        workgroups: 3D dispatch counts ``(gx, gy, gz)``.

    Returns:
        1D ``float32`` NumPy array read back from the GPU arena buffer.
    """
    device = get_wgpu_device()
    arena_arr = np.ascontiguousarray(arena_data, dtype=np.float32)
    weights_arr = np.ascontiguousarray(
        weights_data if weights_data.size > 0 else np.zeros(4, dtype=np.float32),
        dtype=np.float32,
    )
    arena_nbytes = max(16, arena_arr.nbytes)
    weights_nbytes = max(16, weights_arr.nbytes)

    arena_buf = device.create_buffer(
        size=arena_nbytes,
        usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST,
    )
    weights_buf = device.create_buffer(
        size=weights_nbytes,
        usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
    )
    params_buf = device.create_buffer(
        size=max(16, len(params_bytes)),
        usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
    )
    device.queue.write_buffer(arena_buf, 0, arena_arr)
    device.queue.write_buffer(weights_buf, 0, weights_arr)
    device.queue.write_buffer(params_buf, 0, params_bytes)

    bgl, pl = _create_forge_layouts(device)
    module = device.create_shader_module(code=wgsl)
    pipeline = device.create_compute_pipeline(
        layout=pl,
        compute={"module": module, "entry_point": "main"},
    )
    bind_group = device.create_bind_group(
        layout=bgl,
        entries=[
            {"binding": 0, "resource": {"buffer": arena_buf, "offset": 0, "size": arena_nbytes}},
            {
                "binding": 1,
                "resource": {"buffer": weights_buf, "offset": 0, "size": weights_nbytes},
            },
            {
                "binding": 2,
                "resource": {"buffer": params_buf, "offset": 0, "size": max(16, len(params_bytes))},
            },
        ],
    )

    encoder = device.create_command_encoder()
    cpass = encoder.begin_compute_pass()
    cpass.set_pipeline(pipeline)
    cpass.set_bind_group(0, bind_group)
    cpass.dispatch_workgroups(*workgroups)
    cpass.end()
    device.queue.submit([encoder.finish()])
    raw = device.queue.read_buffer(arena_buf, size=arena_arr.nbytes)
    return np.frombuffer(raw, dtype=np.float32).copy()


# ---- Lesson 180: forge-wgsl-reduction ---------------------------------------

_WGSL_REDUCE_WG: int = 64


def _partition_reduction_kernel(
    kernel: FusedKernel,
) -> tuple[list[str], str, list[str], list[str]]:
    """Split a reduction ``FusedKernel`` into ``(prologue, reduce_name, scalar_epilogue, full_epilogue)``.

    Args:
        kernel: Fused reduction ``FusedKernel`` containing one reduction node.

    Returns:
        Four-tuple separating pre-reduction ops, the reduction node name,
        reduced-shape epilogue ops, and full-row broadcast epilogue ops.

    Raises:
        GraphError: If ``kernel`` does not contain exactly one reduction op.
    """
    red_names = [n for n in kernel.nodes if kernel.node_map[n].op in REDUCE_OPS]
    if len(red_names) != 1:
        raise GraphError(f"reduction kernel {kernel.name!r} must have 1 reduce op, got {red_names}")
    red_name = red_names[0]
    red_idx = kernel.nodes.index(red_name)
    red_node = kernel.node_map[red_name]
    assert red_node.type is not None
    red_out_shape = red_node.type.shape
    prologue = list(kernel.nodes[:red_idx])
    scalar_epi: list[str] = []
    full_epi: list[str] = []
    for n in kernel.nodes[red_idx + 1 :]:
        nd = kernel.node_map[n]
        assert nd.type is not None
        if nd.type.shape == red_out_shape:
            scalar_epi.append(n)
        else:
            full_epi.append(n)
    return prologue, red_name, scalar_epi, full_epi


def emit_reduction_wgsl(
    kernel: FusedKernel,
    offsets: dict[str, int] | None = None,
) -> str:
    """Generate a shared-memory tree-reduction WGSL shader for a fused reduction kernel.

    Uses sequential-addressing workgroup tree reduction with uniform
    ``workgroupBarrier()`` control flow and strided thread loops for arbitrary
    reduction extents. Supports fused prologues, scalar epilogues, and
    broadcast full-row epilogues (such as RMSNorm and Softmax).

    Args:
        kernel: Fused reduction ``FusedKernel``.
        offsets: Optional arena byte-offset map (validated if provided).

    Returns:
        Complete WGSL shader source string.
    """
    if offsets is not None:
        for out in kernel.outputs:
            if out not in offsets:
                raise GraphError(f"missing output offset for {out!r}")

    prologue, red_name, scalar_epi, full_epi = _partition_reduction_kernel(kernel)
    red_node = kernel.node_map[red_name]
    red_in_node = kernel.node_map[red_node.inputs[0]]
    assert red_in_node.type is not None and red_node.type is not None
    full_shape = red_in_node.type.shape
    red_out_shape = red_node.type.shape
    is_sum = red_node.op == "sum"

    fields: list[str] = ["outer_size", "reduce_size", "inner_size"]
    ext_ops = _ordered_external_operands(kernel)

    # Map constant nodes
    const_exprs: dict[str, str] = {}
    for n, nd in kernel.node_map.items():
        if nd.op == "const":
            arr = np.asarray(nd.attrs["value"])
            if nd.type is not None and nd.type.dtype == "bool":
                const_exprs[n] = "true" if bool(arr.reshape(-1)[0]) else "false"
            else:
                const_exprs[n] = _wgsl_f32_literal(float(arr.reshape(-1)[0]))

    # Classify external operands: used in full-shape loops vs scalar epilogue
    scalar_set = set(scalar_epi)
    full_nodes = set(prologue) | {red_name} | set(full_epi)
    ext_full_idx: dict[str, tuple[str, str, int]] = {}
    ext_scalar_idx: dict[str, tuple[str, str, int]] = {}

    for i, op_name in enumerate(ext_ops):
        root = kernel.input_roots[op_name]
        buf = "weights" if root in kernel.weight_inputs else "arena"
        vd = kernel.input_views[op_name]
        used_in_full = any(op_name in kernel.node_map[n].inputs for n in full_nodes)
        used_in_scalar = any(op_name in kernel.node_map[n].inputs for n in scalar_set)
        if used_in_full:
            mode, axes = _view_axis_plan(vd, full_shape)
            expr = _dynamic_view_wgsl(buf, f"fin{i}", mode, len(axes), "full_idx", fields)
            ext_full_idx[op_name] = (expr, mode, len(axes))
        if used_in_scalar:
            mode_s, axes_s = _view_axis_plan(vd, red_out_shape)
            expr_s = _dynamic_view_wgsl(buf, f"sin{i}", mode_s, len(axes_s), "row", fields)
            ext_scalar_idx[op_name] = (expr_s, mode_s, len(axes_s))

    # Reserve output offset fields
    out_fields: dict[str, str] = {}
    for oi, out_name in enumerate(kernel.outputs):
        f_out = f"out{oi}_off"
        fields.append(f_out)
        out_fields[out_name] = f_out

    # Prologue loop body
    pro_lines: list[str] = []
    pro_exprs: dict[str, str] = dict(const_exprs)
    for i, op_name in enumerate(ext_ops):
        if op_name in ext_full_idx:
            read_e = ext_full_idx[op_name][0]
            op_nd = kernel.node_map[op_name]
            vname = f"p_in_{i}"
            if op_nd.type is not None and op_nd.type.dtype == "bool":
                pro_lines.append(f"        let {vname}: bool = ({read_e} != 0.0);")
            else:
                pro_lines.append(f"        let {vname}: f32 = {read_e};")
            pro_exprs[op_name] = vname

    for idx_n, n in enumerate(prologue):
        nd = kernel.node_map[n]
        rhs = _wgsl_op_expr(nd, pro_exprs)
        vname = f"p_{idx_n}"
        wtype = "bool" if (nd.type is not None and nd.type.dtype == "bool") else "f32"
        pro_lines.append(f"        let {vname}: {wtype} = {rhs};")
        pro_exprs[n] = vname
        if n in out_fields:
            store_v = f"select(0.0, 1.0, {vname})" if wtype == "bool" else vname
            pro_lines.append(f"        arena[params.{out_fields[n]} + full_idx] = {store_v};")

    red_in_expr = pro_exprs[red_node.inputs[0]]
    init_val = "0.0" if is_sum else "-3.4028234e38"
    acc_update = (
        f"        local_acc = local_acc + {red_in_expr};"
        if is_sum
        else f"        local_acc = max(local_acc, {red_in_expr});"
    )
    tree_combine = (
        "sdata[lid] = sdata[lid] + sdata[lid + stride];"
        if is_sum
        else "sdata[lid] = max(sdata[lid], sdata[lid + stride]);"
    )

    # Scalar epilogue
    scalar_lines: list[str] = []
    scalar_exprs: dict[str, str] = dict(const_exprs)
    scalar_exprs[red_name] = "reduced_val"
    for i, op_name in enumerate(ext_ops):
        if op_name in ext_scalar_idx:
            read_e = ext_scalar_idx[op_name][0]
            op_nd = kernel.node_map[op_name]
            vname = f"s_in_{i}"
            if op_nd.type is not None and op_nd.type.dtype == "bool":
                scalar_lines.append(f"    let {vname}: bool = ({read_e} != 0.0);")
            else:
                scalar_lines.append(f"    let {vname}: f32 = {read_e};")
            scalar_exprs[op_name] = vname

    if red_name in out_fields:
        scalar_lines.append(
            f"    if (lid == 0u) {{ arena[params.{out_fields[red_name]} + row] = reduced_val; }}"
        )

    for idx_n, n in enumerate(scalar_epi):
        nd = kernel.node_map[n]
        rhs = _wgsl_op_expr(nd, scalar_exprs)
        vname = f"se_{idx_n}"
        wtype = "bool" if (nd.type is not None and nd.type.dtype == "bool") else "f32"
        scalar_lines.append(f"    let {vname}: {wtype} = {rhs};")
        scalar_exprs[n] = vname
        if n in out_fields:
            store_v = f"select(0.0, 1.0, {vname})" if wtype == "bool" else vname
            scalar_lines.append(
                f"    if (lid == 0u) {{ arena[params.{out_fields[n]} + row] = {store_v}; }}"
            )

    # Full-row broadcast epilogue (e.g. RMSNorm x * rsqrt * w or Softmax exp / sum)
    full_epi_lines: list[str] = []
    if full_epi:
        full_epi_lines.extend(
            [
                f"    for (var j: u32 = lid; j < params.reduce_size; j = j + {_WGSL_REDUCE_WG}u) {{",
                (
                    "        let full_idx: u32 = outer_i * params.reduce_size * params.inner_size"
                    " + j * params.inner_size + inner_i;"
                ),
            ]
        )
        fe_exprs: dict[str, str] = dict(scalar_exprs)
        # Re-read needed external full-shape operands and recompute needed prologue nodes
        needed_from_pro: set[str] = set()
        for n in full_epi:
            for inp in kernel.node_map[n].inputs:
                if inp in prologue:
                    needed_from_pro.add(inp)
        # Transitive closure inside prologue
        pro_set = set(prologue)
        stack = list(needed_from_pro)
        while stack:
            cur = stack.pop()
            for inp in kernel.node_map[cur].inputs:
                if inp in pro_set and inp not in needed_from_pro:
                    needed_from_pro.add(inp)
                    stack.append(inp)

        needed_ext: set[str] = set()
        for n in (*[p for p in prologue if p in needed_from_pro], *full_epi):
            for inp in kernel.node_map[n].inputs:
                if inp in ext_full_idx:
                    needed_ext.add(inp)

        for i, op_name in enumerate(ext_ops):
            if op_name in needed_ext:
                read_e = ext_full_idx[op_name][0]
                op_nd = kernel.node_map[op_name]
                vname = f"fe_in_{i}"
                if op_nd.type is not None and op_nd.type.dtype == "bool":
                    full_epi_lines.append(f"        let {vname}: bool = ({read_e} != 0.0);")
                else:
                    full_epi_lines.append(f"        let {vname}: f32 = {read_e};")
                fe_exprs[op_name] = vname

        for idx_p, n in enumerate(prologue):
            if n not in needed_from_pro:
                continue
            nd = kernel.node_map[n]
            rhs = _wgsl_op_expr(nd, fe_exprs)
            vname = f"fep_{idx_p}"
            wtype = "bool" if (nd.type is not None and nd.type.dtype == "bool") else "f32"
            full_epi_lines.append(f"        let {vname}: {wtype} = {rhs};")
            fe_exprs[n] = vname

        for idx_n, n in enumerate(full_epi):
            nd = kernel.node_map[n]
            rhs = _wgsl_op_expr(nd, fe_exprs)
            vname = f"fe_{idx_n}"
            wtype = "bool" if (nd.type is not None and nd.type.dtype == "bool") else "f32"
            full_epi_lines.append(f"        let {vname}: {wtype} = {rhs};")
            fe_exprs[n] = vname
            if n in out_fields:
                store_v = f"select(0.0, 1.0, {vname})" if wtype == "bool" else vname
                full_epi_lines.append(
                    f"        arena[params.{out_fields[n]} + full_idx] = {store_v};"
                )
        full_epi_lines.append("    }")

    params_struct = _params_struct_wgsl(fields)
    lines = [
        params_struct,
        "",
        "@group(0) @binding(0) var<storage, read_write> arena: array<f32>;",
        "@group(0) @binding(1) var<storage, read> weights: array<f32>;",
        "@group(0) @binding(2) var<uniform> params: Params;",
        f"var<workgroup> sdata: array<f32, {_WGSL_REDUCE_WG}>;",
        "",
        _WGSL_MATH_HELPERS,
        f"@compute @workgroup_size({_WGSL_REDUCE_WG})",
        "fn main(",
        "    @builtin(workgroup_id) wid: vec3<u32>,",
        "    @builtin(local_invocation_id) lid_vec: vec3<u32>,",
        ") {",
        "    let row: u32 = wid.x;",
        "    let lid: u32 = lid_vec.x;",
        "    let outer_i: u32 = row / params.inner_size;",
        "    let inner_i: u32 = row % params.inner_size;",
        f"    var local_acc: f32 = {init_val};",
        f"    for (var j: u32 = lid; j < params.reduce_size; j = j + {_WGSL_REDUCE_WG}u) {{",
        (
            "        let full_idx: u32 = outer_i * params.reduce_size * params.inner_size"
            " + j * params.inner_size + inner_i;"
        ),
        *pro_lines,
        acc_update,
        "    }",
        "    sdata[lid] = local_acc;",
        "    workgroupBarrier();",
        f"    var stride: u32 = {_WGSL_REDUCE_WG // 2}u;",
        "    loop {",
        "        if (stride == 0u) { break; }",
        "        if (lid < stride) {",
        f"            {tree_combine}",
        "        }",
        "        workgroupBarrier();",
        "        stride = stride >> 1u;",
        "    }",
        "    let reduced_val: f32 = sdata[0u];",
        *scalar_lines,
        *full_epi_lines,
        "}",
    ]
    return "\n".join(lines) + "\n"


def pack_reduction_params(
    kernel: FusedKernel,
    arena_offsets: dict[str, int],
    weight_offsets: dict[str, int] | None = None,
) -> tuple[bytes, tuple[int, int, int]]:
    """Pack uniform ``Params`` bytes and workgroup grid for a fused reduction kernel.

    Args:
        kernel: Fused reduction ``FusedKernel``.
        arena_offsets: Byte offsets of activation buffers in ``arena``.
        weight_offsets: Byte offsets of immutable weight buffers in ``weights``.

    Returns:
        Tuple ``(params_bytes, (gx, gy, gz))``.
    """
    w_offs = weight_offsets or {}
    prologue, red_name, scalar_epi, full_epi = _partition_reduction_kernel(kernel)
    red_node = kernel.node_map[red_name]
    red_in_node = kernel.node_map[red_node.inputs[0]]
    assert red_in_node.type is not None and red_node.type is not None
    full_shape = red_in_node.type.shape
    red_out_shape = red_node.type.shape
    axis_info = _reduction_axis_info(full_shape, red_node.attrs.get("dim", None))
    if axis_info is None:
        raise GraphError(f"unsupported multi-axis reduction in {kernel.name!r}")
    outer_size, reduce_size, inner_size = axis_info

    words: list[int] = [outer_size, reduce_size, inner_size]
    scalar_set = set(scalar_epi)
    full_nodes = set(prologue) | {red_name} | set(full_epi)
    for op_name in _ordered_external_operands(kernel):
        root = kernel.input_roots[op_name]
        byte_off = w_offs[root] if root in kernel.weight_inputs else arena_offsets[root]
        vd = kernel.input_views[op_name]
        if any(op_name in kernel.node_map[n].inputs for n in full_nodes):
            words.extend(_pack_dynamic_view_u32s(byte_off // 4, vd, full_shape))
        if any(op_name in kernel.node_map[n].inputs for n in scalar_set):
            words.extend(_pack_dynamic_view_u32s(byte_off // 4, vd, red_out_shape))
    for out_name in kernel.outputs:
        words.append(arena_offsets[out_name] // 4)
    gx = max(1, outer_size * inner_size)
    return _pad_uniform_u32s(words), (gx, 1, 1)


# ---- Lesson 190: forge-wgsl-matmul ------------------------------------------

_WGSL_TILE: int = 16


def _extract_matmul_and_epilogue(kernel: FusedKernel) -> tuple[str, list[str]]:
    """Return ``(matmul_node_name, epilogue_node_names)`` for a matmul ``FusedKernel``.

    Args:
        kernel: Fused matmul ``FusedKernel``.

    Returns:
        Tuple containing the leading ``matmul`` node name and ordered epilogue
        elementwise node names.

    Raises:
        GraphError: If the kernel does not begin with a single ``matmul`` op.
    """
    if not kernel.nodes or kernel.node_map[kernel.nodes[0]].op != "matmul":
        raise GraphError(f"matmul kernel {kernel.name!r} must start with matmul")
    return kernel.nodes[0], list(kernel.nodes[1:])


def _matmul_geometry(
    kernel: FusedKernel,
    arena_offsets: dict[str, int],
    weight_offsets: dict[str, int],
) -> tuple[int, int, int, int, int, tuple[int, int, int, int, int], tuple[int, int, int, int, int]]:
    """Compute ``(M, N, K, batch_count, h_count, a_spec, b_spec)`` for 2D or batched matmul.

    Each spec is ``(off, s0, s1, row_stride, col_stride)`` in f32 elements.
    """
    mm_name, _ = _extract_matmul_and_epilogue(kernel)
    mm_node = kernel.node_map[mm_name]
    a_op, b_op = mm_node.inputs[0], mm_node.inputs[1]
    a_root = kernel.input_roots[a_op]
    b_root = kernel.input_roots[b_op]
    a_vd = kernel.input_views[a_op]
    b_vd = kernel.input_views[b_op]
    assert mm_node.type is not None
    out_shape = mm_node.type.shape
    a_off = (weight_offsets[a_root] if a_root in kernel.weight_inputs else arena_offsets[a_root]) // 4
    b_off = (weight_offsets[b_root] if b_root in kernel.weight_inputs else arena_offsets[b_root]) // 4
    a_off += a_vd.offset
    b_off += b_vd.offset

    # Flatten leading dims into M when RHS is 2D (linear layers) and LHS is contiguous
    if len(b_vd.shape) == 2 and a_vd.is_contiguous():
        m = math.prod(a_vd.shape[:-1]) if len(a_vd.shape) > 1 else 1
        k = a_vd.shape[-1]
        n = b_vd.shape[-1]
        a_spec = (a_off, 0, 0, k, 1)
        b_spec = (b_off, 0, 0, b_vd.strides[-2], b_vd.strides[-1])
        return (m, n, k, 1, 1, a_spec, b_spec)

    # General 2D / 3D / 4D batched matmul
    m, k = a_vd.shape[-2], a_vd.shape[-1]
    n = b_vd.shape[-1]
    batch_shape = out_shape[:-2]
    batch_count = math.prod(batch_shape) if batch_shape else 1
    if len(batch_shape) == 0:
        h_count = 1
        a_b0, a_b1 = 0, 0
        b_b0, b_b1 = 0, 0
    elif len(batch_shape) == 1:
        h_count = 1
        a_ba = lower_broadcast_view(
            ViewDescriptor(0, a_vd.shape[:-2], a_vd.strides[:-2], a_vd.dtype), batch_shape
        )
        b_ba = lower_broadcast_view(
            ViewDescriptor(0, b_vd.shape[:-2], b_vd.strides[:-2], b_vd.dtype), batch_shape
        )
        a_b0, a_b1 = a_ba.strides[0], 0
        b_b0, b_b1 = b_ba.strides[0], 0
    else:
        # Fold leading batch dims into (B_outer, H_inner)
        h_count = batch_shape[-1]
        a_ba = lower_broadcast_view(
            ViewDescriptor(0, a_vd.shape[:-2], a_vd.strides[:-2], a_vd.dtype), batch_shape
        )
        b_ba = lower_broadcast_view(
            ViewDescriptor(0, b_vd.shape[:-2], b_vd.strides[:-2], b_vd.dtype), batch_shape
        )
        a_b0, a_b1 = a_ba.strides[-2], a_ba.strides[-1]
        b_b0, b_b1 = b_ba.strides[-2], b_ba.strides[-1]

    a_spec = (a_off, a_b0, a_b1, a_vd.strides[-2], a_vd.strides[-1])
    b_spec = (b_off, b_b0, b_b1, b_vd.strides[-2], b_vd.strides[-1])
    return (m, n, k, batch_count, h_count, a_spec, b_spec)


def emit_matmul_wgsl(
    kernel: FusedKernel,
    offsets: dict[str, int] | None = None,
) -> str:
    """Generate a 16x16 shared-memory tiled WGSL GEMM shader with fused register epilogue.

    Supports 2D and batched matmuls (via ``workgroup_id.z``), strided or
    transposed inputs without extra copy kernels, uniform ``workgroupBarrier()``
    control flow, and arbitrary fused epilogue DAGs applied directly to each
    thread's register accumulator before storing to ``arena``.

    Args:
        kernel: Fused matmul ``FusedKernel``.
        offsets: Optional arena byte-offset map (validated if provided).

    Returns:
        Complete WGSL shader source string.
    """
    if offsets is not None:
        for out in kernel.outputs:
            if out not in offsets:
                raise GraphError(f"missing output offset for {out!r}")

    mm_name, epilogue = _extract_matmul_and_epilogue(kernel)
    mm_node = kernel.node_map[mm_name]
    a_op, b_op = mm_node.inputs[0], mm_node.inputs[1]
    a_buf = "weights" if kernel.input_roots[a_op] in kernel.weight_inputs else "arena"
    b_buf = "weights" if kernel.input_roots[b_op] in kernel.weight_inputs else "arena"

    fields: list[str] = [
        "M",
        "N",
        "K",
        "h_count",
        "a_off",
        "a_s0",
        "a_s1",
        "a_rs",
        "a_cs",
        "b_off",
        "b_s0",
        "b_s1",
        "b_rs",
        "b_cs",
    ]

    # External operands needed by epilogue
    epilogue_ext: list[str] = []
    node_set = set(kernel.nodes)
    for n in epilogue:
        for inp in kernel.node_map[n].inputs:
            if inp in node_set or kernel.node_map[inp].op == "const":
                continue
            if inp not in epilogue_ext:
                epilogue_ext.append(inp)

    expr_map: dict[str, str] = {mm_name: "acc"}
    for n, nd in kernel.node_map.items():
        if nd.op == "const":
            arr = np.asarray(nd.attrs["value"])
            if nd.type is not None and nd.type.dtype == "bool":
                expr_map[n] = "true" if bool(arr.reshape(-1)[0]) else "false"
            else:
                expr_map[n] = _wgsl_f32_literal(float(arr.reshape(-1)[0]))

    epi_lines: list[str] = []
    for i, op_name in enumerate(epilogue_ext):
        root = kernel.input_roots[op_name]
        buf = "weights" if root in kernel.weight_inputs else "arena"
        vd = kernel.input_views[op_name]
        mode, axes = _view_axis_plan(vd, kernel.output_shape)
        read_e = _dynamic_view_wgsl(buf, f"ep{i}", mode, len(axes), "idx", fields)
        op_nd = kernel.node_map[op_name]
        vname = f"ep_in_{i}"
        if op_nd.type is not None and op_nd.type.dtype == "bool":
            epi_lines.append(f"        let {vname}: bool = ({read_e} != 0.0);")
        else:
            epi_lines.append(f"        let {vname}: f32 = {read_e};")
        expr_map[op_name] = vname

    for idx_n, n in enumerate(epilogue):
        nd = kernel.node_map[n]
        rhs = _wgsl_op_expr(nd, expr_map)
        vname = f"ep_{idx_n}"
        wtype = "bool" if (nd.type is not None and nd.type.dtype == "bool") else "f32"
        epi_lines.append(f"        let {vname}: {wtype} = {rhs};")
        expr_map[n] = vname

    for oi, out_name in enumerate(kernel.outputs):
        f_out = f"out{oi}_off"
        fields.append(f_out)
        nd = kernel.node_map[out_name]
        val_e = expr_map[out_name]
        if nd.type is not None and nd.type.dtype == "bool":
            val_e = f"select(0.0, 1.0, {val_e})"
        epi_lines.append(f"        arena[params.{f_out} + idx] = {val_e};")

    params_struct = _params_struct_wgsl(fields)
    t = _WGSL_TILE
    lines = [
        params_struct,
        "",
        "@group(0) @binding(0) var<storage, read_write> arena: array<f32>;",
        "@group(0) @binding(1) var<storage, read> weights: array<f32>;",
        "@group(0) @binding(2) var<uniform> params: Params;",
        f"var<workgroup> tile_a: array<f32, {t * t}>;",
        f"var<workgroup> tile_b: array<f32, {t * t}>;",
        "",
        _WGSL_MATH_HELPERS,
        f"@compute @workgroup_size({t}, {t}, 1)",
        "fn main(",
        "    @builtin(workgroup_id) wid: vec3<u32>,",
        "    @builtin(local_invocation_id) lid: vec3<u32>,",
        ") {",
        f"    let row: u32 = wid.y * {t}u + lid.y;",
        f"    let col: u32 = wid.x * {t}u + lid.x;",
        "    let b_idx: u32 = wid.z / params.h_count;",
        "    let h_idx: u32 = wid.z % params.h_count;",
        "    let a_base: u32 = params.a_off + b_idx * params.a_s0 + h_idx * params.a_s1;",
        "    let b_base: u32 = params.b_off + b_idx * params.b_s0 + h_idx * params.b_s1;",
        "    var acc: f32 = 0.0;",
        f"    let num_tiles: u32 = (params.K + {t - 1}u) / {t}u;",
        "    for (var ti: u32 = 0u; ti < num_tiles; ti = ti + 1u) {",
        f"        let ak: u32 = ti * {t}u + lid.x;",
        f"        let bk: u32 = ti * {t}u + lid.y;",
        "        if (row < params.M && ak < params.K) {",
        f"            tile_a[lid.y * {t}u + lid.x] = {a_buf}[a_base + row * params.a_rs + ak * params.a_cs];",
        "        } else {",
        f"            tile_a[lid.y * {t}u + lid.x] = 0.0;",
        "        }",
        "        if (bk < params.K && col < params.N) {",
        f"            tile_b[lid.y * {t}u + lid.x] = {b_buf}[b_base + bk * params.b_rs + col * params.b_cs];",
        "        } else {",
        f"            tile_b[lid.y * {t}u + lid.x] = 0.0;",
        "        }",
        "        workgroupBarrier();",
        f"        for (var kk: u32 = 0u; kk < {t}u; kk = kk + 1u) {{",
        f"            acc = fma(tile_a[lid.y * {t}u + kk], tile_b[kk * {t}u + lid.x], acc);",
        "        }",
        "        workgroupBarrier();",
        "    }",
        "    if (row < params.M && col < params.N) {",
        "        let idx: u32 = wid.z * params.M * params.N + row * params.N + col;",
        *epi_lines,
        "    }",
        "}",
    ]
    return "\n".join(lines) + "\n"


def pack_matmul_params(
    kernel: FusedKernel,
    arena_offsets: dict[str, int],
    weight_offsets: dict[str, int] | None = None,
) -> tuple[bytes, tuple[int, int, int]]:
    """Pack uniform ``Params`` bytes and 3D workgroup grid for a fused matmul kernel.

    Args:
        kernel: Fused matmul ``FusedKernel``.
        arena_offsets: Byte offsets of activation buffers in ``arena``.
        weight_offsets: Byte offsets of immutable weight buffers in ``weights``.

    Returns:
        Tuple ``(params_bytes, (gx, gy, gz))``.
    """
    w_offs = weight_offsets or {}
    _, epilogue = _extract_matmul_and_epilogue(kernel)
    m, n, k, batch_count, h_count, a_spec, b_spec = _matmul_geometry(kernel, arena_offsets, w_offs)
    words: list[int] = [m, n, k, h_count, *a_spec, *b_spec]

    epilogue_ext: list[str] = []
    node_set = set(kernel.nodes)
    for node_name in epilogue:
        for inp in kernel.node_map[node_name].inputs:
            if inp in node_set or kernel.node_map[inp].op == "const":
                continue
            if inp not in epilogue_ext:
                epilogue_ext.append(inp)

    for op_name in epilogue_ext:
        root = kernel.input_roots[op_name]
        byte_off = w_offs[root] if root in kernel.weight_inputs else arena_offsets[root]
        words.extend(
            _pack_dynamic_view_u32s(byte_off // 4, kernel.input_views[op_name], kernel.output_shape)
        )

    for out_name in kernel.outputs:
        words.append(arena_offsets[out_name] // 4)

    gx = max(1, (n + _WGSL_TILE - 1) // _WGSL_TILE)
    gy = max(1, (m + _WGSL_TILE - 1) // _WGSL_TILE)
    gz = max(1, batch_count)
    return _pad_uniform_u32s(words), (gx, gy, gz)


# ---- Lesson 200: forge-arena-runtime ----------------------------------------

@dataclass
class RuntimeStats:
    """Execution and compilation counters tracked by ``ArenaRuntime``."""

    dispatches: int = 0
    pipelines_compiled: int = 0
    arena_bytes: int = 0
    naive_bytes: int = 0
    arena_allocations: int = 0
    runs: int = 0


@dataclass
class CompiledGraph:
    """GPU-ready compiled artifact backed by one static arena and one weights buffer."""

    plan: KernelPlan
    liveness: list[LiveInterval]
    arena_plan: ArenaPlan
    weight_offsets: dict[str, int]
    weight_bytes: int
    wgsl_sources: list[str]
    pipelines: list[Any]
    workgroups: list[tuple[int, int, int]]
    uniform_bytes: bytes
    uniform_stride: int
    arena_buf: Any
    weights_buf: Any
    uniform_buf: Any
    bind_groups: list[Any]


def _emit_kernel_wgsl(kernel: FusedKernel) -> str:
    """Dispatch WGSL emission by ``kernel.kind``."""
    if kernel.kind == "matmul":
        return emit_matmul_wgsl(kernel)
    if kernel.kind == "reduction":
        return emit_reduction_wgsl(kernel)
    return emit_elementwise_wgsl(kernel)


def _pack_kernel_params(
    kernel: FusedKernel,
    arena_offsets: dict[str, int],
    weight_offsets: dict[str, int],
) -> tuple[bytes, tuple[int, int, int]]:
    """Dispatch uniform parameter packing by ``kernel.kind``."""
    if kernel.kind == "matmul":
        return pack_matmul_params(kernel, arena_offsets, weight_offsets)
    if kernel.kind == "reduction":
        return pack_reduction_params(kernel, arena_offsets, weight_offsets)
    return pack_elementwise_params(kernel, arena_offsets, weight_offsets)


class ArenaRuntime:
    """WebGPU static-arena runtime with structural WGSL pipeline caching."""

    def __init__(self, device: Any | None = None) -> None:
        self.device = device if device is not None else get_wgpu_device()
        self._bgl, self._pl = _create_forge_layouts(self.device)
        self._pipeline_cache: dict[str, Any] = {}
        self.stats = RuntimeStats()

    def get_pipeline(self, wgsl: str) -> Any:
        """Return a cached ``GPUComputePipeline`` for ``wgsl``, compiling on cache miss.

        Args:
            wgsl: WGSL compute shader source string.

        Returns:
            Compiled ``wgpu.GPUComputePipeline``.
        """
        cached = self._pipeline_cache.get(wgsl)
        if cached is not None:
            return cached
        module = self.device.create_shader_module(code=wgsl)
        pipeline = self.device.create_compute_pipeline(
            layout=self._pl,
            compute={"module": module, "entry_point": "main"},
        )
        self._pipeline_cache[wgsl] = pipeline
        self.stats.pipelines_compiled += 1
        return pipeline

    def compile_plan(
        self,
        plan: KernelPlan,
        weights: dict[str, np.ndarray] | None = None,
        *,
        weights_buf: Any | None = None,
        weight_offsets: dict[str, int] | None = None,
        weight_bytes: int | None = None,
        arena_buf: Any | None = None,
    ) -> CompiledGraph:
        """Plan static arena memory, upload immutable weights once, and cache pipelines.

        Args:
            plan: Scheduled ``KernelPlan``.
            weights: Mapping from weight input names to contiguous NumPy arrays.
            weights_buf: Optional pre-uploaded read-only weights ``GPUBuffer`` to reuse.
            weight_offsets: Byte offsets inside ``weights_buf`` when reusing it.
            weight_bytes: Total size of ``weights_buf`` when reusing it.
            arena_buf: Optional existing arena ``GPUBuffer`` reused if large enough.

        Returns:
            A ``CompiledGraph`` ready for zero-allocation execution via ``run``.
        """
        liveness = compute_liveness(plan)
        arena_plan = plan_arena(liveness, align=256)

        # Pack and upload immutable weights into one read-only GPUBuffer (unless reused)
        if weights_buf is None:
            w_dict = weights or {}
            w_offsets: dict[str, int] = {}
            w_chunks: list[np.ndarray] = []
            cursor = 0
            for inp in plan.graph.inputs:
                if not plan.graph.nodes[inp].attrs.get("is_weight", False):
                    continue
                if inp not in w_dict:
                    raise GraphError(f"missing weight array for {inp!r}")
                arr = np.ascontiguousarray(w_dict[inp], dtype=np.float32).reshape(-1)
                aligned_bytes = align_up(max(arr.nbytes, 4), 256)
                pad_elems = (aligned_bytes - arr.nbytes) // 4
                if pad_elems > 0:
                    arr = np.concatenate([arr, np.zeros(pad_elems, dtype=np.float32)])
                w_offsets[inp] = cursor
                w_chunks.append(arr)
                cursor += aligned_bytes
            w_total = max(256, cursor)
            w_flat = (
                np.concatenate(w_chunks) if w_chunks else np.zeros(64, dtype=np.float32)
            )
            weights_buf = self.device.create_buffer(
                size=w_total,
                usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
            )
            self.device.queue.write_buffer(weights_buf, 0, w_flat)
            weight_offsets = w_offsets
            weight_bytes = w_total
        else:
            assert weight_offsets is not None and weight_bytes is not None

        arena_needed = max(256, arena_plan.total_bytes)
        if arena_buf is None or arena_buf.size < arena_needed:
            arena_buf = self.device.create_buffer(
                size=arena_needed,
                usage=(
                    wgpu.BufferUsage.STORAGE
                    | wgpu.BufferUsage.COPY_SRC
                    | wgpu.BufferUsage.COPY_DST
                ),
            )
            self.stats.arena_allocations += 1

        wgsl_sources: list[str] = []
        pipelines: list[Any] = []
        workgroups: list[tuple[int, int, int]] = []
        raw_params: list[bytes] = []

        for kernel in plan.kernels:
            wgsl = _emit_kernel_wgsl(kernel)
            pipeline = self.get_pipeline(wgsl)
            p_bytes, wg = _pack_kernel_params(kernel, arena_plan.offsets, weight_offsets)
            wgsl_sources.append(wgsl)
            pipelines.append(pipeline)
            workgroups.append(wg)
            raw_params.append(p_bytes)

        # Pack all dispatch uniforms into ONE 256-byte-strided uniform GPUBuffer
        uniform_stride = max(256, max((align_up(len(b), 256) for b in raw_params), default=256))
        total_u_bytes = max(256, uniform_stride * max(1, len(raw_params)))
        u_blob = bytearray(total_u_bytes)
        for idx, p_bytes in enumerate(raw_params):
            start = idx * uniform_stride
            u_blob[start : start + len(p_bytes)] = p_bytes
        uniform_buf = self.device.create_buffer(
            size=total_u_bytes,
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
        )
        self.device.queue.write_buffer(uniform_buf, 0, bytes(u_blob))

        bind_groups: list[Any] = []
        for idx, (_pipeline, p_bytes) in enumerate(zip(pipelines, raw_params)):
            bind_groups.append(
                self.device.create_bind_group(
                    layout=self._bgl,
                    entries=[
                        {
                            "binding": 0,
                            "resource": {
                                "buffer": arena_buf,
                                "offset": 0,
                                "size": arena_buf.size,
                            },
                        },
                        {
                            "binding": 1,
                            "resource": {
                                "buffer": weights_buf,
                                "offset": 0,
                                "size": weight_bytes,
                            },
                        },
                        {
                            "binding": 2,
                            "resource": {
                                "buffer": uniform_buf,
                                "offset": idx * uniform_stride,
                                "size": max(16, len(p_bytes)),
                            },
                        },
                    ],
                )
            )

        self.stats.arena_bytes = arena_plan.total_bytes
        self.stats.naive_bytes = arena_plan.naive_bytes
        return CompiledGraph(
            plan=plan,
            liveness=liveness,
            arena_plan=arena_plan,
            weight_offsets=weight_offsets,
            weight_bytes=weight_bytes,
            wgsl_sources=wgsl_sources,
            pipelines=pipelines,
            workgroups=workgroups,
            uniform_bytes=bytes(u_blob),
            uniform_stride=uniform_stride,
            arena_buf=arena_buf,
            weights_buf=weights_buf,
            uniform_buf=uniform_buf,
            bind_groups=bind_groups,
        )

    def run(
        self,
        compiled: CompiledGraph,
        inputs: dict[str, np.ndarray],
    ) -> list[np.ndarray]:
        """Execute ``compiled`` in a single WebGPU compute pass and read back outputs.

        Args:
            compiled: Artifact returned by ``compile_plan``.
            inputs: Mapping from non-weight input names to NumPy arrays.

        Returns:
            List of NumPy arrays corresponding to ``compiled.plan.outputs``.
        """
        graph = compiled.plan.graph
        for inp in graph.inputs:
            if graph.nodes[inp].attrs.get("is_weight", False):
                continue
            if inp not in inputs:
                raise GraphError(f"missing runtime input {inp!r}")
            arr = np.ascontiguousarray(inputs[inp], dtype=np.float32)
            self.device.queue.write_buffer(compiled.arena_buf, compiled.arena_plan.offsets[inp], arr)

        encoder = self.device.create_command_encoder()
        cpass = encoder.begin_compute_pass()
        for pipeline, bind_group, wg in zip(
            compiled.pipelines, compiled.bind_groups, compiled.workgroups
        ):
            cpass.set_pipeline(pipeline)
            cpass.set_bind_group(0, bind_group)
            cpass.dispatch_workgroups(*wg)
        cpass.end()
        self.device.queue.submit([encoder.finish()])

        self.stats.dispatches += len(compiled.pipelines)
        self.stats.runs += 1

        results: list[np.ndarray] = []
        for out_name in compiled.plan.outputs:
            root = resolve_buffer_root(graph, out_name)
            nd = graph.nodes[out_name]
            assert nd.type is not None
            nbytes = nd.type.numel * 4
            raw = self.device.queue.read_buffer(
                compiled.arena_buf,
                buffer_offset=compiled.arena_plan.offsets[root],
                size=nbytes,
            )
            arr_f32 = np.frombuffer(raw, dtype=np.float32).reshape(nd.type.shape).copy()
            if nd.type.dtype == "bool":
                results.append(arr_f32 != 0.0)
            else:
                results.append(arr_f32)
        return results

    def benchmark(
        self,
        compiled: CompiledGraph,
        inputs: dict[str, np.ndarray],
        *,
        warmup: int = 3,
        iters: int = 20,
    ) -> tuple[list[np.ndarray], float]:
        """Measure GPU-synced mean execution latency (ms) of ``compiled`` on ``inputs``.

        Runs ``warmup`` full executions, then submits ``iters`` back-to-back
        executions in a single command buffer and syncs via GPU readback so
        measurement reflects actual GPU execution rather than host submission overhead.

        Args:
            compiled: Compiled artifact to time.
            inputs: Runtime input arrays.
            warmup: Number of untimed warmup runs.
            iters: Number of timed GPU iterations.

        Returns:
            Tuple ``(outputs, mean_ms)``.
        """
        out: list[np.ndarray] = []
        for _ in range(warmup):
            out = self.run(compiled, inputs)

        graph = compiled.plan.graph
        for inp in graph.inputs:
            if graph.nodes[inp].attrs.get("is_weight", False):
                continue
            arr = np.ascontiguousarray(inputs[inp], dtype=np.float32)
            self.device.queue.write_buffer(compiled.arena_buf, compiled.arena_plan.offsets[inp], arr)

        n_iters = max(1, iters)
        t0 = time.perf_counter()
        encoder = self.device.create_command_encoder()
        cpass = encoder.begin_compute_pass()
        for _ in range(n_iters):
            for pipeline, bind_group, wg in zip(
                compiled.pipelines, compiled.bind_groups, compiled.workgroups
            ):
                cpass.set_pipeline(pipeline)
                cpass.set_bind_group(0, bind_group)
                cpass.dispatch_workgroups(*wg)
        cpass.end()
        self.device.queue.submit([encoder.finish()])
        # Force GPU synchronization via output readback
        first_out = compiled.plan.outputs[0]
        first_root = resolve_buffer_root(graph, first_out)
        self.device.queue.read_buffer(
            compiled.arena_buf,
            buffer_offset=compiled.arena_plan.offsets[first_root],
            size=16,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / n_iters
        return out, elapsed_ms


# ---- Lesson 210: forge-torch-compile ----------------------------------------

@dataclass
class CompileStats:
    """Guard, cache, and compilation metrics for ``CompiledModule``."""

    compiles: int = 0
    cache_hits: int = 0
    guard_failures: int = 0


@dataclass
class _CacheEntry:
    """Cached guarded compilation artifact supporting dynamic shape re-specialization."""

    guards: list[Guard]
    base_graph: Graph
    input_names: tuple[str, ...]
    weights: dict[str, np.ndarray]
    weights_buf: Any
    weight_offsets: dict[str, int]
    weight_bytes: int
    arena_buf: Any
    by_shape: dict[tuple[tuple[int, ...], ...], CompiledGraph] = field(default_factory=dict)


def optimize_graph(graph: Graph, *, assume_finite: bool = False) -> Graph:
    """Run the standard frontend optimization pipeline on ``graph``.

    Runs type inference, CSE, DCE, fixed-point algebraic simplification and
    constant folding, view folding, and a final type inference pass.

    Args:
        graph: Input SSA graph.
        assume_finite: Passed through to ``simplify_algebra``.

    Returns:
        Optimized, view-folded, typed ``Graph``.
    """
    g = infer_types(graph.clone())
    g = eliminate_common_subexpressions(g)
    g = eliminate_dead_code(g)
    g = simplify_algebra(g, assume_finite=assume_finite)
    g = fold_views(g)
    return infer_types(g)


def _respecialize_graph_shapes(
    base_graph: Graph,
    runtime_shapes: dict[str, tuple[int, ...]],
) -> Graph:
    """Instantiate concrete node shapes on ``base_graph`` for new guarded ``runtime_shapes``."""
    g = base_graph.clone()
    for name, shape in runtime_shapes.items():
        nd = g.nodes[name]
        assert nd.type is not None
        nd.type = TensorType.contiguous(shape, nd.type.dtype)

    for name in g.topo_sort():
        nd = g.nodes[name]
        if nd.op in ("reshape", "expand") and "sym_shape" in nd.attrs:
            resolved: list[int] = []
            for item in nd.attrs["sym_shape"]:
                if isinstance(item, tuple):
                    inp_name, axis = item
                    resolved.append(runtime_shapes[inp_name][axis])
                else:
                    resolved.append(int(item))
            nd.attrs["shape"] = tuple(resolved)
        elif nd.op == "slice" and "sym_stops" in nd.attrs:
            stops: list[int] = []
            for item in nd.attrs["sym_stops"]:
                if isinstance(item, tuple):
                    inp_name, axis = item
                    stops.append(runtime_shapes[inp_name][axis])
                else:
                    stops.append(int(item))
            nd.attrs["stops"] = tuple(stops)
        # Clear stale view metadata so fold_views recomputes exact strides for new shapes
        nd.attrs.pop("view", None)
        nd.attrs.pop("view_root", None)
        nd.attrs.pop("source_view", None)
        nd.attrs.pop("source_root", None)

    return fold_views(infer_types(g))


class CompiledModule:
    """``torch.compile``-style guarded WebGPU wrapper around a PyTorch ``nn.Module``."""

    def __init__(
        self,
        module: nn.Module,
        *,
        runtime: ArenaRuntime | None = None,
        assume_finite: bool = False,
    ) -> None:
        self.module = module
        self.runtime = runtime if runtime is not None else ArenaRuntime()
        self.assume_finite = assume_finite
        self.stats = CompileStats()
        self._entries: list[_CacheEntry] = []
        self.last_compiled: CompiledGraph | None = None

    def _compile_for_inputs(self, example_tensors: tuple[torch.Tensor, ...]) -> _CacheEntry:
        """Trace ``self.module``, infer symbolic guards, optimize, fuse, and compile on GPU.

        Args:
            example_tensors: Tuple of example runtime ``torch.Tensor`` inputs.

        Returns:
            New ``_CacheEntry`` populated with guards, GPU weights, and compiled graph.
        """
        raw_graph, weights = from_fx(self.module, example_tensors)
        opt_graph = optimize_graph(raw_graph, assume_finite=self.assume_finite)
        env = ShapeEnv()
        infer_symbolic_shapes(opt_graph, env)

        plan = build_fused_plan(opt_graph)
        compiled = self.runtime.compile_plan(plan, weights)

        input_names = tuple(
            inp for inp in opt_graph.inputs if not opt_graph.nodes[inp].attrs.get("is_weight", False)
        )
        shape_key = tuple(tuple(int(d) for d in t.shape) for t in example_tensors)
        entry = _CacheEntry(
            guards=list(env.guards),
            base_graph=opt_graph,
            input_names=input_names,
            weights=weights,
            weights_buf=compiled.weights_buf,
            weight_offsets=compiled.weight_offsets,
            weight_bytes=compiled.weight_bytes,
            arena_buf=compiled.arena_buf,
            by_shape={shape_key: compiled},
        )
        self._entries.append(entry)
        self.stats.compiles += 1
        return entry

    def __call__(self, *args: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Run the compiled GPU graph on ``args``, recompiling only on guard failure.

        Args:
            *args: Positional PyTorch ``Tensor`` arguments matching ``module.forward``.

        Returns:
            Output ``torch.Tensor`` (or tuple of ``torch.Tensor``s for multi-output modules).
        """
        shape_key = tuple(tuple(int(d) for d in t.shape) for t in args)
        matched_entry: _CacheEntry | None = None
        for entry in self._entries:
            if len(entry.input_names) != len(args):
                continue
            rt_shapes = dict(zip(entry.input_names, shape_key))
            if check_guards(entry.guards, rt_shapes):
                matched_entry = entry
                break

        if matched_entry is not None:
            self.stats.cache_hits += 1
            compiled = matched_entry.by_shape.get(shape_key)
            if compiled is None:
                rt_shapes = dict(zip(matched_entry.input_names, shape_key))
                spec_graph = _respecialize_graph_shapes(matched_entry.base_graph, rt_shapes)
                spec_plan = build_fused_plan(spec_graph)
                compiled = self.runtime.compile_plan(
                    spec_plan,
                    weights_buf=matched_entry.weights_buf,
                    weight_offsets=matched_entry.weight_offsets,
                    weight_bytes=matched_entry.weight_bytes,
                    arena_buf=matched_entry.arena_buf,
                )
                if compiled.arena_buf is not matched_entry.arena_buf:
                    matched_entry.arena_buf = compiled.arena_buf
                matched_entry.by_shape[shape_key] = compiled
        else:
            if self._entries:
                self.stats.guard_failures += 1
            matched_entry = self._compile_for_inputs(args)
            compiled = matched_entry.by_shape[shape_key]

        self.last_compiled = compiled
        np_inputs = {
            name: np.ascontiguousarray(t.detach().cpu().numpy(), dtype=np.float32)
            for name, t in zip(matched_entry.input_names, args)
        }
        outputs = self.runtime.run(compiled, np_inputs)
        tensors = tuple(torch.from_numpy(arr) for arr in outputs)
        return tensors[0] if len(tensors) == 1 else tensors


def compile(
    module: nn.Module,
    *,
    runtime: ArenaRuntime | None = None,
    assume_finite: bool = False,
) -> CompiledModule:
    """Compile a PyTorch ``nn.Module`` into a guarded WebGPU ``CompiledModule``.

    Args:
        module: Traceable PyTorch ``nn.Module``.
        runtime: Optional shared ``ArenaRuntime`` instance.
        assume_finite: Whether to enable finite-only algebraic simplifications.

    Returns:
        A callable ``CompiledModule`` wrapping ``module``.
    """
    return CompiledModule(module, runtime=runtime, assume_finite=assume_finite)


# ---- Lesson 220: forge-capstone-transformer ---------------------------------

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps) * self.weight


class SwiGLUMLP(nn.Module):
    """SwiGLU Feed-Forward Network."""

    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden_dim, bias=True)
        self.w_up = nn.Linear(dim, hidden_dim, bias=True)
        self.w_down = nn.Linear(hidden_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class PreNormGQABlock(nn.Module):
    """Pre-Norm Transformer block with QK-RMSNorm, GQA causal attention, and SwiGLU MLP."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        n_kv_heads: int,
        hidden_dim: int,
        max_seq_len: int = 256,
    ) -> None:
        super().__init__()
        if dim % n_heads != 0 or n_heads % n_kv_heads != 0:
            raise ValueError("dim must divide n_heads and n_heads must divide n_kv_heads")
        self.dim = dim
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = dim // n_heads
        self.kv_repeat = n_heads // n_kv_heads
        self.scale = self.head_dim**-0.5

        self.norm1 = RMSNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=True)
        self.k_proj = nn.Linear(dim, n_kv_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(dim, n_kv_heads * self.head_dim, bias=True)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.o_proj = nn.Linear(dim, dim, bias=True)

        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLUMLP(dim, hidden_dim)

        causal_bias = torch.triu(torch.full((max_seq_len, max_seq_len), -1e9), diagonal=1)
        self.register_buffer("causal_bias", causal_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.norm1(x)
        q = self.q_norm(self.q_proj(h).view(B, T, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(h).view(B, T, self.n_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.kv_repeat > 1:
            k = (
                k.unsqueeze(2)
                .expand(B, self.n_kv_heads, self.kv_repeat, T, self.head_dim)
                .reshape(B, self.n_heads, T, self.head_dim)
            )
            v = (
                v.unsqueeze(2)
                .expand(B, self.n_kv_heads, self.kv_repeat, T, self.head_dim)
                .reshape(B, self.n_heads, T, self.head_dim)
            )
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        scores = scores + self.causal_bias.narrow(0, 0, T).narrow(1, 0, T)
        attn = F.softmax(scores, dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.o_proj(out)
        x = x + self.mlp(self.norm2(x))
        return x


@dataclass(frozen=True)
class CapstoneReport:
    """End-to-end compilation, accuracy, memory, guard, and speedup metrics."""

    max_abs_err: float
    eager_dispatches: int
    fused_dispatches: int
    dispatch_reduction: float
    arena_bytes: int
    naive_bytes: int
    arena_savings: float
    eager_ms: float
    fused_ms: float
    speedup: float
    pipelines_before_dynamic: int
    pipelines_after_dynamic: int
    compiles_after_dynamic: int
    dynamic_max_abs_err: float


def build_eager_plan(graph: Graph) -> KernelPlan:
    """Build an unfused 1-op-per-kernel baseline ``KernelPlan`` over ``graph``.

    Args:
        graph: Typed SSA graph.

    Returns:
        ``KernelPlan`` executing every compute and copy node as its own dispatch.
    """
    g = _materialize_view_outputs(fold_views(graph))
    clusters: list[set[str]] = []
    kinds: list[str] = []
    for name in g.topo_sort():
        nd = g.nodes[name]
        if nd.op in ("input", "const") or nd.op in VIEW_OPS:
            continue
        clusters.append({name})
        if nd.op in ELEMENTWISE_OPS:
            kinds.append("elementwise")
        elif nd.op in REDUCE_OPS:
            kinds.append("reduction")
        elif nd.op == "matmul":
            kinds.append("matmul")
        else:
            kinds.append("contiguous")
    return _plan_from_clusters(g, clusters, kinds)


def build_transformer_block(
    dim: int = 64,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    hidden_dim: int = 192,
    max_seq_len: int = 256,
    seed: int = 0,
) -> nn.Module:
    """Construct a seeded deterministic ``PreNormGQABlock`` in eval mode.

    Args:
        dim: Model hidden dimension.
        n_heads: Number of query attention heads.
        n_kv_heads: Number of key/value heads for GQA.
        hidden_dim: SwiGLU MLP intermediate dimension.
        max_seq_len: Maximum causal mask sequence length.
        seed: Random seed for reproducible weights.

    Returns:
        Seeded ``PreNormGQABlock`` in ``eval()`` mode.
    """
    torch.manual_seed(seed)
    block = PreNormGQABlock(
        dim=dim,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        hidden_dim=hidden_dim,
        max_seq_len=max_seq_len,
    )
    block.eval()
    return block


def compile_and_benchmark(
    module: nn.Module,
    x: torch.Tensor,
    *,
    x_dynamic: torch.Tensor | None = None,
    warmup: int = 3,
    iters: int = 10,
) -> CapstoneReport:
    """Compile ``module`` end-to-end on WebGPU and benchmark against PyTorch and eager WGSL.

    Args:
        module: PyTorch ``nn.Module`` (e.g., from ``build_transformer_block``).
        x: Primary float32 input tensor ``(B, T, C)``.
        x_dynamic: Optional second input tensor with a different sequence length
            ``T2 >= 2`` to verify dynamic-shape guard cache hit and zero shader
            recompilation. Defaults to doubling ``T``.
        warmup: Warmup iterations for GPU timing.
        iters: Timed iterations for GPU timing.

    Returns:
        ``CapstoneReport`` summarizing accuracy, dispatches, memory, guards, and speed.
    """
    with torch.no_grad():
        ref_out = module(x)

    compiled_mod = compile(module)
    gpu_out = compiled_mod(x)
    assert isinstance(gpu_out, torch.Tensor)
    max_abs_err = float((gpu_out - ref_out).abs().max().item())

    fused_compiled = compiled_mod.last_compiled
    assert fused_compiled is not None
    fused_dispatches = len(fused_compiled.plan.kernels)
    arena_bytes = fused_compiled.arena_plan.total_bytes
    naive_bytes = fused_compiled.arena_plan.naive_bytes
    arena_savings = 1.0 - (arena_bytes / naive_bytes) if naive_bytes > 0 else 0.0

    # Eager op-by-op WGSL baseline on the same optimized graph
    raw_graph, weights = from_fx(module, x)
    opt_graph = optimize_graph(raw_graph)
    eager_plan = build_eager_plan(opt_graph)
    eager_runtime = ArenaRuntime(device=compiled_mod.runtime.device)
    eager_compiled = eager_runtime.compile_plan(eager_plan, weights)
    eager_dispatches = len(eager_compiled.plan.kernels)

    input_name = next(
        inp for inp in opt_graph.inputs if not opt_graph.nodes[inp].attrs.get("is_weight", False)
    )
    np_in = {input_name: np.ascontiguousarray(x.detach().cpu().numpy(), dtype=np.float32)}

    # Warm up both runtimes before timing so GPU clocks stabilize equally for both paths.
    if warmup > 0:
        warm_iters = max(warmup, 25)
        eager_runtime.benchmark(eager_compiled, np_in, warmup=0, iters=warm_iters)
        compiled_mod.runtime.benchmark(fused_compiled, np_in, warmup=0, iters=warm_iters)

    # Interleave alternating rounds and take medians so measurement is order-independent.
    eager_samples: list[float] = []
    fused_samples: list[float] = []
    for round_idx in range(5):
        if round_idx % 2 == 0:
            _, ems = eager_runtime.benchmark(eager_compiled, np_in, warmup=0, iters=iters)
            _, fms = compiled_mod.runtime.benchmark(fused_compiled, np_in, warmup=0, iters=iters)
        else:
            _, fms = compiled_mod.runtime.benchmark(fused_compiled, np_in, warmup=0, iters=iters)
            _, ems = eager_runtime.benchmark(eager_compiled, np_in, warmup=0, iters=iters)
        eager_samples.append(ems)
        fused_samples.append(fms)
    eager_ms = float(np.median(eager_samples))
    fused_ms = float(np.median(fused_samples))

    # Verify dynamic sequence length hits guard cache with 0 shader recompilations
    pipelines_before = compiled_mod.runtime.stats.pipelines_compiled
    if x_dynamic is None:
        torch.manual_seed(999)
        b, t, c = x.shape
        x_dynamic = torch.randn(b, t * 2, c, dtype=torch.float32)
    with torch.no_grad():
        dyn_ref = module(x_dynamic)
    dyn_gpu = compiled_mod(x_dynamic)
    assert isinstance(dyn_gpu, torch.Tensor)
    dyn_err = float((dyn_gpu - dyn_ref).abs().max().item())
    pipelines_after = compiled_mod.runtime.stats.pipelines_compiled

    return CapstoneReport(
        max_abs_err=max_abs_err,
        eager_dispatches=eager_dispatches,
        fused_dispatches=fused_dispatches,
        dispatch_reduction=eager_dispatches / max(1, fused_dispatches),
        arena_bytes=arena_bytes,
        naive_bytes=naive_bytes,
        arena_savings=arena_savings,
        eager_ms=eager_ms,
        fused_ms=fused_ms,
        speedup=eager_ms / max(1e-9, fused_ms),
        pipelines_before_dynamic=pipelines_before,
        pipelines_after_dynamic=pipelines_after,
        compiles_after_dynamic=compiled_mod.stats.compiles,
        dynamic_max_abs_err=dyn_err,
    )
