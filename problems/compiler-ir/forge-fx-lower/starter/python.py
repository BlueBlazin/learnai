"""forge: a standalone mini-ML-compiler library.

Compiles PyTorch (torch.fx) modules and typed SSA graphs through shape
inference, optimization passes, view folding, symbolic shape guards,
min-cut partitioning, cycle-free fusion, static arena memory planning,
budgeted rematerialization, affine index lowering, and WGSL WebGPU
compute shader codegen.
"""

from __future__ import annotations

import math
import operator
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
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
    raise NotImplementedError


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
    raise NotImplementedError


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
    raise NotImplementedError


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
    raise NotImplementedError
