"""forge: a standalone mini-ML-compiler library.

Compiles PyTorch (torch.fx) modules and typed SSA graphs through shape
inference, optimization passes, view folding, symbolic shape guards,
min-cut partitioning, cycle-free fusion, static arena memory planning,
budgeted rematerialization, affine index lowering, and WGSL WebGPU
compute shader codegen.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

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
        raise NotImplementedError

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
        raise NotImplementedError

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
        raise NotImplementedError

    def set_outputs(self, names: list[str] | tuple[str, ...]) -> None:
        """Set the ordered list of graph output node names.

        Args:
            names: Sequence of existing node names in the graph.

        Raises:
            GraphError: If any name does not exist in the graph.
        """
        raise NotImplementedError

    def users(self, name: str) -> list[str]:
        """Return the names of all nodes that consume ``name`` as an input.

        Args:
            name: Existing node name in the graph.

        Returns:
            List of consumer node names in graph insertion order (no duplicates).

        Raises:
            GraphError: If ``name`` is not in the graph.
        """
        raise NotImplementedError

    def topo_sort(self) -> list[str]:
        """Return all node names in a valid deterministic topological order.

        Returns:
            List of every node name in ``self.nodes`` such that each producer
            precedes all of its consumers.

        Raises:
            GraphError: If any node references an unknown input or the graph
                contains a cycle.
        """
        raise NotImplementedError

    def validate(self) -> None:
        """Validate graph structure, ops, references, outputs, and acyclicity.

        Raises:
            GraphError: If any op is unknown, any input or output reference is
                missing, or the graph contains a cycle.
        """
        raise NotImplementedError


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
    raise NotImplementedError
