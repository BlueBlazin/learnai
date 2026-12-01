"""nabla: a reverse- and forward-mode automatic differentiation library on top of dyad.

Every ``Tensor`` wraps a ``dyad.Tensor`` in ``data``, alongside ``requires_grad``,
``grad``, ``grad_fn``, ``output_nr``, and ``is_leaf``. Operations on tensors that
require gradients record a directed acyclic graph of backward ``Node`` objects linked
by ``Edge(function, input_nr)`` tuples, with ``AccumulateGrad`` sinks at the leaves.

Backward formulas are written in differentiable ``nabla`` operations so that enabling
gradient recording during the backward pass (``create_graph=True``) constructs higher-
order derivative graphs automatically.

Inside each class, and then among the backward nodes and module-level functions, the
code stands in lesson order, headed by dashed section banners naming each lesson id.
"""

from collections import namedtuple

import dyad as dd

# =====================================================================================
# Core autograd state and metadata records.
# =====================================================================================

# ---- nabla-graph-recording (given) ----

Edge = namedtuple("Edge", ["function", "input_nr"])
InputMetadata = namedtuple("InputMetadata", ["shape", "dtype", "device"])

_grad_enabled = True
_sequence_counter = 0


def _next_sequence_nr():
    """Return the next monotonically increasing node sequence number."""
    global _sequence_counter
    nr = _sequence_counter
    _sequence_counter += 1
    return nr


def _ensure_tensor(value, ref):
    """Convert a Python scalar into a non-differentiable ``Tensor`` matching ``ref``."""
    if isinstance(value, Tensor):
        return value
    if isinstance(value, dd.Tensor):
        return Tensor(value, requires_grad=False)
    if isinstance(value, (bool, int, float)):
        return Tensor(
            dd.tensor(value, dtype=ref.dtype, device=ref.device),
            requires_grad=False,
        )
    raise TypeError(f"expected Tensor or number, got {type(value).__name__}")


def _format_nabla_tensor(t):
    """Format ``repr(t)`` with ``requires_grad`` or ``grad_fn`` suffixes."""
    base = repr(t.data)
    if base.endswith(")"):
        body = base[:-1]
    else:
        body = base
    if t.grad_fn is not None:
        return f"{body}, grad_fn=<{type(t.grad_fn).__name__}>)"
    if t.requires_grad:
        return f"{body}, requires_grad=True)"
    return base


# =====================================================================================
# Backward graph nodes: Node, AccumulateGrad, and HookHandle.
# =====================================================================================

# ---- nabla-graph-recording ----


class Node:
    """Base class for a backward operation in the computation graph.

    Each node records ``next_edges`` (a tuple of ``Edge(function, input_nr)`` entries,
    one per forward input), ``input_metadata`` (a tuple of ``InputMetadata`` matching
    ``next_edges``), ``sequence_nr`` (a monotonically increasing integer), and
    ``num_inputs`` (how many gradient slots the node receives, equal to the number of
    forward outputs).
    """

    def __init__(self, next_edges=(), input_metadata=(), num_inputs=1):
        """Initialize a backward node with its outgoing edges and input metadata."""
        raise NotImplementedError

    def save_for_backward(self, *tensors):
        """Save tensors (or ``None`` placeholders) for use during ``apply``.

        Each saved ``Tensor`` also records its underlying storage version so in-place
        modifications before backward are detected (from lesson nabla-version-counters).
        """
        raise NotImplementedError

    @property
    def saved_tensors(self):
        """Return the tuple of tensors saved by ``save_for_backward``.

        Raises ``RuntimeError`` if saved tensors have already been released (lesson
        nabla-graph-lifetime) or if any saved tensor was modified in place since saving
        (lesson nabla-version-counters).
        """
        raise NotImplementedError

    def apply(self, *grad_outputs):
        """Compute gradients with respect to each forward input."""
        raise NotImplementedError


class AccumulateGrad(Node):
    """Sink node that accumulates incoming gradients into a leaf ``Tensor.grad``."""

    def __init__(self, variable):
        """Create an accumulation sink bound to leaf tensor ``variable``."""
        raise NotImplementedError


def _make_edge(t):
    """Build the ``Edge`` targeting ``t``'s backward producer, or ``Edge(None, 0)``.

    If ``t`` is not a ``Tensor`` or does not require gradients, returns
    ``Edge(None, 0)``. For a leaf tensor requiring gradients, returns an edge to its
    cached ``AccumulateGrad`` sink at slot 0. For a non-leaf tensor, returns
    ``Edge(t.grad_fn, t.output_nr)``.
    """
    raise NotImplementedError


# =====================================================================================
# Tensor: wraps a dyad.Tensor with autograd metadata and differentiable operations.
# =====================================================================================

# ---- nabla-graph-recording ----


class Tensor:
    """A differentiable tensor wrapping a ``dyad.Tensor`` in ``data``.

    Attributes: ``data`` (``dd.Tensor``), ``requires_grad`` (bool), ``grad``
    (``Tensor`` or ``None``), ``grad_fn`` (``Node`` or ``None``), and ``output_nr``
    (int index of this tensor among its ``grad_fn``'s outputs).
    """

    def __init__(self, data, requires_grad=False, grad_fn=None, output_nr=0):
        """Wrap ``data`` (a ``dd.Tensor``) with autograd metadata.

        Raises ``TypeError`` if ``data`` is not a ``dd.Tensor`` and ``RuntimeError``
        if ``requires_grad`` is requested on a non-floating-point tensor.
        """
        raise NotImplementedError

    @property
    def is_leaf(self):
        """``True`` if this tensor was not created by a recorded operation."""
        raise NotImplementedError

    def __add__(self, other):
        """Elementwise addition ``self + other`` with graph recording."""
        raise NotImplementedError

    def __mul__(self, other):
        """Elementwise multiplication ``self * other`` with graph recording."""
        raise NotImplementedError

    # ---- nabla-graph-recording (given) ----

    @property
    def shape(self):
        return self.data.shape

    @property
    def dtype(self):
        return self.data.dtype

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def device(self):
        return self.data.device

    def numel(self):
        return self.data.numel()

    def size(self, dim=None):
        return self.data.size(dim)

    def stride(self, dim=None):
        return self.data.stride(dim)

    def item(self):
        return self.data.item()

    def tolist(self):
        return self.data.tolist()

    def __len__(self):
        return len(self.data)

    def __repr__(self):
        return _format_nabla_tensor(self)

    def __hash__(self):
        return id(self)

    def __radd__(self, other):
        return _ensure_tensor(other, self) + self

    def __rmul__(self, other):
        return _ensure_tensor(other, self) * self


# =====================================================================================
# Tensor factories (given in lesson 10).
# =====================================================================================

# ---- nabla-graph-recording (given) ----


def tensor(data, dtype=None, device=None, requires_grad=False):
    """Create a leaf ``Tensor`` from nested lists, a Python scalar, or a ``dd.Tensor``."""
    if isinstance(data, dd.Tensor):
        raw = data.clone() if dtype is None else data.to(dtype)
        if device is not None:
            raw = raw.to(device)
    else:
        raw = dd.tensor(data, dtype=dtype, device=device)
    return Tensor(raw, requires_grad=requires_grad)


def zeros(*size, dtype=None, device=None, requires_grad=False):
    """Create a leaf ``Tensor`` of zeros."""
    return Tensor(dd.zeros(*size, dtype=dtype, device=device), requires_grad=requires_grad)


def ones(*size, dtype=None, device=None, requires_grad=False):
    """Create a leaf ``Tensor`` of ones."""
    return Tensor(dd.ones(*size, dtype=dtype, device=device), requires_grad=requires_grad)


def full(size, fill_value, dtype=None, device=None, requires_grad=False):
    """Create a leaf ``Tensor`` filled with ``fill_value``."""
    return Tensor(
        dd.full(size, fill_value, dtype=dtype, device=device), requires_grad=requires_grad
    )


def zeros_like(t, dtype=None, device=None, requires_grad=False):
    """Create a leaf ``Tensor`` of zeros matching ``t``'s shape, dtype, and device."""
    return Tensor(
        dd.zeros(t.shape, dtype=dtype or t.dtype, device=device or t.device),
        requires_grad=requires_grad,
    )


def ones_like(t, dtype=None, device=None, requires_grad=False):
    """Create a leaf ``Tensor`` of ones matching ``t``'s shape, dtype, and device."""
    return Tensor(
        dd.ones(t.shape, dtype=dtype or t.dtype, device=device or t.device),
        requires_grad=requires_grad,
    )


# =====================================================================================
# Backward Node subclasses and operations, in lesson order.
# =====================================================================================

# ---- nabla-graph-recording ----


class AddBackward(Node):
    """Backward node for elementwise addition ``a + b``."""

    def __init__(self, a, b):
        """Record edges and input metadata for operands ``a`` and ``b``."""
        raise NotImplementedError


class MulBackward(Node):
    """Backward node for elementwise multiplication ``a * b``."""

    def __init__(self, a, b):
        """Record edges, input metadata, and save ``(a, b)`` for backward."""
        raise NotImplementedError
