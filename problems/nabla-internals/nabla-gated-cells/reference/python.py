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

import contextlib
import heapq
import math
import random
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


# ---- nabla-sum-mean (given) ----


def _normalize_reduce_dims(dim, ndim):
    """Return a sorted tuple of non-negative axes reduced by ``dim`` on a rank-``ndim`` tensor."""
    if dim is None:
        return tuple(range(ndim))
    if isinstance(dim, int) and not isinstance(dim, bool):
        dims = (dim,)
    elif isinstance(dim, (tuple, list)):
        dims = tuple(dim)
        if not dims:
            return tuple(range(ndim))
    else:
        raise TypeError(f"dim must be int, tuple of ints, or None, got {type(dim).__name__}")
    limit = max(ndim, 1)
    out = []
    for d in dims:
        if not -limit <= d < limit:
            raise IndexError(
                f"Dimension out of range (expected to be in range of [{-limit}, {limit - 1}], "
                f"but got {d})"
            )
        norm = d % limit
        if norm in out:
            raise RuntimeError(f"dim {norm} appears multiple times in the list of dims")
        out.append(norm)
    return tuple(sorted(out)) if ndim else ()


# ---- nabla-indexing (given) ----


def _unwrap_index(index):
    """Replace any ``nabla.Tensor`` inside an index specification with its underlying ``dd.Tensor``."""
    if isinstance(index, Tensor):
        return index.data
    if isinstance(index, tuple):
        return tuple(item.data if isinstance(item, Tensor) else item for item in index)
    if isinstance(index, list):
        return [item.data if isinstance(item, Tensor) else item for item in index]
    return index


def _is_basic_index(raw_index):
    """Return ``True`` when ``raw_index`` uses only ints, slices, ``None``, and ``...``."""
    if isinstance(raw_index, tuple):
        items = raw_index
    elif isinstance(raw_index, list) and len(raw_index) < 32 and any(
        item is None or item is Ellipsis or isinstance(item, (dd.Tensor, list, tuple, str, slice))
        for item in raw_index
    ):
        items = tuple(raw_index)
    else:
        items = (raw_index,)
    for item in items:
        if isinstance(item, (list, tuple, bool)):
            return False
        if isinstance(item, dd.Tensor) and not (item.ndim == 0 and item.dtype is dd.int64):
            return False
    return True


def _scatter_index_add_dd(target_shape, raw_index, grad_data, dtype, device):
    """Accumulate ``grad_data`` into a zero ``dd.Tensor`` of ``target_shape`` at ``raw_index``."""
    out = dd.zeros(target_shape, dtype=dtype, device=device)
    if _is_basic_index(raw_index):
        out[raw_index] = grad_data
        return out
    items = raw_index if isinstance(raw_index, tuple) else (raw_index,)
    # Fast path when all items are tensors or masks/lists (no slices/ints/None/Ellipsis).
    if all(isinstance(it, dd.Tensor) for it in items):
        out.index_put_(items, grad_data, accumulate=True)
        return out
    # Mixed basic + advanced index: materialize basic slice view, then build full index tensors.
    basic = []
    adv = []
    for it in items:
        is_adv = isinstance(it, (list, tuple, bool)) or (
            isinstance(it, dd.Tensor) and not (it.ndim == 0 and it.dtype is dd.int64)
        )
        if is_adv:
            if isinstance(it, (list, tuple)):
                t_it = dd.tensor(it, device=device)
                if t_it.dtype is not dd.bool:
                    t_it = dd.tensor(it, dtype=dd.int64, device=device)
                it = t_it
            elif isinstance(it, bool):
                it = dd.tensor(it, device=device)
            basic.append(slice(None))
            adv.append(it)
        else:
            basic.append(it)
            adv.append(None)
    view = out[tuple(basic)]
    # Map each advanced index to its axis in `view`.
    specified = sum(1 for it in basic if it is not None and it is not Ellipsis)
    axis_tensors = [None] * view.ndim
    axis = 0
    expanded = False
    for it, a in zip(basic, adv):
        if it is Ellipsis:
            axis += 0 if expanded else out.ndim - specified
            expanded = True
        elif it is None or isinstance(it, slice):
            if a is not None:
                if a.dtype is dd.bool:
                    nz = a.nonzero()
                    for k in range(a.ndim):
                        axis_tensors[axis + k] = nz[:, k]
                    axis += a.ndim
                    continue
                axis_tensors[axis] = a
            axis += 1
    indexed_axes = [d for d, t in enumerate(axis_tensors) if t is not None]
    idx_shape = dd.broadcast_shapes(*[axis_tensors[d].shape for d in indexed_axes])
    adjacent = not indexed_axes or (indexed_axes[-1] - indexed_axes[0] + 1 == len(indexed_axes))
    lead = indexed_axes[0] if (indexed_axes and adjacent) else 0
    whole_axes = [d for d in range(view.ndim) if axis_tensors[d] is None]
    before, after = whole_axes[:lead], whole_axes[lead:]
    out_ndim = len(whole_axes) + len(idx_shape)
    full_indices = [None] * view.ndim
    for d in indexed_axes:
        t = axis_tensors[d].expand(idx_shape)
        t = t.reshape((1,) * len(before) + idx_shape + (1,) * len(after))
        full_indices[d] = t
    for pos, d in enumerate(before):
        shape = [1] * out_ndim
        shape[pos] = view.shape[d]
        full_indices[d] = dd.arange(view.shape[d], device=device).reshape(shape)
    for pos, d in enumerate(after, start=lead + len(idx_shape)):
        shape = [1] * out_ndim
        shape[pos] = view.shape[d]
        full_indices[d] = dd.arange(view.shape[d], device=device).reshape(shape)
    view.index_put_(tuple(full_indices), grad_data, accumulate=True)
    return out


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
        self.next_edges = tuple(next_edges)
        self.input_metadata = tuple(input_metadata)
        self.num_inputs = num_inputs
        self.sequence_nr = _next_sequence_nr()
        self._saved = ()
        self._freed = False
        self._hooks = {}

    def save_for_backward(self, *tensors):
        """Save tensors (or ``None`` placeholders) for use during ``apply``."""
        if "_check_inplace" in globals():
            self._saved = tuple(
                (t, t.data._version if isinstance(t, Tensor) else None) for t in tensors
            )  # nabla-version-counters
        else:
            self._saved = tuple((t, None) for t in tensors)

    @property
    def saved_tensors(self):
        """Return the tuple of tensors saved by ``save_for_backward``."""
        if self._freed:
            raise RuntimeError(
                "Trying to backward through the graph a second time "
                "(or directly access saved tensors after they have already been freed). "
                "Specify retain_graph=True if you need to backward through the graph a second time."
            )  # nabla-graph-lifetime
        out = []
        for t, version in self._saved:
            if isinstance(t, Tensor) and version is not None and t.data._version != version:
                raise RuntimeError(
                    "one of the variables needed for gradient computation has been modified by "
                    f"an inplace operation: tensor of shape {list(t.shape)} is at version "
                    f"{t.data._version}; expected version {version} instead."
                )  # nabla-version-counters
            out.append(t)
        return tuple(out)

    def apply(self, *grad_outputs):
        """Compute gradients with respect to each forward input."""
        raise NotImplementedError

    # ---- nabla-graph-lifetime ----

    def release_variables(self):
        """Free saved tensors and mark this node as released."""
        self._saved = ()
        self._freed = True


class AccumulateGrad(Node):
    """Sink node that accumulates incoming gradients into a leaf ``Tensor.grad``."""

    def __init__(self, variable):
        """Create an accumulation sink bound to leaf tensor ``variable``."""
        super().__init__(next_edges=(), input_metadata=(), num_inputs=1)
        self.variable = variable

    # ---- nabla-first-backward ----

    def apply(self, grad):
        """Accumulate ``grad`` into ``self.variable.grad`` and return ``()``."""
        if grad is None:
            return ()
        var = self.variable
        if _grad_enabled:
            var.grad = grad if var.grad is None else var.grad + grad  # nabla-create-graph
        else:
            if var.grad is None:
                var.grad = Tensor(grad.data.clone(), requires_grad=False)
            else:
                var.grad.data.add_(grad.data)
        return ()


def _make_edge(t):
    """Build the ``Edge`` targeting ``t``'s backward producer, or ``Edge(None, 0)``.

    If ``t`` is not a ``Tensor`` or does not require gradients, returns
    ``Edge(None, 0)``. For a leaf tensor requiring gradients, returns an edge to its
    cached ``AccumulateGrad`` sink at slot 0. For a non-leaf tensor, returns
    ``Edge(t.grad_fn, t.output_nr)``.
    """
    if not isinstance(t, Tensor) or not t.requires_grad:
        return Edge(None, 0)
    if t.is_leaf:
        if t._grad_accumulator is None:
            t._grad_accumulator = AccumulateGrad(t)
        return Edge(t._grad_accumulator, 0)
    return Edge(t.grad_fn, t.output_nr)


# ---- nabla-hooks ----


class HookHandle:
    """Removable registration handle returned by ``Tensor.register_hook``."""

    def __init__(self, hook_list, hook):
        """Store a reference to the owning hook list and the registered callable."""
        self._hook_list = hook_list
        self.hook = hook

    def remove(self):
        """Unregister this hook if it is still registered."""
        if self in self._hook_list:
            self._hook_list.remove(self)


def _apply_hooks(handles, grad):
    """Run registered hook handles on ``grad`` in registration order.

    User hooks run first in registration order, followed by ``retain_grad`` hooks
    (marked with ``_is_retain_grad = True``), matching PyTorch's hook ordering.
    Each hook receives the current gradient and may return ``None`` (leave unchanged)
    or a replacement ``Tensor`` of the same shape and dtype. Returns the final gradient.
    """
    snapshot = list(handles)
    ordered = [h for h in snapshot if not getattr(h.hook, "_is_retain_grad", False)] + [
        h for h in snapshot if getattr(h.hook, "_is_retain_grad", False)
    ]
    for handle in ordered:
        updated = handle.hook(grad)
        if updated is not None:
            if not isinstance(updated, Tensor):
                raise TypeError(
                    f"backward hook must return Tensor or None, got {type(updated).__name__}"
                )
            if updated.shape != grad.shape:
                raise RuntimeError(
                    f"backward hook returned Tensor with shape {list(updated.shape)}, "
                    f"expected {list(grad.shape)}"
                )
            if updated.dtype != grad.dtype:
                raise RuntimeError(
                    f"backward hook returned Tensor with dtype {updated.dtype.name}, "
                    f"expected {grad.dtype.name}"
                )
            grad = updated
    return grad


# ---- nabla-fan-out ----


def topo_sort(roots):
    """Return all reachable ``Node`` objects from ``roots`` in reverse topological order.

    Uses an iterative post-order depth-first traversal so deep graphs do not overflow
    the Python call stack. Every consumer node appears before the nodes its
    ``next_edges`` point to.
    """
    visited = set()
    post_order = []
    for root in roots:
        if root is None or root in visited:
            continue
        stack = [(root, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                post_order.append(node)
                continue
            if node in visited:
                continue
            visited.add(node)
            stack.append((node, True))
            for edge in node.next_edges:
                if edge.function is not None and edge.function not in visited:
                    stack.append((edge.function, False))
    post_order.reverse()
    return post_order


# ---- nabla-ready-queue ----


class InputBuffer:
    """Fixed-slot gradient accumulator for a single ``Node`` waiting to run."""

    def __init__(self, num_inputs):
        """Allocate ``num_inputs`` empty gradient slots."""
        self.slots = [None] * num_inputs

    def add(self, slot, grad):
        """Accumulate ``grad`` into ``self.slots[slot]`` (summing on fan-out)."""
        if grad is None:
            return
        if self.slots[slot] is None:
            self.slots[slot] = grad
        else:
            self.slots[slot] = self.slots[slot] + grad

    def to_tuple(self):
        """Return the accumulated slot values as a tuple."""
        return tuple(self.slots)


class ReadyQueue:
    """Priority queue of ready ``Node``s ordered by ``sequence_nr`` (highest first)."""

    def __init__(self):
        """Initialize an empty max-priority queue."""
        self._heap = []
        self._tie = 0

    def push(self, node):
        """Insert ``node`` so higher ``sequence_nr`` pops first."""
        heapq.heappush(self._heap, (-node.sequence_nr, self._tie, node))
        self._tie += 1

    def pop(self):
        """Remove and return the ready ``Node`` with the highest ``sequence_nr``."""
        _, _, node = heapq.heappop(self._heap)
        return node

    def __bool__(self):
        return bool(self._heap)

    def __len__(self):
        return len(self._heap)


def compute_dependencies(roots, needed=None):
    """Count incoming edges for every reachable node using an iterative walk.

    Returns a dict ``deps`` mapping each reachable ``Node`` (restricted to ``needed``
    when provided) to the number of incoming edges from other reachable nodes. Root
    nodes with no incoming edges from within the subgraph map to ``0``.
    """
    deps = {}
    visited = set()
    stack = []
    for root in roots:
        if root is None:
            continue
        if needed is not None and root not in needed:
            continue
        if root not in visited:
            visited.add(root)
            deps.setdefault(root, 0)
            stack.append(root)
    while stack:
        node = stack.pop()
        for edge in node.next_edges:
            child = edge.function
            if child is None:
                continue
            if needed is not None and child not in needed:
                continue
            deps[child] = deps.get(child, 0) + 1
            if child not in visited:
                visited.add(child)
                stack.append(child)
    return deps


# ---- nabla-grad-function ----


def _needed_nodes(roots, target_nodes):
    """Return the set of ``Node``s lying on at least one path from ``roots`` to ``target_nodes``."""
    reachable = set()
    parents = {}
    stack = []
    for root in roots:
        if root is not None and root not in reachable:
            reachable.add(root)
            stack.append(root)
    while stack:
        node = stack.pop()
        for edge in node.next_edges:
            child = edge.function
            if child is None:
                continue
            parents.setdefault(child, []).append(node)
            if child not in reachable:
                reachable.add(child)
                stack.append(child)
    needed = set()
    back_stack = [t for t in target_nodes if t in reachable]
    for t in back_stack:
        needed.add(t)
    while back_stack:
        cur = back_stack.pop()
        for parent in parents.get(cur, ()):
            if parent not in needed:
                needed.add(parent)
                back_stack.append(parent)
    return needed


# ---- nabla-first-backward ----


class Engine:
    """Executes reverse-mode differentiation over a graph of ``Node`` objects."""

    @staticmethod
    def backward(
        roots,
        grad_outputs,
        retain_graph=False,
        create_graph=False,
        inputs=None,
        accumulate_grad=True,
    ):
        """Run reverse-mode differentiation from ``roots`` with seed ``grad_outputs``."""
        if hasattr(Engine, "_run_ready_queue"):  # nabla-ready-queue
            return Engine._run_ready_queue(
                roots,
                grad_outputs,
                retain_graph=retain_graph,
                create_graph=create_graph,
                inputs=inputs,
                accumulate_grad=accumulate_grad,
            )
        if hasattr(Engine, "_run_topo"):  # nabla-fan-out
            return Engine._run_topo(roots, grad_outputs)
        return Engine._run_chain(roots[0], grad_outputs[0])

    @staticmethod
    def _run_chain(root, grad):
        """Walk a tree or chain backward from a single ``root`` without fan-out merging."""
        global _grad_enabled
        prev = _grad_enabled
        _grad_enabled = False
        try:
            root_edge = _make_edge(root)
            if root_edge.function is None:
                return
            stack = [(root_edge.function, grad)]
            while stack:
                node, g = stack.pop()
                if g is None:
                    continue
                if isinstance(node, AccumulateGrad):
                    node.apply(g)
                    continue
                grads_in = node.apply(g)
                for edge, g_in in zip(node.next_edges, grads_in):
                    if edge.function is not None and g_in is not None:
                        stack.append((edge.function, g_in))
        finally:
            _grad_enabled = prev

    # ---- nabla-fan-out ----

    @staticmethod
    def _run_topo(roots, grad_outputs):
        """Run backward in reverse topological order, merging fan-out gradients before ``apply``."""
        global _grad_enabled
        prev = _grad_enabled
        _grad_enabled = False
        try:
            root_edges = [_make_edge(r) for r in roots]
            root_nodes = [e.function for e in root_edges if e.function is not None]
            order = topo_sort(root_nodes)
            buffers = {node: [None] * node.num_inputs for node in order}
            for edge, g in zip(root_edges, grad_outputs):
                if edge.function is None or g is None:
                    continue
                slots = buffers[edge.function]
                slot = edge.input_nr
                slots[slot] = g if slots[slot] is None else slots[slot] + g
            for node in order:
                slots = buffers[node]
                if all(g is None for g in slots):
                    continue
                grads_out = node.apply(*slots)
                for i, (edge, g_in) in enumerate(zip(node.next_edges, grads_out)):
                    if edge.function is None or g_in is None:
                        continue
                    if i < len(node.input_metadata):
                        expected = node.input_metadata[i].shape
                        if g_in.shape != expected:
                            g_in = sum_to_size(g_in, expected)  # nabla-broadcast-arith
                    dst_slots = buffers[edge.function]
                    slot = edge.input_nr
                    dst_slots[slot] = g_in if dst_slots[slot] is None else dst_slots[slot] + g_in
        finally:
            _grad_enabled = prev

    # ---- nabla-ready-queue ----

    @staticmethod
    def _run_ready_queue(
        roots,
        grad_outputs,
        retain_graph=False,
        create_graph=False,
        inputs=None,
        accumulate_grad=True,
    ):
        """Execute backward using dependency counting, ``ReadyQueue``, and ``InputBuffer``."""
        global _grad_enabled
        prev = _grad_enabled
        _grad_enabled = bool(create_graph)
        try:
            root_edges = [_make_edge(r) for r in roots]
            root_nodes = [e.function for e in root_edges if e.function is not None]

            target_map = None
            needed = None
            captured = {}
            if inputs is not None:
                target_map = {
                    k: [
                        idx
                        for idx, inp in enumerate(inputs)
                        if (inp._grad_accumulator if inp.is_leaf else inp.grad_fn) is k[0]
                        and (0 if inp.is_leaf else inp.output_nr) == k[1]
                    ]
                    for k in {
                        (
                            inp._grad_accumulator if inp.is_leaf else inp.grad_fn,
                            0 if inp.is_leaf else inp.output_nr,
                        )
                        for inp in inputs
                        if (inp._grad_accumulator if inp.is_leaf else inp.grad_fn) is not None
                    }
                }  # nabla-grad-function
            if target_map is not None:
                needed = _needed_nodes(
                    root_nodes, {k[0] for k in target_map}
                )  # nabla-grad-function

            deps = compute_dependencies(root_nodes, needed=needed)
            buffers = {}
            for edge, g in zip(root_edges, grad_outputs):
                node = edge.function
                if node is None or g is None:
                    continue
                if needed is not None and node not in needed:
                    continue
                if node not in buffers:
                    buffers[node] = InputBuffer(node.num_inputs)
                buffers[node].add(edge.input_nr, g)

            ready = ReadyQueue()
            for node, count in deps.items():
                if count == 0 and node in buffers:
                    ready.push(node)

            while ready:
                node = ready.pop()
                buf = buffers.pop(node, None)
                if buf is None:
                    continue
                slots = list(buf.to_tuple())
                if node._hooks:
                    for slot_idx, handles in node._hooks.items():
                        if handles and slot_idx < len(slots) and slots[slot_idx] is not None:
                            slots[slot_idx] = _apply_hooks(handles, slots[slot_idx])  # nabla-hooks

                if target_map is not None:
                    captured.update(
                        {
                            idx: slots[slot_idx]
                            for slot_idx in range(len(slots))
                            if slots[slot_idx] is not None and (node, slot_idx) in target_map
                            for idx in target_map[(node, slot_idx)]
                        }
                    )  # nabla-grad-function

                if all(g is None for g in slots):
                    for edge in node.next_edges:
                        child = edge.function
                        if child is None or (needed is not None and child not in needed):
                            continue
                        deps[child] -= 1
                        if deps[child] == 0:
                            buffers.setdefault(child, InputBuffer(child.num_inputs))
                            ready.push(child)
                    continue

                if isinstance(node, AccumulateGrad):
                    if accumulate_grad:
                        node.apply(slots[0])
                    continue

                stop = False
                if needed is not None:
                    stop = not any(
                        e.function is not None and e.function in needed for e in node.next_edges
                    )  # nabla-grad-function
                if stop:
                    continue

                grads_out = node.apply(*slots)
                if not retain_graph and hasattr(node, "release_variables"):
                    node.release_variables()  # nabla-graph-lifetime

                for i, edge in enumerate(node.next_edges):
                    child = edge.function
                    if child is None:
                        continue
                    if needed is not None and child not in needed:
                        continue
                    g_in = grads_out[i] if i < len(grads_out) else None
                    if g_in is not None:
                        if i < len(node.input_metadata):
                            expected = node.input_metadata[i].shape
                            if g_in.shape != expected:
                                g_in = sum_to_size(g_in, expected)
                        if child not in buffers:
                            buffers[child] = InputBuffer(child.num_inputs)
                        buffers[child].add(edge.input_nr, g_in)
                    deps[child] -= 1
                    if deps[child] == 0:
                        if child in buffers:
                            ready.push(child)
                        else:
                            # Propagate zero-dependency completion even if child received no grad.
                            buffers[child] = InputBuffer(child.num_inputs)
                            ready.push(child)
        finally:
            _grad_enabled = prev
        return captured if inputs is not None else None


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
        if not isinstance(data, dd.Tensor):
            raise TypeError(f"Tensor data must be a dyad.Tensor, got {type(data).__name__}")
        if grad_fn is not None:
            requires_grad = True
        if requires_grad and not data.dtype.is_floating_point:
            raise RuntimeError("only Tensors of floating point dtype can require gradients")
        self.data = data
        self.requires_grad = bool(requires_grad)
        self.grad = None
        self.grad_fn = grad_fn
        self.output_nr = output_nr
        self._grad_accumulator = None
        self._retains_grad = False

    @property
    def is_leaf(self):
        """``True`` if this tensor was not created by a recorded operation."""
        return not self.requires_grad or self.grad_fn is None

    def __add__(self, other):
        """Elementwise addition ``self + other`` with graph recording."""
        other = _ensure_tensor(other, self)
        out_data = self.data + other.data
        if _grad_enabled and (self.requires_grad or other.requires_grad):
            node = AddBackward(self, other)
            return Tensor(out_data, requires_grad=True, grad_fn=node)
        return Tensor(out_data, requires_grad=False)

    def __mul__(self, other):
        """Elementwise multiplication ``self * other`` with graph recording."""
        other = _ensure_tensor(other, self)
        out_data = self.data * other.data
        if _grad_enabled and (self.requires_grad or other.requires_grad):
            node = MulBackward(self, other)
            return Tensor(out_data, requires_grad=True, grad_fn=node)
        return Tensor(out_data, requires_grad=False)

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

    # ---- nabla-first-backward ----

    def backward(self, gradient=None, retain_graph=None, create_graph=False):
        """Compute gradients of this tensor with respect to all reachable leaf tensors.

        When ``gradient`` is ``None``, ``self`` must have exactly one element and the
        seed gradient is ones of ``self.shape``. Otherwise ``gradient`` must be a
        ``Tensor`` matching ``self.shape``. Raises ``RuntimeError`` when ``self`` does
        not require grad or when ``gradient`` is omitted for a non-scalar tensor.
        """
        if not self.requires_grad:
            raise RuntimeError(
                "element 0 of tensors does not require grad and does not have a grad_fn"
            )
        if gradient is None:
            if self.numel() != 1:
                raise RuntimeError("grad can be implicitly created only for scalar outputs")
            gradient = ones_like(self)
        else:
            if not isinstance(gradient, Tensor):
                raise TypeError(f"gradient must be a Tensor, got {type(gradient).__name__}")
            if gradient.shape != self.shape:
                raise RuntimeError(
                    f"Mismatch in shape: grad_output has a shape of {list(gradient.shape)} "
                    f"and output has a shape of {list(self.shape)}."
                )
        if create_graph:
            retain_graph = True if retain_graph is None else retain_graph  # nabla-create-graph
        elif retain_graph is None:
            retain_graph = False
        Engine.backward(
            [self],
            [gradient],
            retain_graph=retain_graph,
            create_graph=create_graph,
        )

    # ---- nabla-broadcast-arith ----

    def __neg__(self):
        """Elementwise negation ``-self``."""
        out_data = -self.data
        if _grad_enabled and self.requires_grad:
            return Tensor(out_data, requires_grad=True, grad_fn=NegBackward(self))
        return Tensor(out_data, requires_grad=False)

    def __sub__(self, other):
        """Elementwise subtraction ``self - other``."""
        other = _ensure_tensor(other, self)
        out_data = self.data - other.data
        if _grad_enabled and (self.requires_grad or other.requires_grad):
            return Tensor(out_data, requires_grad=True, grad_fn=SubBackward(self, other))
        return Tensor(out_data, requires_grad=False)

    def __truediv__(self, other):
        """Elementwise division ``self / other``."""
        other = _ensure_tensor(other, self)
        out_data = self.data / other.data
        if _grad_enabled and (self.requires_grad or other.requires_grad):
            return Tensor(out_data, requires_grad=True, grad_fn=DivBackward(self, other))
        return Tensor(out_data, requires_grad=False)

    # ---- nabla-broadcast-arith (given) ----

    def __rsub__(self, other):
        return _ensure_tensor(other, self) - self

    def __rtruediv__(self, other):
        return _ensure_tensor(other, self) / self

    def sum_to_size(self, *size):
        if len(size) == 1 and isinstance(size[0], (tuple, list)):
            size = tuple(size[0])
        return sum_to_size(self, size)

    # ---- nabla-pow-exp-log ----

    def __pow__(self, exponent):
        """Elementwise power ``self ** exponent`` for scalar or ``Tensor`` exponents."""
        if isinstance(exponent, Tensor):
            out_data = self.data ** exponent.data
            if _grad_enabled and (self.requires_grad or exponent.requires_grad):
                node = PowTensorBackward(self, exponent)
                out = Tensor(out_data, requires_grad=True, grad_fn=node)
                node.save_for_backward(self, exponent, out)
                return out
            return Tensor(out_data, requires_grad=False)
        out_data = self.data ** exponent
        if _grad_enabled and self.requires_grad:
            return Tensor(
                out_data, requires_grad=True, grad_fn=PowScalarBackward(self, exponent)
            )
        return Tensor(out_data, requires_grad=False)

    def sqrt(self):
        """Elementwise square root."""
        out_data = self.data.sqrt()
        if _grad_enabled and self.requires_grad:
            node = SqrtBackward(self)
            out = Tensor(out_data, requires_grad=True, grad_fn=node)
            node.save_for_backward(out)
            return out
        return Tensor(out_data, requires_grad=False)

    def exp(self):
        """Elementwise exponential ``e ** self``."""
        out_data = self.data.exp()
        if _grad_enabled and self.requires_grad:
            node = ExpBackward(self)
            out = Tensor(out_data, requires_grad=True, grad_fn=node)
            node.save_for_backward(out)
            return out
        return Tensor(out_data, requires_grad=False)

    def log(self):
        """Elementwise natural logarithm."""
        out_data = self.data.log()
        if _grad_enabled and self.requires_grad:
            return Tensor(out_data, requires_grad=True, grad_fn=LogBackward(self))
        return Tensor(out_data, requires_grad=False)

    # ---- nabla-pow-exp-log (given) ----

    def __rpow__(self, base):
        return _ensure_tensor(base, self) ** self

    # ---- nabla-shape-ops ----

    def reshape(self, *shape):
        """Return a tensor with the same data in ``shape``, preserving gradient flow."""
        out_data = self.data.reshape(*shape)
        if _grad_enabled and self.requires_grad:
            return Tensor(out_data, requires_grad=True, grad_fn=ViewBackward(self))
        return Tensor(out_data, requires_grad=False)

    def view(self, *shape):
        """Return a view of ``self`` with ``shape``, preserving gradient flow."""
        out_data = self.data.view(*shape)
        if _grad_enabled and self.requires_grad:
            return Tensor(out_data, requires_grad=True, grad_fn=ViewBackward(self))
        return Tensor(out_data, requires_grad=False)

    def permute(self, *dims):
        """Reorder axes according to ``dims`` with inverse-permutation backward."""
        out_data = self.data.permute(*dims)
        if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
            dims = tuple(dims[0])
        if _grad_enabled and self.requires_grad:
            norm = tuple(d % self.ndim for d in dims) if self.ndim else ()
            return Tensor(out_data, requires_grad=True, grad_fn=PermuteBackward(self, norm))
        return Tensor(out_data, requires_grad=False)

    def transpose(self, dim0, dim1):
        """Swap axes ``dim0`` and ``dim1``."""
        if self.ndim == 0:
            self.data.transpose(dim0, dim1)
            return self.reshape(())
        d0 = dim0 % self.ndim
        d1 = dim1 % self.ndim
        dims = list(range(self.ndim))
        dims[d0], dims[d1] = dims[d1], dims[d0]
        return self.permute(dims)

    def squeeze(self, dim=None):
        """Remove axes of size 1 (all of them, or ``dim``)."""
        out_data = self.data.squeeze(dim)
        if _grad_enabled and self.requires_grad:
            return Tensor(out_data, requires_grad=True, grad_fn=ViewBackward(self))
        return Tensor(out_data, requires_grad=False)

    def unsqueeze(self, dim):
        """Insert a size-1 axis at ``dim``."""
        out_data = self.data.unsqueeze(dim)
        if _grad_enabled and self.requires_grad:
            return Tensor(out_data, requires_grad=True, grad_fn=ViewBackward(self))
        return Tensor(out_data, requires_grad=False)

    def expand(self, *sizes):
        """Broadcast ``self`` to ``sizes`` via stride-0 views; backward is ``sum_to_size``."""
        out_data = self.data.expand(*sizes)
        if _grad_enabled and self.requires_grad:
            return Tensor(out_data, requires_grad=True, grad_fn=ExpandBackward(self))
        return Tensor(out_data, requires_grad=False)

    # ---- nabla-shape-ops (given) ----

    def flatten(self, start_dim=0, end_dim=-1):
        out_data = self.data.flatten(start_dim, end_dim)
        if _grad_enabled and self.requires_grad:
            return Tensor(out_data, requires_grad=True, grad_fn=ViewBackward(self))
        return Tensor(out_data, requires_grad=False)

    @property
    def T(self):
        return self.permute(*reversed(range(self.ndim))) if self.ndim >= 2 else self

    @property
    def mT(self):
        if self.ndim == 0:
            return self
        if self.ndim == 1:
            raise RuntimeError(
                f"tensor.mT is only supported on matrices or batches of matrices. "
                f"Got {self.ndim}-D tensor."
            )
        return self.transpose(-2, -1)

    # ---- nabla-sum-mean ----

    def sum(self, dim=None, keepdim=False):
        """Sum elements over ``dim`` (all axes when ``dim`` is ``None``)."""
        if dim is None and not keepdim:
            out_data = self.data.sum()
        else:
            out_data = self.data.sum(dim=dim, keepdim=keepdim)
        if _grad_enabled and self.requires_grad:
            dims = _normalize_reduce_dims(dim, self.ndim)
            return Tensor(
                out_data,
                requires_grad=True,
                grad_fn=SumBackward(self, dims, keepdim),
            )
        return Tensor(out_data, requires_grad=False)

    def mean(self, dim=None, keepdim=False):
        """Mean of elements over ``dim`` (all axes when ``dim`` is ``None``)."""
        if dim is None and not keepdim:
            out_data = self.data.mean()
        else:
            out_data = self.data.mean(dim=dim, keepdim=keepdim)
        if _grad_enabled and self.requires_grad:
            dims = _normalize_reduce_dims(dim, self.ndim)
            count = math.prod(self.shape[d] for d in dims)
            return Tensor(
                out_data,
                requires_grad=True,
                grad_fn=MeanBackward(self, dims, keepdim, count),
            )
        return Tensor(out_data, requires_grad=False)

    # ---- nabla-max-relu-where ----

    def amax(self, dim=(), keepdim=False):
        """Maximum value over ``dim``, splitting backward gradient evenly across ties."""
        out_data = self.data.amax(dim=dim, keepdim=keepdim)
        if _grad_enabled and self.requires_grad:
            dims = _normalize_reduce_dims(None if dim == () else dim, self.ndim)
            node = AmaxBackward(self, dims, keepdim)
            out = Tensor(out_data, requires_grad=True, grad_fn=node)
            node.save_for_backward(self, out)
            return out
        return Tensor(out_data, requires_grad=False)

    def max(self, dim=None, keepdim=False):
        """Maximum element overall (``dim=None``) or ``MaxResult(values, indices)`` along ``dim``.

        With ``dim=None`` and ``keepdim=False``, behaves like ``amax()`` (ties split).
        With ``dim=None`` and ``keepdim=True``, raises ``TypeError`` (matching PyTorch 2.15).
        With an integer ``dim``, returns ``(values, indices)`` where gradients flow solely
        to the single returned argmax index.
        """
        if dim is None:
            if keepdim:
                raise TypeError("max(): argument 'dim' must be int, not NoneType")
            return self.amax()
        res = self.data.max(dim=dim, keepdim=keepdim)
        norm_dim = _normalize_reduce_dims(dim, self.ndim)[0] if self.ndim else 0
        indices = Tensor(res.indices, requires_grad=False)
        if _grad_enabled and self.requires_grad:
            node = MaxDimBackward(self, norm_dim, keepdim, res.indices)
            values = Tensor(res.values, requires_grad=True, grad_fn=node)
        else:
            values = Tensor(res.values, requires_grad=False)
        return dd.MaxResult(values, indices)

    # ---- nabla-max-relu-where (given) ----

    def relu(self):
        return relu(self)

    def maximum(self, other):
        return maximum(self, other)

    def minimum(self, other):
        return minimum(self, other)

    def amin(self, dim=(), keepdim=False):
        return -(-self).amax(dim=dim, keepdim=keepdim)

    def masked_fill(self, mask, value):
        return where(mask, value, self)

    def argmax(self, dim=None, keepdim=False):
        return Tensor(self.data.argmax(dim=dim, keepdim=keepdim), requires_grad=False)

    def argmin(self, dim=None, keepdim=False):
        return Tensor(self.data.argmin(dim=dim, keepdim=keepdim), requires_grad=False)

    def __eq__(self, other):
        rhs = other.data if isinstance(other, Tensor) else other
        return Tensor(self.data == rhs, requires_grad=False)

    def __ne__(self, other):
        rhs = other.data if isinstance(other, Tensor) else other
        return Tensor(self.data != rhs, requires_grad=False)

    def __lt__(self, other):
        rhs = other.data if isinstance(other, Tensor) else other
        return Tensor(self.data < rhs, requires_grad=False)

    def __le__(self, other):
        rhs = other.data if isinstance(other, Tensor) else other
        return Tensor(self.data <= rhs, requires_grad=False)

    def __gt__(self, other):
        rhs = other.data if isinstance(other, Tensor) else other
        return Tensor(self.data > rhs, requires_grad=False)

    def __ge__(self, other):
        rhs = other.data if isinstance(other, Tensor) else other
        return Tensor(self.data >= rhs, requires_grad=False)

    # ---- nabla-matmul ----

    def __matmul__(self, other):
        """Matrix product ``self @ other``."""
        return matmul(self, other)

    # ---- nabla-matmul (given) ----

    def matmul(self, other):
        return matmul(self, other)

    # ---- nabla-indexing ----

    def __getitem__(self, index):
        """Basic or advanced tensor indexing with differentiable backward."""
        raw_index = _unwrap_index(index)
        out_data = self.data[raw_index]
        if _grad_enabled and self.requires_grad:
            if _is_basic_index(raw_index):
                node = SliceBackward(self, raw_index)
            else:
                node = IndexBackward(self, raw_index)
            return Tensor(out_data, requires_grad=True, grad_fn=node)
        return Tensor(out_data, requires_grad=False)

    def gather(self, dim, index):
        """Gather elements along ``dim`` using integer tensor ``index``."""
        raw_index = index.data if isinstance(index, Tensor) else index
        out_data = self.data.gather(dim, raw_index)
        if _grad_enabled and self.requires_grad:
            norm_dim = dim % max(self.ndim, 1)
            return Tensor(
                out_data,
                requires_grad=True,
                grad_fn=GatherBackward(self, norm_dim, raw_index),
            )
        return Tensor(out_data, requires_grad=False)

    # ---- nabla-indexing (given) ----

    def index_select(self, dim, index):
        raw_index = index.data if isinstance(index, Tensor) else index
        norm_dim = dim % max(self.ndim, 1)
        if self.ndim == 0:
            self.data.index_select(dim, raw_index)
            return self.reshape(())
        idx = (slice(None),) * norm_dim + (raw_index,)
        return self[idx]

    # ---- nabla-cat-stack-split ----

    def split(self, split_size, dim=0):
        """Split ``self`` along ``dim`` into a tuple of tensors sharing one ``SplitBackward`` node."""
        pieces_data = self.data.split(split_size, dim=dim)
        if _grad_enabled and self.requires_grad:
            norm_dim = dim % self.ndim
            shapes = tuple(p.shape for p in pieces_data)
            node = SplitBackward(self, norm_dim, shapes)
            return tuple(
                Tensor(p, requires_grad=True, grad_fn=node, output_nr=i)
                for i, p in enumerate(pieces_data)
            )
        return tuple(Tensor(p, requires_grad=False) for p in pieces_data)

    def unbind(self, dim=0):
        """Remove ``dim`` and return a tuple of slices sharing one ``UnbindBackward`` node."""
        pieces_data = self.data.unbind(dim=dim)
        if _grad_enabled and self.requires_grad:
            norm_dim = dim % self.ndim
            shapes = tuple(p.shape for p in pieces_data)
            node = UnbindBackward(self, norm_dim, shapes)
            return tuple(
                Tensor(p, requires_grad=True, grad_fn=node, output_nr=i)
                for i, p in enumerate(pieces_data)
            )
        return tuple(Tensor(p, requires_grad=False) for p in pieces_data)

    # ---- nabla-cat-stack-split (given) ----

    def chunk(self, chunks, dim=0):
        if not isinstance(chunks, int) or isinstance(chunks, bool):
            raise TypeError(f"chunk(): argument 'chunks' must be int, not {type(chunks).__name__}")
        if self.ndim == 0:
            raise RuntimeError("chunk expects at least a 1-dimensional tensor")
        if chunks <= 0:
            raise RuntimeError(f"chunk expects `chunks` to be greater than 0, got: {chunks}")
        length = self.shape[dim % self.ndim]
        if length == 0:
            return self.split([0] * chunks, dim=dim)
        return self.split(-(-length // chunks), dim=dim)

    # ---- nabla-nonlinear-losses (given) ----

    def tanh(self):
        return tanh(self)

    def sigmoid(self):
        return sigmoid(self)

    def logsumexp(self, dim, keepdim=False):
        return logsumexp(self, dim=dim, keepdim=keepdim)

    def log_softmax(self, dim=-1):
        return log_softmax(self, dim=dim)

    # ---- nabla-no-grad-detach ----

    def detach(self):
        """Return a new leaf ``Tensor`` sharing storage (and version counter) with ``requires_grad=False``."""
        view = self.data.as_strided(self.data.shape, self.data.stride(), self.data.storage_offset())
        return Tensor(view, requires_grad=False)

    def requires_grad_(self, requires_grad=True):
        """Change ``self.requires_grad`` in place on a leaf tensor and return ``self``.

        Raises ``RuntimeError`` if ``self`` is not a leaf or is not floating point when
        enabling gradients.
        """
        requires_grad = bool(requires_grad)
        if requires_grad == self.requires_grad:
            return self
        if not self.is_leaf:
            raise RuntimeError(
                "you can only change requires_grad flags of leaf variables. "
                "If you want to use a computed variable in a subgraph that doesn't require "
                "differentiation use var_no_grad = var.detach()."
            )
        if requires_grad and not self.dtype.is_floating_point:
            raise RuntimeError("only Tensors of floating point dtype can require gradients")
        self.requires_grad = requires_grad
        return self

    # ---- nabla-version-counters ----

    def add_(self, other):
        """In-place addition ``self += other`` with leaf refusal and graph rewiring."""
        _check_inplace(self)
        other_t = _ensure_tensor(other, self)
        self.data.add_(other_t.data)
        if _grad_enabled and (self.requires_grad or other_t.requires_grad):
            node = AddBackward(self, other_t)
            self.grad_fn = node
            self.output_nr = 0
            self.requires_grad = True
        return self

    def mul_(self, other):
        """In-place multiplication ``self *= other`` with leaf refusal and graph rewiring."""
        _check_inplace(self)
        other_t = _ensure_tensor(other, self)
        need_grad = _grad_enabled and (self.requires_grad or other_t.requires_grad)
        node = None
        if need_grad:
            old_edge = _make_edge(self)
            old_meta = InputMetadata(self.shape, self.dtype, self.device)
            old_snapshot = Tensor(self.data.clone(), requires_grad=False)
            node = MulBackward(old_snapshot, other_t)
            node.next_edges = (old_edge, _make_edge(other_t))
            node.input_metadata = (old_meta, InputMetadata(other_t.shape, other_t.dtype, other_t.device))
        self.data.mul_(other_t.data)
        if need_grad:
            self.grad_fn = node
            self.output_nr = 0
            self.requires_grad = True
        return self

    def fill_(self, value):
        """In-place fill with scalar ``value`` (refuses leaf tensors requiring grad)."""
        _check_inplace(self)
        val = value.item() if isinstance(value, Tensor) else value
        self.data.fill_(val)
        if _grad_enabled and self.requires_grad:
            node = FillBackward(self)
            self.grad_fn = node
            self.output_nr = 0
        return self

    def zero_(self):
        """In-place fill with zero."""
        return self.fill_(0)

    def copy_(self, src):
        """In-place copy from ``src`` (refuses leaf tensors requiring grad)."""
        _check_inplace(self)
        src_t = _ensure_tensor(src, self)
        self.data.copy_(src_t.data)
        if _grad_enabled and (self.requires_grad or src_t.requires_grad):
            node = CopyBackward(self, src_t)
            self.grad_fn = node
            self.output_nr = 0
            self.requires_grad = True
        return self

    # ---- nabla-version-counters (given) ----

    def sub_(self, other):
        return self.add_(-_ensure_tensor(other, self))

    def div_(self, other):
        return self.mul_(_ensure_tensor(other, self) ** -1)

    def __iadd__(self, other):
        return self.add_(other)

    def __isub__(self, other):
        return self.sub_(other)

    def __imul__(self, other):
        return self.mul_(other)

    def __itruediv__(self, other):
        return self.div_(other)

    # ---- nabla-hooks ----

    def register_hook(self, hook):
        """Register a backward hook ``hook(grad) -> Tensor | None`` on this tensor.

        Raises ``RuntimeError`` if ``self.requires_grad`` is ``False``. Returns a
        ``HookHandle`` whose ``remove()`` unregisters the hook.
        """
        if not self.requires_grad:
            raise RuntimeError("cannot register a hook on a tensor that doesn't require gradient")
        edge = _make_edge(self)
        hook_list = edge.function._hooks.setdefault(edge.input_nr, [])
        handle = HookHandle(hook_list, hook)
        hook_list.append(handle)
        return handle

    def retain_grad(self):
        """Populate ``self.grad`` during backward even when ``self`` is a non-leaf tensor.

        Implemented by registering a backward hook. Raises ``RuntimeError`` if
        ``self.requires_grad`` is ``False``. No-op on a leaf tensor.
        """
        if not self.requires_grad:
            raise RuntimeError("can't retain_grad on Tensor that has requires_grad=False")
        if self.is_leaf or self._retains_grad:
            return
        self._retains_grad = True

        def _retain(grad):
            if _grad_enabled:
                self.grad = grad if self.grad is None else self.grad + grad
            else:
                if self.grad is None:
                    self.grad = Tensor(grad.data.clone(), requires_grad=False)
                else:
                    self.grad.data.add_(grad.data)

        _retain._is_retain_grad = True
        self.register_hook(_retain)


# =====================================================================================
# Tensor factories (given).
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
        super().__init__(
            next_edges=(_make_edge(a), _make_edge(b)),
            input_metadata=(
                InputMetadata(a.shape, a.dtype, a.device),
                InputMetadata(b.shape, b.dtype, b.device),
            ),
        )

    # ---- nabla-first-backward ----

    def apply(self, grad):
        """Pass ``grad`` unchanged to both inputs (engine un-broadcasts centrally)."""
        return (grad, grad)


class MulBackward(Node):
    """Backward node for elementwise multiplication ``a * b``."""

    def __init__(self, a, b):
        """Record edges, input metadata, and save ``(a, b)`` for backward."""
        super().__init__(
            next_edges=(_make_edge(a), _make_edge(b)),
            input_metadata=(
                InputMetadata(a.shape, a.dtype, a.device),
                InputMetadata(b.shape, b.dtype, b.device),
            ),
        )
        self.save_for_backward(a, b)

    # ---- nabla-first-backward ----

    def apply(self, grad):
        """Return ``(grad * b, grad * a)``, substituting ``None`` for any input edge with ``function is None``."""
        a, b = self.saved_tensors
        ga = grad * b if self.next_edges[0].function is not None else None
        gb = grad * a if self.next_edges[1].function is not None else None
        return (ga, gb)


# ---- nabla-gradcheck ----


def numerical_grad(func, inputs, eps=1e-6):
    """Compute central-difference gradients of scalar ``func(*inputs)`` in float64.

    ``inputs`` is a ``Tensor`` or a tuple/list of ``Tensor``s. Only inputs with
    ``requires_grad=True`` are differentiated; others yield ``None``. Perturbations are
    applied to fresh copies so caller tensors are not mutated. Returns a tuple of
    ``dd.Tensor | None`` matching ``inputs``. Raises ``ValueError`` if ``eps <= 0`` or
    the output is not a single element.
    """
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")
    in_tuple = (inputs,) if isinstance(inputs, Tensor) else tuple(inputs)
    results = []
    for idx, inp in enumerate(in_tuple):
        if not isinstance(inp, Tensor) or not inp.requires_grad:
            results.append(None)
            continue
        if inp.dtype is not dd.float64:
            raise ValueError(f"numerical_grad requires float64 inputs, got {inp.dtype}")
        base_flat = inp.data.clone().reshape(-1).tolist()
        n = len(base_flat)
        grad_flat = [0.0] * n
        for k in range(n):
            plus_flat = list(base_flat)
            plus_flat[k] += eps
            minus_flat = list(base_flat)
            minus_flat[k] -= eps

            args_plus = list(in_tuple)
            args_plus[idx] = Tensor(
                dd.tensor(plus_flat, dtype=dd.float64, device=inp.device).reshape(inp.shape),
                requires_grad=False,
            )
            args_minus = list(in_tuple)
            args_minus[idx] = Tensor(
                dd.tensor(minus_flat, dtype=dd.float64, device=inp.device).reshape(inp.shape),
                requires_grad=False,
            )
            f_plus = func(*args_plus)
            f_minus = func(*args_minus)
            if f_plus.numel() != 1 or f_minus.numel() != 1:
                raise ValueError("numerical_grad expects a scalar (1-element) output")
            grad_flat[k] = (f_plus.item() - f_minus.item()) / (2.0 * eps)
        results.append(
            dd.tensor(grad_flat, dtype=dd.float64, device=inp.device).reshape(inp.shape)
        )
    return tuple(results)


def gradcheck(func, inputs, eps=1e-6, atol=1e-5, rtol=1e-3, raise_exception=True):
    """Compare analytical backward gradients of ``func(*inputs)`` against central differences.

    Supports scalar or multi-element tensor outputs (or tuples of tensors) by projecting
    non-scalar outputs against a deterministic unit-basis sweep over output elements.
    All differentiated inputs must have dtype ``dd.float64``. Returns ``True`` if every
    element satisfies ``|a - n| <= atol + rtol * |n|``; otherwise raises ``AssertionError``
    when ``raise_exception=True`` or returns ``False``.
    """
    in_tuple = (inputs,) if isinstance(inputs, Tensor) else tuple(inputs)
    probe = func(*[
        Tensor(t.data.clone(), requires_grad=False) if isinstance(t, Tensor) else t
        for t in in_tuple
    ])
    out_list = (probe,) if isinstance(probe, Tensor) else tuple(probe)

    for out_idx, out_sample in enumerate(out_list):
        if not isinstance(out_sample, Tensor) or not out_sample.dtype.is_floating_point:
            continue
        m = out_sample.numel()
        for elem_idx in range(m):
            # Analytical gradient via fresh leaves + backward with unit basis vector.
            fresh = [
                Tensor(t.data.clone(), requires_grad=t.requires_grad)
                if isinstance(t, Tensor)
                else t
                for t in in_tuple
            ]
            res = func(*fresh)
            target = res if isinstance(res, Tensor) else res[out_idx]
            if not target.requires_grad:
                analytic = tuple(
                    dd.zeros(t.shape, dtype=dd.float64, device=t.device)
                    if isinstance(t, Tensor) and t.requires_grad
                    else None
                    for t in fresh
                )
            else:
                if m == 1:
                    target.backward()
                else:
                    basis = [0.0] * m
                    basis[elem_idx] = 1.0
                    seed = Tensor(
                        dd.tensor(basis, dtype=dd.float64, device=out_sample.device).reshape(
                            out_sample.shape
                        ),
                        requires_grad=False,
                    )
                    target.backward(seed)
                analytic = tuple(
                    (
                        t.grad.data
                        if t.grad is not None
                        else dd.zeros(t.shape, dtype=dd.float64, device=t.device)
                    )
                    if isinstance(t, Tensor) and t.requires_grad
                    else None
                    for t in fresh
                )

            def _elem_scalar(*args, _oi=out_idx, _ei=elem_idx):
                r = func(*args)
                t = r if isinstance(r, Tensor) else r[_oi]
                return Tensor(
                    dd.tensor(t.data.reshape(-1)[_ei].item(), dtype=dd.float64, device=t.device),
                    requires_grad=False,
                )

            numeric = numerical_grad(_elem_scalar, in_tuple, eps=eps)
            for inp_idx, (a_dd, n_dd) in enumerate(zip(analytic, numeric)):
                if a_dd is None or n_dd is None:
                    continue
                a_vals = a_dd.reshape(-1).tolist()
                n_vals = n_dd.reshape(-1).tolist()
                for pos, (av, nv) in enumerate(zip(a_vals, n_vals)):
                    diff = abs(av - nv)
                    if math.isnan(diff) or diff > atol + rtol * abs(nv):
                        if raise_exception:
                            raise AssertionError(
                                f"gradcheck failed for input {inp_idx} at flat index {pos} "
                                f"(output {out_idx}[{elem_idx}]): analytic={av}, numeric={nv}, "
                                f"diff={diff}"
                            )
                        return False
    return True


# ---- nabla-broadcast-arith ----


class SumToSizeBackward(Node):
    """Backward node for ``sum_to_size`` (expands upstream gradient back to input shape)."""

    def __init__(self, x):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.input_shape = x.shape

    def apply(self, grad):
        """Expand ``grad`` back to ``self.input_shape`` using differentiable nabla ops."""
        if self.next_edges[0].function is None:
            return (None,)
        if grad.shape == self.input_shape:
            return (grad,)
        return (grad + zeros(self.input_shape, dtype=grad.dtype, device=grad.device),)


def sum_to_size(t, shape):
    """Sum ``t`` across broadcast dimensions so the result has ``shape``.

    ``shape`` must be broadcast-compatible with ``t.shape`` (no extra dimensions and
    every dimension equal to ``t.shape`` or ``1``). Differentiable via
    ``SumToSizeBackward``.
    """
    shape = tuple(shape)
    if t.shape == shape:
        return t
    lead = t.ndim - len(shape)
    if lead < 0:
        raise RuntimeError(f"size {list(shape)} is not expandable to size {list(t.shape)}")
    reduce_dims = list(range(lead))
    for i, (s_target, s_cur) in enumerate(zip(shape, t.shape[lead:])):
        if s_target == 1 and s_cur != 1:
            reduce_dims.append(lead + i)
        elif s_target != s_cur:
            raise RuntimeError(f"size {list(shape)} is not expandable to size {list(t.shape)}")
    out_data = t.data
    if reduce_dims:
        out_data = out_data.sum(dim=tuple(reduce_dims), keepdim=True)
    if out_data.shape != shape:
        out_data = out_data.reshape(shape)
    if _grad_enabled and t.requires_grad:
        return Tensor(out_data, requires_grad=True, grad_fn=SumToSizeBackward(t))
    return Tensor(out_data, requires_grad=False)


class NegBackward(Node):
    """Backward node for elementwise negation ``-x``."""

    def __init__(self, x):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )

    def apply(self, grad):
        return (-grad,)


class SubBackward(Node):
    """Backward node for elementwise subtraction ``a - b``."""

    def __init__(self, a, b):
        super().__init__(
            next_edges=(_make_edge(a), _make_edge(b)),
            input_metadata=(
                InputMetadata(a.shape, a.dtype, a.device),
                InputMetadata(b.shape, b.dtype, b.device),
            ),
        )

    def apply(self, grad):
        ga = grad if self.next_edges[0].function is not None else None
        gb = -grad if self.next_edges[1].function is not None else None
        return (ga, gb)


class DivBackward(Node):
    """Backward node for elementwise division ``a / b``."""

    def __init__(self, a, b):
        super().__init__(
            next_edges=(_make_edge(a), _make_edge(b)),
            input_metadata=(
                InputMetadata(a.shape, a.dtype, a.device),
                InputMetadata(b.shape, b.dtype, b.device),
            ),
        )
        self.save_for_backward(a, b)

    def apply(self, grad):
        a, b = self.saved_tensors
        ga = grad / b if self.next_edges[0].function is not None else None
        gb = -grad * (a / b) / b if self.next_edges[1].function is not None else None
        return (ga, gb)


# ---- nabla-pow-exp-log ----


class PowScalarBackward(Node):
    """Backward node for ``x ** c`` where ``c`` is a Python scalar."""

    def __init__(self, x, exponent):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.exponent = exponent
        self.save_for_backward(x)

    def apply(self, grad):
        (x,) = self.saved_tensors
        c = self.exponent
        if c == 0:
            return (zeros_like(grad),)
        if c == 1:
            return (grad,)
        return (grad * c * (x ** (c - 1)),)


class PowTensorBackward(Node):
    """Backward node for ``x ** y`` where both operands are tensors."""

    def __init__(self, x, y):
        super().__init__(
            next_edges=(_make_edge(x), _make_edge(y)),
            input_metadata=(
                InputMetadata(x.shape, x.dtype, x.device),
                InputMetadata(y.shape, y.dtype, y.device),
            ),
        )

    def apply(self, grad):
        x, y, out = self.saved_tensors
        need_x = self.next_edges[0].function is not None
        need_y = self.next_edges[1].function is not None
        has_zero_x = bool((x.data == 0).any())
        has_zero_y = bool((y.data == 0).any())
        gx = None
        gy = None
        if need_x:
            if not has_zero_x and not has_zero_y:
                gx = grad * y * (x ** (y - 1.0))
            else:
                y_zero = y.data == 0
                y_one = y.data == 1
                safe_ym1 = dd.where(y_zero, 1.0, y.data - 1.0)
                raw = grad.data * y.data * (x.data ** safe_ym1)
                gx_data = dd.where(y_zero, 0.0, dd.where(y_one, grad.data, raw))
                gx = Tensor(gx_data, requires_grad=False)
        if need_y:
            if not has_zero_x:
                gy = grad * out * x.log()
            else:
                x_zero_nonneg = (x.data == 0) & (y.data >= 0)
                safe_x = dd.where(x_zero_nonneg, 1.0, x.data)
                gy_data = dd.where(x_zero_nonneg, 0.0, grad.data * out.data * safe_x.log())
                gy = Tensor(gy_data, requires_grad=False)
        return (gx, gy)


class SqrtBackward(Node):
    """Backward node for ``sqrt(x)``."""

    def __init__(self, x):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )

    def apply(self, grad):
        (out,) = self.saved_tensors
        return (grad / (2.0 * out),)


class ExpBackward(Node):
    """Backward node for ``exp(x)``."""

    def __init__(self, x):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )

    def apply(self, grad):
        (out,) = self.saved_tensors
        return (grad * out,)


class LogBackward(Node):
    """Backward node for ``log(x)``."""

    def __init__(self, x):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.save_for_backward(x)

    def apply(self, grad):
        (x,) = self.saved_tensors
        return (grad / x,)


# ---- nabla-pow-exp-log (given) ----


def exp(x):
    return x.exp()


def log(x):
    return x.log()


def sqrt(x):
    return x.sqrt()


# ---- nabla-shape-ops ----


class ViewBackward(Node):
    """Backward node for ``view``, ``reshape``, ``squeeze``, ``unsqueeze``, and ``flatten``."""

    def __init__(self, x):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.input_shape = x.shape

    def apply(self, grad):
        return (grad.reshape(self.input_shape),)


class PermuteBackward(Node):
    """Backward node for ``permute`` and ``transpose`` using the inverse permutation."""

    def __init__(self, x, dims):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        inv = [0] * len(dims)
        for new_axis, old_axis in enumerate(dims):
            inv[old_axis] = new_axis
        self.inv_dims = tuple(inv)

    def apply(self, grad):
        return (grad.permute(self.inv_dims),)


class ExpandBackward(Node):
    """Backward node for ``expand`` using ``sum_to_size``."""

    def __init__(self, x):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.input_shape = x.shape

    def apply(self, grad):
        return (sum_to_size(grad, self.input_shape),)


# ---- nabla-sum-mean ----


def _expand_reduced_grad(grad, input_shape, dims, keepdim):
    """Re-insert reduced ``dims`` (when ``not keepdim``) and expand ``grad`` to ``input_shape``."""
    out = grad
    if not keepdim:
        for d in dims:
            out = out.unsqueeze(d)
    return out.expand(input_shape)


class SumBackward(Node):
    """Backward node for ``Tensor.sum``."""

    def __init__(self, x, dims, keepdim):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.input_shape = x.shape
        self.dims = dims
        self.keepdim = keepdim

    def apply(self, grad):
        return (_expand_reduced_grad(grad, self.input_shape, self.dims, self.keepdim),)


class MeanBackward(Node):
    """Backward node for ``Tensor.mean``."""

    def __init__(self, x, dims, keepdim, count):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.input_shape = x.shape
        self.dims = dims
        self.keepdim = keepdim
        self.count = count

    def apply(self, grad):
        return (
            _expand_reduced_grad(grad, self.input_shape, self.dims, self.keepdim) / self.count,
        )


# ---- nabla-max-relu-where ----


class AmaxBackward(Node):
    """Backward node for ``Tensor.amax``, splitting gradient equally across ties."""

    def __init__(self, x, dims, keepdim):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.input_shape = x.shape
        self.dims = dims
        self.keepdim = keepdim

    def apply(self, grad):
        x, out = self.saved_tensors
        out_exp = _expand_reduced_grad(out, self.input_shape, self.dims, self.keepdim)
        g_exp = _expand_reduced_grad(grad, self.input_shape, self.dims, self.keepdim)
        mask_dd = (x.data == out_exp.data).to(grad.dtype)
        if self.dims:
            counts_dd = mask_dd.sum(dim=self.dims, keepdim=True)
        else:
            counts_dd = dd.ones(self.input_shape, dtype=grad.dtype, device=grad.device)
        weight = Tensor(mask_dd / counts_dd, requires_grad=False)
        return (g_exp * weight,)


class MaxDimBackward(Node):
    """Backward node for ``Tensor.max(dim)``, routing gradient to the single argmax index."""

    def __init__(self, x, dim, keepdim, indices_data):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.input_shape = x.shape
        self.dim = dim
        self.keepdim = keepdim
        self.indices_data = indices_data

    def apply(self, grad):
        if not self.keepdim and len(self.input_shape) > 0:
            g = grad.unsqueeze(self.dim)
            idx = self.indices_data.unsqueeze(self.dim)
        else:
            g = grad
            idx = self.indices_data
        out_dd = dd.zeros(self.input_shape, dtype=grad.dtype, device=grad.device)
        out_dd.scatter_add_(self.dim, idx, g.data)
        if _grad_enabled and g.requires_grad:
            return (
                Tensor(
                    out_dd,
                    requires_grad=True,
                    grad_fn=_ScatterAddBackward(g, self.dim, idx),
                ),
            )
        return (Tensor(out_dd, requires_grad=False),)


class MaximumBackward(Node):
    """Backward node for elementwise ``maximum(a, b)``, splitting ties ``g / 2``."""

    def __init__(self, a, b):
        super().__init__(
            next_edges=(_make_edge(a), _make_edge(b)),
            input_metadata=(
                InputMetadata(a.shape, a.dtype, a.device),
                InputMetadata(b.shape, b.dtype, b.device),
            ),
        )
        self.save_for_backward(a, b)

    def apply(self, grad):
        a, b = self.saved_tensors
        gt = (a.data > b.data).to(grad.dtype)
        eq = (a.data == b.data).to(grad.dtype)
        lt = (a.data < b.data).to(grad.dtype)
        wa = Tensor(gt + eq * 0.5, requires_grad=False)
        wb = Tensor(lt + eq * 0.5, requires_grad=False)
        ga = grad * wa if self.next_edges[0].function is not None else None
        gb = grad * wb if self.next_edges[1].function is not None else None
        return (ga, gb)


class ReluBackward(Node):
    """Backward node for ``relu(x)`` with subgradient ``0`` at ``x == 0``."""

    def __init__(self, x):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.save_for_backward(x)

    def apply(self, grad):
        (x,) = self.saved_tensors
        mask = Tensor((x.data > 0).to(grad.dtype), requires_grad=False)
        return (grad * mask,)


class WhereBackward(Node):
    """Backward node for ``where(condition, a, b)``."""

    def __init__(self, condition_data, a, b):
        super().__init__(
            next_edges=(_make_edge(a), _make_edge(b)),
            input_metadata=(
                InputMetadata(a.shape, a.dtype, a.device),
                InputMetadata(b.shape, b.dtype, b.device),
            ),
        )
        self.condition_data = condition_data

    def apply(self, grad):
        cond = Tensor(self.condition_data, requires_grad=False)
        ga = where(cond, grad, 0.0) if self.next_edges[0].function is not None else None
        gb = where(cond, 0.0, grad) if self.next_edges[1].function is not None else None
        return (ga, gb)


def maximum(a, b):
    """Elementwise maximum of two tensors; ties split backward gradients ``g / 2``."""
    if not isinstance(b, Tensor):
        raise TypeError("maximum(): argument 'other' must be Tensor")
    out_data = dd.maximum(a.data, b.data)
    if _grad_enabled and (a.requires_grad or b.requires_grad):
        return Tensor(out_data, requires_grad=True, grad_fn=MaximumBackward(a, b))
    return Tensor(out_data, requires_grad=False)


def relu(x):
    """Elementwise rectified linear unit ``max(x, 0)`` with derivative ``0`` at ``0``."""
    zero = dd.zeros((), dtype=x.dtype, device=x.device)
    out_data = dd.maximum(x.data, zero)
    if _grad_enabled and x.requires_grad:
        return Tensor(out_data, requires_grad=True, grad_fn=ReluBackward(x))
    return Tensor(out_data, requires_grad=False)


def where(condition, a, b):
    """Select elements from ``a`` where ``condition`` is true and ``b`` otherwise."""
    cond_data = condition.data if isinstance(condition, Tensor) else condition
    if not isinstance(a, Tensor) and not isinstance(b, Tensor):
        return Tensor(dd.where(cond_data, a, b), requires_grad=False)
    ref = a if isinstance(a, Tensor) else b
    a_t = _ensure_tensor(a, ref)
    b_t = _ensure_tensor(b, ref)
    out_data = dd.where(cond_data, a_t.data, b_t.data)
    if _grad_enabled and (a_t.requires_grad or b_t.requires_grad):
        return Tensor(out_data, requires_grad=True, grad_fn=WhereBackward(cond_data, a_t, b_t))
    return Tensor(out_data, requires_grad=False)


# ---- nabla-max-relu-where (given) ----


class _ScatterAddBackward(Node):
    """Reverse of ``scatter_add`` (a ``gather``), enabling double backward through ``max(dim)`` and ``gather``."""

    def __init__(self, src, dim, index_data):
        super().__init__(
            next_edges=(_make_edge(src),),
            input_metadata=(InputMetadata(src.shape, src.dtype, src.device),),
        )
        self.dim = dim
        self.index_data = index_data

    def apply(self, grad):
        return (grad.gather(self.dim, Tensor(self.index_data, requires_grad=False)),)


def minimum(a, b):
    if not isinstance(b, Tensor):
        raise TypeError("minimum(): argument 'other' must be Tensor")
    return -maximum(-a, -b)


# ---- nabla-matmul ----


class MatmulBackward(Node):
    """Backward node for ``matmul(a, b)`` supporting 1-D, 2-D, and broadcast batched inputs."""

    def __init__(self, a, b):
        super().__init__(
            next_edges=(_make_edge(a), _make_edge(b)),
            input_metadata=(
                InputMetadata(a.shape, a.dtype, a.device),
                InputMetadata(b.shape, b.dtype, b.device),
            ),
        )
        self.save_for_backward(a, b)

    def apply(self, grad):
        a, b = self.saved_tensors
        need_a = self.next_edges[0].function is not None
        need_b = self.next_edges[1].function is not None
        ga = gb = None
        if a.ndim == 1 and b.ndim == 1:
            if need_a:
                ga = grad * b
            if need_b:
                gb = grad * a
            return (ga, gb)
        a_mat = a.unsqueeze(0) if a.ndim == 1 else a
        b_mat = b.unsqueeze(-1) if b.ndim == 1 else b
        g_mat = grad
        if a.ndim == 1:
            g_mat = g_mat.unsqueeze(-2)
        if b.ndim == 1:
            g_mat = g_mat.unsqueeze(-1)
        if need_a:
            ga = matmul(g_mat, b_mat.mT)
            if a.ndim == 1:
                ga = ga.squeeze(-2)
            ga = sum_to_size(ga, a.shape)
        if need_b:
            gb = matmul(a_mat.mT, g_mat)
            if b.ndim == 1:
                gb = gb.squeeze(-1)
            gb = sum_to_size(gb, b.shape)
        return (ga, gb)


def matmul(a, b):
    """Matrix product of ``a`` and ``b`` supporting 1-D, 2-D, and broadcast batched shapes."""
    if not isinstance(a, Tensor) or not isinstance(b, Tensor):
        raise TypeError("matmul expects Tensor arguments")
    out_data = dd.matmul(a.data, b.data)
    if _grad_enabled and (a.requires_grad or b.requires_grad):
        return Tensor(out_data, requires_grad=True, grad_fn=MatmulBackward(a, b))
    return Tensor(out_data, requires_grad=False)


# ---- nabla-indexing (given) ----


class _IndexScatterBackward(Node):
    """Reverse of zero-padded index scatter (re-indexes upstream grad), for double backward."""

    def __init__(self, grad_src, raw_index):
        super().__init__(
            next_edges=(_make_edge(grad_src),),
            input_metadata=(InputMetadata(grad_src.shape, grad_src.dtype, grad_src.device),),
        )
        self.raw_index = raw_index

    def apply(self, grad):
        return (grad[self.raw_index],)


# ---- nabla-indexing ----


class SliceBackward(Node):
    """Backward node for basic slicing and integer indexing (zero-pads into input shape)."""

    def __init__(self, x, raw_index):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.input_shape = x.shape
        self.raw_index = raw_index

    def apply(self, grad):
        out_dd = _scatter_index_add_dd(
            self.input_shape, self.raw_index, grad.data, grad.dtype, grad.device
        )
        if _grad_enabled and grad.requires_grad:
            return (
                Tensor(
                    out_dd,
                    requires_grad=True,
                    grad_fn=_IndexScatterBackward(grad, self.raw_index),
                ),
            )
        return (Tensor(out_dd, requires_grad=False),)


class IndexBackward(Node):
    """Backward node for advanced tensor/mask indexing (accumulates repeated indices)."""

    def __init__(self, x, raw_index):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.input_shape = x.shape
        self.raw_index = raw_index

    def apply(self, grad):
        out_dd = _scatter_index_add_dd(
            self.input_shape, self.raw_index, grad.data, grad.dtype, grad.device
        )
        if _grad_enabled and grad.requires_grad:
            return (
                Tensor(
                    out_dd,
                    requires_grad=True,
                    grad_fn=_IndexScatterBackward(grad, self.raw_index),
                ),
            )
        return (Tensor(out_dd, requires_grad=False),)


class GatherBackward(Node):
    """Backward node for ``Tensor.gather`` using accumulating ``scatter_add_``."""

    def __init__(self, x, dim, index_data):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.input_shape = x.shape
        self.dim = dim
        self.index_data = index_data

    def apply(self, grad):
        out_dd = dd.zeros(self.input_shape, dtype=grad.dtype, device=grad.device)
        out_dd.scatter_add_(self.dim, self.index_data, grad.data)
        if _grad_enabled and grad.requires_grad:
            return (
                Tensor(
                    out_dd,
                    requires_grad=True,
                    grad_fn=_ScatterAddBackward(grad, self.dim, self.index_data),
                ),
            )
        return (Tensor(out_dd, requires_grad=False),)


# ---- nabla-cat-stack-split ----


class CatBackward(Node):
    """Backward node for ``cat(tensors, dim)`` (splits upstream grad along ``dim``)."""

    def __init__(self, tensors, dim):
        super().__init__(
            next_edges=tuple(_make_edge(t) for t in tensors),
            input_metadata=tuple(InputMetadata(t.shape, t.dtype, t.device) for t in tensors),
        )
        self.dim = dim
        self.sizes = tuple(t.shape[dim] for t in tensors)

    def apply(self, grad):
        return grad.split(self.sizes, dim=self.dim)


class StackBackward(Node):
    """Backward node for ``stack(tensors, dim)`` (unbinds upstream grad along ``dim``)."""

    def __init__(self, tensors, dim):
        super().__init__(
            next_edges=tuple(_make_edge(t) for t in tensors),
            input_metadata=tuple(InputMetadata(t.shape, t.dtype, t.device) for t in tensors),
        )
        self.dim = dim

    def apply(self, grad):
        return grad.unbind(dim=self.dim)


class SplitBackward(Node):
    """Multi-output backward node for ``Tensor.split`` (and ``chunk``).

    Receives one gradient slot per split piece (``None`` for unused pieces) and
    concatenates them along ``dim``.
    """

    def __init__(self, x, dim, piece_shapes):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
            num_inputs=len(piece_shapes),
        )
        self.dim = dim
        self.piece_shapes = piece_shapes
        self.dtype = x.dtype
        self.device = x.device

    def apply(self, *grad_outputs):
        filled = [
            g if g is not None else zeros(shape, dtype=self.dtype, device=self.device)
            for g, shape in zip(grad_outputs, self.piece_shapes)
        ]
        return (cat(filled, dim=self.dim),)


class UnbindBackward(Node):
    """Multi-output backward node for ``Tensor.unbind``.

    Receives one gradient slot per unbound slice (``None`` for unused slices) and
    stacks them along ``dim``.
    """

    def __init__(self, x, dim, piece_shapes):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
            num_inputs=len(piece_shapes),
        )
        self.dim = dim
        self.piece_shapes = piece_shapes
        self.dtype = x.dtype
        self.device = x.device

    def apply(self, *grad_outputs):
        filled = [
            g if g is not None else zeros(shape, dtype=self.dtype, device=self.device)
            for g, shape in zip(grad_outputs, self.piece_shapes)
        ]
        return (stack(filled, dim=self.dim),)


def cat(tensors, dim=0):
    """Concatenate a non-empty sequence of ``Tensor``s along existing axis ``dim``."""
    tensors = tuple(tensors)
    out_data = dd.cat([t.data for t in tensors], dim=dim)
    if _grad_enabled and any(t.requires_grad for t in tensors):
        norm_dim = dim % out_data.ndim
        return Tensor(out_data, requires_grad=True, grad_fn=CatBackward(tensors, norm_dim))
    return Tensor(out_data, requires_grad=False)


def stack(tensors, dim=0):
    """Stack a non-empty sequence of equal-shape ``Tensor``s along a new axis ``dim``."""
    tensors = tuple(tensors)
    out_data = dd.stack([t.data for t in tensors], dim=dim)
    if _grad_enabled and any(t.requires_grad for t in tensors):
        norm_dim = dim % out_data.ndim
        return Tensor(out_data, requires_grad=True, grad_fn=StackBackward(tensors, norm_dim))
    return Tensor(out_data, requires_grad=False)


# ---- nabla-nonlinear-losses ----


class TanhBackward(Node):
    """Backward node for ``tanh(x)``: ``g * (1 - y ** 2)``."""

    def __init__(self, x):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )

    def apply(self, grad):
        (out,) = self.saved_tensors
        return (grad * (1.0 - out * out),)


class SigmoidBackward(Node):
    """Backward node for ``sigmoid(x)``: ``g * y * (1 - y)``."""

    def __init__(self, x):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )

    def apply(self, grad):
        (out,) = self.saved_tensors
        return (grad * out * (1.0 - out),)


class LogSumExpBackward(Node):
    """Backward node for ``logsumexp(x, dim, keepdim)``."""

    def __init__(self, x, dims, keepdim):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.input_shape = x.shape
        self.dims = dims
        self.keepdim = keepdim

    def apply(self, grad):
        x, out = self.saved_tensors
        g_exp = _expand_reduced_grad(grad, self.input_shape, self.dims, self.keepdim)
        out_exp = _expand_reduced_grad(out, self.input_shape, self.dims, self.keepdim)
        return (g_exp * (x - out_exp).exp(),)


class LogSoftmaxBackward(Node):
    """Backward node for ``log_softmax(x, dim)``: ``g - exp(y) * sum(g, dim, keepdim=True)``."""

    def __init__(self, x, dim):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.dim = dim

    def apply(self, grad):
        (out,) = self.saved_tensors
        return (grad - out.exp() * grad.sum(dim=self.dim, keepdim=True),)


class CrossEntropyBackward(Node):
    """Backward node for ``cross_entropy(logits, targets)``."""

    def __init__(self, logits, targets_data):
        super().__init__(
            next_edges=(_make_edge(logits),),
            input_metadata=(InputMetadata(logits.shape, logits.dtype, logits.device),),
        )
        self.targets_data = targets_data
        self.save_for_backward(logits)

    def apply(self, grad):
        (logits,) = self.saved_tensors
        vocab = logits.shape[-1]
        flat_logits = logits.reshape(-1, vocab)
        flat_targets = self.targets_data.reshape(-1)
        n = flat_targets.numel()
        probs = log_softmax(flat_logits, dim=-1).exp()
        one_hot_dd = dd.zeros((n, vocab), dtype=logits.dtype, device=logits.device)
        one_hot_dd.scatter_(1, flat_targets.unsqueeze(1), 1.0)
        one_hot = Tensor(one_hot_dd, requires_grad=False)
        g_flat = (probs - one_hot) * (grad / n)
        return (g_flat.reshape(logits.shape),)


def tanh(x):
    """Elementwise hyperbolic tangent."""
    out_data = x.data.tanh()
    if _grad_enabled and x.requires_grad:
        node = TanhBackward(x)
        out = Tensor(out_data, requires_grad=True, grad_fn=node)
        node.save_for_backward(out)
        return out
    return Tensor(out_data, requires_grad=False)


def sigmoid(x):
    """Numerically stable elementwise logistic sigmoid ``1 / (1 + exp(-x))``."""
    z = (-x.data.abs()).exp()
    out_data = dd.where(x.data >= 0.0, 1.0 / (1.0 + z), z / (1.0 + z))
    if _grad_enabled and x.requires_grad:
        node = SigmoidBackward(x)
        out = Tensor(out_data, requires_grad=True, grad_fn=node)
        node.save_for_backward(out)
        return out
    return Tensor(out_data, requires_grad=False)


def logsumexp(x, dim, keepdim=False):
    """Numerically stable ``log(sum(exp(x)))`` over ``dim``."""
    out_data = x.data.logsumexp(dim=dim, keepdim=keepdim)
    if _grad_enabled and x.requires_grad:
        dims = _normalize_reduce_dims(dim, x.ndim)
        node = LogSumExpBackward(x, dims, keepdim)
        out = Tensor(out_data, requires_grad=True, grad_fn=node)
        node.save_for_backward(x, out)
        return out
    return Tensor(out_data, requires_grad=False)


def log_softmax(x, dim=-1):
    """Numerically stable ``x - logsumexp(x, dim, keepdim=True)``."""
    norm_dim = _normalize_reduce_dims(dim, x.ndim)[0] if x.ndim else 0
    out_data = x.data - x.data.logsumexp(dim=norm_dim, keepdim=True)
    if _grad_enabled and x.requires_grad:
        node = LogSoftmaxBackward(x, norm_dim)
        out = Tensor(out_data, requires_grad=True, grad_fn=node)
        node.save_for_backward(out)
        return out
    return Tensor(out_data, requires_grad=False)


def cross_entropy(logits, targets):
    """Mean cross-entropy loss from unnormalized ``logits`` ``(*leading, V)`` and int64 ``targets`` ``(*leading)``."""
    if logits.ndim < 1 or logits.shape[-1] == 0:
        raise ValueError(f"logits must have ndim >= 1 and non-empty last axis, got {logits.shape}")
    targets_data = targets.data if isinstance(targets, Tensor) else targets
    if targets_data.dtype is not dd.int64:
        raise ValueError(f"targets must have dtype int64, got {targets_data.dtype}")
    if targets_data.shape != logits.shape[:-1] or targets_data.numel() == 0:
        raise ValueError(
            f"expected non-empty targets of shape {logits.shape[:-1]}, got {targets_data.shape}"
        )
    vocab = logits.shape[-1]
    flat_logits = logits.data.reshape(-1, vocab)
    flat_targets = targets_data.reshape(-1)
    log_probs = flat_logits - flat_logits.logsumexp(dim=1, keepdim=True)
    picked = log_probs.gather(1, flat_targets.unsqueeze(1))
    loss_data = -picked.mean()
    if _grad_enabled and logits.requires_grad:
        return Tensor(
            loss_data, requires_grad=True, grad_fn=CrossEntropyBackward(logits, targets_data)
        )
    return Tensor(loss_data, requires_grad=False)


# ---- nabla-nonlinear-losses (given) ----


def softmax(x, dim=-1):
    return log_softmax(x, dim=dim).exp()


# ---- nabla-custom-function ----


class FunctionContext:
    """Context object passed to ``Function.forward`` and ``Function.backward``."""

    def __init__(self, node):
        self._node = node

    def save_for_backward(self, *tensors):
        """Save tensors on the backing backward node (with version tracking)."""
        self._node.save_for_backward(*tensors)

    @property
    def saved_tensors(self):
        """Return the tuple of tensors saved during ``forward``."""
        return self._node.saved_tensors


class CustomFunctionNode(Node):
    """Graph ``Node`` wrapping a user-defined ``Function`` subclass."""

    def __init__(self, fn_cls, ctx, args, num_outputs):
        next_edges = tuple(_make_edge(a) if isinstance(a, Tensor) else Edge(None, 0) for a in args)
        input_metadata = tuple(
            InputMetadata(a.shape, a.dtype, a.device) if isinstance(a, Tensor) else None
            for a in args
        )
        super().__init__(
            next_edges=next_edges,
            input_metadata=(),
            num_inputs=num_outputs,
        )
        self._fn_cls = fn_cls
        self._ctx = ctx
        self._full_metadata = input_metadata

    def apply(self, *grad_outputs):
        grads = self._fn_cls.backward(self._ctx, *grad_outputs)
        if not isinstance(grads, tuple):
            grads = (grads,)
        if len(grads) != len(self.next_edges):
            raise RuntimeError(
                f"{self._fn_cls.__name__}.backward returned {len(grads)} gradients, "
                f"expected {len(self.next_edges)}"
            )
        out = []
        for g, meta in zip(grads, self._full_metadata):
            if g is not None and meta is not None and g.shape != meta.shape:
                g = sum_to_size(g, meta.shape)
            out.append(g)
        return tuple(out)


class Function:
    """Public base class for user-defined differentiable operations.

    Subclasses implement ``@staticmethod def forward(ctx, *args)`` and
    ``@staticmethod def backward(ctx, *grad_outputs)``, and callers invoke
    ``MyFunction.apply(*args)``.
    """

    @staticmethod
    def forward(ctx, *args):
        raise NotImplementedError

    @staticmethod
    def backward(ctx, *grad_outputs):
        raise NotImplementedError

    @classmethod
    def apply(cls, *args):
        """Run ``cls.forward`` with recording disabled and attach a ``CustomFunctionNode`` if needed."""
        global _grad_enabled
        need_grad = _grad_enabled and any(isinstance(a, Tensor) and a.requires_grad for a in args)
        node = CustomFunctionNode(cls, None, args, num_outputs=1)
        ctx = FunctionContext(node)
        node._ctx = ctx
        prev = _grad_enabled
        _grad_enabled = False
        try:
            raw_out = cls.forward(ctx, *args)
        finally:
            _grad_enabled = prev
        multi = isinstance(raw_out, tuple)
        outputs = raw_out if multi else (raw_out,)
        node.num_inputs = len(outputs)
        wrapped = []
        for idx, item in enumerate(outputs):
            if isinstance(item, Tensor):
                if need_grad and item.dtype.is_floating_point:
                    wrapped.append(Tensor(item.data, requires_grad=True, grad_fn=node, output_nr=idx))
                else:
                    wrapped.append(Tensor(item.data, requires_grad=False))
            else:
                wrapped.append(item)
        return tuple(wrapped) if multi else wrapped[0]


# ---- nabla-rnn-backward (given) ----


def init_rnn_params(vocab_size, embed_dim, hidden_dim, rng, dtype=dd.float64, device=None):
    """Initialize RNN language-model parameters matching ``backprop-by-hand`` using ``rng``."""

    def _mat(shape, scale):
        vals = [rng.gauss(0.0, scale) for _ in range(math.prod(shape))]
        return Tensor(
            dd.tensor(vals, dtype=dtype, device=device).reshape(shape),
            requires_grad=True,
        )

    return {
        "E": _mat((vocab_size, embed_dim), 1.0 / math.sqrt(embed_dim)),
        "W": _mat((embed_dim, hidden_dim), 1.0 / math.sqrt(embed_dim)),
        "U": _mat((hidden_dim, hidden_dim), 1.0 / math.sqrt(hidden_dim)),
        "b": zeros(hidden_dim, dtype=dtype, device=device, requires_grad=True),
        "V": _mat((hidden_dim, vocab_size), 1.0 / math.sqrt(hidden_dim)),
        "c": zeros(vocab_size, dtype=dtype, device=device, requires_grad=True),
    }


# ---- nabla-rnn-backward ----


def rnn_forward(tokens, h0, params):
    """Forward-only tanh RNN language model matching ``backprop-by-hand``.

    ``tokens`` is an int64 ``Tensor`` or ``dd.Tensor`` of shape ``(B, T)``, ``h0`` is
    ``(B, H)``, and ``params`` maps ``"E"``, ``"W"``, ``"U"``, ``"b"``, ``"V"``, ``"c"``
    to ``Tensor`` parameters. Returns ``(logits, h_last)`` of shapes ``(B, T, vocab)``
    and ``(B, H)``.
    """
    tokens_dd = tokens.data if isinstance(tokens, Tensor) else tokens
    E, W, U, b, V, c = (params[k] for k in ("E", "W", "U", "b", "V", "c"))
    h = h0
    steps = []
    for step in range(tokens_dd.shape[1]):
        x = E[tokens_dd[:, step]]
        h = (x @ W + h @ U + b).tanh()
        steps.append(h @ V + c)
    return stack(steps, dim=1), h


def rnn_loss(tokens, targets, h0, params):
    """Mean cross-entropy loss and final hidden state ``(loss, h_last)`` of the RNN."""
    logits, h_last = rnn_forward(tokens, h0, params)
    return cross_entropy(logits, targets), h_last


def train_rnn_sgd(params, tokens, targets, *, steps, lr=0.1):
    """Train ``params`` for ``steps`` gradient-descent iterations using ``nabla`` autograd.

    Returns a list of ``steps`` pre-update float losses. Modifies ``params`` in place
    (without building a graph across updates) and zeroes ``.grad`` each step.
    """
    if steps < 0:
        raise ValueError(f"steps must be non-negative, got {steps}")
    tokens_dd = tokens.data if isinstance(tokens, Tensor) else tokens
    B = tokens_dd.shape[0]
    H = params["U"].shape[0]
    dtype = params["U"].dtype
    device = params["U"].device
    losses = []
    for _ in range(steps):
        for p in params.values():
            p.grad = None
        h0 = zeros((B, H), dtype=dtype, device=device)
        loss, _ = rnn_loss(tokens_dd, targets, h0, params)
        losses.append(loss.item())
        loss.backward()
        for p in params.values():
            p.data.sub_(p.grad.data * lr)
    return losses


# ---- nabla-no-grad-detach ----


def is_grad_enabled():
    """Return ``True`` if autograd graph recording is currently enabled."""
    return _grad_enabled


@contextlib.contextmanager
def set_grad_enabled(mode):
    """Context manager setting gradient recording to ``bool(mode)``."""
    global _grad_enabled
    prev = _grad_enabled
    _grad_enabled = bool(mode)
    try:
        yield
    finally:
        _grad_enabled = prev


def no_grad():
    """Context manager that disables gradient recording."""
    return set_grad_enabled(False)


def enable_grad():
    """Context manager that enables gradient recording (e.g. inside ``no_grad()``)."""
    return set_grad_enabled(True)


# ---- nabla-version-counters ----


def _check_inplace(t):
    """Refuse in-place writes on a leaf tensor that requires grad while grad mode is on."""
    if _grad_enabled and t.is_leaf and t.requires_grad:
        raise RuntimeError(
            "a leaf Variable that requires grad is being used in an in-place operation."
        )


class FillBackward(Node):
    """Backward node for in-place ``fill_`` / ``zero_`` on a non-leaf tensor (blocks gradient)."""

    def __init__(self, x):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )

    def apply(self, grad):
        return (zeros_like(grad),)


class CopyBackward(Node):
    """Backward node for in-place ``copy_(src)`` on a non-leaf tensor (routes grad to ``src``)."""

    def __init__(self, dst, src):
        super().__init__(
            next_edges=(_make_edge(dst), _make_edge(src)),
            input_metadata=(
                InputMetadata(dst.shape, dst.dtype, dst.device),
                InputMetadata(src.shape, src.dtype, src.device),
            ),
        )

    def apply(self, grad):
        return (
            zeros_like(grad) if self.next_edges[0].function is not None else None,
            grad if self.next_edges[1].function is not None else None,
        )


# ---- nabla-grad-function ----


def grad(
    outputs,
    inputs,
    grad_outputs=None,
    retain_graph=None,
    create_graph=False,
    allow_unused=False,
):
    """Compute and return the sum of gradients of ``outputs`` with respect to ``inputs``.

    Does not populate ``.grad`` on any tensor. Prunes the backward graph to nodes that
    can reach ``inputs``. ``outputs`` and ``inputs`` may each be a single ``Tensor`` or
    a sequence of ``Tensor``s; always returns a tuple matching ``inputs``. Raises
    ``RuntimeError`` if an output does not require grad, an input does not require grad,
    a non-scalar output lacks ``grad_outputs``, or an input is unused with
    ``allow_unused=False``.
    """
    out_tuple = (outputs,) if isinstance(outputs, Tensor) else tuple(outputs)
    in_tuple = (inputs,) if isinstance(inputs, Tensor) else tuple(inputs)
    for i, out in enumerate(out_tuple):
        if not isinstance(out, Tensor) or not out.requires_grad:
            raise RuntimeError(
                f"element {i} of tensors does not require grad and does not have a grad_fn"
            )
    for inp in in_tuple:
        if not isinstance(inp, Tensor) or not inp.requires_grad:
            raise RuntimeError("One of the differentiated Tensors does not require grad")
    if grad_outputs is None:
        seed_list = []
        for out in out_tuple:
            if out.numel() != 1:
                raise RuntimeError("grad can be implicitly created only for scalar outputs")
            seed_list.append(ones_like(out))
    else:
        g_tuple = (grad_outputs,) if isinstance(grad_outputs, Tensor) else tuple(grad_outputs)
        if len(g_tuple) != len(out_tuple):
            raise RuntimeError(
                f"got {len(g_tuple)} grad_outputs for {len(out_tuple)} outputs"
            )
        seed_list = []
        for out, g in zip(out_tuple, g_tuple):
            if g is None:
                if out.numel() != 1:
                    raise RuntimeError("grad can be implicitly created only for scalar outputs")
                seed_list.append(ones_like(out))
            else:
                if g.shape != out.shape:
                    raise RuntimeError(
                        f"Mismatch in shape: grad_output has a shape of {list(g.shape)} "
                        f"and output has a shape of {list(out.shape)}."
                    )
                seed_list.append(g)
    if retain_graph is None:
        retain_graph = bool(create_graph)
    captured = Engine.backward(
        out_tuple,
        seed_list,
        retain_graph=retain_graph,
        create_graph=create_graph,
        inputs=in_tuple,
        accumulate_grad=False,
    )
    results = []
    for idx in range(len(in_tuple)):
        if idx in captured:
            results.append(captured[idx])
        elif allow_unused:
            results.append(None)
        else:
            raise RuntimeError(
                f"One of the differentiated Tensors (index {idx}) appears to not have been "
                "used in the graph. Set allow_unused=True if this is the desired behavior."
            )
    return tuple(results)


# ---- nabla-create-graph ----


def hvp(func, x, v):
    """Exact Hessian-vector product ``H(x) @ v`` of scalar ``func(x)`` via double backward.

    ``x`` and ``v`` are floating-point ``Tensor``s of the same shape. Returns a tuple
    ``(grad_x, hvp_x)`` where ``grad_x`` is ``nabla f(x)`` and ``hvp_x`` is
    ``nabla^2 f(x) @ v``.
    """
    if x.shape != v.shape:
        raise RuntimeError(f"x and v must have the same shape, got {x.shape} and {v.shape}")
    x_var = Tensor(x.data.clone(), requires_grad=True)
    v_const = Tensor(v.data.clone(), requires_grad=False)
    y = func(x_var)
    (g,) = grad(y, x_var, create_graph=True)
    if not g.requires_grad:
        return g.detach(), zeros_like(x_var)
    (hv,) = grad((g * v_const).sum(), x_var, allow_unused=True)
    return g.detach(), zeros_like(x_var) if hv is None else hv.detach()


def gradgradcheck(func, inputs, eps=1e-6, atol=1e-5, rtol=1e-3, raise_exception=True):
    """Check second-order derivatives of scalar ``func(*inputs)`` against finite differences.

    Applies ``gradcheck`` to the first-order gradient function produced with
    ``create_graph=True``. Returns ``True`` on pass or raises ``AssertionError`` when
    ``raise_exception=True``.
    """
    in_tuple = (inputs,) if isinstance(inputs, Tensor) else tuple(inputs)
    n_diff = sum(1 for a in in_tuple if isinstance(a, Tensor) and a.requires_grad)
    if n_diff == 0:
        return True

    def grad_sum(*args):
        target_args = list(args)
        diff_inputs = [a for a in target_args if isinstance(a, Tensor) and a.requires_grad]
        if len(diff_inputs) != n_diff:
            # During probe or numerical_grad, one or more inputs have requires_grad=False; temporarily enable on copies.
            copies = [
                Tensor(a.data.clone(), requires_grad=orig.requires_grad)
                if isinstance(a, Tensor)
                else a
                for a, orig in zip(args, in_tuple)
            ]
            req = [c for c in copies if isinstance(c, Tensor) and c.requires_grad]
            y = func(*copies)
            gs = grad(y, req, create_graph=False)
            return gs if len(gs) > 1 else gs[0]
        y = func(*target_args)
        gs = grad(y, diff_inputs, create_graph=True)
        return gs if len(gs) > 1 else gs[0]

    return gradcheck(
        grad_sum,
        in_tuple,
        eps=eps,
        atol=atol,
        rtol=rtol,
        raise_exception=raise_exception,
    )


# ---- nabla-forward-mode ----


class DualTensor:
    """Dual tensor carrying ``(primal, tangent)`` for forward-mode automatic differentiation.

    Both ``primal`` and ``tangent`` are ``nabla.Tensor`` objects of the same shape, so
    composing ``DualTensor`` with reverse-mode ``nabla.grad`` yields forward-over-reverse
    second derivatives automatically.
    """

    def __init__(self, primal, tangent):
        if not isinstance(primal, Tensor) or not isinstance(tangent, Tensor):
            raise TypeError("DualTensor primal and tangent must be nabla.Tensor instances")
        if primal.shape != tangent.shape:
            raise RuntimeError(
                f"primal shape {list(primal.shape)} must match tangent shape {list(tangent.shape)}"
            )
        self.primal = primal
        self.tangent = tangent

    def _lift(self, other):
        if isinstance(other, DualTensor):
            return other
        t = _ensure_tensor(other, self.primal)
        return DualTensor(t, zeros_like(t))

    def __add__(self, other):
        o = self._lift(other)
        return DualTensor(self.primal + o.primal, self.tangent + o.tangent)

    def __sub__(self, other):
        o = self._lift(other)
        return DualTensor(self.primal - o.primal, self.tangent - o.tangent)

    def __neg__(self):
        return DualTensor(-self.primal, -self.tangent)

    def __mul__(self, other):
        o = self._lift(other)
        return DualTensor(
            self.primal * o.primal,
            self.tangent * o.primal + self.primal * o.tangent,
        )

    def __truediv__(self, other):
        o = self._lift(other)
        q = self.primal / o.primal
        return DualTensor(q, (self.tangent - q * o.tangent) / o.primal)

    def __pow__(self, exponent):
        if isinstance(exponent, DualTensor):
            p = self.primal ** exponent.primal
            t = (
                exponent.primal * (self.primal ** (exponent.primal - 1.0)) * self.tangent
                + p * self.primal.log() * exponent.tangent
            )
            return DualTensor(p, t)
        if isinstance(exponent, Tensor):
            zero_mask = exponent == 0.0
            safe_exp = where(zero_mask, ones_like(exponent), exponent - 1.0)
            factor = where(zero_mask, zeros_like(exponent), exponent * (self.primal ** safe_exp))
            return DualTensor(self.primal ** exponent, factor * self.tangent)
        if exponent == 0:
            return DualTensor(self.primal ** 0, zeros_like(self.tangent))
        if exponent == 1:
            return DualTensor(self.primal ** 1, self.tangent)
        return DualTensor(
            self.primal ** exponent,
            exponent * (self.primal ** (exponent - 1)) * self.tangent,
        )

    def __matmul__(self, other):
        o = self._lift(other)
        return DualTensor(
            self.primal @ o.primal,
            self.tangent @ o.primal + self.primal @ o.tangent,
        )

    def exp(self):
        p = self.primal.exp()
        return DualTensor(p, p * self.tangent)

    def log(self):
        return DualTensor(self.primal.log(), self.tangent / self.primal)

    def sqrt(self):
        p = self.primal.sqrt()
        return DualTensor(p, self.tangent / (2.0 * p))

    def tanh(self):
        p = self.primal.tanh()
        return DualTensor(p, (1.0 - p * p) * self.tangent)

    def sigmoid(self):
        p = self.primal.sigmoid()
        return DualTensor(p, p * (1.0 - p) * self.tangent)

    def relu(self):
        mask = Tensor((self.primal.data > 0).to(self.primal.dtype), requires_grad=False)
        return DualTensor(self.primal.relu(), self.tangent * mask)

    def sum(self, dim=None, keepdim=False):
        return DualTensor(
            self.primal.sum(dim=dim, keepdim=keepdim),
            self.tangent.sum(dim=dim, keepdim=keepdim),
        )

    def mean(self, dim=None, keepdim=False):
        return DualTensor(
            self.primal.mean(dim=dim, keepdim=keepdim),
            self.tangent.mean(dim=dim, keepdim=keepdim),
        )

    def reshape(self, *shape):
        return DualTensor(self.primal.reshape(*shape), self.tangent.reshape(*shape))

    def transpose(self, dim0, dim1):
        return DualTensor(self.primal.transpose(dim0, dim1), self.tangent.transpose(dim0, dim1))

    # ---- nabla-forward-mode (given) ----

    @property
    def shape(self):
        return self.primal.shape

    def __radd__(self, other):
        return self._lift(other) + self

    def __rsub__(self, other):
        return self._lift(other) - self

    def __rmul__(self, other):
        return self._lift(other) * self

    def __rtruediv__(self, other):
        return self._lift(other) / self

    def __rpow__(self, base):
        return self._lift(base) ** self


def jvp(func, primals, tangents):
    """Compute ``(f(primals), J_f(primals) @ tangents)`` in a single forward pass.

    ``primals`` and ``tangents`` may each be a single ``Tensor`` or matching tuples of
    ``Tensor``s. Returns ``(primal_out, tangent_out)``.
    """
    single = isinstance(primals, Tensor)
    p_tuple = (primals,) if single else tuple(primals)
    t_tuple = (tangents,) if isinstance(tangents, Tensor) else tuple(tangents)
    if len(p_tuple) != len(t_tuple):
        raise ValueError(f"got {len(p_tuple)} primals and {len(t_tuple)} tangents")
    duals = tuple(DualTensor(p, t) for p, t in zip(p_tuple, t_tuple))
    out = func(duals[0]) if single else func(*duals)
    if isinstance(out, DualTensor):
        return out.primal, out.tangent
    if isinstance(out, tuple):
        return tuple(o.primal for o in out), tuple(o.tangent for o in out)
    raise TypeError(f"jvp expected func to return DualTensor or tuple, got {type(out).__name__}")


# ---- nabla-modules ----


class Parameter(Tensor):
    """A leaf ``Tensor`` marked as a learnable parameter (``requires_grad=True`` by default)."""

    def __init__(self, data, requires_grad=True):
        raw = data.data if isinstance(data, Tensor) else data
        super().__init__(raw, requires_grad=requires_grad)


class Module:
    """Base class for neural network modules owning parameters and submodules."""

    def __init__(self):
        object.__setattr__(self, "_parameters", {})
        object.__setattr__(self, "_modules", {})

    def __setattr__(self, name, value):
        params = self.__dict__.get("_parameters")
        mods = self.__dict__.get("_modules")
        if isinstance(value, Parameter):
            if params is None:
                raise AttributeError("cannot assign parameters before Module.__init__() call")
            params[name] = value
            mods.pop(name, None)
        elif isinstance(value, Module):
            if mods is None:
                raise AttributeError("cannot assign module before Module.__init__() call")
            mods[name] = value
            params.pop(name, None)
        else:
            if params is not None and name in params:
                if value is not None:
                    raise TypeError(
                        f"cannot assign '{type(value).__name__}' as parameter '{name}' "
                        "(Parameter or None expected)"
                    )
                params[name] = None
            if mods is not None and name in mods:
                if value is not None:
                    raise TypeError(
                        f"cannot assign '{type(value).__name__}' as child module '{name}' "
                        "(Module or None expected)"
                    )
                mods[name] = None
        super().__setattr__(name, value)

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def named_parameters(self, prefix="", _seen=None):
        """Yield ``(name, parameter)`` pairs recursively without duplicates."""
        if _seen is None:
            _seen = set()
        for name, param in self._parameters.items():
            if param is not None and param not in _seen:
                _seen.add(param)
                yield (f"{prefix}{name}" if prefix else name), param
        for name, mod in self._modules.items():
            if mod is not None:
                sub = f"{prefix}{name}." if prefix else f"{name}."
                yield from mod.named_parameters(prefix=sub, _seen=_seen)

    def parameters(self):
        """Return a list of all unique ``Parameter``s owned by this module tree."""
        return [p for _, p in self.named_parameters()]

    def zero_grad(self):
        """Reset ``.grad = None`` on every parameter in this module tree."""
        for p in self.parameters():
            p.grad = None

    def to(self, target):
        """Cast or move every parameter in place to ``target`` (a ``DType`` or device) and return ``self``."""
        for p in self.parameters():
            p.data = p.data.to(target)
            if p.grad is not None:
                p.grad = Tensor(p.grad.data.to(target), requires_grad=False)
        return self


class Linear(Module):
    """Affine transformation ``y = x @ weight.T + bias`` matching ``nn.Linear``."""

    def __init__(
        self,
        in_features,
        out_features,
        bias=True,
        *,
        generator=None,
        dtype=dd.float64,
        device=None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        rng = generator if generator is not None else random.Random(0)
        bound = 1.0 / math.sqrt(in_features)
        w_vals = [rng.uniform(-bound, bound) for _ in range(out_features * in_features)]
        self.weight = Parameter(
            dd.tensor(w_vals, dtype=dtype, device=device).reshape(out_features, in_features)
        )
        if bias:
            b_vals = [rng.uniform(-bound, bound) for _ in range(out_features)]
            self.bias = Parameter(dd.tensor(b_vals, dtype=dtype, device=device))
        else:
            self.bias = None

    def forward(self, x):
        out = x @ self.weight.mT
        if self.bias is not None:
            out = out + self.bias
        return out


class Embedding(Module):
    """Lookup table of shape ``(num_embeddings, embedding_dim)`` matching ``nn.Embedding``."""

    def __init__(
        self,
        num_embeddings,
        embedding_dim,
        *,
        generator=None,
        dtype=dd.float64,
        device=None,
    ):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        rng = generator if generator is not None else random.Random(0)
        vals = [rng.gauss(0.0, 1.0) for _ in range(num_embeddings * embedding_dim)]
        self.weight = Parameter(
            dd.tensor(vals, dtype=dtype, device=device).reshape(num_embeddings, embedding_dim)
        )

    def forward(self, indices):
        return self.weight[indices]


# ---- nabla-optimizers ----


class Optimizer:
    """Base class for parameter optimizers."""

    def __init__(self, params):
        self.params = list(params)

    def zero_grad(self):
        """Set ``p.grad = None`` for every tracked parameter."""
        for p in self.params:
            p.grad = None

    def step(self):
        raise NotImplementedError


class SGD(Optimizer):
    """Stochastic gradient descent with optional momentum and weight decay."""

    def __init__(self, params, lr=1e-2, momentum=0.0, weight_decay=0.0):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if momentum < 0.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        super().__init__(params)
        self.lr = float(lr)
        self.momentum = float(momentum)
        self.weight_decay = float(weight_decay)
        self.buffers = {}

    def step(self):
        """Apply one SGD update in place under ``no_grad()``."""
        with no_grad():
            for p in self.params:
                if p.grad is None:
                    continue
                d_p = p.grad.data
                if self.weight_decay != 0.0:
                    d_p = d_p + p.data * self.weight_decay
                if self.momentum != 0.0:
                    buf = self.buffers.get(p)
                    if buf is None:
                        buf = d_p.clone()
                        self.buffers[p] = buf
                    else:
                        buf.mul_(self.momentum).add_(d_p)
                    d_p = buf
                p.data.sub_(d_p * self.lr)


class Adam(Optimizer):
    """Bias-corrected Adam optimizer with optional weight decay."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        beta1, beta2 = float(betas[0]), float(betas[1])
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not (0.0 <= beta1 < 1.0 and 0.0 <= beta2 < 1.0):
            raise ValueError(f"Invalid betas: {betas}")
        if eps <= 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        super().__init__(params)
        self.lr = float(lr)
        self.betas = (beta1, beta2)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.state = {}

    def step(self):
        """Apply one Adam update in place under ``no_grad()``."""
        beta1, beta2 = self.betas
        with no_grad():
            for p in self.params:
                if p.grad is None:
                    continue
                g = p.grad.data
                if self.weight_decay != 0.0:
                    g = g + p.data * self.weight_decay
                st = self.state.get(p)
                if st is None:
                    st = {
                        "step": 0,
                        "m": dd.zeros(p.shape, dtype=p.dtype, device=p.device),
                        "v": dd.zeros(p.shape, dtype=p.dtype, device=p.device),
                    }
                    self.state[p] = st
                st["step"] += 1
                t = st["step"]
                st["m"].mul_(beta1).add_(g * (1.0 - beta1))
                st["v"].mul_(beta2).add_((g * g) * (1.0 - beta2))
                bc1 = 1.0 - beta1**t
                bc2 = 1.0 - beta2**t
                step_size = self.lr / bc1
                denom = (st["v"] / bc2).sqrt() + self.eps
                p.data.sub_((st["m"] / denom) * step_size)


# ---- nabla-training-loop ----


def clip_grad_norm_(parameters, max_norm, eps=1e-6):
    """Clip gradients of ``parameters`` in place by their global L2 norm.

    Computes ``total_norm = sqrt(sum_p ||p.grad||_2^2)``, scales every gradient by
    ``min(max_norm / (total_norm + eps), 1.0)`` in place, and returns ``total_norm``
    as a Python ``float``. Raises ``ValueError`` if ``max_norm < 0`` or ``eps <= 0``.
    """
    max_norm = float(max_norm)
    if max_norm < 0.0:
        raise ValueError(f"max_norm must be non-negative, got {max_norm}")
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}")
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return 0.0
    total_sq = 0.0
    for g in grads:
        total_sq += (g.data * g.data).sum().item()
    total_norm = math.sqrt(total_sq)
    clip_coef = max_norm / (total_norm + eps)
    if clip_coef < 1.0:
        for g in grads:
            g.data.mul_(clip_coef)
    return total_norm


class RNNLanguageModel(Module):
    """Tanh RNN language model built from ``Embedding`` and ``Linear`` modules."""

    def __init__(
        self,
        vocab_size,
        embed_dim,
        hidden_dim,
        *,
        generator=None,
        dtype=dd.float64,
        device=None,
    ):
        super().__init__()
        rng = generator if generator is not None else random.Random(0)
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.embed = Embedding(vocab_size, embed_dim, generator=rng, dtype=dtype, device=device)
        self.i2h = Linear(embed_dim, hidden_dim, bias=True, generator=rng, dtype=dtype, device=device)
        self.h2h = Linear(
            hidden_dim, hidden_dim, bias=False, generator=rng, dtype=dtype, device=device
        )
        self.head = Linear(
            hidden_dim, vocab_size, bias=True, generator=rng, dtype=dtype, device=device
        )

    def forward(self, tokens, h0):
        """Run the RNN over ``tokens`` ``(B, T)`` from ``h0`` ``(B, H)``; return ``(logits, h_last)``."""
        tokens_dd = tokens.data if isinstance(tokens, Tensor) else tokens
        h = h0
        outputs = []
        for step in range(tokens_dd.shape[1]):
            x = self.embed(tokens_dd[:, step])
            h = (self.i2h(x) + self.h2h(h)).tanh()
            outputs.append(self.head(h))
        return stack(outputs, dim=1), h


def train_truncated_bptt(
    model,
    chunks,
    optimizer,
    *,
    max_grad_norm=5.0,
    dtype=dd.float64,
    device=None,
):
    """Train ``model`` over ``chunks`` of ``(tokens, targets)`` with truncated BPTT.

    Carries the hidden state from one chunk to the next via ``h.detach()`` so forward
    context persists while backward graphs are truncated to one chunk. Applies
    ``clip_grad_norm_`` when ``max_grad_norm is not None`` and updates with
    ``optimizer.step()``. Returns ``(losses, h_last)``.
    """
    losses = []
    h = None
    for tokens, targets in chunks:
        tokens_dd = tokens.data if isinstance(tokens, Tensor) else tokens
        B = tokens_dd.shape[0]
        if h is None:
            h = zeros((B, model.hidden_dim), dtype=dtype, device=device)
        else:
            h = h.detach()
        optimizer.zero_grad()
        logits, h = model(tokens_dd, h)
        loss = cross_entropy(logits, targets)
        losses.append(loss.item())
        loss.backward()
        if max_grad_norm is not None:
            clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
    return losses, h.detach() if h is not None else None


# ---- nabla-gated-cells ----


class GRUCell(Module):
    """Single-step GRU cell with ``[r, z, n]`` gate order."""

    def __init__(
        self,
        input_size,
        hidden_size,
        bias=True,
        *,
        generator=None,
        dtype=dd.float64,
        device=None,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        rng = generator if generator is not None else random.Random(0)
        bound = 1.0 / math.sqrt(hidden_size)
        self.weight_ih = Parameter(
            dd.tensor(
                [rng.uniform(-bound, bound) for _ in range(3 * hidden_size * input_size)],
                dtype=dtype,
                device=device,
            ).reshape(3 * hidden_size, input_size)
        )
        self.weight_hh = Parameter(
            dd.tensor(
                [rng.uniform(-bound, bound) for _ in range(3 * hidden_size * hidden_size)],
                dtype=dtype,
                device=device,
            ).reshape(3 * hidden_size, hidden_size)
        )
        if bias:
            self.bias_ih = Parameter(
                dd.tensor(
                    [rng.uniform(-bound, bound) for _ in range(3 * hidden_size)],
                    dtype=dtype,
                    device=device,
                )
            )
            self.bias_hh = Parameter(
                dd.tensor(
                    [rng.uniform(-bound, bound) for _ in range(3 * hidden_size)],
                    dtype=dtype,
                    device=device,
                )
            )
        else:
            self.bias_ih = None
            self.bias_hh = None

    def forward(self, x, hx=None):
        """Compute ``h_next`` of shape ``(B, H)`` from ``x`` ``(B, D)`` and optional ``hx`` ``(B, H)``."""
        if hx is None:
            hx = zeros((x.shape[0], self.hidden_size), dtype=x.dtype, device=x.device)
        gi = x @ self.weight_ih.mT
        gh = hx @ self.weight_hh.mT
        if self.bias_ih is not None:
            gi = gi + self.bias_ih
        if self.bias_hh is not None:
            gh = gh + self.bias_hh
        i_r, i_z, i_n = gi.chunk(3, dim=1)
        h_r, h_z, h_n = gh.chunk(3, dim=1)
        r = (i_r + h_r).sigmoid()
        z = (i_z + h_z).sigmoid()
        n = (i_n + r * h_n).tanh()
        return (1.0 - z) * n + z * hx


class LSTMCell(Module):
    """Single-step LSTM cell with ``[i, f, g, o]`` gate order."""

    def __init__(
        self,
        input_size,
        hidden_size,
        bias=True,
        *,
        generator=None,
        dtype=dd.float64,
        device=None,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        rng = generator if generator is not None else random.Random(0)
        bound = 1.0 / math.sqrt(hidden_size)
        self.weight_ih = Parameter(
            dd.tensor(
                [rng.uniform(-bound, bound) for _ in range(4 * hidden_size * input_size)],
                dtype=dtype,
                device=device,
            ).reshape(4 * hidden_size, input_size)
        )
        self.weight_hh = Parameter(
            dd.tensor(
                [rng.uniform(-bound, bound) for _ in range(4 * hidden_size * hidden_size)],
                dtype=dtype,
                device=device,
            ).reshape(4 * hidden_size, hidden_size)
        )
        if bias:
            self.bias_ih = Parameter(
                dd.tensor(
                    [rng.uniform(-bound, bound) for _ in range(4 * hidden_size)],
                    dtype=dtype,
                    device=device,
                )
            )
            self.bias_hh = Parameter(
                dd.tensor(
                    [rng.uniform(-bound, bound) for _ in range(4 * hidden_size)],
                    dtype=dtype,
                    device=device,
                )
            )
        else:
            self.bias_ih = None
            self.bias_hh = None

    def forward(self, x, hx=None):
        """Compute ``(h_next, c_next)`` of shapes ``(B, H)`` from ``x`` ``(B, D)`` and optional ``(h, c)``."""
        if hx is None:
            h = zeros((x.shape[0], self.hidden_size), dtype=x.dtype, device=x.device)
            c = zeros((x.shape[0], self.hidden_size), dtype=x.dtype, device=x.device)
        else:
            h, c = hx
        gates = x @ self.weight_ih.mT + h @ self.weight_hh.mT
        if self.bias_ih is not None:
            gates = gates + self.bias_ih
        if self.bias_hh is not None:
            gates = gates + self.bias_hh
        a_i, a_f, a_g, a_o = gates.chunk(4, dim=1)
        i = a_i.sigmoid()
        f = a_f.sigmoid()
        g = a_g.tanh()
        o = a_o.sigmoid()
        c_next = f * c + i * g
        h_next = o * c_next.tanh()
        return h_next, c_next


def train_gated_lm(
    cell_type,
    vocab_size,
    embed_dim,
    hidden_dim,
    tokens,
    targets,
    *,
    steps,
    lr=0.05,
    max_grad_norm=5.0,
    generator=None,
    dtype=dd.float64,
    device=None,
):
    """Build and train a gated sequence model (``"gru"`` or ``"lstm"``) with no manual backward.

    Returns ``(modules, losses)`` where ``modules`` is ``(embed, cell, head)`` and
    ``losses`` is a list of ``steps`` pre-update float losses.
    """
    if cell_type not in ("gru", "lstm"):
        raise ValueError(f"cell_type must be 'gru' or 'lstm', got {cell_type!r}")
    rng = generator if generator is not None else random.Random(0)
    embed = Embedding(vocab_size, embed_dim, generator=rng, dtype=dtype, device=device)
    cell = (
        GRUCell(embed_dim, hidden_dim, generator=rng, dtype=dtype, device=device)
        if cell_type == "gru"
        else LSTMCell(embed_dim, hidden_dim, generator=rng, dtype=dtype, device=device)
    )
    head = Linear(hidden_dim, vocab_size, generator=rng, dtype=dtype, device=device)
    params = embed.parameters() + cell.parameters() + head.parameters()
    opt = Adam(params, lr=lr)
    tokens_dd = tokens.data if isinstance(tokens, Tensor) else tokens
    B, T = tokens_dd.shape
    losses = []
    for _ in range(steps):
        opt.zero_grad()
        state = (
            zeros((B, hidden_dim), dtype=dtype, device=device)
            if cell_type == "gru"
            else (
                zeros((B, hidden_dim), dtype=dtype, device=device),
                zeros((B, hidden_dim), dtype=dtype, device=device),
            )
        )
        step_logits = []
        for t in range(T):
            x = embed(tokens_dd[:, t])
            state = cell(x, state)
            h = state if cell_type == "gru" else state[0]
            step_logits.append(head(h))
        logits = stack(step_logits, dim=1)
        loss = cross_entropy(logits, targets)
        losses.append(loss.item())
        loss.backward()
        if max_grad_norm is not None:
            clip_grad_norm_(params, max_grad_norm)
        opt.step()
    return (embed, cell, head), losses
