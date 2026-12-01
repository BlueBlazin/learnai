## The idea

Reverse-mode autodiff saves intermediate tensors during forward and reads them during backward. If an in-place operation overwrites a tensor's storage between forward and backward, any node that saved that tensor would silently compute the wrong derivative. Three mechanisms work together to make in-place operations safe:

1. **Storage-level version counters.** `dyad.Storage` owns an integer `_version` that increments on every in-place write. `Node.save_for_backward` records `(t, t.data._version)` for every saved `Tensor`, and `Node.saved_tensors` raises a `RuntimeError` if `t.data._version != saved_version`. Because the counter lives on the storage, mutations through views or `detach()`ed tensors share the exact same counter and are caught automatically.
2. **Leaf refusal under grad mode.** A leaf with `requires_grad=True` has no `grad_fn` to rewire. `_check_inplace` blocks any in-place write on such a leaf while `_grad_enabled` is true, while permitting optimizer updates inside `with no_grad():`.
3. **Graph rewiring on non-leaves.** When a non-leaf tensor is mutated in place under grad mode, its `grad_fn` is replaced by a new backward node whose `next_edges` point to the tensor's *previous* `grad_fn`. If no earlier node saved the tensor, backward traverses the rewired chain and produces exact gradients; if an earlier node did save it (such as `ExpBackward` or `MulBackward`), the version check catches the mutation as soon as backward reaches that node.

## Reference solution (Python)

```python
class Node:
    def save_for_backward(self, *tensors):
        saved = []
        for t in tensors:
            if isinstance(t, Tensor):
                saved.append((t, t.data._version))
            else:
                saved.append((t, None))
        self._saved = tuple(saved)

    @property
    def saved_tensors(self):
        if self._freed:
            raise RuntimeError(
                "Trying to backward through the graph a second time "
                "(or directly access saved tensors after they have already been freed). "
                "Specify retain_graph=True if you need to backward through the graph a second time."
            )
        out = []
        for t, version in self._saved:
            if isinstance(t, Tensor) and t.data._version != version:
                raise RuntimeError(
                    "one of the variables needed for gradient computation has been modified by "
                    f"an inplace operation: tensor of shape {list(t.shape)} is at version "
                    f"{t.data._version}; expected version {version} instead."
                )
            out.append(t)
        return tuple(out)


def _check_inplace(t):
    if _grad_enabled and t.is_leaf and t.requires_grad:
        raise RuntimeError(
            "a leaf Variable that requires grad is being used in an in-place operation."
        )


class FillBackward(Node):
    def __init__(self, x):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )

    def apply(self, grad):
        return (zeros_like(grad),)


class CopyBackward(Node):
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
```

For `Tensor.mul_`, the backward node is constructed *before* `self.data.mul_(other_t.data)` using a detached clone `old_snapshot = Tensor(self.data.clone(), requires_grad=False)` and the pre-mutation edge `_make_edge(self)`. Building the node first serves two purposes: `old_snapshot` preserves the pre-mutation values needed for `other_t`'s gradient, and saving `other_t` before mutation records `other_t`'s version `0`, so self-aliasing `y.mul_(y)` raises PyTorch's stale-version `RuntimeError` during backward.

`Tensor.add_`, `Tensor.fill_`, and `Tensor.copy_` save no tensors in their backward nodes, so they mutate `self.data`, create `AddBackward(self, other_t)` / `FillBackward(self)` / `CopyBackward(self, src_t)` (capturing `self`'s existing `grad_fn` via `_make_edge(self)`), rebind `self.grad_fn = node`, `self.output_nr = 0`, and return `self`. `Tensor.zero_()` delegates to `self.fill_(0)`.

## Common mistakes

- **Allowing in-place writes on gradient-requiring leaves** (`allows_leaf_inplace`): silently corrupts leaf values without recording a graph edge.
- **Refusing leaf in-place writes even under `no_grad()`** (`refuses_leaf_under_no_grad`): breaks standard optimizer updates like `p.add_(grad * -lr)` inside `with no_grad():`.
- **Skipping the version comparison in `Node.saved_tensors`** (`skips_version_check`): lets backward read overwritten storage and produce wrong gradients silently.
- **Mutating `self.data` without rewiring `self.grad_fn`** (`add_inplace_skips_rewire`): drops edges to `other` in `y.add_(z)` and leaves stale `grad_fn` links.
- **Returning a new tensor instead of mutating `self`** (`add_inplace_returns_new_tensor`): breaks in-place aliasing (`ret is self`) and version counter increments.
- **Passing `self` instead of a pre-mutation clone to `MulBackward`** (`mul_inplace_no_snapshot`): computes `other`'s gradient from post-mutation `self * other` or trips the version check on valid `y.mul_(z)`.
- **Constructing `MulBackward` after mutating `self.data`** (`mul_inplace_builds_node_after_mutate`): misses the version bump on self-aliasing `y.mul_(y)` and silently produces a wrong gradient.
- **Passing `grad` through `FillBackward` instead of zeroing it** (`fill_inplace_does_not_zero_grad`): leaks upstream gradients into values that `fill_`/`zero_` completely overwrote.
- **Dropping `src`'s gradient in `CopyBackward`** (`copy_inplace_drops_src_grad`): severs gradient flow from `dst` back to `src`.
- **Importing a forbidden library** (`uses_torch`): violates the pure-`dyad` constraint.

## Complexity

Recording and checking version integers adds $O(1)$ time and space per saved tensor. `add_`, `sub_`, `fill_`, `zero_`, and `copy_` allocate zero extra tensor storage during forward; `mul_` and `div_` allocate one snapshot copy of `self.data` only when gradient recording is active (`_grad_enabled` and an operand requires grad).

## In the wild

PyTorch 2.15 implements these three checks across three core headers:

- **`c10/core/TensorImpl.h`**: defines `struct VariableVersion` with `bump()` and `current_version()`, shared via an intrusive pointer across a tensor and all of its views (including `detach()`).
- **`torch/csrc/autograd/saved_variable.h`**: defines `class SavedVariable`, storing `uint32_t saved_version_` at save time and checking it inside `SavedVariable::unpack(...)` during backward.
- **`torch/csrc/autograd/VariableTypeUtils.h`**: defines `check_inplace(const at::Tensor&, bool requires_grad)` (refusing in-place writes on leaves and views of leaves that require grad) and `increment_version(const at::Tensor&)`.

**The same.** Both engines share one version counter across views and detached tensors, record the counter when saving tensors for backward, refuse in-place writes on leaves that require grad while grad mode is enabled, and rewire `grad_fn` for valid non-leaf in-place ops.

**Different.** PyTorch also supports in-place writes on a *view* of a non-leaf tracked tensor by rebasing the base tensor's history through a `CopySlices` node (`handle_view_on_rebase` in `VariableTypeUtils.h`), and skips version counting entirely under `inference_mode()`, whereas `nabla` keeps the version counter directly on `dyad.Storage` and omits `CopySlices` view rebasing.
