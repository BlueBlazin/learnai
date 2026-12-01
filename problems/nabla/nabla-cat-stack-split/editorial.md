## The idea

Joining (`cat`, `stack`) and splitting (`split`, `unbind`) are exact linear adjoints of each other:

1. **`cat` and `CatBackward`.** Concatenating tensors of sizes $(s_0, s_1, \dots, s_{k-1})$ along `dim` places each input into a contiguous slice along `dim`. Its VJP splits the upstream gradient `grad` along `dim` into pieces of those exact saved sizes (`grad.split(self.sizes, dim=self.dim)`). `CatBackward` records `next_edges` for all $k$ inputs in order (even non-grad ones, whose `Edge` has `function=None`) so the engine aligns `grads_out[i]` with `tensors[i]`.
2. **`stack` and `StackBackward`.** Stacking $k$ equal-shape tensors inserts a new axis of size $k$ at `dim`. Its VJP removes that axis by unbinding `grad` along `dim` (`grad.unbind(dim=self.dim)`), returning $k$ gradients with the original input shape (not size-1 slices as `split(1, dim=dim)` would leave).
3. **Multi-output nodes: `SplitBackward` and `UnbindBackward`.** Both `split` and `unbind` take one tensor `x` and produce $k$ output tensors. Instead of creating $k$ separate backward nodes, the forward op creates **one** shared `Node` with `num_inputs = k` and assigns each output `i` `grad_fn = node, output_nr = i`. When downstream operations use piece `i`, `_make_edge` creates `Edge(node, i)`, telling `Engine._run_topo` to accumulate piece `i`'s gradients into `slots[i]` before running `node.apply(*slots)` once.
4. **Unused pieces arrive as `None`.** If a caller drops piece `j` (never using it in the loss), or calls `p1.backward(...)` directly on a single piece, slot `j` in `grad_outputs` is `None`. `SplitBackward` and `UnbindBackward` save `piece_shapes`, `dtype`, and `device`, materialize zeros for any `None` slot, and then join the filled list with `cat(..., dim=self.dim)` or `stack(..., dim=self.dim)`.

Because all four backward nodes call differentiable `nabla` operations (`split`, `unbind`, `cat`, `stack`), calling `apply` under `_grad_enabled = True` automatically builds the second-order graph with no extra code. None of the four nodes retains forward tensor data.

## Reference solution (Python)

```python
class CatBackward(Node):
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
    def __init__(self, tensors, dim):
        super().__init__(
            next_edges=tuple(_make_edge(t) for t in tensors),
            input_metadata=tuple(InputMetadata(t.shape, t.dtype, t.device) for t in tensors),
        )
        self.dim = dim

    def apply(self, grad):
        return grad.unbind(dim=self.dim)


class SplitBackward(Node):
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
```

```python
def cat(tensors, dim=0):
    tensors = tuple(tensors)
    out_data = dd.cat([t.data for t in tensors], dim=dim)
    if _grad_enabled and any(t.requires_grad for t in tensors):
        norm_dim = dim % out_data.ndim
        return Tensor(out_data, requires_grad=True, grad_fn=CatBackward(tensors, norm_dim))
    return Tensor(out_data, requires_grad=False)


def stack(tensors, dim=0):
    tensors = tuple(tensors)
    out_data = dd.stack([t.data for t in tensors], dim=dim)
    if _grad_enabled and any(t.requires_grad for t in tensors):
        norm_dim = dim % out_data.ndim
        return Tensor(out_data, requires_grad=True, grad_fn=StackBackward(tensors, norm_dim))
    return Tensor(out_data, requires_grad=False)


# Inside Tensor:
def split(self, split_size, dim=0):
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
```

## Common mistakes

- **Assuming equal sizes in `CatBackward`** (`cat_assumes_equal_sizes`): works only when every concatenated tensor has the same length along `dim`, and fails on unequal inputs such as `(2, 2)` with `(2, 3)`.
- **Hardcoding `dim=0` in `CatBackward` or `SplitBackward`** (`cat_hardcodes_dim_zero`, `split_hardcodes_dim_zero`): passes `dim=0` calls and breaks on `dim=1` or `dim=-1`.
- **Using `split(1, dim=self.dim)` in `StackBackward`** (`stack_uses_split_instead_of_unbind`): leaves an unwanted size-1 dimension on every returned gradient instead of unbinding that axis away.
- **Not handling `None` slots in `SplitBackward` or `UnbindBackward`** (`split_crashes_on_none_slot`, `unbind_crashes_on_none_slot`): passes when every piece enters the loss, then crashes as soon as one piece is unused or `p1.backward(...)` is called directly.
- **Creating a separate backward node per output of `split`** (`split_separate_nodes_per_output`): breaks the multi-output `Node` contract (`p0.grad_fn is p1.grad_fn`, `output_nr == 0, 1, 2`, `num_inputs == len(pieces)`).
- **Requiring all inputs of `cat` to have `requires_grad=True`** (`cat_requires_all_grad`): using `all(...)` instead of `any(...)` drops gradients whenever a differentiable tensor is concatenated with a constant tensor.
- **Dropping non-grad inputs from `CatBackward.next_edges`** (`cat_drops_nograd_edges`): misaligns `next_edges` with the tuple returned by `grad.split(...)`, delivering the wrong slice gradient to later differentiable inputs.
- **Computing `CatBackward` on raw `.data` tensors** (`cat_raw_data_math`): breaks differentiability under `_grad_enabled = True`.
- **Importing a forbidden library** (`uses_torch`): violates the module constraint against NumPy, PyTorch, and other autodiff libraries.

## Complexity

Forward `cat` and `stack` copy $O(N)$ total elements into a new buffer; `split` and `unbind` return $O(k)$ zero-copy views in `dyad`. In backward, `CatBackward` and `StackBackward` slice/unbind `grad` in $O(k)$ metadata edits (zero-copy views), while `SplitBackward` and `UnbindBackward` allocate $O(N)$ to concatenate or stack the slot gradients (plus zeros for any unused slots). None of the four nodes saves forward tensor values.

## In the wild

PyTorch 2.15 defines `CatBackward0`, `StackBackward0`, `SplitBackward0`, `SplitWithSizesBackward0`, and `UnbindBackward0` in `torch/csrc/autograd/generated/Functions.h`, backed by `cat_tensors_backward`, `stack_tensors_backward`, `split_backward`, `split_with_sizes_backward`, and `unbind_backward` in `torch/csrc/autograd/FunctionsManual.h`:

- **Verified at runtime in PyTorch 2.15.0:** calling `p0, p1, p2 = s.split([2, 1, 2], dim=1)` returns three tensors sharing the exact same `SplitWithSizesBackward0` node (`p0.grad_fn is p1.grad_fn is p2.grad_fn`) with `output_nr == (0, 1, 2)`. A downstream op `(p1 * 2)` records `next_functions == [(SplitWithSizesBackward0, 1), (None, 0)]`. Likewise `s.split(2, dim=1)` shares one `SplitBackward0` node and `s.unbind(dim=0)` shares one `UnbindBackward0` node.
- **The same.** All five generated structs have an empty `release_variables()` body (none retains forward tensor data), storing only shapes, sizes, dtypes, and `dim`; `split` and `unbind` create one multi-output `Node` with `output_nr` indexing its slots and fill undefined (`None`) slots with zeros before reassembling.
- **Different.** PyTorch splits integer-size `split` (`SplitBackward0`, storing one `split_size`) from list-of-sizes `split` (`SplitWithSizesBackward0`, storing `split_sizes`), and `CatBackward0` / `StackBackward0` also record per-input `ScalarType`s so `cat_tensors_backward` and `stack_tensors_backward` can cast gradients back when mixed dtypes were promoted in forward.
