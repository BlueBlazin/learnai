After this lesson, `forge` can compose chains of `permute`, `slice`, `expand`, and compatible `reshape` operations into a single zero-copy `ViewDescriptor`, eliminate redundant `contiguous` copies, and insert `contiguous` materialization nodes only when a `reshape` crosses a non-contiguous stride boundary. This lesson builds the view-folding pass of the `compiler-ir` module.

## What is already in your file

Your file includes `Graph`, `Node`, `TensorType`, `ShapeError`, `VIEW_OPS`, `contiguous_strides`, `infer_types`, and `eval_graph`, plus the given `ViewDescriptor` class header for this lesson:

- `ViewDescriptor(offset, shape, strides, dtype="float32")`: frozen dataclass describing a strided view into a flat storage buffer.
- `ViewDescriptor.contiguous(shape, dtype="float32")`: classmethod returning a zero-offset row-major contiguous descriptor.
- `ViewDescriptor.numel`: property returning the total element count (`1` for 0-D scalars).

Search the file for `# ---- Lesson 60: forge-view-folding ----` (or `forge-view-folding`) to find the section banner and your seven stubs (`ViewDescriptor.is_contiguous`, `coalesce_axes`, `compose_permute`, `compose_slice`, `compose_expand`, `try_compose_reshape`, and `fold_views`).

## Mental model

A tensor view maps logical index $(i_0, i_1, \dots, i_{k-1})$ to flat storage index:

$$\text{flat\_index}(i_0, \dots, i_{k-1}) = \text{offset} + \sum_{a=0}^{k-1} i_a \cdot \text{strides}[a].$$

Because every view op transforms `(offset, shape, strides)` directly, consecutive views compose without copying any data:

- **`permute(dims)`** reorders `shape` and `strides` by `dims`, leaving `offset` unchanged.
- **`slice(starts, stops, steps)`** shifts `offset` by `start * stride` along each axis and multiplies each axis stride by its positive `step`.
- **`expand(target_shape)`** sets stride to `0` on every prepended axis and every size-1 axis stretched to a larger size, so reads broadcast in place.
- **`reshape(target_shape)`** is zero-copy whenever every target axis fits cleanly inside the coalesced contiguous chunks of the source view. Coalescing drops size-1 axes and merges adjacent axes `(s0, st0)` and `(s1, st1)` whenever `st0 == s1 * st1` into `(s0 * s1, st1)`. Splitting a coalesced chunk `(c_size, c_stride)` into target axes that divide `c_size` requires no copy; crossing a boundary between two non-adjacent chunks returns `None` and forces a `contiguous` copy first.

> [!CHECK Take a contiguous `(2, 3, 4)` tensor (strides `(12, 4, 1)`) and apply `permute((0, 2, 1))`, giving shape `(2, 4, 3)` and strides `(12, 1, 4)`. Can `reshape((2, 12))` stay zero-copy? What about `reshape((2, 2, 2, 3))`?]
> `reshape((2, 12))` cannot stay zero-copy: coalescing leaves three chunks `(2, 12)`, `(4, 1)`, and `(3, 4)` because `1 != 3 * 4`, and target axis `12` does not divide chunk size `4`. In contrast, `reshape((2, 2, 2, 3))` stays zero-copy because chunk `(2, 12)` maps to `2`, chunk `(4, 1)` splits cleanly into `(2, 2)` with strides `(2, 1)`, and chunk `(3, 4)` maps to `3`, yielding strides `(12, 2, 1, 4)`.

## Specification

```python
class ViewDescriptor:
    def is_contiguous(self) -> bool: ...
    def coalesce_axes(self) -> ViewDescriptor: ...
    def compose_permute(self, dims: tuple[int, ...]) -> ViewDescriptor: ...
    def compose_slice(
        self,
        starts: tuple[int, ...],
        stops: tuple[int, ...],
        steps: tuple[int, ...],
    ) -> ViewDescriptor: ...
    def compose_expand(self, target_shape: tuple[int, ...]) -> ViewDescriptor: ...
    def try_compose_reshape(self, target_shape: tuple[int, ...]) -> ViewDescriptor | None: ...

def fold_views(graph: Graph) -> Graph: ...
```

### `ViewDescriptor` methods

- **`is_contiguous()`:** returns `True` if `numel == 0`. Otherwise walks `(shape, strides)` from right to left with `expected = 1`, skipping axes with `size == 1`, requiring `stride == expected` on every axis with `size != 1`, and updating `expected *= size`. Does not check `offset`.
- **`coalesce_axes()`:** if `numel == 0`, returns `ViewDescriptor(offset, (0,), (1,), dtype)`. If `shape == ()`, returns `self`. Otherwise drops all size-1 axes and merges adjacent axes `(prev_sz, prev_st)` and `(size, stride)` whenever `prev_st == size * stride` into `(prev_sz * size, stride)`. If all axes had size 1, returns `ViewDescriptor(offset, (1,), (1,), dtype)`.
- **`compose_permute(dims)`:** validates `len(dims) == len(shape)`, normalizes negative dims, and verifies `sorted(norm) == list(range(ndim))` (else raises `ShapeError`). Returns `ViewDescriptor(offset, permuted_shape, permuted_strides, dtype)`.
- **`compose_slice(starts, stops, steps)`:** requires all three tuples to have length `len(shape)` and every `step > 0` (else raises `ShapeError`). For each axis, normalizes `(s, e, stp) = slice(st, sp, step).indices(size)`, computes `length = max(0, (e - s + stp - 1) // stp)`, adds `s * stride` to `offset`, and multiplies the axis stride by `stp`.
- **`compose_expand(target_shape)`:** requires `len(target_shape) >= len(shape)` (else raises `ShapeError`). Let `pad = len(target_shape) - len(shape)`. For `i < pad`, `target_shape[i] < 0` raises `ShapeError`, else appends size `int(target_shape[i])` with stride `0`. For aligned axis `i >= pad` with `(sd, st)`: if `td == -1` or `td == sd`, keeps `(sd, st)`; else if `sd == 1`, sets `(int(td), 0)`; else raises `ShapeError`.
- **`try_compose_reshape(target_shape)`:** allows at most one `-1` and no dims `< -1` (else `ShapeError`), infers `-1` from `numel`, and checks `prod(new_shape) == numel` (else `ShapeError`).
  - If `numel == 0`, returns `ViewDescriptor(offset, new_shape, contiguous_strides(new_shape), dtype)`.
  - If `new_shape == ()`, returns `ViewDescriptor(offset, (), (), dtype)`.
  - If `numel == 1`, returns `ViewDescriptor(offset, new_shape, (1,) * len(new_shape), dtype)`.
  - Otherwise partitions the chunks of `self.coalesce_axes()` across the non-1 axes of `new_shape`. Each non-1 target axis must divide the remaining size `c_rem` of the current chunk, or the method returns `None`. When `c_rem` reaches `1`, assign strides inside the current axis group right-to-left starting from `c_stride` with `st *= new_shape[idx]`, then move to the next chunk. If any chunk or group remains unmatched, return `None`. Finally, assign each size-1 target axis the trailing stride product in a right-to-left pass: start `last_stride = 1`, set `new_strides[i] = last_stride` on size-1 axes, and update `last_stride = new_strides[i] * new_shape[i]` on non-1 axes.

### `fold_views(graph)`

- Does not mutate `graph`; clones and runs `infer_types` first.
- Walks nodes in topological order, maintaining each node's `ViewDescriptor` and root buffer name (`view_root`), and stores `attrs["view"]` and `attrs["view_root"]` on every node in the returned graph:
  - `input`, `const`, and compute ops (`add`, `matmul`, `sum`, etc.): contiguous zero-offset view with `view_root = name`.
  - `contiguous`: if the input view has `in_view.is_contiguous() and in_view.offset == 0`, elides the node by remapping all uses to its input. Otherwise keeps the `contiguous` node with a fresh contiguous view (`view_root = name`) plus `attrs["source_view"] = in_view` and `attrs["source_root"] = in_root`.
  - `permute`, `slice`, `expand`: composes onto the input view, preserving `view_root = in_root` and setting `node.type = TensorType(vd.shape, vd.strides, vd.dtype)`.
  - `reshape`: calls `in_view.try_compose_reshape(shape)`. If non-`None`, keeps it zero-copy with `view_root = in_root` and composed strides. If `None`, inserts a `contiguous` copy node immediately before the reshape (setting `source_view` and `source_root` on the copy node) and reshapes that copy node with `view_root = copy_name`.
- Remaps `outputs` through any elided `contiguous` nodes.

## Example

1. On `v0 = ViewDescriptor.contiguous((2, 3, 4))` (`strides=(12, 4, 1)`):
   - `v0.is_contiguous()` is `True`, and `v0.coalesce_axes()` has `shape=(24,)`, `strides=(1,)`.
   - `vp = v0.compose_permute((0, 2, 1))` has `shape=(2, 4, 3)`, `strides=(12, 1, 4)`, `is_contiguous() == False`.
   - `vp.try_compose_reshape((2, 12))` returns `None`, while `vp.try_compose_reshape((2, 4, 3, 1))` returns `ViewDescriptor(offset=0, shape=(2, 4, 3, 1), strides=(12, 1, 4, 1))`.
   - `v0.compose_slice((0, 1, 0), (2, 3, 4), (1, 1, 2))` has `offset=4`, `shape=(2, 2, 2)`, `strides=(12, 4, 2)`.
   - `ViewDescriptor.contiguous((1, 4)).compose_expand((3, 4))` has `shape=(3, 4)`, `strides=(0, 1)`.
2. For graph `x (2, 3, 4)` -> `c_red = contiguous(x)` -> `p = permute(c_red, (0, 2, 1))` -> `r = reshape(p, (2, 12))`:
   - `fold_views` elides `c_red`, keeps `p` zero-copy (`view_root="x"`), and inserts one `contiguous` copy before `r` (so total `contiguous` count is `1`).
   - On `x = arange(24).reshape(2, 3, 4)`, row `0` of `eval_graph(folded, {"x": x})[0]` is `[0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]`.

## Constraints

- `fold_views` must not mutate the input graph.
- Folded graphs must pass `validate()`, carry valid `attrs["view"]` and `attrs["view_root"]` on every node, and match `eval_graph` exactly on float32/int64 arrays.
- Cost checks assert minimal `contiguous` node counts (eliding redundant zero-offset copies and avoiding copies on zero-copy reshapes of non-contiguous views).

## Why this matters

Every attention block chains `reshape`, `permute`, `expand`, and `slice` to split heads, broadcast KV heads for GQA, and apply rotary or causal windows. PyTorch's `TensorIterator` and TorchInductor's `View` lowering (`torch/_inductor/ir.py`) fold view chains into strided descriptors and coalesce contiguous axes so GPU kernels read permuted or broadcast inputs directly through index arithmetic instead of launching extra copy kernels.
