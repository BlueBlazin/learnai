After this lesson every reduction (`sum`, `mean`, `prod`, `amax`, `amin`, `argmax`, `argmin`, `max(dim)`, `min(dim)`, `all`, `any`) and every form of matrix multiplication (`@`, 1-D, 2-D, batched, and broadcast-batched) runs vectorized on `"numpy"`. This is the third lesson of the NumPy backend group.

## What is already in your file

Your file already holds `_view_positions`, `_np_unary`, `_np_binary`, and `NumpyDevice` with memory, `fill`, `copy`, `unary`, `binary`, and `where`. This lesson adds one given table:

- `_REDUCE_UFUNCS`: maps each reduction op name (`"add"`, `"mul"`, `"maximum"`, `"minimum"`, `"logical_and"`, `"logical_or"`) to its NumPy ufunc (`np.add`, `np.multiply`, `np.maximum`, `np.minimum`, `np.logical_and`, `np.logical_or`).

Search the file for `# ---- backend-numpy-reduce-matmul ----`: your two stubs (`NumpyDevice.reduce` and `NumpyDevice.matmul`) sit inside `NumpyDevice`.

## Mental model

### Reductions as stride-0 scatter-accumulation

`dyad` implements every reduction by running broadcasting in reverse. Before calling `device.reduce(op, dst, src)`, `dyad`'s front end allocates the output tensor, fills it with the operation's identity value (`0` for `add`, `1` for `mul`, `-inf` or minimum int64 for `maximum`, `+inf` or maximum int64 for `minimum`, `True` for `logical_and`, `False` for `logical_or`), and constructs a `dst` `View` with the **same `shape` as `src`** and **stride 0 on every reduced axis**.

Because `dst` has stride 0 along reduced axes, `_view_positions(dst)` repeats the same output buffer index for every source element that folds into that cell.

Here lies a classic NumPy trap: ordinary fancy-indexed updates (such as reading destination elements through an index array, applying the ufunc, and assigning back, or using `+=` with a fancy index array) are **buffered**. NumPy reads all indexed destination cells once into a temporary array before writing any result back, so when a position repeats, every earlier contribution to that cell is silently overwritten by the last one.

NumPy provides **unbuffered** in-place accumulation via every ufunc's `.at` method. It folds each `(position, value)` pair directly into the destination buffer in order without buffering, combining every repeated position while preserving the initial value already stored in `dst.buffer` and propagating `NaN` for `np.maximum` and `np.minimum`.

![Contrasting buffered fancy indexing, which drops repeated updates, against unbuffered np.add.at over a stride-0 destination.](assets/stride0-scatter-reduce.svg)

### Batched `matmul` over 3-D strided views

`dyad`'s front end normalizes 1-D dot products, 2-D matrix products, and N-D broadcast matrix products into one uniform 3-D contract before calling `device.matmul(dst, a, b)`:

- `a` has shape `(B, n, m)`
- `b` has shape `(B, m, p)`
- `dst` has shape `(B, n, p)`

Any of `a`, `b`, or `dst` may be non-contiguous, transposed, offset, or broadcast along the batch axis (stride 0 on axis 0). Gathering `a` and `b` via `_view_positions` and reshaping into `(B, n, m)` and `(B, m, p)` hands contiguous 3-D arrays to `np.matmul`, whose flattened result scatters into the destination positions from `_view_positions(dst)`.

Two zero-size boundary cases matter:
- When `B`, `n`, or `p` is `0`, the output has zero elements, so return immediately without touching `dst`.
- When `m` is `0` (while `B`, `n`, and `p` are positive), the inner dot product is empty and equals `0`, so every cell covered by `dst` must be written with `0` (not left with whatever was previously in `dst.buffer`).

> [!CHECK Suppose `src` is `[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]` and `dst.buffer` starts at `[10.0, 20.0]` with `dst = dd.View(dst_buf, 0, (2, 3), (1, 0))`. What does `reduce("add", dst, src)` leave in `dst.buffer`, and what would buffered fancy-indexed `+=` leave instead?]
> Unbuffered `np.add.at` adds `1 + 2 + 3 = 6` into cell 0 and `4 + 5 + 6 = 15` into cell 1 on top of the starting values, leaving `[16.0, 35.0]`. Buffered fancy-indexed `+=` reads `[10, 10, 10, 20, 20, 20]`, adds `[1, 2, 3, 4, 5, 6]`, and writes back so only the last element of each row survives: `[13.0, 26.0]`.

## Specification

Implement `NumpyDevice.reduce` and `NumpyDevice.matmul`. Both return `None` and write into `dst.buffer`.

### `NumpyDevice.reduce(self, op, dst, src)`

- **Input:** `op` (a key of `_REDUCE_UFUNCS`: `"add"`, `"mul"`, `"maximum"`, `"minimum"`, `"logical_and"`, `"logical_or"`), `dst` and `src` (`dd.View` records with the same `shape`, where `dst` has stride 0 on reduced axes and already holds its initial values).
- **Behavior:**
  - Return immediately without modifying `dst.buffer` if any dimension of `src` has size 0.
  - Look up the reduction ufunc in `_REDUCE_UFUNCS`.
  - Gather all source values via `_view_positions(src)` before updating `dst.buffer` so same-buffer overlap (`dst.buffer is src.buffer`) never clobbers unread source cells.
  - Fold the gathered values into `dst.buffer` at `_view_positions(dst)` using unbuffered in-place accumulation (the ufunc's `.at` method) with NumPy runtime warnings suppressed via `np.errstate`.
  - Must preserve pre-existing values in `dst.buffer` (folding into them, never resetting `dst.buffer`), handle 0-D and strided/offset views, propagate `NaN` in `maximum`/`minimum`, and wrap `int64` overflow without warnings.

### `NumpyDevice.matmul(self, dst, a, b)`

- **Input:** 3-D `dd.View` records `a` of shape `(B, n, m)`, `b` of shape `(B, m, p)`, and `dst` of shape `(B, n, p)` sharing one dtype (`float32`, `float64`, or `int64`).
- **Behavior:**
  - If `B`, `n`, or `p` is `0`, return immediately without modifying `dst.buffer`.
  - If `m` is `0`, fill every cell addressed by `dst` with `0` and return.
  - Otherwise gather `a` and `b` via `_view_positions`, reshape to `(B, n, m)` and `(B, m, p)` in row-major order, compute the batched matrix product with `np.matmul` with NumPy runtime warnings suppressed via `np.errstate`, and write the flattened output into `dst.buffer` at `_view_positions(dst)`.
  - Must work when `a`, `b`, or `dst` are non-contiguous, transposed, offset, or broadcast along axis 0 (stride 0), and must preserve exact `int64` wraparound semantics without upcasting to floating point.

## Example

1. **Row sum with stride-0 destination.** For `x = dd.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], device="numpy")` reduced along `dim=1`:
   - `dst.buffer` starts at `[0.0, 0.0]` with `dst = dd.View(dst_buf, 0, (2, 3), (1, 0))`.
   - `_view_positions(src)` is `[0, 1, 2, 3, 4, 5]`; `_view_positions(dst)` is `[0, 0, 0, 1, 1, 1]`.
   - Unbuffered `np.add.at` folds `[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]` into positions `[0, 0, 0, 1, 1, 1]`, leaving `[6.0, 15.0]`.
2. **Batched `matmul`.** For two `(3, 2)` matrices `[[[1, 2], [3, 4], [5, 6]], [[2, 0], [0, 2], [1, 1]]]` multiplied by two `(2, 2)` matrices `[[[1, 0], [2, 1]], [[3, 1], [1, 4]]]`:
   - Batch 0 produces `[[5, 2], [11, 4], [17, 6]]`; batch 1 produces `[[6, 2], [2, 8], [4, 5]]`.

## Constraints

- `reduce` must accumulate all repeated positions in `dst` and match both `dyad`'s `"python"` device and PyTorch 2.15 across `sum`, `mean`, `prod`, `amax`, `amin`, `argmax`, `argmin`, `max(dim)`, `min(dim)`, `all`, and `any`.
- `matmul` must match both `dyad`'s `"python"` device and PyTorch 2.15 on `float32`, `float64`, and `int64`, including `m == 0`, `B == 0`, non-contiguous operands, and non-contiguous destinations.
- No PyTorch, JAX, MLX, or TensorFlow in your file.

## Why this matters

Expressing reductions as stride-0 output views is not a toy trick: PyTorch's `TensorIteratorConfig::is_reduction(true)` uses the exact same representation so one iterator drives both elementwise ops and reductions. Meanwhile, separating batched 3-D GEMM from arbitrary N-D broadcasting lets every backend focus on a single `(B, n, m) @ (B, m, p)` kernel (BLAS on CPU, tiled shared-memory shaders on GPU) while the front end handles broadcasting and 1-D vector promotion once.
