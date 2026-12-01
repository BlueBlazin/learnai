After this lesson every indexing, gather, and scatter operation in `dyad` runs vectorized on `"numpy"`: integer-tensor indexing (`x[idx]`), boolean mask indexing (`x[mask]`), `gather`, `index_select`, `index_put_`, `scatter_`, `scatter_add_`, `index_add_`, and full end-to-end programs such as `dd.rnn_language_model_loss`. This is the fourth and final lesson of the plain NumPy backend group.

## What is already in your file

Your file already holds `_NP_DTYPE`, `_DD_DTYPE`, `_view_positions`, `_np_unary`, `_np_binary`, `_REDUCE_UFUNCS`, and `NumpyDevice` with memory ops, `fill`, `copy`, `unary`, `binary`, `where`, `reduce`, and `matmul`, registered under `"numpy"`.

Search the file for `# ---- backend-numpy-positions ----`: your three stubs (`NumpyDevice.take`, `NumpyDevice.put`, and `NumpyDevice.put_add`) sit inside `NumpyDevice`.

## Mental model

### One flat-position interface for all fancy indexing

`dyad` does not ask a device to implement separate kernels for `x[idx]`, `x[mask]`, `gather`, `index_select`, `scatter_`, `scatter_add_`, `index_put_`, or `index_add_`. Instead, `dyad`'s front end computes flat storage positions using ordinary tensor arithmetic (offsets plus strides times indices) and hands a single `int64` `View` called `positions` to one of three kernels:

1. **`take(dst, src_buffer, positions)`** gathers from the raw 1-D buffer `src_buffer` at each flat index in `positions` and stores the results into the strided destination view `dst`.
2. **`put(dst_buffer, positions, src)`** scatters elements from the strided source view `src` into the raw 1-D buffer `dst_buffer` at each flat index in `positions`.
3. **`put_add(dst_buffer, positions, src)`** scatter-accumulates elements from `src` into `dst_buffer` at each flat index in `positions`.

Notice the asymmetry in argument types: the indexed buffer (`src_buffer` in `take`, `dst_buffer` in `put` and `put_add`) is a **raw 1-D buffer**, because `positions` already holds final flat indices into that buffer (offsets and strides of the indexed tensor were folded into `positions` by the front end). Meanwhile, `positions`, `dst` (in `take`), and `src` (in `put` and `put_add`) are full `dd.View` records and may be transposed, stepped, offset, broadcast (stride 0), 0-D, or empty.

### Repeated positions: `put` versus `put_add`

When `positions` lists the same flat buffer index more than once:

- In **`put`**, the target cell ends up holding *one* of the values sent to it, and which one is unspecified (matching PyTorch's undefined order for duplicate-index writes, because parallel backends do not guarantee a write order). Plain NumPy fancy indexing satisfies this contract directly.
- In **`put_add`**, *every* value sent to the repeated index must be accumulated on top of the existing cell value. Buffered fancy indexing reads a snapshot of `dst_buffer` before writing and drops earlier contributions to repeated indices, so `put_add` must use NumPy's unbuffered in-place `.at` accumulation (`np.add.at` for numeric dtypes, and `np.logical_or.at` for `bool` buffers where `dyad` defines accumulation as logical OR).

> [!CHECK Suppose `dst_buffer` starts as `[1.0, 2.0, 3.0, 4.0]`, `positions` holds `[1, 3, 1]`, and `src` holds `[10.0, 20.0, 30.0]`. What does `put_add` leave in `dst_buffer`, and what would buffered `dst_buffer[idx] += vals` leave instead?]
> Unbuffered `put_add` accumulates both `10.0` and `30.0` into cell 1 and `20.0` into cell 3, leaving `[1.0, 42.0, 3.0, 24.0]`. Buffered `dst_buffer[idx] += vals` reads `[2.0, 4.0, 2.0]`, adds `[10.0, 20.0, 30.0]` to produce `[12.0, 24.0, 32.0]`, and writes back so cell 1 loses the `+10.0` update and ends up at `32.0`: `[1.0, 32.0, 3.0, 24.0]`.

## Specification

Implement `NumpyDevice.take`, `NumpyDevice.put`, and `NumpyDevice.put_add`. All three mutate their destination buffer in place and return `None`.

### `NumpyDevice.take(self, dst, src_buffer, positions)`

- **Inputs:** `dst` (a `dd.View` over the destination buffer), `src_buffer` (a raw 1-D NumPy buffer sharing the dtype of `dst.buffer`), and `positions` (an `int64` `dd.View` with the same `shape` as `dst` holding valid non-negative flat indices into `src_buffer`).
- **Behavior:**
  - If `0 in dst.shape`, return immediately without modifying `dst.buffer`.
  - Gather the flat index array from `positions` according to its offset, shape, and strides via `_view_positions(positions)`.
  - Read `src_buffer` at those indices and write the gathered values into `dst.buffer` at `_view_positions(dst)`.
  - Must preserve untouched cells in `dst.buffer` and work for all four dtypes (`float32`, `float64`, `int64`, `bool`), 0-D views, and strided, offset, or broadcast `positions` and `dst`.

### `NumpyDevice.put(self, dst_buffer, positions, src)`

- **Inputs:** `dst_buffer` (a raw 1-D NumPy buffer), `positions` (an `int64` `dd.View` of valid flat indices into `dst_buffer`), and `src` (a `dd.View` of the same `shape` as `positions` and the same dtype as `dst_buffer`).
- **Behavior:**
  - If `0 in positions.shape`, return immediately without modifying `dst_buffer`.
  - Gather the flat index array from `positions` via `_view_positions(positions)` and the flat value array from `src` via `_view_positions(src)`.
  - Write the gathered values into `dst_buffer` at the gathered indices.
  - When an index repeats in `positions`, the target cell must hold one of the values written to it (which one is unspecified); cells not named by `positions` remain unchanged.

### `NumpyDevice.put_add(self, dst_buffer, positions, src)`

- **Inputs:** same as `put`.
- **Behavior:**
  - If `0 in positions.shape`, return immediately without modifying `dst_buffer`.
  - Gather indices from `positions` and values from `src` via `_view_positions`.
  - Accumulate every `(index, value)` pair into `dst_buffer` without buffering, under `np.errstate(over="ignore")`:
    - When `dst_buffer.dtype == np.bool_`, accumulate with unbuffered logical OR (`np.logical_or.at`), so `False | True | False` is `True` and `True | True` stays `True`.
    - For `float32`, `float64`, and `int64`, accumulate with unbuffered addition (`np.add.at`), allowing two's-complement `int64` wraparound without warnings.
  - Cells not named by `positions` remain unchanged.

### Verification summary

| what is verified | how the suite checks it |
|---|---|
| Direct `take`, `put`, `put_add` | Non-contiguous, transposed, offset, broadcast, 0-D, and empty views across all four dtypes |
| Repeated-position `put` | Each repeated target cell holds one of the values written to it (never asserting last-wins) |
| Repeated-position `put_add` | Unbuffered sum on floats and `int64` (including wraparound), unbuffered logical OR on `bool` |
| End-to-end indexing and scatter | `x[idx]`, `x[mask]`, `x[idx] = val`, `gather`, `index_select`, `scatter_`, `scatter_add_`, `index_put_`, `index_add_` vs PyTorch 2.15 and `"python"` |
| Full `dyad` conformance | Creation, views, slicing, indexing, elementwise, reductions, `matmul`, `cat`/`stack`/`split`, and `dd.rnn_language_model_loss` on `"numpy"` vs `"python"` and PyTorch 2.15 |

## Example

1. **Direct `take` with repeated positions.** Given `src_buffer` holding `[10.0, 20.0, 30.0, 40.0, 50.0]` (`float32`) and `positions` holding `[[3, 0, 3], [4, 1, 2]]` (`int64`), `take` writes `[[40.0, 10.0, 40.0], [50.0, 20.0, 30.0]]` into `dst`.
2. **Direct `put_add` on `float32` and `bool`.**
   - Starting from `dst_buffer = [1.0, 2.0, 3.0, 4.0]`, `positions = [1, 3, 1]`, and `src = [10.0, 20.0, 30.0]`: `put_add` leaves `[1.0, 42.0, 3.0, 24.0]`. Calling `put` on the same inputs leaves `[1.0, c, 3.0, 20.0]` where `c` is either `10.0` or `30.0`.
   - Starting from `dst_buffer = [False, False, True]`, `positions = [0, 0, 1]`, and `src = [False, True, False]`: `put_add` leaves `[True, False, True]`.
3. **Check yourself (`int64` wraparound).** Starting from `dst_buffer = [2**63 - 1, 0]` (`int64`), `positions = [0, 0]`, and `src = [1, 2]`, what exact pair of integers does `put_add` leave in `dst_buffer`?

## Constraints

- `take`, `put`, and `put_add` must handle all four dtypes (`float32`, `float64`, `int64`, `bool`), 0-D views, zero-size views, and strided, offset, or broadcast views.
- The complete `dyad` API, including `dd.rnn_language_model_loss` in `float32` and `float64`, must match `dyad`'s `"python"` device and PyTorch 2.15 when run on `"numpy"`.
- No PyTorch, JAX, MLX, or TensorFlow in your file.

## Why this matters

Every embedding lookup in a language model is a `take` over token IDs, and its backward pass is a `put_add` accumulating gradients from every sequence position that shared the same token ID. Because `dyad` expresses every fancy indexing, gather, and scatter operation in terms of these three flat-position kernels, finishing them completes your entire `NumpyDevice` contract: any model or autodiff graph written against `dyad` now runs unmodified on NumPy.
