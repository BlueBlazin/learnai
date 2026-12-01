## The idea

Two core linear-algebra and aggregation kernels complete the arithmetic heart of `NumpyDevice`:

1. **Stride-0 scatter-reduce via `ufunc.at`.** `dyad` represents a reduction by giving `dst` the same shape as `src` with stride 0 on every reduced axis, having already filled `dst` with the operation's identity. `_view_positions(dst)` therefore maps every element of a reduced slice to the same buffer slot. Calling `ufunc.at(dst.buffer, dst_pos, vals)` applies unbuffered in-place updates so repeated destination indices accumulate every source value rather than losing updates to NumPy's buffered fancy indexing.
2. **Batched 3-D `matmul`.** `dyad` reduces every 1-D, 2-D, and broadcast N-D `@` into a 3-D `(B, n, m) @ (B, m, p) -> (B, n, p)` call. After handling empty outputs (`B == 0`, `n == 0`, or `p == 0`) and empty inner dimensions (`m == 0`, which fills `dst` with `0`), gathering `a` and `b` via `_view_positions`, reshaping into contiguous 3-D arrays, calling `np.matmul`, and scattering `out.ravel()` into `dst.buffer[_view_positions(dst)]` handles arbitrary strided, transposed, offset, and batch-broadcast layouts uniformly.

## Reference solution (Python)

```python
class NumpyDevice(dd.Device):
    def reduce(self, op, dst, src):
        if 0 in src.shape:
            return
        ufunc = _REDUCE_UFUNCS[op]
        vals = src.buffer[_view_positions(src)]
        dst_pos = _view_positions(dst)
        with np.errstate(all="ignore"):
            ufunc.at(dst.buffer, dst_pos, vals)

    def matmul(self, dst, a, b):
        batches, n, m = a.shape
        p = b.shape[2]
        if batches == 0 or n == 0 or p == 0:
            return
        if m == 0:
            self.fill(dst, 0)
            return
        a_mat = a.buffer[_view_positions(a)].reshape(batches, n, m)
        b_mat = b.buffer[_view_positions(b)].reshape(batches, m, p)
        with np.errstate(all="ignore"):
            out = np.matmul(a_mat, b_mat)
        dst.buffer[_view_positions(dst)] = out.ravel()
```

## Common mistakes

- **Using buffered fancy indexing in `reduce`** (`reduce_buffered_indexing`): `dst.buffer[dst_pos] = ufunc(dst.buffer[dst_pos], vals)` reads `dst.buffer[dst_pos]` once before writing, dropping all but the last element of every reduced slice.
- **Zeroing `dst` before folding** (`reduce_overwrites_initial`): breaks reductions whose identity is nonzero (`mul` starts at `1`, `minimum` at `+inf`, `logical_and` at `True`) and discards pre-existing accumulator values.
- **Assuming `src` is contiguous in `reduce`** (`reduce_ignores_src_strides`): reads the wrong cells on transposed, stepped, or offset tensors.
- **Using `np.fmax.at` for `"maximum"`** (`reduce_uses_fmax_for_maximum`): ignores `NaN` instead of propagating `NaN` in `amax` and `argmax`.
- **Returning early on `m == 0` in `matmul` without zeroing `dst`** (`matmul_skips_m_zero_fill`): leaves stale values in `dst` when multiplying `(B, n, 0) @ (B, 0, p)`.
- **Reshaping `b` in column-major order** (`matmul_wrong_b_reshape`): reshaping flat `b` to `(B, p, m)` and transposing mixes rows and columns of `b`.
- **Assuming contiguous slices for `a` or `b` in `matmul`** (`matmul_ignores_operand_strides`): fails on transposed inputs (`x @ w.mT`) and broadcast batch axes (stride 0 on axis 0).
- **Assuming contiguous `dst` in `matmul`** (`matmul_ignores_dst_strides`): corrupts surrounding cells or writes to wrong offsets when `dst` is non-contiguous.
- **Importing a forbidden library** (`uses_torch`): violates the backend constraint.

## Complexity

For `reduce` over $N$ source elements, `_view_positions` and `ufunc.at` run in $O(N)$ time and $O(N)$ temporary memory (later improved in `backend-fast-paths` by using `ufunc.reduce` over zero-copy views without unbuffered per-element scatter overhead). For `matmul` on `(B, n, m) @ (B, m, p)`, gathering and scattering take $O(B(nm + mp + np))$ memory and time, while `np.matmul` runs BLAS GEMM in $O(B n m p)$ time.

## In the wild

PyTorch 2.15 implements CPU reductions through `TensorIteratorConfig::is_reduction(true)` (`aten/src/ATen/TensorIterator.cpp`, marking reduced axes with stride 0 in the output operand) and dispatches to `aten/src/ATen/native/cpu/ReduceOpsKernel.cpp`, while matrix multiplication in `aten/src/ATen/native/LinearAlgebra.cpp` (`_matmul_impl` / `matmul`) broadcasts batch axes, folds leading dimensions into 3-D batches, and dispatches through `bmm` in `aten/src/ATen/native/Blas.cpp` to BLAS `gemm` (`cblas_sgemm` / `cblas_dgemm`) with leading-dimension strides (`lda`, `ldb`, `ldc`).

**The same.** Both `dyad` + `NumpyDevice` and PyTorch represent reductions with stride-0 output views and normalize arbitrary N-D `@` into batched 3-D `(B, n, m) @ (B, m, p)` kernels that handle `m == 0` by zero-filling the output.

**Different.** NumPy's `ufunc.at` executes an unbuffered scalar loop in C (convenient and exact for arbitrary repeated indices, but slower than SIMD tree reductions); PyTorch's `TensorIterator` detects contiguous reduction dimensions and runs vectorized SIMD tree reductions (`parallel_reduce`), and BLAS accepts transposed matrices directly via `CblasTrans` flags without copying into contiguous `(B, n, m)` temporaries.
