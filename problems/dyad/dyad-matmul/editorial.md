## The idea

Two ideas, one in each half of the library.

In the device: a matrix product is not elementwise, so the three views are not walked together. Each element is addressed by its own view's offset and strides. The kernel never asks whether an operand is contiguous, transposed, or expanded. A swap of two strides is a transpose, and a batch stride of 0 is a matrix shared by every batch.

In the front end: every case of `matmul` is the batched case with some axes of size 1. A vector is a matrix with one row or one column. Two matrices are a batch of one. Batches that broadcast are batches that have been expanded. So the front end only rewrites records, with `unsqueeze`, `expand`, and `reshape`, until the operands are $(B, n, m)$ and $(B, m, p)$, and then makes one kernel call.

The invariant of the front end is that it never looks at an element, and that it copies only when `reshape` has to.

## Reference solution (Python)

```python
def matmul(self, dst, a, b):
    batches, n, m = a.shape
    p = b.shape[2]
    out, x, y = dst.buffer, a.buffer, b.buffer
    for batch in range(batches):
        a0 = a.offset + batch * a.strides[0]
        b0 = b.offset + batch * b.strides[0]
        d0 = dst.offset + batch * dst.strides[0]
        columns = [
            [y[b0 + k * b.strides[1] + j * b.strides[2]] for k in range(m)] for j in range(p)
        ]
        for i in range(n):
            row = [x[a0 + i * a.strides[1] + k * a.strides[2]] for k in range(m)]
            for j, column in enumerate(columns):
                value = sum(map(operator.mul, row, column))
                try:
                    out[d0 + i * dst.strides[1] + j * dst.strides[2]] = value
                except OverflowError:
                    out[d0 + i * dst.strides[1] + j * dst.strides[2]] = _wrap_int64(value)
```

The three address formulas of the statement are the three index expressions. The columns of `b` are read once per batch and each row of `a` once, so every element is fetched once per batch and the inner loop is a `sum` over two lists. With `m` 0 the lists are empty and `sum` returns 0, which is stored.

```python
def matmul(input, other):
    _check_tensor(input, "matmul(): argument 'input'")
    _check_tensor(other, "matmul(): argument 'other'")
    device = _common_device(input, other)
    if input.ndim == 0 or other.ndim == 0:
        raise RuntimeError(...)
    if input.dtype is not other.dtype:
        raise RuntimeError(...)
    if input.dtype is bool:
        raise NotImplementedError("matmul is not implemented for bool tensors")
    a = input.unsqueeze(0) if input.ndim == 1 else input
    b = other.unsqueeze(-1) if other.ndim == 1 else other
    (n, m), (m2, p) = a.shape[-2:], b.shape[-2:]
    if m != m2:
        raise RuntimeError(...)
    batch = broadcast_shapes(a.shape[:-2], b.shape[:-2])
    count = math.prod(batch)
    a = a.expand(*batch, n, m).reshape(count, n, m)
    b = b.expand(*batch, m, p).reshape(count, m, p)
    shape = batch + ((n,) if input.ndim > 1 else ()) + ((p,) if other.ndim > 1 else ())
    out = zeros(shape, dtype=input.dtype, device=device)
    device.matmul(out.view(count, n, p)._operand(), a._operand(), b._operand())
    return out
```

`math.prod(())` is 1, so two matrices become a batch of one with no special case. The result's shape is built from `input.ndim` and `other.ndim`, which still say whether an operand was 1-D. `out` is new and contiguous, so `view(count, n, p)` always succeeds, and the tensor returned is `out` itself, which owns its storage.

When does `reshape` copy? Folding batch axes into one needs the strides of those axes to be those of one run. An operand with a single batch axis is already folded. An operand with no batch axes, expanded over any batch, has stride 0 on every batch axis, and that folds to one axis of stride 0. An operand such as `(5, 1, 2, 3)` expanded to `(5, 4, 2, 3)` has batch strides `(6, 0)`: moving along the second axis does not move in storage, moving along the first does, and no single stride describes both. `reshape` copies it.

## Common mistakes

- **An operand read as contiguous** (`kernel_reads_a_row_major`). `A.mT @ A` multiplies the wrong cells.
- **A destination written in row-major order** (`kernel_writes_dst_row_major`). The front end always passes a contiguous destination, so only a direct call shows this. The contract is the device's, and another front end may rely on it.
- **A batch found by size** (`kernel_batch_is_contiguous`). `offset + t * n * m` is where batch `t` of a contiguous operand starts. An expanded operand has one matrix, and the kernel runs off its storage.
- **Adding into the destination** (`kernel_adds_into_dst`). Right while the destination arrives full of zeros.
- **An int64 sum that raises** (`kernel_does_not_wrap`).
- **Batch axes not broadcast** (`batch_axes_not_broadcast`). Equal batch shapes, or one operand without batch axes, are only two of the cases.
- **The added axis kept** (`vector_result_keeps_its_axis`), and **every axis of size 1 dropped** (`squeezes_every_one`). `squeeze()` on the result also removes axes of size 1 that the operands had.
- **Inner sizes not compared** (`inner_sizes_not_checked`). A `(2, 3)` matrix times a `(4, 2)` matrix returns numbers.
- **Promotion** (`promotes_dtypes`) and **bool** (`accepts_bool`). PyTorch's `matmul` does neither.
- **An operand that is not a tensor** (`operands_not_checked`, `operator_raises_for_other_types`). The function and the method raise `TypeError`. The operator must not: `x @ 3` raises `TypeError` either way, but only a `NotImplemented` from `__matmul__` lets Python try the other operand's `__rmatmul__`.
- **A result that is a view** (`result_is_a_view`). Allocating `(B, n, p)` and returning `view(shape)` gives the right elements with `_base` set.
- **Operands made contiguous first** (`copies_operands`). The kernel does not need it.
- **One kernel call per batch** (`one_kernel_call_per_batch`). On a device where a call has a fixed cost, such as a GPU, this is one dispatch against one per matrix.

## Complexity

$O(B \cdot n \cdot m \cdot p)$ multiplications in one kernel call. The front end is $O(1)$ in the number of elements, plus one `copy` for an operand whose expanded batch cannot be folded as a view. Measured on the `python` device, a 64 by 64 product takes about 6 ms.

## In the wild

Put your `matmul` beside `_matmul_impl` in PyTorch's `aten/src/ATen/native/LinearAlgebra.cpp`.

- **The same decomposition, as the last branch.** For operands with three or more axes PyTorch computes the broadcast batch shape (`infer_size_symdimvector`), calls `expand` and then `reshape` to `{expand_batch_product, n, m1}` on each operand, runs `bmm`, and returns `_unsafe_view` of the product with the output shape. A vector on the right is unsqueezed before and squeezed after.
- **Shortcuts before it.** Two vectors go to `dot`, a matrix and a vector to `mv`, two matrices to `mm`, and a vector on the left is `tensor1.unsqueeze(0).mm(tensor2).squeeze_(0)`. A branch guarded by `should_fold` handles a batch times a matrix or a vector by reshaping the batch into the rows of one large matrix and calling `mm` once. Your library sends all of these through the one kernel.
- **A view of the product.** PyTorch allocates the three-axis product inside `bmm` and views it back, where your library allocates the final shape and views it for the kernel. The tensor `_unsafe_view` returns shares the product's storage and is not registered as a view of it (`_is_view()` is false), which is why `_base` of PyTorch's result is `None`. Autograd still records the step: the `grad_fn` of a batched product is `UnsafeViewBackward0`.
- **Dense kernels.** PyTorch hands float products to a BLAS routine, which adds in its own order. That is why the tests use values whose sums are exact.
