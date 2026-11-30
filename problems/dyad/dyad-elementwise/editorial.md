## The idea

Three earlier lessons each solved one part of `a * b`, and none of them knew about the others. Promotion answers "which dtype", from dtypes alone. Broadcasting answers "which shape", and turns a small operand into a view with stride 0 without copying a cell. The strided loop answers "which cells, in which order", for any record. An elementwise operator is those three in a row, with an allocation between them.

The invariant that makes the kernel small: when `binary(op, dst, a, b)` is called, all three records have one shape, and the buffers already hold the dtype the function should see. The kernel therefore decides nothing. It walks three records in row-major order, and the `k`-th position of each walk is the same index. Whether an operand was a transposed view, a row stretched over a matrix, or a Python number makes no difference to the loop, because each of those is only a different offset and different strides.

## Reference solution (Python)

```python
def unary(self, op, dst, src):
    f = UNARY_FUNCTIONS[op]
    out, data = dst.buffer, src.buffer
    for po, ps in zip(strided_positions(dst), strided_positions(src)):
        value = f(data[ps])
        try:
            out[po] = value
        except OverflowError:
            out[po] = _wrap_int64(value)

def binary(self, op, dst, a, b):
    f = BINARY_FUNCTIONS[op]
    out, x, y = dst.buffer, a.buffer, b.buffer
    for po, pa, pb in zip(strided_positions(dst), strided_positions(a), strided_positions(b)):
        value = f(x[pa], y[pb])
        try:
            out[po] = value
        except OverflowError:
            out[po] = _wrap_int64(value)
```

Each iteration reads before it writes, so `dst` may be the view `a`: the in-place operations of a later lesson rely on that. Storing into the buffer is the cast. A float result goes into a float32 cell rounded, and a comparison's `True` will go into a bool cell as 1.

Python integers do not overflow, and an `array.array` of int64 refuses one that does not fit. C arithmetic keeps the low 64 bits, which is what PyTorch's kernels store, so the kernel does that step by hand when the buffer refuses. The `try` costs nothing on the path where the value fits.

```python
def _unary_op(op, t, floating=False):
    if floating and not t.dtype.is_floating_point:
        t = t.to(float32)
    device = t._storage.device
    out = zeros(t.shape, dtype=t.dtype, device=device)
    device.unary(op, out._operand(), t._operand())
    return out

def _binary_op(op, a, b):
    if not all(isinstance(x, (Tensor, int, float)) for x in (a, b)):
        return NotImplemented
    dtype = out_dtype = result_type(a, b)
    if op in _COMPARISONS:
        raise NotImplementedError  # dyad-comparisons
    if op in _LOGICAL:
        raise NotImplementedError  # dyad-comparisons
    elif op == "div" and not dtype.is_floating_point:
        dtype = out_dtype = float32
    elif op == "sub" and any(_is_bool(x) for x in (a, b)):
        raise NotImplementedError("Subtraction, the `-` operator, with a bool tensor is not supported. ...")
    elif op == "pow" and dtype is bool and isinstance(b, Tensor):
        raise NotImplementedError("pow is not implemented for a bool base with a bool tensor exponent")
    elif op == "add" and dtype is bool:
        op = "logical_or"
    device = _common_device(*[x for x in (a, b) if isinstance(x, Tensor)])
    a, b = (
        x.to(dtype) if isinstance(x, Tensor) else tensor(x, dtype=dtype, device=device)
        for x in (a, b)
    )
    a, b = broadcast_tensors(a, b)
    out = zeros(a.shape, dtype=out_dtype, device=device)
    device.binary(op, out._operand(), a._operand(), b._operand())
    return out
```

`dtype` is what the operands are cast to and `out_dtype` is what the result is allocated with. They are equal in this lesson. The next lesson makes them differ, which is why there are two names. A Python `bool` is an `int`, so the first test lets it through.

`x.to(dtype)` returns `x` itself when the dtype is right, so an operator on two float32 tensors allocates one buffer and runs one kernel. A Python number becomes a 0-d tensor, `broadcast_tensors` gives it stride 0 on every axis, and the kernel reads its one cell at every step.

The six methods are one line each, except for the two refusals:

```python
def __rsub__(self, other):
    return _binary_op("sub", other, self)

def __pow__(self, exponent):
    if isinstance(exponent, int) and exponent < 0 and not self.dtype.is_floating_point:
        raise RuntimeError("Integers to negative integer powers are not allowed.")
    return _binary_op("pow", self, exponent)
```

## Common mistakes

- **One counter for three buffers** (`kernel_shares_one_walk`). Using the positions of `dst` for the operands is right while everything is contiguous with offset 0. The first transposed operand is read at the wrong cells, and a broadcast operand is read past its end.
- **Operands read as contiguous** (`kernel_reads_row_major`). The same mistake with each operand's own offset added. It survives a sliced operand and fails on a permuted or broadcast one.
- **Results written from cell 0** (`kernel_writes_row_major`). Every operator of this lesson passes a new contiguous `dst`, so only the direct kernel calls show it. The in-place operations will pass views as `dst`.
- **Broadcasting by copying** (`broadcast_by_copy`). `contiguous()` after `broadcast_tensors` gives the right values. A bias of 3 cells added to a batch of a million rows then costs a buffer of 3 million cells and a copy. On the counting device the extra `copy` shows.
- **The dtype of the left operand** (`result_typed_as_left`). `i * 0.5` stays int64 and `0.5` is truncated to 0 on the way in.
- **A Python number in its own dtype** (`scalar_keeps_its_dtype`). `tensor(0.1)` is float32. Added to a float64 tensor it is $0.1 + 1.5 \cdot 10^{-9}$, wrong in the ninth digit.
- **Reflected operands in method order** (`rsub_swapped`). `2 - x` calls `x.__rsub__(2)`, and `self` is the right operand.
- **`1 + 1` in a bool cell** (`bool_add_stores_two`). The buffer of a bool tensor is bytes. `True + True` stores 2, `tolist()` still prints `True`, and `(b + b).long()` is 2 where PyTorch has 1.
- **Negative integer powers** (`negative_int_power_allowed`). `i ** -1` has no integer answer for most elements. PyTorch refuses the Python exponent and so does `dyad`.
- **No `NotImplemented`** (`other_types_crash`). `x + None` raises `TypeError` either way. Returning `NotImplemented` is what lets Python try the other operand's method, and the next lesson needs it for `x == None`, which must be `False` and not an error.
- **float64 for `exp` of integers** (`floating_gives_float64`). The default float is float32.
- **Overflow left to the buffer** (`int64_overflow_raises`). Without the wrap, `dd.tensor([2**62]) * 4` raises `OverflowError` in the middle of the walk, with part of the result written. PyTorch returns `[0]`.
- **The hand-off answered early** (`comparison_path_answered`). Without the two lines, `_binary_op("lt", x, y)` returns a float tensor of zeros and ones, and the missing lesson goes unnoticed.
- **The default device** (`result_on_default_device`). Allocating the result or the scalar's tensor without `device=` works until a tensor lives on another device.

## Complexity

One kernel call of $O(n)$ for a result of $n$ elements, and $n$ new cells. An operand whose dtype differs from the computing dtype costs one more $O(m)$ copy for its own $m$ elements, before broadcasting and not after. Broadcasting is $O(\text{ndim})$.

## In the wild

Put `_binary_op` and your `binary` kernel beside PyTorch's `TensorIteratorBase::build` in `aten/src/ATen/TensorIterator.cpp`.

- **The same.** `build` runs these steps in order: `compute_shape` (the broadcast shape), `compute_types` (the common dtype by promotion), `compute_strides` (one set of strides per operand, 0 on the stretched axes), and `allocate_or_resize_outputs`. A binary operator asks for this with `BINARY_OP_CONFIG`, which sets `promote_inputs_to_common_dtype(true)`. The kernel is then a loop over one run of elements that receives a data pointer and a stride per operand. Those are your steps 1 to 5.
- **Different.** PyTorch's strides are in bytes, and it rearranges the loop around the allocation. Before it, `reorder_dimensions` sorts the axes by stride, so that the axis with the smallest strides moves fastest. After it, `coalesce_dimensions` merges adjacent axes that are contiguous for every operand, so two contiguous tensors of any shape run as one flat loop. That reordering is also why PyTorch's result keeps the layout of a permuted operand, where `dyad` always writes row-major. Your odometer visits the same cells in an order that can be slower for memory and is simpler to state.

One more difference is visible from Python: `Tensor.__rdiv__` in `torch/_tensor.py` is `self.reciprocal() * other`, so `1.5 / x` can differ from a true division in the last bit. `dyad` divides.
