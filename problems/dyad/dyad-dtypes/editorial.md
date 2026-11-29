## The idea

Two questions that are easy to mix up are kept apart here.

**What does a cast do to a value?** It is a conversion of each element, and it is already written. The `copy` kernel of the contiguity lesson walks two views of one shape and casts every element to the dtype of the destination buffer. `to(dtype)` is therefore `clone()` with a destination of another dtype: allocate, hand two records to the device, return. The front end still never sees an element.

**Which dtype should an operation compute in?** That is decided from dtypes and numbers of axes alone. Inside a group of operands the answer is the widest dtype, with category before item size, so that int64 with float32 is float32 and not something that can hold every int64. Between groups the answer is deliberately lopsided: a 0-d tensor or a Python number can lift the result to a higher category, because an integer result for `i * 2.5` would be wrong, and it cannot widen the result inside a category, because one scalar should not turn a float32 model into float64.

The invariant of `result_type`: each group is reduced to one dtype before any group is compared with another.

## Reference solution (Python)

```python
def to(self, target):
    if not isinstance(target, DType):
        raise NotImplementedError  # dyad-devices
    if target is self.dtype:
        return self
    # The copy kernel casts to the dtype of its destination.
    out = zeros(self.shape, dtype=target, device=self._storage.device)
    self._storage.device.copy(out._operand(), self._operand())
    return out
```

`zeros` gives a contiguous tensor that owns its storage, on the device of `self`. The kernel reads `self` by its own offset and strides, so a permuted or stepped view comes out in row-major order. `float`, `double`, `long`, and `bool` are one line each.

```python
def _promote(a, b):
    return max(a, b, key=lambda d: (d.category, d.itemsize))

def result_type(*operands):
    groups = [None, None, None]
    for operand in operands:
        if isinstance(operand, Tensor):
            group, dtype = (0 if operand.ndim > 0 else 1), operand.dtype
        else:
            group, dtype = 2, _scalar_dtype(operand)
        groups[group] = dtype if groups[group] is None else _promote(groups[group], dtype)
    result = None
    for dtype in groups:
        if dtype is None:
            continue
        if result is None or dtype.category > result.category:
            result = dtype
    return result
```

The key of `_promote` is the chain of the statement written as a tuple. The first loop fills three slots. The second walks them in order with a strict comparison of categories, which is the whole difference between the groups: `>` and not `>=`, and `category` and not the tuple.

## Common mistakes

- **Promotion by item size first** (`promote_by_item_size`). "The larger type wins" gives int64 for int64 with float32, and every mixed operation then truncates its floats.
- **int64 with float32 as float64** (`int_with_float32_gives_float64`). The reasoning is sound, since float32 cannot hold every int64, and it is not PyTorch's rule. PyTorch accepts the loss of precision and keeps the default float.
- **0-d tensors promoted with the rest** (`zero_dim_widens`). With two groups, a float64 loss weight widens the float32 tensor it multiplies. The first public case has this pair.
- **A Python float as float64** (`float_scalar_widens`). A Python float is a double in memory. As an operand it has the default dtype, float32, and it does not widen within its category either.
- **A scalar that never changes the dtype** (`scalar_never_changes`). The opposite mistake: an int64 tensor times `2.5` must become float32, because the category is higher.
- **Folding operands pairwise** (`groups_fold_in_order`). `result_type(result_type(a, b), c)` cannot be written at all with dtypes, and a fold that carries the group along still gets `(0-d float32, int64 with axes, 0-d float64)` wrong: the two 0-d tensors must be promoted with each other to float64 before the int64 tensor is compared with them.
- **Rounding where a cast truncates** (`to_rounds_floats`). `-1.7` becomes `-1` and `2.9` becomes `2`. A `to` that converts the elements itself has to get this right, and a `to` that leaves it to the kernel cannot get it wrong.
- **A copy for the same dtype** (`to_same_dtype_copies`). PyTorch returns the tensor itself, and code relies on `x.float()` being free for a float32 tensor.
- **Reading the elements** (`to_reads_elements`). `dd.tensor(self.tolist(), dtype=target)` has the right values on every device and makes one device call per element. On the counting device that is 18 reads where one `copy` is expected.
- **The default device** (`to_default_device`). Allocating the result without `device=` puts it on the python device. Nothing shows until the tensor lives elsewhere, and then the result of a cast is on another device than its source.
- **`float()` that keeps float64** (`float_keeps_float64`). "It is already a float" skips the rounding. `0.1` in float64 and `0.1` rounded to float32 differ in the ninth digit, and a float32 model fed float64 inputs computes in float64 from there on.
- **The device path answered early** (`to_device_path_returns_self`). Returning `self` for a target that is not a dtype looks harmless and hides the missing lesson. The statement asks for `NotImplementedError` on that line.

## Complexity

`result_type` is $O(k)$ for $k$ operands and reads no element. `to` with another dtype is one kernel call of $O(n)$ and $n$ new cells. With the same dtype it is free.

## In the wild

Put your `result_type` beside PyTorch's, in `aten/src/ATen/native/TypeProperties.cpp`.

- **The same.** PyTorch keeps a `ResultTypeState` with three fields, `dimResult`, `zeroResult`, and `wrappedResult`. `update_result_type_state` puts a tensor with `dim() > 0` into the first, a 0-d tensor into the second, and a number into the third, promoting within the field, and it maps a floating-point number to the default dtype first. `result_type` then combines the three with `combine_categories`, in that order of priority: the lower one wins only when its category is higher. Those are your three slots and your walk. PyTorch's documentation states the same rule in words under "type promotion": a 0-d tensor or a scalar of a higher category than the dimensioned operands promotes to a type that holds the operands of that category.
- **Different.** Your `_promote` is a comparison of two small tuples, which works because four dtypes form a chain. PyTorch has more than a dozen dtypes that do not: uint8 and int8 promote to int16, which is neither of them. Its `promoteTypes` in `c10/core/ScalarType.cpp` is a lookup in a table, `_promoteTypesLookup`, with one row and one column per dtype. The entry for int64 and float32 is float32, as in your chain.

One more difference is a setting: the dtype of a Python float is `torch.get_default_dtype()`, which a program can change. In `dyad` it is float32 always.
