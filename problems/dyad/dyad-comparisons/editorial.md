## The idea

The elementwise path has two dtypes in it that the previous lesson never had to tell apart: the dtype the operands are cast to, and the dtype of the buffer the kernel writes into. For `+` they are equal. A comparison keeps the first and sets the second to bool. A logical operation sets both to bool. Nothing else in the path changes, and the device changes not at all: the kernel calls a function and stores what it returns, and `operator.lt` returns a `bool` that a bool cell stores as 1 or 0.

The invariant: the operands of a comparison are numbers in one promoted dtype, and the operands of a logical operation are truth values. Mixing the two up is the only real mistake available here.

## Reference solution (Python)

The two lines of `_binary_op`:

```python
dtype = out_dtype = result_type(a, b)
if op in _COMPARISONS:
    out_dtype = bool
if op in _LOGICAL:
    dtype = out_dtype = bool
```

The operands are then cast with `x.to(dtype)` as before, so for a logical operation the cast to bool is one `copy` kernel call per operand that is not bool already, and the function the kernel applies sees only 0 and 1.

```python
def __eq__(self, other):
    return _binary_op("eq", self, other)

def logical_not(self):
    return _unary_op("logical_not", self.to(bool))

def logical_and(self, other):
    if not isinstance(other, Tensor):
        raise TypeError("logical_and(): argument 'other' must be Tensor")
    return _binary_op("logical_and", self, other)

def __and__(self, other):
    return _mask_op("logical_and", self, other)

def _mask_op(op, a, b):
    operands = (a,) if op == "logical_not" else (a, b)
    if not all(isinstance(x, (Tensor, int, float)) for x in operands):
        return NotImplemented
    dtype = result_type(*operands)
    if dtype.is_floating_point:
        if op == "logical_not":
            raise TypeError("~ (operator.invert) is only implemented on integer and Boolean-type tensors")
        raise NotImplementedError(f"{_BITWISE[op]} is not implemented for {dtype.name}")
    if dtype is int64:
        op = _BITWISE[op]
    return _unary_op(op, a) if len(operands) == 1 else _binary_op(op, a, b)
```

`_mask_op` computes nothing. It asks `result_type` which dtype the operation would run in and picks the kernel operation from that: the logical one for bool, the bitwise one for int64, none for floats. `_binary_op` then treats `bitwise_and` as it treats `add`: operands cast to the result type, result in the same dtype. A Python `bool` beside a mask stays in bool, and a Python `int` beside a mask promotes to int64, so `mask & 1` is an integer.

The check in `logical_and` has to be made in the method: `_binary_op` takes numbers, because `x == 2` needs them.

`_unary_op` allocates its result with the dtype of the tensor it gets, so handing it a bool tensor is what makes the result bool. `_binary_op` still returns `NotImplemented` for an operand that is not a tensor or a number, and for `==` that is the whole treatment of `x == None`: Python asks the other operand, which declines too, and falls back to comparing identities.

## Common mistakes

- **Operands of a comparison cast to bool** (`comparison_casts_to_bool`). "The result is bool" is taken to mean "it all happens in bool". Then `2 == True` is true and `0.5 < 1` is false. The intuition check has this pair.
- **A result in the promoted dtype** (`comparison_returns_numbers`). The values are right, as zeros and ones in float32 or int64. Everything that later asks for a bool mask refuses the result.
- **Logical operations without the cast** (`logical_is_bitwise`). The functions behind the logical names are Python's `&`, `|`, and `^`, which are bitwise on integers: `2 & 1` is 0. They are only logical on 0 and 1, which is what the cast provides. On floats they raise. This is also why one Python function serves `logical_and` and `bitwise_and`: the two names differ in the cast before the kernel, not in the kernel.
- **`logical_not` in the dtype of the tensor** (`logical_not_keeps_dtype`). Without the cast the kernel stores `True` into a float32 cell as 1.0.
- **`logical_not` as `self == 0`** (`logical_not_by_comparison`). Right values, through a binary kernel and an uploaded zero. The statement asks for the unary operation, and the counting device sees the difference.
- **`<` as `<=`** (`lt_is_le`). A typo in the name of the operation shows only where elements are equal.
- **`&` as the logical operation** (`and_is_logical_on_integers`, `mask_dtype_from_left_only`). Forwarding `x & y` straight to `logical_and` gives truth values for integers where PyTorch gives bits. Choosing by the left operand alone does the same to `mask & i`. Both operands decide, through `result_type`.
- **The bitwise operation on bools** (`mask_bitwise_on_bools`). Python's `~True` is `-2`: `bool` is an `int` there. A bool cell cannot hold it, and `~mask` fails in the kernel. Bools take the logical operation.
- **Floats let through** (`mask_takes_floats`). Without the float branch `f & g` returns a logical answer where PyTorch has no kernel and raises.
- **Python numbers declined** (`mask_refuses_python_numbers`). `mask & True` and `x | 3` are valid in PyTorch. Only an operand that is neither a tensor nor a number gets `NotImplemented`.
- **A logical method that takes numbers** (`logical_and_takes_numbers`). `_binary_op` would happily compute `x.logical_and(2)`. PyTorch's method takes a tensor and raises `TypeError` for anything else.
- **`==` that raises for other types** (`eq_raises_on_other_types`). `x == None` and `x in some_list` are everywhere in Python code. They must give `False`, which is what `NotImplemented` produces.

## Complexity

One kernel call of $O(n)$ and $n$ bool cells, one byte each. A logical operation on operands that are not bool costs one more $O(m)$ copy per operand.

## In the wild

Put your two lines beside `set_up_comparison_op_config` in PyTorch's `aten/src/ATen/TensorIterator.cpp`, which `TensorIteratorBase::build_comparison_op` calls.

- **The same.** An arithmetic operator is configured with `promote_inputs_to_common_dtype(true)` and `cast_common_dtype_to_outputs(true)`: operands and result share the promoted dtype. The comparison configuration keeps `promote_inputs_to_common_dtype(true)` and, when no output tensor is given, calls `declare_static_dtype(kBool)`. Those are your two dtypes. The cast is the same too: on the CPU, `compute_types` replaces an input whose dtype is not the common one with `op.tensor().to(common_dtype_)`, under the comment "Promotes inputs by creating temporaries of the correct dtype". That is your `x.to(dtype)`.
- **Different.** `dyad` looks at the type of the other operand first and returns `NotImplemented`. PyTorch tries the call. In `tools/autograd/templates/python_variable_methods.cpp` the methods `__eq__`, `__lt__`, `__add__`, and the others are registered through a wrapper, `TypeError_to_NotImplemented_`, which runs the real function and, when its argument parser raises `TypeError`, clears the error and returns `NotImplemented`. `x == None` is `False` in both libraries for the same reason, reached from opposite ends.

`&`, `|`, `^`, and `~` are operations of their own in PyTorch (`bitwise_and` and the others). On bools they give the logical result. For floats there is no kernel, and the error says so: `"bitwise_and_cpu" not implemented for 'Float'`. Your `_mask_op` makes the same choice by dtype in the front end.
