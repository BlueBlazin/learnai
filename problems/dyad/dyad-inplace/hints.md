Put `_binary_op` beside the stub of `_inplace_op` and go through it line by line. For each line ask whether it still applies when the result has to land in the cells of `t`. Three of them change: the dtype the kernel computes in, the shape both operands are brought to, and the record that is passed as the destination.

---

The dtype question has two parts, and they must not be merged. First: what would this operation compute in out of place, and may a result of that type go into `t`? Only categories are compared, so a float64 result may go into float32 cells. Second, once the answer is yes: the kernel needs two operands of one dtype, and the destination is one of them, so there is only one dtype the other operand can be cast to.

---

`x.add_(y)` must refuse a `y` that would make `x` bigger. `broadcast_shapes` tells you the shape the two would have out of place. Compare it with the shape `x` has. After that, `expand` is the right tool for `y` alone.

---

For `x += y`, Python evaluates `x = x.__iadd__(y)`. Whatever your method returns is what the name refers to afterwards. `fill_`, `copy_`, and `add_` should return the same thing for the same reason: `x.zero_().add_(1)` is a common way to write two operations.

---

Count the places where `_version` is raised and make sure each operation passes exactly one of them. `x[1:] = y` is one operation for the caller, and in your code it ends in one call of `copy_` or `fill_`: `_copy_to` only decides which of the two, and what `copy_` is handed. A refused operation must pass none, so every check has to come before the kernel call and before the count.
