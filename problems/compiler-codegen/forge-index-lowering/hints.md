Start with `lower_broadcast_view`: if `src_view.shape == target_shape` return it directly; otherwise call `src_view.compose_expand(target_shape)`, which validates broadcast compatibility and assigns stride `0` to every broadcast axis.

---

In `lower_index_expr`, handle the fast paths first: return `f"{view.offset}u"` when `view.numel <= 1 or not view.shape`, and collapse contiguous views (both `view.is_contiguous()` and `c = view.coalesce_axes(); c.is_contiguous()`) to `linear_var` or `f"({c.offset}u + {linear_var})"`.

---

For a non-contiguous coalesced view `c`, precompute `tails[d]` (product of sizes after axis `d`) and `heads[d]` (product of sizes before axis `d`). Skip any axis with `size <= 1 or stride == 0`. For each remaining axis, choose the simplest coordinate form among `linear_var` (`head == 1 and tail == 1`), `({linear_var} / {tail}u)` (`head == 1`), `({linear_var} % {size}u)` (`tail == 1`), or `(({linear_var} / {tail}u) % {size}u)`, and multiply by `{stride}u` only when `stride != 1`.

---

In `eval_index_expr`, strip WGSL `u` suffixes with `re.sub(r"\b(\d+)u\b", r"\1", expr)` and replace `/` with `//`, then parse with `ast.parse(..., mode="eval")`. Walk the AST recursively, accepting only `ast.Expression`, integer `ast.Constant`, `ast.Name` matching `linear_var`, and `ast.BinOp` over `Add`, `Sub`, `Mult`, `FloorDiv`, and `Mod`; raise `ValueError` on any other node.
