Every operation in Tensor Foundations follows a small set of structural rules. Once you picture a tensor as a flat buffer paired with a shape and strides, broadcasting, reshaping, indexing, gather, scatter, and masking stop feeling like separate APIs to memorize.

## 1. Row-major memory, reshape, and transpose

A tensor stores its elements in one flat list in **row-major** order, where the last axis changes fastest. For shape `(2, 3)`, the flat buffer `[0, 1, 2, 3, 4, 5]` reads as `[[0, 1, 2], [3, 4, 5]]`.

![Reshape keeps flat row-major order intact while transpose changes how memory is traversed.](interactive:reshape-strides)

- **`reshape`** keeps the flat element order fixed and only redraws axis boundaries. It can split one axis (`(6,) -> (2, 3)`) or merge neighboring axes (`(2, 3) -> (6,)`), and nothing else.
- **`transpose` and `permute`** reorder the axes, changing which index moves fastest and therefore changing the row-major reading order.

Every complex rearrangement uses the same three steps: **split** the axes you need with `reshape`, **reorder** axes with `permute`/`transpose` so the axes to merge sit side by side, and **merge** them with `reshape`.

| operation | changes flat order? | safe check |
|---|---|---|
| `reshape` | no | only splits one axis or merges adjacent axes |
| `transpose` / `permute` | yes (new traversal order) | check that target neighbors are adjacent before merging |
| `stack(..., axis=-1)` | interleaves inputs into pairs | last axis cycles through the stacked inputs fastest |

## 2. Right-aligned broadcasting and `None`

Two tensors broadcast when their shapes, **aligned from the right**, match at every position or have size 1. Missing axes on the left count as size 1. Every size-1 axis repeats virtually to match its partner.

![Shapes align from the right, left-pad with implicit 1s, and stretch size-1 axes.](interactive:broadcast-align)

- Insert a size-1 axis anywhere with `None`: `v[:, None]` turns `(n,)` into `(n, 1)`, and `s[:, None, None]` turns `(B,)` into `(B, 1, 1)`.
- Keep reduced axes in place with `keepdim=True` (PyTorch) or `keepdims=True` (JAX, MLX) so dividing `x / x.sum(...)` broadcasts back along the exact reduced axis.
- Never call bare `squeeze()`. It drops every size-1 axis at runtime, silently breaking batch size `B = 1`. Always name the axis (`squeeze(1)`), or remove it by integer indexing (`x[:, -1]`).

> [!WARNING]
> Broadcasting checks sizes, not axis meanings. If `(B,)` right-aligns against `(B, T, D)` and `B == D`, the multiply runs without error and scales features instead of batch items.

## 3. Views vs. copies: expand, interleave, and tile

Enlarging an axis has two distinct element orders and two distinct memory behaviors. For `[a, b]` repeated twice:

![Interleave and tile allocate four copied cells, while expand builds a stride-0 view that aliases the same two stored cells.](assets/repeat-vs-tile.svg)

| pattern | result | PyTorch | JAX / MLX |
|---|---|---|---|
| interleave each item | `[a, a, b, b]` | `x.repeat_interleave(2, dim=d)` | `repeat(x, 2, axis=d)` |
| tile whole axis | `[a, b, a, b]` | `x.repeat(*reps)` / `torch.tile` | `tile(x, reps)` |
| stretch size-1 axis | zero-copy view (PyTorch) | `x.expand(*sizes)` | `broadcast_to(x, shape)` |

`repeat` means **tile** in PyTorch, but **interleave** in JAX, MLX, and NumPy. Both layouts also come from one rule: insert a `None` axis **after** the target axis and `expand` + `reshape` to interleave, or insert `None` **before** it to tile.

In PyTorch, `expand` sets stride `0` and allocates no memory, so in-place writes alias across every repeated copy. Call `.clone()` before mutating an expanded tensor.

## 4. Advanced indexing as one unified rule

When you index multiple axes with integer tensors, as in `x[i, j]`, there are no separate "pair" and "block" modes. Every framework runs the same two steps:

1. **Broadcast** all integer index tensors together to one common shape `S`.
2. **Zip** their coordinates at every position `s` in `S`, reading `out[s] = x[i[s], j[s]]`.

![Paired, outer-block, slice, and per-row indexing all follow broadcast-then-zip.](interactive:indexing-modes)

Any unindexed trailing axis stays intact. Any slice `:` keeps that axis whole and applies the index tensor to every slice.

| expression | index shapes | output shape | meaning |
|---|---|---|---|
| `x[r, c]` | `(N,)`, `(N,)` | `(N,)` | `N` paired lookups `(r[n], c[n])` |
| `x[r[:, None], c[None, :]]` | `(R, 1)`, `(1, C)` | `(R, C)` | every row in `r` crossed with every col in `c` |
| `x[arange(B)[:, None], cols]` | `(B, 1)`, `(B, K)` | `(B, K, ...)` | `K` per-row lookups for each batch row `b` |
| `x[:, cols]` | slice, `(B, K)` | `(B, B, K, ...)` | wrong for per-row selection: applies all of `cols` to every row |

## 5. Gather and scatter symmetry

Gather and scatter are exact inverses along one named axis `dim`. For a 2D tensor along axis 1:

- **Gather (read):** `out[i, j] = input[i, index[i, j]]` (index on the right-hand side).
- **Scatter (write):** `out[i, index[i, j]] = src[i, j]` (index on the left-hand side).

![Gather reads from the indexed position while scatter writes into it.](interactive:gather-scatter)

Both require `index` to have the **same number of axes** as the data tensor. Three details separate clean code from silent bugs:

- **Broadcasting in gather:** JAX and MLX `take_along_axis` broadcast size-1 axes of `index` across data axes (such as feature axis `D`). PyTorch `torch.gather` does **not** broadcast; you must call `.expand(...)` on the index first.
- **Duplicate destinations in scatter:** Setting writes (`scatter`, `put_along_axis`, `.at[...].set`, and even `x[r, c] += 1`) overwrite colliding targets and drop duplicates. Use accumulating writes (`scatter_add` in PyTorch, `.at[...].add` in JAX and MLX) whenever indices can repeat.
- **No in-place mutation of inputs:** Prefer out-of-place `scatter`, `put_along_axis`, or `.at[...]` so caller tensors remain intact.

## 6. Masks without arithmetic and running state

A boolean mask says which entries belong to a computation. Masked-out slots in real inference buffers often hold `inf`, `-inf`, or `NaN`.

![Top: selecting with where drops inf cleanly while multiplication produces NaN. Bottom: cumsum over EOS flags builds a prefix mask in one scan.](assets/mask-and-cumsum.svg)

- **Select, never multiply:** `0 * inf` and `0 * NaN` both produce `NaN`. Use `where(mask, x, fill)` so unchosen entries never enter arithmetic.
- **Use the reduction's identity as `fill`:** fill with `0.0` before `sum` or `mean` (and clamp the count denominator with `max(count, 1)` to avoid `0 / 0`), and fill with `-inf` before `max` or `softmax`.
- **Turn sequential state into `cumsum`:** Many prefix problems (causal segment IDs, running token budgets, first-occurrence masks, top-p cumulative probability cutoffs) replace Python loops with a single `cumsum` followed by an elementwise comparison.
