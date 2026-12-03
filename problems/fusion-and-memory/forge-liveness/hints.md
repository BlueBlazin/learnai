Start with `resolve_buffer_root(graph, name)`. Loop from `cur = name`: if `"view_root"` is in `graph.nodes[cur].attrs`, return `str(node.attrs["view_root"])` immediately; if `node.op in VIEW_OPS`, follow `cur = node.inputs[0]`; otherwise return `cur`.

---

In `compute_liveness(plan)`, track two dicts `birth` and `death` keyed by root buffer name. Seed `birth[inp] = 0` and `death[inp] = 0` for every non-weight input in `graph.inputs`, then walk `for step, kernel in enumerate(plan.kernels):` resolving every `kernel.inputs` and `kernel.outputs` name through `resolve_buffer_root`. Skip any root whose node has `is_weight=True` or `op == "const"`.

---

After the kernel loop, iterate over `plan.outputs`: resolve each output through `resolve_buffer_root`, skip weights and constants, set `birth.setdefault(root, 0)`, and set `death[root] = len(plan.kernels)`. Build `LiveInterval` objects sorted by `(birth[name], name)`.

---

In `peak_live_bytes(intervals)`, return `0` for an empty list. Because intervals are closed `[birth, death]`, a buffer is live at step `t` when `iv.birth <= t <= iv.death`. Sum `iv.nbytes` at every step `t` from `0` to `max(iv.death for iv in intervals)` (or use a sweep line with `+nbytes` at `birth` and `-nbytes` at `death + 1`) and return the maximum.
