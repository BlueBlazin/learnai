Think of the backward graph as a directed acyclic graph where edges point from each consumer node to its inputs. Reversing a post-order depth-first traversal places every consumer strictly before all of its inputs; drive the traversal with an explicit stack rather than recursion so graphs deeper than Python's call-stack limit still work.

---

Think carefully about why each node's gradient buffer holds one slot per `node.num_inputs` indexed by `edge.input_nr`, rather than a single tensor per node. Single-output ops always have `num_inputs == 1` and `input_nr == 0`, while multi-output ops (such as `split` and `unbind` later) share one node across multiple output indices.

---

To write iterative post-order DFS without recursion, push each node onto the stack in two phases: an unexpanded visit that marks the node visited, re-pushes it as ready to emit, and pushes any unvisited non-`None` children, followed by an emit phase that appends the node to the post-order list. Remember to re-check membership in the visited set when popping an unexpanded node, since two branches of a diamond can push the same node before either is processed. During the backward pass, both root seeding and edge forwarding must accumulate into a slot by adding whenever a tensor is already present rather than overwriting it.

---

Check three edge cases in `Engine._run_topo`: keep the `_grad_enabled` disable-and-restore guard inside a `try`/`finally` block (just like `_run_chain`), skip calling `apply` on a node only when every one of its input slots is `None`, and raise `NotImplementedError` before forwarding an input gradient whenever its shape does not match the corresponding entry in `node.input_metadata`.
