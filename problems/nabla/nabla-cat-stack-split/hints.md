Look at the duality between the four operations: `CatBackward` splits along `self.dim` using the saved per-input sizes along `dim`, `StackBackward` unbinds along `self.dim`, `SplitBackward` concatenates along `self.dim`, and `UnbindBackward` stacks along `self.dim`. Writing each `apply` in terms of differentiable `nabla` operations (`split`, `unbind`, `cat`, `stack`) handles `_grad_enabled = True` automatically.

---

In `CatBackward` and `StackBackward`, record `next_edges` and `input_metadata` for **every** tensor in `tensors` in order (including tensors with `requires_grad=False`). Why? Because `_make_edge` puts `Edge(None, 0)` in non-grad slots, and the engine zips `node.next_edges` against the full tuple returned by `apply(grad)`.

---

In `Tensor.split` and `Tensor.unbind`, construct **one** `SplitBackward` or `UnbindBackward` node with `num_inputs = len(pieces_data)` and pass that same node object to every output `Tensor` with `output_nr = i` (`0, 1, ..., len(pieces_data) - 1`).

---

In `SplitBackward.apply(*grad_outputs)` and `UnbindBackward.apply(*grad_outputs)`, any unused output piece arrives as `None` in `grad_outputs`. Replace every `None` slot with `zeros(shape, dtype=self.dtype, device=self.device)` using the saved `piece_shapes` before calling `cat` or `stack`.
