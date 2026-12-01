Start with the two elementwise activations, `tanh` and `sigmoid`. For stability on `sigmoid`, ask why both $1 / (1 + e^{-x})$ and $e^x / (1 + e^x)$ overflow on opposite halves of the real line — and how splitting on the sign of $x$ lets every exponential take a non-positive argument ($-|x| \le 0$).

---

Look at what each backward node should save via `save_for_backward`. Both activation derivatives are polynomials in the forward output $y$ ($1 - y^2$ and $y(1 - y)$), and `log_softmax`'s derivative uses only the saved log-probabilities $y$. Save the **live** `Tensor` (never a detached copy) so calling `apply` under `_grad_enabled = True` stays differentiable even when the upstream gradient itself does not require grad.

---

For the two log-space reductions (`LogSumExpBackward` and `LogSoftmaxBackward`), pay close attention to axis normalization and shape alignment. Normalize `dim` in forward (remembering 0-D tensors for `log_softmax`), and in `LogSumExpBackward` expand **both** `grad` and the saved output back to the input shape before exponentiating their difference — notice that $x - \mathrm{logsumexp}(x)$ is always $\le 0$, so its exponential stays safely in $[0, 1]$.

---

For `cross_entropy` and `CrossEntropyBackward`, validate all input invariants first (rank $\ge 1$, non-empty vocabulary, `int64` targets matching the leading dimensions, non-empty targets), then flatten arbitrary leading dimensions into a single batch axis $N$ so 1-D, 2-D, and 3-D logits share one implementation. In backward, compute probabilities with differentiable `nabla` ops, subtract a non-differentiable one-hot tensor, scale by the upstream gradient divided by $N$ (never assume the upstream gradient is `1`), and reshape back to the original logits shape.
