## The idea

Every piece built across `nabla` composes without a single line of hand-written backward code:

1. **`rnn_forward` builds the unrolled BPTT graph automatically.** At each step $t = 0, \dots, T - 1$, `E[tokens_dd[:, step]]` creates an `IndexBackward` node (accumulating gradients across repeated token IDs), `x @ W + h @ U + b` chains `MatmulBackward` and `AddBackward` (with central `sum_to_size` un-broadcasting for biases `b` and `c`), and `.tanh()` attaches `TanhBackward`. Threading `h` from step $t - 1$ to step $t$ links the recurrent chain, and `stack(steps, dim=1)` joins the $T$ logit projections under one `StackBackward` node.
2. **`rnn_loss` attaches the cross-entropy root.** Calling `cross_entropy(logits, targets)` computes the exact mean negative log-likelihood over all $B \cdot T$ positions and attaches `CrossEntropyBackward`. Calling `loss.backward()` then traverses the entire unrolled DAG in reverse topological order, accumulating parameter gradients across all $T$ steps in each leaf's `AccumulateGrad` sink.
3. **`train_rnn_sgd` performs graph-free in-place parameter updates.** Before each step, setting `p.grad = None` clears stale gradients from the previous iteration (since `AccumulateGrad` sums across calls). After `loss.backward()`, mutating `p.data.sub_(p.grad.data * lr)` updates the underlying `dyad` storage directly: it avoids creating a new non-leaf tensor (which would break `.grad` on the next step and leak the graph across iterations) and remains valid once `nabla-internals` introduces version-counter checks forbidding in-place `nabla.Tensor` writes on grad-requiring leaves.

## Reference solution (Python)

```python
def rnn_forward(tokens, h0, params):
    tokens_dd = tokens.data if isinstance(tokens, Tensor) else tokens
    E, W, U, b, V, c = (params[k] for k in ("E", "W", "U", "b", "V", "c"))
    h = h0
    steps = []
    for step in range(tokens_dd.shape[1]):
        x = E[tokens_dd[:, step]]
        h = (x @ W + h @ U + b).tanh()
        steps.append(h @ V + c)
    return stack(steps, dim=1), h


def rnn_loss(tokens, targets, h0, params):
    logits, h_last = rnn_forward(tokens, h0, params)
    return cross_entropy(logits, targets), h_last


def train_rnn_sgd(params, tokens, targets, *, steps, lr=0.1):
    if steps < 0:
        raise ValueError(f"steps must be non-negative, got {steps}")
    tokens_dd = tokens.data if isinstance(tokens, Tensor) else tokens
    B = tokens_dd.shape[0]
    H = params["U"].shape[0]
    dtype = params["U"].dtype
    device = params["U"].device
    losses = []
    for _ in range(steps):
        for p in params.values():
            p.grad = None
        h0 = zeros((B, H), dtype=dtype, device=device)
        loss, _ = rnn_loss(tokens_dd, targets, h0, params)
        losses.append(loss.item())
        loss.backward()
        for p in params.values():
            p.data.sub_(p.grad.data * lr)
    return losses
```

## Common mistakes

- **Omitting `.tanh()` in the recurrent update** (`forgets_tanh`): turns the recurrence into a linear map, producing wrong logits and gradients.
- **Dropping the `h @ U` recurrent term** (`drops_recurrent_term`): breaks temporal dependence across steps, zeroing `U.grad` and `h0.grad` and preventing memorization of sequences with repeated tokens.
- **Stacking step logits along `dim=0` instead of `dim=1`** (`stacks_wrong_dim`): produces shape `(T, B, V)` instead of `(B, T, V)`, misaligning logits with `(B, T)` targets.
- **Returning `-cross_entropy(logits, targets)`** (`wrong_loss_sign`): negates both the loss and every gradient, driving gradient descent uphill.
- **Forgetting to reset `p.grad = None` between SGD iterations** (`forgets_zero_grad`): accumulates stale gradients from earlier steps into later updates, diverging from true SGD from step 2 onward.
- **Stepping in the `+lr` direction instead of `-lr`** (`steps_positive_lr`): performs gradient ascent instead of descent so the loss increases.
- **Rebinding `params[k] = p - p.grad * lr`** (`rebinds_param_non_leaf`): replaces leaf parameters with non-leaf tensors backed by `SubBackward`, causing step 2's `loss.backward()` to leave `p.grad` as `None`.
- **Recording the loss after updating parameters instead of before** (`records_post_update_loss`): shifts every entry of `losses` by one update so `losses[0]` no longer matches the initial pre-update loss.
- **Importing a forbidden library** (`uses_torch`): violates the module constraint against NumPy, PyTorch, and other autodiff libraries.

## Complexity

Each forward and backward pass over a batch of size $B$, length $T$, embedding width $D$, hidden width $H$, and vocabulary $V$ costs $O(B T (D H + H^2 + H V))$ multiply-adds and stores $O(T)$ step nodes and activations (`x_t`, `h_t`, `logits_t`) in the graph until `backward()` completes.

## In the wild

Compare the ~20 lines of `rnn_forward` + `rnn_loss` here against two landmarks:

- **Versus `backprop-by-hand`:** in `backprop-by-hand`, the exact same tanh RNN required roughly 100 lines of manual forward caches and hand-derived backward passes (`affine_backward`, `rnn_step_backward`, `softmax_cross_entropy_backward`, and the unrolled `bptt` loop with explicit `np.add.at` and `dh_next` accumulation). Here `nabla` reproduces every one of those gradients to float64 precision (`< 1e-9`) from the forward equations alone.
- **Versus PyTorch 2.15:** PyTorch's `torch.nn.RNN` (`torch/nn/modules/rnn.py`) paired with `torch.nn.functional.cross_entropy` (`torch/nn/functional.py`) and `loss.backward()` follows the exact same user-facing contract: the model writes only the forward computation, autograd builds the unrolled graph, and the optimizer updates parameters with gradient tracking disabled (`with torch.no_grad(): p.sub_(p.grad, alpha=lr)` and `optimizer.zero_grad(set_to_none=True)`).
- **Different.** Under the hood, `torch.nn.RNN` dispatches through `_VF.rnn_tanh`. On accelerated backends (cuDNN, MKL-DNN, and MIOpen), it runs all $T$ steps in a single fused native call backed by one `CudnnRnnBackward0`, `MkldnnRnnLayerBackward0`, or `MiopenRnnBackward0` node; on standard CPU ATen, it unrolls per-step autograd nodes inside C++ rather than in a Python loop. In `nabla-internals`, you will replace the naive topological walk with PyTorch's ready queue, add `no_grad` / `Parameter` / `SGD` / `Adam`, and drop in a GRU and an LSTM using this exact forward-only workflow.
