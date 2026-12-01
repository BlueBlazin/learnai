# BUG: CrossEntropyBackward computes raw dyad .data math, breaking differentiability under _grad_enabled=True.
# ruff: noqa: F821


class CrossEntropyBackward(Node):
    def apply(self, grad):
        (logits,) = self.saved_tensors
        vocab = logits.shape[-1]
        flat_logits = logits.data.reshape(-1, vocab)
        flat_targets = self.targets_data.reshape(-1)
        n = flat_targets.numel()
        probs = (flat_logits - flat_logits.logsumexp(dim=1, keepdim=True)).exp()
        one_hot_dd = dd.zeros((n, vocab), dtype=logits.dtype, device=logits.device)
        one_hot_dd.scatter_(1, flat_targets.unsqueeze(1), 1.0)
        g_flat = (probs - one_hot_dd) * (grad.data / n)
        return (Tensor(g_flat.reshape(logits.shape), requires_grad=False),)
