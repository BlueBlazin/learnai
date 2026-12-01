# BUG: CrossEntropyBackward forgets to divide the gradient by N (the number of target positions).
# ruff: noqa: F821


class CrossEntropyBackward(Node):
    def apply(self, grad):
        (logits,) = self.saved_tensors
        vocab = logits.shape[-1]
        flat_logits = logits.reshape(-1, vocab)
        flat_targets = self.targets_data.reshape(-1)
        n = flat_targets.numel()
        probs = log_softmax(flat_logits, dim=-1).exp()
        one_hot_dd = dd.zeros((n, vocab), dtype=logits.dtype, device=logits.device)
        one_hot_dd.scatter_(1, flat_targets.unsqueeze(1), 1.0)
        one_hot = Tensor(one_hot_dd, requires_grad=False)
        g_flat = (probs - one_hot) * grad
        return (g_flat.reshape(logits.shape),)
