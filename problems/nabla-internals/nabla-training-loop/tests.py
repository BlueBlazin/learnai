"""Tests for nabla-training-loop, a lesson of the chain `nabla`."""

import math
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import dyad as dd
from learnai.judge import case, check
from learnai.kit import dyadcheck as dc


def _assert_close_torch(got, expected_torch, label, *, rtol=1e-9, atol=1e-9):
    """Compare a nabla.Tensor against a torch.Tensor."""
    check.that(got is not None, f"{label}: expected a Tensor, got None")
    check.equal(got.shape, tuple(expected_torch.shape), label=f"{label} shape")
    got_arr = np.asarray(got.tolist(), dtype=np.float64)
    exp_arr = expected_torch.detach().cpu().numpy().astype(np.float64)
    check.allclose(got_arr, exp_arr, rtol=rtol, atol=atol, label=label)


def _mirror_rnn_in_torch(model_nb, V, D, H, dtype=torch.float64):
    """Build PyTorch submodules with exact copies of RNNLanguageModel weights."""
    emb = nn.Embedding(V, D, dtype=dtype)
    i2h = nn.Linear(D, H, bias=True, dtype=dtype)
    h2h = nn.Linear(H, H, bias=False, dtype=dtype)
    head = nn.Linear(H, V, bias=True, dtype=dtype)
    with torch.no_grad():
        emb.weight.copy_(torch.tensor(model_nb.embed.weight.tolist(), dtype=dtype))
        i2h.weight.copy_(torch.tensor(model_nb.i2h.weight.tolist(), dtype=dtype))
        i2h.bias.copy_(torch.tensor(model_nb.i2h.bias.tolist(), dtype=dtype))
        h2h.weight.copy_(torch.tensor(model_nb.h2h.weight.tolist(), dtype=dtype))
        head.weight.copy_(torch.tensor(model_nb.head.weight.tolist(), dtype=dtype))
        head.bias.copy_(torch.tensor(model_nb.head.bias.tolist(), dtype=dtype))
    return emb, i2h, h2h, head


@case("worked examples: global clip_grad_norm_ and 3-chunk truncated BPTT vs PyTorch", public=True)
def worked_examples(ctx):
    nb = ctx.solution

    # 1. Global norm clipping: [3, 4] and [12] -> global norm 13.0, clipped to max_norm=6.5.
    p1 = nb.Parameter(dd.tensor([0.0, 0.0], dtype=dd.float64))
    p2 = nb.Parameter(dd.tensor([0.0], dtype=dd.float64))
    p1.grad = nb.tensor([3.0, 4.0], dtype=dd.float64)
    p2.grad = nb.tensor([12.0], dtype=dd.float64)
    p1_storage = p1.grad.data._storage

    p1t = nn.Parameter(torch.tensor([0.0, 0.0], dtype=torch.float64))
    p2t = nn.Parameter(torch.tensor([0.0], dtype=torch.float64))
    p1t.grad = torch.tensor([3.0, 4.0], dtype=torch.float64)
    p2t.grad = torch.tensor([12.0], dtype=torch.float64)

    norm_nb = nb.clip_grad_norm_([p1, p2], max_norm=6.5)
    norm_pt = torch.nn.utils.clip_grad_norm_([p1t, p2t], max_norm=6.5).item()
    check.that(isinstance(norm_nb, float), f"clip_grad_norm_ must return float, got {type(norm_nb).__name__}")
    check.that(
        math.isclose(norm_nb, norm_pt, rel_tol=1e-9, abs_tol=1e-9),
        f"returned pre-clip norm: expected {norm_pt}, got {norm_nb}",
    )
    check.that(p1.grad.data._storage is p1_storage, "clip_grad_norm_ must scale gradients in place")
    _assert_close_torch(p1.grad, p1t.grad, "clipped p1.grad (must scale by global norm, not per-param norm)")
    _assert_close_torch(p2.grad, p2t.grad, "clipped p2.grad")

    # 2. 3-chunk truncated BPTT step-for-step match against PyTorch 2.15.
    V, D, H = 5, 4, 6
    model = nb.RNNLanguageModel(V, D, H, generator=random.Random(19), dtype=dd.float64)
    emb_pt, i2h_pt, h2h_pt, head_pt = _mirror_rnn_in_torch(model, V, D, H)
    chunks = [
        (nb.tensor([[0, 1, 2, 3]], dtype=dd.int64), nb.tensor([[1, 2, 3, 4]], dtype=dd.int64)),
        (nb.tensor([[4, 0, 1, 2]], dtype=dd.int64), nb.tensor([[0, 1, 2, 3]], dtype=dd.int64)),
        (nb.tensor([[3, 4, 0, 1]], dtype=dd.int64), nb.tensor([[4, 0, 1, 2]], dtype=dd.int64)),
    ]

    opt_nb = nb.Adam(model.parameters(), lr=0.05)
    losses_nb, h_last_nb = nb.train_truncated_bptt(model, chunks, opt_nb, max_grad_norm=2.0)

    pt_params = list(emb_pt.parameters()) + list(i2h_pt.parameters()) + list(h2h_pt.parameters()) + list(head_pt.parameters())
    opt_pt = torch.optim.Adam(pt_params, lr=0.05)
    h_pt = None
    losses_pt = []
    for tok_nb, tgt_nb in chunks:
        tok_pt = torch.tensor(tok_nb.tolist(), dtype=torch.long)
        tgt_pt = torch.tensor(tgt_nb.tolist(), dtype=torch.long)
        h_pt = torch.zeros((1, H), dtype=torch.float64) if h_pt is None else h_pt.detach()
        opt_pt.zero_grad()
        outs = []
        for t in range(tok_pt.shape[1]):
            h_pt = torch.tanh(i2h_pt(emb_pt(tok_pt[:, t])) + h2h_pt(h_pt))
            outs.append(head_pt(h_pt))
        loss_pt = F.cross_entropy(torch.stack(outs, dim=1).reshape(-1, V), tgt_pt.reshape(-1))
        losses_pt.append(loss_pt.item())
        loss_pt.backward()
        torch.nn.utils.clip_grad_norm_(pt_params, max_norm=2.0)
        opt_pt.step()

    check.equal(len(losses_nb), len(losses_pt), label="number of chunk losses")
    for idx, (ln, lp) in enumerate(zip(losses_nb, losses_pt)):
        check.that(
            math.isclose(ln, lp, rel_tol=1e-9, abs_tol=1e-9),
            f"chunk {idx} loss: expected {lp:.9f}, got {ln:.9f}",
        )
    check.that(h_last_nb.requires_grad is False and h_last_nb.grad_fn is None, "returned h_last must be detached")
    _assert_close_torch(h_last_nb, h_pt.detach(), "returned h_last")


@case("clip_grad_norm_ edge cases: no-clip, max_norm=0, generators, None/empty, and validation", public=True)
def clip_grad_norm_edges(ctx):
    nb = ctx.solution

    # 1. Validation errors.
    p = nb.Parameter(dd.tensor([1.0], dtype=dd.float64))
    check.raises(ValueError, nb.clip_grad_norm_, [p], -1.0, label="negative max_norm")
    check.raises(ValueError, nb.clip_grad_norm_, [p], 1.0, 0.0, label="eps == 0")
    check.raises(ValueError, nb.clip_grad_norm_, [p], 1.0, -1e-6, label="negative eps")

    # 2. Empty list and all-None grads return 0.0.
    check.equal(nb.clip_grad_norm_([], max_norm=1.0), 0.0, label="empty parameters norm")
    check.equal(nb.clip_grad_norm_([p], max_norm=1.0), 0.0, label="all-None grad norm")

    # 3. No-clip when total_norm < max_norm: gradients must NOT be amplified.
    p.grad = nb.tensor([0.6, 0.8], dtype=dd.float64)
    n_small = nb.clip_grad_norm_([p], max_norm=5.0)
    check.that(math.isclose(n_small, 1.0, rel_tol=1e-12), f"expected norm 1.0, got {n_small}")
    _assert_close_torch(p.grad, torch.tensor([0.6, 0.8], dtype=torch.float64), "unclipped grad must not be scaled up")

    # 4. Generator input must not be exhausted between norm computation and scaling.
    q1 = nb.Parameter(dd.tensor([0.0, 0.0], dtype=dd.float64))
    q2 = nb.Parameter(dd.tensor([0.0], dtype=dd.float64))
    q3 = nb.Parameter(dd.tensor([0.0], dtype=dd.float64))  # q3.grad stays None
    q1.grad = nb.tensor([3.0, 4.0], dtype=dd.float64)
    q2.grad = nb.tensor([12.0], dtype=dd.float64)
    n_gen = nb.clip_grad_norm_((t for t in (q1, q3, q2)), max_norm=6.5)
    check.that(math.isclose(n_gen, 13.0, rel_tol=1e-9), f"generator norm: expected 13.0, got {n_gen}")
    expected_scale = 6.5 / (13.0 + 1e-6)
    _assert_close_torch(
        q1.grad, torch.tensor([3.0 * expected_scale, 4.0 * expected_scale], dtype=torch.float64), "generator clipped q1"
    )
    _assert_close_torch(q2.grad, torch.tensor([12.0 * expected_scale], dtype=torch.float64), "generator clipped q2")
    check.that(q3.grad is None, "None grad must remain None")

    # 5. max_norm == 0.0 zeros gradients while returning original norm.
    r = nb.Parameter(dd.tensor([0.0, 0.0], dtype=dd.float64))
    r.grad = nb.tensor([3.0, -4.0], dtype=dd.float64)
    n_zero = nb.clip_grad_norm_([r], max_norm=0.0)
    check.that(math.isclose(n_zero, 5.0, rel_tol=1e-9), f"max_norm=0 returned norm: expected 5.0, got {n_zero}")
    _assert_close_torch(r.grad, torch.tensor([0.0, 0.0], dtype=torch.float64), "max_norm=0 zeroes grad")

    # 6. Direct float32 numerical comparison against torch.nn.utils.clip_grad_norm_.
    f1 = nb.Parameter(dd.tensor([0.0, 0.0], dtype=dd.float32))
    f2 = nb.Parameter(dd.tensor([0.0], dtype=dd.float32))
    f1.grad = nb.tensor([3.0, 4.0], dtype=dd.float32)
    f2.grad = nb.tensor([12.0], dtype=dd.float32)
    f1t = nn.Parameter(torch.tensor([0.0, 0.0], dtype=torch.float32))
    f2t = nn.Parameter(torch.tensor([0.0], dtype=torch.float32))
    f1t.grad = torch.tensor([3.0, 4.0], dtype=torch.float32)
    f2t.grad = torch.tensor([12.0], dtype=torch.float32)
    n_f32 = nb.clip_grad_norm_([f1, f2], max_norm=6.5)
    n_f32_pt = torch.nn.utils.clip_grad_norm_([f1t, f2t], max_norm=6.5).item()
    check.that(
        math.isclose(n_f32, n_f32_pt, rel_tol=1e-5, abs_tol=1e-6),
        f"float32 clip_grad_norm_ norm: expected {n_f32_pt}, got {n_f32}",
    )
    _assert_close_torch(f1.grad, f1t.grad, "float32 clipped f1.grad", rtol=1e-5, atol=1e-6)
    _assert_close_torch(f2.grad, f2t.grad, "float32 clipped f2.grad", rtol=1e-5, atol=1e-6)

    # 7. Custom eps=1.0 must be respected in clip_coef = max_norm / (total_norm + eps).
    e_param = nb.Parameter(dd.tensor([0.0, 0.0], dtype=dd.float64))
    e_param.grad = nb.tensor([3.0, 4.0], dtype=dd.float64)
    n_eps = nb.clip_grad_norm_([e_param], max_norm=3.0, eps=1.0)
    check.that(math.isclose(n_eps, 5.0, rel_tol=1e-9), f"custom eps norm: expected 5.0, got {n_eps}")
    # clip_coef = 3.0 / (5.0 + 1.0) = 0.5 -> [1.5, 2.0]
    _assert_close_torch(
        e_param.grad,
        torch.tensor([1.5, 2.0], dtype=torch.float64),
        "clip_grad_norm_ with custom eps=1.0",
    )


@case("RNNLanguageModel structure, shapes, and forward/backward parity vs PyTorch", public=True)
def rnn_language_model_parity(ctx):
    nb = ctx.solution
    V, D, H, B, T = 7, 3, 5, 2, 4
    model = nb.RNNLanguageModel(V, D, H, generator=random.Random(11), dtype=dd.float64)
    check.equal(model.vocab_size, V, label="RNNLanguageModel.vocab_size")
    check.equal(model.hidden_dim, H, label="RNNLanguageModel.hidden_dim")
    check.that(model.h2h.bias is None, "h2h must be created with bias=False")
    check.equal(
        list(dict(model.named_parameters()).keys()),
        ["embed.weight", "i2h.weight", "i2h.bias", "h2h.weight", "head.weight", "head.bias"],
        label="RNNLanguageModel parameter names",
    )

    emb_pt, i2h_pt, h2h_pt, head_pt = _mirror_rnn_in_torch(model, V, D, H)
    tok_raw = [[0, 3, 1, 3], [6, 2, 0, 5]]
    rng = random.Random(ctx.seed)
    h0_raw = [[rng.uniform(-0.5, 0.5) for _ in range(H)] for _ in range(B)]

    h0_nb = nb.tensor(h0_raw, dtype=dd.float64, requires_grad=True)
    h0_pt = torch.tensor(h0_raw, dtype=torch.float64, requires_grad=True)
    # Test passing a raw dd.Tensor for tokens.
    logits_nb, h_nb = model(dd.tensor(tok_raw, dtype=dd.int64), h0_nb)

    tok_pt = torch.tensor(tok_raw, dtype=torch.long)
    h_pt = h0_pt
    outs = []
    for t in range(T):
        h_pt = torch.tanh(i2h_pt(emb_pt(tok_pt[:, t])) + h2h_pt(h_pt))
        outs.append(head_pt(h_pt))
    logits_pt = torch.stack(outs, dim=1)

    check.equal(logits_nb.shape, (B, T, V), label="logits shape (B, T, V)")
    check.equal(h_nb.shape, (B, H), label="h_last shape (B, H)")
    _assert_close_torch(logits_nb, logits_pt, "RNNLanguageModel logits")
    _assert_close_torch(h_nb, h_pt, "RNNLanguageModel h_last")

    ((logits_nb ** 2).sum() + (h_nb * 0.5).sum()).backward()
    ((logits_pt ** 2).sum() + (h_pt * 0.5).sum()).backward()
    _assert_close_torch(h0_nb.grad, h0_pt.grad, "RNNLanguageModel h0.grad")
    _assert_close_torch(model.embed.weight.grad, emb_pt.weight.grad, "embed.weight.grad")
    _assert_close_torch(model.i2h.weight.grad, i2h_pt.weight.grad, "i2h.weight.grad")
    _assert_close_torch(model.i2h.bias.grad, i2h_pt.bias.grad, "i2h.bias.grad")
    _assert_close_torch(model.h2h.weight.grad, h2h_pt.weight.grad, "h2h.weight.grad")
    _assert_close_torch(model.head.weight.grad, head_pt.weight.grad, "head.weight.grad")
    _assert_close_torch(model.head.bias.grad, head_pt.bias.grad, "head.bias.grad")


@case("Truncated BPTT detaches h between chunks (bounded graph) while carrying state values", public=True)
def tbptt_detach_boundary_and_empty(ctx):
    nb = ctx.solution

    # Empty chunks returns ([], None).
    base = nb.RNNLanguageModel(4, 3, 5, generator=random.Random(2), dtype=dd.float64)
    opt0 = nb.SGD(base.parameters(), lr=0.1)
    empty_losses, empty_h = nb.train_truncated_bptt(base, [], opt0)
    check.equal(empty_losses, [], label="empty chunks losses")
    check.that(empty_h is None, "empty chunks h_last must be None")

    # Spy wrapper verifies each chunk receives a detached h equal to the previous chunk's output h.
    seen_h_in = []
    seen_h_out = []

    class SpyRNN(nb.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner
            self.hidden_dim = inner.hidden_dim

        def forward(self, tokens, h0):
            seen_h_in.append((h0.requires_grad, h0.grad_fn, h0.tolist()))
            logits, h_next = self.inner(tokens, h0)
            seen_h_out.append(h_next.tolist())
            return logits, h_next

    spy = SpyRNN(nb.RNNLanguageModel(5, 3, 4, generator=random.Random(5), dtype=dd.float64))
    chunks = [
        (nb.tensor([[0, 1, 2]], dtype=dd.int64), nb.tensor([[1, 2, 3]], dtype=dd.int64)),
        (nb.tensor([[3, 4, 0]], dtype=dd.int64), nb.tensor([[4, 0, 1]], dtype=dd.int64)),
        (nb.tensor([[1, 2, 3]], dtype=dd.int64), nb.tensor([[2, 3, 4]], dtype=dd.int64)),
    ]
    opt = nb.Adam(spy.parameters(), lr=0.05)
    _, h_final = nb.train_truncated_bptt(spy, chunks, opt, max_grad_norm=1.0)

    check.equal(len(seen_h_in), 3, label="number of chunks processed")
    for idx, (req_grad, grad_fn, vals) in enumerate(seen_h_in):
        check.that(req_grad is False and grad_fn is None, f"chunk {idx} input h must be detached (no grad_fn)")
        if idx > 0:
            check.allclose(
                np.asarray(vals, dtype=np.float64),
                np.asarray(seen_h_out[idx - 1], dtype=np.float64),
                rtol=1e-12,
                atol=1e-12,
                label=f"chunk {idx} input h must carry chunk {idx - 1}'s final hidden state",
            )
    check.that(h_final.requires_grad is False and h_final.grad_fn is None, "returned h_last must be detached")


@case("train_truncated_bptt respects max_grad_norm clipping vs max_grad_norm=None", public=False)
def tbptt_clipping_effect(ctx):
    nb = ctx.solution

    # Small max_grad_norm=0.05 must produce strictly different updates than max_grad_norm=None.
    chunks = [
        (nb.tensor([[0, 1, 2], [2, 3, 0]], dtype=dd.int64), nb.tensor([[1, 2, 3], [3, 0, 1]], dtype=dd.int64)),
        (nb.tensor([[3, 0, 1], [1, 2, 3]], dtype=dd.int64), nb.tensor([[0, 1, 2], [2, 3, 0]], dtype=dd.int64)),
    ]
    m_clipped = nb.RNNLanguageModel(4, 3, 5, generator=random.Random(13), dtype=dd.float64)
    m_unclipped = nb.RNNLanguageModel(4, 3, 5, generator=random.Random(13), dtype=dd.float64)
    emb_pt, i2h_pt, h2h_pt, head_pt = _mirror_rnn_in_torch(m_clipped, 4, 3, 5)

    losses_clip, _ = nb.train_truncated_bptt(
        m_clipped, chunks, nb.SGD(m_clipped.parameters(), lr=0.2), max_grad_norm=0.05
    )
    losses_noclip, _ = nb.train_truncated_bptt(
        m_unclipped, chunks, nb.SGD(m_unclipped.parameters(), lr=0.2), max_grad_norm=None
    )

    # Compare clipped run against PyTorch with max_norm=0.05.
    pt_params = list(emb_pt.parameters()) + list(i2h_pt.parameters()) + list(h2h_pt.parameters()) + list(head_pt.parameters())
    opt_pt = torch.optim.SGD(pt_params, lr=0.2)
    h_pt = None
    losses_pt = []
    for tok_nb, tgt_nb in chunks:
        tok_pt = torch.tensor(tok_nb.tolist(), dtype=torch.long)
        tgt_pt = torch.tensor(tgt_nb.tolist(), dtype=torch.long)
        h_pt = torch.zeros((2, 5), dtype=torch.float64) if h_pt is None else h_pt.detach()
        opt_pt.zero_grad()
        outs = []
        for t in range(tok_pt.shape[1]):
            h_pt = torch.tanh(i2h_pt(emb_pt(tok_pt[:, t])) + h2h_pt(h_pt))
            outs.append(head_pt(h_pt))
        loss_pt = F.cross_entropy(torch.stack(outs, dim=1).reshape(-1, 4), tgt_pt.reshape(-1))
        losses_pt.append(loss_pt.item())
        loss_pt.backward()
        torch.nn.utils.clip_grad_norm_(pt_params, max_norm=0.05)
        opt_pt.step()

    for i, (lc, lp) in enumerate(zip(losses_clip, losses_pt)):
        check.that(math.isclose(lc, lp, rel_tol=1e-9, abs_tol=1e-9), f"clipped chunk {i} loss mismatch vs PyTorch")
    check.that(
        abs(losses_clip[1] - losses_noclip[1]) > 1e-3,
        f"max_grad_norm=0.05 should change chunk 1 loss vs unclipped ({losses_clip[1]:.5f} vs {losses_noclip[1]:.5f})",
    )

    # max_grad_norm=0.0 must still invoke clipping (not be skipped as falsy), so SGD leaves parameters unchanged.
    m_zero = nb.RNNLanguageModel(4, 3, 5, generator=random.Random(13), dtype=dd.float64)
    before_params = [(name, p.tolist()) for name, p in m_zero.named_parameters()]
    nb.train_truncated_bptt(
        m_zero, chunks, nb.SGD(m_zero.parameters(), lr=0.2), max_grad_norm=0.0
    )
    for (name, before_vals), (_, after_p) in zip(before_params, m_zero.named_parameters()):
        _assert_close_torch(
            after_p,
            torch.tensor(before_vals, dtype=torch.float64),
            f"max_grad_norm=0.0 must keep {name} unchanged under SGD",
        )


@case("Multi-chunk truncated BPTT drives loss down cleanly and works in float32 and on opaque device", public=False)
def tbptt_convergence_and_device(ctx):
    nb = ctx.solution

    # 1. Real loss drop across 18 chunks of a repeating stream.
    V, D, H = 5, 4, 6
    model = nb.RNNLanguageModel(V, D, H, generator=random.Random(7), dtype=dd.float64)
    base_chunks = [
        (nb.tensor([[0, 1, 2, 3]], dtype=dd.int64), nb.tensor([[1, 2, 3, 4]], dtype=dd.int64)),
        (nb.tensor([[4, 0, 1, 2]], dtype=dd.int64), nb.tensor([[0, 1, 2, 3]], dtype=dd.int64)),
        (nb.tensor([[3, 4, 0, 1]], dtype=dd.int64), nb.tensor([[4, 0, 1, 2]], dtype=dd.int64)),
    ]
    opt = nb.Adam(model.parameters(), lr=0.08)
    losses, _ = nb.train_truncated_bptt(model, base_chunks * 6, opt, max_grad_norm=2.0)
    check.that(
        losses[-1] < losses[0] * 0.15,
        f"truncated BPTT must reduce loss sharply: {losses[0]:.4f} -> {losses[-1]:.4f}",
    )

    # 2. Float32 + opaque device check.
    dev = dc.opaque_device(dd)
    m_dev = nb.RNNLanguageModel(4, 3, 4, generator=random.Random(3), dtype=dd.float32, device=dev)
    dev_chunks = [
        (nb.tensor([[0, 1, 2]], dtype=dd.int64, device=dev), nb.tensor([[1, 2, 3]], dtype=dd.int64, device=dev)),
        (nb.tensor([[3, 0, 1]], dtype=dd.int64, device=dev), nb.tensor([[0, 1, 2]], dtype=dd.int64, device=dev)),
    ]
    dev_losses, dev_h = nb.train_truncated_bptt(
        m_dev, dev_chunks, nb.Adam(m_dev.parameters(), lr=0.05), max_grad_norm=1.0, dtype=dd.float32, device=dev
    )
    check.equal(len(dev_losses), 2, label="opaque device chunk count")
    check.that(dev_h.device is dev and dev_h.dtype is dd.float32, "opaque device and float32 preserved on h_last")
