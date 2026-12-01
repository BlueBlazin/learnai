"""Tests for rnn-memorize, the milestone lesson of chain `backprop`.

Compares `Adam` against `torch.optim.Adam`, `train_rnn` step for step against
`torch.autograd` + `torch.nn.utils.clip_grad_norm_` + `torch.optim.Adam` in float64,
and verifies end-to-end memorization and autoregressive `greedy_generate` on a
repeated-token sequence.

Which case is written for which mutant:
    missing_bias_correction   worked_example, adam_matches_torch_multi_step
    eps_inside_sqrt           adam_matches_torch_multi_step
    stale_step_counter        worked_example, adam_matches_torch_multi_step
    mutates_caller_params     worked_example, train_rnn_matches_torch_step_for_step
    skips_grad_clipping       train_rnn_matches_torch_step_for_step
    records_post_update_loss  worked_example, train_rnn_matches_torch_step_for_step
    repeats_start_token       worked_example, memorize_length_16_and_greedy_generate,
                              greedy_generate_state_and_token_feedback
    freezes_hidden_state      worked_example, memorize_length_16_and_greedy_generate,
                              greedy_generate_state_and_token_feedback
    uses_autograd             forbidden_source guard on every case
"""

import numpy as np
import torch
import torch.nn.functional as F

from learnai.judge import case, check

ADAM_RTOL = 1e-12
ADAM_ATOL = 1e-12
TRAIN_RTOL = 1e-10
TRAIN_ATOL = 1e-10


def _torch_f64(arr, requires_grad=False):
    return torch.tensor(
        np.asarray(arr, dtype=np.float64), dtype=torch.float64, requires_grad=requires_grad
    )


def _check_f64(arr, shape, label):
    check.that(
        isinstance(arr, np.ndarray) and arr.dtype == np.float64,
        f"{label}: expected float64 ndarray, got {type(arr).__name__} "
        f"(dtype={getattr(arr, 'dtype', None)})",
    )
    check.shape(arr, shape, label=label)


def _torch_rnn_forward(tokens_np, h0_t, params_t):
    _B, T = tokens_np.shape
    tokens_t = torch.tensor(np.asarray(tokens_np, dtype=np.int64), dtype=torch.long)
    h = h0_t
    logits_steps = []
    for step in range(T):
        x = params_t["E"][tokens_t[:, step]]
        h = torch.tanh(x @ params_t["W"] + h @ params_t["U"] + params_t["b"])
        logits_steps.append(h @ params_t["V"] + params_t["c"])
    return torch.stack(logits_steps, dim=1), h


def _torch_train_rnn(params, tokens, targets, *, steps, lr, max_grad_norm, betas, eps):
    pt_params = {k: _torch_f64(v, requires_grad=True) for k, v in params.items()}
    pt_opt = torch.optim.Adam(list(pt_params.values()), lr=lr, betas=betas, eps=eps)
    B = np.asarray(tokens).shape[0]
    H = params["U"].shape[0]
    vocab = params["E"].shape[0]
    targets_t = torch.tensor(np.asarray(targets, dtype=np.int64), dtype=torch.long).reshape(-1)
    pt_losses = []
    for _ in range(steps):
        pt_opt.zero_grad()
        h0_t = torch.zeros((B, H), dtype=torch.float64)
        logits_t, _ = _torch_rnn_forward(tokens, h0_t, pt_params)
        loss_t = F.cross_entropy(logits_t.reshape(-1, vocab), targets_t, reduction="mean")
        pt_losses.append(loss_t.item())
        loss_t.backward()
        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(list(pt_params.values()), max_grad_norm)
        pt_opt.step()
    return {k: v.detach().numpy() for k, v in pt_params.items()}, pt_losses


def _torch_greedy_generate(params, start_token, length, h0=None):
    E = _torch_f64(params["E"])
    W = _torch_f64(params["W"])
    U = _torch_f64(params["U"])
    b = _torch_f64(params["b"])
    V = _torch_f64(params["V"])
    c = _torch_f64(params["c"])
    H = U.shape[0]
    h = torch.zeros((1, H), dtype=torch.float64) if h0 is None else _torch_f64(h0)
    tok = int(start_token)
    out = [tok]
    for _ in range(length - 1):
        x = E[torch.tensor([tok], dtype=torch.long)]
        h = torch.tanh(x @ W + h @ U + b)
        logits = h @ V + c
        tok = int(torch.argmax(logits[0]).item())
        out.append(tok)
    return out


@case("worked example: two Adam steps and memorizing the 10-token sequence", public=True)
def worked_example(ctx):
    bp = ctx.solution
    # Part 1: Two Adam steps on w = [1.0, -2.0]
    w_init = np.array([1.0, -2.0], dtype=np.float64)
    np_params = {"w": w_init.copy()}
    pt_w = _torch_f64(w_init, requires_grad=True)
    opt_np = bp.Adam(np_params, lr=0.1, betas=(0.9, 0.999), eps=1e-8)
    opt_pt = torch.optim.Adam([pt_w], lr=0.1, betas=(0.9, 0.999), eps=1e-8)

    for step_idx, grad_vals in enumerate([[0.5, -1.0], [0.25, -0.5]], start=1):
        g = np.array(grad_vals, dtype=np.float64)
        opt_np.step({"w": g})
        pt_w.grad = _torch_f64(g)
        opt_pt.step()
        check.allclose(
            np_params["w"],
            pt_w.detach().numpy(),
            rtol=ADAM_RTOL,
            atol=ADAM_ATOL,
            label=f"worked Adam step {step_idx}",
        )

    # Part 2: Memorize and replay the 10-token primer sequence
    seq = [0, 1, 2, 3, 1, 2, 0, 3, 2, 1]
    tokens = np.array([seq[:-1]], dtype=np.int64)
    targets = np.array([seq[1:]], dtype=np.int64)
    params = bp.init_rnn_params(4, 8, 16, np.random.default_rng(0))
    params_orig = {k: v.copy() for k, v in params.items()}

    trained, losses = bp.train_rnn(params, tokens, targets, steps=200, lr=0.05, max_grad_norm=5.0)
    for k in params:
        check.allclose(
            params[k],
            params_orig[k],
            rtol=0.0,
            atol=0.0,
            label=f"caller params[{k!r}] must not be mutated",
        )
    check.equal(len(losses), 200, label="worked losses length")
    check.that(
        all(isinstance(val, float) for val in losses),
        "losses must contain Python floats",
    )
    init_loss, _, _ = bp.rnn_loss_and_grads(
        tokens, targets, np.zeros((1, 16), dtype=np.float64), params_orig
    )
    check.allclose(
        np.array(losses[0]),
        np.array(init_loss),
        rtol=TRAIN_RTOL,
        atol=TRAIN_ATOL,
        label="losses[0] must be pre-update initial loss",
    )
    check.that(
        losses[-1] < 0.01,
        f"worked memorization final loss should drop below 0.01, got {losses[-1]:.6f}",
    )

    generated = bp.greedy_generate(trained, start_token=seq[0], length=len(seq))
    check.that(
        isinstance(generated, list) and all(type(t) is int for t in generated),
        f"greedy_generate must return list[int], got {type(generated).__name__}",
    )
    check.equal(generated, seq, label="worked greedy_generate replay")


@case("Adam matches torch.optim.Adam across 10 steps, large eps, lr=0, and float32 grads", public=True)
def adam_matches_torch_multi_step(ctx):
    bp = ctx.solution
    rng = ctx.rng
    init = {
        "W": rng.normal(size=(4, 5)),
        "b": rng.normal(size=(5,)),
    }

    # Non-default betas over 10 steps, checking in-place array updates
    np_params = {k: v.copy() for k, v in init.items()}
    array_ids = {k: id(v) for k, v in np_params.items()}
    pt_params = {k: _torch_f64(v, requires_grad=True) for k, v in init.items()}

    lr, betas, eps = 3e-3, (0.85, 0.99), 1e-8
    opt_np = bp.Adam(np_params, lr=lr, betas=betas, eps=eps)
    opt_pt = torch.optim.Adam(list(pt_params.values()), lr=lr, betas=betas, eps=eps)

    for step in range(1, 11):
        grads = {k: rng.normal(scale=0.5, size=v.shape) for k, v in init.items()}
        opt_np.step(grads)
        for k, p in pt_params.items():
            p.grad = _torch_f64(grads[k])
        opt_pt.step()

        for k in init:
            check.that(
                id(np_params[k]) == array_ids[k],
                f"Adam.step must update params[{k!r}] in place, not rebind a new array",
            )
            check.allclose(
                np_params[k],
                pt_params[k].detach().numpy(),
                rtol=ADAM_RTOL,
                atol=ADAM_ATOL,
                label=f"Adam step {step} params[{k!r}] vs torch",
            )

    # Large eps = 0.5 distinguishes sqrt(v_hat) + eps from sqrt(v_hat + eps)
    np_eps = {"W": init["W"].copy()}
    pt_eps = _torch_f64(init["W"], requires_grad=True)
    opt_np_eps = bp.Adam(np_eps, lr=0.1, betas=(0.9, 0.999), eps=0.5)
    opt_pt_eps = torch.optim.Adam([pt_eps], lr=0.1, betas=(0.9, 0.999), eps=0.5)
    for step in range(1, 4):
        g = rng.normal(scale=0.5, size=init["W"].shape)
        opt_np_eps.step({"W": g})
        pt_eps.grad = _torch_f64(g)
        opt_pt_eps.step()
        check.allclose(
            np_eps["W"],
            pt_eps.detach().numpy(),
            rtol=ADAM_RTOL,
            atol=ADAM_ATOL,
            label=f"Adam large eps=0.5 step {step} (eps must be outside sqrt)",
        )

    # lr = 0.0 leaves parameters untouched
    np_zero_lr = {"W": init["W"].copy()}
    opt_zero = bp.Adam(np_zero_lr, lr=0.0)
    opt_zero.step({"W": rng.normal(size=init["W"].shape)})
    check.allclose(np_zero_lr["W"], init["W"], rtol=0.0, atol=0.0, label="Adam lr=0.0 unchanged")

    # Zero-beta edge cases: betas=(0.0, 0.999) and betas=(0.9, 0.0) are valid in [0, 1)
    for zero_betas in [(0.0, 0.999), (0.9, 0.0)]:
        np_zb = {"W": init["W"].copy()}
        pt_zb = _torch_f64(init["W"], requires_grad=True)
        opt_np_zb = bp.Adam(np_zb, lr=1e-2, betas=zero_betas, eps=1e-8)
        opt_pt_zb = torch.optim.Adam([pt_zb], lr=1e-2, betas=zero_betas, eps=1e-8)
        for step in range(1, 4):
            g = rng.normal(scale=0.5, size=init["W"].shape)
            opt_np_zb.step({"W": g})
            pt_zb.grad = _torch_f64(g)
            opt_pt_zb.step()
            check.allclose(
                np_zb["W"],
                pt_zb.detach().numpy(),
                rtol=ADAM_RTOL,
                atol=ADAM_ATOL,
                label=f"Adam betas={zero_betas} step {step} vs torch",
            )

    # float32 and Python-list grads are promoted cleanly to float64
    np_f32 = {"W": init["W"].copy(), "b": init["b"].copy()}
    pt_f32 = {k: _torch_f64(v, requires_grad=True) for k, v in init.items()}
    g_w32 = rng.normal(size=init["W"].shape).astype(np.float32)
    g_blist = [0.25, -0.5, 0.75, -1.0, 0.125]
    bp.Adam(np_f32, lr=1e-2).step({"W": g_w32, "b": g_blist})
    pt_f32["W"].grad = _torch_f64(g_w32)
    pt_f32["b"].grad = _torch_f64(g_blist)
    torch.optim.Adam(list(pt_f32.values()), lr=1e-2).step()
    for k, orig in init.items():
        _check_f64(np_f32[k], orig.shape, f"Adam float32/list grad params[{k!r}]")
        check.allclose(
            np_f32[k],
            pt_f32[k].detach().numpy(),
            rtol=ADAM_RTOL,
            atol=ADAM_ATOL,
            label=f"Adam float32/list grad params[{k!r}]",
        )


@case("train_rnn matches PyTorch step for step with clipping, without clipping, and steps=0", public=True)
def train_rnn_matches_torch_step_for_step(ctx):
    bp = ctx.solution
    rng = ctx.rng
    vocab, D, H = 8, 6, 10
    params = bp.init_rnn_params(vocab, D, H, rng)
    params_orig = {k: v.copy() for k, v in params.items()}
    seq = [0, 2, 5, 1, 2, 7, 3, 2, 4, 6]
    tokens = np.array([seq[:-1]], dtype=np.int64)
    targets = np.array([seq[1:]], dtype=np.int64)

    # Case 1: With clipping tight enough (max_grad_norm=0.5) that clipping definitely triggers
    trained_clip, losses_clip = bp.train_rnn(
        params, tokens, targets, steps=5, lr=1e-2, max_grad_norm=0.5
    )
    check.that(trained_clip is not params, "train_rnn must return a new params dict")
    for k in params:
        check.that(trained_clip[k] is not params[k], f"trained[{k!r}] must not alias caller params")
        check.allclose(
            params[k], params_orig[k], rtol=0.0, atol=0.0, label=f"caller params[{k!r}] mutated"
        )

    pt_clip, pt_losses_clip = _torch_train_rnn(
        params_orig,
        tokens,
        targets,
        steps=5,
        lr=1e-2,
        max_grad_norm=0.5,
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    check.allclose(
        np.array(losses_clip, dtype=np.float64),
        np.array(pt_losses_clip, dtype=np.float64),
        rtol=TRAIN_RTOL,
        atol=TRAIN_ATOL,
        label="train_rnn (clipped) losses vs torch",
    )
    for k in params:
        _check_f64(trained_clip[k], params[k].shape, f"trained_clip[{k!r}]")
        check.allclose(
            trained_clip[k],
            pt_clip[k],
            rtol=TRAIN_RTOL,
            atol=TRAIN_ATOL,
            label=f"train_rnn (clipped) params[{k!r}] vs torch",
        )

    # Case 2: Unclipped (max_grad_norm=None) with non-default betas and eps, plus int32 tokens
    trained_noclip, losses_noclip = bp.train_rnn(
        {k: v.astype(np.float32) for k, v in params_orig.items()},
        tokens.astype(np.int32),
        targets.astype(np.int32),
        steps=5,
        lr=1e-2,
        max_grad_norm=None,
        betas=(0.8, 0.95),
        eps=1e-6,
    )
    pt_noclip, pt_losses_noclip = _torch_train_rnn(
        {k: v.astype(np.float32).astype(np.float64) for k, v in params_orig.items()},
        tokens,
        targets,
        steps=5,
        lr=1e-2,
        max_grad_norm=None,
        betas=(0.8, 0.95),
        eps=1e-6,
    )
    check.allclose(
        np.array(losses_noclip, dtype=np.float64),
        np.array(pt_losses_noclip, dtype=np.float64),
        rtol=TRAIN_RTOL,
        atol=TRAIN_ATOL,
        label="train_rnn (max_grad_norm=None) losses vs torch",
    )
    for k in params:
        _check_f64(trained_noclip[k], params[k].shape, f"trained_noclip[{k!r}]")
        check.allclose(
            trained_noclip[k],
            pt_noclip[k],
            rtol=TRAIN_RTOL,
            atol=TRAIN_ATOL,
            label=f"train_rnn (max_grad_norm=None) params[{k!r}] vs torch",
        )

    # Case 3: steps=0 returns untouched copy and empty loss list
    untouched, empty_losses = bp.train_rnn(params_orig, tokens, targets, steps=0)
    check.equal(empty_losses, [], label="steps=0 losses")
    check.that(untouched is not params_orig, "steps=0 must return a new params dict")
    for k, orig in params_orig.items():
        check.that(untouched[k] is not orig, f"steps=0 trained[{k!r}] must be a copy")
        check.allclose(untouched[k], orig, rtol=0.0, atol=0.0, label=f"steps=0 params[{k!r}]")


@case("memorizes a length-16 repeated-token sequence and regenerates it greedily", public=True)
def memorize_length_16_and_greedy_generate(ctx):
    bp = ctx.solution
    rng = np.random.default_rng(777)
    # Token 1 precedes 2, 4, 6, 3; token 2 precedes 3, 5, 7 -> requires recurrent memory
    seq = [0, 1, 2, 3, 1, 4, 2, 5, 1, 6, 2, 7, 1, 3, 5, 0]
    vocab, D, H = 8, 12, 24
    params = bp.init_rnn_params(vocab, D, H, rng)
    tokens = np.array([seq[:-1]], dtype=np.int64)
    targets = np.array([seq[1:]], dtype=np.int64)

    trained, losses = bp.train_rnn(params, tokens, targets, steps=120, lr=2e-2, max_grad_norm=5.0)
    check.equal(len(losses), 120, label="memorization losses length")
    check.that(
        losses[0] > 1.5,
        f"initial loss on vocab=8 should start near ln(8) ~ 2.08, got {losses[0]:.4f}",
    )
    check.that(
        losses[-1] < 0.05,
        f"final loss after 120 steps should drop below 0.05, got {losses[-1]:.6f}",
    )

    generated = bp.greedy_generate(trained, start_token=seq[0], length=len(seq))
    check.that(
        all(type(t) is int for t in generated),
        "greedy_generate must return plain Python ints",
    )
    check.equal(generated, seq, label="greedy_generate length-16 replay")

    # length=1 returns [start_token] without stepping
    single = bp.greedy_generate(trained, start_token=seq[0], length=1)
    check.equal(single, [seq[0]], label="greedy_generate length=1")

    # Custom non-zero h0 matches independent PyTorch rollout
    custom_h0 = ctx.rng.normal(scale=0.5, size=(1, H))
    got_custom = bp.greedy_generate(trained, start_token=3, length=10, h0=custom_h0)
    exp_custom = _torch_greedy_generate(trained, start_token=3, length=10, h0=custom_h0)
    check.equal(got_custom, exp_custom, label="greedy_generate with custom h0")


@case("ValueError on invalid hyperparameters, shapes, steps, length, start_token, or h0", public=True)
def validation_errors(ctx):
    bp = ctx.solution
    p = {"W": np.ones((2, 2), dtype=np.float64)}
    check.raises(ValueError, lambda: bp.Adam(p, lr=-1e-3), label="Adam lr < 0")
    check.raises(ValueError, lambda: bp.Adam(p, betas=(-0.1, 0.999)), label="Adam beta1 < 0")
    check.raises(ValueError, lambda: bp.Adam(p, betas=(1.0, 0.999)), label="Adam beta1 == 1")
    check.raises(ValueError, lambda: bp.Adam(p, betas=(0.9, -0.1)), label="Adam beta2 < 0")
    check.raises(ValueError, lambda: bp.Adam(p, betas=(0.9, 1.0)), label="Adam beta2 == 1")
    check.raises(ValueError, lambda: bp.Adam(p, eps=0.0), label="Adam eps == 0")
    check.raises(ValueError, lambda: bp.Adam(p, eps=-1e-8), label="Adam eps < 0")

    opt = bp.Adam(p)
    check.raises(
        ValueError, opt.step, {"W": np.ones((2, 3), dtype=np.float64)}, label="Adam grad shape"
    )
    check.raises(
        ValueError, opt.step, {"W": np.ones((1, 2), dtype=np.float64)}, label="Adam broadcastable grad (1, 2)"
    )
    check.raises(
        ValueError, opt.step, {"W": np.ones((2,), dtype=np.float64)}, label="Adam broadcastable grad (2,)"
    )

    params = bp.init_rnn_params(5, 3, 4, np.random.default_rng(1))
    tok = np.array([[0, 1, 2]], dtype=np.int64)
    tgt = np.array([[1, 2, 3]], dtype=np.int64)
    check.raises(
        ValueError, lambda: bp.train_rnn(params, tok, tgt, steps=-1), label="train_rnn steps < 0"
    )
    check.raises(
        ValueError,
        lambda: bp.train_rnn(params, np.array([0, 1, 2], dtype=np.int64), tgt, steps=0),
        label="train_rnn steps=0 1-D tokens",
    )
    check.raises(
        ValueError,
        lambda: bp.train_rnn(params, tok, tgt, steps=0, lr=-1e-2),
        label="train_rnn steps=0 lr < 0",
    )
    check.raises(
        ValueError,
        lambda: bp.train_rnn(params, np.array([0, 1, 2], dtype=np.int64), tgt, steps=1),
        label="train_rnn 1-D tokens",
    )
    check.raises(
        ValueError,
        lambda: bp.train_rnn(
            params,
            np.zeros((0, 3), dtype=np.int64),
            np.zeros((0, 3), dtype=np.int64),
            steps=1,
        ),
        label="train_rnn empty B=0",
    )
    check.raises(
        ValueError,
        lambda: bp.train_rnn(
            params,
            np.zeros((1, 0), dtype=np.int64),
            np.zeros((1, 0), dtype=np.int64),
            steps=1,
        ),
        label="train_rnn empty T=0",
    )
    check.raises(
        ValueError,
        lambda: bp.train_rnn(params, tok, tgt, steps=1, max_grad_norm=-1.0),
        label="train_rnn negative max_grad_norm",
    )

    check.raises(ValueError, bp.greedy_generate, params, 0, 0, label="greedy_generate length=0")
    check.raises(ValueError, bp.greedy_generate, params, 0, -2, label="greedy_generate length<0")
    check.raises(ValueError, bp.greedy_generate, params, -1, 3, label="greedy_generate tok<0")
    check.raises(ValueError, bp.greedy_generate, params, 5, 3, label="greedy_generate tok>=vocab")
    check.raises(
        ValueError,
        lambda: bp.greedy_generate(params, 0, 3, h0=np.zeros((2, 4), dtype=np.float64)),
        label="greedy_generate bad h0 batch",
    )
    check.raises(
        ValueError,
        lambda: bp.greedy_generate(params, 0, 3, h0=np.zeros((1, 5), dtype=np.float64)),
        label="greedy_generate bad h0 hidden",
    )
    check.raises(
        ValueError,
        lambda: bp.greedy_generate(params, 0, 3, h0=np.zeros((4,), dtype=np.float64)),
        label="greedy_generate 1-D h0",
    )


@case("greedy_generate updates both predicted token and hidden state on float32 inputs")
def greedy_generate_state_and_token_feedback(ctx):
    bp = ctx.solution
    rng = ctx.rng
    vocab, D, H = 7, 5, 9
    params = bp.init_rnn_params(vocab, D, H, rng)
    # Amplify recurrent weights slightly so hidden state strongly drives next token
    params["U"] = rng.normal(0.0, 0.8, size=(H, H))
    params["V"] = rng.normal(0.0, 0.8, size=(H, vocab))

    for start in [0, 4]:
        got = bp.greedy_generate(params, start_token=start, length=12)
        exp = _torch_greedy_generate(params, start_token=start, length=12)
        check.equal(got, exp, label=f"greedy_generate start={start}")

    # float32 params and custom float32 h0
    params_f32 = {k: v.astype(np.float32) for k, v in params.items()}
    h0_f32 = rng.normal(scale=0.4, size=(1, H)).astype(np.float32)
    got_f32 = bp.greedy_generate(params_f32, start_token=2, length=10, h0=h0_f32)
    exp_f32 = _torch_greedy_generate(
        {k: v.astype(np.float64) for k, v in params_f32.items()},
        start_token=2,
        length=10,
        h0=h0_f32.astype(np.float64),
    )
    check.equal(got_f32, exp_f32, label="greedy_generate float32 params and h0")


@case("random Adam configs and batched train_rnn runs match PyTorch")
def random_adam_and_training_property(ctx):
    bp = ctx.solution

    def prop(rng):
        init = {
            "A": rng.normal(size=(3, 5)),
            "B": rng.normal(size=(5, 4)),
            "c": rng.normal(size=(4,)),
        }
        lr = float(10.0 ** rng.uniform(-4.0, -1.0))
        b1 = float(rng.uniform(0.0, 0.95))
        b2 = float(rng.uniform(0.0, 0.999))
        eps = float(10.0 ** rng.uniform(-9.0, -1.0))

        np_p = {k: v.copy() for k, v in init.items()}
        pt_p = {k: _torch_f64(v, requires_grad=True) for k, v in init.items()}
        opt_np = bp.Adam(np_p, lr=lr, betas=(b1, b2), eps=eps)
        opt_pt = torch.optim.Adam(list(pt_p.values()), lr=lr, betas=(b1, b2), eps=eps)
        for step in range(1, 6):
            grads = {k: rng.normal(scale=0.7, size=v.shape) for k, v in init.items()}
            opt_np.step(grads)
            for k, p in pt_p.items():
                p.grad = _torch_f64(grads[k])
            opt_pt.step()
            for k in init:
                check.allclose(
                    np_p[k],
                    pt_p[k].detach().numpy(),
                    rtol=ADAM_RTOL,
                    atol=ADAM_ATOL,
                    label=f"random Adam step {step} {k}",
                )

        # Batched train_rnn (B=2, T=4) over 3 steps
        vocab, D, H = 6, 4, 5
        params = bp.init_rnn_params(vocab, D, H, rng)
        tokens = rng.integers(0, vocab, size=(2, 4), dtype=np.int64)
        targets = rng.integers(0, vocab, size=(2, 4), dtype=np.int64)
        max_norm = None if bool(rng.integers(0, 2)) else float(rng.uniform(0.3, 3.0))
        trained, losses = bp.train_rnn(
            params, tokens, targets, steps=3, lr=2e-2, max_grad_norm=max_norm
        )
        pt_trained, pt_losses = _torch_train_rnn(
            params,
            tokens,
            targets,
            steps=3,
            lr=2e-2,
            max_grad_norm=max_norm,
            betas=(0.9, 0.999),
            eps=1e-8,
        )
        check.allclose(
            np.array(losses, dtype=np.float64),
            np.array(pt_losses, dtype=np.float64),
            rtol=TRAIN_RTOL,
            atol=TRAIN_ATOL,
            label="random batched train_rnn losses",
        )
        for k in params:
            check.allclose(
                trained[k],
                pt_trained[k],
                rtol=TRAIN_RTOL,
                atol=TRAIN_ATOL,
                label=f"random batched train_rnn params[{k!r}]",
            )

    check.forall(prop, trials=6)
