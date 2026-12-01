"""Tests for nabla-optimizers, a lesson of the chain `nabla`."""

import random

import numpy as np
import torch
from torch import nn

import dyad as dd
from learnai.judge import case, check
from learnai.kit import dyadcheck as dc


def _assert_close_torch(got, expected_torch, label, *, rtol=1e-10, atol=1e-10):
    """Compare a nabla.Tensor against a torch.Tensor."""
    check.that(got is not None, f"{label}: expected a Tensor, got None")
    check.equal(got.shape, tuple(expected_torch.shape), label=f"{label} shape")
    got_arr = np.asarray(got.tolist(), dtype=np.float64)
    exp_arr = expected_torch.detach().cpu().numpy().astype(np.float64)
    check.allclose(got_arr, exp_arr, rtol=rtol, atol=atol, label=label)


@case("worked examples: SGD momentum+wd and Adam bias correction", public=True)
def worked_examples(ctx):
    nb = ctx.solution

    # 1. SGD worked example: p = [2.0, -1.0], lr=0.1, momentum=0.9, weight_decay=0.1.
    p = nb.Parameter(dd.tensor([2.0, -1.0], dtype=dd.float64))
    opt = nb.SGD([p], lr=0.1, momentum=0.9, weight_decay=0.1)
    expected_sgd = [
        torch.tensor([1.58, -0.79], dtype=torch.float64),
        torch.tensor([0.8702, -0.4351], dtype=torch.float64),
    ]
    for step_idx, exp in enumerate(expected_sgd, start=1):
        opt.zero_grad()
        (p ** 2).sum().backward()
        opt.step()
        _assert_close_torch(p, exp, f"SGD worked example step {step_idx}")

    # 2. Adam constant-gradient bias correction: steps [1.0, -2.0] -> [0.9, -1.9] -> [0.8, -1.8].
    q = nb.Parameter(dd.tensor([1.0, -2.0], dtype=dd.float64))
    adam = nb.Adam([q], lr=0.1, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    for step_idx, exp_vals in enumerate([[0.9, -1.9], [0.8, -1.8]], start=1):
        q.grad = nb.tensor([0.5, -2.0], dtype=dd.float64)
        adam.step()
        _assert_close_torch(
            q,
            torch.tensor(exp_vals, dtype=torch.float64),
            f"Adam constant-grad step {step_idx}",
            rtol=1e-6,
            atol=1e-6,
        )

    # 3. Adam with coupled weight_decay and moderate eps.
    r = nb.Parameter(dd.tensor([2.0, -1.0], dtype=dd.float64))
    rt = nn.Parameter(torch.tensor([2.0, -1.0], dtype=torch.float64))
    a_nb = nb.Adam([r], lr=0.1, betas=(0.5, 0.75), eps=1e-4, weight_decay=0.1)
    a_pt = torch.optim.Adam([rt], lr=0.1, betas=(0.5, 0.75), eps=1e-4, weight_decay=0.1)
    for step_idx in range(1, 3):
        a_nb.zero_grad()
        a_pt.zero_grad()
        (r ** 2).sum().backward()
        (rt ** 2).sum().backward()
        a_nb.step()
        a_pt.step()
        _assert_close_torch(r, rt, f"Adam wd worked example step {step_idx}")


@case("Optimizer base contract, generator params, in-place storage, and untouched .grad", public=True)
def optimizer_contract_and_inplace(ctx):
    nb = ctx.solution

    # Base Optimizer.step raises NotImplementedError; zero_grad clears grads across generator params.
    p1 = nb.Parameter(dd.tensor([1.0, 2.0], dtype=dd.float64))
    p2 = nb.Parameter(dd.tensor([-3.0, 4.0], dtype=dd.float64))
    base = nb.Optimizer(p for p in (p1, p2))
    check.raises(NotImplementedError, base.step, label="base Optimizer.step")
    p1.grad = nb.tensor([1.0, 1.0], dtype=dd.float64)
    p2.grad = nb.tensor([1.0, 1.0], dtype=dd.float64)
    base.zero_grad()
    check.that(p1.grad is None and p2.grad is None, "Optimizer.zero_grad must set all p.grad to None")

    # Passing a generator to SGD and Adam must not exhaust after zero_grad().
    lin_nb = nb.Linear(3, 2, generator=random.Random(1), dtype=dd.float64)
    before_w = [row[:] for row in lin_nb.weight.tolist()]
    storage_before = lin_nb.weight.data._storage
    version_before = storage_before._version
    opt = nb.SGD((p for p in lin_nb.parameters()), lr=0.1, momentum=0.5, weight_decay=0.2)
    opt.zero_grad()
    x = nb.tensor([[1.0, -2.0, 0.5]], dtype=dd.float64)
    (lin_nb(x) ** 2).sum().backward()
    grad_snapshot = [row[:] for row in lin_nb.weight.grad.tolist()]
    opt.step()

    check.that(
        lin_nb.weight.tolist() != before_w,
        "SGD constructed from a generator must still update weights after zero_grad()",
    )
    check.that(
        lin_nb.weight.data._storage is storage_before,
        "SGD.step must update p.data storage in place rather than rebinding p.data",
    )
    check.that(
        lin_nb.weight.data._storage._version > version_before,
        "SGD.step in-place update must increment storage _version",
    )
    check.that(
        lin_nb.weight.is_leaf and lin_nb.weight.grad_fn is None and lin_nb.weight.requires_grad,
        "Parameter must remain a leaf with requires_grad=True after SGD.step",
    )
    _assert_close_torch(
        lin_nb.weight.grad,
        torch.tensor(grad_snapshot, dtype=torch.float64),
        "SGD.step must not mutate p.grad.data when weight_decay > 0",
    )

    # Same in-place storage and non-mutating grad check for Adam.
    q = nb.Parameter(dd.tensor([1.5, -0.5], dtype=dd.float64))
    q_storage = q.data._storage
    q_ver = q_storage._version
    adam = nb.Adam((t for t in [q]), lr=0.05, weight_decay=0.2)
    adam.zero_grad()
    (q ** 2).sum().backward()
    q_grad_snap = q.grad.tolist()
    adam.step()
    check.that(q.data._storage is q_storage, "Adam.step must update p.data storage in place")
    check.that(q.data._storage._version > q_ver, "Adam.step must increment storage _version")
    check.that(q.is_leaf and q.grad_fn is None and q.requires_grad, "Parameter must remain a leaf after Adam.step")
    _assert_close_torch(
        q.grad,
        torch.tensor(q_grad_snap, dtype=torch.float64),
        "Adam.step must not mutate p.grad.data when weight_decay > 0",
    )

    # SGD momentum buffer must clone p.grad.data on first step (weight_decay=0.0).
    # Test 1: keeping a reference to step 1's p.grad across zero_grad() + step 2 must not mutate it.
    pm = nb.Parameter(dd.tensor([1.5, -2.0], dtype=dd.float64))
    opt_m = nb.SGD([pm], lr=0.1, momentum=0.9, weight_decay=0.0)
    (pm ** 2).sum().backward()
    g1_ref = pm.grad
    g1_snap = g1_ref.tolist()
    opt_m.step()
    opt_m.zero_grad()
    (pm ** 2).sum().backward()
    opt_m.step()
    _assert_close_torch(
        g1_ref,
        torch.tensor(g1_snap, dtype=torch.float64),
        "SGD momentum step 2 must not mutate step 1's p.grad tensor",
    )

    # Test 2: accumulating a second backward WITHOUT zero_grad() must match PyTorch 2.15.
    pa_nb = nb.Parameter(dd.tensor([1.5, -2.0], dtype=dd.float64))
    pa_pt = nn.Parameter(torch.tensor([1.5, -2.0], dtype=torch.float64))
    opt_a_nb = nb.SGD([pa_nb], lr=0.1, momentum=0.9, weight_decay=0.0)
    opt_a_pt = torch.optim.SGD([pa_pt], lr=0.1, momentum=0.9, weight_decay=0.0)
    (pa_nb ** 2).sum().backward()
    (pa_pt ** 2).sum().backward()
    opt_a_nb.step()
    opt_a_pt.step()
    # Second backward without zero_grad() mutates p.grad.data in place via AccumulateGrad.
    (pa_nb ** 2).sum().backward()
    (pa_pt ** 2).sum().backward()
    opt_a_nb.step()
    opt_a_pt.step()
    _assert_close_torch(pa_nb, pa_pt, "SGD momentum without zero_grad() matches PyTorch")


@case("SGD and Adam hyperparameter validation raises ValueError", public=True)
def hyperparameter_validation(ctx):
    nb = ctx.solution
    p = nb.Parameter(dd.tensor([1.0], dtype=dd.float64))

    check.raises(ValueError, nb.SGD, [p], -0.01, label="SGD negative lr")
    check.raises(ValueError, nb.SGD, [p], 0.01, -0.1, label="SGD negative momentum")
    check.raises(ValueError, nb.SGD, [p], 0.01, 0.0, -0.1, label="SGD negative weight_decay")

    check.raises(ValueError, nb.Adam, [p], -0.01, label="Adam negative lr")
    check.raises(ValueError, nb.Adam, [p], 0.01, (-0.1, 0.999), label="Adam beta1 < 0")
    check.raises(ValueError, nb.Adam, [p], 0.01, (1.0, 0.999), label="Adam beta1 >= 1")
    check.raises(ValueError, nb.Adam, [p], 0.01, (0.9, -0.1), label="Adam beta2 < 0")
    check.raises(ValueError, nb.Adam, [p], 0.01, (0.9, 1.0), label="Adam beta2 >= 1")
    check.raises(ValueError, nb.Adam, [p], 0.01, (0.9, 0.999), 0.0, label="Adam eps == 0")
    check.raises(ValueError, nb.Adam, [p], 0.01, (0.9, 0.999), -1e-8, label="Adam eps < 0")
    check.raises(ValueError, nb.Adam, [p], 0.01, (0.9, 0.999), 1e-8, -0.1, label="Adam negative weight_decay")

    # Integer hyperparameters must be stored as Python float attributes.
    for lr_val, mom_val, wd_val in ((0, 0, 0), (1, 1, 1)):
        opt_int = nb.SGD([p], lr=lr_val, momentum=mom_val, weight_decay=wd_val)
        check.that(isinstance(opt_int.lr, float), f"SGD.lr must be float, got {type(opt_int.lr).__name__}")
        check.that(
            isinstance(opt_int.momentum, float),
            f"SGD.momentum must be float, got {type(opt_int.momentum).__name__}",
        )
        check.that(
            isinstance(opt_int.weight_decay, float),
            f"SGD.weight_decay must be float, got {type(opt_int.weight_decay).__name__}",
        )


@case("None grad skipped vs explicit zero grad stepped; per-parameter Adam step count", public=True)
def none_vs_zero_grad_and_per_param_step(ctx):
    nb = ctx.solution

    # 1. Adam per-parameter step counter: p2 has grad=None on steps 0 and 1, then receives grad on step 2.
    p1_nb = nb.Parameter(dd.tensor([1.0, -2.0, 0.5], dtype=dd.float64))
    p2_nb = nb.Parameter(dd.tensor([-0.4, 0.8], dtype=dd.float64))
    p1_pt = nn.Parameter(torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64))
    p2_pt = nn.Parameter(torch.tensor([-0.4, 0.8], dtype=torch.float64))

    opt_nb = nb.Adam([p1_nb, p2_nb], lr=0.05, betas=(0.8, 0.95), eps=0.25, weight_decay=0.05)
    opt_pt = torch.optim.Adam([p1_pt, p2_pt], lr=0.05, betas=(0.8, 0.95), eps=0.25, weight_decay=0.05)

    for step_idx in range(5):
        opt_nb.zero_grad()
        opt_pt.zero_grad()
        if step_idx in (0, 1):
            # Only p1 gets a gradient; p2.grad stays None.
            (p1_nb ** 2).sum().backward()
            (p1_pt ** 2).sum().backward()
        elif step_idx == 3:
            # Explicit zero gradient on p2 (not None!): weight decay & moment decay MUST apply.
            (p1_nb ** 2).sum().backward()
            (p1_pt ** 2).sum().backward()
            p2_nb.grad = nb.zeros_like(p2_nb)
            p2_pt.grad = torch.zeros_like(p2_pt)
        else:
            ((p1_nb ** 2).sum() + (p2_nb.tanh()).sum()).backward()
            ((p1_pt ** 2).sum() + (p2_pt.tanh()).sum()).backward()
        opt_nb.step()
        opt_pt.step()
        _assert_close_torch(p1_nb, p1_pt, f"Adam sparse-step p1 step {step_idx}")
        _assert_close_torch(p2_nb, p2_pt, f"Adam sparse-step p2 step {step_idx}")


@case("SGD multi-step parity against PyTorch across plain, momentum, and weight decay", public=False)
def sgd_full_parity(ctx):
    nb = ctx.solution
    rng = random.Random(ctx.seed)

    configs = [
        (0.08, 0.0, 0.0, dd.float64, torch.float64, 1e-10),
        (0.05, 0.85, 0.0, dd.float64, torch.float64, 1e-10),
        (0.05, 0.9, 0.12, dd.float64, torch.float64, 1e-10),
        (0.05, 0.7, 0.05, dd.float32, torch.float32, 1e-5),
        (0.0, 0.9, 0.1, dd.float64, torch.float64, 1e-10),
    ]
    for cfg_idx, (lr, mom, wd, d_dd, d_pt, tol) in enumerate(configs):
        raw1 = [[rng.uniform(-1.5, 1.5) for _ in range(3)] for _ in range(2)]
        raw2 = [rng.uniform(-1.0, 1.0) for _ in range(4)]
        p1_nb = nb.Parameter(dd.tensor(raw1, dtype=d_dd))
        p2_nb = nb.Parameter(dd.tensor(raw2, dtype=d_dd))
        p1_pt = nn.Parameter(torch.tensor(raw1, dtype=d_pt))
        p2_pt = nn.Parameter(torch.tensor(raw2, dtype=d_pt))

        opt_nb = nb.SGD([p1_nb, p2_nb], lr=lr, momentum=mom, weight_decay=wd)
        opt_pt = torch.optim.SGD([p1_pt, p2_pt], lr=lr, momentum=mom, weight_decay=wd)

        for step_idx in range(6):
            opt_nb.zero_grad()
            opt_pt.zero_grad()
            if step_idx == 2:
                # Skip p2 (None grad) on step 2 to verify momentum buffer stays frozen.
                (p1_nb ** 2 + p1_nb * 0.4).sum().backward()
                (p1_pt ** 2 + p1_pt * 0.4).sum().backward()
            elif step_idx == 4:
                # Explicit zero grad on p2.
                (p1_nb ** 2).sum().backward()
                (p1_pt ** 2).sum().backward()
                p2_nb.grad = nb.zeros_like(p2_nb)
                p2_pt.grad = torch.zeros_like(p2_pt)
            else:
                ((p1_nb ** 2).sum() + (p2_nb.tanh() * 1.5).sum()).backward()
                ((p1_pt ** 2).sum() + (p2_pt.tanh() * 1.5).sum()).backward()
            opt_nb.step()
            opt_pt.step()
            _assert_close_torch(p1_nb, p1_pt, f"SGD cfg {cfg_idx} p1 step {step_idx}", rtol=tol, atol=tol)
            _assert_close_torch(p2_nb, p2_pt, f"SGD cfg {cfg_idx} p2 step {step_idx}", rtol=tol, atol=tol)


@case("Adam multi-step parity against PyTorch with large eps, betas=(0,0), weight decay, and float32", public=False)
def adam_full_parity(ctx):
    nb = ctx.solution
    rng = random.Random(ctx.seed + 17)

    # Include a large eps (0.5) so sqrt(v_hat + eps) vs sqrt(v_hat) + eps diverges sharply.
    configs = [
        (0.05, (0.9, 0.999), 1e-8, 0.0, dd.float64, torch.float64, 1e-10),
        (0.04, (0.8, 0.95), 0.5, 0.08, dd.float64, torch.float64, 1e-10),
        (0.03, (0.0, 0.0), 1e-4, 0.05, dd.float64, torch.float64, 1e-10),
        (0.02, (0.9, 0.99), 1e-6, 0.05, dd.float32, torch.float32, 1e-5),
        (0.0, (0.9, 0.999), 1e-8, 0.05, dd.float64, torch.float64, 1e-10),
    ]
    for cfg_idx, (lr, betas, eps, wd, d_dd, d_pt, tol) in enumerate(configs):
        raw = [[rng.uniform(-1.5, 1.5) for _ in range(4)] for _ in range(2)]
        p_nb = nb.Parameter(dd.tensor(raw, dtype=d_dd))
        p_pt = nn.Parameter(torch.tensor(raw, dtype=d_pt))

        opt_nb = nb.Adam([p_nb], lr=lr, betas=betas, eps=eps, weight_decay=wd)
        opt_pt = torch.optim.Adam([p_pt], lr=lr, betas=betas, eps=eps, weight_decay=wd)

        for step_idx in range(6):
            opt_nb.zero_grad()
            opt_pt.zero_grad()
            ((p_nb ** 2).sum() + (p_nb.sigmoid() * 0.7).sum()).backward()
            ((p_pt ** 2).sum() + (p_pt.sigmoid() * 0.7).sum()).backward()
            opt_nb.step()
            opt_pt.step()
            _assert_close_torch(p_nb, p_pt, f"Adam cfg {cfg_idx} step {step_idx}", rtol=tol, atol=tol)


@case("End-to-end Module training with SGD and Adam on CPU and opaque device", public=False)
def module_training_and_opaque_device(ctx):
    nb = ctx.solution

    for opt_name in ("sgd", "adam"):
        # Train a 2-layer MLP on CPU and verify exact PyTorch parity.
        class MLP(nb.Module):
            def __init__(self, rng):
                super().__init__()
                self.fc1 = nb.Linear(3, 5, generator=rng, dtype=dd.float64)
                self.fc2 = nb.Linear(5, 2, generator=rng, dtype=dd.float64)

            def forward(self, x):
                return self.fc2(self.fc1(x).tanh())

        net_nb = MLP(random.Random(31))
        fc1_pt = nn.Linear(3, 5, dtype=torch.float64)
        fc2_pt = nn.Linear(5, 2, dtype=torch.float64)
        with torch.no_grad():
            fc1_pt.weight.copy_(torch.tensor(net_nb.fc1.weight.tolist(), dtype=torch.float64))
            fc1_pt.bias.copy_(torch.tensor(net_nb.fc1.bias.tolist(), dtype=torch.float64))
            fc2_pt.weight.copy_(torch.tensor(net_nb.fc2.weight.tolist(), dtype=torch.float64))
            fc2_pt.bias.copy_(torch.tensor(net_nb.fc2.bias.tolist(), dtype=torch.float64))

        pt_params = list(fc1_pt.parameters()) + list(fc2_pt.parameters())
        if opt_name == "sgd":
            opt_nb = nb.SGD(net_nb.parameters(), lr=0.1, momentum=0.9, weight_decay=0.01)
            opt_pt = torch.optim.SGD(pt_params, lr=0.1, momentum=0.9, weight_decay=0.01)
        else:
            opt_nb = nb.Adam(net_nb.parameters(), lr=0.05, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
            opt_pt = torch.optim.Adam(pt_params, lr=0.05, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)

        x_raw = [[0.5, -1.0, 0.2], [-0.3, 0.8, 1.1], [1.2, 0.1, -0.7]]
        y_raw = [[1.0, -0.5], [-0.2, 0.9], [0.4, 0.3]]
        x_nb, y_nb = nb.tensor(x_raw, dtype=dd.float64), nb.tensor(y_raw, dtype=dd.float64)
        x_pt, y_pt = torch.tensor(x_raw, dtype=torch.float64), torch.tensor(y_raw, dtype=torch.float64)

        losses = []
        for _ in range(8):
            opt_nb.zero_grad()
            opt_pt.zero_grad()
            loss_nb = ((net_nb(x_nb) - y_nb) ** 2).mean()
            loss_pt = ((fc2_pt(torch.tanh(fc1_pt(x_pt))) - y_pt) ** 2).mean()
            losses.append(loss_nb.item())
            loss_nb.backward()
            loss_pt.backward()
            opt_nb.step()
            opt_pt.step()

        check.that(losses[-1] < losses[0] * 0.5, f"{opt_name} training should reduce loss: {losses[0]:.4f} -> {losses[-1]:.4f}")
        for (name, p_nb), p_pt in zip(net_nb.named_parameters(), pt_params):
            _assert_close_torch(p_nb, p_pt, f"{opt_name} trained {name}")

    # Verify Adam and SGD also work on an opaque dyad device.
    dev = dc.opaque_device(dd)
    for make_opt in (
        lambda ps: nb.SGD(ps, lr=0.1, momentum=0.8, weight_decay=0.05),
        lambda ps: nb.Adam(ps, lr=0.05, weight_decay=0.05),
    ):
        lin = nb.Linear(2, 2, generator=random.Random(5), dtype=dd.float64, device=dev)
        opt = make_opt(lin.parameters())
        xd = nb.tensor([[1.0, -1.0]], dtype=dd.float64, device=dev)
        for _ in range(3):
            opt.zero_grad()
            (lin(xd) ** 2).sum().backward()
            opt.step()
        for name, p in lin.named_parameters():
            check.that(p.device is dev, f"opaque device preserved on {name}")
