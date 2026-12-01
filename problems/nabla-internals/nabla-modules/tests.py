"""Tests for nabla-modules, a lesson of the chain `nabla`."""

import math
import random

import numpy as np
import torch
from torch import nn

import dyad as dd
from learnai.judge import case, check
from learnai.kit import dyadcheck as dc


def _assert_close_torch(got, expected_torch, label, *, rtol=1e-9, atol=1e-9):
    """Compare a nabla.Tensor against a torch.Tensor in float64."""
    check.that(got is not None, f"{label}: expected a Tensor, got None")
    check.equal(got.shape, tuple(expected_torch.shape), label=f"{label} shape")
    got_arr = np.asarray(got.tolist(), dtype=np.float64)
    exp_arr = expected_torch.detach().cpu().numpy().astype(np.float64)
    check.allclose(got_arr, exp_arr, rtol=rtol, atol=atol, label=label)


@case("verification table: Linear, Embedding, weight tying, and Module.__setattr__ guards", public=True)
def verification_table(ctx):
    nb = ctx.solution

    # 1. Explicit Linear(3, 2) forward and backward.
    lin = nb.Linear(3, 2, dtype=dd.float64)
    lin.weight = nb.Parameter(dd.tensor([[1.0, -2.0, 0.5], [0.0, 3.0, -1.0]], dtype=dd.float64))
    lin.bias = nb.Parameter(dd.tensor([0.5, -0.5], dtype=dd.float64))
    x = nb.tensor([[2.0, 1.0, -2.0]], dtype=dd.float64, requires_grad=True)
    y = lin(x)
    _assert_close_torch(y, torch.tensor([[-0.5, 4.5]], dtype=torch.float64), "Linear y")
    y.sum().backward()
    _assert_close_torch(x.grad, torch.tensor([[1.0, 1.0, -0.5]], dtype=torch.float64), "Linear x.grad")
    _assert_close_torch(
        lin.weight.grad,
        torch.tensor([[2.0, 1.0, -2.0], [2.0, 1.0, -2.0]], dtype=torch.float64),
        "Linear weight.grad",
    )
    _assert_close_torch(lin.bias.grad, torch.tensor([1.0, 1.0], dtype=torch.float64), "Linear bias.grad")

    # 2. Explicit Embedding(3, 2) with repeated index.
    emb = nb.Embedding(3, 2, dtype=dd.float64)
    emb.weight = nb.Parameter(dd.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=dd.float64))
    out = emb(nb.tensor([1, 0, 1], dtype=dd.int64))
    _assert_close_torch(out, torch.tensor([[3.0, 4.0], [1.0, 2.0], [3.0, 4.0]], dtype=torch.float64), "Embedding out")
    out.sum().backward()
    _assert_close_torch(
        emb.weight.grad,
        torch.tensor([[1.0, 1.0], [2.0, 2.0], [0.0, 0.0]], dtype=torch.float64),
        "Embedding weight.grad",
    )

    # 3. Weight tying deduplication.
    class TinyNet(nb.Module):
        def __init__(self):
            super().__init__()
            self.emb = nb.Embedding(4, 3, generator=random.Random(7), dtype=dd.float64)
            self.fc = nb.Linear(3, 4, bias=False, generator=random.Random(8), dtype=dd.float64)
            self.fc.weight = self.emb.weight

        def forward(self, idx):
            return self.fc(self.emb(idx))

    net = TinyNet()
    named = dict(net.named_parameters())
    check.equal(list(named.keys()), ["emb.weight"], label="tied named_parameters keys")
    check.equal(len(net.parameters()), 1, label="tied parameters count")
    check.that(named["emb.weight"] is net.emb.weight, "tied parameter identity")

    # 4. Assigning Parameter or Module before super().__init__() raises AttributeError.
    class ForgotSuperParam(nb.Module):
        def __init__(self):
            self.w = nb.Parameter(dd.tensor([1.0], dtype=dd.float64))

    class ForgotSuperMod(nb.Module):
        def __init__(self):
            self.sub = nb.Linear(2, 2)

    check.raises(AttributeError, ForgotSuperParam, label="Parameter assigned before Module.__init__()")
    check.raises(AttributeError, ForgotSuperMod, label="Module assigned before Module.__init__()")

    # 5. Replacing registered Parameter with plain Tensor raises TypeError; None succeeds and is omitted.
    m = nb.Linear(2, 2, dtype=dd.float64)
    check.raises(
        TypeError,
        setattr,
        m,
        "bias",
        nb.tensor([0.0, 0.0], dtype=dd.float64),
        label="overwriting Parameter with plain Tensor",
    )
    m.bias = None
    check.equal(list(dict(m.named_parameters()).keys()), ["weight"], label="named_parameters after bias=None")


@case("Parameter defaults, Tensor unwrapping, leaf status, and dtype rules", public=True)
def parameter_basics(ctx):
    nb = ctx.solution

    # From raw dd.Tensor: defaults to requires_grad=True and is_leaf=True.
    p1 = nb.Parameter(dd.tensor([1.0, 2.0], dtype=dd.float64))
    check.that(isinstance(p1, nb.Tensor), "Parameter must be a Tensor subclass")
    check.that(p1.requires_grad is True, "Parameter must default to requires_grad=True")
    check.that(p1.is_leaf is True and p1.grad_fn is None, "Parameter must be a leaf tensor")

    # From non-leaf nabla.Tensor: unwraps .data so Parameter is still a leaf with grad_fn=None.
    x = nb.tensor([1.0, 2.0], dtype=dd.float64, requires_grad=True)
    y = x * 3.0
    p2 = nb.Parameter(y)
    check.that(p2.is_leaf is True and p2.grad_fn is None, "Parameter(non_leaf) must be a leaf")
    check.that(p2.requires_grad is True, "Parameter(non_leaf) must require grad")
    _assert_close_torch(p2, torch.tensor([3.0, 6.0], dtype=torch.float64), "Parameter(non_leaf) values")

    # requires_grad=False respected; int64 with requires_grad=True raises RuntimeError.
    p3 = nb.Parameter(dd.tensor([1.0, 2.0], dtype=dd.float64), requires_grad=False)
    check.that(p3.requires_grad is False, "Parameter(requires_grad=False)")
    check.raises(
        RuntimeError,
        nb.Parameter,
        dd.tensor([1, 2], dtype=dd.int64),
        label="Parameter(int64, requires_grad=True)",
    )
    p_int = nb.Parameter(dd.tensor([1, 2], dtype=dd.int64), requires_grad=False)
    check.that(p_int.requires_grad is False, "Parameter(int64, requires_grad=False) allowed")


@case("Module tree discovery, dotted prefixes, non-parameter attributes, and __call__", public=True)
def module_tree_and_call(ctx):
    nb = ctx.solution

    class Block(nb.Module):
        def __init__(self, rng):
            super().__init__()
            self.scale = nb.Parameter(dd.tensor([1.0, 1.0, 1.0], dtype=dd.float64))
            self.proj = nb.Linear(3, 3, generator=rng, dtype=dd.float64)
            self.cached_mask = nb.tensor([1.0, 0.0, 1.0], dtype=dd.float64)  # plain Tensor, NOT a Parameter
            self.tag = "block"

        def forward(self, x):
            return self.proj(x) * self.scale

    class Model(nb.Module):
        def __init__(self, rng):
            super().__init__()
            self.gain = nb.Parameter(dd.tensor([2.0], dtype=dd.float64))
            self.b1 = Block(rng)
            self.b2 = self.b1  # shared submodule must be deduplicated

        def forward(self, x):
            return self.b2(self.b1(x)) * self.gain

    model = Model(random.Random(11))
    named = list(model.named_parameters())
    names = [k for k, _ in named]
    check.equal(
        names,
        ["gain", "b1.scale", "b1.proj.weight", "b1.proj.bias"],
        label="pre-order dotted names with shared submodule dedup",
    )
    check.equal(len(model.parameters()), 4, label="unique parameter count")
    check.that(all(p is not model.b1.cached_mask for p in model.parameters()), "plain Tensor not in parameters()")

    # Calling module invokes forward; base Module.forward raises NotImplementedError.
    x = nb.tensor([[1.0, -0.5, 2.0]], dtype=dd.float64)
    out_call = model(x)
    out_fwd = model.forward(x)
    _assert_close_torch(
        out_call, torch.tensor(out_fwd.tolist(), dtype=torch.float64), "Module.__call__ delegates to forward"
    )
    base = nb.Module()
    check.raises(NotImplementedError, base.forward, x, label="base Module.forward")


@case("Linear and Embedding init bounds, generator determinism, and 1D/2D/3D shapes vs PyTorch", public=True)
def linear_and_embedding_shapes(ctx):
    nb = ctx.solution

    # Linear weight shape, bound = 1 / sqrt(in_features), generator reproducibility, bias=False.
    lin_a = nb.Linear(5, 3, generator=random.Random(42), dtype=dd.float64)
    lin_b = nb.Linear(5, 3, generator=random.Random(42), dtype=dd.float64)
    lin_c = nb.Linear(5, 3, generator=random.Random(43), dtype=dd.float64)
    check.equal(lin_a.in_features, 5, label="Linear.in_features")
    check.equal(lin_a.out_features, 3, label="Linear.out_features")
    check.equal(lin_a.weight.shape, (3, 5), label="Linear.weight shape")
    check.equal(lin_a.bias.shape, (3,), label="Linear.bias shape")
    bound = 1.0 / math.sqrt(5)
    w_flat = [v for row in lin_a.weight.tolist() for v in row]
    b_flat = lin_a.bias.tolist()
    check.that(all(-bound <= v <= bound for v in w_flat), "Linear weight values within [-1/sqrt(in), 1/sqrt(in)]")
    check.that(all(-bound <= v <= bound for v in b_flat), "Linear bias values within bound")
    check.that(any(abs(v) > 0.0 for v in b_flat), "Linear bias must be randomly initialized, not all zeros")
    _assert_close_torch(
        lin_a.weight, torch.tensor(lin_b.weight.tolist(), dtype=torch.float64), "Linear generator determinism (weight)"
    )
    _assert_close_torch(
        lin_a.bias, torch.tensor(lin_b.bias.tolist(), dtype=torch.float64), "Linear generator determinism (bias)"
    )
    check.that(lin_a.weight.tolist() != lin_c.weight.tolist(), "Linear weight must vary across generator seeds")
    check.that(lin_a.bias.tolist() != lin_c.bias.tolist(), "Linear bias must vary across generator seeds")

    # Direct device placement on Linear and Embedding constructors.
    dev_init = dc.opaque_device(dd)
    lin_dev = nb.Linear(5, 3, bias=True, generator=random.Random(42), dtype=dd.float64, device=dev_init)
    check.that(lin_dev.weight.device is dev_init, "Linear(..., device=dev) must place weight on dev")
    check.that(lin_dev.bias.device is dev_init, "Linear(..., device=dev) must place bias on dev")
    emb_dev = nb.Embedding(7, 4, generator=random.Random(99), dtype=dd.float64, device=dev_init)
    check.that(emb_dev.weight.device is dev_init, "Embedding(..., device=dev) must place weight on dev")

    lin_nobias = nb.Linear(5, 3, bias=False, generator=random.Random(42), dtype=dd.float64)
    check.that(lin_nobias.bias is None, "Linear(bias=False).bias must be None")
    check.equal(list(dict(lin_nobias.named_parameters()).keys()), ["weight"], label="Linear(bias=False) params")

    # Compare Linear forward + backward on 1D, 2D, and 3D inputs against nn.Linear.
    lin_pt = nn.Linear(5, 3, dtype=torch.float64)
    with torch.no_grad():
        lin_pt.weight.copy_(torch.tensor(lin_a.weight.tolist(), dtype=torch.float64))
        lin_pt.bias.copy_(torch.tensor(lin_a.bias.tolist(), dtype=torch.float64))

    rng = random.Random(ctx.seed)
    for shape in [(5,), (2, 5), (2, 4, 5)]:
        vals = dc.nest([rng.uniform(-1.5, 1.5) for _ in range(math.prod(shape))], shape)
        lin_a.zero_grad()
        lin_pt.zero_grad()
        x = nb.tensor(vals, dtype=dd.float64, requires_grad=True)
        xt = torch.tensor(vals, dtype=torch.float64, requires_grad=True)
        y = lin_a(x)
        yt = lin_pt(xt)
        _assert_close_torch(y, yt, f"Linear forward shape {shape}")
        (y * y).sum().backward()
        (yt * yt).sum().backward()
        _assert_close_torch(x.grad, xt.grad, f"Linear x.grad shape {shape}")
        _assert_close_torch(lin_a.weight.grad, lin_pt.weight.grad, f"Linear weight.grad shape {shape}")
        _assert_close_torch(lin_a.bias.grad, lin_pt.bias.grad, f"Linear bias.grad shape {shape}")

    # Embedding shape, generator determinism, and 0D/1D/2D/3D indices vs nn.Embedding.
    emb = nb.Embedding(7, 4, generator=random.Random(99), dtype=dd.float64)
    emb_same = nb.Embedding(7, 4, generator=random.Random(99), dtype=dd.float64)
    emb_diff = nb.Embedding(7, 4, generator=random.Random(100), dtype=dd.float64)
    check.equal(emb.num_embeddings, 7, label="Embedding.num_embeddings")
    check.equal(emb.embedding_dim, 4, label="Embedding.embedding_dim")
    check.equal(emb.weight.shape, (7, 4), label="Embedding.weight shape")
    emb_flat = [v for row in emb.weight.tolist() for v in row]
    check.that(any(abs(v) > 0.0 for v in emb_flat), "Embedding weight must be randomly initialized, not all zeros")
    _assert_close_torch(
        emb.weight, torch.tensor(emb_same.weight.tolist(), dtype=torch.float64), "Embedding generator determinism"
    )
    check.that(emb.weight.tolist() != emb_diff.weight.tolist(), "Embedding weight must vary across generator seeds")
    emb_pt = nn.Embedding(7, 4, dtype=torch.float64)
    with torch.no_grad():
        emb_pt.weight.copy_(torch.tensor(emb.weight.tolist(), dtype=torch.float64))

    for idx_data in [3, [0, 6, 0, 2], [[1, 4, 1], [6, 2, 4]], [[[0, 3], [5, 0]]]]:
        emb.zero_grad()
        emb_pt.zero_grad()
        idx_nb = nb.tensor(idx_data, dtype=dd.int64)
        idx_pt = torch.tensor(idx_data, dtype=torch.long)
        out_nb = emb(idx_nb)
        out_pt = emb_pt(idx_pt)
        _assert_close_torch(out_nb, out_pt, f"Embedding forward idx shape {tuple(idx_pt.shape)}")
        (out_nb ** 2).sum().backward()
        (out_pt ** 2).sum().backward()
        _assert_close_torch(
            emb.weight.grad, emb_pt.weight.grad, f"Embedding weight.grad idx shape {tuple(idx_pt.shape)}"
        )


@case("Module.to casts dtype and moves device in place (data + grad, preserving weight tying) and zero_grad clears tree")
def module_to_and_zero_grad(ctx):
    nb = ctx.solution

    class TiedNet(nb.Module):
        def __init__(self):
            super().__init__()
            self.scale = nb.Parameter(dd.tensor([1.5, -0.5, 2.0], dtype=dd.float64))
            self.l1 = nb.Linear(3, 3, bias=True, generator=random.Random(5), dtype=dd.float64)
            self.l2 = nb.Linear(3, 3, bias=False, generator=random.Random(6), dtype=dd.float64)
            self.l2.weight = self.l1.weight  # tied weight

        def forward(self, x):
            return self.l2(self.l1(x).tanh()) * self.scale

    net = TiedNet()
    x = nb.tensor([[1.0, -2.0, 0.5], [0.25, 1.5, -1.0]], dtype=dd.float64)
    (net(x) ** 2).sum().backward()
    check.that(all(p.grad is not None for p in net.parameters()), "all params must have grad before to()")

    # 1. Cast to float32 in place: returns self, preserves tying, converts both data and grad.
    ret = net.to(dd.float32)
    check.that(ret is net, "Module.to() must return self")
    check.that(net.l1.weight is net.l2.weight, "Module.to() must preserve tied Parameter identity")
    for name, p in net.named_parameters():
        check.that(p.dtype is dd.float32, f"{name}.dtype must be float32 after to(dd.float32)")
        check.that(p.grad is not None and p.grad.dtype is dd.float32, f"{name}.grad.dtype must be float32")
        check.that(p.grad.requires_grad is False, f"{name}.grad after to() must be detached")

    # 2. Move to opaque device in place, verify data + grad moved and forward/backward work on opaque device.
    dev = dc.opaque_device(dd)
    net.to(dev)
    for name, p in net.named_parameters():
        check.that(p.device is dev, f"{name}.device must be opaque after to(dev)")
        check.that(p.grad is not None and p.grad.device is dev, f"{name}.grad.device must be opaque after to(dev)")

    # 3. zero_grad clears direct and submodule parameters.
    net.zero_grad()
    for name, p in net.named_parameters():
        check.that(p.grad is None, f"{name}.grad must be None after zero_grad()")

    x_dev = nb.tensor([[1.0, -2.0, 0.5]], dtype=dd.float32, device=dev)
    y_dev = net(x_dev)
    y_dev.sum().backward()
    for name, p in net.named_parameters():
        check.that(p.grad is not None and p.grad.device is dev, f"{name}.grad must compute on opaque device")


@case("Module.__setattr__ guards: wrong-type overwrites, None clearing, and Parameter/Module swaps")
def setattr_guards_and_swaps(ctx):
    nb = ctx.solution

    class Container(nb.Module):
        def __init__(self):
            super().__init__()
            self.p = nb.Parameter(dd.tensor([1.0, 2.0], dtype=dd.float64))
            self.m = nb.Linear(2, 3, dtype=dd.float64)

    c = Container()

    # Overwriting registered Parameter with non-None plain value raises TypeError.
    check.raises(TypeError, setattr, c, "p", nb.tensor([3.0, 4.0], dtype=dd.float64), label="Parameter -> Tensor")
    check.raises(TypeError, setattr, c, "p", 123, label="Parameter -> int")

    # Overwriting registered Module with non-None plain value raises TypeError.
    check.raises(TypeError, setattr, c, "m", nb.tensor([1.0], dtype=dd.float64), label="Module -> Tensor")
    check.raises(TypeError, setattr, c, "m", "not_a_module", label="Module -> str")

    # Assigning None clears parameter/module from traversal; reassigning Parameter/Module restores it.
    c.p = None
    check.equal(list(dict(c.named_parameters()).keys()), ["m.weight", "m.bias"], label="after p=None")
    c.m = None
    check.equal(list(dict(c.named_parameters()).keys()), [], label="after m=None")

    # PyTorch 2.15 alignment: assigning a Module into a registered Parameter slot raises TypeError
    # (even after setting it to None), while assigning a Parameter into a Module slot succeeds and
    # removes it from _modules.
    check.raises(
        TypeError,
        setattr,
        c,
        "p",
        nb.Linear(2, 2, bias=False, dtype=dd.float64),
        label="Parameter slot (None) rejected for Module",
    )
    c.p = nb.Parameter(dd.tensor([1.0, 2.0], dtype=dd.float64))
    check.raises(
        TypeError,
        setattr,
        c,
        "p",
        nb.Linear(2, 2, bias=False, dtype=dd.float64),
        label="Parameter slot (active) rejected for Module",
    )
    c.m = nb.Parameter(dd.tensor([5.0], dtype=dd.float64))
    check.equal(list(dict(c.named_parameters()).keys()), ["p", "m"], label="Module slot replaced by Parameter")
    check.that("m" in c._parameters and "m" not in c._modules, "Module slot popped from _modules when replaced by Parameter")


@case("tied weights accumulate gradients from both embedding lookup and output projection vs PyTorch")
def tied_weights_backward_vs_torch(ctx):
    nb = ctx.solution

    class TiedLM(nb.Module):
        def __init__(self, rng):
            super().__init__()
            self.emb = nb.Embedding(6, 4, generator=rng, dtype=dd.float64)
            self.fc1 = nb.Linear(4, 4, generator=rng, dtype=dd.float64)
            self.head = nb.Linear(4, 6, bias=False, generator=rng, dtype=dd.float64)
            self.head.weight = self.emb.weight

        def forward(self, idx):
            return self.head(self.fc1(self.emb(idx)).tanh())

    net = TiedLM(random.Random(19))
    check.equal(
        list(dict(net.named_parameters()).keys()),
        ["emb.weight", "fc1.weight", "fc1.bias"],
        label="TiedLM unique named_parameters",
    )

    emb_pt = nn.Embedding(6, 4, dtype=torch.float64)
    fc1_pt = nn.Linear(4, 4, dtype=torch.float64)
    head_pt = nn.Linear(4, 6, bias=False, dtype=torch.float64)
    with torch.no_grad():
        emb_pt.weight.copy_(torch.tensor(net.emb.weight.tolist(), dtype=torch.float64))
        fc1_pt.weight.copy_(torch.tensor(net.fc1.weight.tolist(), dtype=torch.float64))
        fc1_pt.bias.copy_(torch.tensor(net.fc1.bias.tolist(), dtype=torch.float64))
    head_pt.weight = emb_pt.weight

    idx_vals = [[0, 3, 0], [5, 2, 3]]
    out_nb = net(nb.tensor(idx_vals, dtype=dd.int64))
    out_pt = head_pt(torch.tanh(fc1_pt(emb_pt(torch.tensor(idx_vals, dtype=torch.long)))))
    _assert_close_torch(out_nb, out_pt, "TiedLM forward")

    (out_nb ** 2).sum().backward()
    (out_pt ** 2).sum().backward()
    _assert_close_torch(net.emb.weight.grad, emb_pt.weight.grad, "TiedLM tied emb/head weight.grad")
    _assert_close_torch(net.fc1.weight.grad, fc1_pt.weight.grad, "TiedLM fc1.weight.grad")
    _assert_close_torch(net.fc1.bias.grad, fc1_pt.bias.grad, "TiedLM fc1.bias.grad")


@case("nested MLP with Embedding and Linear matches PyTorch across two steps with zero_grad")
def nested_mlp_two_steps_vs_torch(ctx):
    nb = ctx.solution

    class MLP(nb.Module):
        def __init__(self, rng):
            super().__init__()
            self.emb = nb.Embedding(8, 5, generator=rng, dtype=dd.float64)
            self.fc1 = nb.Linear(5, 7, generator=rng, dtype=dd.float64)
            self.fc2 = nb.Linear(7, 4, bias=False, generator=rng, dtype=dd.float64)
            self.fc3 = nb.Linear(4, 3, generator=rng, dtype=dd.float64)

        def forward(self, idx):
            h = self.fc1(self.emb(idx)).tanh()
            h = self.fc2(h).relu()
            return self.fc3(h)

    net = MLP(random.Random(101))
    emb_pt = nn.Embedding(8, 5, dtype=torch.float64)
    fc1_pt = nn.Linear(5, 7, dtype=torch.float64)
    fc2_pt = nn.Linear(7, 4, bias=False, dtype=torch.float64)
    fc3_pt = nn.Linear(4, 3, dtype=torch.float64)
    with torch.no_grad():
        emb_pt.weight.copy_(torch.tensor(net.emb.weight.tolist(), dtype=torch.float64))
        fc1_pt.weight.copy_(torch.tensor(net.fc1.weight.tolist(), dtype=torch.float64))
        fc1_pt.bias.copy_(torch.tensor(net.fc1.bias.tolist(), dtype=torch.float64))
        fc2_pt.weight.copy_(torch.tensor(net.fc2.weight.tolist(), dtype=torch.float64))
        fc3_pt.weight.copy_(torch.tensor(net.fc3.weight.tolist(), dtype=torch.float64))
        fc3_pt.bias.copy_(torch.tensor(net.fc3.bias.tolist(), dtype=torch.float64))

    batches = [[[0, 4, 7], [2, 2, 1]], [[5, 1, 5], [3, 6, 0]]]
    for step, batch in enumerate(batches):
        net.zero_grad()
        for m in (emb_pt, fc1_pt, fc2_pt, fc3_pt):
            m.zero_grad()
        out_nb = net(nb.tensor(batch, dtype=dd.int64))
        out_pt = fc3_pt(torch.relu(fc2_pt(torch.tanh(fc1_pt(emb_pt(torch.tensor(batch, dtype=torch.long)))))))
        _assert_close_torch(out_nb, out_pt, f"step {step} forward")
        (out_nb * out_nb).mean().backward()
        (out_pt * out_pt).mean().backward()
        _assert_close_torch(net.emb.weight.grad, emb_pt.weight.grad, f"step {step} emb.weight.grad")
        _assert_close_torch(net.fc1.weight.grad, fc1_pt.weight.grad, f"step {step} fc1.weight.grad")
        _assert_close_torch(net.fc1.bias.grad, fc1_pt.bias.grad, f"step {step} fc1.bias.grad")
        _assert_close_torch(net.fc2.weight.grad, fc2_pt.weight.grad, f"step {step} fc2.weight.grad")
        _assert_close_torch(net.fc3.weight.grad, fc3_pt.weight.grad, f"step {step} fc3.weight.grad")
        _assert_close_torch(net.fc3.bias.grad, fc3_pt.bias.grad, f"step {step} fc3.bias.grad")


@case("seeded random non-square Linear and Embedding forward/backward match PyTorch 2.15")
def random_linear_embedding_vs_torch(ctx):
    nb = ctx.solution
    rng = random.Random(ctx.seed)

    for trial in range(5):
        vocab = rng.randint(4, 9)
        d_in = rng.randint(3, 7)
        d_out = rng.randint(2, 6)
        use_bias = bool(trial % 2 == 0)
        b_size = rng.randint(1, 3)
        seq_len = rng.randint(2, 5)

        emb = nb.Embedding(vocab, d_in, generator=random.Random(trial * 10 + 1), dtype=dd.float64)
        lin = nb.Linear(d_in, d_out, bias=use_bias, generator=random.Random(trial * 10 + 2), dtype=dd.float64)

        emb_pt = nn.Embedding(vocab, d_in, dtype=torch.float64)
        lin_pt = nn.Linear(d_in, d_out, bias=use_bias, dtype=torch.float64)
        with torch.no_grad():
            emb_pt.weight.copy_(torch.tensor(emb.weight.tolist(), dtype=torch.float64))
            lin_pt.weight.copy_(torch.tensor(lin.weight.tolist(), dtype=torch.float64))
            if use_bias:
                lin_pt.bias.copy_(torch.tensor(lin.bias.tolist(), dtype=torch.float64))

        idx_vals = [[rng.randrange(vocab) for _ in range(seq_len)] for _ in range(b_size)]
        y_nb = lin(emb(nb.tensor(idx_vals, dtype=dd.int64)))
        y_pt = lin_pt(emb_pt(torch.tensor(idx_vals, dtype=torch.long)))
        _assert_close_torch(y_nb, y_pt, f"trial {trial} forward")

        (y_nb ** 2).sum().backward()
        (y_pt ** 2).sum().backward()
        _assert_close_torch(emb.weight.grad, emb_pt.weight.grad, f"trial {trial} emb.weight.grad")
        _assert_close_torch(lin.weight.grad, lin_pt.weight.grad, f"trial {trial} lin.weight.grad")
        if use_bias:
            _assert_close_torch(lin.bias.grad, lin_pt.bias.grad, f"trial {trial} lin.bias.grad")
