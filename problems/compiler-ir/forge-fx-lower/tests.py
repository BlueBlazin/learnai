"""Tests for forge-fx-lower, a lesson of the chain `forge`."""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from learnai.judge import case, check


def _assert_matches_pytorch(fg, mod, example_inputs, label, atol=1e-5, rtol=1e-4):
    mod.eval()
    g, weights = fg.from_fx(mod, example_inputs)
    g.validate()

    for w_name, arr in weights.items():
        check.that(w_name in g, f"{label}: weight {w_name!r} missing from lowered graph")
        check.that(
            g.node(w_name).attrs.get("is_weight") is True,
            f"{label}: weight input {w_name!r} must have is_weight=True",
        )
        check.that(
            isinstance(arr, np.ndarray) and arr.flags.c_contiguous,
            f"{label}: weights[{w_name!r}] must be a C-contiguous np.ndarray",
        )

    examples = (example_inputs,) if isinstance(example_inputs, torch.Tensor) else tuple(example_inputs)
    runtime_inputs = [nm for nm in g.inputs if not g.node(nm).attrs.get("is_weight", False)]
    check.equal(
        len(runtime_inputs),
        len(examples),
        label=f"{label}: non-weight input count",
    )
    feed = {nm: ex.detach().cpu().numpy() for nm, ex in zip(runtime_inputs, examples)}
    feed.update(weights)
    got_list = fg.eval_graph(g, feed)

    with torch.no_grad():
        ref_raw = mod(*examples)
    ref_list = (
        [t.detach().cpu().numpy() for t in ref_raw]
        if isinstance(ref_raw, (tuple, list))
        else [ref_raw.detach().cpu().numpy()]
    )
    check.equal(len(got_list), len(ref_list), label=f"{label}: output count")
    for idx, (got, ref) in enumerate(zip(got_list, ref_list)):
        tag = f"{label}[{idx}]" if len(ref_list) > 1 else label
        check.shape(got, ref.shape, label=tag)
        if np.issubdtype(ref.dtype, np.floating):
            check.allclose(got, ref.astype(np.float32), rtol=rtol, atol=atol, label=tag)
        else:
            check.equal(got, ref, label=tag)
    return g, weights, got_list


@case("worked example: TinyGate (nn.Linear with bias + F.softmax)", public=True)
def worked_example(ctx):
    fg = ctx.solution

    class TinyGate(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(3, 2, bias=True)
            with torch.no_grad():
                self.proj.weight.copy_(torch.tensor([[1.0, 0.0, -1.0], [0.5, 1.0, 0.0]]))
                self.proj.bias.copy_(torch.tensor([0.25, -0.5]))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.proj(x)
            return F.softmax(h, dim=-1)

    mod = TinyGate().eval()
    x = torch.tensor([[1.0, 2.0, 0.0], [-1.0, 0.5, 1.0]], dtype=torch.float32)
    _, weights, outs = _assert_matches_pytorch(fg, mod, x, "TinyGate")
    check.equal(sorted(weights.keys()), ["proj.bias", "proj.weight"], label="TinyGate weight names")
    expected = np.array([[0.320821, 0.679179], [0.222700, 0.777300]], dtype=np.float32)
    check.allclose(outs[0], expected, rtol=1e-4, atol=1e-5, label="TinyGate worked example values")


@case("RMSNorm and SwiGLU MLP with dotted get_attr and F.silu kwargs", public=True)
def rmsnorm_and_swiglu(ctx):
    fg = ctx.solution

    class RMSNorm(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.linspace(0.5, 1.5, dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * self.weight

    class SwiGLU(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = RMSNorm(12)
            self.w_gate = nn.Linear(12, 20, bias=False)
            self.w_up = nn.Linear(12, 20, bias=False)
            self.w_down = nn.Linear(20, 12, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.norm(x)
            return x + self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))

    torch.manual_seed(0)
    mod = SwiGLU().eval()
    x = torch.randn(2, 5, 12)
    _, weights, _ = _assert_matches_pytorch(fg, mod, x, "SwiGLU")
    check.that("norm.weight" in weights, "RMSNorm parameter 'norm.weight' must appear in weights")


@case("matmul vs @, method vs function transpose, slicing, and None unsqueeze", public=True)
def variants_and_getitem(ctx):
    fg = ctx.solution

    class Variants(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a = torch.transpose(x, 1, 2)
            b = x.transpose(1, 2)
            c = torch.matmul(x, a) + (x @ b)
            d = c[:, :-1, :]
            u = d[:, :, None, :].expand(2, 4, 3, 5)
            return u.sum(dim=2)

    torch.manual_seed(1)
    x = torch.randn(2, 5, 4)
    _assert_matches_pytorch(fg, Variants(), x, "Variants")


@case("multiple inputs, tuple return, activation modules, where, and F.linear", public=True)
def multi_io_and_leaf_modules(ctx):
    fg = ctx.solution

    class MultiIO(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.act1 = nn.SiLU()
            self.act2 = nn.ReLU()
            self.act3 = nn.Tanh()
            self.ident = nn.Identity()
            self.register_buffer("w", torch.randn(6, 4))
            self.register_buffer("b", torch.randn(6))

        def forward(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            z = self.ident(F.linear(x, self.w, self.b))
            out1 = self.act1(z) + self.act2(y)
            out2 = torch.where(z > y, self.act3(z), y)
            return out1, out2

    torch.manual_seed(2)
    mod = MultiIO().eval()
    x = torch.randn(3, 4)
    y = torch.randn(3, 6)
    _assert_matches_pytorch(fg, mod, (x, y), "MultiIO")


@case("pre-norm GQA Transformer block with shape unpacking and causal narrow")
def prenorm_gqa_block(ctx):
    fg = ctx.solution

    class MiniRMSNorm(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.linspace(0.7, 1.3, d))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * self.weight

    class MiniBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = MiniRMSNorm(16)
            self.q = nn.Linear(16, 16, bias=True)
            self.k = nn.Linear(16, 8, bias=False)
            self.v = nn.Linear(16, 8, bias=False)
            self.o = nn.Linear(16, 16, bias=True)
            self.gate = nn.Linear(16, 24, bias=False)
            self.up = nn.Linear(16, 24, bias=False)
            self.down = nn.Linear(24, 16, bias=False)
            self.register_buffer("causal", torch.triu(torch.full((16, 16), -1e9), diagonal=1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, T, C = x.shape
            h = self.norm(x)
            q = self.q(h).view(B, T, 4, 4).transpose(1, 2)
            k = self.k(h).view(B, T, 2, 4).transpose(1, 2)
            v = self.v(h).view(B, T, 2, 4).transpose(1, 2)
            k = k[:, :, None, :, :].expand(B, 2, 2, T, 4).reshape(B, 4, T, 4)
            v = v[:, :, None, :, :].expand(B, 2, 2, T, 4).reshape(B, 4, T, 4)
            scores = torch.matmul(q, k.transpose(-2, -1)) * 0.5
            scores = scores + self.causal.narrow(0, 0, T).narrow(1, 0, T)
            attn = F.softmax(scores, dim=-1)
            out = (attn @ v).transpose(1, 2).contiguous().view(B, T, C)
            x = x + self.o(out)
            return x + self.down(F.silu(self.gate(x)) * self.up(x))

    torch.manual_seed(3)
    mod = MiniBlock().eval()
    x = torch.randn(2, 6, 16)
    _assert_matches_pytorch(fg, mod, x, "MiniBlock")


@case("softmax lowering stays numerically stable on large logits")
def softmax_large_logits(ctx):
    fg = ctx.solution

    class SoftmaxPair(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return F.softmax(x, dim=-1), torch.softmax(x, dim=1)

    x = torch.tensor(
        [[[1000.0, 1001.0, 1002.0], [500.0, 499.0, 498.0]]],
        dtype=torch.float32,
    )
    _, _, outs = _assert_matches_pytorch(fg, SoftmaxPair(), x, "SoftmaxPair")
    for idx, arr in enumerate(outs):
        check.finite(arr, label=f"SoftmaxPair[{idx}] must not overflow to NaN")


@case("getitem integer index, ellipsis, size/unsqueeze/T/permute/reshape, and shared weights")
def getitem_and_shared_weights(ctx):
    fg = ctx.solution

    class IndexAndShared(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.shared = nn.Linear(4, 4, bias=True)
            self.scale = nn.Parameter(torch.tensor([1.5, 0.5, -1.0, 2.0]))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b_sz, t_len, _ = x.size()
            t_len2 = x.size(1)
            a = self.shared(x) * self.scale
            b = self.shared(a) * self.scale
            sl = b[:, 1, :]  # (2, 4)
            sl_t = sl.T  # (4, 2) via getattr(.T)
            ep = b[..., 0:4:2]  # (2, 3, 2)
            p = torch.permute(ep, (0, 2, 1))  # (2, 2, 3)
            r = torch.reshape(p, (b_sz, t_len, 2))  # (2, 3, 2)
            nar = torch.narrow(b, 1, 0, t_len2).mean(dim=1)  # (2, 4)
            return (
                sl.unsqueeze(-1)
                + sl_t.T.unsqueeze(-1)
                + r.sum(dim=1).sum(dim=-1, keepdim=True).unsqueeze(-1)
                + nar.unsqueeze(-1)
            )

    torch.manual_seed(4)
    mod = IndexAndShared().eval()
    x = torch.randn(2, 3, 4)
    g, weights, _ = _assert_matches_pytorch(fg, mod, x, "IndexAndShared")
    weight_inputs = [nm for nm in g.inputs if g.node(nm).attrs.get("is_weight", False)]
    check.equal(len(weights), 3, label="shared weights registered once (3 unique weights)")
    check.equal(len(weight_inputs), 3, label="graph has exactly 3 weight inputs")


@case("unsupported FX modules, functions, methods, and attributes raise GraphError")
def unsupported_fx_raises(ctx):
    fg = ctx.solution
    x = torch.randn(2, 4)

    class BadModule(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln = nn.LayerNorm(4)

        def forward(self, t: torch.Tensor) -> torch.Tensor:
            return self.ln(t)

    class BadFunc(nn.Module):
        def forward(self, t: torch.Tensor) -> torch.Tensor:
            return torch.sin(t)

    class BadMethod(nn.Module):
        def forward(self, t: torch.Tensor) -> torch.Tensor:
            return t.clamp(min=0.0)

    class BadAttr(nn.Module):
        def forward(self, t: torch.Tensor) -> torch.Tensor:
            return t + t.ndim

    check.raises(fg.GraphError, fg.from_fx, BadModule(), x, label="unsupported nn.LayerNorm")
    check.raises(fg.GraphError, fg.from_fx, BadFunc(), x, label="unsupported torch.sin")
    check.raises(fg.GraphError, fg.from_fx, BadMethod(), x, label="unsupported Tensor.clamp")
    check.raises(fg.GraphError, fg.from_fx, BadAttr(), x, label="unsupported getattr(.ndim)")


@case("random shapes and linear-attention blocks match PyTorch")
def random_blocks_property(ctx):
    fg = ctx.solution

    def prop(rng):
        b = int(rng.integers(1, 3))
        t = int(rng.integers(2, 5))
        d_in = int(rng.integers(3, 7))
        d_mid = int(rng.integers(4, 9))
        seed = int(rng.integers(0, 10_000))
        torch.manual_seed(seed)

        class RandBlock(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc1 = nn.Linear(d_in, d_mid, bias=bool(seed % 2 == 0))
                self.fc2 = nn.Linear(d_mid, d_in, bias=True)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                bs, seq, dim = x.shape
                h = F.silu(self.fc1(x))
                scores = F.softmax((x @ x.transpose(-2, -1)) * 0.25, dim=-1)
                ctx_vec = torch.matmul(scores, self.fc2(h))
                return ctx_vec.reshape(bs, seq, dim) + x

        mod = RandBlock().eval()
        x = torch.randn(b, t, d_in)
        _assert_matches_pytorch(fg, mod, x, f"RandBlock({b},{t},{d_in}->{d_mid})")

    check.forall(prop, trials=6)
