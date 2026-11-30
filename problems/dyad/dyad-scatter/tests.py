"""Tests for dyad-scatter, a lesson of the chain `dyad`."""

from learnai.judge import case, check

# TODO(author): replace with real cases. At least one public and one hidden case; every
# mutant must fail at least one of them. `ctx.solution` is the learner's whole library
# file, so call what this lesson adds through it. A submit also runs the cases of the
# earlier lessons of the chain; these cases cover this lesson only.


@case("TODO(author): a small worked example", public=True)
def worked_example(ctx):
    dyad = ctx.solution
    check.equal(callable(dyad.Tensor), True, label="Tensor")


@case("TODO(author): what the mutants get wrong")
def hidden_example(ctx):
    dyad = ctx.solution
    check.equal(callable(dyad.Tensor), True, label="Tensor")
