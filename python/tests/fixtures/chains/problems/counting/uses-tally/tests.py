import tally

from learnai.judge import case, check


@case("the spread of three values", public=True)
def three(ctx):
    check.equal(ctx.call("spread", [1.0, 2.0, 6.0]), 6.0 - tally.mean([1.0, 2.0, 6.0]))


@case("the spread of one value")
def one(ctx):
    check.equal(ctx.call("spread", [4.0]), ctx.expected("spread", [4.0]))
