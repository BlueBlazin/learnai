from learnai.judge import case, check


@case("the mean of three values", public=True)
def three(ctx):
    check.equal(ctx.solution.tally(1.0, 2.0, 6.0).mean(), 3.0, label="mean")


@case("the mean of nothing")
def nothing(ctx):
    check.equal(ctx.solution.mean([]), 0.0, label="mean")
    check.equal(ctx.solution.tally().mean(), 0.0, label="mean")
