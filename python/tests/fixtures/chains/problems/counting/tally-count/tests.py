from learnai.judge import case, check


@case("counts three values", public=True)
def three(ctx):
    check.equal(ctx.solution.tally(1, 2, 3).count(), 3, label="count")


@case("counts no values")
def none(ctx):
    check.equal(ctx.solution.Tally().count(), 0, label="count")
