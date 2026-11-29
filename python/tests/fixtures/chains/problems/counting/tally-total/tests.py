from learnai.judge import case, check


@case("totals three values", public=True)
def three(ctx):
    check.equal(ctx.solution.tally(1.5, 2.0, 3.0).total(), 6.5, label="total")


@case("tally takes one list")
def one_list(ctx):
    check.equal(ctx.solution.tally([1.0, 2.0]).count(), 2, label="count")
    check.equal(ctx.solution.tally([1.0, 2.0]).total(), 3.0, label="total")
