"""Tests for forge-memory-planner, a lesson of the chain `forge`."""

from learnai.judge import case, check


def _indep_align_up(nbytes: int, align: int) -> int:
    if nbytes == 0:
        return 0
    return ((nbytes + align - 1) // align) * align


def _indep_verify_plan(liveness, plan, expected_align: int) -> None:
    """Independent invariant checker for ArenaPlan (does not call solution.verify_arena_plan)."""
    check.equal(plan.align, expected_align, label="plan.align")
    expected_naive = sum(_indep_align_up(max(iv.nbytes, 4), expected_align) for iv in liveness)
    check.equal(plan.naive_bytes, expected_naive, label="plan.naive_bytes")

    if not liveness:
        check.equal(plan.total_bytes, 0, label="empty liveness total_bytes")
        check.equal(plan.offsets, {}, label="empty liveness offsets")
        return

    ranges: list[tuple[object, int, int]] = []
    max_end = 0
    for iv in liveness:
        check.that(iv.name in plan.offsets, f"buffer {iv.name!r} missing from plan.offsets")
        off = plan.offsets[iv.name]
        sz = _indep_align_up(max(iv.nbytes, 4), expected_align)
        check.that(off >= 0, f"offset for {iv.name!r} must be non-negative, got {off}")
        check.that(
            off % expected_align == 0,
            f"offset {off} for {iv.name!r} is not aligned to {expected_align} bytes",
        )
        check.that(
            off + sz <= plan.total_bytes,
            f"buffer {iv.name!r} range [{off}, {off + sz}) exceeds total_bytes {plan.total_bytes}",
        )
        max_end = max(max_end, off + sz)
        ranges.append((iv, off, off + sz))

    check.equal(plan.total_bytes, max_end, label="total_bytes equals max(offset + aligned_size)")

    for i in range(len(ranges)):
        iv_a, s_a, e_a = ranges[i]
        for j in range(i + 1, len(ranges)):
            iv_b, s_b, e_b = ranges[j]
            time_overlap = iv_a.birth <= iv_b.death and iv_b.birth <= iv_a.death
            byte_overlap = s_a < e_b and s_b < e_a
            check.that(
                not (time_overlap and byte_overlap),
                f"concurrently live buffers {iv_a.name!r} [{iv_a.birth},{iv_a.death}] and "
                f"{iv_b.name!r} [{iv_b.birth},{iv_b.death}] overlap in arena bytes: "
                f"[{s_a}, {e_a}) vs [{s_b}, {e_b})",
            )


@case("worked example: 4 buffers pack into 1280 B with alignment and slot reuse", public=True)
def worked_example(ctx):
    # Catches bump_allocator_no_reuse, no_alignment, strict_overlap_ignores_touching
    fg = ctx.solution
    ivs = [
        fg.LiveInterval("x", 0, 0, 100, "x"),
        fg.LiveInterval("h1", 0, 2, 512, "h1"),
        fg.LiveInterval("h2", 1, 2, 200, "h2"),
        fg.LiveInterval("out", 2, 3, 300, "out"),
    ]
    orig = list(ivs)
    plan = fg.plan_arena(ivs, align=256)
    check.equal(ivs, orig, label="liveness input not mutated")

    _indep_verify_plan(ivs, plan, expected_align=256)
    check.that(fg.verify_arena_plan(ivs, plan), "verify_arena_plan accepts valid worked example plan")
    check.equal(plan.naive_bytes, 1536, label="worked example naive_bytes")
    check.at_most("total_bytes", plan.total_bytes, 1280, unit="bytes")


@case("align_up rounds up to alignment boundary and rejects invalid arguments", public=True)
def align_up_contract(ctx):
    # Catches no_alignment
    fg = ctx.solution
    check.equal(fg.align_up(0, 256), 0, label="align_up(0, 256)")
    check.equal(fg.align_up(1, 256), 256, label="align_up(1, 256)")
    check.equal(fg.align_up(255, 256), 256, label="align_up(255, 256)")
    check.equal(fg.align_up(256, 256), 256, label="align_up(256, 256)")
    check.equal(fg.align_up(257, 256), 512, label="align_up(257, 256)")
    check.equal(fg.align_up(17, 64), 64, label="align_up(17, 64)")
    check.equal(fg.align_up(64, 64), 64, label="align_up(64, 64)")
    check.equal(fg.align_up(13, 1), 13, label="align_up(13, 1)")

    check.raises(ValueError, fg.align_up, -1, 256, label="align_up negative nbytes")
    check.raises(ValueError, fg.align_up, 64, 0, label="align_up zero align")
    check.raises(ValueError, fg.align_up, 64, -16, label="align_up negative align")


@case("intervals_overlap implements closed-interval intersection including touching endpoints", public=True)
def intervals_overlap_contract(ctx):
    # Catches strict_overlap_ignores_touching
    fg = ctx.solution
    iv = fg.LiveInterval
    a = iv("a", 0, 1, 256, "a")
    b = iv("b", 1, 2, 256, "b")
    c = iv("c", 2, 3, 256, "c")
    wide = iv("w", 0, 4, 256, "w")
    point = iv("p", 2, 2, 256, "p")

    check.equal(fg.intervals_overlap(a, b), True, label="touching [0,1] and [1,2] overlap")
    check.equal(fg.intervals_overlap(b, a), True, label="touching [1,2] and [0,1] overlap")
    check.equal(fg.intervals_overlap(a, c), False, label="disjoint [0,1] and [2,3]")
    check.equal(fg.intervals_overlap(c, a), False, label="disjoint [2,3] and [0,1]")
    check.equal(fg.intervals_overlap(wide, b), True, label="nested [0,4] and [1,2]")
    check.equal(fg.intervals_overlap(point, point), True, label="single-step [2,2] overlaps itself")
    check.equal(fg.intervals_overlap(point, b), True, label="[2,2] touches [1,2]")
    check.equal(fg.intervals_overlap(point, a), False, label="[2,2] disjoint from [0,1]")


@case("6-step sequential chain reuses two slots: total_bytes <= 2048 vs naive 6144", public=True)
def sequential_chain_reuse(ctx):
    # Catches bump_allocator_no_reuse and strict_overlap_ignores_touching
    fg = ctx.solution
    ivs = [fg.LiveInterval(f"t{i}", i, i + 1, 1024, f"t{i}") for i in range(6)]
    plan = fg.plan_arena(ivs, align=256)
    _indep_verify_plan(ivs, plan, expected_align=256)
    check.that(fg.verify_arena_plan(ivs, plan), "verify_arena_plan accepts sequential chain plan")
    check.equal(plan.naive_bytes, 6144, label="sequential chain naive_bytes")
    check.at_most("total_bytes", plan.total_bytes, 2048, unit="bytes")


@case("decreasing-size placement avoids chronological fragmentation trap (1792 B vs 2816 B)")
def decreasing_size_beats_chronological(ctx):
    # Catches chronological_no_size_sort and bump_allocator_no_reuse
    fg = ctx.solution
    ivs = [
        fg.LiveInterval("small_0", 0, 3, 256, "small_0"),
        fg.LiveInterval("big_0", 0, 1, 1024, "big_0"),
        fg.LiveInterval("small_1", 1, 4, 256, "small_1"),
        fg.LiveInterval("big_1", 2, 3, 1280, "big_1"),
    ]
    plan = fg.plan_arena(ivs, align=256)
    _indep_verify_plan(ivs, plan, expected_align=256)
    check.that(fg.verify_arena_plan(ivs, plan), "verify_arena_plan accepts packed plan")
    check.equal(plan.naive_bytes, 2816, label="fragmentation trap naive_bytes")
    check.at_most("total_bytes", plan.total_bytes, 1792, unit="bytes")


@case("verify_arena_plan catches missing buffers, bad offsets, bounds errors, and live overlaps")
def verify_arena_plan_diagnostics(ctx):
    # Catches verify_misses_overlap, verify_ignores_alignment, strict_overlap_ignores_touching
    fg = ctx.solution
    ivs = [
        fg.LiveInterval("a", 0, 1, 256, "a"),
        fg.LiveInterval("b", 1, 2, 256, "b"),
        fg.LiveInterval("c", 2, 3, 256, "c"),
    ]
    # Valid: a and c share offset 0 (disjoint lifetimes), b at 256
    valid = fg.ArenaPlan(total_bytes=512, offsets={"a": 0, "b": 256, "c": 0}, align=256, naive_bytes=768)
    check.equal(fg.verify_arena_plan(ivs, valid), True, label="valid reuse accepted")

    # Missing buffer
    missing = fg.ArenaPlan(total_bytes=512, offsets={"a": 0, "b": 256}, align=256, naive_bytes=768)
    check.equal(fg.verify_arena_plan(ivs, missing), False, label="missing buffer rejected")

    # Negative offset
    neg = fg.ArenaPlan(total_bytes=512, offsets={"a": -256, "b": 0, "c": 256}, align=256, naive_bytes=768)
    check.equal(fg.verify_arena_plan(ivs, neg), False, label="negative offset rejected")

    # Unaligned offset
    unaligned = fg.ArenaPlan(total_bytes=1024, offsets={"a": 0, "b": 384, "c": 0}, align=256, naive_bytes=768)
    check.equal(fg.verify_arena_plan(ivs, unaligned), False, label="unaligned offset rejected")

    # Exceeds total_bytes
    oob = fg.ArenaPlan(total_bytes=256, offsets={"a": 0, "b": 256, "c": 0}, align=256, naive_bytes=768)
    check.equal(fg.verify_arena_plan(ivs, oob), False, label="out-of-bounds range rejected")

    # Overlapping concurrently live buffers (touching at step 1: a [0,1] and b [1,2] both at 0)
    overlap = fg.ArenaPlan(total_bytes=512, offsets={"a": 0, "b": 0, "c": 256}, align=256, naive_bytes=768)
    check.equal(fg.verify_arena_plan(ivs, overlap), False, label="live overlap at touching step rejected")

    # Aligned slot size exceeds total_bytes (nbytes=100 rounds up to 256 > total_bytes=128)
    small_iv = [fg.LiveInterval("s", 0, 1, 100, "s")]
    raw_fit_only = fg.ArenaPlan(total_bytes=128, offsets={"s": 0}, align=256, naive_bytes=256)
    check.equal(
        fg.verify_arena_plan(small_iv, raw_fit_only),
        False,
        label="aligned slot size exceeding total_bytes rejected",
    )

    # Two overlapping nbytes=0 buffers both at offset 0 must fail due to 4-byte floor
    zero_ivs = [
        fg.LiveInterval("z0", 0, 1, 0, "z0"),
        fg.LiveInterval("z1", 0, 1, 0, "z1"),
    ]
    zero_overlap = fg.ArenaPlan(total_bytes=256, offsets={"z0": 0, "z1": 0}, align=256, naive_bytes=512)
    check.equal(
        fg.verify_arena_plan(zero_ivs, zero_overlap),
        False,
        label="overlapping zero-byte buffers at same offset rejected",
    )


@case("empty liveness, zero-byte buffers, custom alignment, and end-to-end fused MLP pipeline")
def edge_cases_and_fused_pipeline(ctx):
    fg = ctx.solution
    # Empty liveness
    empty_plan = fg.plan_arena([], align=256)
    _indep_verify_plan([], empty_plan, expected_align=256)
    check.equal(fg.verify_arena_plan([], empty_plan), True, label="empty plan valid")

    # Zero-byte buffer gets minimum 4-byte floor aligned up to align=64
    z_ivs = [
        fg.LiveInterval("z0", 0, 1, 0, "z0"),
        fg.LiveInterval("z1", 0, 1, 12, "z1"),
    ]
    z_plan = fg.plan_arena(z_ivs, align=64)
    _indep_verify_plan(z_ivs, z_plan, expected_align=64)
    check.equal(z_plan.total_bytes, 128, label="two overlapping tiny/zero buffers need 2 * 64 B")
    check.equal(fg.verify_arena_plan(z_ivs, z_plan), True, label="zero-byte floor plan valid")

    # End-to-end 6-layer matmul chain through build_fused_plan -> compute_liveness -> plan_arena
    g = fg.Graph()
    g.add_input("x", (8, 32))  # 1024 B
    prev = "x"
    for i in range(6):
        w = f"w{i}"
        g.add_input(w, (32, 32), is_weight=True)
        out = f"h{i}"
        g.add_node(out, "matmul", (prev, w))
        prev = out
    g.set_outputs([prev])

    kplan = fg.build_fused_plan(g)
    ivs = fg.compute_liveness(kplan)
    ap = fg.plan_arena(ivs, align=256)
    _indep_verify_plan(ivs, ap, expected_align=256)
    check.that(fg.verify_arena_plan(ivs, ap), "end-to-end MLP arena plan is valid")
    check.at_most("total_bytes", ap.total_bytes, 2048, unit="bytes")
    check.that(ap.total_bytes < ap.naive_bytes, "arena reuse strictly beats naive_bytes")


@case("property: random live intervals always yield valid, aligned, overlap-free, compact arenas")
def property_random_arenas(ctx):
    fg = ctx.solution

    def prop(rng):
        n = int(rng.integers(5, 18))
        horizon = int(rng.integers(6, 15))
        align = int(rng.choice([64, 128, 256]))
        ivs = []
        for i in range(n):
            b = int(rng.integers(0, horizon))
            d = int(rng.integers(b, horizon + 1))
            nbytes = int(rng.choice([0, 4, 60, 128, 256, 300, 512, 768, 1024, 1536]))
            ivs.append(fg.LiveInterval(f"b{i}", b, d, nbytes, f"b{i}"))

        plan = fg.plan_arena(ivs, align=align)
        _indep_verify_plan(ivs, plan, expected_align=align)
        check.equal(fg.verify_arena_plan(ivs, plan), True, label="verify_arena_plan agrees")

        # Lower bound: aligned simultaneous peak live bytes
        aligned_ivs = [
            fg.LiveInterval(iv.name, iv.birth, iv.death, _indep_align_up(max(iv.nbytes, 4), align), iv.root)
            for iv in ivs
        ]
        min_possible = fg.peak_live_bytes(aligned_ivs)
        check.that(
            plan.total_bytes >= min_possible,
            f"total_bytes {plan.total_bytes} cannot be below aligned peak {min_possible}",
        )
        check.that(
            plan.total_bytes <= plan.naive_bytes,
            f"total_bytes {plan.total_bytes} exceeded naive_bytes {plan.naive_bytes}",
        )

    check.forall(prop, trials=20)
