# Problem production process

How a problem gets from an idea into the catalog: research, specification, kit work,
authoring, verification, and commit. This is the working procedure for the next batch.
It records what was done for the first 213 problems (2026-11-14 to 2026-11-16), recovered
from the session transcripts, the commit history, and the briefs that were sent.

What a problem *is* (files, test API, judges, kit, house style, tolerances, mutants) is in
[`PROBLEM_AUTHORING.md`](PROBLEM_AUTHORING.md). The catalog and its specs are in
[`CURRICULUM.md`](CURRICULUM.md). This document does not repeat either.

Two labels are used throughout:

- **[Recommended]** marks a step that was *not* past practice. It is proposed here because
  of a defect or a gap listed in sections 7 and 8. Everything unmarked was done.
- **[Tooling]** marks a check that a command enforces. **[Judgment]** marks a check that
  relied on the author or the manager reading something.

All commands run from the repository root. `learnai` below abbreviates

```sh
uv run --project python --extra jax --extra mlx --extra models --extra editor learnai
```

and `ruff` abbreviates the same prefix with `ruff` in place of `learnai`. Always pass the
extras.

## 1. Roles and standing rules

| role | who | does |
|---|---|---|
| owner | the person | sets scope and standards, answers the decisions the manager brings, reviews at checkpoints |
| manager | the main session | plans, writes briefs, runs one subagent at a time, re-checks each batch, commits |
| researcher | subagent | surveys primary sources and writes or extends the catalog specs |
| kit engineer | subagent | extends `python/` (kit, judge) and its tests before the batches that need it |
| author | subagent | writes one batch of problems and verifies them |
| reviewer | subagent | reads a finished batch cold and tries to break it; see section 4, step 6 |

Rules the owner set, in the owner's words where they set a standard:

- **Orchestration.** "Spawn Fable 5.2 subagents at Medium thinking effort ... Instead of
  reusing spawned subagents for new tasks, spawn new subagents to keep context clean. You
  act as the manager and orchestrator, stepping in if necessary." Every problem subagent so
  far was a general-purpose Fable 5.2 agent at medium effort. An interrupted subagent was
  resumed, not replaced.
- **One at a time.** "Having so many subagents is eating through my quota. Can you pause
  all but 1 and go sequentially instead??" Milestones 1 and 2 ran up to nine authors in
  parallel; everything after ran one subagent at a time. Sequential is the rule.
- **Cheaper models.** "For well defined tasks, you can actually even use Sonnet 5.5
  subagents and then verify everything yourself or using a verified Fable 5.2 subagent."
  (2026-11-20; no problem has been authored this way yet.)
- **Currency.** "Always use web search and official docs to find out the latest version of
  libraries so you do not use outdated versions." For models: "you won't get very far with
  those outdated models. I am ok with models up to 4B params (though at 4B I prefer 8-bit
  quantized to manage weights). But preferably safetensors only."
- **Design first.** "Don't just go off one-shotting it. First propose a well thought out
  design to me."
- **Git.** Local commits per step; never push.
- **Hardware.** Apple M1 Max, 64 GB, no NVIDIA GPU: "just add unit tests for now".

## 2. The pipeline at a glance

| # | step | who | output |
|---|---|---|---|
| 1 | Research | researcher, then manager | sourced inventory; facts marked verified or not |
| 2 | Specification | researcher writes, manager reads, owner decides open points | rows and spec paragraphs in `CURRICULUM.md`, committed |
| 3 | Kit and judge work | kit engineer, then manager | kit objects, tests, guide sections, committed |
| 4 | Authoring | author | one batch of complete problems, uncommitted, with a report |
| 5 | Batch acceptance | manager | batch re-validated and committed |
| 6 | Independent review | reviewer | findings fixed before the commit |
| 7 | Closing pass | manager | whole catalog validated, suites green, figures seen in the app |

## 3. Research and specification

### Step 1. Research

- **Who.** A researcher subagent; the manager compares the result with the catalog.
- **In.** The owner's goal in their own words, the tracks and counts wanted, the existing
  catalog, and what the judge and kit can express (`ARCHITECTURE.md` section 3,
  `PROBLEM_AUTHORING.md`).
- **How.** By web search and reading, not from memory ("your training data is stale" was
  in every research brief). Sources in order of trust: a model's `config.json` and model
  card, the paper or technical report, official docs, the reference implementation
  (`transformers`, `mlx-lm`, vLLM, llama.cpp). News and social posts are leads only.
  Where an engine and a paper disagree, the spec says which one the problem follows.
- **Out.** Every claim labeled as verified against a primary source (with the URL) or as
  secondary or inferred. The catalog's record of this is the
  [Sources](CURRICULUM.md#sources) section of `CURRICULUM.md`, which dates the check and
  lists what was *not* re-verified. Topics that are outdated, removed upstream, or not
  judgeable deterministically are dropped and listed
  ([section 7](CURRICULUM.md#7-coverage-notes-and-deliberate-omissions)).
- **Limit of this step.** Research establishes what exists and where it is specified. It
  does not settle the mechanics: the 2026-11-20 architecture survey states that it read
  configs and cards but no modeling code. The author re-verifies each named source when
  writing the problem (step 4).

**Library versions and house models** were confirmed by doing, not by reading alone:
versions from live registry queries, then installed (`VERSIONS.md`); candidate models
found by search, then downloaded, loaded in `transformers` and `mlx-lm`, and matched with
a from-scratch forward pass (largest logit error 8.4e-5) before the choice was final. The
verified facts are in `PROBLEM_AUTHORING.md` section 15 and supersede the curriculum
where they differ. Assets are pinned by a full 40-character revision.

### Step 2. Specification

- **Who.** The researcher writes the specs; the manager reads the whole document and
  commits it; the owner decides what the manager brings.
- **Format.** One table row and one spec paragraph of two to four sentences per problem,
  as defined in [`CURRICULUM.md` section 1](CURRICULUM.md#1-how-to-read-this-document):
  what the learner implements (named function or interface), the learning goal, how it is
  judged, the mutants, the named source, and `[kit: X]` for kit that does not exist. The
  bar from the brief: "specific enough that two different authors would write essentially
  the same problem."
- **Also delivered.** Kit additions with proposed interfaces
  ([section 3](CURRICULUM.md#3-kit-additions-needed)), the partition into author batches
  ([section 5](CURRICULUM.md#5-author-batches-for-m2)), and the open decisions
  ([section 8](CURRICULUM.md#8-decisions-and-risks-for-the-owner)).
- **Script-checked [Tooling, ad hoc].** Unique ids, every prerequisite exists, every
  problem has a spec, batches partition the set. This was a throwaway script by the
  researcher; nothing in the repository repeats it.
- **Owner's part, as practiced.** The owner chose scope, frameworks, the model size limit,
  and a review checkpoint after the first 12 problems ("Milestone 2 copies this statement
  style, difficulty, and hint depth about 70 more times, so changes are cheapest now";
  the answer was "Yes, continue"). The owner did not review the 213 specs one by one. The
  curriculum's five open decisions were recorded in section 8 and settled by the manager,
  the model choice by testing.
- **[Recommended]** Because the owner asked to see a design before a large build, show
  the owner the list of new problems (id, one line, source, real model if any) and the
  open decisions before authoring starts, and record the date each spec's source was
  checked.
- **Where the new specs go.** Add the track table and specs to `CURRICULUM.md`, a
  `track.toml` per new module (with `core`), and the module in an `areas/<id>.toml`
  (`ARCHITECTURE.md` section 3.3).

## 4. Building a batch

### Step 3. Kit and judge work first

- **Who.** One kit engineer subagent per milestone, before any author who needs it.
- **In.** The "needed" kit list from the specs, every spec paragraph that names a kit
  object ("let the problem specs drive each interface"), and **the judge, kit, and guide
  problems that the previous authors reported**. Each milestone's kit brief opened with
  that list of fixes.
- **Out.** Kit objects under `python/src/learnai/kit/`, unit tests under `python/tests/`,
  and a section in `PROBLEM_AUTHORING.md` (rules:
  [Adding a kit object](PROBLEM_AUTHORING.md#adding-a-kit-object)). Library behavior the
  kit imitates is checked against official docs *and* by running it, and what could not
  be verified is written down in the guide.
- **Definition of done.**

  ```sh
  uv run --project python --extra jax --extra mlx --extra models --extra editor pytest python/tests
  learnai validate --all          # three times
  ruff check python
  ```

- **Manager.** Re-runs `pytest` and `learnai validate --all`, mirrors contract changes
  into `ARCHITECTURE.md`, commits.

### Step 4. Authoring

- **Unit of work.** One author subagent per batch; a batch is problems that share a track
  or kit knowledge. Sizes used: 3 or 4 (first 12), 4 or 5 (milestones 2 to 4), 4 to 6
  (milestone 5), 2 per batch for capstones. A milestone 5 batch took about 30 to 40
  minutes.
- **Brief.** A shared brief plus a short per-batch message (section 5). From milestone 5
  the shared brief was a file the manager wrote once and amended when a batch exposed a
  problem; each author was told to read it first.
- **What the author does, in order.**
  1. Reads the guide sections named in the brief, the exemplar
     `problems/foundations/stable-softmax/` in full, the two or three nearest existing
     problems, each prerequisite, and its rows and spec paragraphs in `CURRICULUM.md`.
  2. Verifies each spec against its named source by web search or by reading the code or
     paper, and against the installed library by running it. Where the spec is wrong,
     ambiguous, or names a mutant that cannot fail, the author fixes it in the problem,
     keeps the id and the learning goal, and reports the change.
  3. Scaffolds with `learnai new <track>/<id>` and writes every file
     ([directory format](PROBLEM_AUTHORING.md#2-directory-format),
     [house style](PROBLEM_AUTHORING.md#8-statement-house-style),
     [mutants](PROBLEM_AUTHORING.md#11-mutants)). Worked examples use numbers obtained
     by running the reference, "never invented". Reference outputs for real-model
     problems come from a committed `fixtures/make.py` that uses the real libraries, not
     from the reference solution.
  4. Runs the checks of section 4.1 and the
     [guide's checklist](PROBLEM_AUTHORING.md#16-checklist-before-you-open-a-pull-request).
  5. Reports in under 250 words: per problem the public and hidden case counts, mutant
     count, and submit time per framework; sources verified; **sources quoted from
     memory**; spec corrections; judge, kit, or guide problems; anything flaky, slow, or
     not done. Does not commit.
- **Boundaries.** Only its own problem directories. Never `python/`, `docs/`, other
  problems, or the model directory. A kit gap is worked around with a local helper in
  `tests.py` and reported. No subagents of its own.

### 4.1 The checks, in order

| # | check | command or method | enforced by |
|---|---|---|---|
| 1 | Metadata, files, `forbidden` names, no `TODO(author)` | `learnai validate <id> -v` | [Tooling] |
| 2 | Every reference accepted on a full submit (public and hidden cases), in each listed framework | same | [Tooling] |
| 3 | Frameworks agree: the JAX and MLX references are judged against the torch oracle within the case tolerances | same | [Tooling] |
| 4 | Every starter runs and is rejected | same | [Tooling] |
| 5 | Every mutant rejected | same | [Tooling] |
| 6 | Not flaky: the validation repeated, two times for numeric problems, three for simulated-clock, service, speed, GPU cost, and memory cases | repeat `learnai validate <id>` | [Judgment] (author reports the count) |
| 7 | Time: no "cases took more than 3 s" warning; statistical cases under about 3 s in every framework | `learnai validate <id> -v`, `learnai submit <id> -f <fw> --reference` | warning only; [Judgment] |
| 8 | Lint | `ruff check problems/<track>/<id>` | [Tooling] |
| 9 | Fairness: at least one alternative correct solution per problem is accepted | `learnai submit <id> -f <fw> --solution <path>` | [Judgment] |
| 10 | Each mutant fails for the reason on its `# BUG:` line | `learnai submit <id> --mutant <name>` | [Judgment] |
| 11 | The starter's failure is one a beginner can act on | `learnai run <id> -f <fw> --starter` | [Judgment] |
| 12 | Statement, hints, and editorial read cleanly top to bottom (symbols defined before use, plain concise prose, no leaked hints); editorial teaches and cites; figures readable in light and dark | reading; the app | [Judgment] |
| 13 | Sources: every formula and system behavior checked against the named source | web search, reading code | [Judgment] |

What the terms mean here. A **mutant** is a wrong solution in the oracle framework with
one realistic bug; it is **killed** (rejected) when a full submit ends `wrong_answer`,
`runtime_error`, or `time_limit`. Mutants run only in the oracle framework. A mutant that
survives means a test is missing: add the case, never delete the mutant.
[`validate` in full](PROBLEM_AUTHORING.md#what-learnai-validate-enforces).

**Determinism** is by construction (float32, randomness as an input, simulated clocks:
[guide section 3](PROBLEM_AUTHORING.md#3-the-two-rules-that-keep-judging-exact)) and is
observed only through check 6. `validate` runs speed and service problems serially after
the parallel batch, so `judges` must list every judge type used.

**When a check fails.** The author fixes the problem, not the check: a surviving mutant
gets a new case; a mutant that cannot fail is replaced by one that can, and the report
says so; a tolerance is not loosened to turn a case green; a slow JAX case gets fewer
distinct shapes or less work, not a higher limit; a spec that contradicts its source is
corrected in the problem. A judge or kit bug is reported, not patched, and goes to the
next kit engineer (step 3).

### 4.2 Problems that need weights or hardware

| kind | how it was verified on the owner's machine | never verified |
|---|---|---|
| Real model (`[[assets]]`) | Weights on disk under `.learnai/models/`. `learnai validate <id> --require-assets` so nothing is skipped, twice per framework. `LEARNAI_MODELS_DIR=/nonexistent learnai submit <id> --reference`: synthetic cases run, the verdict is "assets missing", the starter is still rejected. Fixtures are small, committed, and regenerated by `fixtures/make.py` (needs `--extra models`). At least one mutant is catchable only by a real-weight case. | nothing |
| MLX-only (`requires = "mlx-gpu"`) | Runs on this machine's GPU. Every API checked against the MLX docs for the installed version and by running it. Validated three or four times because cost and memory cases must be stable; once with `LEARNAI_HARDWARE=cpu`. Cost cases are exact counts, never wall-clock thresholds. | nothing |
| CUDA (`requires = "cuda"`) | CPU logic cases decide validation here, using the kit stand-ins of [guide section 18](PROBLEM_AUTHORING.md#18-cuda-problems). **Every mutant must be rejected by a CPU case.** A reference ends "hardware missing" with all CPU cases passing. `LEARNAI_HARDWARE=cpu,cuda` must not crash the harness. GPU cases are few, simple, written from the PyTorch docs, and the statement says which facts were checked only on the CPU. | every `requires="cuda"` case; the Triton shim against real Triton |

`learnai validate` reports what it could not see on every run ("14 passed with cases that
could NOT be validated on this machine").

### Step 5. Batch acceptance and commit (manager)

Done for a batch meant: the author's report claims every check of 4.1, and the manager has
done the following.

1. Read the report: spec corrections, anything "from memory", anything "not done".
2. Re-run the gate on exactly the batch **[Tooling]**:

   ```sh
   learnai validate <id> <id> ...
   git status --short
   ```

   Every changed path must be inside the batch's directories.
3. Spot-check **[Judgment]**: read part of a statement; for a capstone, run a reference
   submit and confirm the per-stage counts; check a doubtful citation by web search (one
   editorial's author list was removed this way).
4. Commit the batch alone: its problem directories and a new `track.toml` if any. The
   message names the batch and lists the ids, for example
   `Problems: frontier track, first batch for milestone 5 (203)` with the count of
   problems after the commit. Nothing else rides along.
5. Carry reported judge, kit, and guide problems to the next kit engineer, and add any
   new process rule to the shared brief before the next author starts.

In milestone 2 (parallel authors) the manager committed on the author's report and ran
`learnai validate --all` only at the end of the milestone. From milestone 3 the re-run in
item 2 preceded every commit. Item 2 before every commit is the rule.

### Step 6. Independent review

Through milestone 5 no problem was read by a second subagent: the manager's spot checks
were the only review. From the architecture set (2026-11-21, 24 problems in six batches)
every batch is reviewed before its commit, and every one of the six reviews found
defects that validation had passed: an honest solution rejected, a wrong or cheating
solution accepted, a fact that contradicted its source (section 7, items 11 to 19).
Review is therefore part of the procedure, not an option:

1. After step 5 item 2 and before the commit, give the batch to a fresh Fable 5.2
   reviewer with the brief in section 5.3. The reviewer changes no file.
2. Resume the author (not a new one) with the numbered findings and the folder of the
   reviewer's counterexamples; the author fixes and reports per finding.
3. The manager re-runs step 5 item 2 and submits the reviewer's counterexamples: every
   cheat and wrong variant must now be rejected and every honest solution accepted.
4. Commit the batch alone, then write the spec corrections back to `CURRICULUM.md` in a
   second commit.

A reviewed batch of four to six problems took about 35 minutes to write, 15 to 25 to
review, and 15 to 30 to fix.

### Step 7. Closing pass (manager)

After the last batch of a milestone:

```sh
learnai validate --all             # every problem; read every warning
uv run --project python --extra jax --extra mlx --extra models --extra editor pytest python/tests
ruff check python problems
```

Then: look at the new figures in the app in light and dark (`pnpm dev:real`), grep new
SVGs for hard-coded colors, update `CURRICULUM.md` totals and each module's `core` list,
and tell the owner what was *not* verified. Also write the authors'
spec corrections back into `CURRICULUM.md` (see section 8).

## 5. Brief templates

Distilled from the briefs that were sent. Fill the braces.

### 5.1 Author, shared part

```text
You are a problem author for Learn AI, a local desktop app for practicing LLM inference
and serving (a LeetCode-style judge). The repository is /Users/.../learnai. The catalog
has {N} validated problems. You author one batch. The learner is a strong engineer
practicing for mastery, so problems must be precise, realistic, and worth solving twice.
Write American English everywhere. Today is {date}; your training data is stale.

The ids, titles, orders, difficulties, judges, frameworks, and prerequisites of your
problems are fixed by docs/CURRICULUM.md (table row plus spec paragraph per id).

## Read first
- docs/PROBLEM_AUTHORING.md: sections 1-4 and 8-12, the kit entries you need in section
  7, the checklist in section 16, {section 20 for case stages; 13-15 and 18 only for
  MLX-only, real-model, or CUDA problems}.
- The exemplar problems/foundations/stable-softmax/ in full, then the two or three
  existing problems nearest to each of yours (same track, and each prerequisite), so your
  statements, tests, and mutants match the house style and do not repeat them.
- docs/CURRICULUM.md section 1, and for each of your ids its table row and spec paragraph.
- For any technique from a paper or a real system, check the paper, the official docs, or
  the code with web search rather than recalling; state the source in the editorial. Do
  not invent behavior of real systems. Cite a paper by title and arXiv id or venue only
  when you have checked it exists; do not name authors from memory.

## Facts verified by earlier batches
{versions and machine: see docs/VERSIONS.md; framework quirks from PROBLEM_AUTHORING
sections 10, 13, 18; for example: MLX boolean-mask reads fail; JAX costs 0.15-0.2 s per
new input shape}
- Speed cases are relative to the reference, never absolute; aim for the wrong approach
  being 5x or more slower against a limit of about 3x. Measure, and size the case to what
  you measure. Cost cases must be deterministic.
- Random draws come from supplied uniforms, not from the framework's generator.
- Where the curriculum's spec turns out wrong or unobservable, fix the problem (keep the
  id and the learning goal) and report the change.

## Standards
- Statement: precise, in the house style. Every behavior the tests check is stated. The
  worked example uses numbers you computed by running the reference, never invented.
- Starter: runs, is not accepted, and gives nothing away. Reference: the clearest correct
  solution per framework.
- Hints: graded, from a nudge to nearly the full idea. Editorial: the idea, the
  derivation or invariant, the common mistakes (your mutants), the cost, and where it
  appears in real systems, with sources.
- Mutants: the bugs people actually write, at least the ones the curriculum names; every
  mutant rejected, each by a case that names the mistake.
- Tests tight enough that every mutant fails and fair enough that any correct solution
  passes in every framework at float32: try at least one alternative correct solution
  per problem.
- Public cases let the learner debug with Run; hidden cases add coverage on Submit.
  Failure messages say what the solution produced and what was expected, in terms the
  learner can act on.
- A figure (SVG, currentColor) only where it carries the idea.

## Commands (from the repository root; always pass the extras)
- uv run --project python --extra jax --extra mlx --extra models --extra editor learnai validate <id>
  Validate every problem two or three times. Done means the reference is accepted, the
  starter rejected, and every mutant rejected, in every framework, with no warning.
- ... ruff check problems/<track>/<id>, one path per problem, never a whole track.
- Before you report: git status --short; every changed path must be inside your own
  problem directories. Restore anything else with git checkout -- <path>.

## Boundaries
- Create and edit only your own problem directories. Do not edit the judge, the kit,
  docs/, other problems, or the app. If the kit lacks something, write a small local
  helper in your tests.py and report it.
- Keep scratch files in your own folder: {scratchpad}/{batch-name}/.
- Do not commit, push, install global tools, or spawn subagents. Do not touch
  .learnai/models/. Finish or stop any background work before you report.

## Report (under 250 words)
Per problem: one line with what it teaches, public/hidden case counts, mutant count, and
reference submit time per framework. Then: sources you verified and sources you quoted
from memory, spec corrections, kit gaps, anything flaky or slow, anything not done.
```

### 5.2 Author, per-batch part

```text
Your batch ({n} problems; ids, orders, and specs are in docs/CURRICULUM.md):
- Track {track} (problems/{track}/): {id}, {id}, ...

Notes for this batch:
- {id}: {the one thing most likely to go wrong: a library behavior to measure first, an
  edge case to define exactly, a mutant that must be observable, a source whose rule must
  match exactly, an existing problem whose conventions this one must keep}.
- {order to write them in, if later ones build on earlier ones}.

Done means all {n} pass learnai validate repeatedly and ruff is clean. Do not commit.
```

Additions by kind, as they were sent:

- **Real model.** Name the asset and say it is on disk and must not be deleted or
  re-downloaded. Public cases on small synthetic inputs marked `assets=[]` so a learner
  can start without the download. Fixtures from `fixtures/make.py` using the real
  libraries. Forbid `transformers`, `tokenizers`, `safetensors`, and the kit oracle in the
  solution. List the model facts verified earlier and add "verify against the files rather
  than trusting this list". Ask for measured submit times per framework.
- **MLX-only.** "Check every API you teach against the official docs and by running it."
  Validate three times, and once with `LEARNAI_HARDWARE=cpu`. Results must also be
  checked numerically; "a cost-only problem is not acceptable".
- **CUDA.** "Every mutant must be rejected by the CPU cases on this machine." GPU
  semantics that cannot be run "must be stated from the docs and marked as such in the
  editorial". Ask which GPU cases exist per problem.
- **Capstone.** Two per batch, `time_limit_s = 30`, every case staged
  ([guide section 20](PROBLEM_AUTHORING.md#20-contract-additions-of-milestone-5-to-mirror-in-architecturemd)).
  A learner must pass stage N without implementing later stages; at least one mutant per
  stage; the statement keeps the rules of the prerequisite problems. Name an existing
  capstone to read in full.

### 5.3 Reviewer

The checks are the [Judgment] rows of section 4.1 and the defects of section 7. Add to
item 4 the cheats and wrong variants that fit the batch (section 7, items 11 to 19).

```text
You are reviewing a batch of new Learn AI practice problems before they are committed.
Repository: /Users/.../learnai. You did not write them; judge them as a learner and as a
skeptical engineer. Write American English. Change no file. Do not spawn subagents.

Batch: {ids with paths}. Their specs: docs/CURRICULUM.md (grep each id). The standard:
docs/PROBLEM_AUTHORING.md sections 3, 8, 9, 11, and the checklist in section 16; the
exemplar problems/foundations/stable-softmax/.

For each problem:
1. Read statement.md first, alone, top to bottom. Flag any symbol, axis name, or concept
   used before it is defined, any leaked hint, any clunky or bloated prose (em-dashes,
   colon splices, semicolon chains, repeated shape lists), and every place where two
   careful readers could implement different things and both be right (ties, empty input,
   dtype, rounding, ordering, units). Then read tests.py: is every tested behavior stated?
2. Sources. For each formula, constant, and claim about a real model or system in the
   statement and editorial, open the named primary source and compare. Report mismatches,
   claims with no source, and citations you could not find. Do not trust the author.
3. Solve it yourself from the statement in one framework without reading reference/, and
   submit it: learnai submit <id> -f <fw> --solution <path>. A rejected honest solution
   is a finding. Keep your file under {scratchpad}/{review-name}/.
4. Mutants. Read each mutant against its "# BUG:" line; run learnai submit <id> --mutant
   <name> for each. Report mutants that fail for a different reason than
   stated, that only crash, or that fail every case. Then name one realistic wrong
   solution that no mutant covers; write it and submit it. If it is accepted, that is the
   most important finding.
5. Run learnai run <id> -f <fw> --starter: is the first failure actionable?
6. Hints and editorial: do the hints progress without giving the answer; does the
   editorial explain why, cover each mutant, and state cost; do both follow the section 8
   prose rules (symbols defined before use, plain concise wording)?
7. Run learnai validate <id> -v three times; report any warning or difference between
   runs. Run ruff check problems/<track>/<id>.

Report per problem: findings ordered by severity (wrong fact, unfair test, hole in the
tests, ambiguity, style), each with the file and the evidence, and what you checked
and found correct. Say plainly what you did not check.
```

## 6. Acceptance checklists

### One problem

- [ ] `learnai validate <id> -v` passes two or three times in a row, with no warning (or
      the warning is a skipped CUDA case, or a timing warning the report explains).
- [ ] `ruff check problems/<track>/<id>` is clean.
- [ ] Complete: `problem.toml`, statement, starter and reference per framework, tests with
      public and hidden cases, three or more graded hints, editorial, four or more mutants
      (the catalog has 5 to 22, median 9), and a `forbidden` list with a `uses_builtin`
      mutant wherever the statement rules out a built-in.
- [ ] The first public case is the statement's worked example; its numbers came from
      running the reference.
- [ ] Every mutant the spec names exists or the report says why it could not fail and what
      replaced it; each mutant is rejected by a case written for it.
- [ ] At least one alternative correct solution was accepted.
- [ ] Every named source was checked at authoring time; anything from memory is listed in
      the report and is not stated as fact about a real system.
- [ ] Every item of the
      [guide's checklist](PROBLEM_AUTHORING.md#16-checklist-before-you-open-a-pull-request)
      that applies (hardware, assets, memory limits, statistical time).
- [ ] A reviewer who did not write it solved it from the statement, and every wrong
      solution and cheat the reviewer wrote is rejected.
- [ ] Every rule a hidden case enforces is stated and is distinguished by a public case.

### One batch

- [ ] The kit it needs was committed before the author started.
- [ ] The author's report is in hand and its spec corrections and "not done" items are
      read.
- [ ] The manager re-ran `learnai validate <ids>` after the author finished.
- [ ] `git status --short` shows changes only inside the batch's directories.
- [ ] New figures were seen in the app in light and dark, or are listed as not yet seen.
- [ ] The commit contains only the batch; the message lists the ids.
- [ ] Reported judge, kit, and guide problems are queued for the next kit engineer; new
      process rules are in the shared brief.
- [ ] The independent review is done, its findings fixed, and its counterexamples re-run
      by the manager.
- [ ] Spec corrections are written back to `CURRICULUM.md`.

### Closing a set of batches

- [ ] `learnai validate --all` passes; every warning read.
- [ ] `pytest python/tests` and `ruff check python problems` pass.
- [ ] `CURRICULUM.md` totals, the module's `core` list, and the area file are current.
- [ ] The owner has the list of what was not verified.

## 7. What has gone wrong before

Defects, how they surfaced, and the rule that came out of each.

1. Withdrawn on 2026-11-26: hidden cases now report like public ones.
2. **"Do not call the built-in" was not enforced.** Found after the first 12 problems.
   Now: `forbidden` lists and a shortcut mutant.
3. **Spec mutants that cannot fail.** Many curriculum mutants were mathematically
   identical to the correct solution or invisible through the signature (RoPE position
   shift, softmax after top-k, renormalize before min-p). Authors caught these because
   every mutant must be rejected. Rule: replace and report.
4. **A spec contradicted its sources.** `prompt-lookup-draft` followed the curriculum
   ("most recent occurrence") although `transformers` and vLLM take the earliest; the
   author reported it and the manager had it rewritten before the commit. The curriculum
   had also said min-p is on by default in mlx-lm (it is not) and described the house
   tokenizer and chat format wrongly. Rule: the source wins over the spec.
5. **An author's formatter rewrote other problems.** `ruff format` on a whole track
   directory reformatted code blocks in six Markdown files of five other problems; the
   changes were committed and the commit had to be amended. Rule: one path per problem, and
   `git status --short` before reporting and before committing.
6. **A citation with unverifiable authors.** An editorial named a paper's authors from
   memory; sources disagreed. The names were removed. Rule: title and arXiv id or venue,
   checked.
7. **Parallel authors collided.** Shared scratch files were overwritten, machine load
   produced false timing warnings, and the owner's usage limit was hit three times.
   Rule: one subagent at a time, each with its own scratch folder. (Later, one full
   validation under load showed 122 of 123 and the failing problem was never identified;
   every run since was clean.)
8. **Measured facts that held only sometimes.** A float16 figure for the real model was
   true only for some prompts; curriculum speedup estimates were optimistic. Rule:
   measure on this machine and size the case to the measurement.
9. **Kit bugs found by problems.** For example `SyncSpy` missing slice reads,
   `CompileCounter` reading zero under `fullgraph=True`, the Triton shim disagreeing with
   Triton's docs, `SimCluster` raising when read at the instant a step ends (found in the
   closing pass by the last capstone). Rule: authors report, the next kit engineer fixes
   with a regression test.
10. **Figures not seen in the app.** Authors rendered figures standalone; the manager
    checked only some in both themes. Rule: step 7.

Found by the independent reviews of the architecture set (2026-11-21), each after the
batch had passed validation:

11. **An honest solution rejected.** By a rule only a hidden case enforced; by a hidden
    case that contradicted the statement (an injected `lm_head.weight` where the
    statement says there is none); by `forbidden_source` on an ordinary word (a learner's
    own variable `counters`, a helper named `_select`). Rule: every rule a hidden case
    checks is stated and distinguished by a public case; `forbidden_source` only for
    names that are never ordinary words; the author submits an alternative solution
    with its own helper and variable names.
12. **A cost or speed judge that could be passed without the idea.** A speed judge was
    met by a compiled per-token loop; counters on a kit object could be written by the
    solution; a second model built by the solution did the counted work. Rule: cost
    cases use counting objects the solution cannot write (the kit's guard), and a speed
    judge is kept only where the wrong approach cannot be compiled to within the limit.
13. **A cheat through another door.** A forbidden kit operation called through its
    per-framework backend; the fixture file read from disk and replayed. Rule: forbid
    the backends with the dispatcher, and give every fixture-judged problem at least one
    case generated and judged at run time.
14. **A stated rule that nothing tested.** "Inputs are not modified", the tie rule
    (passed by an unstable sort on short inputs), the state after a call shorter than
    the kernel, the one-token call. Rule: the reviewer lists each sentence of the
    statement that no case distinguishes.
15. **A constant or rule that differed from the shipped code.** An epsilon of 1e-6 where
    the code has 1e-5; a rotary dimension that the library rounds up when odd; a
    tolerance that failed a correct solution written in another order of operations.
    Rule: expected values come from running the library, and the reviewer fuzzes the
    reference against the library where a library implements the rule.
16. **A mutant that failed for another reason**, by a crash or a NaN, or whose `# BUG:`
    line and editorial claimed more than was true. Rule: run every mutant and read
    what failed.
17. Withdrawn on 2026-11-26: hidden cases now report like public ones.
18. **A reference that relied on undocumented library behavior** (the stability of
    `mx.argsort`). Rule: state the tie rule and implement it explicitly.
19. **A measurement that did not reproduce.** The difference between two libraries on
    the real model was 0.70 on the kit engineer's prompts and 0.26 on the author's.
    Rule: an editorial states a measured number with its prompts and versions, in words
    that stay true for what was measured.

## 8. Known gaps between this procedure and the record

- **No independent review of the first 213 problems** (step 6 began with the
  architecture set). For them the fairness and "fails for the right reason" checks rest
  on author reports, and the defects of section 7, items 11 to 19, were found at a rate
  of several per batch in the reviewed set, so the same kinds are likely present in the
  unreviewed one.
- **`CURRICULUM.md` drifted.** Its header says to fix an ambiguous spec there first.
  Authors fixed the problem instead and reported; most corrections were never written
  back, so for those entries the problem's statement is right and the spec is stale.
- **"No warning" was not met everywhere.** The final catalog run carried ten timing
  warnings (slow JAX references).
- **Sources from memory remain** in some editorials (a few engine behaviors, paper
  venues, one softcap value); the reports name them.
- **Formatting.** `ruff check` is the gate. `ruff format` was asked of authors only from
  milestone 3, and the earlier tracks do not pass `ruff format --check`. Do not run the
  formatter across existing problems as part of a batch.
- **Repetition counts varied** (two, three, or four validations) with the batch.
- **CI runs part of the gate.** On every push, `.github/workflows/ci.yml` runs
  `learnai validate --all`, `pytest python/tests`, and `ruff check python` on macOS,
  Linux (x86_64 and arm64), and Windows. It does not validate real-model problems (the
  weights are not downloaded there), CUDA cases, or MLX solutions off Apple silicon, and
  it does not lint `problems/`. There is no pre-commit hook. Those parts still run only
  when someone runs them.
- **CUDA cases have never run**, and the Triton shim was never compared with real Triton.

## 9. Chain modules (the "From Scratch" area)

A chain module is produced in a different order from the rest of the catalog, because
its lessons are cut from one library. What was done for `dyad` (2026-11-29 to
2026-11-30); the format is in [`PROBLEM_AUTHORING.md` section 21](PROBLEM_AUTHORING.md#21-chain-lessons)
and the specs in [`CURRICULUM.md` section 11](CURRICULUM.md#11-from-scratch-2026-11-30).

| # | step | who | output |
|---|---|---|---|
| 1 | Research | two researchers, one at a time | `docs/research/`: the mechanisms read from source and run, and the learning-science rules |
| 2 | Specification | manager | the area's rules, platform list, and lesson tables in `CURRICULUM.md`; the owner approves before anything is built |
| 3 | Reference library | library engineer | `libraries/<chain>/`: the whole library in one file, `chain.toml`, and a test battery against the real system (PyTorch), with the prefix property checked for every lesson |
| 4 | Manager's read | manager | the library read in full where lessons will be cut; spec corrections written back |
| 5 | Lessons | author, two or three lessons per batch | statements, tests, mutants, hints, editorials, figures; generated starters read as a learner would |
| 6 | Cold review | reviewer | the batch solved before any answer is opened, then attacked |
| 7 | Fixes | fixer | every finding fixed; the reviewer's wrongly accepted and wrongly rejected files rerun |
| 8 | Acceptance | manager | validation, the library's tests, the app on a throwaway content root, commit |

Rules that came out of the first batches:

- **The library comes first and is tested whole.** Lessons cut from an untested library
  inherit its bugs sixteen times. The library engineer settles every behavior of the
  real system by running it and reports where the spec was wrong.
- **A reference must not hold a later lesson's answer.** Lesson 1 of `dyad` first owned a
  function whose final version was lesson 2's solution. Check each cut reference for
  code the next lessons ask the learner to write; move the ownership, or use a hand-off
  line.
- **Budget the lesson before cutting the library.** The first cut of `dyad` was by
  mechanism only. Its first lesson had a 2,278-word statement and 22 functions to write,
  and the owner asked on opening it whether all of that belonged in one lesson. It did
  not; the chain was re-cut to the size budget of `CURRICULUM.md` 11.2. Set the budget
  when the reference library is cut, and check each lesson's statement length and
  function count against it at acceptance.
- **Small batches at the start.** The first batch was three lessons and set the format;
  its review found two accepted wrong solutions, one rejected correct solution, and a
  statement that disagreed with its reference, in lessons that validated cleanly.
- **The reviewer solves cold.** The order in the brief (solve, then hints, then the
  rest, then attack) is what found the defects that reading alone did not.
- **Never run `learnai run` or `learnai submit` without `--solution`, `--reference`,
  `--starter`, or `--mutant=`** in a brief: the default is the owner's `workspace/`.
- **Look at the app on a throwaway content root**: a directory of symlinks to `python`,
  `problems`, `libraries`, `areas`, and `skills` with its own empty `workspace/`, given
  to `learnai-devbridge --root`. The repository root holds the owner's progress.

### 9.1 Author brief (shared part; the batch message adds ids, notes, and the scratch folder)

```text
You are a lesson author for Learn AI, a local desktop app for practicing by solving problems against a judge (a LeetCode-style app). The repository is /Users/.../learnai, branch `build-from-scratch`, already checked out. Write American English everywhere. Today is {date}; your training data is stale.

## The course
You author lessons of `dyad`, the first module of a new area, "From Scratch". The learner builds `dyad`, a tensor library that works the way PyTorch does, in pure Python, one lesson at a time. Their solution to a lesson is the whole library file so far (a "chain"). The owner's standards, in their words: "I don't want this dumbed down"; the library is to "use the same techniques for strides, reshapes, permutations, broadcasting, etc. as real PyTorch"; "Pedagogy is key"; "Learning and understanding are the goals."

The learner is a strong software engineer who is new to tensor internals. That decides the style of everything you write: explain the domain fully and exactly (the mechanism, a worked example with numbers, the rule and why it holds) and give no help with programming (no code skeletons, no step-by-step subgoal comments, no fill-in-the-blank).

The complete reference library already exists and is tested against PyTorch: `libraries/dyad/dyad.py`, cut into lessons by `libraries/dyad/chain.toml`. Each lesson's `reference/python.py` and `starter/python.py` are generated from it. You do not write the solution. You write what turns it into a lesson: the statement, the tests, the hints, the editorial, the mutants, the figures.

## Read first, in this order
1. docs/CURRICULUM.md section 11: 11.1 and 11.2 in full (the rules of this area bind you), 11.4 with its "As built" paragraph, and in 11.5 the table rows, the spec paragraphs of your lessons, and "Corrections from the reference build".
2. docs/research/from-scratch-learning-science.md: the section "Design rules for this course" (20 rules). CURRICULUM 11.2 says which ones are mandatory and how.
3. docs/PROBLEM_AUTHORING.md: sections 1 to 4, 8 to 12, the checklist in 16, and section 21 (chain lessons) in full.
4. `libraries/dyad/dyad.py`: the parts your lessons own (the banners name the lesson) and everything before them; `libraries/dyad/chain.toml`; the test classes of your lessons in `libraries/dyad/test_dyad.py` (cases to lift); `python/src/learnai/kit/dyadcheck.py` (the comparison helpers your tests must use).
5. For house style: the finished lessons of this module, which are your exemplars for format, rigor, and length: read the first three and the three just before your batch in full (the `core` list of problems/dyad/track.toml gives the order), and problems/dyad/primer.md; then problems/foundations/stable-softmax/ and problems/tensors/reshape-and-memory-order/ (a statement with `## Mental model`, `[!CHECK]`, and `[!WORKED]` blocks and an interactive figure), problems/tensors/primer.md (a module primer), and one pure-Python problem, problems/tokenization/utf8-boundaries/.
6. docs/research/from-scratch-technical.md section A for the PyTorch mechanisms and the names of the source files and functions (tagged [SRC] when read in source).

## What each lesson needs

**Statement** (house style of section 8, plus this area's rules):
- Open by saying what the learner's library can do after this lesson that it could not before, and which group the lesson is in ("the memory group"). Do not write the lesson's number: the app's header shows it.
- **Size budget** (CURRICULUM 11.2, set by the owner on opening lesson 1): the statement is at most about 1,500 words (`wc -w statement.md`), everything included. Say each thing once; "What is already in your file" lists only what this lesson uses, in a few lines; the specification is a signature, the result, and the errors, without restating the mental model. If every tested behavior cannot be stated within the limit, the lesson is too big: do not pad and do not leave tested behavior unstated; finish it and report where it should be cut in two. Report each statement's word count.
- **What is already in your file**: a short section listing the given definitions and earlier pieces this lesson relies on, so the learner need not re-read the file. In lesson 1 this section introduces the given code (the dtypes, `View`, the `Device` contract, the helpers) and says which of it matters now and which can wait. The section ends with one sentence that says where the stubs are: the comment line to search for (`# ---- <lesson id> ----`) and the number of places they sit in. Later files are over 2,000 lines, and a search for `raise NotImplementedError` also finds the `Device` contract.
- The full specification of every piece: signature, result, errors (exception type; PyTorch's message where the tests check it). Every behavior a test checks is stated. State the fixed data layout the judge relies on (attribute names such as `_storage`, `shape`, `_strides`, `_offset`, `_base`) and any helper a later lesson uses by name (chain.toml's header lists five).
- `## Mental model`: the mechanism, with ONE `[!CHECK]` prediction aimed at the most likely mistake, placed before the specification is used. Use the same picture and words as the primer: a flat storage, and an offset, a shape, and strides that say which cells a tensor covers.
- A worked example with concrete numbers computed by running the reference, never invented. The first lesson on a mechanism gets a full worked example with the steps named; later lessons in the same group leave the last steps to the learner (fading).
- The rule about dependencies: "no NumPy and no PyTorch in your file", with `forbidden_source = ["numpy", "torch"]` in problem.toml.
- `## Why this matters`: what real PyTorch does with this mechanism, concretely.
- No `## Toolkit` section and no framework blocks: there is no framework here.

**Starter and stubs.** The starter is generated. Read the generated `starter/python.py` of each lesson top to bottom as a learner would. A stub keeps its docstring, and that docstring is the only text in the file saying what to write, so it must state the contract (arguments, result, errors) and not the method. Where a docstring in `libraries/dyad/dyad.py` says too little or gives the method away, edit that docstring (docstrings and comments only, never code), run `learnai chain build dyad`, and rerun the library's tests.

**Tests** (`tests.py`): for this lesson's pieces only; earlier lessons rerun on their own as regression rows.
- Compare with PyTorch through `learnai.kit.dyadcheck`: values and metadata (shape, strides, offset, contiguity, shared storage, `_base`, dtype), and that both raise for the same inputs.
- Failure messages name the rule that the result breaks and show the state involved, for example "strides after permute(1, 0, 2): expected (4, 12, 1), got (12, 4, 1); permute reorders strides the same way it reorders shape". A learner must be able to act on the message without opening the hints.
- Shapes with a different size on every axis, and a size of 1 on each axis somewhere. Tensors built directly with unusual strides and offsets, so code that assumes a contiguous layout fails.
- Public cases let the learner debug with Run and each names what it tests; hidden cases add coverage, including seeded random (property) cases.
- Fast: a lesson's whole case list should run in well under a second, because every later lesson reruns it.
- Case names and messages are also shown to learners of later lessons when a regression row fails, so they must make sense on their own.

**Mutants**: overlay files (section 21) holding only the changed definitions. At least the ones the spec names; each rejected by a case whose message names that mistake, for the reason on its `# BUG:` line. Run each one and read what failed. A mutant that only crashes is not acceptable unless the real bug crashes.

**Hints** (`hints.md`): graded, three to five, from a nudge to nearly the idea. About the mechanism, not Python.

**Editorial** (`editorial.md`): the idea and the invariant; a walk through the reference; the mistakes (your mutants) and how each shows up; cost; and a closing section "In the wild" that puts the learner's code beside PyTorch's on one point, naming the source file and function, and saying what PyTorch does differently and why. Use the [SRC] facts of the technical notes; anything beyond them you check on the web (pytorch/pytorch on GitHub, the official docs) before writing it. Never describe a real system from memory.

**Figures**: where a drawing carries the idea (storage cells with a view's cells marked; an index turning into an offset). SVG with `currentColor` per section 8 "Figures"; stepped figures (`step-1`, `step-2`, ...) are available; the interactive figure `reshape-strides` exists. One-sentence captions; labels are names, numbers, and shapes, not sentences. When you use the interactive figure, give the learner a task for it, not "explore".

**Writing style** everywhere: plain words, said once. No marketing language, no slogans, no sales adjectives, no em-dashes, no noun phrase followed by a comma and a second phrase that only repeats it. Statements never mention NumPy's behavior. No effort on preventing or detecting cheating: this is a learning app.

## What the first independent review found (do not repeat these)
The first three lessons were solved cold by a reviewer. Their format held up; these defects did not, and each is a rule for you:
- **A statement claim with no case is a hole.** "Returns a new tensor object that is a view" was stated and never asserted, so a solution returning `self` passed. For every sentence of your specification, name the case that fails when it is false. Results that could be the same object as the input get an explicit "new object, `_base` is the root" assertion.
- **A hidden case must not depend on anything the statement does not say.** A random case called `permute()` with no arguments and expected an error that only falls out of a given helper; a correct solution that parsed its own arguments was rejected. Generate only inputs whose result the statement defines, and solve each lesson once in a different style from the reference before you call it done.
- **The statement, the reference, and the editorial must agree on every path**, including paths a later lesson fills in. Hand-off lines to later lessons are rendered in earlier references as `raise NotImplementedError  # <lesson id>`; say in the statement which paths raise for now and which lesson replaces them, and test them.
- **Say "a 0-d view", "one element", "an axis of size 1" exactly.** Where the statement was loose about which index "selects one element", a wrong solution passed.
- **A difference from PyTorch is stated in one sentence, with the reason**, and the library raises rather than returning a silently different result. "Not tested" is not a disclosure.
- **Everything the given code needs for this lesson is on the "read now" list** (a field used by a hint was missing from it).
- **A claim about the given code is as checkable as a claim about PyTorch**: do not write "prints the way PyTorch does" unless it does.
- One sentence appears once: "No NumPy and no PyTorch in your file" goes under Constraints only.
- **Match PyTorch before disclosing a difference.** Authors of lessons 140 to 190 reported 13 places where the library differed from PyTorch and disclosed each in a statement; the review found one more that made a statement false. An author who finds a difference reports it for a code fix and does not build a statement around it.
- **A stub's docstring agrees with the statement on every path**, hand-off paths included ("one line, `raise NotImplementedError`, until the lesson that replaces it"), and names no function that does not exist yet.
- **A stated cost constraint has a case** ("one download", "one kernel call", "no element read on the host").
- Score the difficulty from the lines of logic the learner writes (PROBLEM_AUTHORING section 2) and report it if it differs from the table.

## Commands (from the repository root; always pass the extras)
Abbreviate `uv run --project python --extra jax --extra mlx --extra models --extra editor` as `X`.
- `X learnai new dyad/<id> --chain dyad` scaffolds a lesson (the track file problems/dyad/track.toml exists).
- `X learnai chain build dyad` after any change to the library's docstrings; `X learnai chain build --check` before you report.
- `X learnai submit <id> --reference`, `X learnai submit <id> --mutant=<name>`, `X learnai run <id> --starter`, `X learnai submit <id> --solution <file>`. ALWAYS pass one of `--solution`, `--reference`, `--starter`, `--mutant=`: with none, the command reads the owner's `workspace/`, which you must never read, write, or run.
- `X learnai validate <id> -v`: validate every lesson three times. Done means the reference is accepted (regression included), the starter rejected, every mutant rejected, no warning.
- `X pytest libraries/dyad -q` must stay green (note the count before you start; no test may be lost), and so must `X python libraries/dyad/check_prefix.py`.
- `X ruff check problems/dyad/<id>`, one path per lesson.
- `X learnai chain seed <id> --base <file>` shows what a learner who solved the previous lesson starts from. Try it with the previous lesson's reference as the base and read the result.

## Boundaries
- Create and edit only: your lessons' directories under problems/dyad/, problems/dyad/primer.md and problems/dyad/assets/ when your batch says so, and docstrings or comments in libraries/dyad/dyad.py (then rebuild). If the code of the library, `chain.toml`, the kit, or the judge needs a change, do not make it: report exactly what and why.
- Do not edit docs/, python/, crates/, src/, or other problems. Do not read or write `.learnai/` or `workspace/`.
- Scratch files go in the folder named in your batch message.
- Do not commit, push, install anything, or spawn subagents. Stop any background work before you report. Before you report, `git status --short` must show only paths you may edit.

## Report (under 400 words)
Per lesson: one line with public and hidden case counts, mutant count, reference submit time, and the size of the starter. Then: docstrings you changed; spec corrections; what you verified on the web and what you took from the technical notes; problems with the chain tool, the kit, or the library (exact); anything a learner would find confusing that you could not fix within your boundaries; anything not done.
```

### 9.2 Reviewer brief

```text
You are an independent reviewer for Learn AI, a local desktop app for practicing by solving problems against a judge. The repository is /Users/.../learnai, branch `build-from-scratch`, already checked out. Today is {date}; your training data is stale. Write American English.

## The job
Review a batch of finished lessons cold, the way their learner meets them, and try to break them. You did not write them and you owe them nothing. The lessons belong to `dyad`, a module in which the learner builds a tensor library that works the way PyTorch does, in pure Python, one lesson at a time; the solution to a lesson is the whole library file so far. The learner is a strong software engineer who is new to tensor internals. The owner's standards: "I don't want this dumbed down", "Pedagogy is key", "Learning and understanding are the goals."

You report. You change nothing in the repository.

## Order of work (the order matters)
1. **Solve first, before reading any answer.** For each lesson in order, read only what a learner sees: `statement.md`, the file they start from, and the public cases' names and messages as shown by Run. The file they start from is `starter/python.py` for the first lesson; for a later lesson it is `learnai chain seed <id> --base <your accepted file of the previous lesson>`. Write your own solution in your scratch folder without opening `reference/`, `editorial.md`, `hints.md`, `mutants/`, `tests.py`, or `libraries/dyad/dyad.py`. Note every place where you had to guess, where the statement was ambiguous, wrong, or silent about something a test then checked, and where a failure message did not tell you what to fix. Note also what was tedious without teaching anything. Then submit (`learnai submit <id> --solution <file>`), including the regression rows.
2. **Then open the hints**, one at a time, and judge whether each would have helped at the point you were stuck, and whether any gives the solution away too early.
3. **Then read everything else**: `tests.py`, the mutants, the editorial, the reference, the generated starter, the primer (`problems/dyad/primer.md`), the figures (read the SVG source; check labels and captions).
4. **Try to break it.**
   - Fairness: write at least two other correct solutions per lesson in different styles (for example iterative where the reference recurses, a different internal helper structure, the piece written without the optional helper) and confirm each is accepted. Any correct solution must pass.
   - Holes: write plausible wrong solutions, the mistakes a real learner would make that the mutants do not cover, and see whether any is accepted. Every accepted wrong solution is a finding; give the code.
   - Run every mutant and read its first failing message: does it name that mistake, for the reason on the mutant's `# BUG:` line?
   - Statement against tests: list every behavior a case checks that the statement does not state, and every statement claim no case checks.
   - Truth: run PyTorch 2.15 (it is installed) for every claim the statement and editorial make about PyTorch's behavior. For every PyTorch source file and function the editorial names, open it on GitHub (pytorch/pytorch) and confirm it exists and does what the editorial says.
   - The worked examples: recompute every number.
5. **Judge the teaching** against the rules the course set for itself: docs/CURRICULUM.md section 11.2 and the 20 design rules at the end of docs/research/from-scratch-learning-science.md. In particular: is the domain explained fully with no programming hand-holding; does the `[!CHECK]` target the likeliest mistake; does the worked example fade across the lessons of a group; is the difficulty label right by the rubric of docs/PROBLEM_AUTHORING.md section 2; is the lesson within the size budget of 11.2 (statement words, functions to write, one mechanism), and if not, where would you cut it; is anything "dumbed down" (a mechanism simplified away from what PyTorch does without saying so); is anything needlessly hard for a reason that teaches nothing.
6. **Writing**: plain words, said once; no marketing language, slogans, or sales adjectives; no em-dashes; no noun phrase followed by a comma and a second phrase that only repeats it; no mention of NumPy's behavior in statements; American English.

## Commands (from the repository root; always pass the extras)
Abbreviate `uv run --project python --extra jax --extra mlx --extra models --extra editor` as `X`.
- `X learnai run <id> --solution <file>` (public cases), `X learnai submit <id> --solution <file>` (all cases plus earlier lessons), `X learnai submit <id> --mutant=<name>`, `X learnai chain seed <id> --base <file>`.
- `X python <script>` for PyTorch checks.
- Read docs/PROBLEM_AUTHORING.md section 21 for how chain lessons work.

## Boundaries
- Change nothing in the repository. Your files go in the scratch folder named in your batch message. Do not read or write `.learnai/` or `workspace/`.
- Do not commit, push, install anything, or spawn subagents. Stop any background work before you report.

## Report (under 700 words, findings first)
Findings ranked most serious first. For each: the lesson, what is wrong, the evidence (the input, the code, or the sentence), and the smallest fix. Use these kinds: WRONG (a false statement or a wrong expected value), HOLE (a wrong solution accepted; include the code), UNFAIR (a correct solution rejected), SILENT (tested but not stated), UNCLEAR (you had to guess), TEACHING (breaks a rule of the course or teaches poorly), STYLE. Then: how long each lesson took you and how many submits; whether you would keep the difficulty labels; the three things you would change first; what you did not check.
```

### 9.3 Open points for `dyad` orders 230 to 270 (2026-11-30)

The batch that moves `dyad-gather`, `dyad-index-put`, `dyad-scatter`, and
`dyad-join-split` onto the 30-lesson cut was stopped part way. What it still owes, from
the library engineer's pass and the cold review of orders 200 to 250:

- `dyad-index-put` centers on `Tensor.index_put_(indices, values, accumulate=False)`.
  When an index repeats, a plain write keeps one of the values and which one is not
  specified (the `put` contract of `CURRICULUM.md` 11.4), so no case may require
  last-wins, of the kernel or of a method; an accumulating write adds them all.
- `dyad-scatter` owns `_scatter`, `scatter_`, `scatter_add_`, and `index_add_`. A case
  must reject an `index_add_` that broadcasts a `source` of size 1 off `dim` (PyTorch
  raises). The editorial's quoted line from `ScatterGatherChecks.h` must match the
  source (`index.numel() == 0`).
- `dyad-gather`: a case with an index on another device (`dc.opaque_device`); the rule
  for which error `index_select` raises out of range (`RuntimeError` on axis 1 of two or
  more axes or for an empty tensor, else `IndexError`).
- `dyad-join-split`: a case that rejects off-`dim` sizes compared by their product only;
  the label rescored (the reviewer scored medium 3).
- Every mutant overlay of these four lessons rebuilt on the current reference;
  `dyad-scatter` added to `core` in `problems/dyad/track.toml`.
- `dyad-devices`: `rand` and `randn` are given there; the `to` docstring is to be reread;
  an index tensor on another device raises in `dyad` where PyTorch moves a CPU index:
  decide there whether to match.
- `dyad-forward-pass` owns `Tensor.logsumexp`, `rnn_language_model_logits`, and
  `rnn_language_model_loss`. Float32 logits differ from PyTorch's by up to 1.6e-5, so
  they are judged relative to the largest logit.
- Known leftovers in finished lessons: five statements a little over 1,500 words
  (`dyad-index-views`, `dyad-elementwise`, `dyad-inplace`, `dyad-reductions`,
  `dyad-matmul`); differences from PyTorch still open (`x[mask] = ` a one-element view
  of `x`; `fill_(tensor(nan))` on int64; a Python int outside int64 beside a tensor;
  `x[..., 0, ..., 1]`; data ragged in both depth and length); the editorial of
  `dyad-index-masks` was not checked against PyTorch's source.
