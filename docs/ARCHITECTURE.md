# Learn AI architecture

Learn AI is a native desktop app for mastering LLM inference and serving through
LeetCode-style practice problems. This document is the contract between components.
If you change a contract here, change every side of it in the same piece of work.

Name: **Learn AI**. Bundle identifier: `dev.learnai.app`. Python package and CLI:
`learnai`.

Language: American English everywhere (code, comments, docs, UI text, commits).
Library versions: see `docs/VERSIONS.md`. Never pin a version from memory; look it up.

## 1. Repository layout

```
learnai/
  docs/                    ARCHITECTURE.md, VERSIONS.md, PROBLEM_AUTHORING.md, DESIGN.md
  package.json, vite.config.ts, components.json, index.html     front-end project root
  src/                     React + TypeScript front end
  src-tauri/               Tauri shell: window, command layer only (thin)
  crates/core/             learnai-core: all app logic, no Tauri dependency
  crates/devbridge/        dev-only HTTP bridge exposing core to a plain browser
  Cargo.toml               Cargo workspace (src-tauri, crates/*)
  python/                  uv project: the `learnai` package (judge, kit, CLI)
  problems/<track>/<id>/   the problem catalog
  libraries/<chain>/       the reference library of each chain and its manifest (section 3.3)
  skills/<id>.toml         the skills of the Accomplishments screen (section 3.3)
  workspace/               the user's solutions (gitignored)
  .learnai/              local state: SQLite database, caches (gitignored)
```

## 2. Processes

```
React UI  --invoke/Channel-->  src-tauri (thin)  -->  learnai-core (Rust)
                                                        |  SQLite (.learnai/state.db)
                                                        |  files (problems/, workspace/)
                                                        |--spawns-->  uv run ... python -m learnai.harness
                                                        |                (one subprocess per run; JSONL events on stdout)
                                                        '--keeps--->  ty server, python -m learnai.editor.docs
                                                                         (editor intelligence, section 4.4; one of each, on demand)
```

- **learnai-core** owns: catalog loading, solution files, submissions and progress,
  environment setup, run orchestration (spawn, stream, cancel, timeout), targets
  (local now; SSH in milestone 4), spaced re-solve (milestone 5), and the editor's
  language server and docs helper (section 4.4).
- **src-tauri** only maps Tauri commands to core functions and forwards run events
  over a Tauri Channel. No logic lives here.
- **devbridge** exposes the same commands over HTTP (plus a server-sent event stream for
  run events) on `127.0.0.1:1421`, so the real UI and real core can be exercised in a
  normal browser against the Vite dev server. Dev and test only; never bundled.
- The **front end** talks to a `Backend` interface with two implementations:
  `TauriBackend` and `HttpBackend` (devbridge). A third, `FixtureBackend`, serves static
  sample data for component work. Selection is automatic: Tauri when
  `window.__TAURI_INTERNALS__` exists, else HTTP when `VITE_BACKEND=http`, else fixtures.

**Content root.** Core needs the directory holding `python/`, `problems/`, `workspace/`.
Resolution order: env `LEARNAI_ROOT`, then the saved setting, then where the build keeps
its content. A build from a checkout keeps it in the repository path captured at compile
time. A build made for the installer (compiled with `LEARNAI_DIST` set, by
`.github/workflows/release.yml`) keeps it in the installed folder, `~/.learnai`.

**Installed folder.** `install.sh` and `install.ps1` fill `~/.learnai` from a release
file (`installer/package.sh` documents its layout): the content root's `areas/`,
`problems/`, `skills/`, `libraries/`, and `python/`, plus `bin/uv`. When a root has `bin/uv`, core runs that uv
and no other, with variables that keep everything it downloads inside the root
(`private_envs` in `crates/core/src/uv.rs`): uv's cache and Pythons under `uv/`, and the
Hugging Face and PyTorch caches under `.learnai/cache/`. The app itself is in `app/`
(on macOS in `~/Applications`, where the system looks for apps). Nothing else is
written outside the folder except what the operating system keeps per app (settings,
logs, web cache), and `uninstall.sh` or `uninstall.cmd` removes all of it.
`installer/test.sh` and `installer/test.ps1` check exactly that on each platform.

## 3. Python side

### 3.1 Environment

One uv project at `python/` with ONE virtual environment.

- Base dependencies always present: `torch` (the oracle runtime), `numpy`, `httpx`,
  `uvicorn`, `starlette`, plus judge internals.
- Optional extras: `jax`, `mlx`, `models` (huggingface_hub, safetensors, tokenizers,
  transformers, and mlx-lm on macOS), and `editor` (the ty language server, pinned to an
  exact version; section 4.4). `models` is needed only by `learnai assets fetch` and
  by authors generating fixtures; the harness and the kit read downloaded files with
  numpy. `editor` is needed only by the app's editor.
- The `mlx` extra and `mlx-lm` carry the marker `sys_platform == 'darwin' and
  platform_machine == 'arm64'`, so the same extras can be passed on every host; on Linux
  they install nothing and torch resolves to its normal Linux wheels. `uv.lock` is
  universal.
- The Python version is pinned in `python/.python-version` (see VERSIONS.md).
- All tensors in tests are **float32** unless a problem is about dtypes. MLX has no
  float64 on GPU and JAX defaults to 32-bit; tolerances must be chosen for float32.

### 3.2 Frameworks

A problem lists the frameworks a solution may be written in:

| framework | meaning |
|---|---|
| `torch` | PyTorch. Canonical: the oracle reference and mutants are written in it. |
| `jax` | JAX (CPU on Apple Silicon). APIs must therefore be functional: state in, state out. |
| `mlx` | MLX (Apple GPU). |
| `python` | Framework-free problems (tokenizers, schedulers, servers). |

A problem may be MLX-only (`frameworks = ["mlx"]`). Its oracle is `reference/mlx.py`
and its mutants are written in MLX. Every other tensor problem includes `torch`.

Rule for framework-neutral problems: the function signatures are identical across
frameworks and differ only in tensor type. **Randomness is an input**: a solution never
draws from a framework RNG; tests pass in uniform numbers or keys so results are exactly
checkable in every framework.

### 3.3 Problem directory

```
problems/<track>/track.toml          id, title, description, order; optional scene, color, core
problems/<track>/<id>/
  problem.toml
  statement.md                        Markdown + KaTeX ($...$, $$...$$) + fenced code
  starter/<framework>.py              one per supported framework
  reference/<framework>.py            one per supported framework; torch.py (or python.py) is the oracle
  tests.py                            public and hidden cases
  hints.md                            progressive hints separated by a line containing only `---`
  editorial.md                        explanation of the reference approach
  mutants/<bug-name>.py               wrong solutions (oracle framework only); line 1: `# BUG: <what is wrong>`
```

`problem.toml`:

```toml
id = "stable-softmax"            # equals the directory name; globally unique
title = "Numerically Stable Softmax"
track = "foundations"            # equals the parent directory name
order = 10                       # position within the track
difficulty = "easy"              # easy | medium | hard
level = 1                        # 1 | 2 | 3: where it sits within the difficulty
frameworks = ["torch", "jax", "mlx"]     # or ["python"]
judges = ["numeric"]             # numeric | property | statistical | cost | speed | simclock | service
tags = ["softmax", "numerics"]
prerequisites = []               # problem ids
requires = "cpu"                 # cpu | mlx-gpu | cuda: hardware needed to be accepted
entry = ["softmax"]              # names the solution must define
time_limit_s = 10                # default per-case limit
```

`forbidden` (optional): a list of dotted names the solution must not call, for example
`["torch.softmax", "torch.nn.functional.softmax"]`. A violation fails the case.
`forbidden_source` (optional): identifiers that may not appear in the solution's source
(an AST check), for names that cannot be guarded at call time, for example
`["bfloat16"]`.

`chain` (optional): the id of the chain this problem is a lesson of, for example
`chain = "dyad"`. `libraries` (optional): ids of chains whose complete library the
solution may import, for example `libraries = ["dyad"]`. Both are described under
"Chains" below.

`[[assets]]` (optional, repeatable): model files the problem needs.

```toml
[[assets]]
name = "granite-4.0-350m"        # directory under <root>/.learnai/models/
repo = "ibm-granite/granite-4.0-350m"
revision = "bd8a1497065c0d6ba1ef19af6b0d2b14bacf71c2"   # full commit hash
files = ["config.json", "tokenizer.json", "model.safetensors"]   # names or globs; safetensors, tokenizer, and config files only
size_mb = 712                    # approximate download size
```

Model assets live in `<root>/.learnai/models/<name>/` (gitignored) beside a
`learnai-asset.json` manifest. An asset is present when the manifest matches the
declared repository and revision, covers the declared files, and every file has its
recorded size. Cases declare what they need with `@case(requires=..., assets=[...])`;
the default is `requires="cpu"` and every asset of the problem.

Optional `fixtures/` directory: committed reference outputs loaded by the tests.

Optional `assets/` directory: figures for the statement (SVG preferred, PNG allowed),
referenced from Markdown as `![caption](assets/<file>)`. SVG figures must read well in
both light and dark themes (use `currentColor`, no fixed backgrounds).

An SVG figure is sanitized (shapes and text only) and inlined. Three things in it are a
contract with the app:

- **Colors** come from `currentColor` and the `--figure-*` variables, set through
  `style` (`style="fill: var(--figure-attn)"`). The role colors (`--figure-attn`,
  `-mlp`, `-norm`, `-embed`, `-linear`, `-softmax`, `-cache`, `-panel`) are fills with one
  meaning each; see `docs/DESIGN.md`.
- **Text** scales with the drawing up to 14 CSS pixels and no further. The shapes keep
  scaling, up to 4/3 of the drawing's natural size.
- **Steps.** Groups directly under the root with ids `step-1`, `step-2`, ... are frames:
  the app shows one at a time, with Previous and Next, and prints the text of the
  group's `<desc>` child as the note of that step. Everything outside the step groups
  shows in every frame. The numbers must run from 1 without a gap. A file without
  `step-1` is an ordinary figure.

`![caption](interactive:<name>)` names a figure that is built into the app instead of a
file (`src/components/figures/registry.ts`). It is numbered and captioned like any other
figure; a name the app does not have shows a notice. A front-end test checks that every
name used under `problems/` is in the registry. Neither `learnai validate` nor the core
reads image references in statements.

**Chains.** A chain is a set of lessons whose solution is one library file that grows
lesson by lesson. It lives in the content root:

```
libraries/<chain>/chain.toml     the manifest: id, module, and one [[lesson]] table per lesson, in order
libraries/<chain>/<module>.py    the complete reference library
```

```toml
id = "dyad"                      # equals the directory name
module = "dyad"                  # the name the library is imported under

[[lesson]]
id = "dyad-index-views"          # a problem id
order = 20                       # grows from lesson to lesson; the order of the chain
title = "Indexing Makes Views"   # must equal the problem's title
pieces = ["Tensor.__index__", "Tensor.__setitem__"]         # what the learner writes
extends = ["Tensor.__getitem__", "Tensor._make_view"]       # earlier definitions it changes
given = []                       # what the starter hands over complete
```

A name is a module-level function, class, or assignment (`zeros`), or a member of a
class (`Tensor.permute`). A bare class name owns the class statement and every member
that no other entry names. Every definition of the library is in exactly one lesson's
`pieces` or `given`. A chain may run through several tracks; its order is the order of
`chain.toml`.

A lesson is an ordinary problem directory with `chain = "<chain>"` and
`frameworks = ["python"]`. Two of its files are generated from the library by
`learnai chain build` and committed, so that everything else reads plain files:

- `reference/python.py` is the library without the `pieces` and `given` of later
  lessons (and without the imports that only they use). A *hand-off line* is a simple
  statement inside a function (an expression statement, a `return`, an assignment)
  that ends with a later lesson's id as a comment, for example
  `target.copy_(value)  # dyad-inplace`. In the files of every lesson before the
  marked one it is replaced by `raise NotImplementedError  # <lesson id>` at the same
  indentation. A lesson id on the header of a compound statement (an `if` line) is
  left as it is.
- `starter/python.py` is that file with the functions of this lesson's `pieces` and
  `extends` reduced to stubs: signature and docstring kept, body
  `raise NotImplementedError`. A function under `extends` that the lesson changes
  only in hand-off lines marked with its id is not stubbed: it stays complete, as the
  previous lesson's reference has it, with those lines as stub lines. A piece that is
  an assignment is left out.

`learnai validate` fails a lesson whose two files differ from what the library gives.

A mutant of a chain lesson is an *overlay*: line 1 is `# BUG: ...` and the file holds
only the definitions it changes (functions, assignments, and classes holding just the
changed members). `learnai validate` and `learnai submit --mutant` put them over the
lesson's reference by name and judge the result.

`libraries = ["<chain>"]` on any problem makes that chain's complete library
importable under its module name before the tests and the solution are imported. A
forbidden call (below) made from inside a provided library's file is not counted
against the solution. While a chain lesson is judged, the solution module is also
registered under the chain's module name.

**Track display keys and core.** A track is a module of an area. Besides `id`, `title`,
`description`, and `order`, `track.toml` may carry three optional keys:

```toml
scene = "trailhead"            # slug of an illustration bundled with the app
color = "#ed9b11"              # #rrggbb, stored lowercase
core = ["stable-softmax", "rmsnorm"]   # this module's core problems, in teaching order
```

`core` lists the problems every learner of the module should do, in teaching order; the
module's other problems are "further". A `scene` that is not a slug or a `color` that is
not a hex color is dropped and reported as a catalog issue. A `core` id that is not a
problem of this track, or that is listed twice, is dropped and reported. The track still
loads in every case. `Track.core` is always present (possibly empty); `scene` and `color`
are omitted when absent. The core passes `scene` through unchanged and does not know the
images; the front end maps it to one.

**Areas.** An area is a subject: an ordered list of modules (tracks), stored at
`areas/<id>.toml` in the content root and read on every call:

```toml
id = "inference-and-serving"      # must equal the file stem
title = "Inference and serving"
description = "One sentence."
order = 10                                  # optional integer, default 0
modules = ["foundations", "tokenization"]   # track ids, in order
```

Areas are listed by `order`, then by file name, so an area without the key comes before
one that has a positive `order` whatever the files are called. A malformed file is
skipped and reported as a catalog issue. A module id that is not a known track is dropped and reported. A track listed by
more than one area stays with the first area in file-name order; the later listing is
dropped and reported. An area left with no modules is dropped and reported. A missing
`areas/` directory is not an issue and yields an empty list.

**Skills.** A skill is a curated group of problems that may build on other skills. The
Accomplishments screen shows the skills as a tree. A skill is stored at
`skills/<id>.toml` in the content root and read on every call:

```toml
id = "sampling"                   # must equal the file stem; a-z, 0-9, `-`, `_`
title = "Luck of the Draw"        # the name the skill goes by
name = "Sampling"                 # the plain name of what it covers
summary = "One sentence."         # optional
art = "fishing"                   # optional: slug of a graphic bundled with the app
color = "#db5881"                 # optional: #rrggbb, stored lowercase
requires = ["stable-numerics"]    # optional: ids of the skills this one builds on
problems = ["temperature-scaling", "top-k-filtering"]   # problem ids, in order
row = 1                           # row on the tree, from 0 at the top
x = 600                           # horizontal center in px on a 1000 px wide canvas
lanes = [[2, 600], [3, 600]]      # optional: [row, x], where its trails pass a lower row
```

`id`, `title`, `name`, `row`, and `x` are required; `row` and `x` are non-negative
integers. Skills are loaded in file-name order and never fail as a whole:

- A file that does not parse, lacks a required key, has an `id` that is not the file
  stem or not a slug, or has an empty `title` or `name` is skipped and reported as a
  catalog issue.
- A `problems` id that is not a known problem, or that is listed twice, is dropped and
  reported. A skill left with no problems is dropped and reported.
- An `art` that is not a slug, a `color` that is not a hex color, and a `lanes` entry
  that is not `[row, x]` of non-negative integers are each dropped and reported; the
  skill still loads. The core passes `art` through unchanged and does not know the
  images; the front end maps it to one.
- `requires` is checked once every file is read, so a skill may build on one whose file
  sorts after its own. A requirement that names the skill itself, names no usable skill
  (unknown, or dropped for one of the reasons above), or repeats is dropped and
  reported. A requirement that would close a cycle is dropped and reported: of two
  skills that require each other, the one earlier in file-name order keeps its
  requirement. The skills that load therefore always form a DAG.
- A requirement on a skill that is not on a higher row (a smaller `row`) is reported
  and kept: earning does not depend on the layout. The tree draws no trail for it.
- A missing `skills/` directory is not an issue and yields an empty list.

`row`, `x`, and `lanes` are set by hand (docs/DESIGN.md, "The Accomplishments screen").
A test loads the shipped files and fails on any issue or any requirement that is not on
a higher row.

### 3.4 Judge types

| judge | checks | determinism rule |
|---|---|---|
| numeric | output matches the oracle within tolerance | float32 tolerances |
| property | an invariant holds on seeded random inputs | seeded |
| statistical | output distribution matches the target | randomness is an input; fixed seeds; false-failure rate below 1e-9 |
| cost | an instrumented kit object counts work done | exact counts |
| speed | time relative to the same-framework reference, same process, interleaved, median of k | never an absolute wall-clock threshold |
| simclock | discrete-event simulation with virtual time | no real sleeping |
| service | the judge is an HTTP client against the solution's ASGI app on an ephemeral local port | bounded timeouts |

### 3.5 Harness command (called by core and by the CLI)

```
uv run --project <root>/python [--extra jax] [--extra mlx] -- \
  python -m learnai.harness \
    --problem <abs problem dir> --solution <abs solution file> \
    --framework torch|jax|mlx|python --mode run|submit [--case <case id>] [--no-regression]
```

- `run` executes public cases only; `submit` executes all cases.
- For a chain lesson, `submit` without `--case` also judges the earlier lessons of the
  chain (section 3.6, "Regression rows"). `--no-regression` leaves that out; it is for
  authors and for `learnai validate`, not for the app.
- `--case` takes an id listed in `start.cases`.
- Exit code 0 whenever the harness itself worked (even if cases failed); non-zero only
  for harness or usage failure.
- The solution runs inside this subprocess. Core enforces an overall wall-clock limit
  and kills the process group on cancel or timeout.
- Environment variables: `LEARNAI_MODELS_DIR` replaces `<root>/.learnai/models`;
  `LEARNAI_HARDWARE` is a comma-separated list of hardware to treat as present (tests
  and previews only); `LEARNAI_JAX_CACHE` is the directory of JAX's persistent
  compilation cache (default `<root>/.learnai/cache/jax`; `0` disables). Anything
  under `<root>/.learnai/cache/` is disposable.

### 3.6 Event protocol

The harness writes protocol lines to stdout, each one `@@WS@@ ` followed by a single-line
JSON object. Anything the solution prints is captured by the harness (file-descriptor
level) and delivered inside events, so it never corrupts the stream. Core treats any
non-prefixed stdout line and all stderr as diagnostic log output.

```jsonc
{"event":"start","problem":"stable-softmax","framework":"torch","mode":"run","cases":[{"id":"c1","name":"...","public":true}],"env":{"python":"3.x","torch":"...","device":"..."}}
{"event":"case_start","id":"c1"}
{"event":"case_end","id":"c1","status":"pass","duration_ms":12.3,
   "message":null,             // short failure reason, one line
   "detail":null,              // optional longer text: expected vs. got excerpt, traceback
   "stdout":"",                // captured prints, truncated to 64 KB
   "metrics":[{"name":"model_tokens","value":37,"unit":"tokens","limit":37}]}
{"event":"end","status":"accepted","passed":5,"total":5,"duration_ms":210.0,"metrics":[...]}
```

Skipped cases and the two "not judged" endings:

```jsonc
{"event":"start", ..., "cases":[{"id":"c1","name":"...","public":true,"requires":"cuda"}],   // `requires` only when not "cpu"
   "requires":"cuda","requires_met":false}
{"event":"case_end","id":"gpu_scale","status":"skipped","duration_ms":0,
   "message":"skipped: needs an NVIDIA GPU (CUDA), which this machine does not have",
   "detail":null,"stdout":"","metrics":[],
   "skip":{"kind":"hardware","requires":"cuda"}}      // or {"kind":"asset","asset":"<name>"} or {"kind":"aborted"}
{"event":"end","status":"hardware_missing","passed":2,"total":3,"skipped":1,"duration_ms":210.0,"metrics":[...],
   "message":"2 of 2 cases that could run passed; 1 of 3 cases were skipped because ...",
   "missing_hardware":"cuda"}                         // with assets_missing: "missing_assets":[{"name","repo","size_mb","fetch_command"}]
```

- Case `status`: `pass | fail | error | timeout | skipped`.
- Final `status`: `accepted | wrong_answer | runtime_error | time_limit | import_error
  | harness_error | assets_missing | hardware_missing`. Precedence when mixed:
  import_error, runtime_error, time_limit, wrong_answer, assets_missing,
  hardware_missing, accepted.
- A case is `skipped`, without being run, when the hardware it requires is absent
  (`skip.kind = "hardware"`) or an asset it needs is not downloaded (`"asset"`); cases
  skipped because the run stopped early have `skip.kind = "aborted"`. Every skipped
  `case_end` carries `skip` and a one-line `message`.
- `accepted` means every selected case ran and passed on a machine that has the
  problem's `requires`. If nothing that ran failed but a case was skipped for an asset,
  the status is `assets_missing`; if a case was skipped for hardware, or the problem's
  `requires` is not met, it is `hardware_missing`. A failure among the cases that ran
  decides the status as before. When no case can run, the solution is not imported.
- `end` always carries `skipped` (the number of skipped cases). For the two new
  statuses it carries `message` (what was skipped, why, and what to do) and
  `missing_assets` or `missing_hardware`.
- A metric may carry `"higher_is_better": true` (throughput); the run-level value of
  such a metric is the smallest across cases instead of the largest.
- Presentation: `assets_missing` and `hardware_missing` are neither success nor a
  failure of the learner's code. Show "N of M cases passed; K skipped", the `message`,
  and for `assets_missing` an action that fetches the asset. They never mark a problem
  solved; they are stored like any other non-accepted submit.
- A hidden case (`"public": false`) differs from a public one only in that it runs in
  `submit` mode alone. Its id and name in `start.cases` and in every event are its
  own, and its `case_end` carries the same `message`, `detail`, and `metrics` as a
  public case's. The run-level `metrics` of `end` are the worst values over all cases
  that reported some. Skipped cases have `detail: null`.
- `end` may carry optional `message` and `detail` (used for `import_error` and
  `harness_error`: the traceback). Core forwards them on the `end` RunEvent as
  `message: string | null` and `detail: string | null`.
- A skipped case emits `case_end` with no preceding `case_start`.
- The one-line `message` of a case that ended in `error` is the exception type and the
  first meaningful line of its text.
- Output printed while the solution module is imported arrives as non-prefixed log lines.
- `start.env` also carries `platform`.
- With no saved solution file, `learnai run` judges the starter and says so.

**Regression rows (chain lessons).** In `submit` mode without `--case`, a chain lesson's
run also judges every earlier lesson of the chain that has a problem directory, against
the same solution. Each earlier lesson is one more entry of `start.cases`, after the
lesson's own cases, and gets one `case_start` and one `case_end`:

```jsonc
{"event":"start", ..., "chain":"dyad", "cases":[
   {"id":"permute_shape","name":"...","public":true},
   {"id":"regression:dyad-storage-and-strides","name":"earlier lesson: Storage, Shape, and Strides",
    "public":false,"regression":"dyad-storage-and-strides"}]}
{"event":"case_start","id":"regression:dyad-storage-and-strides"}
{"event":"case_end","id":"regression:dyad-storage-and-strides","status":"fail","duration_ms":41.2,
   "message":"reads through strides: value at index (1, 0) after tolist(): expected 4, got 2; ...",
   "detail":"...","stdout":"","metrics":[],
   "regression":{"lesson":"dyad-storage-and-strides","total":9,"passed":3,
                 "failed_case":{"id":"strided_read","name":"reads through strides"}}}
```

- A row's id is `regression:<lesson id>`, its `public` is false, and it carries
  `"regression": "<lesson id>"` in `start.cases`. `start.chain` is the chain's id; it is
  present for every run of a chain lesson, in both modes.
- The earlier lesson is judged with its own problem: its tests, oracle, `entry` names,
  `forbidden` lists, and time limits. Its cases run in order and stop at the first
  that does not pass. The row's `status` is that case's status (`fail`, `error`, or
  `timeout`), its `message` is `<case name>: <the case's message>`, and `detail` and
  `stdout` are that case's. A row that passed has `status: "pass"`.
- `case_end.regression` has `lesson`, `total` (the earlier lesson's cases that this
  machine can run), `passed`, and, for a row that did not pass, `failed_case` with the
  `id` and `name` of the case. It is absent when the supervisor had to write the
  `case_end` itself (the process was killed at the hard time limit, or crashed).
- Rows are counted like cases: `end.passed` and `end.total` include them, and the final
  `status` is computed from all statuses with the usual precedence, so a failed row
  makes the run not accepted. A consumer that knows nothing of rows shows them as
  hidden cases and is correct. To show them as a group, collect the entries of
  `start.cases` that have `regression`.
- A case of an earlier lesson that this machine cannot run (hardware, a missing asset)
  is left out of its row; rows are never `skipped` for that. Rows are `skipped`
  (`skip.kind = "aborted"`) only when the solution failed to import or the process
  stopped early.
- There are no rows in `run` mode, with `--case`, with `--no-regression`, for the first
  lesson of a chain, or when none of the lesson's own cases can run. An earlier lesson
  without a problem directory has no row; the harness says so in a log line on stderr.

### 3.7 CLI

`uv run --project python learnai <command>`: `list`, `run <id> [-f framework]`,
`submit <id> [-f framework] [--no-regression]`, `validate [<id> | --all] [--require-assets]`,
`new <track>/<id> [--chain <chain>]`, `assets list [--json]`,
`assets fetch <name>... | --all [--json] [--no-verify]`, `doctor [--json]`,
`chain show|build|seed|adopt|blank` (below).

`learnai chain` works on the chains under `libraries/` (section 3.3). Every action takes
`--json` and then prints exactly one JSON document on stdout; none asks a question.
Exit code 0: done. 1: the work could not be done (a file that does not parse, an error
in `chain.toml`, files out of date under `--check`). 2: a usage error (an unknown chain
or lesson, an unreadable file). A failure prints
`{"ok": false, "command": "<action>", "error": "<one line>"}`; the same line goes to
stderr. A file argument of `-` reads standard input.

| command | does | JSON result (besides `ok` and `command`) |
|---|---|---|
| `chain show <chain>` | describes a chain | `chain`, `module`, `library` and `manifest` (absolute paths), `lessons[]` with `id`, `order`, `title`, `problem_dir` (absolute, or null), `previous` (lesson id or null), `pieces`, `extends`, `given`; `errors[]` (what is wrong with `chain.toml`; `ok` is false and the exit code 1 when there are any) |
| `chain build [<chain>...] [--check] [--out <dir>]` | writes `reference/python.py` and `starter/python.py` of every lesson that has a problem directory; `--check` writes nothing and fails when a file would change; `--out` writes every lesson to `<dir>/<lesson id>/` instead | `check`, `chains[]` with `chain`, `ok`, `files[]` (`lesson`, `kind` = `reference` or `starter`, `path`, `status` = `written`, `unchanged`, `stale`, or `missing`), `without_directory[]` (lesson ids), `errors[]` |
| `chain seed <lesson> [--base <file>]` | the file a learner starts the lesson from: the base (their accepted file of the previous lesson) with this lesson's stubs and given definitions merged in by name, each placed where the generated starter has it, under a comment line `# ---- <lesson id> ----` (stubs) or `# ---- <lesson id> (given) ----` (given code); with no base, the lesson's starter | `chain`, `lesson`, `text`, `base` (whether one was given), `parsed`, `added[]` (names), `notes[]` |
| `chain adopt <lesson> <file>` | the file with the definitions in the lesson's `pieces` and `extends` replaced by the reference's (inserted when missing); `given` names are inserted when missing | `chain`, `lesson`, `text`, `replaced[]`, `inserted[]`, `notes[]` |
| `chain blank <lesson> <file>` | the file with the bodies of the lesson's pieces replaced by `raise NotImplementedError` (the learner's signatures and docstrings stay; a missing piece is inserted as its stub) | `chain`, `lesson`, `text`, `blanked[]`, `inserted[]`, `skipped[]`, `notes[]` |

`<lesson>` is the lesson's problem id. The three merge commands never write a file: the
result is `text`. They need the library and `chain.toml` only, not the lesson's problem
directory. Merging is by name: a method stub goes at the end of its class when the file
has the class, a function or assignment goes at the end of the file, a name the file
already defines is left alone (`seed`) or replaced in place (`adopt`), and imports that
the added definitions need are added. If the file has no such class, the lesson's whole
class is added at the end and a note says so. `seed` with a base that does not parse
still succeeds: the stubs are appended as text after a comment line, `parsed` is false,
and a note says so. `adopt` and `blank` fail (exit 1) on a file that does not parse.

The scratchpad, `python -m learnai.scratch`, reads one JSON request on stdin,
`{"framework", "code", "solutionCode"?, "problemDir"?}`, and writes one JSON response,
`{"stdout", "value", "error", "durationMs"}`. With `problemDir` (the absolute problem
directory), the problem's `libraries` are importable under their module names, and for
a chain lesson `solutionCode` is run as the chain's module, so `import dyad as dd` in
the snippet is the learner's own file; its names are also in the snippet's namespace,
as for every other problem. If that file does not run, the snippet still runs, and
importing the module raises an `ImportError` that says why. A request without
`problemDir` behaves as before.

`learnai doctor --json` prints one JSON document describing the environment it runs in:
`schema`, `learnai`, `python`, `executable`, `platform{system,machine,release}`,
`frameworks{torch,jax,mlx}` (installed version or null), `packages`,
`hardware{cpu{present,cores}, mlx-gpu{present,name,memory_bytes},
cuda{present,name,memory_bytes,devices[],torch_cuda_version}}`, `hardware_override`,
`root`, `models_dir`. It needs no extra and no network and never fails because a
package is missing (full schema: PROBLEM_AUTHORING section 19).

`learnai assets list --json` prints one JSON document (`models_dir`, `assets[]` with `name`,
`repo`, `revision`, `files`, `size_mb`, `state` = `present | missing | incomplete`,
`present`, `reason`, `path`, `bytes_on_disk`, `problems`, `fetch_command`, and
`issues[]`); it needs no extra and no network. `learnai assets fetch ... --json` needs
`--extra models` and writes `@@WS@@ `-prefixed events `asset_start`, `asset_progress`,
`asset_file`, and `asset_end` (exactly one per asset, last, with `ok` and `message`);
exit code 0 when every asset succeeded, 1 when one failed, 2 for a usage error. A fetch
is pinned to the declared revision, verified, and resumable per file. Full schemas:
PROBLEM_AUTHORING section 15.
Core passes `LEARNAI_ROOT=<root>` to `learnai assets` commands.

`validate` is the quality gate. For every supported framework of a problem: the reference
is accepted; the starter is not accepted. Every mutant is rejected. Metadata is complete
and consistent. A problem that fails validation must not be merged. `validate` reports
each problem as `ok`, `FAIL`, or `SKIP` (nothing could run on this machine; does not
fail the command) and warns about every case it could not run. For a chain lesson it
also checks the generated files against the library, the manifest, that the starter
holds only stubs for the lesson, the reference including regression, and each overlay
mutant against the lesson's own cases. For the starter that means: a stub for every
function of `pieces` and for every function of `extends` that is stubbed whole, and
for a function kept for its hand-off lines the exact text of the previous lesson's
reference. `validate --all` first lists every chain under
`libraries/` (`ok   libraries/<chain>`); a chain whose manifest does not match its
library fails the command. Chains are not counted in the summary line.

Authoring details (the test API, the framework adapter, the kit) are specified in
`docs/PROBLEM_AUTHORING.md`, owned by the Python judge.

## 4. Core API

Types are shown in TypeScript; Rust mirrors them with serde (`camelCase` on the wire).

```ts
type Framework = "torch" | "jax" | "mlx" | "python";
type Difficulty = "easy" | "medium" | "hard";
type DifficultyLevel = 1 | 2 | 3;   // within the difficulty: easy 3 sits just under medium 1
type JudgeKind = "numeric" | "property" | "statistical" | "cost" | "speed" | "simclock" | "service";
type Requires = "cpu" | "mlx-gpu" | "cuda";
type ProblemStatus = "todo" | "attempted" | "solved" | "adopted";   // adopted: section 4.5
type RunMode = "run" | "submit";
type CaseStatus = "pass" | "fail" | "error" | "timeout" | "skipped";
type Verdict = "accepted" | "wrong_answer" | "runtime_error" | "time_limit"
             | "import_error" | "harness_error" | "canceled"
             | "assets_missing" | "hardware_missing";

interface Track { id: string; title: string; description: string; order: number;
                  problemCount: number; solvedCount: number;
                  scene?: string; color?: string;    // absent when none or invalid
                  core: string[]; }                  // core problem ids, in teaching order

interface Area { id: string; title: string; description: string;
                 modules: string[]; }                // existing track ids only, in order

interface Skill { id: string; title: string; name: string; summary: string;
                  art?: string; color?: string;      // absent when none or invalid
                  requires: string[];                // usable skill ids only; never a cycle
                  problems: string[];                // existing problem ids only, in order; never empty
                  row: number; x: number;            // place on the tree: row from 0, center in px of 1000
                  lanes: [number, number][];         // [row, x]: where its trails pass a lower row
                  earnedAt: string | null; }         // ISO 8601; null until earned

interface ProblemSummary {
  id: string; title: string; track: string; order: number;
  difficulty: Difficulty; level: DifficultyLevel;
  frameworks: Framework[]; judges: JudgeKind[]; tags: string[]; prerequisites: string[];
  requires: Requires; status: ProblemStatus; solvedFrameworks: Framework[];
  assets: string[];             // names of the model assets the problem declares
  chain?: ChainPlace;           // only for a lesson of a chain (section 4.5)
}

interface ChainPlace { id: string;                    // the chain's id
                       position: number; length: number;   // "Lesson 2 of 16"; length counts unwritten lessons
                       previous: string | null;       // the lesson before; null for the first
                       pieces: string[]; extends: string[]; }   // what this lesson writes and changes

interface ProblemDetail extends ProblemSummary {
  statement: string;            // Markdown
  hints: string[];              // Markdown each
  editorial: string | null;     // null while locked
  editorialUnlocked: boolean;   // true once solved or explicitly revealed; the workspace
                                // opens the Editorial tab after every accepted submit
  entry: string[];
  timeLimitS: number;
}

interface SolutionFile { code: string; isStarter: boolean; path: string;
                         seed?: SolutionSeed; }       // only for a chain lesson core started
type SeedOrigin = "own" | "course" | "blanked";
interface SolutionSeed { origin: SeedOrigin; previous: string | null;
                         notes: string[]; error: string | null; }
interface AdoptResult { file: SolutionFile; replaced: string[]; inserted: string[];
                        notes: string[]; }

interface Metric { name: string; value: number; unit?: string; limit?: number;
                   higherIsBetter?: boolean; }

interface CaseInfo { id: string; name: string; public: boolean; requires?: Requires;
                     regression?: string; }           // a regression row: the earlier lesson's id
interface Regression { lesson: string; total: number; passed: number;
                       failedCase?: { id: string; name: string }; }
type Skip = { kind: "hardware"; requires: Requires } | { kind: "asset"; asset: string }
          | { kind: "aborted" };
interface CaseResult { id: string; status: CaseStatus; durationMs: number;
                       message: string | null; detail: string | null;
                       stdout: string; metrics: Metric[]; skip?: Skip;
                       regression?: Regression; }     // on a regression row (section 3.6)
interface MissingAsset { name: string; repo: string; sizeMb: number; }

type RunEvent =
  | { type: "preparing"; message: string }                      // environment sync, spawn
  | { type: "start"; cases: CaseInfo[]; env: Record<string, string>;
      requires: Requires; requiresMet: boolean;
      chain?: string }                                          // a chain lesson: the chain's id
  | { type: "caseStart"; id: string }
  | { type: "caseEnd"; result: CaseResult }
  | { type: "log"; stream: "stdout" | "stderr"; text: string }  // diagnostics
  | { type: "end"; verdict: Verdict; passed: number; total: number;
      durationMs: number; metrics: Metric[]; submissionId: number | null;
      skipped: number;                                          // cases not run
      missingAssets?: MissingAsset[]; missingHardware?: Requires;
      message: string | null; detail: string | null };          // import/harness errors, not-judged reasons

interface Submission { id: number; problemId: string; framework: Framework; mode: RunMode;
                       verdict: Verdict; passed: number; total: number; skipped: number;
                       durationMs: number; target: string; createdAt: string;     // ISO 8601
                       adopted: boolean; }            // section 4.5
interface StoredCase extends CaseResult { name: string; public: boolean;
                                          regressionOf?: string; }   // CaseInfo.regression, as announced
interface SubmissionDetail extends Submission { code: string; cases: StoredCase[]; metrics: Metric[]; }

interface FrameworkEnv { framework: Framework; installed: boolean; version: string | null; }
interface EnvStatus { uv: string | null; python: string | null; frameworks: FrameworkEnv[];
                      root: string; }
interface Stats { solved: number; total: number; byDifficulty: Record<Difficulty, [number, number]>;
                  streakDays: number; }

type AssetState = "present" | "missing" | "incomplete";
interface ModelAsset { name: string; repo: string; revision: string; files: string[];
                       sizeMb: number;          // declared approximate download size
                       state: AssetState; reason: string | null;   // why it is incomplete
                       path: string; bytesOnDisk: number; problems: string[]; }
interface AssetList { modelsDir: string; assets: ModelAsset[]; }
type AssetEvent =
  | { type: "preparing"; message: string }                      // environment sync
  | { type: "start"; asset: string; totalBytes: number }
  | { type: "progress"; asset: string; file: string; doneBytes: number; totalBytes: number }
  | { type: "assetEnd"; asset: string; ok: boolean; message: string | null }
  | { type: "log"; text: string }
  | { type: "done"; ok: boolean; canceled: boolean; message: string | null };  // always last
```

Commands (Tauri command names are snake_case; the `Backend` interface uses camelCase):

| command | arguments | returns |
|---|---|---|
| `list_tracks` | | `Track[]` |
| `list_problems` | | `ProblemSummary[]` |
| `get_problem` | `id` | `ProblemDetail` |
| `read_solution` | `id, framework` | `SolutionFile` (the starter if none saved; for a chain lesson its seed, section 4.5) |
| `write_solution` | `id, framework, code` | |
| `reset_solution` | `id, framework` | `SolutionFile` (a chain lesson is seeded again and its adoption cleared) |
| `adopt_piece` | `id, framework` | `AdoptResult`; replaces a chain lesson's part of the learner's file with the reference's and saves it (section 4.5) |
| `start_run` | `problemId, framework, mode, target` + event sink | `runId: string`; stream of `RunEvent` |
| `cancel_run` | `runId` | |
| `list_submissions` | `problemId?` | `Submission[]` newest first |
| `get_submission` | `id` | `SubmissionDetail` |
| `unlock_editorial` | `id` | `ProblemDetail` |
| `get_reference` | `id, framework` | `string` (only when editorial is unlocked) |
| `env_status` | | `EnvStatus` |
| `env_install` | `framework` + event sink | stream of `{type:"log",...}` then `{type:"done", ok}` |
| `get_stats` | | `Stats` |

| `list_areas` | | `Area[]`, sorted by the area file's `order`, then by file name |
| `list_skills` | | `Skill[]`, sorted by `row`, then `x` (file-name order within a tie) |
| `skills_earned_by` | `submissionId` | `Skill[]`: the skills that submission earned, in the same order; fails when there is no such submission |
| `get_problem_asset` | `id, path` | `string`: a `data:` URL. `path` is relative to the problem's `assets/` directory and may not escape it; only `.svg` and `.png`, at most 1 MiB; an SVG must be UTF-8 and a PNG must have the PNG signature |
| `list_catalog_issues` | | `{ path: string; message: string }[]` (malformed tracks, problems, areas, and skills, and track, area, core, and skill entries that were skipped) |
| `list_assets` | | `AssetList` (runs `learnai assets list --json`) |
| `fetch_assets` | `names: string[], target?` + event sink | `jobId: string`; stream of `AssetEvent` (runs `learnai assets fetch <names> --json` with `--extra models`) |
| `cancel_asset_fetch` | `jobId` | |
| `remove_asset` | `name` | `AssetList`; deletes `<models dir>/<name>` after checking that `name` is a declared asset |
| `run_scratch` | `framework, code, solutionCode?, problemId?` | `{ stdout: string; value: string \| null; error: string \| null; durationMs: number }`; runs `python -m learnai.scratch` (section 3.7) with a 5 s limit. With `problemId` the request carries that problem's `problemDir`, so its `libraries` are importable and a chain lesson's `solutionCode` is the chain's module; an unknown id fails |

Rules: only `submit` runs are stored as submissions with a code snapshot; `run` results
are ephemeral. A canceled submit, or one whose process never launched, is not stored.
`cancel_run` on an unknown or finished run is a no-op. `EnvStatus.frameworks` includes a
`python` entry. The saved content-root setting lives in `root.json` in the Tauri app
config directory (it cannot live in the database, which sits under the root). Overall
run limit: 600 s until the harness `start` event (environment sync can be slow), then
30 s + cases x `time_limit_s`. Streak: consecutive local days with an accepted submit,
ending today or yesterday. A problem is `solved` once any framework has an accepted submit, and
`attempted` once a solution file differs from the starter or any submit exists. A chain
lesson can also be `adopted`, and its file is compared with its seed (section 4.5).
Solutions live at `workspace/<problem id>/<framework>.py` so they can be edited in any
editor; the app re-reads the file when the window regains focus.

Model assets: one fetch job at a time (a second `fetch_assets` fails with a clear
message). Canceling kills the process group; completed files are kept, so a later fetch
resumes. `cancel_asset_fetch` on an unknown or finished job is a no-op. `remove_asset`
fails while a fetch is running, and `env_install` and `fetch_assets` refuse to run at
the same time (both change the one environment). Every uv call core makes passes the
full set of installed extras, so no call removes another's packages. The app never
downloads anything without an explicit click. `assets_missing` and `hardware_missing` submits are stored (with `skipped`) but
never count as solved or toward the streak.

Skills: nothing about a skill is stored; `earnedAt` is derived from the submissions
table on every call. A problem's first solve is its earliest accepted submit that is not
a review attempt, in any framework. A skill is earned once every one of its problems
has a first solve and every skill it requires is earned, and `earnedAt` is the latest
of those first solves and of the required skills' earned times (compared as times,
returned as stored). So a skill whose problems were all solved earlier is earned at the
moment the last skill it was waiting on is earned. `skills_earned_by` returns the
skills whose `earnedAt` equals the submission's `createdAt`: the skills that submit
earned, including one further down that was only waiting on a skill it earned. It
returns an empty list unless the submission is an accepted submit that is not a review
attempt; a later accepted submit of a problem that is already solved earns nothing.
Devbridge: both follow the general rule (section 4.3); `skills_earned_by` with an
unknown `submissionId` is `404`.

### 4.1 Run targets

A target is where the harness runs. `local` always exists. An **SSH target** runs the
same harness on a remote POSIX host (Linux with or without an NVIDIA GPU, or another
Mac) and streams the same events back; its name is `ssh:<alias>`.

```ts
interface SshHost { alias: string; hostName: string | null; user: string | null;
                    port: number | null; }                // from ~/.ssh/config, no wildcards
type CheckStepId = "connect" | "uv" | "sync" | "environment" | "doctor";
interface CheckStep { id: CheckStepId; ok: boolean; message: string;
                      fix: string | null; }               // fix: a command or instruction for the user
interface RemoteDoctor { python: string; system: string; machine: string;
                         frameworks: Partial<Record<Framework, string | null>>;
                         hardware: Requires[];            // what is present, always with "cpu"
                         gpuName: string | null; gpuMemoryBytes: number | null; }
interface TargetCheck { ok: boolean; checkedAt: string; steps: CheckStep[];
                        doctor: RemoteDoctor | null; }
interface TargetInfo { name: string;                      // "local" | "ssh:<alias>"
                       kind: "local" | "ssh"; label: string;
                       host: string | null; remoteDir: string | null;
                       lastCheck: TargetCheck | null; }
type TargetCheckEvent =
  | { type: "step"; step: CheckStep }
  | { type: "log"; text: string }
  | { type: "done"; check: TargetCheck };                 // always last
```

| command | arguments | returns |
|---|---|---|
| `list_ssh_hosts` | | `SshHost[]` |
| `list_targets` | | `TargetInfo[]`, `local` first |
| `add_target` | `host, remoteDir?` | `TargetInfo[]`; `host` must be an alias from `list_ssh_hosts`; `remoteDir` defaults to `~/.learnai` |
| `remove_target` | `name` | `TargetInfo[]`; removing `local` fails; nothing is deleted on the remote host |
| `check_target` | `name` + event sink | `jobId: string`; stream of `TargetCheckEvent` |

Rules:

- The app uses the system `ssh` and `rsync` and the user's own SSH configuration and
  agent. It **never** stores, reads, or asks for keys or passwords: every invocation
  uses `BatchMode=yes` (no prompts) and a connect timeout. A host that needs a password
  or an unknown host key fails the `connect` step with a `fix` that tells the user what
  to do in a terminal. Host aliases and remote directories are validated and passed as
  separate arguments, never spliced into a shell string unquoted.
- Remote layout: `<remoteDir>/root/` mirrors a content root: `python/` (without the
  virtual environment and caches), `problems/<track>/<id>/` for the problem being run,
  and `workspace/<id>/<framework>.py` for the solution. `launch` syncs these (only
  what changed), then runs the section 3.5 command there with `LEARNAI_ROOT` set and
  the extras the job's framework needs, emitting `preparing` events for each step.
- `check_target` runs the bootstrap: connect; find `uv` (the `fix` gives the official
  install command, which the user runs; the app does not install software on a remote
  host unasked); sync `python/`; build the environment; run `learnai doctor --json`. The
  result is saved as `lastCheck`. A run on a target never requires a prior check.
  The environment step runs `uv sync --inexact`. `check_target` on `local` runs only
  the `uv` and `doctor` steps and installs nothing. A check cannot be canceled.
- Cancel and timeouts terminate the remote process tree, not only the local `ssh`:
  the harness runs under a small POSIX supervisor in its own process group, and the
  supervisor kills the group when its stdin (the SSH channel core holds open) closes.
  On total network loss the remote side cleans up when its sshd notices. A connection
  dropped mid-run ends the run with `harness_error` and a message saying so.
- Targets are stored in the settings table. Submissions record the target name.
  `start_run` with an unknown target fails with a clear message.
- Model assets on a remote target live under `<remoteDir>/root/.learnai/models/`.
  `fetch_assets` takes an optional `target` (default `local`) and runs the same fetch
  there, syncing the problem directories that declare the assets first; `list_assets`
  and `remove_asset` are local only.
- Devbridge: the four plain commands as `POST /api/<command>`; `POST /api/check_target`
  returns `{"jobId"}` with events at `GET /api/jobs/<jobId>/events`.

### 4.2 Spaced re-solve

Solving a problem once is not mastery. After a problem is first solved, the app asks the
learner to solve it again **from the blank starter** at growing intervals.

```ts
interface Review { problemId: string; stage: number;        // 0-based index into the intervals
                   intervalDays: number; dueAt: string;     // ISO 8601
                   lastReviewedAt: string | null; due: boolean; }
type ReviewAction = "forgot" | "snooze" | "retire";
```

| command | arguments | returns |
|---|---|---|
| `list_reviews` | | `Review[]`, active reviews only, soonest due first |
| `start_review` | `id, framework` | `SolutionFile`: the review file, reset to the starter (for a chain lesson, to the learner's file with the lesson's piece blanked: section 4.5) |
| `read_review_solution` | `id, framework` | `SolutionFile` (the starter, or that blanked file, if none saved) |
| `write_review_solution` | `id, framework, code` | |
| `resolve_review` | `id, action` | `Review[]` |
| `get_settings` | | `Settings` (`{ reviewsEnabled: boolean; editorIntelligence: boolean }`, section 4.4) |
| `set_reviews_enabled` | `enabled` | `Settings` |

Rules:

- Intervals are 3, 7, 21, 60, and 180 days. The first accepted submit of a problem (any
  framework) creates its review at stage 0, due 3 days later. Problems solved before the
  feature existed get a review dated from their first accepted submit.
- A review attempt is written to `workspace/<id>/review/<framework>.py`; the learner's
  saved solution is never touched. `start_run` takes `review?: boolean`; a review run
  judges the review file. `Submission` gains `review: boolean`.
- An accepted review **submit** advances the stage and sets the next due date from the
  time of the submit; after the last interval the review is retired (the problem is
  mastered). A non-accepted review submit changes nothing. `forgot` (the learner gave up
  and looked at their solution or the editorial) resets to stage 0, due the next day;
  `snooze` moves the due date to one day after the later of now and the current due date,
  without changing the stage; `retire` ends reviews for the problem.
- The review file is removed when a review is resolved (accepted review submit, `forgot`,
  `retire`); `snooze` keeps it, and `start_review` is the explicit reset. A review run or
  `start_review` fails when the problem has no active review or reviews are off. A review
  need not be due to be run. A normal accepted submit does not advance a review.
- While a review is in progress the workspace hides hints, the editorial, the reference,
  and the learner's earlier submissions' code until the learner chooses `forgot`. An
  accepted review submit ends the review, so the workspace opens the editorial then too.
- `Stats` gains `reviewsDue: number`. Review submits count toward the streak. Reviews can
  be turned off in Settings (stored setting `reviews_enabled`, default on); when off,
  nothing is scheduled or shown, and existing schedules are kept. Turning reviews on
  schedules problems solved while they were off, dated from their first accepted submit.
- Hiding during a review is done by the UI; core still serves the editorial and reference.

**Case stages (capstones).** `CaseInfo` and `StoredCase` gain `stage?: string`, taken
from `start.cases[].stage`. When any case has a stage, results group cases by stage in
first-appearance order and show per-stage pass counts ("3/5 passed"). The heading reads "Stage <label>" (the label as written if
it already begins with "Stage"); in a staged problem, cases without a stage are grouped
last under "Other cases". Stages gate nothing: every selected case runs and the
verdict is computed from all cases. `case_end`, `end`, and the verdict do not mention
stages; consumers derive per-stage progress from `start.cases` and case statuses.
`case_end.duration_ms` excludes one-time library initialization the judge pays inside a
case with the clock stopped; `end.duration_ms` is wall time and includes it.

### 4.3 Transports

**Tauri.** One `#[tauri::command]` per row above. JavaScript passes camelCase argument
names (Tauri maps them to snake_case Rust parameters). Streaming commands take an extra
argument `onEvent: Channel<RunEvent>` (or `Channel<InstallEvent>`, `Channel<AssetEvent>`, `Channel<TargetCheckEvent>`, `Channel<EditorEvent>`);
`start_run` returns the `runId` immediately and events flow over the channel until `end`
(`fetch_assets` likewise returns the `jobId` and streams until `done`). Errors are
returned as a string message.

**Devbridge (HTTP, dev and test only).** Listens on `127.0.0.1:1421`, CORS open to the
Vite dev origin.

- `POST /api/<command>` with a JSON object body of the camelCase arguments (empty object
  when there are none). Success: `200` with the JSON result (`null` for no result).
  Failure: `4xx/5xx` with `{"error": "<message>"}`.
- `POST /api/start_run` returns `{"runId": "..."}`. Events:
  `GET /api/runs/<runId>/events` as server-sent events, one `data: <RunEvent JSON>` per
  event. The bridge buffers events per run and replays from the first event to a
  subscriber that connects late; the stream closes after `end`.
- `POST /api/env_install` returns `{"jobId": "..."}`; events at
  `GET /api/jobs/<jobId>/events`, same rules, closing after `done`.
- `POST /api/fetch_assets` returns `{"jobId": "..."}`; `AssetEvent`s at the same
  `GET /api/jobs/<jobId>/events`, closing after `done`.

`InstallEvent = { type: "log"; text: string } | { type: "done"; ok: boolean; message: string | null }`.
The Tauri `env_install` command resolves with no value once the install has finished
(after the `done` event).

### 4.4 Editor intelligence

Completion, hover documentation, signature help, and quiet diagnostics in the solution
editor come from a language server that core runs locally: **ty** (Astral, pinned in
the `editor` extra). A second, optional process fills in docstrings ty cannot see.
Everything below the editor lives in core (`lsp.rs`, `docs.rs`) and the `learnai`
package (`learnai/editor/docs.py`); both shells expose it identically.

**Processes.** One language server for the whole app, started on demand:
`<root>/python/.venv/bin/ty server`, run directly (not through `uv run`: no uv startup,
and nothing can resync the environment), with `VIRTUAL_ENV` set to the environment and
the workspace directory as working directory. One docs helper, started on the first
`editor_docs` call: `<root>/python/.venv/bin/python -I -m learnai.editor.docs`. Each
leads its own process group, which is killed on stop, on replacement, when the
preference is turned off, and when the app exits (Tauri `RunEvent::Exit`; the devbridge
on Ctrl-C and SIGTERM; dropping the last `Core`). Both also exit by themselves when
their stdin closes, so a killed app leaves nothing behind.

**Root and files.** The server's root is always `<root>/workspace` (symlinks resolved),
never a problem folder: with the workspace as root, a solution literally named
`torch.py` does not shadow the real `torch` package, and nothing under `problems/`
(reference solutions included) is indexed or offered. The client forms document URIs
from the `rootUri` of the `ready` state, which has no trailing slash:

```
<rootUri>/<problem id>/<framework>.py            the saved solution
<rootUri>/<problem id>/review/<framework>.py     a review attempt
```

Path segments are percent-encoded as in RFC 3986 (`encodeURIComponent` per segment;
problem ids and framework names need no encoding today). Do not build URIs from
`SolutionFile.path`: it is not symlink-resolved and the server reports diagnostics
under the resolved path. The file need not exist on disk: `textDocument/didOpen`
carries the text, and an unsaved starter gets the same completions and diagnostics.

```ts
interface Settings { reviewsEnabled: boolean; editorIntelligence: boolean; }

type EditorStopReason = "requested" | "replaced" | "disabled" | "shutdown";
type EditorState =
  | { status: "notInstalled"; message: string }                 // terminal
  | { status: "starting" }
  | { status: "ready"; sessionId: string; serverName: string;   // "ty"
      serverVersion: string | null;                             // "0.0.104"
      rootUri: string;                                          // file:///abs/learnai/workspace
      workspacePath: string;                                    // /abs/learnai/workspace
      generation: number }                                      // 1, 2, ... per server process
  | { status: "restarting"; attempt: number; maxAttempts: number; delayMs: number;
      message: string }
  | { status: "failed"; message: string }                       // terminal
  | { status: "stopped"; reason: EditorStopReason };            // terminal
type EditorEvent =
  | { type: "state"; state: EditorState }
  | { type: "message"; message: string };   // one JSON-RPC message from the server, as JSON text

interface EditorStatus { enabled: boolean; installed: boolean; installing: boolean;
                         serverVersion: string | null;
                         state: EditorState | null; }   // latest state of the latest session

interface EditorDocs { found: boolean; name: string | null; kind: string | null;
                       signature: string | null; doc: string | null;
                       truncated: boolean; reason: string | null; }
```

| command | arguments | returns |
|---|---|---|
| `get_settings` | | `Settings` |
| `set_editor_intelligence` | `enabled` | `Settings`; turning it off stops the server and the docs helper before returning |
| `editor_status` | | `EditorStatus`; starts nothing |
| `editor_start` | event sink | `sessionId: string`; stream of `EditorEvent` |
| `editor_send` | `sessionId, message` | nothing; `message` is one JSON-RPC message as JSON text |
| `editor_stop` | `sessionId?` | nothing; returns once the processes are gone |
| `editor_install` | event sink | stream of `InstallEvent`, exactly like `env_install` |
| `editor_docs` | `source, expr, member?` | `EditorDocs` |

**Session lifecycle.** `editor_start` begins a session and returns its id at once. A
session that is already running is stopped first (its stream ends with `stopped`,
reason `replaced`, and its server is gone before the call returns): a language server
accepts `initialize` once, so every new client needs a new server. The stream is:

```
starting, ready(generation 1), message*, [restarting, starting, ready(generation n), message*]*, terminal
```

- Exactly one terminal state ends every stream, and it is the last event:
  `notInstalled` (the only event, nothing was started), `failed`, or `stopped`.
- `ready` means a fresh server process is running and waiting for `initialize`. It may
  arrive before `editor_start` resolves, which is why it repeats the `sessionId`. Send
  nothing before `ready`.
- **Every `ready` is a new process that knows nothing.** On `ready` with a higher
  `generation`, discard the LSP client and create a new one: send `initialize`,
  `initialized`, and `textDocument/didOpen` for the open document again.
- A server that dies (exit, kill, or output that is not framed messages) is started
  again after `delayMs`: 500 ms, doubling, at most 8 s, at most 4 times in a row. A
  server that ran for 60 s resets the count. Past the limit the session ends with
  `failed`; `message` is written for the user and says what to do. Between `restarting`
  and the next `ready`, `editor_send` fails.
- `editor_send` fails with "the editor session is not running" when the session is not
  the current one (stopped, replaced, failed) or its server is being restarted, and
  with an "invalid argument" error when `message` is not one JSON object. A client
  should treat a failed send as a lost message and wait for the next state event.
- `editor_stop` with a `sessionId` stops only that session (a late stop from a page
  that was replaced does nothing); without one it stops whatever runs. Stopping the
  current session also stops the docs helper. Unknown or ended sessions are a no-op.
- `editor_start` and `editor_docs` fail with "editor intelligence is turned off in
  Settings" while the preference (stored setting `editor_intelligence`, default on) is
  off. Turning it off ends a running session with `stopped`, reason `disabled`.

**Messages and framing.** The transport carries bare JSON-RPC text in both directions,
which is what `@codemirror/lsp-client` expects of a `Transport`
(`send(message: string)`, `subscribe(handler)`): `send` maps to `editor_send`, and each
`{ type: "message" }` event is one whole message for the handlers. Core adds
`Content-Length` framing toward the server's stdin and removes it from its stdout
(partial reads and several messages per read are handled; a body over 64 MiB or a bad
header ends that server). Messages pass through unchanged and in order, including
server-to-client requests and the client's responses to them, with one exception.

**The `initialize` rewrite (in core, so both shells behave alike).** Core parses every
client message; a request whose method is `initialize` is changed before it reaches the
server:

| field | becomes | why |
|---|---|---|
| `params.processId` | core's process id | the server can notice the app dying |
| `params.rootUri`, `params.workspaceFolders` | the workspace directory | only the learner's solutions are indexed, whatever the client sends |
| `params.rootPath` | removed | superseded by `rootUri` |
| `params.initializationOptions` | replaced by core's settings (below) | core owns the server's configuration |
| `params.capabilities.textDocument.diagnostic` | removed | the CodeMirror client advertises pull diagnostics and never pulls; without the capability ty pushes `textDocument/publishDiagnostics` |
| `params.capabilities.workspace.configuration` | removed | ty then reads its settings from the initialization options instead of asking the client |

Core's initialization options are ty's `diagnosticMode: "openFilesOnly"`,
`completions.autoImport: false`, and its inline `configuration` (the content of a
`ty.toml`, which takes precedence over any configuration file, so no file is written
into the workspace): `environment.python` is
the project's virtual environment, `environment.extra-paths` lists the provided
libraries when the catalog has any (section 4.5), and `rules` is `all = "ignore"` plus seven rules as
errors: `unresolved-reference`, `import-not-found`, `missing-attribute`,
`missing-argument`, `too-many-positional-arguments`, `unknown-argument`,
`parameter-already-assigned`. ty's defaults are too noisy for this catalog; this set
reports nothing in any reference solution and still catches a mistyped name. Syntax
errors are always reported (code `invalid-syntax`). Auto-import completions are off
because they offer every name in the environment (JAX and MLX internals in a torch
solution) and insert a working import only in a client that applies the item's
`additionalTextEdits`; completion therefore covers names in scope and members of
imported modules. The client's own capabilities otherwise pass through; the
`initialize` response (including a `diagnosticProvider` the client should ignore) is
not changed.

**Installing.** The server ships as the uv extra `editor` (`ty==<pinned>`, a 14 MB
download, 29 MB installed). Nothing is installed by `editor_start`: when the server is missing, the
stream is the single state `notInstalled`, and `editor_status.installed` is false.
`editor_install` is the explicit install, the same model as `env_install`: one
`uv sync` with every installed extra plus `editor`, streamed as `InstallEvent`s ending
in `done`. Once installed, `editor` is part of the enabled extras that every uv call
passes, so later framework installs and runs keep it; it is adopted the same way when
it was installed from a terminal. One install at a time, and not during a model
download (the same errors as `env_install`). After a successful install, call
`editor_start` again. After any `env_install`, start a new session too: ty is not
told about packages that appear in the environment while it runs. The `editor` extra
is not sent to SSH targets.

**Runtime docs (`editor_docs`).** ty's hover has no docstring for names that only get
one at import time (most of `torch.nn.functional`, all of `torch.linalg`). The helper
imports the library and asks `inspect`:

- `source` is the document text (at most 1 MiB), `expr` a dotted name as the file
  spells it (`F.scaled_dot_product_attention`) or fully qualified (`torch.linalg.svd`).
  With `member`, the lookup is for that attribute of `expr`: for a completion item, pass
  the expression before the dot and the item's label. An empty `expr` with a `member`
  looks up a bare name.
- The learner's file is never imported or executed. Only its `import` and `from`
  statements are read (with `ast`, anywhere in the file, and line by line when the file
  does not parse) to learn what `F` or `np` refers to. Local variables and builtins are
  not guessed at.
- Only `torch`, `jax`, `mlx`, `numpy`, `learnai.kit`, and a fixed list of standard
  library modules are ever imported, lazily. The process runs isolated (`python -I`), so
  nothing in the workspace is importable.
- Result: `found` says whether the name resolved. `name` is the public dotted path
  (`torch.nn.functional.scaled_dot_product_attention`), `kind` is `module`, `class`,
  `function`, `property`, or `value`, `signature` is `name(parameters) -> result` on one
  line (from `inspect.signature`, or from the first lines of the docstring for C
  functions) or null, and `doc` is the docstring as plain text, lightly tidied
  (reStructuredText roles and double backticks become single-backtick code; sections,
  directives, and math are left as written), at most 16,000 characters (`truncated`
  says whether it was cut), or null when there is none; a `value` never has a `doc`.
- `reason` when `found` is false: `not_a_name` (not a plain dotted name),
  `unknown_name` (does not start at an import of the file or an allowed package),
  `not_allowed`, `not_installed` (MLX on Linux, JAX not installed), `import_failed`,
  `no_attribute`, `bad_request`, or `unavailable`.
- A helper that cannot start, crashes, or does not answer within 20 s is killed and
  the lookup returns `found: false, reason: "unavailable"` (not an error); a later
  lookup starts a new one after 10 s. The first lookup pays the library import (about
  0.7 s for torch); later ones take about a millisecond.

The helper's own protocol (core is its only client) is line-delimited JSON: a request
`{"id": 1, "source": "...", "expr": "F.softmax", "member": null}` per line on stdin, and
the `EditorDocs` object plus the same `id` per line on stdout.

**Transports.** Tauri: `editor_start` takes `onEvent: Channel<EditorEvent>` and
resolves with the session id; `editor_install` takes `onEvent: Channel<InstallEvent>`
and resolves after `done`, like `env_install`. Devbridge:

- `POST /api/editor_start` returns `{"sessionId": "..."}`; events at
  `GET /api/editor/<sessionId>/events` as server-sent events, one
  `data: <EditorEvent JSON>` per event, replayed from the first event to a subscriber
  that connects late, closing after the terminal state. Every event carries its index
  as the SSE `id`; a request with `Last-Event-ID: <n>` (what an `EventSource` sends when
  it reconnects) resumes at event `n + 1`, so no message is delivered twice. The bridge
  keeps the latest 4096 events of a session.
- `POST /api/editor_send` with `{"sessionId", "message"}`, `POST /api/editor_stop` with
  `{"sessionId"?}`, `POST /api/editor_docs` with `{"source", "expr", "member"?}`,
  `POST /api/editor_status`, and `POST /api/set_editor_intelligence` with `{"enabled"}`
  follow the general rule (section 4.3). "Not running" and "turned off" are `409`; a
  message that is not a JSON object is `400`.
- `POST /api/editor_install` returns `{"jobId": "..."}`; events at
  `GET /api/jobs/<jobId>/events`, closing after `done`.

**Known limits.**

- ty is in beta and pinned to an exact version; upgrading it means re-checking the
  rule set against the catalog and the tests in `crates/core/tests/editor_real.rs`.
- One session at a time for the whole app: a second window or browser tab that starts a
  session ends the first one's.
- `ready` is emitted when the process has been spawned, not when it has answered
  anything; a server that dies at once shows up as `restarting` right after `ready`.
- The server does not watch files. It sees a solution only through `didOpen` and
  `didChange`, and other saved solutions as they were on disk when first read.
- Completion offers no names that are not imported yet (auto-import is off; one line in
  `lsp.rs` turns it on). Nothing from `problems/` is ever offered.
- Hover and completion documentation from ty is Markdown with reStructuredText
  remnants; `editor_docs` returns plain text. Neither is rendered reStructuredText.
- The docs helper holds its libraries in memory while it runs (about 200 MB with torch
  imported; the language server uses about 120 MB).
- ty itself has been run only on macOS. In CI `tests/editor_real.rs` skips itself,
  because that job installs no Python environment. On Windows `tests/editor.rs`
  (Unix-only) does not run either, which leaves this module's unit tests.

### 4.5 Chain lessons

A chain is a module whose lessons build one library file (`docs/PROBLEM_AUTHORING.md`
section 21). The Python side owns the format and the merges (section 3.7); this is
what core adds. Everything here is in `catalog.rs`, `chain.rs`, `app.rs`, and
`store.rs`.

**Catalog.** `problem.toml` may carry `chain = "<chain>"` and `libraries = ["<chain>", ...]`.
For every chain a problem names, core reads `libraries/<chain>/chain.toml` itself
(cached by modification time and size, like every other catalog file): the import name
and, per `[[lesson]]` table, the id, `pieces`, and `extends`. The order of the chain is
the order of the tables. `ProblemSummary.chain` is the lesson's place; `previous` is
null for the first lesson and when the lesson before has no problem directory. These
are catalog issues, and each leaves the problems in the catalog as ordinary problems
(no `chain`, the plain starter): a manifest that is missing or does not parse, an `id`
that is not the directory name, a `module` that is not an identifier, a lesson listed
twice, a chain name that is not a slug, a problem that names a chain which does not
list it, and a problem that lists its own chain under `libraries`.

**The seed.** With no saved file, a chain lesson opens on a seed instead of
`starter/python.py`:

- If the previous lesson has an accepted submit that is not a review attempt, the seed
  is `learnai chain seed <lesson> --base -` over the code of the latest such submit
  (adopted or not): the learner's own library with this lesson's stubs merged in.
  `SolutionSeed.origin` is `own`.
- Otherwise the seed is the lesson's starter (the course's library up to here, with the
  stubs) and `origin` is `course`. The first lesson has no `seed` at all.
- The seed is stored in the state database (table `chain_seeds`: the text, the origin,
  the previous lesson, and the submission it was built from). `isStarter`, and the
  `attempted` status, compare the file with the stored seed. The seed is kept for as
  long as the file exists. While no file has been saved, a seed whose basis changed
  (the previous lesson was solved, or solved again) is computed again, so looking at a
  later lesson early does not pin it to the course's version.
- If the command fails, the starter stands in and `SolutionSeed.error` carries the
  reason; nothing is stored, so the next `read_solution` tries again.
- `reset_solution` removes the file, the seed, and the adoption, and seeds again from
  the previous lesson as it stands now. Each lesson keeps its own file,
  `workspace/<lesson id>/python.py`; nothing propagates backward.
- A run of a lesson that has no file yet, and whose seed is not the starter, first saves
  the seed, so the judge has a file. The file still counts as unchanged.

**Adopting a piece.** `adopt_piece` runs `learnai chain adopt <lesson> -` over the
learner's current file, saves the result, and records the adoption (table
`chain_adoptions`, one row per lesson while its file comes after an adoption). It fails
unless the problem is a chain lesson (`400` on the devbridge) and its editorial is open
(`403`). While the row exists, every submit of the lesson that is not a review attempt
is stored with `adopted: true`. `reset_solution` deletes the row.

`adopted` is derived from the submissions table on every call, like `solved`: a lesson
is `solved` once it has an accepted submit with `adopted` false, and `adopted` when its
only accepted submits have `adopted` true. An adopted lesson counts as done for seeding
the next lesson (the seed takes the latest accepted submit either way) and opens its
editorial. It is not a solve: it is left out of `solvedFrameworks`, of `Track.solvedCount`
and `Stats`, of the first solves that earn skills, and of the streak, and it schedules
no review. A lesson that was solved and later adopted stays `solved`.

**Reviews.** A review of a chain lesson starts from `learnai chain blank <lesson> -` over
the code of the lesson's latest accepted submit that is not a review attempt: the
learner's file with the lesson's piece as stubs again (`SolutionSeed.origin` is
`blanked`). It is stored like a seed (kind `review`) until the attempt is discarded:
by `start_review`, by `forgot` or `retire`, or by the accepted review submit. If the
command fails the starter stands in, with the reason. The schedule advances as for any
problem.

**Regression rows.** Core passes `start.chain`, `CaseInfo.regression`, and
`CaseResult.regression` through (the harness writes `failed_case`; the wire has
`failedCase`). A stored case keeps the announced lesson id as `regressionOf`, because
`regression` is absent when the judge was killed. A consumer that ignores all of these
shows the rows as hidden cases, and submissions stored before they existed read as
before.

**Provided libraries.** `run_scratch` sends `problemDir` and sets `LEARNAI_ROOT`. The
language server gets `environment.extra-paths` in its inline configuration: the
directories `libraries/<chain>/` of the chains that some problem lists under
`libraries`, so `import dyad` resolves in the editor. The key is left out when there are
none.

**Remote targets.** Before a run on an SSH target, core also mirrors the problem
directories of the earlier lessons of a chain lesson (`problems/<track>/<id>/`, with
their track files) and, for a chain lesson or a problem with `libraries`, the whole
`libraries/` directory to `<remoteDir>/root/libraries/`.

**How the commands run.** `uv run --project <root>/python --no-sync -- learnai chain
seed|adopt|blank <lesson> ... --json` with `LEARNAI_ROOT` set, the file on standard
input, and a 30 s limit after which the process group is killed. `--no-sync` because
the merges need only the standard library: opening a lesson never installs anything.
Like every command, they run on the shells' blocking pools, never on the UI thread.

**Schema.** Version 4 of the state database adds `submissions.adopted` (default 0) and
the tables `chain_seeds` and `chain_adoptions`.

## 5. Front end

Stack: React, TypeScript, Vite, Tailwind CSS, shadcn/ui, CodeMirror 6, TanStack Router
and Query. Fonts are self-hosted (the app must work offline). Design direction and tokens
live in `docs/DESIGN.md`.

Component rules (enforced in review):

1. Every interactive element comes from a shadcn primitive in `src/components/ui/`.
   Do not hand-roll buttons, dialogs, menus, tabs, tooltips, inputs, or scroll areas.
2. App-specific UI is built as named, reusable components composed from those
   primitives under `src/components/<area>/`. A pattern used twice becomes a component.
3. Screens under `src/routes/` compose components; they contain layout and data wiring,
   not styling one-offs. No inline `style=` except for dynamic values.
4. Colors, type sizes, spacing, and radii come from design tokens. No raw hex values or
   arbitrary Tailwind values in components.
5. Data access goes through the `Backend` interface via TanStack Query hooks in
   `src/lib/api/`. Components never call `invoke` or `fetch` directly.

### 5.1 Editor intelligence in the front end

The client side of section 4.4. Logic that needs no DOM lives in `src/lib/editor/` and
is unit-tested; what touches CodeMirror lives in `src/components/editor/language/`.

**One session for the app** (`lib/editor/session.ts`, `EditorSessionManager`, exported
as the singleton `editorSession`). An editable `CodeEditor` that is given the `document`
it holds (`{ problemId, framework, review? }`) acquires the session while it is mounted;
read-only editors and editors without a document never do. The first acquire calls
`editor_status` (a preference that is off is a state, not an error) and then
`editor_start`; the server keeps running for 20 s after the last editor lets go, so
moving between problems reuses it. Starts are serialized, and the events of a session
that was stopped or replaced are ignored. The UI reads one reduced view
(`useEditorSession`): `idle`, `off`, `starting`, `ready` (with a connection),
`restarting`, `notInstalled`, `failed`. `stopped` maps to `idle` (`off` for reason
`disabled`); a window that lost the server to another one starts it again when it
regains focus. `restart()` starts a new session after `env_install` and
`editor_install` succeed and behind "Try again"; `setEnabled` follows the Settings
switch.

**One LSP client per `ready`.** Every `ready` state becomes an `EditorConnection` with
its own `SessionTransport` (`lib/editor/transport.ts`): messages go to `editor_send`
one at a time and in order (two HTTP requests in flight could overtake each other), a
failed send is a lost message, and a closed transport sends and delivers nothing. The
CodeMirror side keeps one `LSPClient` (`@codemirror/lsp-client`) per connection
(`language/client.ts`), created when the first editor sees the connection; a higher
generation is a new connection and therefore a new client that sends `initialize` and
reopens the document.

**Documents.** `documentUri(rootUri, document)` (`lib/editor/uri.ts`) forms the URI as
section 4.4 specifies. `CodeEditorView` holds the language extension in a compartment
and reconfigures it when the connection or the URI changes: the old plugin is destroyed
(`didClose`) and the new one created (`didOpen` with the current text), and diagnostics
of the previous document are cleared. Values that arrive from outside (file changed on
disk, reset, framework switch) are ordinary transactions, so the client's change
tracking sends them like typing.

**Floating layers.** The editor sits in a clipped, resizable pane, so the suggestion
list, its documentation panel, hover cards, signature help, and diagnostic tooltips are
mounted on `document.body` (`tooltips({ parent })` in `CodeEditorView`; CodeMirror
copies the theme classes to that container) and kept 8 px inside the window. The
documentation panel is placed by `placeInfo` (`lib/editor/info-position.ts`): level
with the list on the side away from the cursor line and no taller than the room to the
window's edge, so a long entry scrolls inside the panel and never covers the line
being typed.

**Features** (`language/`), all on the client's request API rather than its built-in
sources, which render Markdown as HTML and cannot take the docs fallback:

- Completion (`completion.ts`): while typing a word, after a dot, and on Ctrl-Space,
  not inside strings or comments. Each row shows the kind as a word; the side panel
  shows the item's signature and documentation. The server's `sortText` is replaced
  (it ranks modules first, so `export` above `exp`): CodeMirror's match score decides,
  then public names before `_private` before `__dunder__`, alphabetically. ty marks
  every list incomplete because it filters by the typed prefix; such a list is reused
  while the word grows and asked for again when it shrinks or when it hit the server's
  1000-item limit (`completionValidity`). A request that fails falls back to
  CodeMirror's local Python completion.
- Hover (`hover.ts`), signature help (`signature.ts`: on `(` and `,`, the active
  parameter set apart, its documentation underneath, Escape closes), and diagnostics
  (`diagnostics.ts`: pushed diagnostics through `@codemirror/lint`, severity 4 dropped,
  no gutter; the document is synced 400 ms after the last edit).
- Docs fallback (`lib/editor/docs-lookup.ts`): when the server's hover or a completion
  item has no documentation and the name could be a library name (it starts at an
  import of the file or a known package), `editor_docs` is asked: with the dotted
  expression under the pointer for hover, with the receiver and `member` for a
  completion item. Lookups are debounced (150 ms), cached per name and import lines,
  shared while in flight, and never reject; `found: false` and failures show what the
  server gave. A hover waits at most 250 ms for the answer and fills it in afterwards.
- Documentation (`lib/editor/doc-format.ts`, `language/doc-view.ts`): both dialects
  (ty's Markdown with reStructuredText remnants, the helper's plain docstrings) are
  tidied into blocks (paragraphs, headings, argument lists, code, math, notes, lists)
  and built with `createElement` and `textContent`; nothing is parsed as HTML. Math is
  typeset with KaTeX when it parses and shown as source otherwise.

**Styling** is `components/editor/language-theme.ts`, tokens only (docs/DESIGN.md).

**Status.** `SuggestionsStatus` in the editor toolbar shows nothing while suggestions
work, start, or are off; otherwise a mark and a few words with a popover (not
installed, with a link to Settings; stopped, with the message and "Try again") or
"Restarting suggestions". In Settings the switch is a row of General, and ty is a row
of Environment (`EnvironmentPanel`): its status, its version, and Install with the
same streamed log as a framework install (`useEditorInstall`, `InstallLog`).

**Fixture backend.** `lib/api/fixture/editor.ts` is a small language server in
TypeScript (a few `torch` members: completion with documentation, hover, signature
help, one diagnostic and one hint) and a docs helper, so the fixture preview and the
tests run the real client. A `# learnai: editor_restarting`, `editor_failed`, or
`editor_not_installed` comment in the open document plays that session state, once per
session; `FixtureOptions.editorInstalled: false` starts without the server.

### 5.2 Accomplishments in the front end

The screen over section 4's `list_skills` and `skills_earned_by`. Its look is specified
in docs/DESIGN.md ("The Accomplishments screen").

**Data.** `Backend.listSkills()` and `Backend.skillsEarnedBy(submissionId)` exist on
all three backends. `useSkills()` (`lib/api/queries.ts`) is the query;
`invalidateProgress` invalidates it after every submit. `useSkillStates()`
(`hooks/use-skills.ts`) joins the skills with `list_problems` into one `SkillState` per
skill: its problems, how many are solved, whether it is earned (`earnedAt !== null`, as
core decided it), and the required skills it still waits on once its problems are all
solved.

**Layout** (`lib/skills.ts`, pure and unit-tested). `skillStates`, `skillProgress` (the
line under a tile), and the tree's geometry: `rowTop` and `canvasHeight` place the
tiles from each skill's `row` and `x` on a canvas 1000 px wide, and `trails` returns
the SVG paths from each skill to the skills below that build on it. A trail runs down,
turns only in the band between two rows, passes a row at the `x` its skill's `lanes`
give for that row, and arrives at a tile beside the other arrivals (`arrivalPorts`).
Within a band, the trails that turn are stacked in the order with the fewest crossings.

**Screen and components.** `routes/accomplishments.tsx` is the route `/accomplishments`,
the third destination in the top bar and an entry in the command palette. Its search
parameter `skill=<id>` opens that skill's detail, so `routes.accomplishments(id)` links
to one. Under `components/accomplishments/`: `SkillTree` (tiles and trails),
`SkillGraphic` (the graphic, gray until earned), `SkillDetail` (the dialog), `SkillEarned`
(the popup for a skill just earned), and `Confetti`. `lib/skill-art.ts` maps an `art`
slug to `src/assets/skills/<slug>.webp`; a slug with no file shows a block of the skill's
color.

**The earned popup.** `useEarnedSkills(run.state)` (`hooks/use-earned-skills.ts`), called
by the problem workspace, decides when `SkillEarned` shows. When a run ends as an
accepted submit that is not a review attempt and has a `submissionId`
(`earningSubmission` in `lib/earned-skills.ts`), the hook calls `skills_earned_by` once
for that submission and queues the result. The popup shows the first skill; closing it
shows the next, in the order returned; "View accomplishments" goes to that skill on the
Accomplishments screen and drops the rest. A failed call shows nothing. The queue lives
in the workspace's state, so leaving the problem ends it, and reopening the problem
starts with no run and therefore no popup.

**Fixture backend.** `lib/api/fixture/skills.ts` has seven skills over the fixture
problems, placed so that the seeded progress shows every state. One accepted submit of
`rotary-embeddings` earns two of them. A `# learnai: accepted` comment in the solution
makes a fixture run pass.

### 5.3 Chain lessons in the front end

The client side of section 4.5. Pure logic is in `src/lib/chain.ts` and unit-tested.

**Data.** `Backend.adoptPiece(id, framework)` exists on all three backends;
`useAdoptPiece` (`lib/api/queries.ts`) puts the returned file into the solution query
and invalidates progress. `Backend.runScratch` takes an optional `problemId`.
`SolutionEditor.seed` (`use-solution-editor.ts`) is the `seed` of the file in the
editor. `isDone(status)` (`lib/api/types.ts`) is true for `solved` and `adopted`: what
to do next (`lib/continue.ts`, `nextCore`, `nextInArea`, `nextUnsolved`) and which
prerequisites are still open (`lib/prerequisites.ts`) use it, while every count of
solved problems still counts `solved` only.

**The workspace** (`routes/problem.tsx`).

- The header (`ProblemHeader`) shows "Lesson 2 of 16" beside the module name in place
  of "Core 2 of 3", and `StatusMark` has a fourth shape, a ring with a check, for
  `adopted`. Lists and the module page show it through the same component, and the
  library's status filter has an "Adopted" entry.
- `SeedNote` (`components/workbench/seed-note.tsx`) is one line under the editor
  toolbar, from `seedSummary(seed, chain)`: "Started from your solution to Lesson 1."
  or "Lesson 1 is not solved yet, so this file starts from the course's version of the
  library up to there.", with the previous lesson as a link. A seed that failed is a
  warning strip with the reason. In a review the line says that the file is the
  accepted one with this lesson's part blanked.
- The reset confirmation of a lesson that has a previous one says what the file will
  be started from again (`EditorPane.resetDescription`).
- The editor opens on the lesson's first stub: `firstStub(code, names)` finds the first
  function among the lesson's `pieces` and `extends` whose body is
  `raise NotImplementedError`, and `CodeEditor`'s `openAt` puts the cursor there and
  that function's `def` at the top of the view. It applies only when the editor is
  created on a file that is still its start.
- The editorial ends with `AdoptPiece` (`components/problem/adopt-piece.tsx`): one
  button, a confirmation that names the lesson's `pieces` and `extends` and says that
  the rest of the file stays, and afterward a line with the names that `replaced` and
  `inserted` returned. Pending edits are saved before the call. It is hidden during a
  review with the rest of the editorial.
- `CaseList` sets the cases that have `info.regression` under their own heading,
  "Earlier lessons", after the lesson's own cases, with a count of passed rows. A row
  is named by the earlier lesson's title (the `lessonTitle` lookup the workspace passes
  down; without it, the name the judge gave the row). A row that did not pass opens to the name of
  the case it stopped at (`regression.failedCase.name`), that case's message without
  the name the judge puts in front of it (`regressionRow`), its detail and output, and
  a link to the lesson. The live results and a stored submission share the component.

**Fixture backend.** `lib/api/fixture/chain.ts` adds the module `counting`, in no area:
the chain `tally` with four lessons. Count is solved with the learner's own code; Total
is untouched and starts from that file; Mean was started from the course's version and
its file breaks `total`, so a submit fails the row "Total"; Spread is adopted. The
fixture's seed, adopt, and blank stand in for the `learnai chain` commands and know only
this one class.

## 6. Milestones

1. Vertical slice: judge, CLI, app, local runs, 12 problems covering all seven judges.
2. Core tracks to about 80 problems; a core list in each module.
3. MLX GPU track; real-model assets (current open models up to 4B parameters,
   safetensors; 8-bit at the 4B size).
4. SSH target; CUDA track (unit-tested only until an NVIDIA GPU is available).
5. Capstones; spaced re-solve; remaining catalog (about 210 problems).
