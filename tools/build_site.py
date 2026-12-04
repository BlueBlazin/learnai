#!/usr/bin/env python3
"""Generate the static website under site/ from catalog TOML files.

Produces plain HTML/CSS/JS with no build step (for GitHub Pages):
- site/index.html
- site/modules/<track-id>/index.html  (one page per module)

Run:
    python3 tools/build_site.py
    python3 tools/build_site.py --check
"""

from __future__ import annotations

import argparse
import html
import re
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"
CODE_SPAN = re.compile(r"`([^`]+)`")


def render_inline_code(text: str) -> str:
    """Render Markdown backtick code spans as <code>...</code>, escaping all text."""
    parts: list[str] = []
    cursor = 0
    for match in CODE_SPAN.finditer(text):
        start, end = match.span()
        if start > cursor:
            parts.append(html.escape(text[cursor:start]))
        parts.append(f"<code>{html.escape(match.group(1))}</code>")
        cursor = end
    if cursor < len(text):
        parts.append(html.escape(text[cursor:]))
    return "".join(parts)


@dataclass(frozen=True)
class ProblemInfo:
    id: str
    title: str
    order: int
    difficulty: str
    level: int


@dataclass(frozen=True)
class ModuleInfo:
    id: str
    area_id: str
    area_title: str
    title: str
    description: str
    scene: str
    color: str
    problems: tuple[ProblemInfo, ...]


@dataclass(frozen=True)
class AreaInfo:
    id: str
    title: str
    description: str
    order: int
    modules: tuple[ModuleInfo, ...]


def load_catalog() -> tuple[str, list[AreaInfo]]:
    pyproject = tomllib.loads((ROOT / "python" / "pyproject.toml").read_text(encoding="utf-8"))
    version = pyproject["project"]["version"]

    raw_areas = []
    for path in sorted((ROOT / "areas").glob("*.toml")):
        d = tomllib.loads(path.read_text(encoding="utf-8"))
        raw_areas.append((int(d.get("order", 0)), path.name, d))
    raw_areas.sort(key=lambda item: (item[0], item[1]))

    areas: list[AreaInfo] = []
    for order, _, area_data in raw_areas:
        area_id = area_data["id"]
        area_title = area_data["title"]
        area_desc = area_data["description"]
        modules: list[ModuleInfo] = []

        for mod_id in area_data["modules"]:
            track_dir = ROOT / "problems" / mod_id
            track = tomllib.loads((track_dir / "track.toml").read_text(encoding="utf-8"))

            probs: list[ProblemInfo] = []
            for p_toml in sorted(track_dir.glob("*/problem.toml")):
                pd = tomllib.loads(p_toml.read_text(encoding="utf-8"))
                probs.append(
                    ProblemInfo(
                        id=pd["id"],
                        title=pd["title"],
                        order=int(pd.get("order", 0)),
                        difficulty=pd["difficulty"],
                        level=int(pd.get("level", 3)),
                    )
                )
            probs.sort(key=lambda p: (p.order, p.id))

            modules.append(
                ModuleInfo(
                    id=mod_id,
                    area_id=area_id,
                    area_title=area_title,
                    title=track["title"],
                    description=track["description"],
                    scene=track["scene"],
                    color=track["color"],
                    problems=tuple(probs),
                )
            )

        areas.append(
            AreaInfo(
                id=area_id,
                title=area_title,
                description=area_desc,
                order=order,
                modules=tuple(modules),
            )
        )

    return version, areas


def render_install_box(show_platforms: bool = False) -> str:
    platforms = (
        '\n          <p class="platforms">'
        "macOS on Apple silicon · Linux x86_64 and arm64 · Windows x64"
        "</p>"
        if show_platforms
        else ""
    )
    return f"""        <div class="install" data-install>
          <div class="tabs" role="tablist" aria-label="Operating system">
            <button type="button" role="tab" aria-selected="true" data-os="unix">
              macOS and Linux
            </button>
            <button type="button" role="tab" aria-selected="false" tabindex="-1" data-os="win">
              Windows
            </button>
          </div>
          <div class="cmd">
            <code data-prompt="$">curl -fsSL https://raw.githubusercontent.com/BlueBlazin/learnai/master/install.sh | sh</code
            ><button type="button" class="copy">Copy</button>
          </div>{platforms}
        </div>"""


def render_header(prefix: str) -> str:
    home = prefix if prefix else "./"
    return f"""    <a class="skip-link" href="#content">Skip to main content</a>
    <header class="top">
      <div class="wrap">
        <a class="brand" href="{home}"
          ><img src="{prefix}assets/icon.png" width="30" height="30" alt="" /><span
            >Learn AI</span
          ></a
        >
        <nav aria-label="Primary">
          <a href="{prefix}#catalog">Catalog</a>
          <a href="{prefix}#problems">Problems</a>
          <a href="{prefix}#progress">Progress</a>
          <a href="{prefix}#install">Install</a>
          <a class="keep" href="https://github.com/BlueBlazin/learnai">GitHub</a>
        </nav>
      </div>
    </header>"""


def render_footer(version: str) -> str:
    return f"""    <footer>
      <div class="wrap">
        <span>Learn AI {html.escape(version)}</span>
        <nav aria-label="Footer">
          <a href="https://github.com/BlueBlazin/learnai">GitHub</a>
          <a
            href="https://github.com/BlueBlazin/learnai/blob/master/docs/CURRICULUM.md"
            >Curriculum</a
          >
          <a href="https://github.com/BlueBlazin/learnai/releases">Releases</a>
        </nav>
      </div>
    </footer>"""


def render_index(version: str, areas: list[AreaInfo]) -> str:
    all_modules = [m for a in areas for m in a.modules]
    all_problems = [p for m in all_modules for p in m.problems]
    easy_n = sum(1 for p in all_problems if p.difficulty == "easy")
    med_n = sum(1 for p in all_problems if p.difficulty == "medium")
    hard_n = sum(1 for p in all_problems if p.difficulty == "hard")

    area_blocks: list[str] = []
    for area in areas:
        area_prob_n = sum(len(m.problems) for m in area.modules)
        cards: list[str] = []
        for mod in area.modules:
            count_word = "problem" if len(mod.problems) == 1 else "problems"
            cards.append(
                f"""            <a class="track" href="modules/{html.escape(mod.id)}/">
              <img
                src="assets/scenes/{html.escape(mod.scene)}.webp"
                width="1584"
                height="672"
                loading="lazy"
                alt=""
              />
              <div class="name">
                <i style="background:{html.escape(mod.color)}" aria-hidden="true"></i
                >{html.escape(mod.title)}
              </div>
              <div class="n">{len(mod.problems)} {count_word}</div>
            </a>"""
            )
        area_blocks.append(
            f"""        <div class="area" id="area-{html.escape(area.id)}">
          <div class="area-head">
            <h3>{html.escape(area.title)}</h3>
            <span>{len(area.modules)} modules, {area_prob_n} problems</span>
            <p>{html.escape(area.description)}</p>
          </div>
          <div class="tracks">
{chr(10).join(cards)}
          </div>
        </div>"""
        )

    return f"""<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>Learn AI</title>
    <meta
      name="description"
      content="Learn how to implement frontier AI architectures and systems from the ground up."
    />
    <link rel="icon" href="assets/icon.png" />
    <link rel="stylesheet" href="styles.css" />
  </head>
  <body>
{render_header("")}

    <main id="content" class="wrap">
      <div class="hero">
        <img
          class="icon"
          src="assets/icon.png"
          width="320"
          height="320"
          alt="Learn AI app icon"
        />
        <h1>Learn AI</h1>
        <p class="tagline">
          Learn how to implement frontier AI architectures and systems from the
          ground up.
        </p>

{render_install_box(show_platforms=True)}
      </div>

      <div class="library">
        <img
          src="assets/library.webp"
          width="2880"
          height="5304"
          alt="The Library: every problem by module, with difficulty, judges, and frameworks"
        />
      </div>

      <section id="catalog">
        <div class="kicker">Catalog</div>
        <h2>{len(all_problems)} problems in {len(all_modules)} modules</h2>
        <div class="counts">
          <span><b>{easy_n}</b> easy</span><span><b>{med_n}</b> medium</span
          ><span><b>{hard_n}</b> hard</span>
          <span>PyTorch, JAX, MLX, or pure Python</span>
        </div>

{chr(10).join(area_blocks)}
      </section>

      <section id="problems">
        <div class="kicker">Problems</div>
        <h2>Statement, editor, judge</h2>

        <div class="feature">
          <div>
            <h3>Solve Problems</h3>
            <p>
              Read the problem statement, write the solution in the built-in
              IDE, run the solution locally (or on your own provided cloud
              GPUs), and master the concept.
            </p>
          </div>
          <div class="shot">
            <img
              src="assets/problem.webp"
              width="2560"
              height="1600"
              loading="lazy"
              alt="Numerically Stable Softmax, accepted: all five cases passed"
            />
          </div>
        </div>

        <div class="feature">
          <div>
            <h3>Work is counted</h3>
            <p>
              The kit's model counts the tokens it is given. This decode loop
              returns the right text and still fails: it feeds the cache 41
              tokens where 36 are allowed.
            </p>
          </div>
          <div class="shot">
            <img
              src="assets/problem-cost.webp"
              width="2560"
              height="1600"
              loading="lazy"
              alt="Greedy Decoding with a KV Cache, wrong answer: 41 model tokens against a limit of 36"
            />
          </div>
        </div>

        <div class="feature">
          <div>
            <h3>Build from scratch</h3>
            <p>
              Chain lessons build one real library file lesson by lesson,
              carrying your accepted code forward with regression tests and
              interactive figures. Here, stepping through a PyTorch-style ready
              queue in your own autodiff engine.
            </p>
          </div>
          <div class="shot">
            <img
              src="assets/from-scratch.webp"
              width="2560"
              height="1600"
              loading="lazy"
              alt="Dependency Counts and the Ready Queue: interactive backward-pass figure alongside the chain-seeded Python editor"
            />
          </div>
        </div>

        <div class="feature">
          <div>
            <h3>Figures</h3>
            <p>
              Statements are illustrated where a drawing says it faster. Here,
              the state a hybrid decoder keeps per layer after four tokens.
            </p>
          </div>
          <div class="shot">
            <img
              src="assets/hybrid.webp"
              width="2560"
              height="1600"
              loading="lazy"
              alt="A hybrid decoder of linear-attention and attention layers, with a figure of each layer's state"
            />
          </div>
        </div>

        <div class="feature">
          <div>
            <h3>GPU code</h3>
            <p>
              MLX problems run on the Apple GPU, cross-platform WebGPU lessons
              write WGSL compute shaders for tiled GEMM, FlashAttention, and
              your own ML compiler on any local GPU, and CUDA and Triton kernels
              check their logic on the CPU and run the rest on a remote NVIDIA
              machine you add.
            </p>
          </div>
          <div class="shot">
            <img
              src="assets/triton.webp"
              width="2816"
              height="1760"
              loading="lazy"
              alt="A Triton Kernel for RMSNorm, with the notice that it needs an NVIDIA GPU"
            />
          </div>
        </div>
      </section>

      <section id="progress">
        <div class="kicker">Progress</div>
        <h2>Streaks, reviews, skills</h2>
        <div class="pair">
          <figure>
            <div class="shot">
              <img
                src="assets/home.webp"
                width="2816"
                height="1856"
                loading="lazy"
                alt="Home: the problem to continue, the streak, the weekly goal, and reviews due"
              />
            </div>
          </figure>
          <figure>
            <div class="shot">
              <img
                src="assets/accomplishments.webp"
                width="2816"
                height="2200"
                loading="lazy"
                alt="Accomplishments: a tree of skills, two of them earned"
              />
            </div>
          </figure>
        </div>
      </section>

      <section id="install">
        <div class="kicker">Install</div>
{render_install_box(show_platforms=False)}
        <dl class="install-grid">
          <div>
            <dt>Installs</dt>
            <dd>
              The desktop app, problems, Python 3.15, PyTorch, JAX, WebGPU
              (wgpu), and MLX on Apple silicon.
            </dd>
          </div>
          <div>
            <dt>Size</dt>
            <dd>3 GB on macOS, 2 GB on Windows, 6 GB on Linux</dd>
          </div>
          <div>
            <dt>Location</dt>
            <dd>Everything in <code>~/.learnai</code></dd>
          </div>
          <div>
            <dt>Leaves alone</dt>
            <dd>
              No <code>sudo</code>. <code>PATH</code>, shell profile, registry,
              and your own Python are untouched
            </dd>
          </div>
          <div>
            <dt>Update</dt>
            <dd>Run the command again. Solutions and progress are kept</dd>
          </div>
          <div>
            <dt>Uninstall</dt>
            <dd><code>sh ~/.learnai/uninstall.sh</code></dd>
          </div>
        </dl>
      </section>
    </main>

{render_footer(version)}

    <script src="site.js" defer></script>
  </body>
</html>
"""


def render_difficulty(difficulty: str, level: int) -> str:
    label = difficulty.capitalize()
    bars = "".join('<i class="on"></i>' if i < level else "<i></i>" for i in range(3))
    return (
        f'<span class="difficulty" data-difficulty="{html.escape(difficulty)}" '
        f'title="{label}, level {level} of 3">'
        f'<span class="difficulty-bars" aria-hidden="true">{bars}</span>'
        f"<span>{label}</span>"
        f'<span class="visually-hidden">, level {level} of 3</span>'
        f"</span>"
    )


def render_module_page(version: str, mod: ModuleInfo) -> str:
    total = len(mod.problems)
    rows = [
        f"""          <li>
            <span class="problem-num" aria-hidden="true">{idx:02d}</span>
            <span class="problem-name">{render_inline_code(prob.title)}</span>
            {render_difficulty(prob.difficulty, prob.level)}
          </li>"""
        for idx, prob in enumerate(mod.problems, start=1)
    ]

    return f"""<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>{html.escape(mod.title)} | Learn AI</title>
    <meta name="description" content="{html.escape(mod.description)}" />
    <link rel="icon" href="../../assets/icon.png" />
    <link rel="stylesheet" href="../../styles.css" />
  </head>
  <body>
{render_header("../../")}

    <main id="content" class="wrap">
      <nav class="breadcrumb" aria-label="Breadcrumbs">
        <ol>
          <li><a href="../../">Learn AI</a></li>
          <li><a href="../../#area-{html.escape(mod.area_id)}">{html.escape(mod.area_title)}</a></li>
          <li><a href="./" aria-current="page">{html.escape(mod.title)}</a></li>
        </ol>
      </nav>

      <img
        class="module-banner"
        src="../../assets/scenes/{html.escape(mod.scene)}.webp"
        width="1584"
        height="672"
        alt=""
      />

      <div class="module-head">
        <div class="module-title">
          <i style="background:{html.escape(mod.color)}" aria-hidden="true"></i>
          <h1>{html.escape(mod.title)}</h1>
        </div>
        <p class="module-desc">{render_inline_code(mod.description)}</p>
      </div>

      <section class="module-problems">
        <h2>Problems<span>{total}</span></h2>
        <ol class="problem-list" role="list">
{chr(10).join(rows)}
        </ol>
      </section>
    </main>

{render_footer(version)}
  </body>
</html>
"""


def build(check_only: bool = False) -> int:
    version, areas = load_catalog()
    all_modules = [m for a in areas for m in a.modules]

    outputs: dict[Path, str] = {
        SITE / "index.html": render_index(version, areas),
    }
    for mod in all_modules:
        outputs[SITE / "modules" / mod.id / "index.html"] = render_module_page(version, mod)

    stale: list[Path] = []
    for path, content in outputs.items():
        if check_only:
            if not path.is_file() or path.read_text(encoding="utf-8") != content:
                stale.append(path)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")

    modules_dir = SITE / "modules"
    valid_ids = {m.id for m in all_modules}
    if modules_dir.is_dir():
        for child in sorted(modules_dir.iterdir()):
            if child.is_dir() and child.name not in valid_ids:
                if check_only:
                    stale.append(child)
                else:
                    for sub in child.rglob("*"):
                        if sub.is_file():
                            sub.unlink()
                    child.rmdir()

    if check_only:
        if stale:
            print(f"{len(stale)} site file(s) out of date; run `python3 tools/build_site.py`:")
            for p in stale:
                print(f"  {p.relative_to(ROOT)}")
            return 1
        print(f"site OK: {len(outputs)} HTML files up to date")
        return 0

    print(f"Built {len(outputs)} HTML files ({len(all_modules)} module pages + index.html)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Learn AI static website.")
    parser.add_argument("--check", action="store_true", help="Fail if generated files are stale.")
    args = parser.parse_args()
    return build(check_only=args.check)


if __name__ == "__main__":
    sys.exit(main())
