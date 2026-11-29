import { describe, expect, it } from "vitest";
import type { AssetEvent, RunEvent, RunMode, TargetCheckEvent } from "../types";
import { FixtureBackend } from "./backend";
import { buildCatalog, renderTemplate } from "./catalog";
import { buildPlan, resolveScenario, simulateRun } from "./runs";

const instant = { sleep: () => Promise.resolve(), isCanceled: () => false };

async function collect(events: AsyncGenerator<RunEvent>): Promise<RunEvent[]> {
  const out: RunEvent[] = [];
  for await (const event of events) out.push(event);
  return out;
}

function runToEnd(backend: FixtureBackend, problemId: string, mode: RunMode): Promise<RunEvent[]> {
  return new Promise((resolve, reject) => {
    const events: RunEvent[] = [];
    backend
      .startRun(
        {
          problemId,
          framework: problemId === "continuous-batching" ? "python" : "torch",
          mode,
          target: "local",
        },
        (event) => {
          events.push(event);
          if (event.type === "end") resolve(events);
        },
      )
      .catch(reject);
  });
}

const catalog = buildCatalog();
const byId = (id: string) => {
  const problem = catalog.problems.find((p) => p.meta.id === id);
  if (!problem) throw new Error(id);
  return problem;
};

describe("fixture catalog", () => {
  it("is large and internally consistent", () => {
    expect(catalog.tracks.length).toBeGreaterThanOrEqual(3);
    expect(catalog.problems.length).toBeGreaterThanOrEqual(180);
    const ids = new Set(catalog.problems.map((p) => p.meta.id));
    expect(ids.size).toBe(catalog.problems.length);
    for (const problem of catalog.problems) {
      expect(catalog.tracks.some((t) => t.id === problem.meta.track)).toBe(true);
      expect(problem.meta.frameworks.length).toBeGreaterThan(0);
      expect(problem.cases.some((c) => c.public)).toBe(true);
      for (const prerequisite of problem.meta.prerequisites) expect(ids.has(prerequisite)).toBe(true);
    }
  });

  it("has at least twelve authored statements with math, code, and tables", () => {
    const authored = catalog.problems.filter((p) => p.statement.includes("|---"));
    expect(authored.length).toBeGreaterThanOrEqual(12);
    for (const problem of authored) {
      expect(problem.statement).toMatch(/\$[^$]+\$/);
      expect(problem.statement).toContain("```python");
      expect(problem.hints.length).toBeGreaterThanOrEqual(2);
    }
  });

  it("covers all seven judges", () => {
    const judges = new Set(catalog.problems.flatMap((p) => p.meta.judges));
    expect([...judges].sort()).toEqual([
      "cost",
      "numeric",
      "property",
      "service",
      "simclock",
      "speed",
      "statistical",
    ]);
  });

  it("renders code templates per framework", () => {
    const template = "{{import}}\n\ndef f(x: {{T}}) -> {{T}}:\n    return torch.exp(x)\n";
    expect(renderTemplate(template, "torch")).toBe(
      "import torch\n\ndef f(x: torch.Tensor) -> torch.Tensor:\n    return torch.exp(x)\n",
    );
    expect(renderTemplate(template, "mlx")).toContain("return mx.exp(x)");
    expect(renderTemplate(template, "python")).toBe(
      "def f(x: list[float]) -> list[float]:\n    return torch.exp(x)\n",
    );
  });
});

describe("simulated run stream", () => {
  it("is well formed for every scenario: one start at most, ordered cases, exactly one end, last", async () => {
    for (const scenario of [
      "accepted",
      "wrong_answer",
      "cost_exceeded",
      "too_slow",
      "runtime_error",
      "time_limit",
      "import_error",
      "harness_error",
    ]) {
      const plan = buildPlan(byId("kv-cache-decode"), "torch", "submit", `# learnai: ${scenario}\n`);
      const events = await collect(simulateRun(plan, instant));
      const types = events.map((e) => e.type);
      expect(types.filter((t) => t === "end")).toHaveLength(1);
      expect(types.at(-1)).toBe("end");
      expect(types.filter((t) => t === "start").length).toBeLessThanOrEqual(1);
      expect(types[0]).toBe("preparing");
      const started = new Set<string>();
      for (const event of events) {
        if (event.type === "caseStart") started.add(event.id);
        if (event.type === "caseEnd" && event.result.status !== "skipped") {
          expect(started.has(event.result.id)).toBe(true);
        }
      }
    }
  });

  it("produces each verdict with the detail the UI needs", async () => {
    const end = async (id: string, code: string, mode: RunMode = "submit") => {
      const events = await collect(simulateRun(buildPlan(byId(id), "torch", mode, code), instant));
      const last = events.at(-1);
      if (last?.type !== "end") throw new Error("no end");
      const results = events.flatMap((e) => (e.type === "caseEnd" ? [e.result] : []));
      return { last, results, events };
    };

    const accepted = await end("stable-softmax", "ok");
    expect(accepted.last).toMatchObject({ verdict: "accepted", passed: 5, total: 5 });

    const wrong = await end("top-p-sampling", "ok", "run");
    expect(wrong.last.verdict).toBe("wrong_answer");
    const failed = wrong.results.find((r) => r.status === "fail");
    expect(failed?.detail).toContain("expected");
    expect(failed?.stdout).toContain("nucleus sizes");

    const starter = await end("scaled-dot-product-attention", "raise NotImplementedError");
    expect(starter.last.verdict).toBe("runtime_error");
    expect(starter.results[0]?.detail).toContain("Traceback");

    const slow = await end("continuous-batching", "ok");
    expect(slow.last.verdict).toBe("time_limit");
    expect(slow.results.some((r) => r.status === "timeout")).toBe(true);
    expect(slow.results.at(-1)?.status).toBe("skipped");

    const cost = await end("kv-cache-decode", "ok");
    expect(cost.last.verdict).toBe("wrong_answer");
    expect(cost.results.flatMap((r) => r.metrics).find((m) => m.name === "model_tokens")).toMatchObject({
      value: 41,
      limit: 36,
    });

    const hiddenOnly = await end("rotary-embeddings", "ok", "run");
    expect(hiddenOnly.last.verdict).toBe("accepted");
    const hiddenFail = await end("rotary-embeddings", "ok", "submit");
    expect(hiddenFail.last.verdict).toBe("wrong_answer");

    const harness = await end("stable-softmax", "# learnai: harness_error");
    expect(harness.last).toMatchObject({ verdict: "harness_error", total: 0 });
    expect(harness.events.some((e) => e.type === "start")).toBe(false);
    expect(harness.events.some((e) => e.type === "log" && e.stream === "stderr")).toBe(true);
  });

  it("ends with `canceled` when canceled mid-run", async () => {
    let seen = 0;
    const plan = buildPlan(byId("stable-softmax"), "torch", "submit", "ok");
    const events = await collect(
      simulateRun(plan, { sleep: () => Promise.resolve(), isCanceled: () => ++seen > 3 }),
    );
    const last = events.at(-1);
    expect(last).toMatchObject({ type: "end", verdict: "canceled" });
    expect(events.filter((e) => e.type === "caseEnd").length).toBeLessThan(plan.cases.length);
  });

  it("resolves scenarios from markers, starter code, then the problem default", () => {
    const problem = byId("top-p-sampling");
    expect(resolveScenario(problem, "x = 1  # learnai: time_limit")).toBe("time_limit");
    expect(resolveScenario(problem, "raise NotImplementedError")).toBe("runtime_error");
    expect(resolveScenario(problem, "return 1")).toBe("wrong_answer");
    expect(resolveScenario(problem, "# learnai: nonsense")).toBe("wrong_answer");
  });
});

describe("FixtureBackend", () => {
  it("serves the starter until a solution is written, and marks the problem attempted", async () => {
    const backend = new FixtureBackend({ speed: 0 });
    const id = "scaled-dot-product-attention";
    const starter = await backend.readSolution(id, "torch");
    expect(starter.isStarter).toBe(true);
    expect(starter.path).toMatch(/workspace\/scaled-dot-product-attention\/torch\.py$/);
    expect((await backend.getProblem(id)).status).toBe("todo");

    await backend.writeSolution(id, "torch", "def attention(): ...\n");
    expect((await backend.readSolution(id, "torch")).isStarter).toBe(false);
    expect((await backend.getProblem(id)).status).toBe("attempted");

    const reset = await backend.resetSolution(id, "torch");
    expect(reset).toEqual(starter);
    await expect(backend.readSolution(id, "python")).rejects.toThrow(/does not support/);
  });

  it("stores submits, not runs, and an accepted submit solves the problem and unlocks the editorial", async () => {
    const backend = new FixtureBackend({ speed: 0 });
    const id = "int8-affine-quant";
    const before = (await backend.listSubmissions(id)).length;
    expect((await backend.getProblem(id)).editorial).toBeNull();
    await expect(backend.getReference(id, "torch")).rejects.toThrow();

    await backend.writeSolution(id, "torch", "def quantize(x): return x\n");
    const run = await runToEnd(backend, id, "run");
    expect(run.at(-1)).toMatchObject({ type: "end", verdict: "accepted", submissionId: null });
    expect(await backend.listSubmissions(id)).toHaveLength(before);

    const submit = await runToEnd(backend, id, "submit");
    const end = submit.at(-1);
    if (end?.type !== "end" || end.submissionId === null) throw new Error("expected a stored submission");
    const list = await backend.listSubmissions(id);
    expect(list).toHaveLength(before + 1);
    expect(list[0]?.id).toBe(end.submissionId);
    const stored = await backend.getSubmission(end.submissionId);
    expect(stored.code).toContain("def quantize");
    expect(stored.cases).toHaveLength(end.total);
    // Stored cases carry the names announced at the start of the run.
    const start = submit.find((e) => e.type === "start");
    if (start?.type !== "start") throw new Error("expected a start event");
    expect(stored.cases.map((c) => [c.id, c.name, c.public])).toEqual(
      start.cases.map((c) => [c.id, c.name, c.public]),
    );

    const detail = await backend.getProblem(id);
    expect(detail).toMatchObject({ status: "solved", solvedFrameworks: ["torch"], editorialUnlocked: true });
    expect(detail.editorial).not.toBeNull();
    expect(await backend.getReference(id, "torch")).toContain("def quantize");
  });

  it("reveals the editorial on request without solving", async () => {
    const backend = new FixtureBackend({ speed: 0 });
    const detail = await backend.unlockEditorial("sse-token-stream");
    expect(detail.editorialUnlocked).toBe(true);
    expect(detail.status).toBe("todo");
  });

  it("keeps tracks, stats, and submissions consistent", async () => {
    const backend = new FixtureBackend({ speed: 0 });
    const [tracks, problems, stats, submissions] = await Promise.all([
      backend.listTracks(),
      backend.listProblems(),
      backend.getStats(),
      backend.listSubmissions(),
    ]);
    expect(tracks.reduce((n, t) => n + t.problemCount, 0)).toBe(problems.length);
    expect(tracks.reduce((n, t) => n + t.solvedCount, 0)).toBe(stats.solved);
    expect(stats.total).toBe(problems.length);
    const perDifficulty = Object.values(stats.byDifficulty);
    expect(perDifficulty.reduce((n, [solved]) => n + solved, 0)).toBe(stats.solved);
    expect(perDifficulty.reduce((n, [, total]) => n + total, 0)).toBe(stats.total);
    expect(stats.streakDays).toBeGreaterThanOrEqual(1);
    const times = submissions.map((s) => s.createdAt);
    expect(times).toEqual([...times].sort().reverse());
    for (const problem of problems.filter((p) => p.status === "solved")) {
      expect(submissions.some((s) => s.problemId === problem.id && s.verdict === "accepted")).toBe(true);
    }
  });

  it("serves tracks with a scene, a color, and a hard-coded core, and one area over all but the chain module", async () => {
    const backend = new FixtureBackend({ speed: 0 });
    const [tracks, areas, problems] = await Promise.all([
      backend.listTracks(),
      backend.listAreas(),
      backend.listProblems(),
    ]);
    expect(areas).toHaveLength(1);
    // The chain module is in no area yet and has no scene or color: a loose module.
    const loose = tracks.filter((track) => !areas[0]?.modules.includes(track.id));
    expect(loose.map((track) => [track.id, track.scene, track.color])).toEqual([
      ["counting", undefined, undefined],
    ]);
    const inArea = tracks.filter((track) => !loose.includes(track));
    expect(areas[0]?.modules).toEqual(inArea.map((track) => track.id));
    expect(inArea.map((track) => track.scene)).toEqual([
      "trailhead",
      "crossing",
      "forest",
      "meadow",
      "lake",
      "terraces",
      "canyon",
      "ridge",
      "tower",
      "village",
      "glacier",
      "trailblazer",
      "pass",
      "cape",
      "summit",
    ]);
    for (const track of inArea) expect(track.color).toMatch(/^#[0-9a-f]{6}$/);
    // Every core entry is a problem of its own track, listed once, and no prerequisite follows
    // the problem that needs it.
    const byId = new Map(problems.map((problem) => [problem.id, problem]));
    const all = tracks.flatMap((track) => track.core);
    expect(new Set(all).size).toBe(all.length);
    for (const track of tracks) {
      for (const id of track.core) expect(byId.get(id)?.track, id).toBe(track.id);
    }
    all.forEach((id, position) => {
      for (const prerequisite of byId.get(id)?.prerequisites ?? []) {
        const at = all.indexOf(prerequisite);
        if (at !== -1) expect(at, `${prerequisite} before ${id}`).toBeLessThan(position);
      }
    });
    expect(all).toHaveLength(75 + 4);
  });

  it("serves statement figures as data URLs and refuses anything else", async () => {
    const backend = new FixtureBackend({ speed: 0 });
    const statement = (await backend.getProblem("rotary-embeddings")).statement;
    expect(statement).toContain("](assets/pair-rotation.svg)");

    const url = await backend.getProblemAsset("rotary-embeddings", "pair-rotation.svg");
    expect(url.startsWith("data:image/svg+xml;base64,")).toBe(true);
    const svg = new TextDecoder().decode(
      Uint8Array.from(atob(url.slice(url.indexOf(",") + 1)), (char) => char.charCodeAt(0)),
    );
    expect(svg.startsWith("<svg")).toBe(true);
    expect(svg).toContain("θ");

    await expect(backend.getProblemAsset("rotary-embeddings", "../statement.md")).rejects.toThrow(
      "must stay inside",
    );
    await expect(backend.getProblemAsset("rotary-embeddings", "notes.txt")).rejects.toThrow(
      "only .svg and .png",
    );
    await expect(backend.getProblemAsset("rotary-embeddings", "missing.svg")).rejects.toThrow("missing file");
    await expect(backend.getProblemAsset("nope", "pair-rotation.svg")).rejects.toThrow("Unknown problem");
  });

  it("serves track primer figures as data URLs and refuses anything else", async () => {
    const backend = new FixtureBackend({ speed: 0 });
    const url = await backend.getTrackAsset("foundations", "overview.svg");
    expect(url.startsWith("data:image/svg+xml;base64,")).toBe(true);
    const svg = new TextDecoder().decode(
      Uint8Array.from(atob(url.slice(url.indexOf(",") + 1)), (char) => char.charCodeAt(0)),
    );
    expect(svg.startsWith("<svg")).toBe(true);

    await expect(backend.getTrackAsset("foundations", "../track.toml")).rejects.toThrow("must stay inside");
    await expect(backend.getTrackAsset("foundations", "notes.txt")).rejects.toThrow("only .svg and .png");
    await expect(backend.getTrackAsset("foundations", "missing.svg")).rejects.toThrow("missing file");
    await expect(backend.getTrackAsset("nope", "overview.svg")).rejects.toThrow("unknown track");
  });

  it("reports one framework as not installed and installs it with a streamed log", async () => {
    const backend = new FixtureBackend({ speed: 0 });
    const before = await backend.envStatus();
    expect(before.frameworks.filter((f) => !f.installed).map((f) => f.framework)).toEqual(["mlx"]);
    const events = await new Promise<string[]>((resolve) => {
      const seen: string[] = [];
      void backend.envInstall("mlx", (event) => {
        seen.push(event.type);
        if (event.type === "done") resolve(seen);
      });
    });
    expect(events.at(-1)).toBe("done");
    expect(events.filter((t) => t === "log").length).toBeGreaterThan(3);
    expect((await backend.envStatus()).frameworks.every((f) => f.installed)).toBe(true);
  });

  it("lists one model of each kind, with the problems that use it", async () => {
    const backend = new FixtureBackend({ speed: 0 });
    const listing = await backend.listAssets();
    expect(listing.modelsDir).toMatch(/\.learnai\/models$/);
    expect(listing.assets.map((asset) => [asset.name, asset.state])).toEqual([
      ["granite-4.0-1b", "incomplete"],
      ["granite-4.0-350m", "present"],
      ["granite-4.2-3b-mlx-8bit", "missing"],
    ]);
    const problems = await backend.listProblems();
    for (const asset of listing.assets) {
      expect(asset.path).toBe(`${listing.modelsDir}/${asset.name}`);
      expect(asset.problems.length).toBeGreaterThan(0);
      // The catalog and the listing agree about who declares what.
      expect(asset.problems).toEqual(
        problems
          .filter((problem) => problem.assets.includes(asset.name))
          .map((problem) => problem.id)
          .sort(),
      );
    }
    expect(listing.assets[0]?.reason).not.toBeNull();
    expect(listing.assets[2]?.bytesOnDisk).toBe(0);
  });

  it("skips the cases that need a missing model, stores the submit, and never counts it as solved", async () => {
    const backend = new FixtureBackend({ speed: 0 });
    const id = "mlx-8bit-linear";
    // History already holds a not-judged submit with its skipped cases.
    const seeded = (await backend.listSubmissions(id))[0];
    expect(seeded).toMatchObject({ verdict: "assets_missing", skipped: 3 });
    const stored = await backend.getSubmission(seeded?.id ?? -1);
    expect(stored.cases.filter((c) => c.status === "skipped").map((c) => c.skip)).toEqual(
      Array.from({ length: 3 }, () => ({ kind: "asset", asset: "granite-4.2-3b-mlx-8bit" })),
    );

    const solvedBefore = (await backend.getStats()).solved;
    const events = await new Promise<RunEvent[]>((resolve, reject) => {
      const seen: RunEvent[] = [];
      backend
        .startRun({ problemId: id, framework: "mlx", mode: "submit", target: "local" }, (event) => {
          seen.push(event);
          if (event.type === "end") resolve(seen);
        })
        .catch(reject);
    });
    const start = events.find((e) => e.type === "start");
    expect(start).toMatchObject({ requires: "mlx-gpu", requiresMet: true });
    const end = events.at(-1);
    if (end?.type !== "end") throw new Error("expected an end event");
    expect(end).toMatchObject({ verdict: "assets_missing", passed: 3, total: 6, skipped: 3 });
    expect(end.missingAssets).toEqual([
      {
        name: "granite-4.2-3b-mlx-8bit",
        repo: "lmstudio-community/granite-4.2-3b-MLX-8bit",
        sizeMb: 3900,
      },
    ]);
    expect(end.message).toContain("3 of 6 cases were skipped");
    // A skipped case reports `caseEnd` with no `caseStart`, and is not a failure.
    const skipped = events.flatMap((e) =>
      e.type === "caseEnd" && e.result.status === "skipped" ? [e.result] : [],
    );
    expect(skipped).toHaveLength(3);
    expect(skipped[0]?.message).toMatch(/^skipped: model asset/);
    const started = events.flatMap((e) => (e.type === "caseStart" ? [e.id] : []));
    expect(started).not.toContain(skipped[0]?.id);

    expect(end.submissionId).not.toBeNull();
    expect((await backend.getProblem(id)).status).toBe("attempted");
    expect((await backend.getStats()).solved).toBe(solvedBefore);
  });

  it("ends with hardware_missing where the fixture Mac has no NVIDIA GPU", async () => {
    const backend = new FixtureBackend({ speed: 0 });
    const id = "cuda-device-placement";
    expect((await backend.listSubmissions(id))[0]).toMatchObject({ verdict: "hardware_missing", skipped: 2 });

    const run = await runToEnd(backend, id, "run");
    const start = run.find((e) => e.type === "start");
    expect(start).toMatchObject({ requires: "cuda", requiresMet: false });
    // Every public case is a CPU case and passes, yet the run is not accepted.
    expect(run.at(-1)).toMatchObject({
      verdict: "hardware_missing",
      passed: 2,
      total: 2,
      skipped: 0,
      missingHardware: "cuda",
    });

    const submit = await runToEnd(backend, id, "submit");
    if (start?.type !== "start") throw new Error("expected a start event");
    const announced = submit.find((e) => e.type === "start");
    if (announced?.type !== "start") throw new Error("expected a start event");
    expect(announced.cases.filter((c) => c.requires === "cuda")).toHaveLength(2);
    expect(submit.at(-1)).toMatchObject({ verdict: "hardware_missing", passed: 3, total: 5, skipped: 2 });
    expect((await backend.getProblem(id)).status).toBe("attempted");
  });

  it("downloads a model with progress, after which the skipped cases run", async () => {
    const backend = new FixtureBackend({ speed: 0 });
    const name = "granite-4.2-3b-mlx-8bit";
    const fetch = (names: string[]) =>
      new Promise<AssetEvent[]>((resolve, reject) => {
        const seen: AssetEvent[] = [];
        backend
          .fetchAssets(names, (event) => {
            seen.push(event);
            if (event.type === "done") resolve(seen);
          })
          .catch(reject);
      });

    const events = await fetch([name]);
    expect(events[0]?.type).toBe("preparing");
    expect(events.at(-1)).toEqual({ type: "done", ok: true, canceled: false, message: null });
    expect(events.filter((e) => e.type === "done")).toHaveLength(1);
    const progress = events.flatMap((e) => (e.type === "progress" ? [e] : []));
    expect(progress.length).toBeGreaterThan(10);
    // Bytes only go up, and end at the total.
    for (let i = 1; i < progress.length; i++) {
      expect(progress[i]?.doneBytes).toBeGreaterThanOrEqual(progress[i - 1]?.doneBytes ?? 0);
    }
    expect(progress.at(-1)?.doneBytes).toBe(progress.at(-1)?.totalBytes);
    expect(events).toContainEqual({ type: "assetEnd", asset: name, ok: true, message: null });

    const asset = (await backend.listAssets()).assets.find((a) => a.name === name);
    expect(asset).toMatchObject({ state: "present", reason: null });
    expect(asset?.bytesOnDisk).toBeGreaterThan(3e9);

    // With the model on disk the same submit is judged on every case.
    const events2 = await new Promise<RunEvent[]>((resolve, reject) => {
      const seen: RunEvent[] = [];
      backend
        .startRun(
          { problemId: "mlx-8bit-linear", framework: "mlx", mode: "submit", target: "local" },
          (e) => {
            seen.push(e);
            if (e.type === "end") resolve(seen);
          },
        )
        .catch(reject);
    });
    expect(events2.at(-1)).toMatchObject({ verdict: "accepted", skipped: 0 });

    // Removing it brings the skips back; an undeclared name is refused.
    const after = await backend.removeAsset(name);
    expect(after.assets.find((a) => a.name === name)).toMatchObject({ state: "missing", bytesOnDisk: 0 });
    await expect(backend.removeAsset("../state.db")).rejects.toThrow("not a model asset");
    await expect(backend.fetchAssets([], () => {})).rejects.toThrow("at least one");
  });

  it("fails once with a one-line reason, then resumes from the bytes on disk", async () => {
    const backend = new FixtureBackend({ speed: 0 });
    const name = "granite-4.0-1b";
    const fetch = () =>
      new Promise<AssetEvent[]>((resolve, reject) => {
        const seen: AssetEvent[] = [];
        backend
          .fetchAssets([name], (event) => {
            seen.push(event);
            if (event.type === "done") resolve(seen);
          })
          .catch(reject);
      });

    const first = await fetch();
    const failure = first.find((e) => e.type === "assetEnd");
    if (failure?.type !== "assetEnd") throw new Error("expected an assetEnd event");
    expect(failure.ok).toBe(false);
    expect(failure.message).toContain("connection was reset");
    expect(failure.message).not.toContain("\n");
    expect(first.at(-1)).toMatchObject({ type: "done", ok: false, canceled: false });
    const partial = (await backend.listAssets()).assets.find((a) => a.name === name);
    expect(partial?.state).toBe("incomplete");

    const second = await fetch();
    expect(second.at(-1)).toMatchObject({ type: "done", ok: true });
    const resumed = second.find((e) => e.type === "progress");
    if (resumed?.type !== "progress") throw new Error("expected progress");
    expect(resumed.doneBytes).toBeGreaterThan(partial?.bytesOnDisk ?? 0);
    expect((await backend.listAssets()).assets.find((a) => a.name === name)?.state).toBe("present");
  });

  it("runs one fetch at a time, and a cancel keeps what was downloaded", async () => {
    const backend = new FixtureBackend({ speed: 0.01 });
    const name = "granite-4.2-3b-mlx-8bit";
    const events: AssetEvent[] = [];
    const done = new Promise<void>((resolve) => {
      void backend
        .fetchAssets([name], (event) => {
          events.push(event);
          if (event.type === "done") resolve();
        })
        .then(async (jobId) => {
          await expect(backend.fetchAssets(["granite-4.0-1b"], () => {})).rejects.toThrow("already running");
          await expect(backend.removeAsset(name)).rejects.toThrow("already running");
          await backend.cancelAssetFetch("not-a-job");
          await backend.cancelAssetFetch(jobId);
        });
    });
    await done;
    expect(events.at(-1)).toEqual({ type: "done", ok: false, canceled: true, message: null });
    expect(events.some((e) => e.type === "assetEnd")).toBe(false);
    const asset = (await backend.listAssets()).assets.find((a) => a.name === name);
    expect(asset?.state === "missing" || asset?.state === "incomplete").toBe(true);
    // The slot is free again.
    await expect(backend.fetchAssets([name], () => {})).resolves.toMatch(/^fixture-fetch-/);
  });
});

describe("FixtureBackend run targets", () => {
  const checkToEnd = (backend: FixtureBackend, name: string): Promise<TargetCheckEvent[]> =>
    new Promise((resolve, reject) => {
      const events: TargetCheckEvent[] = [];
      backend
        .checkTarget(name, (event) => {
          events.push(event);
          if (event.type === "done") resolve(events);
        })
        .catch(reject);
    });

  it("lists this computer first, a healthy GPU machine, and one failing at uv with a fix", async () => {
    const backend = new FixtureBackend({ speed: 0 });
    const targets = await backend.listTargets();
    expect(targets.map((target) => target.name)).toEqual(["local", "ssh:gpu-box", "ssh:studio"]);
    expect(targets[0]).toMatchObject({ kind: "local", host: null, remoteDir: null });
    expect(targets[1]?.lastCheck).toMatchObject({ ok: true, doctor: { hardware: ["cpu", "cuda"] } });
    expect(targets[1]?.lastCheck?.doctor?.gpuName).toContain("RTX 4090");
    const failing = targets[2]?.lastCheck;
    expect(failing?.ok).toBe(false);
    expect(failing?.steps.at(-1)).toMatchObject({ id: "uv", ok: false });
    expect(failing?.steps.at(-1)?.fix).toContain("astral.sh/uv/install.sh");
    expect(failing?.doctor).toBeNull();
  });

  it("adds a host from the configuration, checks it, and removes it", async () => {
    const backend = new FixtureBackend({ speed: 0 });
    const hosts = await backend.listSshHosts();
    expect(hosts.map((host) => host.alias)).toEqual(["gpu-box", "studio", "lab-a100"]);
    await expect(backend.addTarget("stranger")).rejects.toThrow("not a host in your SSH configuration");
    await expect(backend.addTarget("gpu-box")).rejects.toThrow("already a run target");

    const added = await backend.addTarget("lab-a100");
    expect(added.at(-1)).toMatchObject({ name: "ssh:lab-a100", remoteDir: "~/.learnai", lastCheck: null });

    const events = await checkToEnd(backend, "ssh:lab-a100");
    expect(events.filter((event) => event.type === "step")).toHaveLength(5);
    const done = events.at(-1);
    expect(done).toMatchObject({ type: "done", check: { ok: true } });
    expect((await backend.listTargets()).at(-1)?.lastCheck?.doctor?.gpuName).toContain("A100");

    await expect(backend.removeTarget("local")).rejects.toThrow("cannot be removed");
    await expect(backend.removeTarget("ssh:stranger")).rejects.toThrow("unknown target");
    expect((await backend.removeTarget("ssh:lab-a100")).map((target) => target.name)).toEqual([
      "local",
      "ssh:gpu-box",
      "ssh:studio",
    ]);
  });

  it("streams a check that stops at its failing step", async () => {
    const backend = new FixtureBackend({ speed: 0 });
    const events = await checkToEnd(backend, "ssh:studio");
    expect(events.map((event) => event.type)).toEqual(["step", "step", "done"]);
    expect(events.at(-1)).toMatchObject({ check: { ok: false, doctor: null } });
  });

  it("runs on a remote target with its own steps, hardware, and models", async () => {
    const backend = new FixtureBackend({ speed: 0 });
    const run = (target: string): Promise<RunEvent[]> =>
      new Promise((resolve, reject) => {
        const events: RunEvent[] = [];
        backend
          .startRun({ problemId: "stable-softmax", framework: "torch", mode: "submit", target }, (event) => {
            events.push(event);
            if (event.type === "end") resolve(events);
          })
          .catch(reject);
      });

    const events = await run("ssh:gpu-box");
    const preparing = events.flatMap((event) => (event.type === "preparing" ? [event.message] : []));
    expect(preparing).toContain("Connecting to gpu-box");
    expect(preparing).toContain("Copying the problem and your solution to gpu-box");
    const end = events.at(-1);
    if (end?.type !== "end" || end.submissionId === null) throw new Error("expected a stored submit");
    expect((await backend.getSubmission(end.submissionId)).target).toBe("ssh:gpu-box");

    // A machine whose check fails cannot run: the reason and the fix come back.
    const refused = (await run("ssh:studio")).at(-1);
    expect(refused).toMatchObject({ type: "end", verdict: "harness_error", submissionId: null });
    expect(refused?.type === "end" ? refused.message : "").toContain("astral.sh/uv/install.sh");

    await expect(
      backend.startRun(
        { problemId: "stable-softmax", framework: "torch", mode: "run", target: "ssh:stranger" },
        () => {},
      ),
    ).rejects.toThrow("unknown target");
  });

  it("downloads a model on a remote target without touching this computer's", async () => {
    const backend = new FixtureBackend({ speed: 0 });
    const before = (await backend.listAssets()).assets.find(
      (asset) => asset.name === "granite-4.2-3b-mlx-8bit",
    );
    const events = await new Promise<AssetEvent[]>((resolve, reject) => {
      const seen: AssetEvent[] = [];
      backend
        .fetchAssets(
          ["granite-4.2-3b-mlx-8bit"],
          (event) => {
            seen.push(event);
            if (event.type === "done") resolve(seen);
          },
          "ssh:gpu-box",
        )
        .catch(reject);
    });
    expect(events[0]).toEqual({ type: "preparing", message: "Connecting to gpu-box" });
    expect(events.at(-1)).toEqual({ type: "done", ok: true, canceled: false, message: null });
    const after = (await backend.listAssets()).assets.find(
      (asset) => asset.name === "granite-4.2-3b-mlx-8bit",
    );
    expect(after).toEqual(before);
  });
});

describe("FixtureBackend reviews", () => {
  const NOW = new Date(2026, 10, 15, 10, 0, 0);
  const clock = () => {
    let now = NOW.getTime();
    return { now: () => new Date(now), advanceDays: (days: number) => (now += days * 86_400_000) };
  };
  const reviewRun = (
    backend: FixtureBackend,
    problemId: string,
    mode: RunMode,
    framework: "torch" | "python" = "torch",
  ): Promise<RunEvent[]> =>
    new Promise((resolve, reject) => {
      const events: RunEvent[] = [];
      backend
        .startRun({ problemId, framework, mode, target: "local", review: true }, (event) => {
          events.push(event);
          if (event.type === "end") resolve(events);
        })
        .catch(reject);
    });
  const SOLVED = "import torch\n\n\ndef softmax(x):\n    return torch.softmax(x, -1)\n";

  it("seeds a few due reviews and a schedule for every solved problem", async () => {
    const backend = new FixtureBackend({ speed: 0, now: () => new Date(NOW) });
    const reviews = await backend.listReviews();
    const problems = await backend.listProblems();
    const solved = problems.filter((problem) => problem.status === "solved");
    expect(reviews).toHaveLength(solved.length);
    expect(reviews.every((r) => solved.some((problem) => problem.id === r.problemId))).toBe(true);
    // Soonest due first.
    const times = reviews.map((r) => Date.parse(r.dueAt));
    expect(times).toEqual([...times].sort((a, b) => a - b));

    const due = reviews.filter((r) => r.due);
    expect(due.map((r) => [r.problemId, r.stage])).toEqual([
      ["stable-softmax", 1],
      ["causal-mask", 2],
      ["bpe-merge", 4],
      ["log-sum-exp", 0],
    ]);
    expect((await backend.getStats()).reviewsDue).toBe(4);
    expect(reviews.find((r) => r.problemId === "stable-softmax")?.intervalDays).toBe(7);
  });

  it("keeps the review attempt apart from the saved solution and judges it in a review run", async () => {
    const backend = new FixtureBackend({ speed: 0, now: () => new Date(NOW) });
    const saved = await backend.readSolution("stable-softmax", "torch");
    const blank = await backend.readReviewSolution("stable-softmax", "torch");
    expect(blank.isStarter).toBe(true);
    expect(blank.path).toContain("workspace/stable-softmax/review/torch.py");
    expect(saved.isStarter).toBe(false);

    // The blank starter raises: the review run judges it, not the solved saved file.
    const failed = await reviewRun(backend, "stable-softmax", "submit");
    expect(failed.at(-1)).toMatchObject({ type: "end", verdict: "runtime_error" });
    expect((await backend.listSubmissions("stable-softmax"))[0]).toMatchObject({ review: true });
    expect((await backend.listReviews()).find((r) => r.problemId === "stable-softmax")?.stage).toBe(1);

    await backend.writeReviewSolution("stable-softmax", "torch", SOLVED);
    expect((await backend.readSolution("stable-softmax", "torch")).code).toBe(saved.code);
    expect((await backend.readReviewSolution("stable-softmax", "torch")).code).toBe(SOLVED);
    expect((await backend.startReview("stable-softmax", "torch")).isStarter).toBe(true);
  });

  it("advances on an accepted review submit, and masters the problem after the last one", async () => {
    const time = clock();
    const backend = new FixtureBackend({ speed: 0, now: time.now });

    await backend.writeReviewSolution("stable-softmax", "torch", SOLVED);
    // A review `run` and a normal accepted submit leave the schedule alone.
    await reviewRun(backend, "stable-softmax", "run");
    await runToEnd(backend, "stable-softmax", "submit");
    expect((await backend.listReviews()).find((r) => r.problemId === "stable-softmax")).toMatchObject({
      stage: 1,
      due: true,
    });

    const events = await reviewRun(backend, "stable-softmax", "submit");
    expect(events.at(-1)).toMatchObject({ type: "end", verdict: "accepted" });
    const next = (await backend.listReviews()).find((r) => r.problemId === "stable-softmax");
    expect(next).toMatchObject({ stage: 2, intervalDays: 21, due: false });
    expect(Date.parse(next?.dueAt ?? "")).toBe(time.now().getTime() + 21 * 86_400_000);
    expect(next?.lastReviewedAt).toBe(time.now().toISOString());
    // The attempt is gone: the next review starts from the starter.
    expect((await backend.readReviewSolution("stable-softmax", "torch")).isStarter).toBe(true);
    expect((await backend.getStats()).reviewsDue).toBe(3);

    // bpe-merge is on its last review.
    await backend.writeReviewSolution("bpe-merge", "python", "def merge(ids, pair, new):\n    return ids\n");
    await reviewRun(backend, "bpe-merge", "submit", "python");
    expect((await backend.listReviews()).some((r) => r.problemId === "bpe-merge")).toBe(false);
    await expect(backend.startReview("bpe-merge", "python")).rejects.toThrow("no review is scheduled");
    await expect(reviewRun(backend, "bpe-merge", "run", "python")).rejects.toThrow("no review is scheduled");
  });

  it("schedules a first review when a problem is first solved", async () => {
    const backend = new FixtureBackend({ speed: 0, now: () => new Date(NOW) });
    const id = "scaled-dot-product-attention";
    expect((await backend.listReviews()).some((r) => r.problemId === id)).toBe(false);
    await backend.writeSolution(id, "torch", "def attention(q, k, v, mask=None):\n    return q\n");
    const events = await runToEnd(backend, id, "submit");
    expect(events.at(-1)).toMatchObject({ verdict: "accepted" });
    const scheduled = (await backend.listReviews()).find((r) => r.problemId === id);
    expect(scheduled).toMatchObject({ stage: 0, intervalDays: 3, due: false, lastReviewedAt: null });
    expect(Date.parse(scheduled?.dueAt ?? "")).toBe(NOW.getTime() + 3 * 86_400_000);
  });

  it("resolves a review: forgot restarts, snooze waits a day, retire ends", async () => {
    const time = clock();
    const backend = new FixtureBackend({ speed: 0, now: time.now });
    const find = (reviews: Awaited<ReturnType<FixtureBackend["listReviews"]>>, id: string) =>
      reviews.find((r) => r.problemId === id);

    await backend.writeReviewSolution("causal-mask", "torch", "attempt");
    const snoozed = find(await backend.resolveReview("causal-mask", "snooze"), "causal-mask");
    expect(snoozed).toMatchObject({ stage: 2, due: false });
    expect(Date.parse(snoozed?.dueAt ?? "")).toBe(time.now().getTime() + 86_400_000);
    expect((await backend.readReviewSolution("causal-mask", "torch")).code).toBe("attempt");

    const forgot = find(await backend.resolveReview("causal-mask", "forgot"), "causal-mask");
    expect(forgot).toMatchObject({ stage: 0, intervalDays: 3, due: false });
    expect((await backend.readReviewSolution("causal-mask", "torch")).isStarter).toBe(true);
    time.advanceDays(1);
    expect(find(await backend.listReviews(), "causal-mask")?.due).toBe(true);

    expect(find(await backend.resolveReview("causal-mask", "retire"), "causal-mask")).toBeUndefined();
    await expect(backend.resolveReview("causal-mask", "snooze")).rejects.toThrow("no review is scheduled");
  });

  it("hides everything while reviews are off and keeps the schedules", async () => {
    const backend = new FixtureBackend({ speed: 0, now: () => new Date(NOW) });
    const before = await backend.listReviews();
    expect(await backend.getSettings()).toEqual({ reviewsEnabled: true, editorIntelligence: true });
    expect(await backend.setReviewsEnabled(false)).toEqual({
      reviewsEnabled: false,
      editorIntelligence: true,
    });
    expect(await backend.listReviews()).toEqual([]);
    expect((await backend.getStats()).reviewsDue).toBe(0);
    await expect(backend.startReview("stable-softmax", "torch")).rejects.toThrow("turned off");
    await expect(reviewRun(backend, "stable-softmax", "run")).rejects.toThrow("turned off");
    await backend.setReviewsEnabled(true);
    expect(await backend.listReviews()).toEqual(before);
  });
});

describe("FixtureBackend case stages", () => {
  it("announces stages for a capstone, stores them, and leaves other problems unstaged", async () => {
    const backend = new FixtureBackend({ speed: 0 });
    const capstone = "tiny-inference-engine";
    expect((await backend.getProblem(capstone)).track).toBe("capstones");

    // The seeded attempt is a stored submission with stages.
    const seeded = await backend.listSubmissions(capstone);
    expect(seeded).toHaveLength(1);
    const stored = await backend.getSubmission(seeded[0]?.id ?? -1);
    expect(stored.verdict).toBe("wrong_answer");
    expect([...new Set(stored.cases.map((c) => c.stage))]).toEqual([
      "1: Tokenizer",
      "Stage 2: Decode loop",
      "3: Serving",
    ]);

    // A live run announces the same stages, hidden cases included.
    const events = await new Promise<RunEvent[]>((resolve, reject) => {
      const collected: RunEvent[] = [];
      backend
        .startRun({ problemId: capstone, framework: "python", mode: "submit", target: "local" }, (event) => {
          collected.push(event);
          if (event.type === "end") resolve(collected);
        })
        .catch(reject);
    });
    const start = events.find((event) => event.type === "start");
    expect(start?.type === "start" && start.cases.map((c) => [c.public, c.stage])).toEqual([
      [true, "1: Tokenizer"],
      [true, "1: Tokenizer"],
      [false, "1: Tokenizer"],
      [true, "Stage 2: Decode loop"],
      [false, "Stage 2: Decode loop"],
      [false, "Stage 2: Decode loop"],
      [false, "3: Serving"],
      [false, "3: Serving"],
    ]);
    // Stages gate nothing: every case ran even though one failed.
    expect(events.filter((event) => event.type === "caseEnd")).toHaveLength(8);

    const plain = await runToEnd(backend, "stable-softmax", "submit");
    const plainStart = plain.find((event) => event.type === "start");
    expect(plainStart?.type === "start" && plainStart.cases.every((c) => c.stage === undefined)).toBe(true);
  });
});

describe("FixtureBackend skills", () => {
  const ACCEPTED = "# learnai: accepted\nimport torch\n\n\ndef solve(x):\n    return x\n";
  const submit = async (backend: FixtureBackend, problemId: string, code: string): Promise<number> => {
    await backend.writeSolution(problemId, "torch", code);
    const end = (await runToEnd(backend, problemId, "submit")).at(-1);
    if (end?.type !== "end" || end.submissionId === null) throw new Error("expected a stored submission");
    return end.submissionId;
  };

  it("serves valid skills by row, then x, showing every state at once", async () => {
    const backend = new FixtureBackend({ speed: 0 });
    const [skills, problems] = await Promise.all([backend.listSkills(), backend.listProblems()]);
    expect(skills.map((skill) => [skill.row, skill.x])).toEqual(
      [...skills].sort((a, b) => a.row - b.row || a.x - b.x).map((skill) => [skill.row, skill.x]),
    );
    const status = new Map(problems.map((problem) => [problem.id, problem.status]));
    const row = new Map(skills.map((skill) => [skill.id, skill.row]));
    for (const skill of skills) {
      expect(skill.problems.length).toBeGreaterThan(0);
      for (const id of skill.problems) expect(status.has(id)).toBe(true);
      // Everything a skill builds on is on a higher row.
      for (const id of skill.requires) expect(row.get(id)).toBeLessThan(skill.row);
      expect(skill.color).toMatch(/^#[0-9a-f]{6}$/);
    }
    expect(new Set(skills.map((skill) => skill.row)).size).toBeGreaterThanOrEqual(3);
    expect(skills.some((skill) => skill.lanes.length > 0)).toBe(true);

    const solved = (id: string) => status.get(id) === "solved";
    const earned = skills.filter((skill) => skill.earnedAt !== null);
    expect(earned.map((skill) => skill.id)).toEqual(["stable-numerics", "text-to-tokens"]);
    const open = skills.filter((skill) => skill.earnedAt === null);
    // Under way, untouched, and every problem solved but waiting on a required skill.
    expect(open.some((skill) => skill.problems.some(solved) && !skill.problems.every(solved))).toBe(true);
    expect(open.some((skill) => !skill.problems.some(solved))).toBe(true);
    expect(open.filter((skill) => skill.problems.every(solved)).map((skill) => skill.id)).toEqual([
      "sampling",
    ]);
  });

  it("dates an earned skill by the latest first accepted submit of its problems", async () => {
    const backend = new FixtureBackend({ speed: 0 });
    const [skills, submissions] = await Promise.all([backend.listSkills(), backend.listSubmissions()]);
    const firstAccepted = (problemId: string) =>
      submissions
        .filter((s) => s.problemId === problemId && s.verdict === "accepted" && !s.review)
        .map((s) => s.createdAt)
        .sort()[0];
    const footing = skills.find((skill) => skill.id === "stable-numerics");
    expect(footing?.earnedAt).toBe([firstAccepted("stable-softmax"), firstAccepted("log-sum-exp")].sort()[1]);
  });

  it("reports the skills an accepted submit earned, including one that was only waiting", async () => {
    // A skill belongs to the submit made at the time it was earned, so no two submits share a time.
    let now = new Date(2026, 10, 15, 10, 0, 0).getTime();
    const backend = new FixtureBackend({
      speed: 0,
      now: () => {
        now += 1000;
        return new Date(now);
      },
    });
    const failed = await submit(backend, "rotary-embeddings", "# learnai: wrong_answer\n");
    await expect(backend.skillsEarnedBy(failed)).resolves.toEqual([]);

    const accepted = await submit(backend, "rotary-embeddings", ACCEPTED);
    const stored = await backend.getSubmission(accepted);
    expect(stored.verdict).toBe("accepted");
    const earned = await backend.skillsEarnedBy(accepted);
    expect(earned.map((skill) => skill.id)).toEqual(["attention", "sampling"]);
    for (const skill of earned) expect(skill.earnedAt).toBe(stored.createdAt);
    const all = await backend.listSkills();
    expect(all.filter((skill) => skill.earnedAt !== null)).toHaveLength(4);

    // Solving a problem again earns nothing, and neither does a submit that earns no skill.
    await expect(
      backend.skillsEarnedBy(await submit(backend, "rotary-embeddings", ACCEPTED)),
    ).resolves.toEqual([]);
    await expect(backend.skillsEarnedBy(await submit(backend, "kv-cache-decode", ACCEPTED))).resolves.toEqual(
      [],
    );
    await expect(backend.skillsEarnedBy(9999)).rejects.toThrow("Unknown submission: 9999");
  });

  it("does not let an accepted review submit earn a skill", async () => {
    const backend = new FixtureBackend({ speed: 0 });
    await backend.writeReviewSolution("stable-softmax", "torch", ACCEPTED);
    const end = await new Promise<RunEvent>((resolve, reject) => {
      backend
        .startRun(
          { problemId: "stable-softmax", framework: "torch", mode: "submit", target: "local", review: true },
          (event) => {
            if (event.type === "end") resolve(event);
          },
        )
        .catch(reject);
    });
    if (end.type !== "end" || end.submissionId === null) throw new Error("expected a stored submission");
    expect(end.verdict).toBe("accepted");
    await expect(backend.skillsEarnedBy(end.submissionId)).resolves.toEqual([]);
  });

  it("exposes track primers and runs scratchpad snippets", async () => {
    const backend = new FixtureBackend({ speed: 0 });
    const tracks = await backend.listTracks();
    const foundations = tracks.find((t) => t.id === "foundations");
    const tokenization = tracks.find((t) => t.id === "tokenization");
    expect(foundations?.hasPrimer).toBe(true);
    expect(tokenization?.hasPrimer).toBe(false);

    const primer = await backend.getTrackPrimer("foundations");
    expect(primer).toContain("Numerical Foundations");
    await expect(backend.getTrackPrimer("tokenization")).resolves.toBeNull();
    await expect(backend.getTrackPrimer("unknown-track")).rejects.toThrow("unknown track");

    const scratch = await backend.runScratch("torch", "print('ok')\nx.shape");
    expect(scratch.error).toBeNull();
    expect(scratch.stdout).toBe("ok\n");
    expect(scratch.value).toContain("x.shape");
  });
});

describe("FixtureBackend chain lessons", () => {
  const python = "python" as const;

  function submit(backend: FixtureBackend, problemId: string, review = false): Promise<RunEvent[]> {
    return new Promise((resolve, reject) => {
      const events: RunEvent[] = [];
      backend
        .startRun({ problemId, framework: python, mode: "submit", target: "local", review }, (event) => {
          events.push(event);
          if (event.type === "end") resolve(events);
        })
        .catch(reject);
    });
  }

  const endOf = (events: RunEvent[]) => {
    const end = events.at(-1);
    if (end?.type !== "end") throw new Error("no end event");
    return end;
  };

  it("places each lesson in its chain and leaves other problems without one", async () => {
    const backend = new FixtureBackend({ speed: 0 });
    const problems = await backend.listProblems();
    const lessons = problems.filter((problem) => problem.chain);
    expect(lessons.map((lesson) => [lesson.id, lesson.chain?.position, lesson.chain?.previous])).toEqual([
      ["tally-count", 1, null],
      ["tally-total", 2, "tally-count"],
      ["tally-mean", 3, "tally-total"],
      ["tally-spread", 4, "tally-mean"],
    ]);
    for (const lesson of lessons) expect(lesson.chain?.length).toBe(4);
    expect(lessons.map((lesson) => lesson.status)).toEqual(["solved", "todo", "attempted", "adopted"]);
    expect(problems.find((problem) => problem.id === "stable-softmax")?.chain).toBeUndefined();
  });

  it("starts a lesson from the learner's own file when the previous lesson is solved", async () => {
    const backend = new FixtureBackend({ speed: 0 });
    const own = await backend.readSolution("tally-count", python);
    expect(own.seed).toBeUndefined();
    expect(own.code).toContain("for _ in self.values:");

    const seeded = await backend.readSolution("tally-total", python);
    expect(seeded.seed).toEqual({ origin: "own", previous: "tally-count", notes: [], error: null });
    expect(seeded.isStarter).toBe(true);
    // The learner's own `count`, and this lesson's stub merged in at the end of the class.
    expect(seeded.code).toContain("for _ in self.values:");
    expect(seeded.code).toMatch(/def total\(self\):\n {8}"""[^"]+"""\n {8}raise NotImplementedError\n$/);
    // Kept: an edit is told from it, and writing it back is the start again.
    await backend.writeSolution("tally-total", python, `${seeded.code}# mine\n`);
    expect((await backend.readSolution("tally-total", python)).isStarter).toBe(false);
    expect((await backend.getProblem("tally-total")).status).toBe("attempted");
    await backend.writeSolution("tally-total", python, seeded.code);
    expect((await backend.readSolution("tally-total", python)).isStarter).toBe(true);
  });

  it("starts a lesson from the course's version while the previous lesson is not solved", async () => {
    const backend = new FixtureBackend({ speed: 0 });
    const mean = await backend.readSolution("tally-mean", python);
    expect(mean.seed).toEqual({ origin: "course", previous: "tally-total", notes: [], error: null });
    // The saved file is the learner's work on top of that start.
    expect(mean.isStarter).toBe(false);
    // Reset seeds again from the previous lesson as it stands now: still the course's.
    const reset = await backend.resetSolution("tally-mean", python);
    expect(reset.isStarter).toBe(true);
    expect(reset.seed?.origin).toBe("course");
    expect(reset.code).toContain("return len(self.values)");
    expect(reset.code).toMatch(/def mean\(self\):\n {8}"""[^"]+"""\n {8}raise NotImplementedError/);
  });

  it("adds one regression row per earlier lesson to a submit, and a failed row fails the run", async () => {
    const backend = new FixtureBackend({ speed: 0 });
    const events = await submit(backend, "tally-mean");
    const start = events.find((event) => event.type === "start");
    if (start?.type !== "start") throw new Error("no start event");
    expect(start.chain).toBe("tally");
    const rows = start.cases.filter((info) => info.regression);
    expect(rows.map((row) => [row.id, row.name, row.public])).toEqual([
      ["regression:tally-count", "earlier lesson: Count", false],
      ["regression:tally-total", "earlier lesson: Total", false],
    ]);
    // The rows come after the lesson's own cases.
    expect(start.cases.slice(-2)).toEqual(rows);

    const results = events.flatMap((event) => (event.type === "caseEnd" ? [event.result] : []));
    const count = results.find((result) => result.id === "regression:tally-count");
    expect(count?.status).toBe("pass");
    expect(count?.regression).toEqual({ lesson: "tally-count", total: 2, passed: 2 });
    const total = results.find((result) => result.id === "regression:tally-total");
    expect(total?.status).toBe("fail");
    expect(total?.regression?.failedCase?.name).toBe("adds three values");
    expect(total?.message).toMatch(/^adds three values: total\(\) of/);
    expect(total?.detail).toContain("expected  6.5");

    // The lesson's own cases all passed; the row alone makes it a wrong answer.
    const end = endOf(events);
    expect(end.verdict).toBe("wrong_answer");
    expect(end.passed).toBe(end.total - 1);
    const stored = await backend.getSubmission(end.submissionId ?? -1);
    expect(stored.cases.at(-1)?.regressionOf).toBe("tally-total");
    expect(stored.cases.at(-1)?.regression?.failedCase?.name).toBe("adds three values");
    expect(stored.cases[0]?.regressionOf).toBeUndefined();

    // A run has no rows.
    const ran = await new Promise<RunEvent[]>((resolve, reject) => {
      const seen: RunEvent[] = [];
      backend
        .startRun({ problemId: "tally-mean", framework: python, mode: "run", target: "local" }, (event) => {
          seen.push(event);
          if (event.type === "end") resolve(seen);
        })
        .catch(reject);
    });
    const ranStart = ran.find((event) => event.type === "start");
    expect(ranStart?.type === "start" && ranStart.cases.some((info) => info.regression)).toBe(false);
  });

  it("seeds a stored submission with a failed regression row", async () => {
    const backend = new FixtureBackend({ speed: 0 });
    const [latest] = await backend.listSubmissions("tally-mean");
    expect(latest?.verdict).toBe("wrong_answer");
    const stored = await backend.getSubmission(latest?.id ?? -1);
    expect(stored.cases.filter((c) => c.regressionOf).map((c) => [c.regressionOf, c.status])).toEqual([
      ["tally-count", "pass"],
      ["tally-total", "fail"],
    ]);
  });

  it("shows an adopted lesson apart from a solved one, and counts it nowhere a solve counts", async () => {
    const backend = new FixtureBackend({ speed: 0 });
    const spread = await backend.getProblem("tally-spread");
    expect(spread.status).toBe("adopted");
    expect(spread.solvedFrameworks).toEqual([]);
    expect(spread.editorialUnlocked).toBe(true);
    const [submission] = await backend.listSubmissions("tally-spread");
    expect(submission?.verdict).toBe("accepted");
    expect(submission?.adopted).toBe(true);
    const track = (await backend.listTracks()).find((candidate) => candidate.id === "counting");
    expect([track?.problemCount, track?.solvedCount]).toEqual([4, 1]);
    // No review of a lesson that was not solved.
    expect((await backend.listReviews()).some((review) => review.problemId === "tally-spread")).toBe(false);

    // Reset clears the adoption; an accepted submit of the learner's own file is a solve.
    const stats = await backend.getStats();
    await backend.resetSolution("tally-spread", python);
    await backend.writeSolution(
      "tally-spread",
      python,
      (await backend.getReference("tally-spread", python)).concat("# mine\n"),
    );
    const end = endOf(await submit(backend, "tally-spread"));
    expect(end.verdict).toBe("accepted");
    expect((await backend.getSubmission(end.submissionId ?? -1)).adopted).toBeUndefined();
    expect((await backend.getProblem("tally-spread")).status).toBe("solved");
    expect((await backend.getStats()).solved).toBe(stats.solved + 1);
  });

  it("adopts a lesson's piece once the editorial is open, keeping the rest of the file", async () => {
    const backend = new FixtureBackend({ speed: 0 });
    await expect(backend.adoptPiece("stable-softmax", "torch")).rejects.toThrow("is not a lesson of a chain");
    await expect(backend.adoptPiece("tally-total", python)).rejects.toThrow("is locked");
    await backend.unlockEditorial("tally-total");

    const before = await backend.readSolution("tally-total", python);
    const adopted = await backend.adoptPiece("tally-total", python);
    expect(adopted.replaced).toEqual(["Tally.total"]);
    expect(adopted.inserted).toEqual([]);
    expect(adopted.file.code).toContain("return math.fsum(self.values)");
    // The learner's own `count` is still there, and the stub is gone.
    expect(adopted.file.code).toContain("for _ in self.values:");
    expect(adopted.file.code).not.toContain("raise NotImplementedError");
    expect(adopted.file.isStarter).toBe(false);
    expect(adopted.file.seed).toEqual(before.seed);
    expect((await backend.readSolution("tally-total", python)).code).toBe(adopted.file.code);
    expect((await backend.getProblem("tally-total")).status).toBe("attempted");

    // Accepted after adopting: adopted, and the next lesson can start from it.
    const end = endOf(await submit(backend, "tally-total"));
    expect(end.verdict).toBe("accepted");
    expect((await backend.getSubmission(end.submissionId ?? -1)).adopted).toBe(true);
    expect((await backend.getProblem("tally-total")).status).toBe("adopted");
    const next = await backend.resetSolution("tally-mean", python);
    expect(next.seed?.origin).toBe("own");
    expect(next.code).toContain("return math.fsum(self.values)");
    expect(next.code).toContain("for _ in self.values:");
  });

  it("starts a review of a lesson from the accepted file with its piece blanked", async () => {
    const backend = new FixtureBackend({ speed: 0 });
    const review = await backend.startReview("tally-count", python);
    expect(review.seed?.origin).toBe("blanked");
    expect(review.isStarter).toBe(true);
    // Both methods of the lesson are stubs again; nothing of the learner's loop is left.
    expect(review.code.match(/raise NotImplementedError/g)).toHaveLength(2);
    expect(review.code).not.toContain("for _ in self.values:");
    // The saved solution is untouched.
    expect((await backend.readSolution("tally-count", python)).code).toContain("for _ in self.values:");
  });
});
