//! Chain lessons end to end against the fake harness and the fake `learnai chain`: the
//! catalog's view of a chain, the seed a lesson's file starts from, regression rows,
//! adopting a piece, reviews that start from the blanked file, and what a remote
//! target is sent.
//!
//! The fake `learnai chain` returns the file it was given followed by a comment line
//! naming the action and the lesson, so the tests can read off what a file was built
//! from (see `fixtures/fake_uv.sh`).

// The fakes these tests drive are shell and Perl scripts started as programs, which
// Windows cannot do. Windows needs its own process tests with a fake that is not a script.
#![cfg(unix)]

mod common;

use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex};

use chrono::{DateTime, Duration, Utc};
use common::{Collector, FakeRemote, TestRoot, fixtures, test_limits};
use learnai_core::{
    CaseStatus, Clock, Core, CoreError, CoreOptions, Framework, LOCAL_TARGET, ProblemStatus,
    ProgramHarness, RunEvent, RunMode, SeedOrigin, Verdict,
};

const PYTHON: Framework = Framework::Python;
const FIRST: &str = "tally-count";
const SECOND: &str = "tally-total";
const THIRD: &str = "tally-mean";

const MANIFEST: &str = r#"
id = "tally"
module = "tally"

[[lesson]]
id = "tally-count"
order = 10
title = "Count"
pieces = ["Tally", "Tally.count", "tally"]
extends = []
given = ["LIMIT"]

[[lesson]]
id = "tally-total"
order = 20
title = "Total"
pieces = ["Tally.total"]
extends = ["tally"]
given = []

[[lesson]]
id = "tally-mean"
order = 30
title = "Mean"
pieces = ["Tally.mean"]
extends = []
given = []

[[lesson]]
id = "tally-spread"
order = 40
title = "Spread"
pieces = ["Tally.spread"]
extends = []
given = []
"#;

/// A clock the test sets and advances.
#[derive(Clone)]
struct TestClock(Arc<Mutex<DateTime<Utc>>>);

impl TestClock {
    fn new() -> Self {
        Self(Arc::new(Mutex::new(
            "2026-12-01T10:00:00Z".parse().expect("valid time"),
        )))
    }

    fn advance_days(&self, days: i64) {
        *self.0.lock().expect("clock lock") += Duration::days(days);
    }
}

impl Clock for TestClock {
    fn now(&self) -> DateTime<Utc> {
        *self.0.lock().expect("clock lock")
    }
}

fn starter(lesson: &str) -> String {
    format!("# scenario: chain\n# the course's library up to {lesson}, with its stubs\n")
}

fn write_lesson(root: &Path, id: &str, title: &str, order: u32, extra: &str) {
    let dir = root.join("problems/counting").join(id);
    fs::create_dir_all(dir.join("starter")).expect("mkdir");
    fs::create_dir_all(dir.join("reference")).expect("mkdir");
    fs::write(
        dir.join("problem.toml"),
        format!(
            "id = \"{id}\"\ntitle = \"{title}\"\ntrack = \"counting\"\norder = {order}\n\
             difficulty = \"easy\"\nlevel = 1\nframeworks = [\"python\"]\n\
             judges = [\"numeric\"]\nentry = [\"Tally\"]\n{extra}"
        ),
    )
    .expect("write problem.toml");
    fs::write(dir.join("statement.md"), format!("# {title}\n")).expect("write statement");
    fs::write(dir.join("editorial.md"), "How it is done.\n").expect("write editorial");
    fs::write(dir.join("starter/python.py"), starter(id)).expect("write starter");
    fs::write(dir.join("reference/python.py"), "# reference\n").expect("write reference");
}

/// The fixture root plus the chain `tally`: three lessons with problem directories and
/// a fourth that only the manifest lists.
fn chain_root() -> TestRoot {
    let root = TestRoot::new();
    let path = root.path();
    fs::create_dir_all(path.join("libraries/tally")).expect("mkdir");
    fs::write(path.join("libraries/tally/chain.toml"), MANIFEST).expect("write manifest");
    fs::write(path.join("libraries/tally/tally.py"), "# the library\n").expect("write library");
    fs::create_dir_all(path.join("problems/counting")).expect("mkdir");
    fs::write(
        path.join("problems/counting/track.toml"),
        "id = \"counting\"\ntitle = \"Counting\"\norder = 30\n",
    )
    .expect("write track");
    write_lesson(path, FIRST, "Count", 10, "chain = \"tally\"\n");
    write_lesson(path, SECOND, "Total", 20, "chain = \"tally\"\n");
    write_lesson(path, THIRD, "Mean", 30, "chain = \"tally\"\n");
    root
}

/// A core whose fake harness picks its scenario from the solution file it is given.
fn core(root: &TestRoot, clock: &TestClock) -> Core {
    Core::open(CoreOptions {
        harness: Some(Arc::new(
            ProgramHarness::new("sh").arg(fixtures().join("fake_harness.sh")),
        )),
        uv_program: Some(fixtures().join("fake_uv.sh")),
        limits: test_limits(),
        clock: Some(Arc::new(clock.clone())),
        ..CoreOptions::new(root.path())
    })
    .expect("open core")
}

fn run(core: &Core, problem: &str, mode: RunMode) -> Vec<RunEvent> {
    let collector = Collector::new();
    core.start_run(problem, PYTHON, mode, LOCAL_TARGET, collector.sink())
        .expect("start run");
    collector.wait_for_end()
}

fn end_of(events: &[RunEvent]) -> (Verdict, Option<i64>) {
    match events.last() {
        Some(RunEvent::End {
            verdict,
            submission_id,
            ..
        }) => (*verdict, *submission_id),
        other => panic!("not an end event: {other:?}"),
    }
}

fn submit(core: &Core, problem: &str) -> (Verdict, Option<i64>) {
    end_of(&run(core, problem, RunMode::Submit))
}

/// How often the fake `learnai chain` ran `action`.
fn chain_calls(root: &TestRoot, action: &str) -> usize {
    fs::read_to_string(root.path().join(".fake-chain.log"))
        .unwrap_or_default()
        .lines()
        .filter(|line| line.starts_with(action))
        .count()
}

fn status(core: &Core, problem: &str) -> ProblemStatus {
    core.get_problem(problem).expect("problem").summary.status
}

#[test]
fn the_catalog_places_each_lesson_in_its_chain() {
    let (root, clock) = (chain_root(), TestClock::new());
    let core = core(&root, &clock);
    let before = core.catalog_issues();
    assert!(
        before.iter().all(|issue| !issue.message.contains("chain")),
        "{before:?}"
    );

    let first = core.get_problem(FIRST).expect("first").summary;
    let place = first.chain.expect("a chain lesson");
    assert_eq!(
        (place.id.as_str(), place.position, place.length),
        ("tally", 1, 4)
    );
    assert_eq!(place.previous, None);
    assert_eq!(place.pieces, ["Tally", "Tally.count", "tally"]);

    let second = core
        .list_problems()
        .expect("problems")
        .into_iter()
        .find(|problem| problem.id == SECOND)
        .expect("second");
    let place = second.chain.expect("a chain lesson");
    assert_eq!((place.position, place.length), (2, 4));
    assert_eq!(place.previous.as_deref(), Some(FIRST));
    assert_eq!(place.pieces, ["Tally.total"]);
    assert_eq!(place.extends, ["tally"]);

    // A problem outside every chain says nothing about one.
    assert_eq!(
        core.get_problem("add-two").expect("add").summary.chain,
        None
    );
    assert_eq!(
        json(&core.get_problem("add-two").expect("add")).get("chain"),
        None
    );
}

fn json<T: serde::Serialize>(value: &T) -> serde_json::Value {
    serde_json::to_value(value).expect("serializes")
}

#[test]
fn a_manifest_that_is_missing_or_wrong_is_an_issue_and_never_a_crash() {
    let (root, clock) = (chain_root(), TestClock::new());
    let path = root.path();
    let core = core(&root, &clock);
    let chain_issues = |core: &Core| -> Vec<String> {
        core.catalog_issues()
            .into_iter()
            .filter(|issue| issue.path.ends_with("chain.toml") || issue.message.contains("chain"))
            .map(|issue| format!("{}: {}", issue.path.display(), issue.message))
            .collect()
    };
    assert!(chain_issues(&core).is_empty());

    // Malformed: the lessons stay in the catalog as ordinary problems.
    fs::write(
        path.join("libraries/tally/chain.toml"),
        "id = \"tally\"\nmodule = ",
    )
    .expect("write");
    let issues = chain_issues(&core);
    assert_eq!(issues.len(), 1, "{issues:?}");
    assert!(
        issues[0].contains("libraries/tally/chain.toml"),
        "{issues:?}"
    );
    let second = core.get_problem(SECOND).expect("still a problem");
    assert_eq!(second.summary.chain, None);
    assert_eq!(
        core.read_solution(SECOND, PYTHON).expect("read").code,
        starter(SECOND)
    );

    // Missing.
    fs::remove_file(path.join("libraries/tally/chain.toml")).expect("remove");
    let issues = chain_issues(&core);
    assert_eq!(issues.len(), 1, "{issues:?}");
    assert!(issues[0].contains("missing chain.toml"), "{issues:?}");

    // Back, but one lesson names a chain that does not list it, another problem imports
    // a chain that does not exist, and a third names a chain that is not a plain id.
    fs::write(path.join("libraries/tally/chain.toml"), MANIFEST).expect("write");
    write_lesson(path, "tally-extra", "Extra", 50, "chain = \"tally\"\n");
    write_lesson(path, "uses-ghost", "Ghost", 60, "libraries = [\"ghost\"]\n");
    write_lesson(path, "bad-name", "Bad", 70, "chain = \"../tally\"\n");
    let issues = chain_issues(&core);
    assert_eq!(issues.len(), 3, "{issues:?}");
    assert!(
        issues
            .iter()
            .any(|i| i.contains("tally-extra") && i.contains("does not list"))
    );
    assert!(
        issues
            .iter()
            .any(|i| i.contains("libraries/ghost/chain.toml"))
    );
    assert!(
        issues
            .iter()
            .any(|i| i.contains("bad-name") && i.contains("a-z"))
    );
    assert_eq!(
        core.get_problem("tally-extra")
            .expect("extra")
            .summary
            .chain,
        None
    );
    assert!(
        core.get_problem(SECOND)
            .expect("second")
            .summary
            .chain
            .is_some()
    );
}

#[test]
fn a_lesson_starts_from_the_course_until_the_previous_one_is_solved() {
    let (root, clock) = (chain_root(), TestClock::new());
    let core = core(&root, &clock);

    // The first lesson starts from its starter and has nothing to say about it.
    let first = core.read_solution(FIRST, PYTHON).expect("read first");
    assert_eq!(first.code, starter(FIRST));
    assert!(first.is_starter);
    assert_eq!(first.seed, None);

    // The second, with the first unsolved: the course's version, and it says so.
    let second = core.read_solution(SECOND, PYTHON).expect("read second");
    assert_eq!(second.code, starter(SECOND));
    assert!(second.is_starter);
    let seed = second.seed.expect("seeded");
    assert_eq!(seed.origin, SeedOrigin::Course);
    assert_eq!(seed.previous.as_deref(), Some(FIRST));
    assert_eq!(seed.error, None);
    assert_eq!(chain_calls(&root, "seed"), 0);
    // Nothing was written, and looking at a lesson is not an attempt.
    assert!(!root.path().join("workspace").join(SECOND).exists());
    assert_eq!(status(&core, SECOND), ProblemStatus::Todo);

    // Solve the first lesson. The second was not touched, so it now starts from the
    // learner's own accepted file with this lesson's stubs merged in.
    let own = "# scenario: chain\n# my own library\n";
    core.write_solution(FIRST, PYTHON, own).expect("write");
    let (verdict, submission) = submit(&core, FIRST);
    assert_eq!(verdict, Verdict::Accepted);
    assert!(submission.is_some());

    let second = core.read_solution(SECOND, PYTHON).expect("read second");
    assert_eq!(second.code, format!("{own}# seed: stubs of {SECOND}\n"));
    assert!(second.is_starter);
    let seed = second.seed.clone().expect("seeded");
    assert_eq!(seed.origin, SeedOrigin::Own);
    assert_eq!(seed.previous.as_deref(), Some(FIRST));
    assert_eq!(seed.notes, ["a note from the merge"]);
    assert_eq!(chain_calls(&root, "seed"), 1);

    // The seed is computed once and kept: reading again runs nothing.
    assert_eq!(core.read_solution(SECOND, PYTHON).expect("again"), second);
    assert_eq!(chain_calls(&root, "seed"), 1);
}

#[test]
fn the_seed_is_kept_for_as_long_as_the_file_exists() {
    let (root, clock) = (chain_root(), TestClock::new());
    let core = core(&root, &clock);
    core.write_solution(FIRST, PYTHON, "# scenario: chain\n# first try\n")
        .expect("write");
    assert_eq!(submit(&core, FIRST).0, Verdict::Accepted);
    let seeded = core.read_solution(SECOND, PYTHON).expect("read");
    assert!(seeded.code.contains("# first try"));

    // An edit makes it the learner's file: attempted, no longer unchanged.
    let edited = format!("{}# my work on the second lesson\n", seeded.code);
    core.write_solution(SECOND, PYTHON, &edited).expect("write");
    let file = core.read_solution(SECOND, PYTHON).expect("read");
    assert!(!file.is_starter);
    assert_eq!(file.code, edited);
    assert_eq!(file.seed.as_ref().map(|s| s.origin), Some(SeedOrigin::Own));
    assert_eq!(status(&core, SECOND), ProblemStatus::Attempted);

    // Solving the first lesson again changes nothing here: nothing propagates.
    core.write_solution(FIRST, PYTHON, "# scenario: chain\n# second try\n")
        .expect("write");
    assert_eq!(submit(&core, FIRST).0, Verdict::Accepted);
    assert_eq!(
        core.read_solution(SECOND, PYTHON).expect("read").code,
        edited
    );
    assert_eq!(chain_calls(&root, "seed"), 1);

    // Writing the seed text back is "unchanged from the start" again.
    core.write_solution(SECOND, PYTHON, &seeded.code)
        .expect("write");
    assert!(core.read_solution(SECOND, PYTHON).expect("read").is_starter);
    assert_eq!(status(&core, SECOND), ProblemStatus::Todo);

    // Reset discards the file and seeds again from the previous lesson as it is now.
    let reset = core.reset_solution(SECOND, PYTHON).expect("reset");
    assert!(reset.is_starter);
    assert!(reset.code.contains("# second try"), "{}", reset.code);
    assert_eq!(chain_calls(&root, "seed"), 2);
    assert!(!root.path().join("workspace").join(SECOND).exists());
}

#[test]
fn a_run_of_an_untouched_lesson_judges_the_seed() {
    let (root, clock) = (chain_root(), TestClock::new());
    let core = core(&root, &clock);
    core.write_solution(FIRST, PYTHON, "# scenario: chain\n# mine\n")
        .expect("write");
    assert_eq!(submit(&core, FIRST).0, Verdict::Accepted);

    let seeded = core.read_solution(SECOND, PYTHON).expect("read").code;
    let (verdict, submission) = submit(&core, SECOND);
    assert_eq!(verdict, Verdict::Accepted);
    // The judge was given the seed, not the starter in the problem directory.
    let stored = core
        .get_submission(submission.expect("stored"))
        .expect("submission");
    assert_eq!(stored.code, seeded);
    let on_disk = fs::read_to_string(root.path().join("workspace").join(SECOND).join("python.py"))
        .expect("the seed was saved");
    assert_eq!(on_disk, seeded);
    // It is still the file as it started.
    assert!(core.read_solution(SECOND, PYTHON).expect("read").is_starter);
}

#[test]
fn a_seed_that_fails_falls_back_to_the_starter_with_the_reason() {
    let (root, clock) = (chain_root(), TestClock::new());
    let core = core(&root, &clock);
    core.write_solution(FIRST, PYTHON, "# scenario: chain\n# mine\n")
        .expect("write");
    assert_eq!(submit(&core, FIRST).0, Verdict::Accepted);

    fs::write(root.path().join(".fail-chain"), "").expect("mark");
    let file = core.read_solution(SECOND, PYTHON).expect("read");
    assert_eq!(file.code, starter(SECOND));
    let seed = file.seed.expect("seeded");
    assert_eq!(seed.origin, SeedOrigin::Course);
    assert_eq!(
        seed.error.as_deref(),
        Some("the file does not parse: invalid syntax (line 3)")
    );

    // The failure is not kept: once the command works, the lesson starts from the
    // learner's own file.
    fs::remove_file(root.path().join(".fail-chain")).expect("unmark");
    let file = core.read_solution(SECOND, PYTHON).expect("read");
    assert!(file.code.contains("# mine"));
    assert_eq!(
        file.seed.map(|s| (s.origin, s.error)),
        Some((SeedOrigin::Own, None))
    );
}

#[test]
fn regression_rows_are_carried_through_the_run_and_the_stored_submission() {
    let (root, clock) = (chain_root(), TestClock::new());
    let core = core(&root, &clock);
    core.write_solution(SECOND, PYTHON, "# scenario: chain-fail\n")
        .expect("write");

    // `run` has no rows; `start.chain` is there in both modes.
    let events = run(&core, SECOND, RunMode::Run);
    let Some(RunEvent::Start { cases, chain, .. }) =
        events.iter().find(|e| matches!(e, RunEvent::Start { .. }))
    else {
        panic!("no start event: {events:?}");
    };
    assert_eq!(chain.as_deref(), Some("tally"));
    assert!(cases.iter().all(|case| case.regression.is_none()));

    let events = run(&core, SECOND, RunMode::Submit);
    let Some(RunEvent::Start { cases, chain, .. }) =
        events.iter().find(|e| matches!(e, RunEvent::Start { .. }))
    else {
        panic!("no start event: {events:?}");
    };
    assert_eq!(chain.as_deref(), Some("tally"));
    let row = cases.last().expect("cases");
    assert_eq!(row.id, "regression:tally-count");
    assert_eq!(row.regression.as_deref(), Some(FIRST));
    assert!(!row.public);

    let result = events
        .iter()
        .find_map(|event| match event {
            RunEvent::CaseEnd { result } if result.id == "regression:tally-count" => Some(result),
            _ => None,
        })
        .expect("the row's result");
    assert_eq!(result.status, CaseStatus::Fail);
    let regression = result.regression.as_ref().expect("regression");
    assert_eq!((regression.total, regression.passed), (3, 1));
    assert_eq!(
        regression
            .failed_case
            .as_ref()
            .map(|case| case.name.as_str()),
        Some("counts repeats")
    );

    // A failed row makes the run not accepted, and the submission keeps the row.
    let (verdict, submission) = end_of(&events);
    assert_eq!(verdict, Verdict::WrongAnswer);
    let stored = core
        .get_submission(submission.expect("stored"))
        .expect("submission");
    assert_eq!((stored.submission.passed, stored.submission.total), (3, 4));
    let row = stored.cases.last().expect("cases");
    assert_eq!(row.regression_of.as_deref(), Some(FIRST));
    assert_eq!(row.name, "earlier lesson: Count");
    assert_eq!(row.result.regression.as_ref(), Some(regression));
    assert!(
        stored.cases[..3]
            .iter()
            .all(|case| case.regression_of.is_none())
    );
    assert_eq!(
        json(&stored)["cases"][3]["regression"]["failedCase"]["id"],
        "repeats"
    );
}

#[test]
fn adopting_a_piece_is_done_for_the_chain_but_not_a_solve() {
    let (root, clock) = (chain_root(), TestClock::new());
    let core = core(&root, &clock);
    core.write_solution(FIRST, PYTHON, "# scenario: chain\n# mine\n")
        .expect("write");
    assert_eq!(submit(&core, FIRST).0, Verdict::Accepted);
    let solved_before = core.get_stats().expect("stats").solved;
    let streak_before = core.get_stats().expect("stats").streak_days;

    // Only for a chain lesson, and only once the editorial is open.
    assert!(matches!(
        core.adopt_piece("add-two", Framework::Torch),
        Err(CoreError::NotAChainLesson(_))
    ));
    assert!(matches!(
        core.adopt_piece(SECOND, PYTHON),
        Err(CoreError::EditorialLocked(_))
    ));
    core.unlock_editorial(SECOND).expect("unlock");

    let mine = format!(
        "{}# my helper stays\n",
        core.read_solution(SECOND, PYTHON).expect("read").code
    );
    core.write_solution(SECOND, PYTHON, &mine).expect("write");
    let adopted = core.adopt_piece(SECOND, PYTHON).expect("adopt");
    assert_eq!(adopted.replaced, ["Tally.total"]);
    assert_eq!(adopted.inserted, ["Tally.helper"]);
    // The learner's file went in, and what came back was saved.
    assert_eq!(adopted.file.code, format!("{mine}# adopt: {SECOND}\n"));
    assert!(!adopted.file.is_starter);
    assert_eq!(
        core.read_solution(SECOND, PYTHON).expect("read").code,
        adopted.file.code
    );
    // Adopting is not a submit: the lesson is only attempted so far.
    assert_eq!(status(&core, SECOND), ProblemStatus::Attempted);

    clock.advance_days(1);
    let (verdict, submission) = submit(&core, SECOND);
    assert_eq!(verdict, Verdict::Accepted);
    let submission = submission.expect("stored");
    assert!(
        core.get_submission(submission)
            .expect("stored")
            .submission
            .adopted
    );

    // Shown as adopted, with the editorial open; not solved anywhere a solve counts.
    let problem = core.get_problem(SECOND).expect("problem");
    assert_eq!(problem.summary.status, ProblemStatus::Adopted);
    assert!(problem.summary.solved_frameworks.is_empty());
    assert!(problem.editorial_unlocked);
    core.get_reference(SECOND, PYTHON).expect("reference");
    let stats = core.get_stats().expect("stats");
    assert_eq!(stats.solved, solved_before);
    assert_eq!(stats.streak_days, streak_before);
    let track = core
        .list_tracks()
        .expect("tracks")
        .into_iter()
        .find(|track| track.id == "counting")
        .expect("track");
    assert_eq!((track.problem_count, track.solved_count), (3, 1));
    assert!(
        core.skills_earned_by(submission)
            .expect("skills")
            .is_empty()
    );
    // Nothing to solve again, so no review of it.
    let reviews = core.list_reviews().expect("reviews");
    assert!(reviews.iter().all(|review| review.problem_id != SECOND));

    // It is done for the chain: the next lesson starts from the adopted file.
    let third = core.read_solution(THIRD, PYTHON).expect("read third");
    assert_eq!(
        third.code,
        format!("{}# seed: stubs of {THIRD}\n", adopted.file.code)
    );
    assert_eq!(third.seed.map(|s| s.origin), Some(SeedOrigin::Own));

    // Reset clears the adoption; an accepted submit of the learner's own file after
    // that is an ordinary solve.
    let reset = core.reset_solution(SECOND, PYTHON).expect("reset");
    assert!(!reset.code.contains("# adopt"));
    assert_eq!(status(&core, SECOND), ProblemStatus::Adopted);
    let (verdict, submission) = submit(&core, SECOND);
    assert_eq!(verdict, Verdict::Accepted);
    assert!(
        !core
            .get_submission(submission.expect("stored"))
            .expect("stored")
            .submission
            .adopted
    );
    let problem = core.get_problem(SECOND).expect("problem");
    assert_eq!(problem.summary.status, ProblemStatus::Solved);
    assert_eq!(problem.summary.solved_frameworks, [PYTHON]);
    assert_eq!(core.get_stats().expect("stats").solved, solved_before + 1);
    assert!(
        core.list_reviews()
            .expect("reviews")
            .iter()
            .any(|review| review.problem_id == SECOND)
    );
}

#[test]
fn a_review_starts_from_the_accepted_file_with_the_piece_blanked() {
    let (root, clock) = (chain_root(), TestClock::new());
    let core = core(&root, &clock);
    let accepted = "# scenario: chain\n# my accepted library\n";
    core.write_solution(FIRST, PYTHON, accepted).expect("write");
    assert_eq!(submit(&core, FIRST).0, Verdict::Accepted);
    clock.advance_days(4);
    assert!(core.list_reviews().expect("reviews")[0].due);

    let review = core.start_review(FIRST, PYTHON).expect("start review");
    assert_eq!(review.code, format!("{accepted}# blank: {FIRST}\n"));
    assert!(review.is_starter);
    assert_eq!(
        review.seed.as_ref().map(|s| s.origin),
        Some(SeedOrigin::Blanked)
    );
    // Kept: reading the attempt does not blank again, and an edit is told from it.
    assert_eq!(
        core.read_review_solution(FIRST, PYTHON).expect("read"),
        review
    );
    assert_eq!(chain_calls(&root, "blank"), 1);
    let attempt = format!("{}# solved again\n", review.code);
    core.write_review_solution(FIRST, PYTHON, &attempt)
        .expect("write");
    let read = core.read_review_solution(FIRST, PYTHON).expect("read");
    assert!(!read.is_starter);
    assert_eq!(read.code, attempt);
    // The saved solution is untouched.
    assert_eq!(
        core.read_solution(FIRST, PYTHON).expect("read").code,
        accepted
    );

    // An accepted review submit advances the schedule as for any problem, and the next
    // review is blanked anew.
    let collector = Collector::new();
    core.start_review_run(
        FIRST,
        PYTHON,
        RunMode::Submit,
        LOCAL_TARGET,
        collector.sink(),
    )
    .expect("start review run");
    let (verdict, submission) = end_of(&collector.wait_for_end());
    assert_eq!(verdict, Verdict::Accepted);
    assert_eq!(
        core.get_submission(submission.expect("stored"))
            .expect("stored")
            .code,
        attempt
    );
    let schedule = &core.list_reviews().expect("reviews")[0];
    assert_eq!((schedule.stage, schedule.due), (1, false));
    assert!(
        !root
            .path()
            .join("workspace")
            .join(FIRST)
            .join("review")
            .exists()
    );
    core.start_review(FIRST, PYTHON).expect("start again");
    assert_eq!(chain_calls(&root, "blank"), 2);

    // A blank that fails falls back to the starter and says why.
    fs::write(root.path().join(".fail-chain"), "").expect("mark");
    let fallback = core.start_review(FIRST, PYTHON).expect("start review");
    assert_eq!(fallback.code, starter(FIRST));
    assert!(fallback.seed.expect("seed").error.is_some());
}

#[test]
fn a_review_run_of_an_untouched_attempt_judges_the_blanked_file() {
    let (root, clock) = (chain_root(), TestClock::new());
    let core = core(&root, &clock);
    core.write_solution(FIRST, PYTHON, "# scenario: chain\n# mine\n")
        .expect("write");
    assert_eq!(submit(&core, FIRST).0, Verdict::Accepted);

    let collector = Collector::new();
    core.start_review_run(FIRST, PYTHON, RunMode::Run, LOCAL_TARGET, collector.sink())
        .expect("start review run");
    assert_eq!(end_of(&collector.wait_for_end()).0, Verdict::Accepted);
    let attempt = fs::read_to_string(
        root.path()
            .join("workspace")
            .join(FIRST)
            .join("review/python.py"),
    )
    .expect("the blanked file was saved");
    assert!(
        attempt.ends_with(&format!("# blank: {FIRST}\n")),
        "{attempt}"
    );
    assert!(
        core.read_review_solution(FIRST, PYTHON)
            .expect("read")
            .is_starter
    );
}

#[test]
fn a_remote_target_gets_the_libraries_and_the_earlier_lessons() {
    let (root, remote, clock) = (chain_root(), FakeRemote::new(), TestClock::new());
    // A problem that is no lesson but imports the chain's library.
    write_lesson(
        root.path(),
        "uses-tally",
        "Uses Tally",
        90,
        "libraries = [\"tally\"]\n",
    );
    let core = Core::open(CoreOptions {
        uv_program: Some(fixtures().join("fake_uv.sh")),
        limits: test_limits(),
        ssh: remote.ssh_options(),
        clock: Some(Arc::new(clock.clone())),
        ..CoreOptions::new(root.path())
    })
    .expect("open core");
    core.add_target("box", None).expect("add target");

    let on_box = |problem: &str| {
        let collector = Collector::new();
        core.start_run(
            problem,
            PYTHON,
            RunMode::Submit,
            "ssh:box",
            collector.sink(),
        )
        .expect("start run");
        let events = collector.wait_for_end();
        (end_of(&events).0, events)
    };

    let (verdict, events) = on_box(THIRD);
    assert_eq!(verdict, Verdict::Accepted, "{events:?}");
    let remote_root = remote.root();
    for lesson in [FIRST, SECOND, THIRD] {
        assert!(
            remote_root
                .join("problems/counting")
                .join(lesson)
                .join("problem.toml")
                .is_file(),
            "{lesson} was mirrored"
        );
    }
    assert!(remote_root.join("libraries/tally/chain.toml").is_file());
    assert!(remote_root.join("libraries/tally/tally.py").is_file());
    // The untouched lesson's seed is what was sent as the solution.
    assert_eq!(
        fs::read_to_string(remote_root.join("workspace").join(THIRD).join("python.py"))
            .expect("the solution was mirrored"),
        starter(THIRD)
    );

    // A problem that only imports a library gets `libraries/` and no other problem.
    fs::remove_dir_all(remote_root.join("libraries")).expect("remove");
    let before = remote.rsync_log().len();
    let (verdict, events) = on_box("uses-tally");
    assert_eq!(verdict, Verdict::Accepted, "{events:?}");
    assert!(remote_root.join("libraries/tally/tally.py").is_file());
    let sent = remote.rsync_log().split_off(before);
    assert!(
        sent.iter().all(|line| !line.contains(FIRST)),
        "no earlier lesson for a problem outside the chain: {sent:?}"
    );

    // An ordinary problem sends neither.
    fs::remove_dir_all(remote_root.join("libraries")).expect("remove");
    let collector = Collector::new();
    core.start_run(
        "add-two",
        Framework::Torch,
        RunMode::Run,
        "ssh:box",
        collector.sink(),
    )
    .expect("start run");
    assert_eq!(end_of(&collector.wait_for_end()).0, Verdict::Accepted);
    assert!(!remote_root.join("libraries").exists());
}

#[test]
fn the_language_server_is_given_the_libraries_that_problems_import() {
    let (root, clock) = (chain_root(), TestClock::new());
    let loader = |root: &TestRoot| {
        learnai_core::catalog::CatalogLoader::new(root.path())
            .load()
            .library_dirs()
    };
    // A chain that only has lessons is not a provided library.
    assert!(loader(&root).is_empty());
    write_lesson(
        root.path(),
        "uses-tally",
        "Uses Tally",
        90,
        "libraries = [\"tally\"]\n",
    );
    assert_eq!(loader(&root), [root.path().join("libraries/tally")]);
    drop(clock);
}
