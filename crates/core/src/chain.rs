//! Chain lessons: the three merges core asks the Python side for
//! (`docs/ARCHITECTURE.md` section 3.7).
//!
//! `learnai chain seed|adopt|blank <lesson> ... --json` each print one JSON document
//! whose `text` is the resulting file. They read the learner's file from standard
//! input (a file argument of `-`), write nothing, and need only the standard library,
//! so they run in the environment as it is (`uv run --no-sync`): opening a lesson never
//! installs anything. Every call has a wall-clock limit and runs on the caller's
//! thread, which is never the UI thread (every command of core runs on a blocking
//! pool).

use std::ffi::OsString;
use std::path::Path;
use std::time::Duration;

use serde::Deserialize;

use crate::error::{CoreError, Result};
use crate::harness::CommandSpec;
use crate::target::run_with_input;
use crate::uv::Uv;

/// How long one merge may take. They finish in a fraction of a second; the limit only
/// keeps a broken environment from holding a command forever.
const TIMEOUT: Duration = Duration::from_secs(30);

/// The largest result read back. A library file is tens of kilobytes.
const MAX_OUTPUT_BYTES: usize = 8 * 1024 * 1024;

/// The result of `chain seed`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub(crate) struct Seeded {
    /// The file to start the lesson from.
    pub text: String,
    /// What the merge wants the learner to know.
    #[serde(default)]
    pub notes: Vec<String>,
}

/// The result of `chain adopt`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub(crate) struct Adopted {
    /// The file with the lesson's definitions replaced by the reference's.
    pub text: String,
    /// Names whose definitions were replaced.
    #[serde(default)]
    pub replaced: Vec<String>,
    /// Names the file lacked, inserted from the reference.
    #[serde(default)]
    pub inserted: Vec<String>,
    /// What the merge wants the learner to know.
    #[serde(default)]
    pub notes: Vec<String>,
}

/// The result of `chain blank`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub(crate) struct Blanked {
    /// The file with the bodies of the lesson's pieces replaced by stubs.
    pub text: String,
    /// What the merge wants the learner to know.
    #[serde(default)]
    pub notes: Vec<String>,
}

/// What every `--json` document carries besides its result.
#[derive(Deserialize)]
struct Envelope {
    #[serde(default)]
    ok: bool,
    #[serde(default)]
    error: Option<String>,
}

/// Runs `learnai chain` commands for a content root.
#[derive(Debug, Clone)]
pub(crate) struct ChainTool {
    base: CommandSpec,
    timeout: Duration,
}

impl ChainTool {
    /// `uv run --project <root>/python --no-sync -- learnai chain`, told where the
    /// content root is.
    pub fn new(uv: &Uv, root: &Path) -> Self {
        let mut base = uv.run_no_sync();
        base.args.extend(["learnai".into(), "chain".into()]);
        base.envs.push(("LEARNAI_ROOT".into(), root.into()));
        Self {
            base,
            timeout: TIMEOUT,
        }
    }

    /// The learner's file of the previous lesson (`base`) with this lesson's stubs and
    /// given definitions merged in by name.
    pub fn seed(&self, lesson: &str, base: &str) -> Result<Seeded> {
        self.call(&["seed", lesson, "--base", "-", "--json"], base)
    }

    /// `file` with the definitions of the lesson's pieces replaced by the reference's.
    pub fn adopt(&self, lesson: &str, file: &str) -> Result<Adopted> {
        self.call(&["adopt", lesson, "-", "--json"], file)
    }

    /// `file` with the bodies of the lesson's pieces replaced by stubs.
    pub fn blank(&self, lesson: &str, file: &str) -> Result<Blanked> {
        self.call(&["blank", lesson, "-", "--json"], file)
    }

    fn call<T: serde::de::DeserializeOwned>(&self, args: &[&str], input: &str) -> Result<T> {
        let mut spec = self.base.clone();
        spec.args.extend(args.iter().map(OsString::from));
        let action = args.first().copied().unwrap_or_default();
        let output = run_with_input(
            &spec,
            input.as_bytes().to_vec(),
            self.timeout,
            MAX_OUTPUT_BYTES,
        )
        .map_err(|error| {
            CoreError::Chain(if error.kind() == std::io::ErrorKind::NotFound {
                "uv was not found, so the library file could not be prepared".to_owned()
            } else {
                format!("`learnai chain {action}` could not be started: {error}")
            })
        })?;
        if !output.exited {
            return Err(CoreError::Chain(format!(
                "`learnai chain {action}` did not finish within {:.0} seconds",
                self.timeout.as_secs_f64()
            )));
        }
        // The document is the last line of standard output that is a JSON object;
        // anything a tool printed before it is ignored.
        let stdout = String::from_utf8_lossy(&output.stdout);
        let document = stdout
            .lines()
            .rev()
            .map(str::trim)
            .find(|line| line.starts_with('{'));
        let envelope = document.and_then(|line| serde_json::from_str::<Envelope>(line).ok());
        match (document, envelope) {
            (Some(line), Some(Envelope { ok: true, .. })) => {
                serde_json::from_str(line).map_err(|error| {
                    CoreError::Chain(format!(
                        "`learnai chain {action}` printed something unexpected: {error}"
                    ))
                })
            }
            (_, Some(Envelope { error, .. })) => {
                Err(CoreError::Chain(error.unwrap_or_else(|| {
                    format!("`learnai chain {action}` failed")
                })))
            }
            _ => {
                let stderr = String::from_utf8_lossy(&output.stderr);
                let reason = stderr
                    .lines()
                    .rev()
                    .map(str::trim)
                    .find(|line| !line.is_empty())
                    .unwrap_or("it printed nothing");
                Err(CoreError::Chain(format!(
                    "`learnai chain {action}` failed: {reason}"
                )))
            }
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    fn tool(script: &str) -> ChainTool {
        ChainTool {
            base: CommandSpec {
                program: "sh".into(),
                args: vec!["-c".into(), script.into(), "sh".into()],
                ..CommandSpec::default()
            },
            timeout: Duration::from_secs(5),
        }
    }

    #[test]
    fn the_result_is_the_last_json_line_and_the_file_goes_in_on_stdin() {
        let seeded = tool(
            r#"n=$(wc -c | tr -d ' '); echo "warming up"; printf '{"ok":true,"command":"seed","text":"%s bytes for %s","notes":["a note"]}\n' "$n" "$2""#,
        )
        .seed("lesson-two", "abcdef")
        .expect("seed");
        assert_eq!(seeded.text, "6 bytes for lesson-two");
        assert_eq!(seeded.notes, ["a note"]);
    }

    #[test]
    fn a_failure_carries_the_reason_the_command_gave() {
        let failed = tool(
            r#"cat >/dev/null; echo '{"ok": false, "command": "adopt", "error": "the file does not parse: line 3"}'; echo "learnai chain: the file does not parse" >&2; exit 1"#,
        )
        .adopt("lesson-two", "def broken(:\n")
        .expect_err("adopt fails");
        assert_eq!(failed.to_string(), "the file does not parse: line 3");

        let crashed = tool(r#"cat >/dev/null; echo "No module named learnai" >&2; exit 1"#)
            .blank("lesson-two", "x = 1\n")
            .expect_err("blank fails");
        assert_eq!(
            crashed.to_string(),
            "`learnai chain blank` failed: No module named learnai"
        );
    }

    #[test]
    fn a_command_that_hangs_is_killed_at_the_limit() {
        let mut slow = tool("sleep 30");
        slow.timeout = Duration::from_millis(150);
        let started = std::time::Instant::now();
        let error = slow.seed("lesson-two", "").expect_err("times out");
        assert!(error.to_string().contains("did not finish"), "{error}");
        assert!(started.elapsed() < Duration::from_secs(5));
    }
}
