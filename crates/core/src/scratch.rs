//! Lightweight tensor scratchpad: runs a short Python snippet in a one-shot
//! subprocess (`python -m learnai.scratch`) with a strict wall-clock timeout.

use std::io::{Read, Write};
use std::process::Stdio;
use std::thread;
use std::time::{Duration, Instant};

use serde_json::json;

use crate::error::{CoreError, Result};
use crate::harness::CommandSpec;
use crate::model::{Framework, ScratchResult};
use crate::target::{LocalProcess, Process};

/// Maximum accepted snippet length, in bytes (64 KiB).
pub(crate) const MAX_CODE_BYTES: usize = 64 * 1024;

/// Maximum accepted solution context length, in bytes (256 KiB).
pub(crate) const MAX_SOLUTION_BYTES: usize = 256 * 1024;

/// Maximum bytes read from the child's stdout or stderr pipe.
const MAX_PIPE_BYTES: usize = 512 * 1024;

/// Strict wall-clock timeout for a scratchpad run.
pub(crate) const TIMEOUT: Duration = Duration::from_secs(5);

/// Executes `code` (with optional `solution_code` preloaded) through `spec`,
/// killing the process group if it does not exit within `timeout`.
pub(crate) fn run(
    spec: &CommandSpec,
    timeout: Duration,
    framework: Framework,
    code: &str,
    solution_code: Option<&str>,
) -> Result<ScratchResult> {
    if code.len() > MAX_CODE_BYTES {
        return Err(CoreError::InvalidArgument(format!(
            "scratchpad code is larger than {MAX_CODE_BYTES} bytes"
        )));
    }
    if let Some(solution) = solution_code
        && solution.len() > MAX_SOLUTION_BYTES
    {
        return Err(CoreError::InvalidArgument(format!(
            "solution context is larger than {MAX_SOLUTION_BYTES} bytes"
        )));
    }

    let payload = serde_json::to_vec(&json!({
        "framework": framework,
        "code": code,
        "solutionCode": solution_code.unwrap_or(""),
    }))?;

    let started = Instant::now();
    let mut process = LocalProcess::spawn_io(spec, Stdio::piped(), Stdio::piped(), Stdio::piped())
        .map_err(|source| CoreError::Io {
            context: "failed to start scratchpad Python".to_owned(),
            source,
        })?;

    let stdin_handle = process.take_stdin().map(|mut stdin| {
        thread::Builder::new()
            .name("scratch-stdin".to_owned())
            .spawn(move || {
                let _ = stdin.write_all(&payload);
                let _ = stdin.flush();
            })
    });
    let stdout_handle = process.take_stdout().map(|stdout| {
        thread::Builder::new()
            .name("scratch-stdout".to_owned())
            .spawn(move || read_bounded(stdout, MAX_PIPE_BYTES))
    });
    let stderr_handle = process.take_stderr().map(|stderr| {
        thread::Builder::new()
            .name("scratch-stderr".to_owned())
            .spawn(move || read_bounded(stderr, MAX_PIPE_BYTES))
    });

    let exited = process.wait_exit(timeout);
    // Kill the process group (either to enforce the timeout or sweep stray children)
    // and reap the leader so every pipe EOFs immediately.
    process.finish(Duration::ZERO);

    if let Some(Ok(handle)) = stdin_handle {
        let _ = handle.join();
    }
    let stdout_bytes = stdout_handle
        .and_then(|res| res.ok())
        .and_then(|handle| handle.join().ok())
        .unwrap_or_default();
    let stderr_bytes = stderr_handle
        .and_then(|res| res.ok())
        .and_then(|handle| handle.join().ok())
        .unwrap_or_default();

    let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);

    if !exited {
        return Ok(ScratchResult {
            stdout: String::new(),
            value: None,
            error: Some(format!(
                "Execution timed out after {:.0} seconds.",
                timeout.as_secs_f64()
            )),
            duration_ms,
        });
    }

    match serde_json::from_slice::<ScratchResult>(&stdout_bytes) {
        Ok(result) => Ok(result),
        Err(_) => {
            let stderr = String::from_utf8_lossy(&stderr_bytes).trim().to_owned();
            let stdout = String::from_utf8_lossy(&stdout_bytes).trim().to_owned();
            let message = if !stderr.is_empty() {
                stderr
            } else if !stdout.is_empty() {
                format!("Scratchpad returned unexpected output: {stdout}")
            } else {
                "Scratchpad process exited without returning a result.".to_owned()
            };
            Ok(ScratchResult {
                stdout: String::new(),
                value: None,
                error: Some(message),
                duration_ms,
            })
        }
    }
}

fn read_bounded(reader: Box<dyn Read + Send>, limit: usize) -> Vec<u8> {
    let mut buf = Vec::new();
    let _ = reader.take(limit as u64).read_to_end(&mut buf);
    buf
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_oversized_code_and_solution() {
        let spec = CommandSpec::default();
        let big_code = "x".repeat(MAX_CODE_BYTES + 1);
        let err = run(&spec, TIMEOUT, Framework::Python, &big_code, None).expect_err("too big");
        assert!(matches!(err, CoreError::InvalidArgument(_)));

        let big_solution = "y".repeat(MAX_SOLUTION_BYTES + 1);
        let err = run(&spec, TIMEOUT, Framework::Python, "1 + 1", Some(&big_solution))
            .expect_err("solution too big");
        assert!(matches!(err, CoreError::InvalidArgument(_)));
    }

    #[cfg(unix)]
    #[test]
    fn parses_json_response_and_enforces_timeout() {
        let ok_spec = CommandSpec {
            program: "sh".into(),
            args: vec![
                "-c".into(),
                r#"cat >/dev/null; printf '{"stdout":"hi\\n","value":"42","error":null,"durationMs":7}'"#.into(),
            ],
            ..CommandSpec::default()
        };
        let res = run(&ok_spec, Duration::from_secs(2), Framework::Torch, "42", None)
            .expect("ok scratch");
        assert_eq!(res.stdout, "hi\n");
        assert_eq!(res.value.as_deref(), Some("42"));
        assert_eq!(res.error, None);
        assert_eq!(res.duration_ms, 7);

        let slow_spec = CommandSpec {
            program: "sh".into(),
            args: vec!["-c".into(), "sleep 10".into()],
            ..CommandSpec::default()
        };
        let timed_out = run(
            &slow_spec,
            Duration::from_millis(120),
            Framework::Python,
            "while True: pass",
            None,
        )
        .expect("timeout result");
        assert!(timed_out.error.as_deref().unwrap_or("").contains("timed out"));

        let broken_spec = CommandSpec {
            program: "sh".into(),
            args: vec!["-c".into(), "echo 'boom' >&2; exit 1".into()],
            ..CommandSpec::default()
        };
        let failed = run(
            &broken_spec,
            Duration::from_secs(2),
            Framework::Python,
            "x",
            None,
        )
        .expect("broken result");
        assert_eq!(failed.error.as_deref(), Some("boom"));
    }
}
