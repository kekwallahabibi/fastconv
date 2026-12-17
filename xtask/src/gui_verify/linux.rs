//! Linux COSMIC GUI verification: build, static checks and the live desktop
//! smoke test driven through `computer-use-linux`.

use std::env;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

use crate::json::{FromJson, JsonValue, JsonValueAccess as _, Value, json};

use super::process::{self, ChildGuard, CommandSpec, McpClient};
use super::{
    Options, ScreenshotRecord, TargetRecorder, find_on_path, is_executable, path_str, visual,
};

/// Overall window-discovery budget.
const WINDOW_WAIT: Duration = Duration::from_secs(20);
/// Delay between window polls.
const WINDOW_POLL: Duration = Duration::from_millis(250);
/// Minimum window size the GUI must expose.
const MIN_WINDOW_WIDTH: u32 = 800;
const MIN_WINDOW_HEIGHT: u32 = 500;

#[derive(Clone, Debug)]
struct WindowsPayload {
    windows: Vec<WindowInfo>,
}

#[derive(Clone, Debug)]
struct WindowInfo {
    title: Option<String>,
    pid: Option<u32>,
    bounds: Option<WindowBounds>,
}

#[derive(Clone, Copy, Debug)]
struct WindowBounds {
    width: u32,
    height: u32,
}

impl FromJson for WindowsPayload {
    fn from_json(value: &JsonValue) -> Result<Self, String> {
        let fields = crate::json::as_object(value)?;
        Ok(Self {
            windows: crate::json::required(fields, "windows")?,
        })
    }
}

impl FromJson for WindowInfo {
    fn from_json(value: &JsonValue) -> Result<Self, String> {
        let fields = crate::json::as_object(value)?;
        Ok(Self {
            title: crate::json::optional(fields, "title")?,
            pid: crate::json::optional(fields, "pid")?,
            bounds: crate::json::optional(fields, "bounds")?,
        })
    }
}

impl FromJson for WindowBounds {
    fn from_json(value: &JsonValue) -> Result<Self, String> {
        let fields = crate::json::as_object(value)?;
        Ok(Self {
            width: crate::json::required(fields, "width")?,
            height: crate::json::required(fields, "height")?,
        })
    }
}

fn find_app_window(payload: &WindowsPayload, pid: u32) -> Option<&WindowInfo> {
    payload.windows.iter().find(|window| {
        window.pid == Some(pid)
            && window
                .title
                .as_deref()
                .is_some_and(|title| title.to_ascii_lowercase().contains("fastconv"))
            && window.bounds.is_some_and(|bounds| {
                bounds.width >= MIN_WINDOW_WIDTH && bounds.height >= MIN_WINDOW_HEIGHT
            })
    })
}

/// Executable path reported by Cargo for the `fastconv-cosmic` binary artifact.
///
/// Reconstructing `target/debug/fastconv-cosmic` is wrong whenever Cargo is
/// redirected (`CARGO_TARGET_DIR`, `CARGO_BUILD_TARGET_DIR`, config files):
/// the build succeeds somewhere else and the gate would reject it or launch an
/// older binary left at the default path. Cargo's JSON messages name the real
/// artifact.
fn build_steps(root: &Path, recorder: &mut TargetRecorder) -> Result<PathBuf, String> {
    let manifest = root.join("apps").join("linux-cosmic").join("Cargo.toml");
    let cargo = crate::cargo_bin();
    recorder.run_command(
        "linux: cargo fmt --check",
        &CommandSpec::new(cargo.clone())
            .arg("fmt")
            .arg("--manifest-path")
            .arg(&manifest)
            .arg("--")
            .arg("--check")
            .cwd(root)
            .deadline(Duration::from_mins(2)),
    )?;
    recorder.run_command(
        "linux: cargo clippy -D warnings",
        &CommandSpec::new(cargo.clone())
            .arg("clippy")
            .arg("--manifest-path")
            .arg(&manifest)
            .arg("--locked")
            .arg("--all-targets")
            .arg("--")
            .arg("-D")
            .arg("warnings")
            .cwd(root)
            .deadline(Duration::from_mins(15)),
    )?;
    recorder.run_command(
        "linux: cargo test",
        &CommandSpec::new(cargo.clone())
            .arg("test")
            .arg("--manifest-path")
            .arg(&manifest)
            .arg("--locked")
            .process_group()
            .cwd(root)
            .deadline(Duration::from_mins(15)),
    )?;
    let build = recorder.run_command(
        "linux: cargo build --bin fastconv-cosmic",
        &CommandSpec::new(cargo)
            .arg("build")
            .arg("--manifest-path")
            .arg(&manifest)
            .arg("--locked")
            .arg("--bin")
            .arg("fastconv-cosmic")
            .arg("--message-format=json-render-diagnostics")
            .process_group()
            .capture_cap(8 * 1024 * 1024)
            .cwd(root)
            .deadline(Duration::from_mins(15)),
    )?;
    let stdout = String::from_utf8_lossy(&build.stdout);
    crate::nvenc_bench::parse_cargo_executable_from_messages(&stdout, "fastconv-cosmic").ok_or_else(
        || {
            let hint = if build.stdout_state.is_truncated() {
                " (the captured build output was truncated)"
            } else {
                ""
            };
            format!(
                "cargo build did not report an executable for the fastconv-cosmic artifact{hint}; run the build by hand to inspect its output"
            )
        },
    )
}

fn require_display_session() -> Result<(), String> {
    let has_display = ["DISPLAY", "WAYLAND_DISPLAY"]
        .iter()
        .any(|variable| env::var_os(variable).is_some_and(|value| !value.is_empty()));
    if has_display {
        Ok(())
    } else {
        Err(
            "no graphical session: set DISPLAY or WAYLAND_DISPLAY (the live GUI check needs a desktop)"
                .to_owned(),
        )
    }
}

/// Resolve the `computer-use-linux` helper: `COMPUTER_USE_LINUX` override,
/// then PATH, then `$HOME/.local/bin/computer-use-linux`.
fn resolve_computer_use() -> Result<PathBuf, String> {
    if let Some(explicit) = env::var_os("COMPUTER_USE_LINUX") {
        let explicit = PathBuf::from(explicit);
        if is_executable(&explicit) {
            return Ok(explicit);
        }
        return Err(format!(
            "COMPUTER_USE_LINUX points at '{}', which is not an executable file",
            explicit.display()
        ));
    }
    if let Some(found) = find_on_path("computer-use-linux") {
        return Ok(found);
    }
    if let Some(home) = env::var_os("HOME") {
        let candidate = PathBuf::from(home)
            .join(".local")
            .join("bin")
            .join("computer-use-linux");
        if is_executable(&candidate) {
            return Ok(candidate);
        }
    }
    Err(
        "computer-use-linux not found: set COMPUTER_USE_LINUX, put it on PATH, or install it at $HOME/.local/bin/computer-use-linux"
            .to_owned(),
    )
}

fn check_computer_use(recorder: &mut TargetRecorder, computer_use: &Path) -> Result<(), String> {
    let outcome = recorder.run_command(
        "linux: computer-use-linux doctor",
        &CommandSpec::new(computer_use)
            .arg("doctor")
            .deadline(Duration::from_secs(15)),
    )?;
    let doctor: Value = crate::json::from_slice(&outcome.stdout).map_err(|err| {
        format!("computer-use-linux doctor did not emit JSON readiness output: {err}")
    })?;
    let can_query_windows = doctor
        .pointer("/readiness/can_query_windows")
        .and_then(crate::json::JsonValueAccess::as_bool)
        == Some(true);
    if !can_query_windows {
        let blockers = doctor.pointer("/readiness/blockers").map_or_else(
            || "none reported".to_owned(),
            |value| crate::json::to_string(value).unwrap_or_default(),
        );
        let hint = doctor
            .pointer("/readiness/recommended_next_step")
            .and_then(|value| value.as_str())
            .unwrap_or("run 'computer-use-linux setup'");
        return Err(format!(
            "computer-use-linux cannot query windows (blockers: {blockers}); {hint}"
        ));
    }
    Ok(())
}

fn wait_for_window(
    recorder: &mut TargetRecorder,
    computer_use: &Path,
    app: &mut ChildGuard,
    pid: u32,
) -> Result<WindowInfo, String> {
    let started = Instant::now();
    let mut last_error = "no window observed yet".to_owned();
    while started.elapsed() < WINDOW_WAIT {
        if let Some(status) = app.try_wait()? {
            return Err(format!(
                "fastconv-cosmic exited early ({status}); stderr: {}; stdout: {}",
                app.stderr_tail(),
                app.stdout_tail()
            ));
        }
        let spec = CommandSpec::new(computer_use)
            .arg("windows")
            .deadline(Duration::from_secs(15));
        match process::run_command(&spec) {
            Ok(outcome) if outcome.success() => {
                match crate::json::parse::<WindowsPayload>(&outcome.stdout) {
                    Ok(payload) => {
                        if let Some(window) = find_app_window(&payload, pid) {
                            let size = window.bounds.map_or_else(
                                || "unknown size".to_owned(),
                                |bounds| format!("{}x{}", bounds.width, bounds.height),
                            );
                            recorder.record_pass(
                                "linux: GUI window appeared",
                                started.elapsed(),
                                format!(
                                    "title '{}', {size}",
                                    window.title.as_deref().unwrap_or("")
                                ),
                            );
                            return Ok(window.clone());
                        }
                        last_error = format!(
                            "no window for pid {pid} with 'fastconv' in the title and at least {MIN_WINDOW_WIDTH}x{MIN_WINDOW_HEIGHT} yet"
                        );
                    }
                    Err(err) => {
                        last_error =
                            format!("computer-use-linux windows returned invalid JSON: {err}");
                    }
                }
            }
            Ok(outcome) => last_error = outcome.failure_summary("computer-use-linux windows"),
            Err(err) => last_error = err,
        }
        thread::sleep(WINDOW_POLL);
    }
    recorder.record_failure(
        "linux: GUI window appeared",
        started.elapsed(),
        last_error.clone(),
    );
    Err(format!(
        "fastconv-cosmic window did not appear within {}s: {last_error}",
        WINDOW_WAIT.as_secs()
    ))
}

fn check_screenshot(recorder: &mut TargetRecorder, path: &Path, kind: &str) -> Result<(), String> {
    let stats = visual::check_png_file(path, visual::MIN_WIDTH, visual::MIN_HEIGHT)?;
    recorder.record_screenshot(ScreenshotRecord {
        kind: kind.to_owned(),
        path: path.display().to_string(),
        stats,
    });
    Ok(())
}

/// Text payloads of an MCP tool result, parsed as JSON when possible.
fn tool_payloads(result: &Value) -> Vec<Value> {
    let mut payloads = Vec::new();
    if let Some(items) = result.get("content").and_then(|value| value.as_array()) {
        for item in items {
            if let Some(text) = item.get("text").and_then(|value| value.as_str())
                && let Ok(value) = crate::json::from_str(text)
            {
                payloads.push(value);
            }
        }
    }
    payloads.push(result.clone());
    payloads
}

/// A non-null, non-empty `screenshot_error` anywhere in the tool payload.
fn screenshot_error(result: &Value) -> Option<String> {
    tool_payloads(result)
        .iter()
        .find_map(|payload| match payload.get("screenshot_error") {
            None | Some(Value::Null) => None,
            Some(Value::String(text)) if text.is_empty() => None,
            Some(error) => Some(crate::json::to_string(error).unwrap_or_default()),
        })
}

fn drive_mcp(
    recorder: &mut TargetRecorder,
    artifacts: &Path,
    computer_use: &Path,
    app: &mut ChildGuard,
    pid: u32,
) -> Result<(), String> {
    let initial_path = artifacts.join("linux-initial.png");
    let post_input_path = artifacts.join("linux-post-input.png");
    // computer-use-linux refuses to overwrite existing screenshot files.
    for path in [&initial_path, &post_input_path] {
        match fs::remove_file(path) {
            Ok(()) => {}
            Err(err) if err.kind() == ErrorKind::NotFound => {}
            Err(err) => {
                return Err(format!(
                    "failed to remove stale screenshot '{}': {err}",
                    path.display()
                ));
            }
        }
    }
    let initial_arg = path_str(&initial_path)?;
    let post_input_arg = path_str(&post_input_path)?;

    let mut mcp = McpClient::spawn(
        &CommandSpec::new(computer_use)
            .arg("mcp")
            .deadline(Duration::from_secs(60)),
    )?;
    if let Err(err) = mcp.initialize() {
        return Err(format!(
            "MCP initialize failed: {err}; server stderr: {}",
            mcp.stderr_tail()
        ));
    }

    let activate_started = Instant::now();
    mcp.call_tool("activate_window", &json!({ "pid": pid }))?;
    let screenshot = mcp.call_tool(
        "screenshot",
        &json!({
            "pid": pid,
            "raise_window": true,
            "format": "png",
            "screenshot_file_path": initial_arg,
        }),
    )?;
    if let Some(err) = screenshot_error(&screenshot) {
        return Err(format!("MCP screenshot reported screenshot_error: {err}"));
    }
    check_screenshot(recorder, &initial_path, "linux-initial")?;
    recorder.record_pass(
        "linux: MCP activate_window + screenshot",
        activate_started.elapsed(),
        initial_path.display().to_string(),
    );

    let input_started = Instant::now();
    let pressed = mcp.call_tool(
        "press_key",
        &json!({
            "pid": pid,
            "key": "Tab",
            "screenshot_after": "window",
            "format": "png",
            "screenshot_file_path": post_input_arg,
        }),
    )?;
    if let Some(err) = screenshot_error(&pressed) {
        return Err(format!(
            "MCP press_key screenshot_after reported screenshot_error: {err}"
        ));
    }
    if let Some(status) = app.try_wait()? {
        return Err(format!(
            "fastconv-cosmic exited after keyboard input ({status}); stderr: {}",
            app.stderr_tail()
        ));
    }
    check_screenshot(recorder, &post_input_path, "linux-post-input")?;
    recorder.record_pass(
        "linux: keyboard input kept the GUI responsive",
        input_started.elapsed(),
        "Tab delivered, process still running".to_owned(),
    );

    drop(mcp);
    Ok(())
}

fn live_check(
    recorder: &mut TargetRecorder,
    artifacts: &Path,
    binary: &Path,
    root: &Path,
) -> Result<(), String> {
    require_display_session()?;
    let computer_use = resolve_computer_use()?;
    check_computer_use(recorder, &computer_use)?;

    let started = Instant::now();
    let mut app = ChildGuard::spawn(
        &CommandSpec::new(binary)
            .cwd(root)
            .deadline(Duration::from_secs(30)),
        "fastconv-cosmic",
    )?;
    let pid = app
        .pid()
        .ok_or_else(|| "fastconv-cosmic was spawned without a pid".to_owned())?;
    recorder.record_pass(
        "linux: fastconv-cosmic launched",
        started.elapsed(),
        format!("pid {pid}"),
    );

    wait_for_window(recorder, &computer_use, &mut app, pid)?;
    drive_mcp(recorder, artifacts, &computer_use, &mut app, pid)?;

    let teardown_started = Instant::now();
    drop(app);
    recorder.record_pass(
        "linux: GUI teardown",
        teardown_started.elapsed(),
        "fastconv-cosmic terminated and reaped".to_owned(),
    );
    Ok(())
}

pub(super) fn verify(
    root: &Path,
    options: &Options,
    artifacts: &Path,
    recorder: &mut TargetRecorder,
) -> Result<(), String> {
    let binary = build_steps(root, recorder)?;
    if !binary.is_file() {
        return Err(format!(
            "expected GUI binary at '{}' after a successful build; check CARGO_TARGET_DIR",
            binary.display()
        ));
    }
    recorder.record_pass(
        "linux: GUI binary exists",
        Duration::ZERO,
        binary.display().to_string(),
    );

    if options.mode.is_build_only() {
        recorder.record_skip(
            "linux: live desktop check",
            "--build-only requested".to_owned(),
        );
        return Ok(());
    }
    live_check(recorder, artifacts, &binary, root)
}

#[cfg(test)]
mod tests {
    use super::{WindowBounds, WindowInfo, WindowsPayload, find_app_window, screenshot_error};
    use crate::json::json;
    use std::path::Path;

    #[test]
    fn screenshot_error_is_only_reported_when_non_empty() {
        let ok = json!({
            "content": [{"type": "text", "text": "{\"ok\":true,\"screenshot_error\":null}"}]
        });
        assert!(screenshot_error(&ok).is_none());
        let empty = json!({
            "content": [{"type": "text", "text": "{\"screenshot_error\":\"\"}"}]
        });
        assert!(screenshot_error(&empty).is_none());
        let failed = json!({
            "content": [{"type": "text", "text": "{\"ok\":true,\"screenshot_error\":\"xwd exited 1\"}"}]
        });
        let error = screenshot_error(&failed).unwrap_or_default();
        assert!(error.contains("xwd exited 1"), "{error}");
    }

    fn payload() -> WindowsPayload {
        WindowsPayload {
            windows: vec![
                WindowInfo {
                    title: Some("Terminal".to_owned()),
                    pid: Some(7),
                    bounds: Some(WindowBounds {
                        width: 1200,
                        height: 800,
                    }),
                },
                WindowInfo {
                    title: Some("FastConv".to_owned()),
                    pid: Some(7),
                    bounds: Some(WindowBounds {
                        width: 1180,
                        height: 740,
                    }),
                },
            ],
        }
    }

    #[test]
    fn finds_the_pid_window_with_fastconv_title_and_size() {
        let payload = payload();
        let found = find_app_window(&payload, 7);
        assert!(found.is_some());
        if let Some(window) = found {
            assert_eq!(window.title.as_deref(), Some("FastConv"));
        }
    }

    #[test]
    fn rejects_wrong_pid_title_or_size() {
        let payload = payload();
        assert!(find_app_window(&payload, 8).is_none());
        let mut small = payload.clone();
        if let Some(window) = small.windows.get_mut(1) {
            window.bounds = Some(WindowBounds {
                width: 400,
                height: 300,
            });
        }
        assert!(find_app_window(&small, 7).is_none());
        let mut wrong_title = payload;
        if let Some(window) = wrong_title.windows.get_mut(1) {
            window.title = Some("Something else".to_owned());
        }
        assert!(find_app_window(&wrong_title, 7).is_none());
    }

    #[test]
    fn cargo_artifact_json_yields_the_executable_path() -> Result<(), String> {
        let line = r#"{"reason":"compiler-artifact","target":{"kind":["bin"],"name":"fastconv-cosmic"},"executable":"/tmp/fastconv-target/debug/fastconv-cosmic"}"#;
        let path =
            crate::nvenc_bench::parse_cargo_executable_from_messages(line, "fastconv-cosmic")
                .ok_or_else(|| "artifact line must be found".to_owned())?;
        assert_eq!(
            path,
            Path::new("/tmp/fastconv-target/debug/fastconv-cosmic")
        );
        Ok(())
    }
}
