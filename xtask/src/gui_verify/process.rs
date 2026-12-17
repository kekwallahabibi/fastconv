//! Deadline-bounded process supervision with capped output capture.
//!
//! Every external command the GUI verification layer runs (cargo, adb,
//! emulator scripts, computer-use-linux, the GUI binaries themselves) goes
//! through this module so a hung child can never block the gate forever and a
//! chatty child can never grow memory without bound.
//!
//! Design:
//! - stdout/stderr are drained by background reader threads into a fixed-size
//!   head+tail ring buffer, so a full pipe never deadlocks the child and the
//!   supervisor keeps the first and last bytes for diagnostics.
//! - the supervisor polls `try_wait` and kills the child at the deadline;
//!   commands marked [`CommandSpec::process_group`] are killed as a whole
//!   process group so build tool descendants (Gradle under a wrapper script)
//!   cannot outlive a timed-out gate.
//! - reader threads are detached after a bounded grace period: a leaked
//!   grandchild holding the pipe open must not keep the gate waiting. The
//!   outcome records whether the capture was complete, separately from the
//!   byte-cap truncation, so callers that parse stdout as data can reject it.
//! - the MCP client reads newline-delimited JSON-RPC frames through a bounded
//!   channel with a per-response deadline and skips notifications/unrelated ids.

use std::collections::VecDeque;
use std::ffi::OsString;
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::json::{JsonValueAccess as _, Value, json};

/// Poll interval while waiting for a child to exit.
pub(crate) const POLL_INTERVAL: Duration = Duration::from_millis(25);
/// How long the supervisor waits for reader threads after the child exited.
const READER_GRACE: Duration = Duration::from_millis(500);
/// Default capture budget per stream (head + tail).
pub(crate) const DEFAULT_CAPTURE_CAP: usize = 64 * 1024;
/// Bounded queue of MCP frames between the reader thread and the client.
const MCP_LINE_QUEUE: usize = 1024;
/// Hard cap for one MCP frame. The server's stdout is untrusted: without a
/// cap a frame that never ends would grow the reader's buffer without bound.
const MAX_MCP_FRAME_BYTES: usize = 8 * 1024 * 1024;
/// Prefix for a synthetic line that carries a reader failure to the client.
const FRAME_ERROR_PREFIX: &str = "mcp-read-error: ";
/// Size of each pipe read.
const READ_CHUNK: usize = 8 * 1024;

/// A fixed-capacity capture buffer that keeps the head and the tail of a
/// stream. It never grows past `cap`, no matter how much data arrives.
#[derive(Debug)]
pub(crate) struct BoundedBuffer {
    cap: usize,
    head: Vec<u8>,
    tail: VecDeque<u8>,
    total: usize,
}

impl BoundedBuffer {
    pub(crate) fn new(cap: usize) -> Self {
        let cap = cap.max(2);
        Self {
            cap,
            head: Vec::new(),
            tail: VecDeque::new(),
            total: 0,
        }
    }

    fn head_cap(&self) -> usize {
        self.cap / 2
    }

    fn tail_cap(&self) -> usize {
        self.cap - self.head_cap()
    }

    pub(crate) fn push(&mut self, chunk: &[u8]) {
        self.total = self.total.saturating_add(chunk.len());
        let head_cap = self.head_cap();
        let mut rest = chunk;
        if self.head.len() < head_cap {
            let take = (head_cap - self.head.len()).min(rest.len());
            self.head.extend_from_slice(&rest[..take]);
            rest = &rest[take..];
        }
        let tail_cap = self.tail_cap();
        if tail_cap == 0 {
            return;
        }
        for &byte in rest {
            if self.tail.len() == tail_cap {
                self.tail.pop_front();
            }
            self.tail.push_back(byte);
        }
    }

    pub(crate) fn total(&self) -> usize {
        self.total
    }

    pub(crate) fn truncated(&self) -> bool {
        self.total > self.cap
    }

    /// Captured bytes in order. When truncated, the middle is missing.
    pub(crate) fn bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.head.len() + self.tail.len());
        out.extend_from_slice(&self.head);
        out.extend(self.tail.iter().copied());
        out
    }

    pub(crate) fn lossy_string(&self) -> String {
        if !self.truncated() {
            // head and tail are contiguous here: decode once so a multi-byte
            // character split at the head/tail boundary survives intact.
            return String::from_utf8_lossy(&self.bytes()).into_owned();
        }
        let head = String::from_utf8_lossy(&self.head);
        let tail_bytes: Vec<u8> = self.tail.iter().copied().collect();
        let tail = String::from_utf8_lossy(&tail_bytes);
        format!(
            "{head}\n... [{} bytes truncated] ...\n{tail}",
            self.total().saturating_sub(self.cap)
        )
    }
}

/// A command invocation with its own hard deadline and capture budget.
#[derive(Debug, Clone)]
pub(crate) struct CommandSpec {
    program: OsString,
    args: Vec<OsString>,
    cwd: Option<PathBuf>,
    env: Vec<(OsString, OsString)>,
    deadline: Duration,
    capture_cap: usize,
    process_group: bool,
}

impl CommandSpec {
    pub(crate) fn new(program: impl Into<OsString>) -> Self {
        Self {
            program: program.into(),
            args: Vec::new(),
            cwd: None,
            env: Vec::new(),
            deadline: Duration::from_secs(300),
            capture_cap: DEFAULT_CAPTURE_CAP,
            process_group: false,
        }
    }

    #[must_use]
    pub(crate) fn arg(mut self, arg: impl Into<OsString>) -> Self {
        self.args.push(arg.into());
        self
    }

    #[must_use]
    pub(crate) fn args<I, S>(mut self, args: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<OsString>,
    {
        self.args.extend(args.into_iter().map(Into::into));
        self
    }

    #[must_use]
    pub(crate) fn cwd(mut self, dir: impl Into<PathBuf>) -> Self {
        self.cwd = Some(dir.into());
        self
    }

    #[must_use]
    pub(crate) fn env(mut self, key: impl Into<OsString>, value: impl Into<OsString>) -> Self {
        self.env.push((key.into(), value.into()));
        self
    }

    #[must_use]
    pub(crate) fn deadline(mut self, deadline: Duration) -> Self {
        self.deadline = deadline;
        self
    }

    #[must_use]
    pub(crate) fn capture_cap(mut self, cap: usize) -> Self {
        self.capture_cap = cap;
        self
    }

    /// Put the child in its own process group so a timeout can stop every
    /// descendant (a wrapper script's build tool), not just the wrapper.
    #[must_use]
    pub(crate) fn process_group(mut self) -> Self {
        self.process_group = true;
        self
    }

    pub(crate) fn args_slice(&self) -> &[OsString] {
        &self.args
    }

    pub(crate) fn display(&self) -> String {
        let mut parts = vec![self.program.to_string_lossy().into_owned()];
        parts.extend(
            self.args
                .iter()
                .map(|arg| arg.to_string_lossy().into_owned()),
        );
        parts.join(" ")
    }
}

/// Whether a captured stream is usable as complete data.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CaptureState {
    /// Reader reached EOF and the byte cap kept everything.
    Complete,
    /// Reader reached EOF but the byte cap dropped the middle.
    Truncated,
    /// A descendant kept the pipe open past the grace period, so bytes may be
    /// missing even though the direct child exited.
    Incomplete,
}

impl CaptureState {
    fn of(readers_finished: bool, truncated: bool) -> Self {
        if truncated {
            Self::Truncated
        } else if readers_finished {
            Self::Complete
        } else {
            Self::Incomplete
        }
    }

    pub(crate) fn is_complete(self) -> bool {
        self == Self::Complete
    }

    pub(crate) fn is_truncated(self) -> bool {
        self == Self::Truncated
    }
}

/// Result of a deadline-bounded command.
#[derive(Debug)]
pub(crate) struct CommandOutcome {
    pub(crate) status: Option<ExitStatus>,
    pub(crate) stdout: Vec<u8>,
    pub(crate) stderr: Vec<u8>,
    pub(crate) stdout_state: CaptureState,
    pub(crate) stderr_state: CaptureState,
    pub(crate) stdout_total: usize,
    pub(crate) stderr_total: usize,
    pub(crate) timed_out: bool,
    pub(crate) duration: Duration,
}

impl CommandOutcome {
    pub(crate) fn success(&self) -> bool {
        !self.timed_out && self.status.is_some_and(|status| status.success())
    }

    pub(crate) fn exit_code(&self) -> Option<i32> {
        self.status.and_then(|status| status.code())
    }

    pub(crate) fn stdout_lossy(&self) -> String {
        String::from_utf8_lossy(&self.stdout).into_owned()
    }

    pub(crate) fn stderr_lossy(&self) -> String {
        String::from_utf8_lossy(&self.stderr).into_owned()
    }

    pub(crate) fn failure_summary(&self, label: &str) -> String {
        let mut summary = if self.timed_out {
            format!("{label} timed out after {} ms", self.duration.as_millis())
        } else {
            match self.exit_code() {
                Some(code) => format!("{label} failed with exit code {code}"),
                None => format!("{label} was terminated by a signal"),
            }
        };
        let stderr = self.stderr_lossy();
        let stderr = stderr.trim();
        if !stderr.is_empty() {
            summary.push_str(": ");
            summary.push_str(&tail_chars(stderr, 1500));
        }
        if self.stderr_state.is_truncated() {
            append_metric(
                &mut summary,
                " [stderr truncated: ",
                self.stderr.len(),
                self.stderr_total,
            );
        } else if self.stderr_state == CaptureState::Incomplete {
            summary.push_str(" [stderr capture incomplete]");
        }
        if self.timed_out {
            let stdout = self.stdout_lossy();
            let stdout = stdout.trim();
            if !stdout.is_empty() {
                summary.push_str(" | stdout: ");
                summary.push_str(&tail_chars(stdout, 600));
            }
            if self.stdout_state.is_truncated() {
                append_metric(
                    &mut summary,
                    " [stdout truncated: ",
                    self.stdout.len(),
                    self.stdout_total,
                );
            }
        }
        summary
    }
}

/// Keep at most `limit` characters from the end of `text`.
pub(crate) fn tail_chars(text: &str, limit: usize) -> String {
    let count = text.chars().count();
    if count <= limit {
        return text.to_owned();
    }
    text.chars().skip(count - limit).collect()
}

fn append_metric(summary: &mut String, prefix: &str, kept: usize, total: usize) {
    summary.push_str(prefix);
    summary.push_str(&kept.to_string());
    summary.push_str(" of ");
    summary.push_str(&total.to_string());
    summary.push_str(" bytes kept]");
}

fn spawn_capture<R>(
    mut reader: R,
    buffer: Arc<Mutex<BoundedBuffer>>,
    finished: Option<Arc<AtomicBool>>,
) where
    R: Read + Send + 'static,
{
    let handle = thread::spawn(move || {
        let mut chunk = [0_u8; READ_CHUNK];
        loop {
            match reader.read(&mut chunk) {
                Ok(0) => break,
                Ok(read) => {
                    if let Ok(mut buffer) = buffer.lock() {
                        buffer.push(&chunk[..read]);
                    }
                }
                Err(err) if err.kind() == ErrorKind::Interrupted => {}
                Err(_) => break,
            }
        }
        if let Some(finished) = finished {
            finished.store(true, Ordering::SeqCst);
        }
    });
    // Detach on purpose: the thread owns the pipe and exits on EOF, but a
    // grandchild could keep the pipe open after we killed the child. Joining
    // would then hang the supervisor, so the deadline wins.
    drop(handle);
}

fn spawn_child(spec: &CommandSpec) -> Result<Child, String> {
    let mut command = Command::new(&spec.program);
    command.args(&spec.args);
    if let Some(cwd) = &spec.cwd {
        command.current_dir(cwd);
    }
    for (key, value) in &spec.env {
        command.env(key, value);
    }
    #[cfg(unix)]
    if spec.process_group {
        use std::os::unix::process::CommandExt;
        // A grouped build that cannot be signalled at its deadline would
        // leave the real build tool running: refuse to start it at all.
        if kill_executable().is_none() {
            return Err(format!(
                "refusing to start '{}' in its own process group: no executable `kill` on PATH to stop the group at the deadline",
                spec.program.to_string_lossy()
            ));
        }
        command.process_group(0);
    }
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|err| {
            format!(
                "failed to launch '{}': {err}",
                spec.program.to_string_lossy()
            )
        })
}

fn collect(buffer: &Arc<Mutex<BoundedBuffer>>) -> (Vec<u8>, bool, usize) {
    match buffer.lock() {
        Ok(buffer) => (buffer.bytes(), buffer.truncated(), buffer.total()),
        Err(_) => (Vec::new(), false, 0),
    }
}

/// Wait for each stream's reader to reach EOF, with one shared grace deadline.
///
/// The streams are tracked separately: a descendant can hold only stderr
/// open, and stdout that already reached EOF must still count as complete.
fn wait_readers(stdout: &AtomicBool, stderr: &AtomicBool) -> (bool, bool) {
    let start = Instant::now();
    loop {
        let stdout_done = stdout.load(Ordering::SeqCst);
        let stderr_done = stderr.load(Ordering::SeqCst);
        if stdout_done && stderr_done {
            return (true, true);
        }
        if start.elapsed() >= READER_GRACE {
            return (stdout_done, stderr_done);
        }
        thread::sleep(Duration::from_millis(10));
    }
}

/// First executable `kill` on PATH.
///
/// `std` has no safe process-group signal API and this workspace forbids
/// `unsafe`, so the supervisor shells out. A shell builtin is not enough:
/// `Command::new("kill")` needs an executable file.
#[cfg(unix)]
fn kill_executable() -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .map(|dir| dir.join("kill"))
        .find(|candidate| super::is_executable(candidate))
}

/// Stop the child's whole process group.
///
/// `Child::kill` only signals the direct child, so a wrapper script's build
/// tool (Gradle under `build-apk.sh`) would keep running after the gate
/// reports a timeout. The child is spawned as a group leader
/// (`process_group(0)`), so the group id equals its pid.
#[cfg(unix)]
fn kill_process_group(child: &Child) -> Result<(), String> {
    let group = format!("-{}", child.id());
    match Command::new("kill").args(["-KILL", "--", &group]).status() {
        Ok(status) if status.success() => Ok(()),
        Ok(status) => Err(format!(
            "kill for process group {group} exited with {status}"
        )),
        Err(err) => Err(format!(
            "failed to launch kill for process group {group}: {err}"
        )),
    }
}

fn wait_with_deadline(
    child: &mut Child,
    deadline: Duration,
    process_group: bool,
) -> Result<(ExitStatus, bool), String> {
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return Ok((status, false)),
            Ok(None) => {}
            Err(err) => {
                let message = format!("failed to poll child process: {err}");
                terminate_child(child);
                return Err(message);
            }
        }
        if start.elapsed() >= deadline {
            #[cfg(unix)]
            let group_cleanup = if process_group {
                kill_process_group(child).err()
            } else {
                None
            };
            #[cfg(not(unix))]
            let group_cleanup: Option<String> = {
                let _ = process_group;
                None
            };
            if let Err(err) = child.kill() {
                // A child that exited between the poll and the kill fails here;
                // the wait below still reaps it and reports the real status.
                eprintln!("warning: failed to kill timed-out child: {err}");
            }
            let reaped = child.wait();
            if let Some(group_error) = group_cleanup {
                // Never report this as an ordinary timeout: the build tool may
                // still be running even though the wrapper is gone.
                return Err(match reaped {
                    Ok(status) => format!(
                        "child exceeded its {deadline:?} deadline ({status}) and its process group could not be stopped: {group_error}"
                    ),
                    Err(wait_err) => format!(
                        "child exceeded its {deadline:?} deadline, its process group could not be stopped ({group_error}), and the child could not be reaped: {wait_err}"
                    ),
                });
            }
            return match reaped {
                Ok(status) => Ok((status, true)),
                Err(err) => Err(format!(
                    "child exceeded its {deadline:?} deadline and could not be reaped: {err}"
                )),
            };
        }
        thread::sleep(POLL_INTERVAL);
    }
}

/// Run `spec`, capturing bounded output and enforcing its deadline.
pub(crate) fn run_command(spec: &CommandSpec) -> Result<CommandOutcome, String> {
    let started = Instant::now();
    let mut child = spawn_child(spec)?;
    let stdout_buffer = Arc::new(Mutex::new(BoundedBuffer::new(spec.capture_cap)));
    let stderr_buffer = Arc::new(Mutex::new(BoundedBuffer::new(spec.capture_cap)));
    let stdout_finished = Arc::new(AtomicBool::new(false));
    let stderr_finished = Arc::new(AtomicBool::new(false));
    if let Some(stdout) = child.stdout.take() {
        spawn_capture(
            stdout,
            Arc::clone(&stdout_buffer),
            Some(Arc::clone(&stdout_finished)),
        );
    }
    if let Some(stderr) = child.stderr.take() {
        spawn_capture(
            stderr,
            Arc::clone(&stderr_buffer),
            Some(Arc::clone(&stderr_finished)),
        );
    }

    let waited = wait_with_deadline(&mut child, spec.deadline, spec.process_group);
    let (stdout_eof, stderr_eof) = wait_readers(&stdout_finished, &stderr_finished);
    let (stdout, stdout_truncated, stdout_total) = collect(&stdout_buffer);
    let (stderr, stderr_truncated, stderr_total) = collect(&stderr_buffer);
    let duration = started.elapsed();
    let (status, timed_out) = waited?;
    Ok(CommandOutcome {
        status: Some(status),
        stdout,
        stderr,
        stdout_state: CaptureState::of(stdout_eof, stdout_truncated),
        stderr_state: CaptureState::of(stderr_eof, stderr_truncated),
        stdout_total,
        stderr_total,
        timed_out,
        duration,
    })
}

/// Terminate and reap a child, reporting (never swallowing) failures.
fn terminate_child(child: &mut Child) {
    match child.try_wait() {
        Ok(Some(_)) => return,
        Ok(None) => {}
        Err(err) => eprintln!("warning: failed to poll supervised child: {err}"),
    }
    if let Err(err) = child.kill() {
        eprintln!("warning: failed to kill supervised child: {err}");
    }
    if let Err(err) = child.wait() {
        eprintln!("warning: failed to reap supervised child: {err}");
    }
}

/// Owns a long-running child (the GUI) and unconditionally tears it down.
pub(crate) struct ChildGuard {
    child: Option<Child>,
    label: String,
    stdout: Arc<Mutex<BoundedBuffer>>,
    stderr: Arc<Mutex<BoundedBuffer>>,
}

impl ChildGuard {
    /// Spawn a long-running child with bounded stdout/stderr capture.
    pub(crate) fn spawn(spec: &CommandSpec, label: &str) -> Result<Self, String> {
        let mut child = spawn_child(spec)?;
        let stdout = Arc::new(Mutex::new(BoundedBuffer::new(spec.capture_cap)));
        let stderr = Arc::new(Mutex::new(BoundedBuffer::new(spec.capture_cap)));
        if let Some(pipe) = child.stdout.take() {
            spawn_capture(pipe, Arc::clone(&stdout), None);
        }
        if let Some(pipe) = child.stderr.take() {
            spawn_capture(pipe, Arc::clone(&stderr), None);
        }
        Ok(Self {
            child: Some(child),
            label: label.to_owned(),
            stdout,
            stderr,
        })
    }

    pub(crate) fn pid(&self) -> Option<u32> {
        self.child.as_ref().map(Child::id)
    }

    /// `Ok(None)` while the child still runs, `Ok(Some(_))` once it exited.
    pub(crate) fn try_wait(&mut self) -> Result<Option<ExitStatus>, String> {
        let child = self
            .child
            .as_mut()
            .ok_or_else(|| format!("{} was already reaped", self.label))?;
        child
            .try_wait()
            .map_err(|err| format!("failed to poll {}: {err}", self.label))
    }

    pub(crate) fn stdout_tail(&self) -> String {
        match self.stdout.lock() {
            Ok(buffer) => buffer.lossy_string(),
            Err(_) => String::new(),
        }
    }

    pub(crate) fn stderr_tail(&self) -> String {
        match self.stderr.lock() {
            Ok(buffer) => buffer.lossy_string(),
            Err(_) => String::new(),
        }
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            terminate_child(&mut child);
        }
    }
}

/// Newline-delimited JSON-RPC client over a child's stdio.
pub(crate) struct McpClient {
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    lines: Receiver<String>,
    stderr: Arc<Mutex<BoundedBuffer>>,
    next_id: u64,
    response_deadline: Duration,
}

impl McpClient {
    pub(crate) fn spawn(spec: &CommandSpec) -> Result<Self, String> {
        let mut command = Command::new(&spec.program);
        command.args(&spec.args);
        if let Some(cwd) = &spec.cwd {
            command.current_dir(cwd);
        }
        for (key, value) in &spec.env {
            command.env(key, value);
        }
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|err| {
                format!(
                    "failed to launch MCP server '{}': {err}",
                    spec.program.to_string_lossy()
                )
            })?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "MCP server stdin is unavailable".to_owned())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "MCP server stdout is unavailable".to_owned())?;
        let stderr_pipe = child
            .stderr
            .take()
            .ok_or_else(|| "MCP server stderr is unavailable".to_owned())?;
        let stderr = Arc::new(Mutex::new(BoundedBuffer::new(DEFAULT_CAPTURE_CAP)));
        spawn_capture(stderr_pipe, Arc::clone(&stderr), None);

        let (sender, lines) = mpsc::sync_channel(MCP_LINE_QUEUE);
        let handle = thread::spawn(move || read_lines(stdout, &sender));
        drop(handle);

        Ok(Self {
            child: Some(child),
            stdin: Some(stdin),
            lines,
            stderr,
            next_id: 1,
            response_deadline: spec.deadline,
        })
    }

    pub(crate) fn initialize(&mut self) -> Result<(), String> {
        let version = env!("CARGO_PKG_VERSION");
        self.request(
            "initialize",
            Some(json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {
                    "name": "fastconv-xtask",
                    "version": version,
                },
            })),
        )?;
        self.notify("notifications/initialized")
    }

    pub(crate) fn call_tool(&mut self, name: &str, arguments: &Value) -> Result<Value, String> {
        let result = self.request(
            "tools/call",
            Some(json!({
                "name": name,
                "arguments": arguments,
            })),
        )?;
        if result
            .get("isError")
            .and_then(crate::json::JsonValueAccess::as_bool)
            == Some(true)
        {
            return Err(format!(
                "MCP tool '{name}' reported an error: {}",
                mcp_error_text(&result)
            ));
        }
        Ok(result)
    }

    fn notify(&mut self, method: &str) -> Result<(), String> {
        let frame = json!({
            "jsonrpc": "2.0",
            "method": method,
        });
        self.write_frame(&frame)
    }

    fn request(&mut self, method: &str, params: Option<Value>) -> Result<Value, String> {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        let mut frame = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
        });
        if let Some(params) = params
            && let Some(object) = frame.as_object_mut()
        {
            object.push(("params".to_owned(), params));
        }
        self.write_frame(&frame)?;
        wait_for_response(&self.lines, id, self.response_deadline)
    }

    fn write_frame(&mut self, frame: &Value) -> Result<(), String> {
        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| "MCP server stdin is closed".to_owned())?;
        let mut line = crate::json::to_string(frame)
            .map_err(|err| format!("failed to encode MCP frame: {err}"))?;
        line.push('\n');
        stdin
            .write_all(line.as_bytes())
            .and_then(|()| stdin.flush())
            .map_err(|err| format!("failed to write MCP frame: {err}"))
    }

    pub(crate) fn stderr_tail(&self) -> String {
        match self.stderr.lock() {
            Ok(buffer) => buffer.lossy_string(),
            Err(_) => String::new(),
        }
    }
}

impl Drop for McpClient {
    fn drop(&mut self) {
        drop(self.stdin.take());
        if let Some(mut child) = self.child.take() {
            terminate_child(&mut child);
        }
    }
}

/// Read one newline-terminated frame, failing once it exceeds `limit` bytes.
///
/// `BufRead::read_until` would grow `line` without bound when the server keeps
/// writing without a newline, so the cap is enforced while reading.
fn read_frame(
    reader: &mut impl BufRead,
    line: &mut Vec<u8>,
    limit: usize,
) -> std::io::Result<usize> {
    line.clear();
    loop {
        let chunk = match reader.fill_buf() {
            Ok(chunk) => chunk,
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        };
        if chunk.is_empty() {
            return Ok(line.len());
        }
        let newline = chunk.iter().position(|byte| *byte == b'\n');
        let take = newline.map_or(chunk.len(), |index| index + 1);
        if line.len().saturating_add(take) > limit {
            return Err(std::io::Error::new(
                ErrorKind::InvalidData,
                format!("MCP frame exceeds {limit} bytes"),
            ));
        }
        line.extend_from_slice(&chunk[..take]);
        reader.consume(take);
        if newline.is_some() {
            return Ok(line.len());
        }
    }
}

fn read_lines(stdout: impl Read, sender: &SyncSender<String>) {
    let mut reader = BufReader::new(stdout);
    let mut line = Vec::new();
    loop {
        match read_frame(&mut reader, &mut line, MAX_MCP_FRAME_BYTES) {
            Ok(0) => break,
            Ok(_) => {
                let text = String::from_utf8_lossy(&line).trim_end().to_owned();
                if sender.send(text).is_err() {
                    break;
                }
            }
            Err(err) => {
                // The client is waiting on a response; tell it why the stream
                // is gone instead of just closing the channel.
                if sender.send(format!("{FRAME_ERROR_PREFIX}{err}")).is_err() {
                    eprintln!("warning: MCP client stopped before the read error was reported");
                }
                break;
            }
        }
    }
}

fn mcp_error_text(result: &Value) -> String {
    let mut texts: Vec<String> = match result.get("content").and_then(|value| value.as_array()) {
        Some(items) => items
            .iter()
            .filter_map(|item| item.get("text").and_then(|value| value.as_str()))
            .map(str::to_owned)
            .collect(),
        None => Vec::new(),
    };
    if texts.is_empty() {
        texts.push(crate::json::to_string(result).unwrap_or_default());
    }
    texts.join(" | ")
}

/// One incoming MCP frame, classified against the id we are waiting for.
#[derive(Debug)]
enum Incoming {
    Response(Value),
    Skip,
}

fn classify_incoming(target_id: u64, line: &str) -> Incoming {
    let Ok(value) = crate::json::from_str(line) else {
        return Incoming::Skip;
    };
    let is_response = value.get("method").is_none();
    if is_response
        && value
            .get("id")
            .and_then(crate::json::JsonValueAccess::as_u64)
            == Some(target_id)
    {
        Incoming::Response(value)
    } else {
        Incoming::Skip
    }
}

/// Wait for the response with `target_id`, skipping notifications, server
/// requests and responses to other ids. Fails at the deadline.
fn wait_for_response(
    lines: &Receiver<String>,
    target_id: u64,
    deadline: Duration,
) -> Result<Value, String> {
    let start = Instant::now();
    loop {
        let Some(remaining) = deadline.checked_sub(start.elapsed()) else {
            return Err(format!(
                "timed out after {} ms waiting for MCP response id {target_id}",
                deadline.as_millis()
            ));
        };
        if remaining.is_zero() {
            return Err(format!(
                "timed out after {} ms waiting for MCP response id {target_id}",
                deadline.as_millis()
            ));
        }
        match lines.recv_timeout(remaining) {
            Ok(line) => {
                if let Some(error) = line.strip_prefix(FRAME_ERROR_PREFIX) {
                    return Err(format!("failed to read MCP output: {error}"));
                }
                if let Incoming::Response(value) = classify_incoming(target_id, &line) {
                    if let Some(error) = value.get("error") {
                        return Err(format!(
                            "MCP error response for id {target_id}: {}",
                            crate::json::to_string(error).unwrap_or_default()
                        ));
                    }
                    return value
                        .get("result")
                        .cloned()
                        .ok_or_else(|| format!("MCP response id {target_id} carries no result"));
                }
            }
            Err(RecvTimeoutError::Timeout) => {
                return Err(format!(
                    "timed out after {} ms waiting for MCP response id {target_id}",
                    deadline.as_millis()
                ));
            }
            Err(RecvTimeoutError::Disconnected) => {
                return Err(format!(
                    "MCP server closed its stdout while waiting for response id {target_id}"
                ));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        BoundedBuffer, CommandSpec, FRAME_ERROR_PREFIX, classify_incoming, read_frame, run_command,
        wait_for_response,
    };
    use crate::json::{JsonValueAccess as _, Value, json};
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    #[test]
    fn bounded_buffer_keeps_small_output_intact() {
        let mut buffer = BoundedBuffer::new(64);
        buffer.push(b"hello ");
        buffer.push(b"world");
        assert!(!buffer.truncated());
        assert_eq!(buffer.bytes(), b"hello world");
        assert_eq!(buffer.lossy_string(), "hello world");
    }

    #[test]
    fn bounded_buffer_keeps_head_and_tail_within_cap() {
        let mut buffer = BoundedBuffer::new(16);
        let chunk: Vec<u8> = (0_u8..=255).collect();
        buffer.push(&chunk);
        assert!(buffer.truncated());
        assert_eq!(buffer.total(), 256);
        let bytes = buffer.bytes();
        assert_eq!(bytes.len(), 16);
        assert_eq!(&bytes[..8], &chunk[..8]);
        assert_eq!(&bytes[8..], &chunk[248..]);
        let text = buffer.lossy_string();
        assert!(text.contains("bytes truncated"), "{text}");
    }

    #[test]
    fn bounded_buffer_never_exceeds_cap_for_many_small_chunks() {
        let mut buffer = BoundedBuffer::new(32);
        for idx in 0..10_000_u32 {
            buffer.push(&idx.to_le_bytes());
        }
        assert!(buffer.bytes().len() <= 32);
        assert!(buffer.truncated());
    }

    #[test]
    fn lossy_string_preserves_a_utf8_char_split_across_head_and_tail() {
        // Exactly four bytes: two land in head and two in tail, splitting the
        // emoji, but the capture is not truncated so it must decode intact.
        let mut buffer = BoundedBuffer::new(4);
        buffer.push("😀".as_bytes());
        assert!(!buffer.truncated());
        assert_eq!(buffer.bytes(), "😀".as_bytes());
        assert_eq!(buffer.lossy_string(), "😀");
    }

    #[test]
    fn read_frame_returns_a_complete_line_and_rejects_an_endless_one() -> Result<(), String> {
        let mut reader = std::io::BufReader::new(std::io::Cursor::new(b"abc\nrest".to_vec()));
        let mut line = Vec::new();
        assert_eq!(
            read_frame(&mut reader, &mut line, 16).map_err(|e| e.to_string())?,
            4
        );
        assert_eq!(line, b"abc\n");

        let mut endless = std::io::BufReader::new(std::io::Cursor::new(vec![b'x'; 64]));
        let error = read_frame(&mut endless, &mut line, 16).err();
        assert!(error.is_some(), "an endless frame must be rejected");
        Ok(())
    }

    #[test]
    fn mcp_wait_reports_a_frame_read_error() {
        let (sender, receiver) = mpsc::channel();
        let message = format!("{FRAME_ERROR_PREFIX}MCP frame exceeds 16 bytes");
        sender.send(message).ok();
        let error = wait_for_response(&receiver, 1, Duration::from_secs(1)).err();
        assert!(
            error
                .as_ref()
                .is_some_and(|error| error.contains("exceeds 16 bytes")),
            "{error:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn command_captures_output_and_exit_code() -> Result<(), String> {
        let spec = CommandSpec::new("sh")
            .arg("-c")
            .arg("printf hello; printf oops >&2; exit 3")
            .deadline(Duration::from_secs(10));
        let outcome = run_command(&spec)?;
        assert!(!outcome.success());
        assert_eq!(outcome.exit_code(), Some(3));
        assert_eq!(outcome.stdout_lossy(), "hello");
        assert_eq!(outcome.stderr_lossy(), "oops");
        assert!(!outcome.timed_out);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn command_is_killed_at_its_deadline() -> Result<(), String> {
        let started = Instant::now();
        let spec = CommandSpec::new("sh")
            .arg("-c")
            .arg("exec sleep 30")
            .deadline(Duration::from_millis(300));
        let outcome = run_command(&spec)?;
        assert!(outcome.timed_out, "deadline must trip");
        assert!(started.elapsed() < Duration::from_secs(10));
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn command_capture_is_bounded_for_noisy_children() -> Result<(), String> {
        let spec = CommandSpec::new("sh")
            .arg("-c")
            .arg("i=0; while [ $i -lt 5000 ]; do echo 0123456789; i=$((i+1)); done")
            .capture_cap(1024)
            .deadline(Duration::from_secs(20));
        let outcome = run_command(&spec)?;
        assert!(outcome.success());
        assert!(outcome.stdout_state.is_truncated());
        assert!(outcome.stdout.len() <= 1024);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn command_reports_spawn_failures() {
        let spec = CommandSpec::new("fastconv-definitely-not-a-real-binary");
        let error = run_command(&spec).err();
        assert!(error.is_some());
        if let Some(error) = error {
            assert!(error.contains("failed to launch"), "{error}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn command_reports_incomplete_capture_when_a_descendant_holds_the_pipe() -> Result<(), String> {
        let spec = CommandSpec::new("sh")
            .arg("-c")
            .arg("printf before; (sleep 3; printf after) & exit 0")
            .deadline(Duration::from_secs(10));
        let outcome = run_command(&spec)?;
        assert!(outcome.success());
        assert_eq!(outcome.stdout_lossy(), "before");
        assert!(!outcome.stdout_state.is_complete());
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn complete_stdout_stays_complete_when_only_stderr_is_held_open() -> Result<(), String> {
        // The descendant inherits stderr but its stdout goes to /dev/null, so
        // the stdout reader reaches EOF immediately.
        let spec = CommandSpec::new("sh")
            .arg("-c")
            .arg("printf payload; (sleep 3; printf late >&2) >/dev/null & exit 0")
            .deadline(Duration::from_secs(10));
        let outcome = run_command(&spec)?;
        assert!(outcome.success());
        assert_eq!(outcome.stdout_lossy(), "payload");
        assert!(outcome.stdout_state.is_complete());
        assert!(!outcome.stderr_state.is_complete());
        Ok(())
    }

    /// Process state from `/proc/<pid>/stat`, or `None` when the entry is gone.
    #[cfg(target_os = "linux")]
    fn proc_state(pid: &str) -> Option<char> {
        let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
        // The command name is parenthesized and may itself contain spaces or
        // parentheses, so split at the last ')'.
        let (_, rest) = stat.rsplit_once(')')?;
        rest.trim_start().chars().next()
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn timed_out_process_group_also_stops_descendants() -> Result<(), String> {
        let dir = std::env::temp_dir().join(format!(
            "fastconv-xtask-process-group-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).map_err(|err| err.to_string())?;
        let pid_file = dir.join("sleep.pid");
        let spec = CommandSpec::new("sh")
            .arg("-c")
            .arg(format!(
                "sleep 30 & echo $! > '{}'; wait",
                pid_file.display()
            ))
            .process_group()
            .deadline(Duration::from_millis(500));
        let outcome = run_command(&spec)?;
        assert!(outcome.timed_out);
        let pid = std::fs::read_to_string(&pid_file)
            .map_err(|err| format!("sleep pid file missing: {err}"))?;
        let pid = pid.trim();
        let started = Instant::now();
        // A container can leave the killed descendant as an unreaped zombie;
        // that still proves it was terminated.
        while !matches!(proc_state(pid), None | Some('Z'))
            && started.elapsed() < Duration::from_secs(5)
        {
            std::thread::sleep(Duration::from_millis(50));
        }
        let state = proc_state(pid);
        std::fs::remove_dir_all(&dir).ok();
        assert!(
            matches!(state, None | Some('Z')),
            "descendant {pid} was not terminated by the process-group kill (state {state:?})"
        );
        Ok(())
    }

    #[test]
    fn mcp_matching_skips_notifications_and_foreign_ids() -> Result<(), String> {
        let notification = r#"{"jsonrpc":"2.0","method":"notifications/message","params":{}}"#;
        assert!(matches!(
            classify_incoming(7, notification),
            super::Incoming::Skip
        ));
        let foreign = r#"{"jsonrpc":"2.0","id":3,"result":{}}"#;
        assert!(matches!(
            classify_incoming(7, foreign),
            super::Incoming::Skip
        ));
        let noise = "not json at all";
        assert!(matches!(classify_incoming(7, noise), super::Incoming::Skip));
        let matching = r#"{"jsonrpc":"2.0","id":7,"result":{"ok":true}}"#;
        match classify_incoming(7, matching) {
            super::Incoming::Response(value) => {
                assert_eq!(value.get("result"), Some(&json!({"ok": true})));
            }
            super::Incoming::Skip => return Err("matching response must be selected".to_owned()),
        }
        Ok(())
    }

    #[test]
    fn mcp_wait_skips_noise_then_returns_matching_response() -> Result<(), String> {
        let (sender, receiver) = mpsc::channel();
        sender
            .send(r#"{"jsonrpc":"2.0","method":"notifications/progress"}"#.to_owned())
            .map_err(|err| err.to_string())?;
        sender
            .send(r#"{"jsonrpc":"2.0","id":1,"result":{"other":true}}"#.to_owned())
            .map_err(|err| err.to_string())?;
        sender
            .send(r#"{"jsonrpc":"2.0","id":2,"result":{"wanted":true}}"#.to_owned())
            .map_err(|err| err.to_string())?;
        let value: Value = wait_for_response(&receiver, 2, Duration::from_secs(5))?;
        assert_eq!(value, json!({"wanted": true}));
        Ok(())
    }

    #[test]
    fn mcp_wait_fails_at_the_deadline_without_a_response() {
        let (sender, receiver) = mpsc::channel::<String>();
        let started = Instant::now();
        let error = wait_for_response(&receiver, 5, Duration::from_millis(150)).err();
        assert!(error.is_some());
        assert!(started.elapsed() < Duration::from_secs(5));
        drop(sender);
    }

    #[test]
    fn mcp_wait_reports_a_closed_server() {
        let (sender, receiver) = mpsc::channel::<String>();
        drop(sender);
        let error = wait_for_response(&receiver, 5, Duration::from_secs(5)).err();
        assert!(error.is_some());
        if let Some(error) = error {
            assert!(error.contains("closed"), "{error}");
        }
    }
}
