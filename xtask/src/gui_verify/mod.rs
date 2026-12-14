//! `cargo xtask verify-gui`: build and live verification for both fastconv
//! GUIs (Linux COSMIC desktop and Android).
//!
//! Every external process runs through [`process`] with a hard deadline and
//! capped output capture. The structured report is written atomically to
//! `<artifacts-dir>/gui-verify-report.json`.
//!
//! NVENC is deliberately never enabled here: this gate must pass on machines
//! without an NVIDIA GPU, so no step passes `--features nvenc` and the report
//! always records `nvenc_tested: false`.

mod android;
mod linux;
mod process;
mod ui_xml;
mod visual;
mod zip_listing;

use std::env;
use std::ffi::OsStr;
use std::fs;
use std::io::{ErrorKind, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::Serialize;

use process::{CommandOutcome, CommandSpec, tail_chars};

/// Android application id used for adb commands and crash association.
pub(crate) const APP_PACKAGE: &str = "com.fastconv.Fastconv";
/// Fully qualified launcher activity.
pub(crate) const MAIN_ACTIVITY: &str = "com.fastconv.Fastconv/com.fastconv.android.MainActivity";

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Target {
    Linux,
    Android,
}

impl Target {
    fn as_str(self) -> &'static str {
        match self {
            Self::Linux => "linux",
            Self::Android => "android",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Mode {
    Full,
    BuildOnly,
}

impl Mode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::BuildOnly => "build-only",
        }
    }

    pub(crate) fn is_build_only(self) -> bool {
        self == Self::BuildOnly
    }
}

#[derive(Debug)]
pub(crate) struct Options {
    pub(crate) targets: Vec<Target>,
    pub(crate) mode: Mode,
    pub(crate) keep_emulator: bool,
    pub(crate) artifacts_dir: Option<PathBuf>,
}

#[derive(Debug)]
enum Parsed {
    Run(Options),
    Help,
}

fn push_target(targets: &mut Vec<Target>, target: Target) {
    if !targets.contains(&target) {
        targets.push(target);
    }
}

fn parse_args(args: &[String]) -> Result<Parsed, String> {
    let mut targets = Vec::new();
    let mut mode = Mode::Full;
    let mut keep_emulator = false;
    let mut artifacts_dir = None;
    let mut index = 0_usize;
    while index < args.len() {
        let arg = args[index].as_str();
        match arg {
            "-h" | "--help" => return Ok(Parsed::Help),
            "--linux" => push_target(&mut targets, Target::Linux),
            "--android" => push_target(&mut targets, Target::Android),
            "--build-only" => mode = Mode::BuildOnly,
            "--keep-emulator" => keep_emulator = true,
            "--artifacts-dir" => {
                index += 1;
                let value = args
                    .get(index)
                    .ok_or_else(|| "--artifacts-dir needs a value".to_owned())?;
                artifacts_dir = Some(PathBuf::from(value));
            }
            _ => {
                if let Some(value) = arg.strip_prefix("--artifacts-dir=") {
                    if value.is_empty() {
                        return Err("--artifacts-dir needs a value".to_owned());
                    }
                    artifacts_dir = Some(PathBuf::from(value));
                } else {
                    return Err(format!("unknown verify-gui flag '{arg}'"));
                }
            }
        }
        index += 1;
    }
    if targets.is_empty() {
        targets = vec![Target::Linux, Target::Android];
    }
    targets.sort_unstable();
    Ok(Parsed::Run(Options {
        targets,
        mode,
        keep_emulator,
        artifacts_dir,
    }))
}

pub(crate) fn print_help() {
    println!("Verify the fastconv GUIs (Linux COSMIC and Android).");
    println!();
    println!("Usage:");
    println!(
        "  cargo xtask verify-gui [--linux] [--android] [--build-only] [--keep-emulator] [--artifacts-dir <PATH>]"
    );
    println!();
    println!("Targets (default: both):");
    println!("  --linux                      Verify apps/linux-cosmic only");
    println!("  --android                    Verify apps/android (plus crates/ffi) only");
    println!();
    println!("Modes:");
    println!(
        "  --build-only                 Run build/lint/unit/artifact checks only; skip live desktop and emulator checks"
    );
    println!(
        "  --keep-emulator              Leave the Android emulator running when verify-gui booted it"
    );
    println!();
    println!("Output:");
    println!(
        "  --artifacts-dir <PATH>       Directory for screenshots, UI XML dumps and gui-verify-report.json"
    );
    println!("                               (default: target/gui-verify/<unix-timestamp>/)");
    println!("  -h, --help                   Show this help");
    println!();
    println!("NVENC is never enabled: the GUI gate runs without an NVIDIA GPU.");
}

pub(crate) fn run(root: &Path, args: &[String]) -> Result<(), String> {
    match parse_args(args)? {
        Parsed::Help => {
            print_help();
            Ok(())
        }
        Parsed::Run(options) => execute(root, &options),
    }
}

fn execute(root: &Path, options: &Options) -> Result<(), String> {
    let artifacts = resolve_artifacts_dir(root, options)?;
    fs::create_dir_all(&artifacts).map_err(|err| {
        format!(
            "failed to create artifacts directory '{}': {err}",
            artifacts.display()
        )
    })?;
    println!("==> GUI verification artifacts: {}", artifacts.display());

    let mut target_reports = Vec::new();
    for &target in &options.targets {
        println!("==> target: {}", target.as_str());
        target_reports.push(verify_target(target, root, options, &artifacts));
    }

    let failures: Vec<String> = target_reports
        .iter()
        .filter(|report| report.status == StepStatus::Failed)
        .map(|report| {
            format!(
                "{}: {}",
                report.target.as_str(),
                report.error.as_deref().unwrap_or("verification failed")
            )
        })
        .collect();
    let overall_status = if failures.is_empty() {
        StepStatus::Passed
    } else {
        StepStatus::Failed
    };

    let report = GuiVerifyReport {
        schema_version: 1,
        generated_at_unix: unix_timestamp()?,
        repo_root: root.display().to_string(),
        mode: options.mode.as_str(),
        targets_requested: options.targets.clone(),
        nvenc_tested: false,
        overall_status,
        targets: target_reports,
    };
    let report_path = artifacts.join("gui-verify-report.json");
    let json = serde_json::to_vec_pretty(&report)
        .map_err(|err| format!("failed to serialize the GUI verification report: {err}"))?;
    atomic_write(&report_path, &json)?;
    println!("==> gui-verify report: {}", report_path.display());

    if failures.is_empty() {
        println!("==> verify-gui passed");
        Ok(())
    } else {
        Err(failures.join("; "))
    }
}

fn verify_target(target: Target, root: &Path, options: &Options, artifacts: &Path) -> TargetReport {
    let mut recorder = TargetRecorder::new(target);
    let result = match target {
        Target::Linux => linux::verify(root, options, artifacts, &mut recorder),
        Target::Android => android::verify(root, options, artifacts, &mut recorder),
    };
    if let Err(err) = result {
        recorder.mark_failed(err);
    }
    recorder.finish()
}

#[cfg(unix)]
pub(crate) fn is_executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    path.is_file()
        && path
            .metadata()
            .is_ok_and(|meta| meta.permissions().mode() & 0o111 != 0)
}

#[cfg(not(unix))]
pub(crate) fn is_executable(path: &Path) -> bool {
    path.is_file()
}

/// First executable named `program` on PATH.
pub(crate) fn find_on_path(program: &str) -> Option<PathBuf> {
    let path = env::var_os("PATH")?;
    env::split_paths(&path)
        .map(|dir| dir.join(program))
        .find(|candidate| is_executable(candidate))
}

fn resolve_artifacts_dir(root: &Path, options: &Options) -> Result<PathBuf, String> {
    if let Some(dir) = &options.artifacts_dir {
        if dir.is_absolute() {
            return Ok(dir.clone());
        }
        let cwd = env::current_dir()
            .map_err(|err| format!("failed to resolve the current directory: {err}"))?;
        return Ok(cwd.join(dir));
    }
    Ok(root
        .join("target")
        .join("gui-verify")
        .join(unix_timestamp()?.to_string()))
}

fn unix_timestamp() -> Result<u64, String> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .map_err(|err| format!("system clock is before the unix epoch: {err}"))
}

/// Convert an artifact path to a UTF-8 string for JSON-RPC/adb arguments.
pub(crate) fn path_str(path: &Path) -> Result<String, String> {
    path.to_str().map(str::to_owned).ok_or_else(|| {
        format!(
            "artifact path '{}' is not valid UTF-8; pass a UTF-8 --artifacts-dir",
            path.display()
        )
    })
}

/// Monotonic suffix so concurrent writers never stage on the same temp name.
static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// Exclusively create a private staging file next to the destination.
fn create_staging_file(parent: &Path, file_name: &OsStr) -> Result<(PathBuf, fs::File), String> {
    for _ in 0..1024 {
        let sequence = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let mut temp_name = file_name.to_os_string();
        temp_name.push(format!(".tmp-{}-{sequence}", std::process::id()));
        let temp_path = parent.join(temp_name);
        let mut options = fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        match options.open(&temp_path) {
            Ok(file) => return Ok((temp_path, file)),
            Err(err) if err.kind() == ErrorKind::AlreadyExists => {}
            Err(err) => {
                return Err(format!("failed to create '{}': {err}", temp_path.display()));
            }
        }
    }
    Err(format!(
        "failed to stage a unique temporary file next to '{}'",
        parent.join(file_name).display()
    ))
}

/// Write `bytes` to `path` atomically (exclusive same-directory temp + rename).
pub(crate) fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let parent = path
        .parent()
        .ok_or_else(|| format!("'{}' has no parent directory", path.display()))?;
    fs::create_dir_all(parent)
        .map_err(|err| format!("failed to create '{}': {err}", parent.display()))?;
    let file_name = path
        .file_name()
        .ok_or_else(|| format!("'{}' has no file name", path.display()))?;
    let (temp_path, mut file) = create_staging_file(parent, file_name)?;
    let write_result = file
        .write_all(bytes)
        .and_then(|()| file.sync_all())
        .map_err(|err| format!("failed to write '{}': {err}", temp_path.display()));
    drop(file);
    if let Err(err) = write_result {
        if let Err(remove_err) = fs::remove_file(&temp_path) {
            eprintln!(
                "warning: failed to remove temporary file '{}': {remove_err}",
                temp_path.display()
            );
        }
        return Err(err);
    }
    fs::rename(&temp_path, path).map_err(|err| {
        format!(
            "failed to move '{}' into place at '{}': {err}",
            temp_path.display(),
            path.display()
        )
    })
}

/// `verify-gui` must never enable the NVENC feature: this machine class has no
/// NVIDIA GPU, so an NVENC-enabled step would fail for the wrong reason.
pub(crate) fn guard_no_nvenc(spec: &CommandSpec) -> Result<(), String> {
    if spec
        .args_slice()
        .iter()
        .any(|arg| arg.to_string_lossy().to_ascii_lowercase().contains("nvenc"))
    {
        return Err(format!(
            "refusing to run '{}': verify-gui must never enable NVENC",
            spec.display()
        ));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum StepStatus {
    Passed,
    Failed,
    Skipped,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct StepRecord {
    name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    command: Option<String>,
    status: StepStatus,
    duration_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    exit_code: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    detail: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stdout_tail: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stderr_tail: Option<String>,
}

fn duration_millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

fn non_empty_tail(text: &str, limit: usize) -> Option<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(tail_chars(trimmed, limit))
    }
}

impl StepRecord {
    fn passed(name: &str, duration: Duration, detail: Option<String>) -> Self {
        Self {
            name: name.to_owned(),
            command: None,
            status: StepStatus::Passed,
            duration_ms: duration_millis(duration),
            exit_code: None,
            detail,
            stdout_tail: None,
            stderr_tail: None,
        }
    }

    fn failed(name: &str, duration: Duration, detail: String) -> Self {
        Self {
            name: name.to_owned(),
            command: None,
            status: StepStatus::Failed,
            duration_ms: duration_millis(duration),
            exit_code: None,
            detail: Some(detail),
            stdout_tail: None,
            stderr_tail: None,
        }
    }

    fn skipped(name: &str, detail: String) -> Self {
        Self {
            name: name.to_owned(),
            command: None,
            status: StepStatus::Skipped,
            duration_ms: 0,
            exit_code: None,
            detail: Some(detail),
            stdout_tail: None,
            stderr_tail: None,
        }
    }

    fn from_outcome(name: &str, command: String, outcome: &CommandOutcome) -> Self {
        let success = outcome.success();
        Self {
            name: name.to_owned(),
            command: Some(command),
            status: if success {
                StepStatus::Passed
            } else {
                StepStatus::Failed
            },
            duration_ms: duration_millis(outcome.duration),
            exit_code: outcome.exit_code(),
            detail: if success {
                None
            } else {
                Some(outcome.failure_summary(name))
            },
            stdout_tail: if success {
                None
            } else {
                non_empty_tail(&outcome.stdout_lossy(), 1200)
            },
            stderr_tail: if success {
                None
            } else {
                non_empty_tail(&outcome.stderr_lossy(), 1200)
            },
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct ScreenshotRecord {
    pub(crate) kind: String,
    pub(crate) path: String,
    #[serde(flatten)]
    pub(crate) stats: visual::PixelStats,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct TargetReport {
    target: Target,
    status: StepStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    steps: Vec<StepRecord>,
    screenshots: Vec<ScreenshotRecord>,
}

#[derive(Debug, Serialize)]
struct GuiVerifyReport {
    schema_version: u32,
    generated_at_unix: u64,
    repo_root: String,
    mode: &'static str,
    targets_requested: Vec<Target>,
    nvenc_tested: bool,
    overall_status: StepStatus,
    targets: Vec<TargetReport>,
}

/// Accumulates one target's steps and screenshots, then computes its status.
pub(crate) struct TargetRecorder {
    report: TargetReport,
}

impl TargetRecorder {
    fn new(target: Target) -> Self {
        Self {
            report: TargetReport {
                target,
                status: StepStatus::Passed,
                error: None,
                steps: Vec::new(),
                screenshots: Vec::new(),
            },
        }
    }

    /// Run one deadline-bounded command and record it. Fails the step and the
    /// target when the command fails, times out or cannot be launched.
    pub(crate) fn run_command(
        &mut self,
        name: &str,
        spec: &CommandSpec,
    ) -> Result<CommandOutcome, String> {
        guard_no_nvenc(spec)?;
        let command = spec.display();
        println!("==> {name}");
        println!("    $ {command}");
        match process::run_command(spec) {
            Ok(outcome) => {
                let record = StepRecord::from_outcome(name, command, &outcome);
                let failure = (!outcome.success()).then(|| outcome.failure_summary(name));
                self.report.steps.push(record);
                match failure {
                    Some(failure) => Err(failure),
                    None => Ok(outcome),
                }
            }
            Err(err) => {
                self.report
                    .steps
                    .push(StepRecord::failed(name, Duration::ZERO, err.clone()));
                Err(err)
            }
        }
    }

    pub(crate) fn record_pass(&mut self, name: &str, duration: Duration, detail: String) {
        println!("==> {name}: {detail}");
        self.report
            .steps
            .push(StepRecord::passed(name, duration, Some(detail)));
    }

    pub(crate) fn record_failure(&mut self, name: &str, duration: Duration, detail: String) {
        eprintln!("==> {name}: {detail}");
        self.report
            .steps
            .push(StepRecord::failed(name, duration, detail));
    }

    pub(crate) fn record_skip(&mut self, name: &str, detail: String) {
        println!("==> {name}: skipped ({detail})");
        self.report.steps.push(StepRecord::skipped(name, detail));
    }

    pub(crate) fn record_screenshot(&mut self, screenshot: ScreenshotRecord) {
        println!(
            "==> screenshot {}: {}x{} ({} buckets, luma sd {:.2})",
            screenshot.kind,
            screenshot.stats.width,
            screenshot.stats.height,
            screenshot.stats.distinct_color_buckets,
            screenshot.stats.luma_stddev
        );
        self.report.screenshots.push(screenshot);
    }

    pub(crate) fn mark_failed(&mut self, error: String) {
        self.report.status = StepStatus::Failed;
        self.report.error = Some(error);
    }

    fn finish(mut self) -> TargetReport {
        if self.report.error.is_some()
            || self
                .report
                .steps
                .iter()
                .any(|step| step.status == StepStatus::Failed)
        {
            self.report.status = StepStatus::Failed;
        }
        self.report
    }
}

#[cfg(test)]
mod tests {
    use super::{
        GuiVerifyReport, Mode, Options, Parsed, StepStatus, Target, guard_no_nvenc, parse_args,
    };
    use crate::gui_verify::process::CommandSpec;

    fn args(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    fn options(values: &[&str]) -> Result<Options, String> {
        match parse_args(&args(values))? {
            Parsed::Run(options) => Ok(options),
            Parsed::Help => Err("expected options, got help".to_owned()),
        }
    }

    #[test]
    fn defaults_to_both_targets_in_full_mode() -> Result<(), String> {
        let options = options(&[])?;
        assert_eq!(options.targets, vec![Target::Linux, Target::Android]);
        assert_eq!(options.mode, Mode::Full);
        assert!(!options.keep_emulator);
        assert!(options.artifacts_dir.is_none());
        Ok(())
    }

    #[test]
    fn flags_are_composable_in_any_order() -> Result<(), String> {
        let options = options(&[
            "--build-only",
            "--android",
            "--keep-emulator",
            "--linux",
            "--android",
        ])?;
        assert_eq!(options.targets, vec![Target::Linux, Target::Android]);
        assert_eq!(options.mode, Mode::BuildOnly);
        assert!(options.keep_emulator);
        Ok(())
    }

    #[test]
    fn artifacts_dir_supports_both_spellings() -> Result<(), String> {
        let space = options(&["--artifacts-dir", "/tmp/a"])?;
        assert_eq!(
            space.artifacts_dir.as_deref(),
            Some(std::path::Path::new("/tmp/a"))
        );
        let equals = options(&["--artifacts-dir=/tmp/b"])?;
        assert_eq!(
            equals.artifacts_dir.as_deref(),
            Some(std::path::Path::new("/tmp/b"))
        );
        Ok(())
    }

    #[test]
    fn help_flag_wins() -> Result<(), String> {
        for flag in ["-h", "--help"] {
            match parse_args(&args(&["--linux", flag]))? {
                Parsed::Help => {}
                Parsed::Run(_) => return Err("help must win over target flags".to_owned()),
            }
        }
        Ok(())
    }

    #[test]
    fn unknown_flags_and_missing_values_are_errors() {
        assert!(parse_args(&args(&["--nope"])).is_err());
        assert!(parse_args(&args(&["--artifacts-dir"])).is_err());
        assert!(parse_args(&args(&["--artifacts-dir="])).is_err());
    }

    #[test]
    fn nvenc_commands_are_rejected() {
        let forbidden = CommandSpec::new("cargo")
            .arg("build")
            .arg("--features")
            .arg("nvenc");
        assert!(guard_no_nvenc(&forbidden).is_err());
        let allowed = CommandSpec::new("cargo")
            .arg("build")
            .arg("--manifest-path")
            .arg("apps/linux-cosmic/Cargo.toml");
        assert!(guard_no_nvenc(&allowed).is_ok());
    }

    #[test]
    fn report_records_that_nvenc_was_not_tested() -> Result<(), String> {
        let report = GuiVerifyReport {
            schema_version: 1,
            generated_at_unix: 0,
            repo_root: "/repo".to_owned(),
            mode: "build-only",
            targets_requested: vec![Target::Linux],
            nvenc_tested: false,
            overall_status: StepStatus::Passed,
            targets: Vec::new(),
        };
        let json = serde_json::to_string(&report).map_err(|err| err.to_string())?;
        assert!(json.contains("\"nvenc_tested\":false"), "{json}");
        Ok(())
    }

    #[test]
    fn atomic_write_replaces_the_destination() -> Result<(), String> {
        let dir =
            std::env::temp_dir().join(format!("fastconv-xtask-atomic-{}", std::process::id()));
        let path = dir.join("report.json");
        super::atomic_write(&path, b"first")?;
        super::atomic_write(&path, b"second")?;
        let contents = std::fs::read(&path).map_err(|err| err.to_string())?;
        assert_eq!(contents, b"second");
        std::fs::remove_dir_all(&dir).map_err(|err| err.to_string())?;
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn atomic_write_stages_private_files_and_leaves_no_temp_files() -> Result<(), String> {
        use std::os::unix::fs::PermissionsExt;
        let dir =
            std::env::temp_dir().join(format!("fastconv-xtask-atomic-mode-{}", std::process::id()));
        let path = dir.join("report.json");
        super::atomic_write(&path, b"data")?;
        let mode = std::fs::metadata(&path)
            .map_err(|err| err.to_string())?
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);
        let entries: Vec<_> = std::fs::read_dir(&dir)
            .map_err(|err| err.to_string())?
            .filter_map(Result::ok)
            .map(|entry| entry.file_name())
            .collect();
        assert_eq!(entries, vec![std::ffi::OsString::from("report.json")]);
        std::fs::remove_dir_all(&dir).map_err(|err| err.to_string())?;
        Ok(())
    }
}
