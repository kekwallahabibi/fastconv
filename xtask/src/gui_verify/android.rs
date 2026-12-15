//! Android GUI verification: FFI unit tests, Gradle build/lint, APK artifact
//! inspection and the live emulator smoke test.

use std::collections::BTreeSet;
use std::env;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

use super::process::{self, CommandSpec};
use super::{
    APP_PACKAGE, MAIN_ACTIVITY, Options, ScreenshotRecord, TargetRecorder, atomic_write,
    find_on_path, is_executable, path_str, ui_xml, visual, zip_listing,
};

/// Navigation tabs the shell must expose.
const NAV_TABS: [&str; 4] = ["Convert", "Frames", "Stack", "Settings"];
/// UI hierarchy path on the device.
const DEVICE_UI_XML: &str = "/sdcard/fastconv_verify_ui.xml";
/// Screen floor for Android screenshot sanity (devices vary in resolution).
const ANDROID_MIN_WIDTH: u32 = 320;
const ANDROID_MIN_HEIGHT: u32 = 320;
/// Budget for the app process + first workspace to appear after the launch.
const UI_WAIT: Duration = Duration::from_secs(25);
/// Budget for a workspace to render after tapping its tab.
const TAB_WAIT: Duration = Duration::from_secs(15);
/// Budget for the emulator to report boot completion after `emulator-up`.
const BOOT_WAIT: Duration = Duration::from_secs(120);
/// Hard cap for the APK read into memory during artifact inspection.
const MAX_APK_BYTES: u64 = 512 * 1024 * 1024;

struct BuildEnv {
    sdk: PathBuf,
    ndk: PathBuf,
    java_home: PathBuf,
    gradle: PathBuf,
}

struct LiveEnv {
    adb: PathBuf,
    emulator_up: PathBuf,
    emulator_down: PathBuf,
    serial: String,
    android_home: PathBuf,
    java_home: PathBuf,
    path: OsString,
}

fn home_dir() -> Result<PathBuf, String> {
    env::var_os("HOME")
        .map(PathBuf::from)
        .ok_or_else(|| "HOME is not set; cannot locate the Android SDK/JDK defaults".to_owned())
}

fn resolve_sdk(home: &Path) -> Result<PathBuf, String> {
    let sdk = env::var_os("ANDROID_SDK_ROOT")
        .or_else(|| env::var_os("ANDROID_HOME"))
        .map_or_else(|| home.join("Android").join("Sdk"), PathBuf::from);
    if sdk.is_dir() {
        Ok(sdk)
    } else {
        Err(format!(
            "Android SDK not found at '{}': set ANDROID_HOME/ANDROID_SDK_ROOT or install the SDK",
            sdk.display()
        ))
    }
}

/// Numeric sort key for an NDK directory name such as `28.2.13676358`.
fn ndk_version_key(name: &str) -> Vec<u64> {
    name.split('.')
        .map(|part| part.parse::<u64>().unwrap_or(0))
        .collect()
}

/// Newest NDK under `<sdk>/ndk`. An explicit override must exist.
fn resolve_ndk(sdk: &Path) -> Result<PathBuf, String> {
    if let Some(explicit) = env::var_os("ANDROID_NDK_HOME") {
        let explicit = PathBuf::from(explicit);
        if explicit.is_dir() {
            return Ok(explicit);
        }
        return Err(format!(
            "ANDROID_NDK_HOME points at '{}', which is not a directory",
            explicit.display()
        ));
    }
    let ndk_dir = sdk.join("ndk");
    let entries = fs::read_dir(&ndk_dir).map_err(|err| {
        format!(
            "Android NDK not found: ANDROID_NDK_HOME is unset and '{}' cannot be read ({err}); install an NDK or set ANDROID_NDK_HOME",
            ndk_dir.display()
        )
    })?;
    let mut entries: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .collect();
    entries.sort_by(|left, right| {
        let key = |path: &PathBuf| {
            path.file_name()
                .map_or_default(|name| ndk_version_key(&name.to_string_lossy()))
        };
        key(left).cmp(&key(right)).then_with(|| left.cmp(right))
    });
    entries.pop().ok_or_else(|| {
        format!(
            "Android NDK not found: ANDROID_NDK_HOME is unset and '{}' contains no NDK versions; install an NDK or set ANDROID_NDK_HOME",
            ndk_dir.display()
        )
    })
}

fn resolve_java_home(home: &Path) -> Result<PathBuf, String> {
    let java_home =
        env::var_os("JAVA_HOME").map_or_else(|| home.join("Android").join("jdk-21"), PathBuf::from);
    if java_home.is_dir() {
        Ok(java_home)
    } else {
        Err(format!(
            "JDK not found at '{}': set JAVA_HOME or install a JDK",
            java_home.display()
        ))
    }
}

fn resolve_gradle(root: &Path, home: &Path) -> Result<PathBuf, String> {
    if let Some(explicit) = env::var_os("GRADLE_BIN") {
        let explicit = PathBuf::from(explicit);
        let resolved = if explicit.is_absolute() {
            explicit
        } else if explicit.components().count() > 1 {
            // Relative launcher: resolve against the repo root, then the
            // Android app directory, rather than the caller's cwd.
            let from_root = root.join(&explicit);
            if from_root.exists() {
                from_root
            } else {
                root.join("apps").join("android").join(&explicit)
            }
        } else {
            find_on_path(&explicit.to_string_lossy()).ok_or_else(|| {
                format!(
                    "GRADLE_BIN='{}' is not on PATH; use an absolute path or put it on PATH",
                    explicit.display()
                )
            })?
        };
        if !is_executable(&resolved) {
            return Err(format!(
                "GRADLE_BIN points at '{}', which is not an executable file",
                resolved.display()
            ));
        }
        return Ok(resolved);
    }
    let gradlew = root.join("apps").join("android").join("gradlew");
    let wrapper_jar = root
        .join("apps")
        .join("android")
        .join("gradle")
        .join("wrapper")
        .join("gradle-wrapper.jar");
    if wrapper_jar.is_file() && gradlew.is_file() {
        return Ok(gradlew);
    }
    if let Some(found) = find_on_path("gradle") {
        return Ok(found);
    }
    let bundled = home
        .join("Android")
        .join("gradle-8.11.1")
        .join("bin")
        .join("gradle");
    if is_executable(&bundled) {
        return Ok(bundled);
    }
    Err(
        "no Gradle launcher found: apps/android/gradle/wrapper/gradle-wrapper.jar is missing and 'gradle' is not on PATH; bootstrap the wrapper (cd apps/android && gradle wrapper) or install Gradle 8.11.1"
            .to_owned(),
    )
}

fn resolve_adb(sdk: &Path) -> Result<PathBuf, String> {
    if let Some(found) = find_on_path("adb") {
        return Ok(found);
    }
    let candidate = sdk.join("platform-tools").join("adb");
    if is_executable(&candidate) {
        return Ok(candidate);
    }
    Err(format!(
        "adb not found: install Android platform-tools under '{}' or put adb on PATH",
        sdk.join("platform-tools").display()
    ))
}

fn resolve_emulator_script(name: &str, home: &Path) -> Result<PathBuf, String> {
    if let Some(found) = find_on_path(name) {
        return Ok(found);
    }
    let candidate = home.join("Android").join("bin").join(name);
    if is_executable(&candidate) {
        return Ok(candidate);
    }
    Err(format!(
        "{name} not found: put it on PATH or install '{}'",
        candidate.display()
    ))
}

impl BuildEnv {
    fn resolve(root: &Path) -> Result<Self, String> {
        let home = home_dir()?;
        let sdk = resolve_sdk(&home)?;
        Ok(Self {
            ndk: resolve_ndk(&sdk)?,
            sdk,
            java_home: resolve_java_home(&home)?,
            gradle: resolve_gradle(root, &home)?,
        })
    }
}

/// PATH for emulator scripts: the caller's PATH plus the usual Android SDK,
/// platform-tools and local bin directories.
fn emulator_path(home: &Path, sdk: &Path) -> Result<OsString, String> {
    let mut dirs: Vec<PathBuf> =
        env::var_os("PATH").map_or_default(|path| env::split_paths(&path).collect());
    for dir in [
        home.join("Android").join("bin"),
        sdk.join("platform-tools"),
        sdk.join("emulator"),
    ] {
        if !dirs.contains(&dir) {
            dirs.push(dir);
        }
    }
    env::join_paths(dirs).map_err(|err| format!("failed to assemble the emulator PATH: {err}"))
}

impl LiveEnv {
    fn resolve(sdk: &Path, java_home: &Path) -> Result<Self, String> {
        let home = home_dir()?;
        let serial = env::var("ANDROID_SERIAL")
            .ok()
            .filter(|serial| !serial.is_empty())
            .unwrap_or_else(|| "emulator-5554".to_owned());
        Ok(Self {
            adb: resolve_adb(sdk)?,
            emulator_up: resolve_emulator_script("emulator-up", &home)?,
            emulator_down: resolve_emulator_script("emulator-down", &home)?,
            serial,
            android_home: sdk.to_path_buf(),
            java_home: java_home.to_path_buf(),
            path: emulator_path(&home, sdk)?,
        })
    }
}

/// Emulator launcher command with the SDK/JDK/PATH environment it needs.
fn emulator_spec(env: &LiveEnv, program: &Path, root: &Path) -> CommandSpec {
    CommandSpec::new(program)
        .cwd(root)
        .env("ANDROID_SERIAL", &env.serial)
        .env("ANDROID_HOME", &env.android_home)
        .env("ANDROID_SDK_ROOT", &env.android_home)
        .env("JAVA_HOME", &env.java_home)
        .env("PATH", &env.path)
}

fn adb(env: &LiveEnv, args: &[&str]) -> CommandSpec {
    let mut parts: Vec<&str> = Vec::with_capacity(args.len() + 2);
    parts.push("-s");
    parts.push(env.serial.as_str());
    parts.extend_from_slice(args);
    CommandSpec::new(&env.adb).args(parts)
}

fn adb_shell(env: &LiveEnv, args: &[&str]) -> CommandSpec {
    let mut parts: Vec<&str> = Vec::with_capacity(args.len() + 1);
    parts.push("shell");
    parts.extend_from_slice(args);
    adb(env, &parts)
}

fn build_steps(root: &Path, env: &BuildEnv, recorder: &mut TargetRecorder) -> Result<(), String> {
    let cargo = crate::cargo_bin();
    recorder.run_command(
        "android: cargo test (ffi)",
        &CommandSpec::new(cargo)
            .arg("test")
            .arg("--manifest-path")
            .arg(root.join("crates").join("ffi").join("Cargo.toml"))
            .cwd(root)
            .deadline(Duration::from_mins(15)),
    )?;

    let script = root
        .join("apps")
        .join("android")
        .join("scripts")
        .join("build-apk.sh");
    if !script.is_file() {
        return Err(format!(
            "Android build script missing at '{}'",
            script.display()
        ));
    }
    // Run through bash so a lost executable bit on the script cannot break
    // the gate.
    // No profile flag: build-apk.sh defaults to all-codecs,mediacodec
    // (full desktop format parity); --slim would select mobile-99-hw.
    let build = CommandSpec::new("bash")
        .arg(&script)
        .arg("--abi")
        .arg("x86_64")
        .arg("--debug")
        .process_group()
        .cwd(root)
        .deadline(Duration::from_mins(30))
        .env("ANDROID_HOME", &env.sdk)
        .env("ANDROID_SDK_ROOT", &env.sdk)
        .env("ANDROID_NDK_HOME", &env.ndk)
        .env("JAVA_HOME", &env.java_home)
        .env("GRADLE_BIN", &env.gradle);
    recorder.run_command("android: build-apk.sh (x86_64 debug)", &build)?;

    recorder.run_command(
        "android: gradle testDebugUnitTest lintDebug",
        &CommandSpec::new(&env.gradle)
            .arg("testDebugUnitTest")
            .arg("lintDebug")
            .arg("--no-daemon")
            .arg("--stacktrace")
            .process_group()
            .cwd(root.join("apps").join("android"))
            .env("JAVA_HOME", &env.java_home)
            .env("ANDROID_HOME", &env.sdk)
            .env("ANDROID_SDK_ROOT", &env.sdk)
            .deadline(Duration::from_mins(30)),
    )?;
    Ok(())
}

fn apk_path(root: &Path) -> PathBuf {
    root.join("apps")
        .join("android")
        .join("app")
        .join("build")
        .join("outputs")
        .join("apk")
        .join("debug")
        .join("app-debug.apk")
}

fn check_apk(root: &Path, recorder: &mut TargetRecorder) -> Result<(), String> {
    let started = Instant::now();
    let apk = apk_path(root);
    if !apk.is_file() {
        return Err(format!(
            "expected debug APK at '{}' after the Gradle build",
            apk.display()
        ));
    }
    // Check the size from metadata before reading so a huge file is rejected
    // without allocating it.
    let metadata = fs::metadata(&apk)
        .map_err(|err| format!("failed to stat APK '{}': {err}", apk.display()))?;
    if metadata.len() > MAX_APK_BYTES {
        return Err(format!(
            "APK '{}' is {} bytes, above the 512 MiB inspection cap",
            apk.display(),
            metadata.len()
        ));
    }
    let bytes =
        fs::read(&apk).map_err(|err| format!("failed to read APK '{}': {err}", apk.display()))?;
    let names = zip_listing::entry_names(&bytes)?;
    if names
        .iter()
        .any(|name| name == "lib/x86_64/libfastconv_ffi.so")
    {
        recorder.record_pass(
            "android: APK packages lib/x86_64/libfastconv_ffi.so",
            started.elapsed(),
            format!(
                "{} ({} bytes, {} entries)",
                apk.display(),
                bytes.len(),
                names.len()
            ),
        );
        Ok(())
    } else {
        let libraries: Vec<&str> = names
            .iter()
            .filter(|name| {
                Path::new(name)
                    .extension()
                    .is_some_and(|extension| extension.eq_ignore_ascii_case("so"))
            })
            .map(String::as_str)
            .collect();
        let detail = format!(
            "lib/x86_64/libfastconv_ffi.so missing from '{}'; packaged native libraries: {libraries:?}",
            apk.display()
        );
        recorder.record_failure(
            "android: APK packages lib/x86_64/libfastconv_ffi.so",
            started.elapsed(),
            detail.clone(),
        );
        Err(detail)
    }
}

/// Keeps the emulator running when it was already up or `--keep-emulator`.
struct EmulatorGuard {
    down: CommandSpec,
    armed: bool,
    keep: bool,
}

impl EmulatorGuard {
    fn new(down: CommandSpec, keep: bool) -> Self {
        Self {
            down,
            armed: false,
            keep,
        }
    }

    fn arm(&mut self) {
        self.armed = true;
    }

    /// Explicit shutdown after the session so a failure is a gate failure.
    ///
    /// `Drop` can only warn, so a successful session and device teardown would
    /// otherwise still report `Ok` when `emulator-down` fails. `Drop` stays as
    /// the fallback for early returns, and `--keep-emulator` / an emulator that
    /// was already running are still left alone.
    fn shutdown(&mut self, recorder: &mut TargetRecorder) -> Result<(), String> {
        if !self.armed || self.keep {
            return Ok(());
        }
        self.armed = false;
        let spec = self.down.clone().deadline(Duration::from_secs(120));
        recorder.run_command("android: emulator-down", &spec)?;
        Ok(())
    }
}

impl Drop for EmulatorGuard {
    fn drop(&mut self) {
        if !self.armed || self.keep {
            return;
        }
        println!("==> emulator-down (RAII teardown)");
        let spec = self.down.clone().deadline(Duration::from_secs(120));
        match process::run_command(&spec) {
            Ok(outcome) if outcome.success() => {
                let text = outcome.stdout_lossy();
                println!("    {}", text.trim());
            }
            Ok(outcome) => eprintln!(
                "warning: emulator-down failed: {}",
                outcome.failure_summary("emulator-down")
            ),
            Err(err) => eprintln!("warning: failed to launch emulator-down: {err}"),
        }
    }
}

fn boot_completed(env: &LiveEnv) -> Result<bool, String> {
    let spec = adb_shell(env, &["getprop", "sys.boot_completed"]).deadline(Duration::from_secs(20));
    match process::run_command(&spec) {
        Ok(outcome) if outcome.success() => Ok(outcome.stdout_lossy().trim() == "1"),
        Ok(outcome) => {
            eprintln!(
                "note: emulator not reachable yet: {}",
                outcome.failure_summary("adb getprop sys.boot_completed")
            );
            Ok(false)
        }
        Err(err) => Err(err),
    }
}

fn ensure_emulator(
    root: &Path,
    env: &LiveEnv,
    recorder: &mut TargetRecorder,
    guard: &mut EmulatorGuard,
) -> Result<(), String> {
    let already_running = boot_completed(env)?;
    if already_running {
        recorder.record_pass(
            "android: emulator already running",
            Duration::ZERO,
            format!("{} is booted and will be left running", env.serial),
        );
        return Ok(());
    }
    guard.arm();
    recorder.run_command(
        "android: emulator-up",
        &emulator_spec(env, &env.emulator_up, root).deadline(Duration::from_mins(7)),
    )?;
    let started = Instant::now();
    while started.elapsed() < BOOT_WAIT {
        if boot_completed(env)? {
            recorder.record_pass(
                "android: emulator booted",
                started.elapsed(),
                format!("{} reports sys.boot_completed=1", env.serial),
            );
            return Ok(());
        }
        thread::sleep(Duration::from_secs(2));
    }
    Err(format!(
        "emulator {} did not report sys.boot_completed=1 within {}s after emulator-up",
        env.serial,
        BOOT_WAIT.as_secs()
    ))
}

fn dump_ui(env: &LiveEnv) -> Result<String, String> {
    // A previous run (or an interrupted poll) can leave the hierarchy file on
    // the device. Android 15 `uiautomator dump` can exit 0 after a null-root
    // error or idle timeout without rewriting it, so remove it first: whatever
    // `cat` returns afterwards was produced by this dump.
    let removed = process::run_command(
        &adb_shell(env, &["rm", "-f", DEVICE_UI_XML]).deadline(Duration::from_secs(30)),
    )?;
    if !removed.success() {
        return Err(format!(
            "failed to remove the stale UI hierarchy {DEVICE_UI_XML}: {}",
            removed.failure_summary("adb rm")
        ));
    }
    let dump = process::run_command(
        &adb_shell(env, &["uiautomator", "dump", DEVICE_UI_XML]).deadline(Duration::from_secs(60)),
    )?;
    if !dump.success() {
        return Err(dump.failure_summary("uiautomator dump"));
    }
    let dump_text = format!("{}{}", dump.stdout_lossy(), dump.stderr_lossy());
    for diagnostic in ["ERROR", "null root", "could not get idle state"] {
        if dump_text.contains(diagnostic) {
            return Err(format!(
                "uiautomator dump reported an error even though it exited successfully: {}",
                dump_text.trim()
            ));
        }
    }
    let cat = process::run_command(
        &adb_shell(env, &["cat", DEVICE_UI_XML]).deadline(Duration::from_secs(60)),
    )?;
    if !cat.success() {
        return Err(cat.failure_summary("cat UI hierarchy"));
    }
    if !cat.stdout_state.is_complete() {
        return Err(format!(
            "cat UI hierarchy output was not captured completely ({} of {} bytes kept)",
            cat.stdout.len(),
            cat.stdout_total
        ));
    }
    let xml = cat.stdout_lossy();
    if !xml.contains("<hierarchy") {
        return Err("uiautomator dump did not contain a <hierarchy> document".to_owned());
    }
    Ok(xml)
}

enum UiCheck {
    Ready,
    Pending(String),
    Fatal(String),
}

/// Fatal native-engine error UI, checked for every polled screen.
fn native_engine_failure(nodes: &[ui_xml::UiNode]) -> Option<String> {
    ui_xml::has_text(nodes, "Native engine unavailable").then(|| {
        "the Android GUI reports 'Native engine unavailable' (libfastconv_ffi.so failed to load or compiledCapabilities() failed)"
            .to_owned()
    })
}

/// Poll the device UI hierarchy until `check` is ready, fatal or time runs out.
fn poll_ui(
    env: &LiveEnv,
    budget: Duration,
    mut check: impl FnMut(&[ui_xml::UiNode]) -> UiCheck,
) -> Result<(Vec<ui_xml::UiNode>, String), String> {
    let started = Instant::now();
    let mut last_error = "no UI dump yet".to_owned();
    while started.elapsed() < budget {
        match dump_ui(env) {
            Ok(xml) => {
                let nodes = ui_xml::parse(&xml);
                if let Some(err) = native_engine_failure(&nodes) {
                    return Err(err);
                }
                match check(&nodes) {
                    UiCheck::Ready => return Ok((nodes, xml)),
                    UiCheck::Pending(err) => last_error = err,
                    UiCheck::Fatal(err) => return Err(err),
                }
            }
            Err(err) => last_error = err,
        }
        thread::sleep(Duration::from_millis(500));
    }
    Err(format!(
        "timed out after {}s waiting for the Android UI: {last_error}",
        budget.as_secs()
    ))
}

/// Current app pid, `None` when the process is not running.
fn app_pid(env: &LiveEnv) -> Result<Option<String>, String> {
    let outcome = process::run_command(
        &adb_shell(env, &["pidof", APP_PACKAGE]).deadline(Duration::from_secs(20)),
    )?;
    if outcome.success() {
        let pid = outcome.stdout_lossy().trim().to_owned();
        return Ok((!pid.is_empty()).then_some(pid));
    }
    if outcome.stderr_lossy().trim().is_empty() {
        // `pidof` exits 1 with no stderr when the process simply is not running.
        return Ok(None);
    }
    Err(outcome.failure_summary("adb shell pidof"))
}

/// PIDs parsed from `pidof` output; the command may list several processes.
fn pid_tokens(output: &str) -> BTreeSet<u32> {
    output
        .split_whitespace()
        .filter_map(|token| token.parse::<u32>().ok())
        .collect()
}

/// Every PID seen at launch must still be present in the final `pidof`.
fn pids_still_present(initial: &str, current: &str) -> bool {
    let initial = pid_tokens(initial);
    !initial.is_empty() && initial.is_subset(&pid_tokens(current))
}

fn convert_check(nodes: &[ui_xml::UiNode], screen: (i32, i32)) -> UiCheck {
    if let Some(err) = native_engine_failure(nodes) {
        return UiCheck::Fatal(err);
    }
    let missing: Vec<&str> = NAV_TABS
        .iter()
        .copied()
        .filter(|tab| ui_xml::find_tab_bounds(nodes, tab, screen.0, screen.1).is_none())
        .collect();
    if !missing.is_empty() {
        return UiCheck::Pending(format!("navigation tabs not visible yet: {missing:?}"));
    }
    if !(ui_xml::has_text(nodes, "Bring your media") || ui_xml::has_text(nodes, "Add media")) {
        return UiCheck::Pending(
            "Convert workspace text ('Bring your media'/'Add media') not visible yet".to_owned(),
        );
    }
    UiCheck::Ready
}

fn capture_screenshot(
    env: &LiveEnv,
    artifacts: &Path,
    recorder: &mut TargetRecorder,
    file_name: &str,
    kind: &str,
) -> Result<(), String> {
    let path = artifacts.join(file_name);
    let outcome = recorder.run_command(
        &format!("android: screenshot {kind}"),
        &adb(env, &["exec-out", "screencap", "-p"])
            .capture_cap(32 * 1024 * 1024)
            .deadline(Duration::from_secs(60)),
    )?;
    if outcome.stdout_state.is_truncated() {
        return Err(format!(
            "screenshot for {kind} exceeded the 32 MiB capture cap"
        ));
    }
    atomic_write(&path, &outcome.stdout)?;
    let stats = visual::check_png_bytes(&outcome.stdout, ANDROID_MIN_WIDTH, ANDROID_MIN_HEIGHT)?;
    recorder.record_screenshot(ScreenshotRecord {
        kind: kind.to_owned(),
        path: path.display().to_string(),
        stats,
    });
    Ok(())
}

fn wait_for_convert_ui(
    env: &LiveEnv,
    artifacts: &Path,
    recorder: &mut TargetRecorder,
) -> Result<(Vec<ui_xml::UiNode>, String, String), String> {
    let started = Instant::now();
    let mut last_error = "no UI dump yet".to_owned();
    while started.elapsed() < UI_WAIT {
        let Some(pid) = app_pid(env)? else {
            last_error = format!("{APP_PACKAGE} is not running yet");
            thread::sleep(Duration::from_millis(500));
            continue;
        };
        match dump_ui(env) {
            Ok(xml) => {
                let nodes = ui_xml::parse(&xml);
                let screen = ui_xml::screen_size(&nodes);
                match convert_check(&nodes, screen) {
                    UiCheck::Ready => {
                        atomic_write(&artifacts.join("android-convert-ui.xml"), xml.as_bytes())?;
                        recorder.record_pass(
                            "android: Convert workspace visible",
                            started.elapsed(),
                            format!("pid {pid}, {} UI nodes", nodes.len()),
                        );
                        return Ok((nodes, xml, pid));
                    }
                    UiCheck::Pending(err) => last_error = err,
                    UiCheck::Fatal(err) => return Err(err),
                }
            }
            Err(err) => last_error = err,
        }
        thread::sleep(Duration::from_millis(500));
    }
    // Keep the last hierarchy for diagnosis when the workspace never appears.
    if let Ok(xml) = dump_ui(env) {
        atomic_write(
            &artifacts.join("android-convert-timeout-ui.xml"),
            xml.as_bytes(),
        )?;
    }
    Err(format!(
        "Android Convert workspace did not appear within {}s: {last_error}",
        UI_WAIT.as_secs()
    ))
}

enum ExpectedText {
    Any(&'static [&'static str]),
    All(&'static [&'static str]),
}

impl ExpectedText {
    fn matches(&self, nodes: &[ui_xml::UiNode]) -> bool {
        match self {
            Self::Any(items) => items.iter().any(|item| ui_xml::has_text(nodes, item)),
            Self::All(items) => items.iter().all(|item| ui_xml::has_text(nodes, item)),
        }
    }

    fn describe(&self) -> String {
        match self {
            Self::Any(items) => format!("any of {items:?}"),
            Self::All(items) => format!("all of {items:?}"),
        }
    }
}

struct TabSpec {
    label: &'static str,
    kind: &'static str,
    artifact: &'static str,
    expected: ExpectedText,
}

const TAB_CHECKS: [TabSpec; 3] = [
    TabSpec {
        label: "Frames",
        kind: "android-frames",
        artifact: "android-frames.png",
        expected: ExpectedText::Any(&["Source video", "Pick video"]),
    },
    TabSpec {
        label: "Stack",
        kind: "android-stack",
        artifact: "android-stack.png",
        expected: ExpectedText::Any(&["Source images", "Add images"]),
    },
    TabSpec {
        label: "Settings",
        kind: "android-settings",
        artifact: "android-settings.png",
        // The Hardware section sits below the fold; these two sections are
        // visible without scrolling.
        expected: ExpectedText::All(&["Appearance", "Output & storage"]),
    },
];

fn tap_tab(
    env: &LiveEnv,
    artifacts: &Path,
    recorder: &mut TargetRecorder,
    nodes: &[ui_xml::UiNode],
    tab: &TabSpec,
) -> Result<Vec<ui_xml::UiNode>, String> {
    let screen = ui_xml::screen_size(nodes);
    let bounds =
        ui_xml::find_tab_bounds(nodes, tab.label, screen.0, screen.1).ok_or_else(|| {
            format!(
                "tab '{}' has no tappable bounds in the UI hierarchy",
                tab.label
            )
        })?;
    let (x, y) = bounds.center();
    let x_arg = x.to_string();
    let y_arg = y.to_string();
    recorder.run_command(
        &format!("android: tap {}", tab.label),
        &adb_shell(env, &["input", "tap", &x_arg, &y_arg]).deadline(Duration::from_secs(30)),
    )?;

    let expected = &tab.expected;
    let (nodes, xml) = poll_ui(env, TAB_WAIT, |nodes| {
        if expected.matches(nodes) {
            UiCheck::Ready
        } else {
            UiCheck::Pending(format!(
                "{} workspace text ({}) not visible yet",
                tab.label,
                expected.describe()
            ))
        }
    })?;
    atomic_write(
        &artifacts.join(format!("{}-ui.xml", tab.kind)),
        xml.as_bytes(),
    )?;
    recorder.record_pass(
        &format!("android: {} workspace rendered", tab.label),
        Duration::ZERO,
        format!("expected {}", expected.describe()),
    );
    capture_screenshot(env, artifacts, recorder, tab.artifact, tab.kind)?;
    Ok(nodes)
}

/// How far around a crash marker to look for its owning process.
const CRASH_CONTEXT_LINES: usize = 12;

/// Lines that identify the process a crash block belongs to.
fn process_identity(line: &str) -> bool {
    line.contains("Process: ") || line.contains(">>> ") || line.contains("ANR in ")
}

/// Nearest process-identity line to the marker, scanning outwards.
///
/// Nearby `Start proc ... fastconv` lines are not evidence: another app's
/// crash can be interleaved right after them.
fn owning_process_line<'a>(lines: &[&'a str], index: usize) -> Option<&'a str> {
    for distance in 0..=CRASH_CONTEXT_LINES {
        if let Some(line) = index
            .checked_sub(distance)
            .and_then(|offset| lines.get(offset))
            && process_identity(line)
        {
            return Some(line);
        }
        if distance > 0
            && let Some(line) = lines.get(index + distance)
            && process_identity(line)
        {
            return Some(line);
        }
    }
    None
}

/// Markers that indicate a crash, linked Java error, or ANR.
fn logcat_hits(logcat: &str, package: &str) -> Vec<String> {
    let lines: Vec<&str> = logcat.lines().collect();
    let mut hits = Vec::new();
    for (index, line) in lines.iter().enumerate() {
        let is_anr = line.contains(&format!("ANR in {package}"));
        let is_marker = line.contains("FATAL EXCEPTION")
            || line.contains("UnsatisfiedLinkError")
            || line.contains("SIGSEGV")
            || line.contains("SIGABRT");
        if !(is_anr || is_marker) {
            continue;
        }
        let associated = is_anr
            || owning_process_line(&lines, index).is_some_and(|owner| owner.contains(package));
        if associated {
            hits.push((*line).trim().to_owned());
        }
    }
    hits
}

fn crash_gate(
    env: &LiveEnv,
    recorder: &mut TargetRecorder,
    initial_pid: &str,
) -> Result<(), String> {
    let crash = recorder.run_command(
        "android: crash buffer",
        &adb(env, &["logcat", "-d", "-b", "crash"])
            .capture_cap(4 * 1024 * 1024)
            .deadline(Duration::from_secs(60)),
    )?;
    let full = recorder.run_command(
        "android: logcat",
        &adb(env, &["logcat", "-d"])
            .capture_cap(8 * 1024 * 1024)
            .deadline(Duration::from_secs(60)),
    )?;
    // Truncated output omits the middle of the stream, and an ANR marker can
    // hide there (an ANR does not necessarily terminate the process, so the
    // PID check cannot catch it). Never certify stability from partial logs.
    for (label, outcome) in [("crash buffer", &crash), ("logcat", &full)] {
        if !outcome.stdout_state.is_complete() {
            return Err(format!(
                "{label} output was not captured completely ({} of {} bytes kept); cannot certify stability from truncated logs",
                outcome.stdout.len(),
                outcome.stdout_total
            ));
        }
    }
    let mut hits = logcat_hits(&crash.stdout_lossy(), APP_PACKAGE);
    hits.extend(logcat_hits(&full.stdout_lossy(), APP_PACKAGE));
    if !hits.is_empty() {
        return Err(format!(
            "crash/ANR signatures for {APP_PACKAGE} in logcat: {}",
            hits.join(" | ")
        ));
    }
    let current_pid = app_pid(env)?;
    let stable = current_pid
        .as_deref()
        .is_some_and(|current| pids_still_present(initial_pid, current));
    if !stable {
        return Err(format!(
            "{APP_PACKAGE} pid set changed from '{initial_pid}' to '{current_pid:?}' (crash or restart)"
        ));
    }
    recorder.record_pass(
        "android: no crash, ANR or restart",
        Duration::ZERO,
        format!("pid {initial_pid} stable"),
    );
    Ok(())
}

fn teardown_device(env: &LiveEnv, recorder: &mut TargetRecorder) -> Result<(), String> {
    recorder.run_command(
        "android: teardown (force-stop)",
        &adb_shell(env, &["am", "force-stop", APP_PACKAGE]).deadline(Duration::from_secs(30)),
    )?;
    recorder.run_command(
        "android: teardown (remove UI dump)",
        &adb_shell(env, &["rm", "-f", DEVICE_UI_XML]).deadline(Duration::from_secs(30)),
    )?;
    Ok(())
}

/// `POST_NOTIFICATIONS` was introduced in API 33; older platforms reject a
/// grant for a permission they do not know.
fn notification_grant_required(sdk: u32) -> bool {
    sdk >= 33
}

fn live_session(
    root: &Path,
    env: &LiveEnv,
    recorder: &mut TargetRecorder,
    artifacts: &Path,
    guard: &mut EmulatorGuard,
) -> Result<(), String> {
    ensure_emulator(root, env, recorder, guard)?;

    let apk = apk_path(root);
    let apk_arg = path_str(&apk)?;
    recorder.run_command(
        "android: clear logcat",
        &adb(env, &["logcat", "-c"]).deadline(Duration::from_secs(30)),
    )?;
    recorder.run_command(
        "android: install APK",
        &adb(env, &["install", "-r", "-t", &apk_arg]).deadline(Duration::from_mins(3)),
    )?;
    // The app declares POST_NOTIFICATIONS; without this grant the launch shows
    // the system permission dialog instead of the Convert workspace. The
    // permission only exists from API 33, and older platforms reject an
    // unknown permission, so below 33 the grant must be skipped.
    let sdk_outcome = recorder.run_command(
        "android: read API level",
        &adb_shell(env, &["getprop", "ro.build.version.sdk"]).deadline(Duration::from_secs(30)),
    )?;
    let sdk_text = sdk_outcome.stdout_lossy();
    let sdk_text = sdk_text.trim();
    let sdk: u32 = sdk_text.parse().map_err(|err| {
        format!("could not parse ro.build.version.sdk ('{sdk_text}') as an API level: {err}")
    })?;
    if notification_grant_required(sdk) {
        recorder.run_command(
            "android: grant notification permission",
            &adb_shell(
                env,
                &[
                    "pm",
                    "grant",
                    APP_PACKAGE,
                    "android.permission.POST_NOTIFICATIONS",
                ],
            )
            .deadline(Duration::from_secs(30)),
        )?;
    } else {
        recorder.record_skip(
            "android: grant notification permission",
            format!("POST_NOTIFICATIONS exists from API 33; device is API {sdk}"),
        );
    }
    recorder.run_command(
        "android: force-stop before launch",
        &adb_shell(env, &["am", "force-stop", APP_PACKAGE]).deadline(Duration::from_secs(30)),
    )?;
    let launch = recorder.run_command(
        "android: cold launch",
        &adb_shell(env, &["am", "start", "-W", "-n", MAIN_ACTIVITY])
            .deadline(Duration::from_secs(90)),
    )?;
    if !launch.stdout_lossy().contains("Status: ok") {
        return Err(format!(
            "activity launch did not report 'Status: ok': {}",
            launch.stdout_lossy().trim()
        ));
    }

    let (nodes, _xml, pid) = wait_for_convert_ui(env, artifacts, recorder)?;
    capture_screenshot(
        env,
        artifacts,
        recorder,
        "android-convert.png",
        "android-convert",
    )?;

    let mut current = nodes;
    for tab in &TAB_CHECKS {
        current = tap_tab(env, artifacts, recorder, &current, tab)?;
    }

    crash_gate(env, recorder, &pid)
}

fn live_check(
    root: &Path,
    env: &LiveEnv,
    recorder: &mut TargetRecorder,
    artifacts: &Path,
    keep_emulator: bool,
) -> Result<(), String> {
    let mut guard = EmulatorGuard::new(emulator_spec(env, &env.emulator_down, root), keep_emulator);
    let session = live_session(root, env, recorder, artifacts, &mut guard);
    let teardown = teardown_device(env, recorder);
    let shutdown = guard.shutdown(recorder);
    session.and(teardown).and(shutdown)
}

pub(super) fn verify(
    root: &Path,
    options: &Options,
    artifacts: &Path,
    recorder: &mut TargetRecorder,
) -> Result<(), String> {
    let build_env = BuildEnv::resolve(root)?;
    build_steps(root, &build_env, recorder)?;
    check_apk(root, recorder)?;

    if options.mode.is_build_only() {
        recorder.record_skip(
            "android: live emulator check",
            "--build-only requested".to_owned(),
        );
        return Ok(());
    }
    let live_env = LiveEnv::resolve(&build_env.sdk, &build_env.java_home)?;
    live_check(root, &live_env, recorder, artifacts, options.keep_emulator)
}

#[cfg(test)]
mod tests {
    use super::{
        TAB_CHECKS, logcat_hits, ndk_version_key, notification_grant_required, pids_still_present,
    };
    use crate::gui_verify::ui_xml::UiNode;

    const PACKAGE: &str = "com.fastconv.Fastconv";

    #[test]
    fn settings_expectation_uses_visible_sections() -> Result<(), String> {
        let nodes = vec![
            UiNode {
                text: "Appearance".to_owned(),
                ..UiNode::default()
            },
            UiNode {
                text: "Output & storage".to_owned(),
                ..UiNode::default()
            },
        ];
        let spec = TAB_CHECKS
            .iter()
            .find(|spec| spec.label == "Settings")
            .ok_or_else(|| "Settings tab spec is missing".to_owned())?;
        assert!(spec.expected.matches(&nodes));
        // Hardware lives below the fold and is not part of the visible check.
        let hardware_only = vec![UiNode {
            text: "Hardware".to_owned(),
            ..UiNode::default()
        }];
        assert!(!spec.expected.matches(&hardware_only));
        Ok(())
    }

    #[test]
    fn ndk_versions_sort_numerically_not_lexicographically() {
        assert!(ndk_version_key("28.2.13676358") > ndk_version_key("9.0.0"));
        assert!(ndk_version_key("26.1.10909125") > ndk_version_key("26.0.10792818"));
        assert!(ndk_version_key("28") > ndk_version_key("27.9.9"));
    }

    #[test]
    fn pid_membership_tolerates_multiple_pids() {
        assert!(pids_still_present("123", "123 456"));
        assert!(pids_still_present("123 456", "456 123 789"));
        assert!(!pids_still_present("123 456", "456"));
        assert!(!pids_still_present("123", "456"));
        assert!(!pids_still_present("123", ""));
    }

    #[test]
    fn detects_a_fatal_exception_for_the_app() {
        let logcat = "\
--------- beginning of crash
E/AndroidRuntime( 4242): FATAL EXCEPTION: main
E/AndroidRuntime( 4242): Process: com.fastconv.Fastconv, PID: 4242
E/AndroidRuntime( 4242): java.lang.IllegalStateException: boom
";
        let hits = logcat_hits(logcat, PACKAGE);
        assert_ne!(hits.len(), 0);
    }

    #[test]
    fn ignores_a_fatal_exception_from_another_app() {
        let logcat = "\
E/AndroidRuntime( 1111): FATAL EXCEPTION: main
E/AndroidRuntime( 1111): Process: com.example.Other, PID: 1111
";
        assert_eq!(logcat_hits(logcat, PACKAGE).len(), 0);
    }

    #[test]
    fn ignores_an_interleaved_other_app_crash_after_a_fastconv_start_line() {
        let logcat = "\
I/ActivityManager( 900): Start proc 4242:com.fastconv.Fastconv/u0a123 for activity
E/AndroidRuntime( 1111): FATAL EXCEPTION: main
E/AndroidRuntime( 1111): Process: com.example.Other, PID: 1111
E/AndroidRuntime( 1111): java.lang.IllegalStateException: boom
";
        assert_eq!(logcat_hits(logcat, PACKAGE).len(), 0);
    }

    #[test]
    fn notification_grant_only_from_api_33() {
        assert!(!notification_grant_required(26));
        assert!(!notification_grant_required(31));
        assert!(!notification_grant_required(32));
        assert!(notification_grant_required(33));
        assert!(notification_grant_required(35));
    }

    #[test]
    fn detects_anr_for_the_app() {
        let logcat = "W/ActivityManager( 900): ANR in com.fastconv.Fastconv (com.fastconv.Fastconv/.android.MainActivity)";
        assert_ne!(logcat_hits(logcat, PACKAGE).len(), 0);
    }

    #[test]
    fn detects_unsatisfied_link_error_in_a_fastconv_stack() {
        let logcat = "\
E/AndroidRuntime( 4242): FATAL EXCEPTION: main
E/AndroidRuntime( 4242): Process: com.fastconv.Fastconv, PID: 4242
E/AndroidRuntime( 4242): java.lang.UnsatisfiedLinkError: dlopen failed: library \"libfastconv_ffi.so\" not found
E/AndroidRuntime( 4242): \tat com.fastconv.android.NativeFastconvEngine.<init>(NativeFastconvEngine.kt:40)
";
        let hits = logcat_hits(logcat, PACKAGE);
        assert!(hits.iter().any(|hit| hit.contains("UnsatisfiedLinkError")));
    }

    #[test]
    fn detects_a_native_segfault_tombstone() {
        let logcat = "\
F/DEBUG   ( 555): *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** ***
F/DEBUG   ( 555): pid: 4242, tid: 4242, name: fastconv  >>> com.fastconv.Fastconv <<<
F/DEBUG   ( 555): signal 11 (SIGSEGV), code 1 (SEGV_MAPERR), fault addr 0x0
";
        let hits = logcat_hits(logcat, PACKAGE);
        assert_ne!(hits.len(), 0);
    }

    #[test]
    fn clean_logcat_has_no_hits() {
        let logcat = "\
I/ActivityManager( 900): Start proc 4242:com.fastconv.Fastconv/u0a123 for activity
I/Choreographer( 4242): Skipped 3 frames!  The application may be doing too much work on its main thread.
";
        assert_eq!(logcat_hits(logcat, PACKAGE).len(), 0);
    }
}
