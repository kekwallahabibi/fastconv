//! Every subcommand carries its own dedicated help text. Scale flags are
//! advertised only by commands that actually implement pixel resizing.

use std::process::Command;

const BIN: &str = env!("CARGO_BIN_EXE_fastconv-fx");
const COMMANDS: [&str; 8] = [
    "probe", "convert", "image", "frames", "stack", "audio", "remux", "video",
];
const UNIMPLEMENTED_FLAGS: [&str; 4] = ["--algorithm", "--filter", "--resize", "--scale-filter"];
/// Temporal flags belong to `video` only; other commands must not advertise them.
const TEMPORAL_FLAGS: [&str; 3] = ["--speed", "--fps", "--fps-mode"];
const SCALE_COMMANDS: [&str; 5] = ["convert", "image", "video", "frames", "stack"];
const NO_SCALE_COMMANDS: [&str; 3] = ["probe", "audio", "remux"];

fn output(args: &[&str]) -> Result<String, String> {
    let result = Command::new(BIN)
        .args(args)
        .output()
        .map_err(|err| format!("failed to run fastconv-fx: {err}"))?;
    if !result.status.success() {
        return Err(format!(
            "fastconv-fx {} failed: {}",
            args.join(" "),
            String::from_utf8_lossy(&result.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&result.stdout).into_owned())
}

#[test]
fn version_and_global_help() -> Result<(), String> {
    for flag in ["-V", "--version"] {
        let text = output(&[flag])?;
        assert!(
            text.starts_with(&format!("fastconv-fx {}", env!("CARGO_PKG_VERSION"))),
            "unexpected version output: {text}"
        );
    }
    for flag in ["-h", "--help", "help"] {
        let text = output(&[flag])?;
        assert!(text.contains("Usage:"), "missing usage in global help");
        assert!(
            text.contains("Commands:"),
            "missing command list in global help"
        );
        for command in COMMANDS {
            assert!(
                text.contains(&format!("fastconv-fx {command}")),
                "global help omits {command}"
            );
        }
    }
    Ok(())
}

#[test]
fn every_command_has_dedicated_help() -> Result<(), String> {
    for command in COMMANDS {
        let help_topic = output(&["help", command])?;
        let long_flag = output(&[command, "--help"])?;
        let short_flag = output(&[command, "-h"])?;
        assert_eq!(
            help_topic, long_flag,
            "{command}: help topic differs from --help"
        );
        assert_eq!(long_flag, short_flag, "{command}: --help differs from -h");
        assert!(
            help_topic.contains(&format!("Usage:\n  fastconv-fx {command}")),
            "{command} help lacks its own usage line"
        );
        assert!(
            !help_topic.contains("Commands:"),
            "{command} help fell back to global usage"
        );
        for flag in UNIMPLEMENTED_FLAGS {
            assert!(
                !help_topic.contains(flag),
                "{command} help advertises unimplemented flag {flag}"
            );
        }
    }
    Ok(())
}

#[test]
fn scale_help_tracks_the_implemented_commands() -> Result<(), String> {
    for command in SCALE_COMMANDS {
        let help = output(&[command, "--help"])?;
        assert!(
            help.contains("--scale <WxH|Wx?|?xH|fit:WxH>"),
            "{command} help omits --scale forms"
        );
        assert!(
            help.contains("--scale-algo <bilinear|bicubic|lanczos3>"),
            "{command} help omits --scale-algo values"
        );
        assert!(
            help.contains("lanczos3"),
            "{command} help omits the default algorithm"
        );
    }
    for command in NO_SCALE_COMMANDS {
        let help = output(&[command, "--help"])?;
        assert!(
            !help.contains("--scale"),
            "{command} help advertises --scale"
        );
        assert!(
            !help.contains("--scale-algo"),
            "{command} help advertises --scale-algo"
        );
    }

    let global = output(&["--help"])?;
    for command in SCALE_COMMANDS {
        let section = global
            .split(&format!("fastconv-fx {command} "))
            .nth(1)
            .unwrap_or("")
            .split("fastconv-fx ")
            .next()
            .unwrap_or("");
        assert!(
            section.contains("--scale <WxH|Wx?|?xH|fit:WxH>"),
            "global help omits --scale for {command}: {section}"
        );
    }
    let video = output(&["video", "--help"])?;
    assert!(
        video.contains("--hwdecode cpu"),
        "video help must point NVDEC users to --hwdecode cpu"
    );
    let stack = output(&["stack", "--help"])?;
    assert!(
        stack.contains("mixed-") || stack.contains("Mixed-"),
        "stack help must explain mixed-resolution normalization"
    );
    Ok(())
}

#[test]
fn temporal_help_tracks_the_video_command_only() -> Result<(), String> {
    let video = output(&["video", "--help"])?;
    for flag in TEMPORAL_FLAGS {
        assert!(
            video.contains(flag),
            "video help omits implemented flag {flag}"
        );
    }
    assert!(
        output(&["audio", "--help"])?.contains("--speed <factor>"),
        "audio help omits its implemented --speed flag"
    );
    for expected in [
        "Filter order: --trim selects the time range; speed/FPS drops or duplicates",
        "crop -> rotate/flip -> scale -> pad; audio runs",
        "--trim -> speed -> --volume",
        "--trim and --volume apply to audio as well",
        "NVDEC -> NVENC zero-copy",
        "--acodec none",
    ] {
        assert!(video.contains(expected), "video help omits '{expected}'");
    }
    // `audio` legitimately advertises --speed now; it has no video timing flags.
    for command in ["convert", "remux", "probe"] {
        let help = output(&[command, "--help"])?;
        for flag in TEMPORAL_FLAGS {
            assert!(
                !help.contains(flag),
                "{command} help advertises video-only flag {flag}"
            );
        }
    }
    let global = output(&["--help"])?;
    let video_section = global
        .split("fastconv-fx video ")
        .nth(1)
        .unwrap_or("")
        .split("fastconv-fx ")
        .next()
        .unwrap_or("");
    for flag in TEMPORAL_FLAGS {
        assert!(
            video_section.contains(flag),
            "global help omits {flag} for video"
        );
    }
    Ok(())
}

#[test]
fn audio_speed_help_tracks_audio_and_video_only() -> Result<(), String> {
    for command in ["audio", "video"] {
        let help = output(&[command, "--help"])?;
        assert!(
            help.contains("--audio-speed <preserve-pitch|resample>"),
            "{command} help omits --audio-speed"
        );
    }
    for command in ["probe", "convert", "frames", "stack", "remux"] {
        let help = output(&[command, "--help"])?;
        assert!(
            !help.contains("--audio-speed"),
            "{command} help advertises --audio-speed"
        );
    }
    let global = output(&["--help"])?;
    assert!(
        global.contains("--audio-speed <preserve-pitch|resample>"),
        "global help omits --audio-speed"
    );
    // Rule 10: the global synopsis must advertise exactly the flags each
    // command implements, including the audio speed flags on `audio`.
    let audio_section = global
        .split("fastconv-fx audio ")
        .nth(1)
        .unwrap_or("")
        .split("fastconv-fx ")
        .next()
        .unwrap_or("");
    for flag in [
        "--speed <factor>",
        "--audio-speed <preserve-pitch|resample>",
    ] {
        assert!(
            audio_section.contains(flag),
            "global help omits {flag} for audio: {audio_section}"
        );
    }
    Ok(())
}

#[test]
fn audio_speed_flags_are_rejected_outside_audio_and_video() -> Result<(), String> {
    for command in ["probe", "convert", "frames", "stack", "remux"] {
        for args in [
            vec![command, "--audio-speed", "resample"],
            vec![command, "--audio-speed=resample"],
        ] {
            let result = Command::new(BIN)
                .args(&args)
                .output()
                .map_err(|err| format!("failed to run fastconv-fx: {err}"))?;
            assert!(!result.status.success(), "{args:?} must fail");
            let stderr = String::from_utf8_lossy(&result.stderr);
            assert!(
                stderr.contains("fastconv-fx audio"),
                "{args:?} lacks actionable hint: {stderr}"
            );
        }
    }
    Ok(())
}

#[test]
fn temporal_flags_are_rejected_outside_video() -> Result<(), String> {
    for command in ["convert", "remux"] {
        for args in [
            vec![command, "--speed", "2"],
            vec![command, "--speed=2"],
            vec![command, "--fps", "30"],
            vec![command, "--fps=30"],
            vec![command, "--fps-mode", "conform"],
            vec![command, "--fps-mode=conform"],
        ] {
            let result = Command::new(BIN)
                .args(&args)
                .output()
                .map_err(|err| format!("failed to run fastconv-fx: {err}"))?;
            assert!(!result.status.success(), "{args:?} must fail");
            let stderr = String::from_utf8_lossy(&result.stderr);
            assert!(
                stderr.contains("fastconv-fx video"),
                "{args:?} lacks actionable hint: {stderr}"
            );
        }
    }
    Ok(())
}

#[test]
fn unknown_help_topic_is_rejected() -> Result<(), String> {
    let result = Command::new(BIN)
        .args(["help", "magic"])
        .output()
        .map_err(|err| format!("failed to run fastconv-fx: {err}"))?;
    assert!(!result.status.success());
    assert!(
        String::from_utf8_lossy(&result.stderr).contains("unknown help topic"),
        "missing diagnostic for unknown topic"
    );
    Ok(())
}

#[test]
fn extra_filter_help_tracks_the_implemented_commands() -> Result<(), String> {
    let spatial = ["--crop", "--pad", "--rotate", "--flip"];
    let audio_extra = ["--trim", "--volume"];
    let global = output(&["--help"])?;
    for command in COMMANDS {
        let text = output(&[command, "--help"])?;
        let wants_spatial = matches!(command, "convert" | "image" | "frames" | "stack" | "video");
        let wants_audio = matches!(command, "audio" | "video");
        for flag in spatial {
            assert_eq!(
                text.contains(flag),
                wants_spatial,
                "{command} help spatial flag {flag}"
            );
            assert!(global.contains(flag), "global help omitted {flag}");
        }
        for flag in audio_extra {
            assert_eq!(
                text.contains(flag),
                wants_audio,
                "{command} help audio flag {flag}"
            );
        }
    }
    let video = output(&["video", "--help"])?;
    assert!(video.contains("crop -> rotate/flip -> scale -> pad"));
    Ok(())
}
