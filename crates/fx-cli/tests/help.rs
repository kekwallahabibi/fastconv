//! Every subcommand carries its own dedicated help text. Scale flags are
//! advertised only by commands that actually implement pixel resizing.

use std::process::Command;

const BIN: &str = env!("CARGO_BIN_EXE_fastconv-fx");
const COMMANDS: [&str; 7] = [
    "probe", "convert", "frames", "stack", "audio", "remux", "video",
];
const UNIMPLEMENTED_FLAGS: [&str; 7] = [
    "--algorithm",
    "--speed",
    "--fps-mode",
    "--audio-speed",
    "--filter",
    "--resize",
    "--scale-filter",
];
const SCALE_COMMANDS: [&str; 4] = ["convert", "video", "frames", "stack"];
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
