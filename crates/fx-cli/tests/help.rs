//! Every subcommand carries its own dedicated help text; no filter flag is
//! advertised before it is implemented.

use std::process::Command;

const BIN: &str = env!("CARGO_BIN_EXE_fastconv-fx");
const COMMANDS: [&str; 7] = [
    "probe", "convert", "frames", "stack", "audio", "remux", "video",
];
const UNIMPLEMENTED_FLAGS: [&str; 8] = [
    "--scale",
    "--algorithm",
    "--speed",
    "--fps-mode",
    "--audio-speed",
    "--filter",
    "--resize",
    "--scale-filter",
];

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
