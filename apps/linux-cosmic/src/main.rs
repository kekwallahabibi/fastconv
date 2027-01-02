#![forbid(unsafe_code)]

//! COSMIC desktop front-end for fastconv.

use std::{
    ffi::OsString,
    io::{ErrorKind, Write},
    path::PathBuf,
};

const HELP_TEXT: &str = "\
fastconv-cosmic — COSMIC desktop front-end for fastconv

Usage: fastconv-cosmic [OPTIONS] [PATHS]...

Arguments:
  [PATHS]...  Files or folders to queue on startup

Options:
  -h, --help  Print this help and exit without launching the GUI

Use `--` to pass paths starting with `-`; everything after it is treated as a path.
";

#[derive(Debug, PartialEq, Eq)]
enum StartupArgs {
    Help,
    Paths(Vec<PathBuf>),
}

fn parse_startup_args(args: Vec<OsString>) -> StartupArgs {
    let mut paths = Vec::new();
    let mut after_separator = false;
    for arg in args {
        if !after_separator && arg == "--" {
            after_separator = true;
        } else if !after_separator && (arg == "--help" || arg == "-h") {
            return StartupArgs::Help;
        } else {
            paths.push(PathBuf::from(arg));
        }
    }
    StartupArgs::Paths(paths)
}

fn main() -> iced::Result {
    // Every positional argument is a file or folder to queue on startup.
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    match parse_startup_args(args) {
        StartupArgs::Help => {
            // `print!` panics on stdout errors (e.g. a closed pipe); report
            // real write failures on stderr and exit non-zero instead.
            let stdout = std::io::stdout();
            let mut lock = stdout.lock();
            match lock
                .write_all(HELP_TEXT.as_bytes())
                .and_then(|()| lock.flush())
            {
                Ok(()) => Ok(()),
                Err(error) if error.kind() == ErrorKind::BrokenPipe => Ok(()),
                Err(error) => {
                    eprintln!("fastconv-cosmic: failed to print help: {error}");
                    std::process::exit(1);
                }
            }
        }
        StartupArgs::Paths(paths) => fastconv_cosmic::app::run_with_paths(paths),
    }
}

#[cfg(test)]
mod tests {
    use super::{HELP_TEXT, StartupArgs, parse_startup_args};
    use std::{ffi::OsString, path::PathBuf};

    fn args(values: &[&str]) -> Vec<OsString> {
        values.iter().map(OsString::from).collect()
    }

    #[test]
    fn help_flags_and_separator() {
        assert_eq!(parse_startup_args(args(&["--help"])), StartupArgs::Help);
        assert_eq!(parse_startup_args(args(&["-h"])), StartupArgs::Help);
        assert_eq!(
            parse_startup_args(args(&["some/path", "--help"])),
            StartupArgs::Help
        );
        assert_eq!(
            parse_startup_args(args(&["--", "--help"])),
            StartupArgs::Paths(vec![PathBuf::from("--help")])
        );
    }

    #[test]
    fn positional_paths_are_preserved() {
        assert_eq!(
            parse_startup_args(args(&["file.png", "folder"])),
            StartupArgs::Paths(vec![PathBuf::from("file.png"), PathBuf::from("folder")])
        );
    }

    #[test]
    fn help_text_documents_usage() {
        assert!(HELP_TEXT.contains("Usage: fastconv-cosmic [OPTIONS] [PATHS]..."));
        assert!(HELP_TEXT.contains("Files or folders to queue on startup"));
        assert!(HELP_TEXT.contains("-h, --help"));
        assert!(HELP_TEXT.contains("without launching the GUI"));
    }
}
