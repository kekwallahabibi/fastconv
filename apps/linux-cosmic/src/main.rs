#![forbid(unsafe_code)]

//! COSMIC desktop front-end for fastconv.

use std::path::PathBuf;

fn main() -> iced::Result {
    // Every positional argument is a file or folder to queue on startup.
    let paths: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    fastconv_cosmic::app::run_with_paths(paths)
}
