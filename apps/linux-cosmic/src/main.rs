#![forbid(unsafe_code)]

//! COSMIC desktop front-end for fastconv.

fn main() -> iced::Result {
    fastconv_cosmic::app::run()
}
