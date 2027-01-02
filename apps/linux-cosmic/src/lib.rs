#![forbid(unsafe_code)]

//! Headless-testable core of the COSMIC GUI.
//!
//! `app` holds only rendering/Elm wiring; every decision, validation and
//! conversion lives in the other modules so it can be tested without a display.

pub mod app;
pub(crate) mod blocking;
pub mod branding;
pub mod file_dialog;
pub mod frames;
pub mod fx_bridge;
pub mod icons;
pub mod model;
pub mod options;
pub mod probe_bridge;
pub mod runner;
pub mod stack;
pub mod theme;

#[cfg(test)]
pub(crate) mod test_support;
