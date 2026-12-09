//! In-tree `UniFFI` binding generator.
//!
//! Built only with `--features bindgen` (the `uniffi/cli` dependency lives
//! behind that feature), so the shipped `libfastconv_ffi` never links codegen
//! machinery. Usage:
//!
//! ```text
//! cargo run --manifest-path crates/ffi/Cargo.toml --features bindgen \
//!     --bin uniffi-bindgen -- generate --library <libfastconv_ffi.so> \
//!     --language kotlin --out-dir <dir>
//! ```

fn main() {
    uniffi::uniffi_bindgen_main();
}
