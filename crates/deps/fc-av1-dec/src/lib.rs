//! Pure safe Rust AV1 Main Profile bitstream decoder (`#![forbid(unsafe_code)]`).
//!
//! Built from scratch against the `AOMediaCodec` AV1 Bitstream & Decoding
//! Process Specification v1.0.0 with Errata 1. Zero external dependencies.

#![forbid(unsafe_code)]

#[allow(
    dead_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::manual_ilog2,
    clippy::doc_markdown,
    reason = "internal AV1 bitstream reader uses bounded spec bit-widths and retains spec helpers"
)]
mod bits;
#[allow(
    dead_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::doc_markdown,
    reason = "internal AV1 multisymbol entropy coder mirrors spec equations with bounded ranges"
)]
mod cdf;
#[allow(
    clippy::unreadable_literal,
    clippy::large_const_arrays,
    clippy::doc_markdown,
    reason = "normative AV1 default CDF tables extracted verbatim from the official spec"
)]
mod cdf_tables;
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::unnecessary_wraps,
    clippy::match_same_arms,
    clippy::needless_range_loop,
    reason = "internal AV1 top-level decoder mirrors spec frame lifecycle; managed.rs validates the API"
)]
mod decoder;
#[allow(
    dead_code,
    clippy::enum_variant_names,
    clippy::doc_markdown,
    reason = "normative AV1 specification constants and frame-type names"
)]
mod enums;
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::bool_to_int_with_if,
    clippy::manual_is_multiple_of,
    clippy::cast_lossless,
    clippy::trivially_copy_pass_by_ref,
    clippy::doc_markdown,
    reason = "internal AV1 Section 7.14-7.17 loop filter, CDEF, superres and restoration math"
)]
mod filters;
#[allow(
    dead_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::struct_excessive_bools,
    clippy::too_many_arguments,
    clippy::trivially_copy_pass_by_ref,
    clippy::if_not_else,
    clippy::doc_markdown,
    reason = "internal AV1 frame/ref-slot metadata structures retain full spec fields"
)]
mod frame;
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::if_not_else,
    clippy::needless_range_loop,
    clippy::bool_to_int_with_if,
    clippy::range_plus_one,
    reason = "internal AV1 Section 7.18 film grain synthesis uses bounded spec arithmetic"
)]
mod grain;
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::cast_lossless,
    clippy::needless_range_loop,
    clippy::match_same_arms,
    clippy::comparison_chain,
    clippy::if_not_else,
    clippy::doc_markdown,
    reason = "internal AV1 Section 7.11.3 inter prediction mirrors normative fixed-point equations"
)]
mod inter;
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::fn_params_excessive_bools,
    clippy::needless_range_loop,
    clippy::range_plus_one,
    clippy::bool_to_int_with_if,
    clippy::doc_markdown,
    reason = "internal AV1 Section 7.11.2 intra prediction mirrors normative fixed-point equations"
)]
mod ipred;
pub mod managed;
#[allow(
    dead_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::elidable_lifetime_names,
    clippy::needless_lifetimes,
    clippy::manual_ilog2,
    clippy::nonminimal_bool,
    clippy::if_not_else,
    clippy::comparison_chain,
    clippy::bool_to_int_with_if,
    reason = "internal AV1 Section 7.9/7.10 MFMV, MV stack and warp projection equations"
)]
mod mvs;
#[allow(
    dead_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::needless_late_init,
    clippy::same_functions_in_if_condition,
    clippy::nonminimal_bool,
    clippy::if_not_else,
    clippy::bool_to_int_with_if,
    clippy::useless_conversion,
    clippy::range_plus_one,
    clippy::manual_range_contains,
    reason = "internal AV1 Section 5.3-5.10 OBU/header parsing performs sequential bit reads"
)]
mod obu;
#[allow(
    clippy::unreadable_literal,
    clippy::large_const_arrays,
    clippy::doc_markdown,
    reason = "normative AV1 dequant and quantizer-matrix tables extracted verbatim from the official spec"
)]
mod qm_tables;
#[allow(
    dead_code,
    clippy::doc_markdown,
    reason = "normative scan tables generated from the official AV1 spec"
)]
mod scan_tables;
#[allow(
    dead_code,
    clippy::unreadable_literal,
    clippy::doc_markdown,
    reason = "normative tables generated from the official AV1 spec"
)]
mod tables_gen;
#[allow(
    dead_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::struct_excessive_bools,
    clippy::fn_params_excessive_bools,
    clippy::needless_range_loop,
    clippy::manual_div_ceil,
    clippy::manual_is_multiple_of,
    clippy::manual_range_contains,
    clippy::if_same_then_else,
    clippy::if_not_else,
    clippy::nonminimal_bool,
    clippy::bool_to_int_with_if,
    clippy::range_plus_one,
    clippy::comparison_chain,
    clippy::doc_markdown,
    reason = "internal AV1 Section 5.11 tile decoding mirrors normative syntax and contexts"
)]
mod tile;
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    reason = "internal AV1 Section 7.12/7.13 inverse transform butterflies mirror spec equations"
)]
mod tx;

pub use managed::{
    ColorInfo, ColorPrimaries, ColorRange, Decoder, Error, Frame, MatrixCoefficients, PixelLayout,
    PlaneView8, PlaneView16, Planes, Planes8, Planes16, Result, Settings, TransferCharacteristics,
};
