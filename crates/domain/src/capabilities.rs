//! Pure data model describing the codecs, containers and hardware backends
//! compiled into the running build.
//!
//! The list values are `&'static str` so the snapshot is allocation-free to
//! describe and can be compared in tests without owning any strings. The
//! pipeline populates it from `cfg!(feature = ...)` checks, which means a
//! caller can never observe a capability that the linked code does not have.

/// Deterministic snapshot of everything this build can decode, encode and
/// mux, plus which optional hardware backends were compiled in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledCapabilities {
    /// Resolved build profile: `all-codecs`, `mobile-99-jxl`, `mobile-99`,
    /// `mobile-99-hw` or `custom`.
    pub profile_name: &'static str,
    /// Still-image input formats.
    pub image_inputs: Vec<&'static str>,
    /// Still-image output formats.
    pub image_outputs: Vec<&'static str>,
    /// Audio input formats and containers.
    pub audio_inputs: Vec<&'static str>,
    /// Audio output formats and containers.
    pub audio_outputs: Vec<&'static str>,
    /// Video containers accepted as input and produced as output.
    pub video_containers: Vec<&'static str>,
    /// CPU video decoders.
    pub video_decode_codecs: Vec<&'static str>,
    /// CPU video encoders.
    pub video_encode_codecs: Vec<&'static str>,
    /// Animation output containers.
    pub animated_outputs: Vec<&'static str>,
    /// Whether the Android `MediaCodec` backend is compiled in.
    pub mediacodec_compiled: bool,
    /// Whether `MediaCodec` hardware video *output* (encode) is compiled in.
    pub mediacodec_video_output_supported: bool,
    /// Whether the NVIDIA `NVENC` backend is compiled in.
    pub nvenc_compiled: bool,
}
