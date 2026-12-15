//! Compiled-in capability snapshot for this build.
//!
//! Every entry is derived from the same `cfg!(feature = ...)` predicates that
//! gate the codec modules, so the reported list cannot drift from the linked
//! code. The FFI bridge re-exports this snapshot verbatim to mobile callers.

use fastconv_domain::CompiledCapabilities;

/// Describes the codecs, containers and hardware backends compiled into this
/// build of `fastconv-pipeline`.
#[must_use]
pub fn compiled_capabilities() -> CompiledCapabilities {
    CompiledCapabilities {
        profile_name: profile_name(),
        image_inputs: image_inputs(),
        image_outputs: image_outputs(),
        audio_inputs: audio_inputs(),
        audio_outputs: audio_outputs(),
        video_containers: video_containers(),
        video_decode_codecs: video_decode_codecs(),
        video_encode_codecs: video_encode_codecs(),
        animated_outputs: animated_outputs(),
        mediacodec_compiled: crate::gpu::mediacodec::mediacodec_compiled_in(),
        mediacodec_video_output_supported:
            crate::gpu::mediacodec::mediacodec_video_output_supported(),
        nvenc_compiled: cfg!(feature = "nvenc"),
    }
}

/// Profile precedence is explicit: a superset profile must never be reported
/// as one of the narrower presets it happens to include.
fn profile_name() -> &'static str {
    if cfg!(feature = "all-codecs") {
        "all-codecs"
    } else if cfg!(feature = "mobile-99-jxl") {
        "mobile-99-jxl"
    } else if cfg!(feature = "mobile-99") {
        "mobile-99"
    } else if cfg!(feature = "mobile-99-hw") {
        "mobile-99-hw"
    } else {
        "custom"
    }
}

fn image_inputs() -> Vec<&'static str> {
    let mut formats = vec!["png", "jpeg", "webp", "gif"];
    for (enabled, name) in [
        (cfg!(feature = "img-bmp"), "bmp"),
        (cfg!(feature = "img-qoi"), "qoi"),
        (cfg!(feature = "img-tiff"), "tiff"),
        (cfg!(feature = "img-jxl"), "jxl"),
        (cfg!(feature = "img-avif-dec"), "avif"),
        (cfg!(feature = "img-heic-dec"), "heic"),
        (cfg!(feature = "img-ico"), "ico"),
        (cfg!(feature = "img-pnm"), "pnm"),
    ] {
        if enabled {
            formats.push(name);
        }
    }
    formats
}

fn image_outputs() -> Vec<&'static str> {
    let mut formats = vec!["png", "jpeg", "webp", "gif"];
    for (enabled, name) in [
        (cfg!(feature = "img-bmp"), "bmp"),
        (cfg!(feature = "img-qoi"), "qoi"),
        (cfg!(feature = "img-tiff"), "tiff"),
        (cfg!(feature = "img-jxl"), "jxl"),
        (cfg!(feature = "img-avif-enc"), "avif"),
        (cfg!(feature = "img-heic-enc"), "heic"),
        (cfg!(feature = "img-ico"), "ico"),
        (cfg!(feature = "img-pnm"), "pnm"),
    ] {
        if enabled {
            formats.push(name);
        }
    }
    formats
}

fn audio_inputs() -> Vec<&'static str> {
    let mut formats = vec!["wav", "flac", "mp3", "ogg", "opus", "aac", "m4a"];
    if cfg!(feature = "audio-aiff") {
        formats.push("aiff");
    }
    if cfg!(feature = "audio-alac") {
        formats.push("alac");
    }
    formats
}

fn audio_outputs() -> Vec<&'static str> {
    let mut formats = vec!["wav", "flac", "opus", "ogg", "mp3", "aac", "m4a"];
    if cfg!(feature = "audio-aiff") {
        formats.push("aiff");
    }
    if cfg!(feature = "audio-alac") {
        formats.push("alac");
    }
    formats
}

fn video_containers() -> Vec<&'static str> {
    let mut containers = vec!["mp4", "mkv", "webm", "mov"];
    if cfg!(feature = "container-avi") {
        containers.push("avi");
    }
    if cfg!(feature = "container-mpegts") {
        containers.push("ts");
    }
    containers
}

fn video_decode_codecs() -> Vec<&'static str> {
    // MJPEG is the one video codec with no feature gate: `jpeg-encoder` and the
    // in-tree JPEG decoder are unconditional dependencies.
    let mut codecs = vec!["mjpeg"];
    if cfg!(feature = "video-cpu-h264-dec") {
        codecs.push("h264");
    }
    if cfg!(feature = "video-cpu-h265-dec") {
        codecs.push("hevc");
    }
    if cfg!(feature = "video-cpu-av1-dec") {
        codecs.push("av1");
    }
    if cfg!(feature = "video-cpu-vp9-dec") {
        codecs.push("vp9");
    }
    codecs
}

fn video_encode_codecs() -> Vec<&'static str> {
    let mut codecs = vec!["mjpeg"];
    if cfg!(feature = "video-cpu-h264-enc") {
        codecs.push("h264");
    }
    if cfg!(feature = "video-cpu-av1-enc") {
        codecs.push("av1");
    }
    if cfg!(feature = "video-cpu-vp9-enc") {
        codecs.push("vp9");
    }
    codecs
}

fn animated_outputs() -> Vec<&'static str> {
    let mut outputs = vec!["gif", "webp", "apng"];
    if cfg!(feature = "img-jxl") {
        outputs.push("jxl");
    }
    if cfg!(feature = "img-avif-enc") {
        outputs.push("avif");
    }
    if cfg!(feature = "img-heic-enc") {
        outputs.push("heic");
    }
    outputs
}

#[cfg(test)]
mod tests {
    use super::compiled_capabilities;

    /// Always-present entries must lead every list, and gated entries must be
    /// present exactly when their feature is. Running under any profile (the
    /// default all-codecs build or a stripped mobile one) keeps this honest.
    #[test]
    fn snapshot_matches_the_feature_gates() {
        let caps = compiled_capabilities();
        assert!(
            caps.image_inputs
                .starts_with(&["png", "jpeg", "webp", "gif"])
        );
        assert!(
            caps.image_outputs
                .starts_with(&["png", "jpeg", "webp", "gif"])
        );
        assert!(
            caps.audio_inputs
                .starts_with(&["wav", "flac", "mp3", "ogg", "opus", "aac", "m4a"])
        );
        assert!(
            caps.audio_outputs
                .starts_with(&["wav", "flac", "opus", "ogg", "mp3", "aac", "m4a"])
        );
        assert!(
            caps.video_containers
                .starts_with(&["mp4", "mkv", "webm", "mov"])
        );
        assert_eq!(caps.video_decode_codecs.first(), Some(&"mjpeg"));
        assert_eq!(caps.video_encode_codecs.first(), Some(&"mjpeg"));
        assert!(caps.animated_outputs.starts_with(&["gif", "webp", "apng"]));

        for (list, present, name, feature) in [
            (
                &caps.image_inputs,
                cfg!(feature = "img-bmp"),
                "bmp",
                "img-bmp",
            ),
            (
                &caps.image_inputs,
                cfg!(feature = "img-jxl"),
                "jxl",
                "img-jxl",
            ),
            (
                &caps.image_outputs,
                cfg!(feature = "img-avif-enc"),
                "avif",
                "img-avif-enc",
            ),
            (
                &caps.audio_inputs,
                cfg!(feature = "audio-aiff"),
                "aiff",
                "audio-aiff",
            ),
            (
                &caps.video_containers,
                cfg!(feature = "container-avi"),
                "avi",
                "container-avi",
            ),
            (
                &caps.video_decode_codecs,
                cfg!(feature = "video-cpu-h264-dec"),
                "h264",
                "video-cpu-h264-dec",
            ),
            (
                &caps.video_encode_codecs,
                cfg!(feature = "video-cpu-vp9-enc"),
                "vp9",
                "video-cpu-vp9-enc",
            ),
            (
                &caps.animated_outputs,
                cfg!(feature = "img-heic-enc"),
                "heic",
                "img-heic-enc",
            ),
        ] {
            assert_eq!(
                list.contains(&name),
                present,
                "'{name}' must follow feature '{feature}'"
            );
        }
        assert_eq!(
            caps.mediacodec_compiled,
            crate::gpu::mediacodec::mediacodec_compiled_in()
        );
        assert_eq!(
            caps.mediacodec_video_output_supported,
            crate::gpu::mediacodec::mediacodec_video_output_supported()
        );
        assert_eq!(caps.nvenc_compiled, cfg!(feature = "nvenc"));
    }

    /// Full-parity audit: under `all-codecs` the snapshot must report exactly
    /// the desktop surface (12 image inputs/outputs, 6 animated outputs, 9
    /// audio inputs/outputs, 6 video containers and the CPU video codecs) so
    /// the Android default build advertises the same formats as desktop. Slim
    /// profiles keep their narrower lists via the feature-gate test above.
    #[test]
    fn all_codecs_snapshot_has_full_format_parity() {
        let caps = compiled_capabilities();
        if cfg!(feature = "all-codecs") {
            assert_eq!(caps.profile_name, "all-codecs");
            assert_eq!(
                caps.image_inputs,
                vec![
                    "png", "jpeg", "webp", "gif", "bmp", "qoi", "tiff", "jxl", "avif", "heic",
                    "ico", "pnm"
                ],
                "{caps:?}"
            );
            assert_eq!(
                caps.image_outputs,
                vec![
                    "png", "jpeg", "webp", "gif", "bmp", "qoi", "tiff", "jxl", "avif", "heic",
                    "ico", "pnm"
                ],
                "{caps:?}"
            );
            assert_eq!(
                caps.animated_outputs,
                vec!["gif", "webp", "apng", "jxl", "avif", "heic"],
                "{caps:?}"
            );
            assert_eq!(
                caps.audio_inputs,
                vec![
                    "wav", "flac", "mp3", "ogg", "opus", "aac", "m4a", "aiff", "alac"
                ],
                "{caps:?}"
            );
            assert_eq!(
                caps.audio_outputs,
                vec![
                    "wav", "flac", "opus", "ogg", "mp3", "aac", "m4a", "aiff", "alac"
                ],
                "{caps:?}"
            );
            assert_eq!(
                caps.video_containers,
                vec!["mp4", "mkv", "webm", "mov", "avi", "ts"],
                "{caps:?}"
            );
            assert_eq!(
                caps.video_decode_codecs,
                vec!["mjpeg", "h264", "hevc", "av1", "vp9"],
                "{caps:?}"
            );
            assert_eq!(
                caps.video_encode_codecs,
                vec!["mjpeg", "h264", "av1", "vp9"],
                "{caps:?}"
            );
        }
        assert_eq!(
            caps.mediacodec_compiled,
            crate::gpu::mediacodec::mediacodec_compiled_in()
        );
        assert_eq!(
            caps.mediacodec_video_output_supported,
            crate::gpu::mediacodec::mediacodec_video_output_supported()
        );
    }

    #[test]
    fn profile_name_uses_strict_precedence() {
        let name = compiled_capabilities().profile_name;
        let expected = if cfg!(feature = "all-codecs") {
            "all-codecs"
        } else if cfg!(feature = "mobile-99-jxl") {
            "mobile-99-jxl"
        } else if cfg!(feature = "mobile-99") {
            "mobile-99"
        } else if cfg!(feature = "mobile-99-hw") {
            "mobile-99-hw"
        } else {
            "custom"
        };
        assert_eq!(name, expected);
    }
}
