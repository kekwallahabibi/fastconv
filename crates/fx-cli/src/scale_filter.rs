//! Geometry alignment/max-dimension folding shared by `video`'s spatial
//! filter preflight. Filter execution itself lives in `spatial_filter.rs`.

use fastconv_domain::{VideoCodec, VideoTrackAction, VideoTranscodePlan};

/// Folds the alignment and max-dimension constraints of every encoded video
/// track in a plan into one `(alignment, max_dim)` pair.
#[must_use]
pub(crate) fn video_geometry(plan: &VideoTranscodePlan) -> (u32, u32) {
    let mut encoded = plan
        .items()
        .iter()
        .filter_map(|item| match item.video_action() {
            VideoTrackAction::Encode(mode) => Some(mode.codec().as_video_codec()),
            VideoTrackAction::Copy => None,
        });
    let Some(first) = encoded.next() else {
        return codec_geometry(VideoCodec::Unknown);
    };
    encoded.fold(codec_geometry(first), |(alignment, max_dim), codec| {
        let (codec_alignment, codec_max_dim) = codec_geometry(codec);
        (alignment.max(codec_alignment), max_dim.min(codec_max_dim))
    })
}

fn codec_geometry(codec: VideoCodec) -> (u32, u32) {
    match codec {
        VideoCodec::Mjpeg => (1, 8192),
        VideoCodec::Webp => (1, 16_383),
        VideoCodec::Gif => (1, 65_535),
        VideoCodec::Heic => (1, 131_072),
        VideoCodec::Apng | VideoCodec::Jxl | VideoCodec::Avif => (1, u32::MAX),
        VideoCodec::H264
        | VideoCodec::Hevc
        | VideoCodec::Av1
        | VideoCodec::Vp9
        | VideoCodec::Aac
        | VideoCodec::Opus
        | VideoCodec::Mp3
        | VideoCodec::Vorbis
        | VideoCodec::Flac
        | VideoCodec::Pcm
        | VideoCodec::TimedText
        | VideoCodec::Unknown => (2, 65_535),
    }
}

#[cfg(test)]
mod tests {
    use super::codec_geometry;
    use fastconv_domain::VideoCodec;

    #[test]
    fn codec_geometry_matches_storage_limits() {
        assert_eq!(codec_geometry(VideoCodec::H264), (2, 65_535));
        assert_eq!(codec_geometry(VideoCodec::Webp), (1, 16_383));
        assert_eq!(codec_geometry(VideoCodec::Avif), (1, u32::MAX));
    }
}
