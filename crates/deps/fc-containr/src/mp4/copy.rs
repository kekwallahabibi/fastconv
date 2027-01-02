//! MP4/MOV stream-copy planning: builds the target `TrackSpec` from a
//! source (MP4 or Matroska) track and converts packet timestamps into the
//! target track timescale, preserving the source edit list semantics.

use crate::mp4::boxes::{box_bytes, push_box};
use crate::mp4::mux::build_sample_entry;
use crate::mp4::{AudioCodec, PacketIn, SampleEntrySpec, TrackSpec, VisualCodec};
use crate::util::Seconds;
use crate::{Chapter, EditEntry, EditList, Error, Packet, Timebase, Track, TrackKind};

/// Hard cap on synthesized Matroska DTS-map entries. The demuxer bounds
/// `packets` by its frame cap, but the map is retained for the whole mux
/// loop, so its peak (`sorted_pts` + entries) is charged explicitly here:
/// 8 B + 32 B per entry, well under a second of typical video frames.
const MAX_DTS_MAP_ENTRIES: usize = 8_388_608;

/// Synthesized decode-order timestamp entry for a reordered Matroska track.
#[derive(Debug, Clone, Copy)]
struct DtsEntry {
    offset: u64,
    len: u64,
    pts: i64,
    dts: i64,
}

impl DtsEntry {
    const fn key(self) -> (u64, u64, i64) {
        (self.offset, self.len, self.pts)
    }
}

/// Planned stream copy into ISO-BMFF.
#[derive(Debug, Clone)]
pub struct StreamCopy {
    /// Target track specification (pass to `Muxer::add_track`).
    pub spec: TrackSpec,
    source_timebase: Timebase,
    timescale: u32,
    exact: bool,
    shift_ticks: i128,
    /// End of the visible timeline in target ticks when no edit list is
    /// emitted, together with the PTS of the packet that reaches it. The
    /// caller may have folded final-packet padding into the planned
    /// durations, so only that packet may be clamped - not a reordered
    /// packet that merely shares a large PTS.
    end_limit: Option<(i64, i128)>,
    /// Synthesized decode-order timestamps for reordered Matroska tracks,
    /// sorted by `(offset, len, pts)`, because Matroska blocks carry
    /// presentation timestamps only.
    reordered_dts: Option<Vec<DtsEntry>>,
}

impl StreamCopy {
    /// Plans a stream copy of `track`/`packets` into MP4/MOV with the given
    /// movie timescale.
    ///
    /// # Errors
    /// Returns an error for unsupported source codec records or timestamps
    /// that cannot be represented exactly (when no rounded fallback is
    /// available).
    pub fn plan(track: &Track, packets: &[Packet], movie_timescale: u32) -> Result<Self, Error> {
        let source_timebase = track.timebase;
        let (spec_entry, preferred_timescale) = if let Some(mkv) = &track.matroska {
            spec_from_matroska(track, mkv)?
        } else {
            let entry = track
                .sample_entry()
                .ok_or_else(|| Error::invalid("MP4 track has no sample entry"))?;
            // Keep the source MP4 media timescale: it already represents every
            // timestamp and edit `media_time` exactly, and a reduced target
            // timescale would round them (e.g. a 500 ms trim at timescale 1).
            (
                SampleEntrySpec::Raw(entry.raw.clone()),
                Some(source_timebase.den).filter(|value| *value > 0),
            )
        };
        let (timescale, exact) =
            choose_timescale(track, packets, source_timebase, preferred_timescale);
        let (reordered_dts, first_dts) = build_matroska_dts_map(track, packets)?;
        let shift_seconds = first_dts.map_or_else(
            || first_dts_seconds(packets, source_timebase),
            |pts| {
                Seconds::from_ticks(
                    pts,
                    i128::from(source_timebase.num.max(1)),
                    i128::from(source_timebase.den.max(1)),
                )
            },
        );
        let shift_ticks = convert_seconds(shift_seconds, i128::from(timescale), exact);
        let edit_list = build_target_edit_list(
            track,
            packets,
            source_timebase,
            timescale,
            movie_timescale,
            shift_seconds,
            exact,
        );
        let mut spec = TrackSpec::new(track.kind, timescale, spec_entry);
        spec.language = track.language.clone();
        // Matroska DefaultDuration is in nanoseconds; the muxer wants track
        // ticks so the final sample without a stored duration is not 1 tick.
        if let Some(ns) = track.matroska.as_ref().and_then(|mkv| mkv.default_duration) {
            let ticks = Seconds::from_unsigned_ticks(ns, 1, 1_000_000_000)
                .to_ticks_rounded(i128::from(timescale));
            spec.default_duration = u32::try_from(ticks.max(0)).ok().filter(|value| *value > 0);
        }
        let end_limit = if spec.edit_list.entries.is_empty() {
            visible_end_ticks(packets, source_timebase, timescale, exact, shift_ticks)
        } else {
            None
        };
        spec.edit_list = edit_list;
        if track.kind == crate::TrackKind::Video {
            spec.display_width = track.display_width;
            spec.display_height = track.display_height;
            if spec.display_width == 0 || spec.display_height == 0 {
                if let Some(video) = track.video() {
                    spec.display_width = u32::from(video.width) << 16;
                    spec.display_height = u32::from(video.height) << 16;
                } else if let Some(mkv) = &track.matroska
                    && let Some(video) = &mkv.video
                {
                    spec.display_width =
                        u32::try_from(video.display_width.unwrap_or(video.pixel_width))
                            .unwrap_or(u32::MAX)
                            .saturating_mul(0x1_0000);
                    spec.display_height =
                        u32::try_from(video.display_height.unwrap_or(video.pixel_height))
                            .unwrap_or(u32::MAX)
                            .saturating_mul(0x1_0000);
                }
            }
        }
        Ok(Self {
            spec,
            source_timebase,
            timescale,
            exact,
            shift_ticks,
            end_limit,
            reordered_dts,
        })
    }

    /// Converts one source packet descriptor plus payload into a muxer
    /// packet in the target track timescale.
    ///
    /// # Errors
    /// Returns an error when an exact conversion overflows `i64`.
    pub fn packet<'a>(&self, packet: &Packet, data: &'a [u8]) -> Result<PacketIn<'a>, Error> {
        let num = i128::from(self.source_timebase.num.max(1));
        let den = i128::from(self.source_timebase.den.max(1));
        let target = i128::from(self.timescale);
        let pts = convert_seconds(
            Seconds::from_ticks(packet.pts, num, den),
            target,
            self.exact,
        ) - self.shift_ticks;
        let dts_source = if let Some(map) = &self.reordered_dts {
            let key = (packet.data_offset, packet.data_len, packet.pts);
            let idx = map
                .binary_search_by_key(&key, |entry| entry.key())
                .map_err(|_| {
                    Error::invalid("packet missing from Matroska decode-order timestamp map")
                })?;
            map[idx].dts
        } else {
            packet.dts.unwrap_or(packet.pts)
        };
        let dts = convert_seconds(
            Seconds::from_ticks(dts_source, num, den),
            target,
            self.exact,
        ) - self.shift_ticks;
        let duration = packet.duration.map(|value| {
            convert_seconds(
                Seconds::from_unsigned_ticks(value, num, den),
                target,
                self.exact,
            )
            .max(1)
        });
        // Clamp only the packet that reaches the planned visible end, so
        // padding folded into the planning durations cannot be written back
        // on replay without touching reordered packets.
        let duration = match (self.end_limit, duration) {
            (Some((limit_pts, limit)), Some(duration)) if pts == i128::from(limit_pts) => {
                let end = pts.saturating_add(duration);
                if end > limit {
                    Some(limit.saturating_sub(pts).max(1))
                } else {
                    Some(duration)
                }
            }
            (_, duration) => duration,
        };
        Ok(PacketIn {
            data,
            pts: i64::try_from(pts).map_err(|_| Error::invalid("packet PTS overflow"))?,
            dts: i64::try_from(dts).map_err(|_| Error::invalid("packet DTS overflow"))?,
            duration: duration.map(|value| u64::try_from(value).unwrap_or(u64::MAX)),
            sync: packet.sync,
        })
    }

    /// Converts source chapters for an ISO-BMFF muxer: chapters are kept in
    /// presentation order with their starts/durations rescaled by the
    /// muxer to the movie timescale, so this is a stable clone.
    #[must_use]
    pub fn chapters(chapters: &[Chapter]) -> Vec<Chapter> {
        chapters.to_vec()
    }
}

/// Visible end of `packets` in target ticks and the PTS of the packet that
/// reaches it, or `None` for an empty list.
fn visible_end_ticks(
    packets: &[Packet],
    timebase: Timebase,
    timescale: u32,
    exact: bool,
    shift_ticks: i128,
) -> Option<(i64, i128)> {
    let num = i128::from(timebase.num.max(1));
    let den = i128::from(timebase.den.max(1));
    let target = i128::from(timescale);
    let mut best: Option<(i128, i128)> = None;
    for packet in packets {
        let pts =
            convert_seconds(Seconds::from_ticks(packet.pts, num, den), target, exact) - shift_ticks;
        let end = pts
            + packet.duration.map_or(0, |duration| {
                convert_seconds(
                    Seconds::from_unsigned_ticks(duration, num, den),
                    target,
                    exact,
                )
            });
        if best.is_none_or(|(_, best_end)| end > best_end) {
            best = Some((pts, end));
        }
    }
    best.and_then(|(pts, end)| i64::try_from(pts).ok().map(|pts| (pts, end)))
}

fn convert_seconds(value: Seconds, target_ticks_per_second: i128, exact: bool) -> i128 {
    if exact {
        value
            .to_ticks_exact(target_ticks_per_second)
            .unwrap_or_else(|| value.to_ticks_rounded(target_ticks_per_second))
    } else {
        value.to_ticks_rounded(target_ticks_per_second)
    }
}

fn build_matroska_dts_map(
    track: &Track,
    packets: &[Packet],
) -> Result<(Option<Vec<DtsEntry>>, Option<i64>), Error> {
    let Some(mkv) = &track.matroska else {
        return Ok((None, None));
    };
    // Only video tracks reorder decode vs presentation; audio/subtitle
    // non-monotonic PTS is corrupt input the MP4 muxer must reject loudly.
    if track.kind != TrackKind::Video
        || mkv.codec_id == "S_TEXT/UTF8"
        || !packets.windows(2).any(|w| w[1].pts < w[0].pts)
    {
        return Ok((None, None));
    }
    if packets.len() > MAX_DTS_MAP_ENTRIES {
        return Err(Error::invalid("Matroska DTS map exceeds the entry cap"));
    }
    let mut sorted_pts = Vec::new();
    sorted_pts
        .try_reserve_exact(packets.len())
        .map_err(|_| Error::invalid("Matroska DTS sort buffer allocation failed"))?;
    for packet in packets {
        sorted_pts.push(packet.pts);
    }
    sorted_pts.sort_unstable();
    let origin = sorted_pts.first().copied();
    // Sorted-PTS ranks as DTS keep the presentation timestamp set exact and
    // bound decode-spacing error per frame; accumulating packet durations
    // instead would drift without bound on rounded CFR timestamps. On VFR
    // B-frame tracks the derived sample durations therefore follow the
    // sorted PTS gaps (presentation timing is preserved via ctts).
    let mut map = Vec::new();
    map.try_reserve_exact(packets.len())
        .map_err(|_| Error::invalid("Matroska DTS map allocation failed"))?;
    for (packet, &dts) in packets.iter().zip(&sorted_pts) {
        map.push(DtsEntry {
            offset: packet.data_offset,
            len: packet.data_len,
            pts: packet.pts,
            dts,
        });
    }
    drop(sorted_pts);
    map.sort_unstable_by_key(|entry| entry.key());
    // `binary_search_by_key` returns an arbitrary match, so two packets
    // sharing a key but assigned different DTS cannot be served correctly;
    // fail at plan time instead of corrupting timestamps mid-mux.
    if map
        .windows(2)
        .any(|pair| pair[0].key() == pair[1].key() && pair[0].dts != pair[1].dts)
    {
        return Err(Error::invalid("duplicate packet key in Matroska DTS map"));
    }
    Ok((Some(map), origin))
}

fn first_dts_seconds(packets: &[Packet], timebase: Timebase) -> Seconds {
    let Some(first) = packets.first() else {
        return Seconds::ZERO;
    };
    Seconds::from_ticks(
        first.dts.unwrap_or(first.pts),
        i128::from(timebase.num.max(1)),
        i128::from(timebase.den.max(1)),
    )
}

fn packet_duration_seconds(
    packets: &[Packet],
    index: usize,
    timebase: Timebase,
    default_duration: Option<u64>,
) -> Seconds {
    let packet = &packets[index];
    if let Some(duration) = packet.duration {
        return Seconds::from_unsigned_ticks(
            duration,
            i128::from(timebase.num.max(1)),
            i128::from(timebase.den.max(1)),
        );
    }
    if let Some(next) = packets.get(index + 1) {
        let delta = next
            .dts
            .unwrap_or(next.pts)
            .saturating_sub(packet.dts.unwrap_or(packet.pts));
        if delta > 0 {
            return Seconds::from_ticks(
                delta,
                i128::from(timebase.num.max(1)),
                i128::from(timebase.den.max(1)),
            );
        }
    }
    match default_duration {
        Some(duration) => Seconds::new(
            i128::from(duration).saturating_mul(i128::from(timebase.num.max(1))),
            i128::from(timebase.den.max(1)),
        ),
        None => Seconds::new(
            i128::from(timebase.num.max(1)),
            i128::from(timebase.den.max(1)),
        ),
    }
}

fn choose_timescale(
    track: &Track,
    packets: &[Packet],
    timebase: Timebase,
    preferred: Option<u32>,
) -> (u32, bool) {
    const CAP: u128 = 10_000_000;
    if let Some(value) = preferred.filter(|value| *value > 0) {
        // Preferred timescales (source MP4 timescale preserved, or audio
        // sample rate) represent source ticks exactly only when they equal
        // the source timescale or the timestamps land on whole ticks.
        let exact = timestamps_exact_at(packets, track, timebase, value);
        return (value, exact);
    }
    // Least common denominator of all timestamp fractions, capped.
    let mut common: u128 = 1;
    let num = i128::from(timebase.num.max(1));
    let den = i128::from(timebase.den.max(1));
    let mut feasible = true;
    for packet in packets {
        for ticks in [packet.pts, packet.dts.unwrap_or(packet.pts)] {
            let seconds = Seconds::from_ticks(ticks, num, den);
            let Some(next) = crate::util::lcm_capped(
                common,
                u128::try_from(seconds.den).unwrap_or(u128::MAX),
                CAP,
            ) else {
                feasible = false;
                break;
            };
            common = next;
        }
        if !feasible {
            break;
        }
        if let Some(duration) = packet.duration {
            let seconds = Seconds::from_unsigned_ticks(duration, num, den);
            let Some(next) = crate::util::lcm_capped(
                common,
                u128::try_from(seconds.den).unwrap_or(u128::MAX),
                CAP,
            ) else {
                feasible = false;
                break;
            };
            common = next;
        }
    }
    if feasible && common > 0 && common <= u128::from(u32::MAX) {
        (u32::try_from(common).unwrap_or(1_000_000), true)
    } else {
        (1_000_000, false)
    }
}

fn timestamps_exact_at(
    packets: &[Packet],
    track: &Track,
    timebase: Timebase,
    timescale: u32,
) -> bool {
    if timebase.num == 1 && timebase.den == timescale {
        return true;
    }
    let num = i128::from(timebase.num.max(1));
    let den = i128::from(timebase.den.max(1));
    let default_duration = track.matroska.as_ref().and_then(|mkv| mkv.default_duration);
    packets.iter().enumerate().all(|(index, packet)| {
        let pts = Seconds::from_ticks(packet.pts, num, den);
        let dts = Seconds::from_ticks(packet.dts.unwrap_or(packet.pts), num, den);
        let duration = packet_duration_seconds(packets, index, timebase, default_duration);
        pts.to_ticks_exact(i128::from(timescale)).is_some()
            && dts.to_ticks_exact(i128::from(timescale)).is_some()
            && duration.to_ticks_exact(i128::from(timescale)).is_some()
    })
}

fn build_target_edit_list(
    track: &Track,
    packets: &[Packet],
    timebase: Timebase,
    timescale: u32,
    movie_timescale: u32,
    shift_seconds: Seconds,
    exact: bool,
) -> EditList {
    let target = i128::from(timescale);
    let movie_target = i128::from(i64::from(movie_timescale.max(1)));
    let src_num = i128::from(timebase.num.max(1));
    let src_den = i128::from(timebase.den.max(1));
    if !track.edit_list.entries.is_empty() {
        return converted_source_edit_list(
            track,
            src_num,
            src_den,
            target,
            movie_target,
            movie_timescale,
            shift_seconds,
            exact,
        );
    }
    if let Some(list) = codec_delay_edit_list(
        track,
        packets,
        timebase,
        target,
        movie_target,
        movie_timescale,
        shift_seconds,
    ) {
        return list;
    }
    shifted_start_edit_list(
        track,
        packets,
        timebase,
        src_num,
        src_den,
        movie_target,
        movie_timescale,
        shift_seconds,
    )
}

#[allow(clippy::too_many_arguments)]
fn converted_source_edit_list(
    track: &Track,
    src_num: i128,
    src_den: i128,
    target: i128,
    movie_target: i128,
    movie_timescale: u32,
    shift_seconds: Seconds,
    exact: bool,
) -> EditList {
    let src_movie = i128::from(i64::from(track.edit_list.movie_timescale.max(1)));
    let shift_ticks = convert_seconds(shift_seconds, target, exact);
    let entries = track
        .edit_list
        .entries
        .iter()
        .map(|entry| {
            let segment_seconds = Seconds::new(i128::from(entry.segment_duration), src_movie);
            let segment_duration =
                u64::try_from(convert_seconds(segment_seconds, movie_target, false)).unwrap_or(0);
            let media_time = if entry.is_empty() {
                i128::from(EditEntry::EMPTY_MEDIA_TIME)
            } else {
                let media_seconds = Seconds::from_ticks(entry.media_time, src_num, src_den);
                convert_seconds(media_seconds, target, exact) - shift_ticks
            };
            EditEntry {
                segment_duration,
                media_time: i64::try_from(media_time).unwrap_or(i64::MAX),
                media_rate: entry.media_rate,
            }
        })
        .collect();
    EditList {
        movie_timescale,
        entries,
    }
}

#[allow(clippy::too_many_arguments)]
fn codec_delay_edit_list(
    track: &Track,
    packets: &[Packet],
    timebase: Timebase,
    target: i128,
    movie_target: i128,
    movie_timescale: u32,
    shift_seconds: Seconds,
) -> Option<EditList> {
    // Matroska CodecDelay expresses audio priming: mirror it as an edit
    // that skips the priming samples. Opus already carries its pre-skip in
    // `dOps`, so an edit list would trim the same samples twice.
    let mkv = track.matroska.as_ref()?;
    if mkv.codec_id == "A_OPUS" {
        return None;
    }
    let codec_delay_ns = i128::from(mkv.codec_delay);
    if codec_delay_ns == 0 || packets.is_empty() {
        return None;
    }
    let src_num = i128::from(timebase.num.max(1));
    let src_den = i128::from(timebase.den.max(1));
    let delay_seconds = Seconds::new(codec_delay_ns, 1_000_000_000);
    let media_time = convert_seconds(delay_seconds, target, false);
    let visible_end = packets
        .iter()
        .enumerate()
        .map(|(index, packet)| {
            let pts = Seconds::from_ticks(packet.pts, src_num, src_den);
            let duration = packet_duration_seconds(
                packets,
                index,
                timebase,
                track.matroska.as_ref().and_then(|mkv| mkv.default_duration),
            );
            pts + duration
        })
        .fold(Seconds::ZERO, |acc, value| {
            if value.num * acc.den > acc.num * value.den {
                value
            } else {
                acc
            }
        });
    let visible = visible_end - delay_seconds - shift_seconds;
    let segment = u64::try_from(convert_seconds(visible, movie_target, false))
        .unwrap_or(0)
        .max(1);
    Some(EditList {
        movie_timescale,
        entries: vec![EditEntry {
            segment_duration: segment,
            media_time: i64::try_from(media_time).unwrap_or(0),
            media_rate: EditEntry::NORMAL_RATE,
        }],
    })
}

#[allow(clippy::too_many_arguments)]
fn shifted_start_edit_list(
    track: &Track,
    packets: &[Packet],
    timebase: Timebase,
    src_num: i128,
    src_den: i128,
    movie_target: i128,
    movie_timescale: u32,
    shift_seconds: Seconds,
) -> EditList {
    if shift_seconds.num == 0 || packets.is_empty() {
        return EditList {
            movie_timescale,
            entries: Vec::new(),
        };
    }
    // Preserve a non-zero absolute start as an empty edit delay.
    let delay = u64::try_from(convert_seconds(shift_seconds, movie_target, false)).unwrap_or(0);
    if delay == 0 {
        return EditList {
            movie_timescale,
            entries: Vec::new(),
        };
    }
    let mut max_end = Seconds::ZERO;
    for (index, packet) in packets.iter().enumerate() {
        let pts = Seconds::from_ticks(packet.pts, src_num, src_den);
        let end = pts
            + packet_duration_seconds(
                packets,
                index,
                timebase,
                track.matroska.as_ref().and_then(|mkv| mkv.default_duration),
            );
        if end.num * max_end.den > max_end.num * end.den {
            max_end = end;
        }
    }
    let visible = max_end - packets_first_pts(packets, src_num, src_den);
    let segment = u64::try_from(convert_seconds(visible, movie_target, false))
        .unwrap_or(0)
        .max(1);
    EditList {
        movie_timescale,
        entries: vec![
            EditEntry {
                segment_duration: delay,
                media_time: EditEntry::EMPTY_MEDIA_TIME,
                media_rate: EditEntry::NORMAL_RATE,
            },
            EditEntry {
                segment_duration: segment,
                media_time: 0,
                media_rate: EditEntry::NORMAL_RATE,
            },
        ],
    }
}

fn packets_first_pts(packets: &[Packet], num: i128, den: i128) -> Seconds {
    let mut best = Seconds::ZERO;
    for (index, packet) in packets.iter().enumerate() {
        let pts = Seconds::from_ticks(packet.pts, num, den);
        if index == 0 || pts.num * best.den < best.num * pts.den {
            best = pts;
        }
    }
    best
}

/// Builds the target sample-entry specification from a Matroska track.
/// Returns the entry plus an optional preferred media timescale.
fn spec_from_matroska(
    _track: &Track,
    mkv: &crate::matroska::MatroskaTrack,
) -> Result<(SampleEntrySpec, Option<u32>), Error> {
    let private = mkv.codec_private.clone().unwrap_or_default();
    let (video_width, video_height) = mkv.video.as_ref().map_or((0_u16, 0_u16), |video| {
        (
            u16::try_from(video.pixel_width).unwrap_or(u16::MAX),
            u16::try_from(video.pixel_height).unwrap_or(u16::MAX),
        )
    });
    if let Some(audio) = audio_spec_from_matroska(mkv, &private) {
        return audio;
    }
    Ok(match mkv.codec_id.as_str() {
        "V_MPEG4/ISO/AVC" => (
            SampleEntrySpec::Visual {
                codec: VisualCodec::Avc,
                config: private,
                width: video_width,
                height: video_height,
            },
            None,
        ),
        "V_MPEGH/ISO/HEVC" => (
            SampleEntrySpec::Visual {
                codec: VisualCodec::Hevc,
                config: private,
                width: video_width,
                height: video_height,
            },
            None,
        ),
        "V_AV1" => (
            SampleEntrySpec::Visual {
                codec: VisualCodec::Av1,
                config: private,
                width: video_width,
                height: video_height,
            },
            None,
        ),
        "V_VP9" => {
            let vpcc = crate::util::codec_private_to_vpcc(&private);
            let vpcc =
                vpcc.ok_or_else(|| Error::invalid("VP9 CodecPrivate cannot be converted to vpcC"))?;
            let raw = build_vp09_entry(video_width, video_height, &vpcc)?;
            (SampleEntrySpec::Raw(raw), None)
        }
        "S_TEXT/UTF8" => (SampleEntrySpec::Raw(build_tx3g_entry()), None),
        other => {
            return Err(Error::invalid(format!(
                "codec {other} cannot be stream-copied into MP4/MOV"
            )));
        }
    })
}

fn audio_spec_from_matroska(
    mkv: &crate::matroska::MatroskaTrack,
    private: &[u8],
) -> Option<Result<(SampleEntrySpec, Option<u32>), Error>> {
    let audio_rate = mkv.audio.as_ref().and_then(|audio| {
        let rate = audio.sampling_frequency;
        if rate.is_finite() && rate.fract() == 0.0 && rate > 0.0 && rate <= f64::from(u32::MAX) {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            Some(rate as u32)
        } else {
            None
        }
    });
    let audio_channels = mkv
        .audio
        .as_ref()
        .and_then(|audio| u16::try_from(audio.channels).ok())
        .filter(|value| *value > 0)
        .unwrap_or(2);
    match mkv.codec_id.as_str() {
        "A_AAC" => {
            if private.is_empty() {
                return Some(Err(Error::invalid("A_AAC track has no CodecPrivate")));
            }
            Some(Ok((
                SampleEntrySpec::Audio {
                    codec: AudioCodec::Aac,
                    config: crate::util::esds_body(0x40, private),
                    channels: audio_channels,
                    sample_rate: audio_rate.unwrap_or(48_000),
                },
                Some(audio_rate.unwrap_or(48_000)),
            )))
        }
        "A_MPEG/L3" => Some(Ok((
            SampleEntrySpec::Audio {
                codec: AudioCodec::Mp3,
                config: crate::util::esds_body(0x69, &[]),
                channels: audio_channels,
                sample_rate: audio_rate.unwrap_or(44_100),
            },
            Some(audio_rate.unwrap_or(44_100)),
        ))),
        "A_OPUS" => match crate::util::opus_head_to_dops(private) {
            Ok(dops) => Some(Ok((
                SampleEntrySpec::Audio {
                    codec: AudioCodec::Opus,
                    config: dops,
                    channels: audio_channels,
                    sample_rate: 48_000,
                },
                Some(48_000),
            ))),
            Err(err) => Some(Err(err)),
        },
        "A_FLAC" => Some(Ok((
            SampleEntrySpec::Raw(build_flac_entry(
                mkv,
                audio_channels,
                audio_rate.unwrap_or(48_000),
            )),
            Some(audio_rate.unwrap_or(48_000)),
        ))),
        _ => None,
    }
}

fn build_vp09_entry(width: u16, height: u16, vpcc_body: &[u8]) -> Result<Vec<u8>, Error> {
    let spec = SampleEntrySpec::Visual {
        codec: VisualCodec::Vp9,
        config: vpcc_body.to_vec(),
        width,
        height,
    };
    build_sample_entry(&spec)
}

fn build_flac_entry(
    mkv: &crate::matroska::MatroskaTrack,
    channels: u16,
    sample_rate: u32,
) -> Vec<u8> {
    let private = mkv.codec_private.clone().unwrap_or_default();
    let chain: &[u8] = if private.starts_with(b"fLaC") {
        &private[4..]
    } else {
        &private
    };
    let mut dfla = Vec::with_capacity(chain.len().saturating_add(4));
    dfla.extend_from_slice(&[0; 4]);
    dfla.extend_from_slice(chain);
    let mut body = Vec::with_capacity(28 + dfla.len() + 8);
    body.extend_from_slice(&[0; 6]);
    body.extend_from_slice(&1_u16.to_be_bytes());
    body.extend_from_slice(&[0; 8]);
    body.extend_from_slice(&channels.to_be_bytes());
    let bits = mkv
        .audio
        .as_ref()
        .and_then(|audio| audio.bit_depth)
        .and_then(|value| u16::try_from(value).ok())
        .unwrap_or(16);
    body.extend_from_slice(&bits.to_be_bytes());
    body.extend_from_slice(&[0; 4]);
    let rate_field = if sample_rate <= 0xFFFF {
        sample_rate << 16
    } else {
        0
    };
    body.extend_from_slice(&rate_field.to_be_bytes());
    body.extend_from_slice(&box_bytes(b"dfLa", &dfla));
    box_bytes(b"fLaC", &body)
}

fn build_tx3g_entry() -> Vec<u8> {
    // `tx3g` (3GPP TS 26.245) sample entry: the SampleEntry header, the
    // mandatory display/box/style records, then a font table.
    let mut body = Vec::with_capacity(8 + 30 + 24);
    body.extend_from_slice(&[0; 6]); // reserved
    body.extend_from_slice(&1_u16.to_be_bytes()); // data reference index
    body.extend_from_slice(&0_u32.to_be_bytes()); // display flags
    body.push(0); // horizontal justification (left)
    body.push(0); // vertical justification (top)
    body.extend_from_slice(&[0, 0, 0, 0]); // background colour (RGBA)
    // BoxRecord: top, left, bottom, right.
    for edge in [0_i16; 4] {
        body.extend_from_slice(&edge.to_be_bytes());
    }
    // StyleRecord: one default style covering every character.
    body.extend_from_slice(&0_u16.to_be_bytes()); // start char
    body.extend_from_slice(&u16::MAX.to_be_bytes()); // end char
    body.extend_from_slice(&1_u16.to_be_bytes()); // font ID
    body.push(0); // face style flags
    body.push(12); // font size
    body.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF]); // text colour (RGBA)
    // ftab: one font entry matching the style's font ID.
    let mut ftab = Vec::new();
    ftab.extend_from_slice(&1_u16.to_be_bytes()); // entry count
    ftab.extend_from_slice(&1_u16.to_be_bytes()); // font ID
    ftab.push(5); // font name length
    ftab.extend_from_slice(b"Serif");
    push_box(&mut body, b"ftab", &ftab);
    box_bytes(b"tx3g", &body)
}
