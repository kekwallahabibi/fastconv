//! Matroska stream-copy planning: builds the target `TrackSpec` from a
//! source (MP4 or Matroska) track and converts packet timestamps into the
//! spec's nanosecond-based timebase. [`StreamCopy::plan`] requires every
//! converted timestamp to land on a whole segment tick at the shared
//! [`StreamCopy::timestamp_scale`]; [`StreamCopy::plan_rounded`] rounds to
//! microsecond ticks instead.

use crate::mkv::{PacketIn, TrackSpec};
use crate::util::Seconds;
use crate::{Error, Packet, Timebase, Track, TrackKind};

/// How source edit information maps onto Matroska timestamps.
#[derive(Debug, Clone, Copy)]
enum EditMode {
    /// Preserve absolute presentation timestamps.
    Plain,
    /// Retain priming packets and expose the skipped amount as `CodecDelay`.
    Priming {
        base: Seconds,
        visible_end: Option<Seconds>,
    },
    /// Drop packets outside the visible window and rebase by `base`.
    Trim {
        base: Seconds,
        visible_start: Seconds,
        visible_end: Option<Seconds>,
    },
}

/// Planned stream copy into Matroska/WebM.
#[derive(Debug, Clone)]
pub struct StreamCopy {
    /// Target track specification (pass to `Muxer::add_track`).
    pub spec: TrackSpec,
    source_timebase: Timebase,
    /// Nanoseconds per tick of the spec timebase.
    unit_ns: u64,
    rounded: bool,
    edit_mode: EditMode,
    /// Source samples are ISO-BMFF `tx3g`/`text` payloads (length-prefixed
    /// text plus modifier boxes) that must be reduced to plain UTF-8 for
    /// `S_TEXT/UTF8`.
    tx3g_text: bool,
}

impl StreamCopy {
    /// Plans an exact stream copy.
    ///
    /// # Errors
    /// Returns an error for unsupported source codecs or timestamps that
    /// are not whole nanoseconds.
    pub fn plan(track: &Track, packets: &[Packet]) -> Result<Self, Error> {
        Self::plan_inner(track, packets, false)
    }

    /// Plans a stream copy rounding timestamps to microsecond ticks.
    ///
    /// # Errors
    /// Returns an error for unsupported source codecs.
    pub fn plan_rounded(track: &Track, packets: &[Packet], _tick_ns: u64) -> Result<Self, Error> {
        Self::plan_inner(track, packets, true)
    }

    fn plan_inner(track: &Track, packets: &[Packet], rounded: bool) -> Result<Self, Error> {
        let source_timebase = track.timebase;
        let mut spec = build_spec(track)?;
        let edit_mode = build_edit_mode(track, packets, source_timebase, &mut spec)?;
        let base = match edit_mode {
            EditMode::Plain => Seconds::ZERO,
            EditMode::Priming { base, .. } | EditMode::Trim { base, .. } => base,
        };
        let visible_end = visible_end_of(edit_mode);
        // A packet that overlaps the trim start is kept for decoding, but the
        // trim rebases it before zero. Matroska block timestamps are never
        // negative, so refuse the edit during planning instead of failing
        // during replay.
        let num = i128::from(source_timebase.num.max(1));
        let den = i128::from(source_timebase.den.max(1));
        for packet in packets {
            let pts = Seconds::from_ticks(packet.pts, num, den);
            let duration = packet
                .duration
                .map(|duration| Seconds::from_unsigned_ticks(duration, num, den));
            if let Some((out_pts, _)) = packet_window(edit_mode, pts, duration)
                && cmp_seconds(out_pts, Seconds::ZERO) == std::cmp::Ordering::Less
            {
                return Err(Error::invalid(
                    "edit list starts inside a packet; the leading trim has no non-negative Matroska timestamp",
                ));
            }
        }
        let unit_ns = if rounded {
            1000
        } else {
            exact_unit_ns(track, packets, source_timebase, base, visible_end).ok_or_else(|| {
                Error::invalid(
                    "packet timestamps are not whole nanoseconds; use the rounded planner",
                )
            })?
        };
        spec.timebase = Timebase::from_nanoseconds(u32::try_from(unit_ns).unwrap_or(u32::MAX));
        if rounded || unit_ns > u64::from(u32::MAX) {
            // The rounded fallback (and oversized exact units) use the
            // microsecond tick so the u32 timebase stays exact.
            spec.timebase = Timebase::from_nanoseconds(1000);
        }
        let effective_unit = if rounded || unit_ns > u64::from(u32::MAX) {
            1000
        } else {
            unit_ns
        };
        let tx3g_text = track.matroska.is_none()
            && track
                .sample_entry()
                .is_some_and(|entry| matches!(&entry.fourcc.0, b"tx3g" | b"text"));
        Ok(Self {
            spec,
            source_timebase,
            unit_ns: effective_unit,
            rounded: rounded || unit_ns > u64::from(u32::MAX),
            edit_mode,
            tx3g_text,
        })
    }

    /// Returns the greatest timestamp scale (ns per segment tick) at which
    /// every exact plan converts without remainder.
    #[must_use]
    pub fn timestamp_scale(plans: &[Self]) -> u64 {
        let mut scale: u64 = 0;
        for plan in plans {
            scale = crate::util::gcd_u64(scale, plan.unit_ns);
        }
        if scale == 0 { 1_000_000 } else { scale }
    }

    /// Returns the maximum visible end timestamp in nanoseconds across all
    /// kept packets in `packets`, or `None` when no packet survives the edit
    /// window with a non-negative end.
    #[must_use]
    pub fn max_end_ns(&self, packets: &[Packet]) -> Option<u64> {
        let num = i128::from(self.source_timebase.num.max(1));
        let den = i128::from(self.source_timebase.den.max(1));
        let limit = visible_end_of(self.edit_mode);
        let default_ns = self.spec.matroska.default_duration;
        let mut best: Option<u64> = None;
        for (index, packet) in packets.iter().enumerate() {
            let pts_seconds = Seconds::from_ticks(packet.pts, num, den);
            let duration_seconds = packet
                .duration
                .map(|duration| Seconds::from_unsigned_ticks(duration, num, den));
            let Some((out_pts, end_seconds)) =
                packet_window(self.edit_mode, pts_seconds, duration_seconds)
            else {
                continue;
            };
            // A durationless packet's window end is just its PTS; infer its
            // frame duration (next DTS delta / DefaultDuration) for the
            // segment end, as `exact_unit_ns` does for planning.
            let end_seconds = if packet.duration.is_none() {
                pts_seconds + duration_seconds_for(packets, index, self.source_timebase, default_ns)
            } else {
                end_seconds
            };
            // Positive discard padding trims the visible block end, exactly
            // as `packet` emits it; it must not inflate the segment duration.
            let end_seconds = match packet.discard_padding {
                Some(padding) if padding > 0 => {
                    end_seconds - Seconds::from_ticks(padding, num, den)
                }
                _ => end_seconds,
            };
            let clamped_end = match limit {
                Some(end) if cmp_seconds(end_seconds, end) == std::cmp::Ordering::Greater => end,
                _ => end_seconds,
            };
            // Subtract the edit base (`pts_seconds - out_pts`) in one step so
            // rounding does not accumulate across start and duration.
            let out_end = clamped_end - (pts_seconds - out_pts);
            let ns = out_end.to_nanoseconds_rounded();
            if ns > i128::from(u64::MAX) {
                // An end beyond the u64 range cannot be written as a segment
                // duration; omit it rather than reporting an earlier packet.
                return None;
            }
            if let Ok(ns) = u64::try_from(ns) {
                best = Some(best.map_or(ns, |cur| cur.max(ns)));
            }
        }
        best
    }

    /// Converts one packet, returning `None` for packets the edit window
    /// excludes entirely.
    ///
    /// # Errors
    /// Returns an error on timestamp overflow, a `tx3g` sample that cannot
    /// be reduced to plain UTF-8, or a discard amount that does not land on
    /// the planned segment tick in exact mode.
    pub fn packet<'a>(
        &self,
        packet: &Packet,
        data: &'a [u8],
    ) -> Result<Option<PacketIn<'a>>, Error> {
        let num = i128::from(self.source_timebase.num.max(1));
        let den = i128::from(self.source_timebase.den.max(1));
        let pts_seconds = Seconds::from_ticks(packet.pts, num, den);
        let duration_seconds = packet
            .duration
            .map(|duration| Seconds::from_unsigned_ticks(duration, num, den));
        let Some((out_pts, end_seconds)) =
            packet_window(self.edit_mode, pts_seconds, duration_seconds)
        else {
            return Ok(None);
        };
        let data = if self.tx3g_text {
            let Some(text) = tx3g_text_to_utf8(data)? else {
                return Ok(None);
            };
            text
        } else {
            data
        };
        let pts_ticks = seconds_to_unit_ticks(out_pts, self.unit_ns, self.rounded)?;
        let duration_ticks = duration_seconds
            .map(|duration| seconds_to_unit_ticks(duration, self.unit_ns, self.rounded))
            .transpose()?
            .map(|ticks| {
                u64::try_from(ticks)
                    .map(|ticks| ticks.max(1))
                    .map_err(|_| Error::invalid("packet duration overflow"))
            })
            .transpose()?;
        let mut discard_padding = packet
            .discard_padding
            .map(|value| {
                seconds_to_unit_ticks(
                    Seconds::from_ticks(value, num, den),
                    self.unit_ns,
                    self.rounded,
                )
            })
            .transpose()?;
        if let Some(end) = visible_end_of(self.edit_mode)
            && cmp_seconds(end_seconds, end) == std::cmp::Ordering::Greater
        {
            let excess = end_seconds - end;
            let excess_ticks = seconds_to_unit_ticks(excess, self.unit_ns, self.rounded)?;
            if excess_ticks > 0 {
                // Both amounts trim the same block end, so keep the larger
                // requirement instead of dropping the source DiscardPadding.
                discard_padding = Some(match discard_padding {
                    Some(current) => current.max(excess_ticks),
                    None => excess_ticks,
                });
            }
        }
        let discard_padding = discard_padding
            .map(|value| {
                i64::try_from(value).map_err(|_| Error::invalid("discard padding overflow"))
            })
            .transpose()?;
        Ok(Some(PacketIn {
            data,
            pts: i64::try_from(pts_ticks).map_err(|_| Error::invalid("packet PTS overflow"))?,
            duration: duration_ticks,
            sync: packet.sync,
            discardable: packet.discardable,
            discard_padding,
        }))
    }
}

/// Reduces an ISO-BMFF `tx3g`/`text` sample to plain UTF-8 for
/// `S_TEXT/UTF8`: strips the big-endian `u16` text length prefix and the
/// modifier boxes trailing the text. Returns `None` for an empty gap
/// sample.
fn tx3g_text_to_utf8(data: &[u8]) -> Result<Option<&[u8]>, Error> {
    if data.is_empty() {
        return Ok(None);
    }
    let Some((prefix, rest)) = data.split_first_chunk::<2>() else {
        return Err(Error::invalid(
            "tx3g sample is shorter than its text length prefix",
        ));
    };
    let declared = usize::from(u16::from_be_bytes(*prefix));
    let text = match rest.get(..declared) {
        Some(text) => text,
        // Some writers leave a stale length; the remainder is usable only
        // when it is non-empty valid UTF-8.
        None if !rest.is_empty() && std::str::from_utf8(rest).is_ok() => rest,
        None => {
            return Err(Error::invalid(
                "tx3g text length exceeds the sample payload",
            ));
        }
    };
    if text.is_empty() {
        return Ok(None);
    }
    if std::str::from_utf8(text).is_err() {
        return Err(Error::invalid("tx3g text payload is not valid UTF-8"));
    }
    Ok(Some(text))
}

fn cmp_seconds(left: Seconds, right: Seconds) -> std::cmp::Ordering {
    let lhs = left.num.saturating_mul(right.den);
    let rhs = right.num.saturating_mul(left.den);
    lhs.cmp(&rhs)
}

/// End of the visible window an edit mode keeps, if bounded.
fn visible_end_of(edit_mode: EditMode) -> Option<Seconds> {
    match edit_mode {
        EditMode::Plain => None,
        EditMode::Priming { visible_end, .. } | EditMode::Trim { visible_end, .. } => visible_end,
    }
}

/// Maps one packet through the edit window. Returns its rebased output
/// timestamp and its source end time when the window keeps it, or `None`
/// when the window excludes it.
fn packet_window(
    edit_mode: EditMode,
    pts: Seconds,
    duration: Option<Seconds>,
) -> Option<(Seconds, Seconds)> {
    let (base, visible_start, visible_end) = match edit_mode {
        EditMode::Plain => (Seconds::ZERO, None, None),
        EditMode::Priming { base, visible_end } => (base, None, visible_end),
        EditMode::Trim {
            base,
            visible_start,
            visible_end,
        } => (base, Some(visible_start), visible_end),
    };
    let end = duration.map_or(pts, |duration| pts + duration);
    if let Some(start) = visible_start
        && cmp_seconds(end, start) != std::cmp::Ordering::Greater
        && duration.is_some()
    {
        return None;
    }
    if let Some(limit) = visible_end
        && cmp_seconds(pts, limit) != std::cmp::Ordering::Less
    {
        return None;
    }
    Some((pts - base, end))
}

fn seconds_to_unit_ticks(seconds: Seconds, unit_ns: u64, rounded: bool) -> Result<i128, Error> {
    let unit = i128::from(unit_ns).max(1);
    let ns_exact = seconds.to_nanoseconds_exact();
    match ns_exact {
        Some(ns) => {
            if ns % unit == 0 {
                Ok(ns / unit)
            } else if rounded {
                Ok(div_round_nearest(ns, unit))
            } else {
                Err(Error::invalid(
                    "timestamp does not land on the planned segment tick",
                ))
            }
        }
        None => {
            if rounded {
                Ok(div_round_nearest(seconds.to_nanoseconds_rounded(), unit))
            } else {
                Err(Error::invalid(
                    "timestamp is not a whole number of nanoseconds",
                ))
            }
        }
    }
}

fn div_round_nearest(value: i128, divisor: i128) -> i128 {
    let quotient = value / divisor;
    let remainder = (value % divisor).unsigned_abs();
    let adjust = if remainder.saturating_mul(2) >= divisor.unsigned_abs() {
        if value >= 0 { 1 } else { -1 }
    } else {
        0
    };
    quotient.saturating_add(adjust)
}

fn duration_seconds_for(
    packets: &[Packet],
    index: usize,
    timebase: Timebase,
    default_duration_ns: Option<u64>,
) -> Seconds {
    let packet = &packets[index];
    let num = i128::from(timebase.num.max(1));
    let den = i128::from(timebase.den.max(1));
    if let Some(duration) = packet.duration {
        return Seconds::from_unsigned_ticks(duration, num, den);
    }
    if let Some(next) = packets.get(index + 1) {
        let delta = next
            .dts
            .unwrap_or(next.pts)
            .saturating_sub(packet.dts.unwrap_or(packet.pts));
        if delta > 0 {
            return Seconds::from_ticks(delta, num, den);
        }
    }
    match default_duration_ns {
        Some(ns) => Seconds::new(i128::from(ns), 1_000_000_000),
        None => Seconds::new(num, den),
    }
}

fn exact_unit_ns(
    track: &Track,
    packets: &[Packet],
    timebase: Timebase,
    base: Seconds,
    visible_end: Option<Seconds>,
) -> Option<u64> {
    let num = i128::from(timebase.num.max(1));
    let den = i128::from(timebase.den.max(1));
    let default_ns = track.matroska.as_ref().and_then(|mkv| mkv.default_duration);
    let mut gcd: u128 = 0;
    let mut visit = |seconds: Seconds| -> Option<()> {
        let ns = seconds.to_nanoseconds_exact()?;
        gcd = gcd_u128(gcd, ns.unsigned_abs());
        Some(())
    };
    for (index, packet) in packets.iter().enumerate() {
        let pts_seconds = Seconds::from_ticks(packet.pts, num, den);
        visit(pts_seconds - base)?;
        let duration = duration_seconds_for(packets, index, timebase, default_ns);
        visit(duration)?;
        if let Some(discard) = packet.discard_padding {
            visit(Seconds::from_ticks(discard, num, den))?;
        }
        // The end-boundary trim becomes extra discard padding in `packet`;
        // it must land on the same tick or the exact plan fails at replay.
        if let Some(end) = visible_end {
            let end_seconds = match packet.duration {
                Some(duration) => pts_seconds + Seconds::from_unsigned_ticks(duration, num, den),
                None => pts_seconds,
            };
            if cmp_seconds(end_seconds, end) == std::cmp::Ordering::Greater {
                visit(end_seconds - end)?;
            }
        }
    }
    if gcd == 0 {
        return Some(1_000_000);
    }
    u64::try_from(gcd).ok()
}

fn gcd_u128(a: u128, b: u128) -> u128 {
    crate::util::gcd_u128(a, b)
}

fn build_edit_mode(
    track: &Track,
    packets: &[Packet],
    timebase: Timebase,
    spec: &mut TrackSpec,
) -> Result<EditMode, Error> {
    if track.edit_list.entries.is_empty() || packets.is_empty() {
        return Ok(EditMode::Plain);
    }
    let num = i128::from(timebase.num.max(1));
    let den = i128::from(timebase.den.max(1));
    let movie_timescale = i128::from(i64::from(track.edit_list.movie_timescale.max(1)));
    let mut empty_seconds = Seconds::ZERO;
    let mut media_entry: Option<crate::EditEntry> = None;
    let mut media_edits = 0_usize;
    for entry in &track.edit_list.entries {
        if entry.is_empty() {
            if media_entry.is_none() {
                empty_seconds = empty_seconds
                    + Seconds::new(i128::from(entry.segment_duration), movie_timescale);
            }
        } else {
            media_edits += 1;
            if media_entry.is_none() {
                media_entry = Some(*entry);
            }
        }
    }
    let Some(media) = media_entry else {
        return Ok(EditMode::Plain);
    };
    if media_edits > 1 {
        // Matroska has no edit list: a single start trim plus an optional
        // delay is all the output can express. Refuse rather than silently
        // keeping only the first media edit and dropping the rest.
        return Err(Error::invalid(
            "edit list has more than one media edit; Matroska stream copy supports one start trim",
        ));
    }
    // An explicit media origin is zero as much as it is a positive value.
    let visible_start = Seconds::from_ticks(media.media_time, num, den);
    let visible_end = if media.segment_duration > 0 {
        Some(visible_start + Seconds::new(i128::from(media.segment_duration), movie_timescale))
    } else {
        None
    };
    let first = &packets[0];
    let first_pts = Seconds::from_ticks(first.pts, num, den);
    if track.kind == TrackKind::Audio
        && media.media_time > 0
        && cmp_seconds(first_pts, visible_start) == std::cmp::Ordering::Less
    {
        // Audio priming: keep the priming packets, expose the skip as
        // CodecDelay, and rebase on the first DTS. A leading empty edit
        // delays the track, so subtract it from the base to keep that delay
        // in the output timestamps.
        let base = Seconds::from_ticks(first.dts.unwrap_or(first.pts), num, den) - empty_seconds;
        let delay_ns = visible_start.to_nanoseconds_rounded();
        spec.matroska.codec_delay = u64::try_from(delay_ns).unwrap_or(u64::MAX);
        return Ok(EditMode::Priming { base, visible_end });
    }
    Ok(EditMode::Trim {
        base: visible_start - empty_seconds,
        visible_start,
        visible_end,
    })
}

fn set_codec_id(spec: &mut TrackSpec, id: &str) {
    spec.codec_id.clear();
    spec.codec_id.push_str(id);
    spec.matroska.codec_id.clear();
    spec.matroska.codec_id.push_str(id);
}

fn build_spec(track: &Track) -> Result<TrackSpec, Error> {
    if let Some(mkv) = &track.matroska {
        let mut spec = TrackSpec::new(track.kind, &mkv.codec_id, track.timebase);
        spec.matroska = mkv.clone();
        spec.codec_id.clear();
        spec.codec_id.push_str(&mkv.codec_id);
        return Ok(spec);
    }
    let entry = track
        .sample_entry()
        .ok_or_else(|| Error::invalid("MP4 track has no sample entry"))?;
    spec_from_mp4_track(track, entry)
}

fn spec_from_mp4_track(track: &Track, entry: &crate::SampleEntry) -> Result<TrackSpec, Error> {
    let mut spec = TrackSpec::new(track.kind, "", track.timebase);
    spec.matroska
        .language
        .replace_range(.., track.language.iso639_mapped().unwrap_or("und"));
    match &entry.fourcc.0 {
        b"avc1" | b"avc3" => {
            set_codec_id(&mut spec, "V_MPEG4/ISO/AVC");
            spec.matroska.codec_private = Some(config_bytes(entry, CodecKind::Avc)?);
            spec.matroska.video = Some(video_element(track, entry));
        }
        b"hvc1" | b"hev1" => {
            set_codec_id(&mut spec, "V_MPEGH/ISO/HEVC");
            spec.matroska.codec_private = Some(config_bytes(entry, CodecKind::Hevc)?);
            spec.matroska.video = Some(video_element(track, entry));
        }
        b"av01" => {
            set_codec_id(&mut spec, "V_AV1");
            spec.matroska.codec_private = Some(config_bytes(entry, CodecKind::Av1)?);
            spec.matroska.video = Some(video_element(track, entry));
        }
        b"vp09" => {
            set_codec_id(&mut spec, "V_VP9");
            let vpcc = config_bytes(entry, CodecKind::Vp9)?;
            spec.matroska.codec_private = Some(crate::util::vpcc_to_codec_private(&vpcc)?);
            spec.matroska.video = Some(video_element(track, entry));
        }
        b"mp4a" => {
            spec.matroska.audio = Some(audio_element(track, entry));
            spec_from_mp4a_entry(&mut spec, entry)?;
        }
        b"Opus" => {
            set_codec_id(&mut spec, "A_OPUS");
            let dops = entry
                .codec_config
                .as_ref()
                .and_then(|config| match config {
                    crate::CodecConfig::Dops(bytes) => Some(bytes.clone()),
                    _ => None,
                })
                .ok_or_else(|| Error::invalid("Opus track has no dOps"))?;
            let head = crate::util::dops_to_opus_head(&dops)?;
            // The Matroska A_OPUS mapping requires `CodecDelay` to equal the
            // OpusHead pre-skip (48 kHz samples) in nanoseconds. An edit-list
            // priming path may replace it with the edit's media time, which is
            // the total amount the decoder must drop for that edit.
            let pre_skip = head
                .get(10..12)
                .and_then(|bytes| <[u8; 2]>::try_from(bytes).ok())
                .map_or(0, u16::from_le_bytes);
            spec.matroska.codec_delay = u64::from(pre_skip).saturating_mul(1_000_000_000) / 48_000;
            spec.matroska.codec_private = Some(head);
            spec.matroska.audio = Some(audio_element(track, entry));
            spec.matroska.seek_pre_roll = 80_000_000;
        }
        b"fLaC" => {
            set_codec_id(&mut spec, "A_FLAC");
            spec.matroska.codec_private = Some(flac_private_from_entry(entry)?);
            spec.matroska.audio = Some(audio_element(track, entry));
        }
        b"alac" => {
            set_codec_id(&mut spec, "A_ALAC");
            spec.matroska.codec_private = Some(config_bytes(entry, CodecKind::Alac)?);
            spec.matroska.audio = Some(audio_element(track, entry));
        }
        b"jpeg" => {
            set_codec_id(&mut spec, "V_MJPEG");
            spec.matroska.video = Some(video_element(track, entry));
        }
        b".mp3" => {
            set_codec_id(&mut spec, "A_MPEG/L3");
            spec.matroska.audio = Some(audio_element(track, entry));
        }
        b"tx3g" | b"text" => {
            set_codec_id(&mut spec, "S_TEXT/UTF8");
        }
        other => {
            return Err(Error::invalid(format!(
                "sample entry {} cannot be stream-copied into Matroska",
                String::from_utf8_lossy(other)
            )));
        }
    }
    Ok(spec)
}

fn spec_from_mp4a_entry(spec: &mut TrackSpec, entry: &crate::SampleEntry) -> Result<(), Error> {
    // The caller sets the audio element from the same entry.
    let esds = entry
        .codec_config
        .as_ref()
        .and_then(|config| match config {
            crate::CodecConfig::Esds(bytes) => Some(bytes.clone()),
            _ => None,
        })
        .ok_or_else(|| Error::invalid("mp4a track has no esds"))?;
    if let Some(0x69 | 0x6B) = esds_object_type(&esds) {
        set_codec_id(spec, "A_MPEG/L3");
    } else {
        set_codec_id(spec, "A_AAC");
        spec.matroska.codec_private = Some(
            asc_from_esds(&esds)
                .ok_or_else(|| Error::invalid("mp4a esds carries no AudioSpecificConfig"))?,
        );
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CodecKind {
    Avc,
    Hevc,
    Av1,
    Vp9,
    Alac,
}

fn config_bytes(entry: &crate::SampleEntry, kind: CodecKind) -> Result<Vec<u8>, Error> {
    let config = entry
        .codec_config
        .as_ref()
        .filter(|config| config_kind_matches(config, kind))
        .ok_or_else(|| Error::invalid("sample entry lacks its codec configuration"))?;
    Ok(config.bytes().to_vec())
}

const fn config_kind_matches(config: &crate::CodecConfig, kind: CodecKind) -> bool {
    matches!(
        (config, kind),
        (crate::CodecConfig::AvcC(_), CodecKind::Avc)
            | (crate::CodecConfig::HvcC(_), CodecKind::Hevc)
            | (crate::CodecConfig::Av1C(_), CodecKind::Av1)
            | (crate::CodecConfig::VpcC(_), CodecKind::Vp9)
            | (crate::CodecConfig::Alac(_), CodecKind::Alac)
    )
}

fn video_element(track: &Track, entry: &crate::SampleEntry) -> crate::matroska::MatroskaVideo {
    let (width, height) = entry.video.map_or((0_u64, 0_u64), |video| {
        (u64::from(video.width), u64::from(video.height))
    });
    let display_width = track.display_width >> 16;
    let display_height = track.display_height >> 16;
    crate::matroska::MatroskaVideo {
        pixel_width: width,
        pixel_height: height,
        display_width: (display_width > 0 && u64::from(display_width) != width)
            .then(|| u64::from(display_width)),
        display_height: (display_height > 0 && u64::from(display_height) != height)
            .then(|| u64::from(display_height)),
        display_unit: crate::matroska::DisplayUnit::Pixels,
        ..crate::matroska::MatroskaVideo::default()
    }
}

fn audio_element(track: &Track, entry: &crate::SampleEntry) -> crate::matroska::MatroskaAudio {
    let _ = track;
    let (channels, rate, bits) = entry.audio.map_or((0_u64, 0_u32, 0_u16), |audio| {
        (
            u64::from(audio.channels),
            audio.sample_rate,
            audio.sample_size,
        )
    });
    crate::matroska::MatroskaAudio {
        sampling_frequency: f64::from(rate),
        output_sampling_frequency: None,
        channels: if channels == 0 { 1 } else { channels },
        bit_depth: (bits > 0).then(|| u64::from(bits)),
        extra: Vec::new(),
    }
}

fn flac_private_from_entry(entry: &crate::SampleEntry) -> Result<Vec<u8>, Error> {
    let raw = &entry.raw;
    let version = crate::mp4::boxes::be_u16(raw, 16).unwrap_or(0);
    let start = 8_usize
        + match version {
            1 => 44_usize,
            2 => 64_usize,
            _ => 28_usize,
        };
    let dfla = crate::mp4::boxes::find_child(raw.get(start..).unwrap_or(&[]), *b"dfLa")
        .ok_or_else(|| Error::invalid("FLAC sample entry has no dfLa"))?;
    let chain = dfla
        .get(4..)
        .ok_or_else(|| Error::invalid("dfLa box is truncated"))?;
    let mut private = Vec::with_capacity(chain.len().saturating_add(4));
    private.extend_from_slice(b"fLaC");
    private.extend_from_slice(chain);
    Ok(private)
}

/// MPEG-4 descriptor walker used for `esds` payloads.
fn mpeg4_descriptor(bytes: &[u8], tag: u8) -> Option<&[u8]> {
    let mut idx = 0_usize;
    while idx < bytes.len() {
        let found = *bytes.get(idx)?;
        idx += 1;
        let mut size = 0_usize;
        let mut parts = 0_u8;
        loop {
            let byte = *bytes.get(idx)?;
            idx += 1;
            size = size.checked_shl(7)?.checked_add(usize::from(byte & 0x7F))?;
            if byte & 0x80 == 0 {
                break;
            }
            parts += 1;
            if parts >= 4 {
                return None;
            }
        }
        let end = idx.checked_add(size)?;
        if end > bytes.len() {
            return None;
        }
        if found == tag {
            return Some(&bytes[idx..end]);
        }
        idx = end;
    }
    None
}

fn esds_object_type(esds: &[u8]) -> Option<u8> {
    let body = esds.get(4..)?;
    let es = mpeg4_descriptor(body, 0x03)?;
    let flags = *es.get(2)?;
    let mut idx = 3_usize;
    if flags & 0x80 != 0 {
        idx = idx.checked_add(2)?;
    }
    if flags & 0x40 != 0 {
        let url_len = usize::from(*es.get(idx)?);
        idx = idx.checked_add(1)?.checked_add(url_len)?;
    }
    if flags & 0x20 != 0 {
        idx = idx.checked_add(2)?;
    }
    mpeg4_descriptor(es.get(idx..)?, 0x04)?.first().copied()
}

fn asc_from_esds(esds: &[u8]) -> Option<Vec<u8>> {
    let body = esds.get(4..)?;
    let es = mpeg4_descriptor(body, 0x03)?;
    let flags = *es.get(2)?;
    let mut idx = 3_usize;
    if flags & 0x80 != 0 {
        idx = idx.checked_add(2)?;
    }
    if flags & 0x40 != 0 {
        let url_len = usize::from(*es.get(idx)?);
        idx = idx.checked_add(1)?.checked_add(url_len)?;
    }
    if flags & 0x20 != 0 {
        idx = idx.checked_add(2)?;
    }
    let dcd = mpeg4_descriptor(es.get(idx..)?, 0x04)?;
    mpeg4_descriptor(dcd.get(13..)?, 0x05).map(<[u8]>::to_vec)
}
