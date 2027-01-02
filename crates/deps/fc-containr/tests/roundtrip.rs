//! Round-trip tests for the MP4 and Matroska demux/mux/stream-copy surface.

use std::error::Error;
use std::io::Cursor;

use fc_containr::matroska::{MatroskaAudio, MatroskaVideo};
use fc_containr::mkv::{self, AttachmentIn, DocType, MkvOptions, PacketIn as MkvPacketIn};
use fc_containr::mp4::{
    self, AudioCodec, Brand, MuxOptions, PacketIn, SampleEntrySpec, VisualCodec,
};
use fc_containr::{
    Chapter, ChapterSource, EditEntry, EditList, MetadataItem, MetadataKey, MetadataScope,
    TagScope, TagTarget, Timebase, TrackKind,
};

type TestResult = Result<(), Box<dyn Error>>;

fn required<T>(value: Option<T>, message: &str) -> Result<T, Box<dyn Error>> {
    value.ok_or_else(|| message.into())
}

fn descriptor(tag: u8, body: &[u8]) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut out = vec![tag];
    let len = u32::try_from(body.len()).map_err(|_| "descriptor too long")?;
    out.push(0x80 | u8::try_from((len >> 21) & 0x7F).unwrap_or(0xFF));
    out.push(0x80 | u8::try_from((len >> 14) & 0x7F).unwrap_or(0xFF));
    out.push(0x80 | u8::try_from((len >> 7) & 0x7F).unwrap_or(0xFF));
    out.push(u8::try_from(len & 0x7F).unwrap_or(0x7F));
    out.extend_from_slice(body);
    Ok::<Vec<u8>, Box<dyn Error>>(out)
}

fn aac_esds(asc: &[u8]) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut decoder_cfg = vec![0x40, 0x15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    decoder_cfg.extend_from_slice(&descriptor(0x05, asc)?);
    let mut es_desc = vec![0x00, 0x01, 0x00];
    es_desc.extend_from_slice(&descriptor(0x04, &decoder_cfg)?);
    es_desc.extend_from_slice(&descriptor(0x06, &[0x02])?);
    let mut esds = vec![0, 0, 0, 0];
    esds.extend_from_slice(&descriptor(0x03, &es_desc)?);
    Ok(esds)
}

fn title_item(value: &[u8]) -> MetadataItem {
    MetadataItem {
        scope: MetadataScope::Tag(TagScope {
            target_type_value: 50,
            target: TagTarget::Segment,
            binary: false,
        }),
        key: MetadataKey::Named(b"TITLE".to_vec()),
        value: value.to_vec(),
        data: Vec::new(),
    }
}

#[test]
#[allow(clippy::too_many_lines, reason = "one end-to-end scenario per test")]
fn mp4_roundtrip_preserves_tracks_packets_edit_chapter_and_title() -> TestResult {
    let avcc = vec![
        0x01, 0x64, 0x00, 0x1F, 0xFF, 0xE1, 0x00, 0x04, 0x67, 0x64, 0x00, 0x1F,
    ];
    let options = MuxOptions {
        brand: Brand::Isom,
        faststart: true,
        movie_timescale: 1_000_000,
    };
    let cursor = Cursor::new(Vec::new());
    let mut muxer = mp4::Muxer::new(cursor, options)?;
    let video_id = muxer.add_track(mp4::TrackSpec::new(
        TrackKind::Video,
        1_000_000,
        SampleEntrySpec::Visual {
            codec: VisualCodec::Avc,
            config: avcc.clone(),
            width: 320,
            height: 240,
        },
    ))?;
    let mut audio = mp4::TrackSpec::new(
        TrackKind::Audio,
        48_000,
        SampleEntrySpec::Audio {
            codec: AudioCodec::Aac,
            config: aac_esds(&[0x11, 0x90])?,
            channels: 2,
            sample_rate: 48_000,
        },
    );
    audio.edit_list = EditList {
        movie_timescale: 48_000,
        entries: vec![EditEntry {
            segment_duration: 2048,
            media_time: 1024,
            media_rate: EditEntry::NORMAL_RATE,
        }],
    };
    let audio_id = muxer.add_track(audio)?;
    // Decode order with a presentation reorder on the video track.
    let video_packets: [(i64, i64, &[u8]); 3] = [
        (0, 66_666, &[0, 0, 0, 2, 0x65, 0x88]),
        (33_333, 0, &[0, 0, 0, 2, 0x41, 0x01]),
        (66_666, 33_333, &[0, 0, 0, 2, 0x41, 0x02]),
    ];
    for &(dts, pts, data) in &video_packets {
        muxer.write_packet(
            video_id,
            &PacketIn {
                data,
                pts,
                dts,
                duration: Some(33_333),
                sync: dts == 0,
            },
        )?;
    }
    for index in 0..3_i64 {
        muxer.write_packet(
            audio_id,
            &PacketIn {
                data: &[0xA0, u8::try_from(index).unwrap_or(0)],
                pts: index * 1024,
                dts: index * 1024,
                duration: Some(1024),
                sync: true,
            },
        )?;
    }
    muxer.set_metadata(vec![title_item(b"Sample")])?;
    muxer.set_chapters(vec![Chapter {
        start: 0,
        duration: Some(1_000_000),
        timescale: 1_000_000,
        title: "Intro".to_owned(),
        source: ChapterSource::Chpl,
    }])?;
    let bytes = muxer.finish()?.into_inner();

    let mut demuxer = mp4::Demuxer::open(Cursor::new(bytes))?;
    assert_eq!(demuxer.tracks().len(), 2);
    let video = required(
        demuxer
            .tracks()
            .iter()
            .find(|track| track.kind == TrackKind::Video),
        "video track missing",
    )?;
    assert_eq!(
        video.video().map(|info| (info.width, info.height)),
        Some((320, 240))
    );
    let config = required(video.codec_config(), "avcC missing")?;
    assert_eq!(config.bytes(), avcc.as_slice());
    let audio_track = required(
        demuxer
            .tracks()
            .iter()
            .find(|track| track.kind == TrackKind::Audio),
        "audio track missing",
    )?;
    assert_eq!(audio_track.timebase.den, 48_000);
    assert_eq!(audio_track.edit_list.entries.len(), 1);
    assert_eq!(audio_track.edit_list.entries[0].media_time, 1024);
    assert!(
        demuxer
            .chapters()
            .iter()
            .any(|chapter| chapter.title == "Intro")
    );
    assert!(
        demuxer
            .metadata()
            .iter()
            .any(|item| item.value == b"Sample")
    );
    let video_track_id = video.id;
    let mut payloads = Vec::new();
    let mut buf = Vec::new();
    for packet in demuxer.packets() {
        let packet = packet?;
        if packet.track_id == video_track_id {
            demuxer.read_packet_into(&packet, &mut buf)?;
            payloads.push(buf.clone());
        }
    }
    assert_eq!(payloads.len(), 3);
    assert_eq!(&payloads[0][..], &[0, 0, 0, 2, 0x65, 0x88]);
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines, reason = "one end-to-end scenario per test")]
fn mkv_roundtrip_preserves_tracks_chapters_tags_attachment_and_subtitle() -> TestResult {
    let timebase = Timebase::from_nanoseconds(1000);
    let options = MkvOptions {
        doc_type: DocType::Matroska,
        timestamp_scale: 1000,
    };
    let mut muxer = mkv::Muxer::new(Vec::new(), options)?;
    let mut video_spec = mkv::TrackSpec::new(TrackKind::Video, "V_MPEG4/ISO/AVC", timebase);
    video_spec.matroska.video = Some(MatroskaVideo {
        pixel_width: 320,
        pixel_height: 240,
        ..MatroskaVideo::default()
    });
    let video_id = muxer.add_track(video_spec)?;
    let mut audio_spec = mkv::TrackSpec::new(TrackKind::Audio, "A_AAC", timebase);
    audio_spec.matroska.audio = Some(MatroskaAudio {
        sampling_frequency: 48_000.0,
        channels: 2,
        ..MatroskaAudio::default()
    });
    audio_spec.matroska.codec_private = Some(vec![0x11, 0x90]);
    let audio_id = muxer.add_track(audio_spec)?;
    let mut sub_spec = mkv::TrackSpec::new(TrackKind::Subtitle, "S_TEXT/UTF8", timebase);
    sub_spec.matroska.language = "eng".to_owned();
    let sub_id = muxer.add_track(sub_spec)?;
    muxer.set_metadata(vec![title_item(b"Sample")])?;
    muxer.set_chapters(vec![Chapter {
        start: 0,
        duration: Some(1_000_000_000),
        timescale: 1_000_000_000,
        title: "Intro".to_owned(),
        source: ChapterSource::Matroska {
            edition_uid: None,
            chapter_uid: 7,
            depth: 0,
        },
    }])?;
    muxer.attach(&AttachmentIn {
        name: "note.txt",
        mime: "text/plain",
        description: None,
        uid: Some(9),
        data: b"keep me",
    })?;
    muxer.write_packet(
        video_id,
        &MkvPacketIn {
            data: &[0, 0, 0, 2, 0x65, 0x88],
            pts: 0,
            duration: Some(33_333),
            sync: true,
            discardable: false,
            discard_padding: None,
        },
    )?;
    muxer.write_packet(
        audio_id,
        &MkvPacketIn {
            data: &[0xA0, 0x01],
            pts: 0,
            duration: Some(21_333),
            sync: true,
            discardable: false,
            discard_padding: None,
        },
    )?;
    muxer.write_packet(
        sub_id,
        &MkvPacketIn {
            data: b"Hello",
            pts: 0,
            duration: Some(1_000_000),
            sync: true,
            discardable: false,
            discard_padding: None,
        },
    )?;
    let bytes = muxer.finish()?;

    let mut demuxer = mkv::Demuxer::open(Cursor::new(bytes))?;
    assert!(!demuxer.truncated());
    assert_eq!(demuxer.tracks().len(), 3);
    assert!(
        demuxer
            .tracks()
            .iter()
            .any(|track| track.codec_id() == Some("V_MPEG4/ISO/AVC"))
    );
    assert!(
        demuxer
            .tracks()
            .iter()
            .any(|track| track.codec_id() == Some("S_TEXT/UTF8"))
    );
    assert_eq!(demuxer.chapters().len(), 1);
    assert_eq!(demuxer.chapters()[0].title, "Intro");
    assert_eq!(demuxer.chapters()[0].duration, Some(1_000_000_000));
    assert_eq!(demuxer.metadata().len(), 1);
    assert_eq!(demuxer.metadata()[0].value, b"Sample");
    assert_eq!(demuxer.attachments().len(), 1);
    assert_eq!(demuxer.attachments()[0].name, "note.txt");
    assert_eq!(demuxer.attachments()[0].uid, 9);
    let attachment = demuxer.attachments()[0].clone();
    assert_eq!(demuxer.read_attachment(&attachment)?, b"keep me");
    let mut subtitle_payload = Vec::new();
    let mut buf = Vec::new();
    for packet in demuxer.packets() {
        let packet = packet?;
        demuxer.read_packet_into(&packet, &mut buf)?;
        if u64::from(packet.track_id) == video_id.get() {
            assert_eq!(packet.duration, Some(33_333));
        }
        if u64::from(packet.track_id) == sub_id.get() {
            subtitle_payload = buf.clone();
        }
    }
    assert_eq!(subtitle_payload, b"Hello");
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines, reason = "one end-to-end scenario per test")]
fn stream_copy_mp4_to_mkv_and_back_preserves_payloads() -> TestResult {
    // Source MP4 built through the muxer.
    let avcc = vec![
        0x01, 0x64, 0x00, 0x1F, 0xFF, 0xE1, 0x00, 0x04, 0x67, 0x64, 0x00, 0x1F, 0x01, 0x00, 0x02,
        0x68, 0xCE,
    ];
    let mut muxer = mp4::Muxer::new(
        Cursor::new(Vec::new()),
        MuxOptions {
            brand: Brand::Isom,
            faststart: false,
            movie_timescale: 1_000_000,
        },
    )?;
    let video_id = muxer.add_track(mp4::TrackSpec::new(
        TrackKind::Video,
        90000,
        SampleEntrySpec::Visual {
            codec: VisualCodec::Avc,
            config: avcc,
            width: 64,
            height: 48,
        },
    ))?;
    let audio_id = muxer.add_track(mp4::TrackSpec::new(
        TrackKind::Audio,
        48_000,
        SampleEntrySpec::Audio {
            codec: AudioCodec::Aac,
            config: aac_esds(&[0x11, 0x90])?,
            channels: 2,
            sample_rate: 48_000,
        },
    ))?;
    let video_data: [&[u8]; 3] = [
        &[0, 0, 0, 2, 0x65, 0x01],
        &[0, 0, 0, 2, 0x41, 0x02],
        &[0, 0, 0, 2, 0x41, 0x03],
    ];
    for (index, data) in video_data.iter().enumerate() {
        let tick = i64::try_from(index).unwrap_or(0) * 3000;
        muxer.write_packet(
            video_id,
            &PacketIn {
                data,
                pts: tick,
                dts: tick,
                duration: Some(3000),
                sync: index == 0,
            },
        )?;
    }
    for index in 0..3_i64 {
        muxer.write_packet(
            audio_id,
            &PacketIn {
                data: &[0xB0, u8::try_from(index).unwrap_or(0)],
                pts: index * 1024,
                dts: index * 1024,
                duration: Some(1024),
                sync: true,
            },
        )?;
    }
    let mp4_bytes = muxer.finish()?.into_inner();

    // MP4 -> MKV stream copy.
    let mut input = mp4::Demuxer::open(Cursor::new(mp4_bytes.clone()))?;
    let tracks: Vec<fc_containr::Track> = input.tracks().to_vec();
    let mut plans = Vec::new();
    let mut track_ids = Vec::new();
    for track in &tracks {
        let packets: Vec<_> = input.track_packets(track.id)?.collect::<Result<_, _>>()?;
        let plan = match mkv::StreamCopy::plan(track, &packets) {
            Ok(plan) => plan,
            Err(_) => mkv::StreamCopy::plan_rounded(track, &packets, 1)?,
        };
        track_ids.push(track.id);
        plans.push(plan);
    }
    let options = MkvOptions {
        doc_type: DocType::Matroska,
        timestamp_scale: mkv::StreamCopy::timestamp_scale(&plans),
    };
    let mut output = mkv::Muxer::new(Vec::new(), options)?;
    let mut ids = Vec::new();
    for plan in &plans {
        ids.push(output.add_track(plan.spec.clone())?);
    }
    let mut buf = Vec::new();
    for packet in input.packets() {
        let packet = packet?;
        let Some(slot) = track_ids.iter().position(|id| *id == packet.track_id) else {
            continue;
        };
        input.read_packet_into(&packet, &mut buf)?;
        if let Some(block) = plans[slot].packet(&packet, &buf)? {
            output.write_packet(ids[slot], &block)?;
        }
    }
    let mkv_bytes = output.finish()?;

    // MKV -> MP4 stream copy.
    let mut mkv_input = mkv::Demuxer::open(Cursor::new(mkv_bytes))?;
    assert!(!mkv_input.truncated());
    let mkv_tracks: Vec<fc_containr::Track> = mkv_input.tracks().to_vec();
    assert!(
        mkv_tracks
            .iter()
            .any(|track| track.codec_id() == Some("V_MPEG4/ISO/AVC"))
    );
    let movie_timescale = 1000_u32;
    let mut mp4_plans = Vec::new();
    let mut mp4_output = mp4::Muxer::new(
        Cursor::new(Vec::new()),
        MuxOptions {
            brand: Brand::Isom,
            faststart: true,
            movie_timescale,
        },
    )?;
    let mut mp4_ids = Vec::new();
    for track in &mkv_tracks {
        let packets: Vec<_> = mkv_input
            .track_packets(track.id)?
            .collect::<Result<_, _>>()?;
        let plan = mp4::StreamCopy::plan(track, &packets, movie_timescale)?;
        mp4_ids.push((track.id, mp4_output.add_track(plan.spec.clone())?));
        mp4_plans.push(plan);
    }
    let mut buf = Vec::new();
    for packet in mkv_input.packets() {
        let packet = packet?;
        let Some(slot) = mp4_plans.iter().position(|_| true).map(|_| {
            mkv_tracks
                .iter()
                .position(|track| track.id == packet.track_id)
                .unwrap_or(usize::MAX)
        }) else {
            continue;
        };
        if slot == usize::MAX {
            continue;
        }
        mkv_input.read_packet_into(&packet, &mut buf)?;
        let block = mp4_plans[slot].packet(&packet, &buf)?;
        mp4_output.write_packet(mp4_ids[slot].1, &block)?;
    }
    let roundtripped = mp4_output.finish()?.into_inner();
    let mut check = mp4::Demuxer::open(Cursor::new(roundtripped))?;
    assert_eq!(check.tracks().len(), 2);
    let mut payloads = Vec::new();
    let mut buf = Vec::new();
    for packet in check.packets() {
        let packet = packet?;
        check.read_packet_into(&packet, &mut buf)?;
        payloads.push(buf.clone());
    }
    assert_eq!(payloads.len(), 6);
    assert!(
        payloads
            .iter()
            .any(|payload| payload == &video_data[0].to_vec())
    );
    Ok(())
}

fn ebml_id(id: u32) -> Vec<u8> {
    let bytes = id.to_be_bytes();
    let skip = bytes.iter().take_while(|&&byte| byte == 0).count();
    bytes[skip..].to_vec()
}

fn ebml_element(id: u32, body: &[u8]) -> Vec<u8> {
    let mut out = ebml_id(id);
    // Minimal size VINT that is not the all-ones sentinel.
    let mut width = 1_usize;
    while width < 8 && body.len() >= (1_usize << (7 * width)) - 1 {
        width += 1;
    }
    let encoded = (body.len() as u128) | (1_u128 << (7 * width));
    for shift in (0..width).rev() {
        out.push(u8::try_from((encoded >> (8 * shift)) & 0xFF).unwrap_or(0));
    }
    out.extend_from_slice(body);
    out
}

fn ebml_uint(id: u32, value: u64) -> Vec<u8> {
    let bytes = value.to_be_bytes();
    let skip = bytes.iter().take_while(|&&byte| byte == 0).count().min(7);
    ebml_element(id, &bytes[skip..])
}

/// Hand-built EBML with literal spec IDs (`EditionEntry` `45B9`, `TagName`
/// `45A3`, chapter times in nanoseconds) written independently of the
/// muxer under test.
fn synthetic_mkv_with_chapter_and_tag() -> Vec<u8> {
    let mut header = Vec::new();
    header.extend(ebml_uint(0x4286, 1));
    header.extend(ebml_uint(0x42F2, 4));
    header.extend(ebml_uint(0x42F3, 8));
    header.extend(ebml_element(0x4282, b"matroska"));
    header.extend(ebml_uint(0x4287, 4));
    header.extend(ebml_uint(0x4285, 2));
    let mut segment = Vec::new();
    segment.extend(ebml_element(
        0x1549_A966,
        &ebml_uint(0x002A_D7B1, 1_000_000),
    ));
    let mut entry = Vec::new();
    entry.extend(ebml_uint(0xD7, 1));
    entry.extend(ebml_uint(0x73C5, 1));
    entry.extend(ebml_uint(0x83, 1));
    entry.extend(ebml_element(0x86, b"V_MJPEG"));
    let mut video = Vec::new();
    video.extend(ebml_uint(0xB0, 64));
    video.extend(ebml_uint(0xBA, 48));
    entry.extend(ebml_element(0xE0, &video));
    segment.extend(ebml_element(0x1654_AE6B, &ebml_element(0xAE, &entry)));
    // Chapters: EditionEntry(45B9) > ChapterAtom(B6) with ns times.
    let mut atom = Vec::new();
    atom.extend(ebml_uint(0x73C4, 3));
    atom.extend(ebml_uint(0x91, 0));
    atom.extend(ebml_uint(0x92, 2_000_000_000));
    let mut display = Vec::new();
    display.extend(ebml_element(0x85, b"Intro"));
    display.extend(ebml_element(0x437C, b"eng"));
    atom.extend(ebml_element(0x80, &display));
    let mut edition = Vec::new();
    edition.extend(ebml_element(0xB6, &atom));
    segment.extend(ebml_element(0x1043_A770, &ebml_element(0x45B9, &edition)));
    // Tags: Tag(7373) > SimpleTag(67C8) > TagName(45A3) + TagString(4487).
    let mut simple = Vec::new();
    simple.extend(ebml_element(0x45A3, b"TITLE"));
    simple.extend(ebml_element(0x4487, b"Synthetic"));
    let mut tag = Vec::new();
    tag.extend(ebml_element(0x63C0, &[]));
    tag.extend(ebml_element(0x67C8, &simple));
    segment.extend(ebml_element(0x1254_C367, &ebml_element(0x7373, &tag)));
    let mut bytes = ebml_element(0x1A45_DFA3, &header);
    bytes.extend(ebml_element(0x1853_8067, &segment));
    bytes
}

#[test]
fn synthetic_ebml_demuxes_with_literal_spec_ids() -> TestResult {
    let bytes = synthetic_mkv_with_chapter_and_tag();
    let demuxer = mkv::Demuxer::open(Cursor::new(bytes))?;
    assert!(!demuxer.truncated());
    assert_eq!(demuxer.tracks().len(), 1);
    assert_eq!(demuxer.tracks()[0].codec_id(), Some("V_MJPEG"));
    assert_eq!(demuxer.chapters().len(), 1);
    assert_eq!(demuxer.chapters()[0].title, "Intro");
    assert_eq!(demuxer.chapters()[0].start, 0);
    assert_eq!(demuxer.chapters()[0].duration, Some(2_000_000_000));
    assert_eq!(demuxer.chapters()[0].timescale, 1_000_000_000);
    assert_eq!(demuxer.metadata().len(), 1);
    let item = &demuxer.metadata()[0];
    assert_eq!(item.value, b"Synthetic");
    match &item.key {
        MetadataKey::Named(bytes) => assert_eq!(bytes, b"TITLE"),
    }
    Ok(())
}

#[test]
fn truncated_segment_is_flagged_not_fatal() -> TestResult {
    let mut header = Vec::new();
    header.extend(ebml_uint(0x4286, 1));
    header.extend(ebml_element(0x4282, b"matroska"));
    let mut bytes = ebml_element(0x1A45_DFA3, &header);
    // Segment ID + one-byte size declaring 100 bytes, then only Info.
    bytes.extend_from_slice(&[0x18, 0x53, 0x80, 0x67, 0xE4]);
    bytes.extend(ebml_element(
        0x1549_A966,
        &ebml_uint(0x002A_D7B1, 1_000_000),
    ));
    let demuxer = mkv::Demuxer::open(Cursor::new(bytes))?;
    assert!(demuxer.truncated());
    Ok(())
}

/// Minimal standalone EBML header/element reader for asserting wire bytes
/// independently of `mkv::Demuxer`.
fn read_ebml_header_and_body(bytes: &[u8], start: usize) -> Option<(u32, &[u8], usize)> {
    let first = *bytes.get(start)?;
    let id_len = usize::try_from(first.leading_zeros()).ok()? + 1;
    let id_bytes = bytes.get(start..start + id_len)?;
    let id = id_bytes
        .iter()
        .fold(0_u32, |acc, &b| (acc << 8) | u32::from(b));
    let sz_first = *bytes.get(start + id_len)?;
    let sz_len = usize::try_from(sz_first.leading_zeros()).ok()? + 1;
    let sz_bytes = bytes.get(start + id_len..start + id_len + sz_len)?;
    let raw = sz_bytes
        .iter()
        .fold(0_u64, |acc, &b| (acc << 8) | u64::from(b));
    let mask = if 7 * sz_len >= 64 {
        u64::MAX
    } else {
        (1_u64 << (7 * sz_len)) - 1
    };
    let val = raw & mask;
    let body_start = start + id_len + sz_len;
    if val == mask {
        Some((id, bytes.get(body_start..)?, bytes.len()))
    } else {
        let len = usize::try_from(val).ok()?;
        let body_end = body_start.checked_add(len)?;
        Some((id, bytes.get(body_start..body_end)?, body_end))
    }
}

fn read_ebml_uint(body: &[u8]) -> u64 {
    body.iter().fold(0_u64, |acc, &b| (acc << 8) | u64::from(b))
}

#[test]
#[allow(clippy::too_many_lines, reason = "one end-to-end scenario per test")]
fn stream_copy_bframe_mp4_with_elst_roundtrips_mkv_and_back() -> TestResult {
    let avcc = vec![
        0x01, 0x64, 0x00, 0x1F, 0xFF, 0xE1, 0x00, 0x04, 0x67, 0x64, 0x00, 0x1F, 0x01, 0x00, 0x02,
        0x68, 0xCE,
    ];
    let movie_timescale = 48_000_u32;
    let mut muxer = mp4::Muxer::new(
        Cursor::new(Vec::new()),
        MuxOptions {
            brand: Brand::Isom,
            faststart: true,
            movie_timescale,
        },
    )?;
    // Video elst media_time (512) > frame duration (256), matching libx264 MP4s.
    let mut video_spec = mp4::TrackSpec::new(
        TrackKind::Video,
        15_360,
        SampleEntrySpec::Visual {
            codec: VisualCodec::Avc,
            config: avcc,
            width: 64,
            height: 48,
        },
    );
    video_spec.edit_list = EditList {
        movie_timescale,
        entries: vec![EditEntry {
            segment_duration: 3_200, // 1024 ticks at 15360 Hz
            media_time: 512,
            media_rate: EditEntry::NORMAL_RATE,
        }],
    };
    let video_id = muxer.add_track(video_spec)?;
    // Audio elst primes 1024 samples and trims 512 samples off the final packet.
    let mut audio_spec = mp4::TrackSpec::new(
        TrackKind::Audio,
        48_000,
        SampleEntrySpec::Audio {
            codec: AudioCodec::Aac,
            config: aac_esds(&[0x11, 0x90])?,
            channels: 2,
            sample_rate: 48_000,
        },
    );
    audio_spec.edit_list = EditList {
        movie_timescale,
        entries: vec![EditEntry {
            segment_duration: 1_536, // visible end = 1024 + 1536 = 2560 < 3072
            media_time: 1_024,
            media_rate: EditEntry::NORMAL_RATE,
        }],
    };
    let audio_id = muxer.add_track(audio_spec)?;
    let video_frames: [(i64, i64, bool, &[u8]); 4] = [
        (0, 512, true, &[0, 0, 0, 2, 0x65, 0x10]),
        (256, 1_280, false, &[0, 0, 0, 2, 0x41, 0x11]),
        (512, 768, false, &[0, 0, 0, 2, 0x41, 0x12]),
        (768, 1_024, false, &[0, 0, 0, 2, 0x41, 0x13]),
    ];
    for &(dts, pts, sync, data) in &video_frames {
        muxer.write_packet(
            video_id,
            &PacketIn {
                data,
                pts,
                dts,
                duration: Some(256),
                sync,
            },
        )?;
    }
    for index in 0..3_i64 {
        muxer.write_packet(
            audio_id,
            &PacketIn {
                data: &[0xB0, u8::try_from(index).unwrap_or(0)],
                pts: index * 1_024,
                dts: index * 1_024,
                duration: Some(1_024),
                sync: true,
            },
        )?;
    }
    let mp4_bytes = muxer.finish()?.into_inner();

    // MP4 -> MKV stream copy with Info/Duration.
    let mut input = mp4::Demuxer::open(Cursor::new(mp4_bytes))?;
    let tracks: Vec<fc_containr::Track> = input.tracks().to_vec();
    let mut plans = Vec::new();
    let mut track_ids = Vec::new();
    let mut duration_ns: Option<u64> = None;
    for track in &tracks {
        let packets: Vec<_> = input.track_packets(track.id)?.collect::<Result<_, _>>()?;
        let plan = match mkv::StreamCopy::plan(track, &packets) {
            Ok(plan) => plan,
            Err(_) => mkv::StreamCopy::plan_rounded(track, &packets, 1)?,
        };
        if let Some(end_ns) = plan.max_end_ns(&packets) {
            duration_ns = Some(duration_ns.map_or(end_ns, |cur| cur.max(end_ns)));
        }
        track_ids.push(track.id);
        plans.push(plan);
    }
    assert_eq!(duration_ns, Some(66_666_667));
    let scale = mkv::StreamCopy::timestamp_scale(&plans);
    let mut output = mkv::Muxer::new(
        Vec::new(),
        MkvOptions {
            doc_type: DocType::Matroska,
            timestamp_scale: scale,
        },
    )?;
    output.set_duration_ns(required(duration_ns, "duration missing")?)?;
    let mut ids = Vec::new();
    for plan in &plans {
        ids.push(output.add_track(plan.spec.clone())?);
    }
    let mut buf = Vec::new();
    let mut wrote_any = false;
    for packet in input.packets() {
        let packet = packet?;
        let Some(slot) = track_ids.iter().position(|id| *id == packet.track_id) else {
            continue;
        };
        input.read_packet_into(&packet, &mut buf)?;
        if let Some(block) = plans[slot].packet(&packet, &buf)? {
            output.write_packet(ids[slot], &block)?;
            if !wrote_any {
                assert!(output.set_duration_ns(1).is_err());
                wrote_any = true;
            }
        }
    }
    let mkv_bytes = output.finish()?;

    // Verify EBML header and Info/Duration wire fields independently.
    let (ebml_tag, ebml_body, seg_pos) =
        required(read_ebml_header_and_body(&mkv_bytes, 0), "EBML header")?;
    assert_eq!(ebml_tag, 0x1A45_DFA3);
    let mut pos = 0;
    let mut doc_type = None;
    let mut max_id_len = None;
    let mut max_size_len = None;
    while pos < ebml_body.len() {
        let (id, body, next) = required(read_ebml_header_and_body(ebml_body, pos), "EBML child")?;
        match id {
            0x4282 => doc_type = Some(body),
            0x42F2 => max_id_len = Some(read_ebml_uint(body)),
            0x42F3 => max_size_len = Some(read_ebml_uint(body)),
            _ => {}
        }
        pos = next;
    }
    assert_eq!(doc_type, Some(&b"matroska"[..]));
    assert_eq!(max_id_len, Some(4));
    assert_eq!(max_size_len, Some(8));

    let (seg_tag, seg_body, _) =
        required(read_ebml_header_and_body(&mkv_bytes, seg_pos), "Segment")?;
    assert_eq!(seg_tag, 0x1853_8067);
    let (info_tag, info_body, _) = required(read_ebml_header_and_body(seg_body, 0), "Info")?;
    assert_eq!(info_tag, 0x1549_A966);
    let mut info_pos = 0;
    let mut wire_scale = None;
    let mut wire_duration = None;
    while info_pos < info_body.len() {
        let (id, body, next) =
            required(read_ebml_header_and_body(info_body, info_pos), "Info child")?;
        match id {
            0x002A_D7B1 => wire_scale = Some(read_ebml_uint(body)),
            0x4489 => {
                let raw: [u8; 8] = body.try_into()?;
                wire_duration = Some(f64::from_be_bytes(raw));
            }
            _ => {}
        }
        info_pos = next;
    }
    assert_eq!(wire_scale, Some(scale));
    let dur_ticks = required(wire_duration, "Info/Duration (0x4489) missing")?;
    #[allow(
        clippy::cast_precision_loss,
        reason = "test verifies IEEE-754 Matroska duration matches expected ns"
    )]
    let dur_ns = dur_ticks * scale as f64;
    assert!((dur_ns - 66_666_667.0).abs() < 1.0, "got {dur_ns} ns");

    // Demux MKV back and verify every video frame and audio DiscardPadding.
    let mut mkv_input = mkv::Demuxer::open(Cursor::new(mkv_bytes))?;
    assert!(!mkv_input.truncated());
    assert_eq!(mkv_input.tracks().len(), 2);
    let mkv_video = required(
        mkv_input
            .tracks()
            .iter()
            .find(|t| t.kind == TrackKind::Video),
        "video track missing",
    )?;
    let mkv_audio = required(
        mkv_input
            .tracks()
            .iter()
            .find(|t| t.kind == TrackKind::Audio),
        "audio track missing",
    )?;
    assert_eq!(mkv_video.codec_id(), Some("V_MPEG4/ISO/AVC"));
    assert_eq!(mkv_audio.codec_id(), Some("A_AAC"));
    assert_eq!(
        mkv_audio.matroska.as_ref().map(|m| m.codec_delay),
        Some(21_333_333)
    );
    let video_packets: Vec<_> = mkv_input
        .track_packets(mkv_video.id)?
        .collect::<Result<_, _>>()?;
    let audio_packets: Vec<_> = mkv_input
        .track_packets(mkv_audio.id)?
        .collect::<Result<_, _>>()?;
    assert_eq!(video_packets.len(), 4);
    assert_eq!(
        video_packets.iter().map(|p| p.pts).collect::<Vec<_>>(),
        vec![0, 50_000, 16_667, 33_333]
    );
    assert_eq!(audio_packets.len(), 3);
    assert_eq!(audio_packets[2].discard_padding, Some(10_667));

    // Round-trip MKV -> MP4 (verifies synthesized decode-order DTS on B-frames).
    let mkv_tracks: Vec<fc_containr::Track> = mkv_input.tracks().to_vec();
    let mut mp4_out = mp4::Muxer::new(
        Cursor::new(Vec::new()),
        MuxOptions {
            brand: Brand::Isom,
            faststart: true,
            movie_timescale: 1_000,
        },
    )?;
    let mut mp4_plans = Vec::new();
    let mut mp4_ids = Vec::new();
    for track in &mkv_tracks {
        let packets: Vec<_> = mkv_input
            .track_packets(track.id)?
            .collect::<Result<_, _>>()?;
        let plan = mp4::StreamCopy::plan(track, &packets, 1_000)?;
        mp4_ids.push((track.id, mp4_out.add_track(plan.spec.clone())?));
        mp4_plans.push(plan);
    }
    for packet in mkv_input.packets() {
        let packet = packet?;
        let Some(slot) = mkv_tracks.iter().position(|t| t.id == packet.track_id) else {
            continue;
        };
        mkv_input.read_packet_into(&packet, &mut buf)?;
        let block = mp4_plans[slot].packet(&packet, &buf)?;
        mp4_out.write_packet(mp4_ids[slot].1, &block)?;
    }
    let rt_bytes = mp4_out.finish()?.into_inner();
    let mut rt_demux = mp4::Demuxer::open(Cursor::new(rt_bytes))?;
    let rt_video = required(
        rt_demux
            .tracks()
            .iter()
            .find(|t| t.kind == TrackKind::Video),
        "round-tripped video missing",
    )?;
    let rt_video_packets: Vec<_> = rt_demux
        .track_packets(rt_video.id)?
        .collect::<Result<_, _>>()?;
    assert_eq!(rt_video_packets.len(), 4);
    assert_eq!(
        rt_video_packets.iter().map(|p| p.pts).collect::<Vec<_>>(),
        vec![0, 50_000, 16_667, 33_333]
    );
    assert_eq!(
        rt_video_packets
            .iter()
            .filter_map(|p| p.dts)
            .collect::<Vec<_>>(),
        vec![0, 16_667, 33_333, 50_000]
    );
    let mut rt_payloads = Vec::new();
    for pkt in &rt_video_packets {
        rt_demux.read_packet_into(pkt, &mut buf)?;
        rt_payloads.push(buf.clone());
    }
    for (idx, (_, _, _, expected)) in video_frames.iter().enumerate() {
        assert_eq!(rt_payloads[idx].as_slice(), *expected);
    }
    Ok(())
}
