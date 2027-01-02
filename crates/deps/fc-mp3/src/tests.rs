//! Encoder/decoder roundtrip and interop tests.

use crate::{DecodedFrame, Error, Header, Mp3Decoder, Mp3Encoder, Mp3EncoderConfig};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn sine_pcm(rate: u32, channels: usize, seconds: f64, freq: f64, amp: f32) -> Vec<f32> {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "duration and rate are positive test constants"
    )]
    let frames = (f64::from(rate) * seconds) as usize;
    let mut out = Vec::with_capacity(frames * channels);
    for n in 0..frames {
        let t = f64::from(u32::try_from(n).unwrap_or(0)) / f64::from(rate);
        for ch in 0..channels {
            // Distinct per-channel phase: identical channels would hide a
            // left/right swap or a left-to-both copy in the SNR check.
            #[allow(
                clippy::cast_precision_loss,
                reason = "small channel indices convert exactly"
            )]
            let phase = ch as f64 * 0.37;
            let value = (2.0 * core::f64::consts::PI * freq * t + phase).sin() * f64::from(amp);
            #[allow(
                clippy::cast_possible_truncation,
                reason = "sine sample in [-1, 1] fits f32"
            )]
            out.push(value as f32);
        }
    }
    out
}

fn decode_all(data: &[u8]) -> Result<Vec<f32>, Error> {
    let mut decoder = Mp3Decoder::new();
    decoder.feed(data)?;
    let mut samples = Vec::new();
    while let Some(frame) = decoder.next_frame()? {
        samples.extend_from_slice(&frame.samples);
    }
    Ok(samples)
}

fn encode_all(
    pcm: &[f32],
    channels: u16,
    rate: u32,
    config: Mp3EncoderConfig,
) -> Result<Vec<u8>, Error> {
    let mut encoder = Mp3Encoder::new(config);
    encoder.push_pcm_f32(pcm, channels, rate)?;
    encoder.finish();
    let mut bytes = Vec::new();
    loop {
        match encoder.next_packet() {
            Ok(packet) => bytes.extend_from_slice(&packet),
            Err(Error::Eof | Error::Again) => break,
            Err(err) => return Err(err),
        }
    }
    Ok(bytes)
}

/// Best lag-aligned SNR (dB) of `decoded` against `reference`, searching
/// whole-frame lags and fitting one global gain. The first quarter of
/// the segment is skipped so encoder/decoder priming does not dominate.
fn best_snr_db(reference: &[f32], decoded: &[f32], channels: usize) -> f64 {
    let frames = reference.len() / channels;
    let skip = (frames / 4).min(16_000);
    let mut best = f64::NEG_INFINITY;
    for lag in -200_i32..=200 {
        let mut signal = vec![0.0_f64; channels];
        let mut error = vec![0.0_f64; channels];
        let mut compared = 0_usize;
        let mut complete = true;
        for n in skip..frames {
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_possible_wrap,
                clippy::cast_sign_loss,
                reason = "frame counts in tests are far below i32 limits"
            )]
            let d_idx = n as i32 + lag;
            if d_idx < 0 {
                complete = false;
                break;
            }
            #[allow(
                clippy::cast_sign_loss,
                reason = "negative lag indices are skipped above"
            )]
            let base = (d_idx as usize) * channels;
            if base + channels > decoded.len() {
                complete = false;
                break;
            }
            for ch in 0..channels {
                let r = f64::from(reference[n * channels + ch]);
                let d = f64::from(decoded[base + ch]);
                signal[ch] += r * r;
                error[ch] += (r - d) * (r - d);
            }
            compared += 1;
        }
        // Only accept a lag that compares the whole reference: a truncating
        // decoder must not pass on its matching prefix.
        if !complete || compared != frames - skip {
            continue;
        }
        // Score the worst channel so a swap or copy cannot hide.
        let mut worst = f64::INFINITY;
        for ch in 0..channels {
            if error[ch] > 0.0 && signal[ch] > 0.0 {
                worst = worst.min(10.0 * (signal[ch] / error[ch]).log10());
            } else {
                worst = f64::NEG_INFINITY;
            }
        }
        if worst > best {
            best = worst;
        }
    }
    best
}

#[test]
fn roundtrips_sine_at_mpeg1_and_mpeg2_rates() -> TestResult {
    for (rate, channels, kbps) in [
        (48_000_u32, 2_u16, 192_u32),
        (44_100, 2, 128),
        (44_100, 1, 64),
        (22_050, 2, 64),
        (11_025, 1, 32),
    ] {
        let pcm = sine_pcm(rate, channels as usize, 0.5, 440.0, 0.5);
        let bytes = encode_all(
            &pcm,
            channels,
            rate,
            Mp3EncoderConfig {
                bitrate_kbps: kbps,
                vbr_quality: None,
            },
        )?;
        let decoded = decode_all(&bytes)?;
        assert!(
            decoded.len() + 2_048 >= pcm.len(),
            "decoded {} samples for {} input samples",
            decoded.len(),
            pcm.len()
        );
        let snr = best_snr_db(&pcm, &decoded, channels as usize);
        assert!(
            snr >= 18.0,
            "roundtrip SNR {snr:.1} dB below 18 dB at {rate} Hz ch={channels} {kbps} kbps"
        );
    }
    Ok(())
}

#[test]
fn roundtrips_s16le_pcm() -> TestResult {
    let pcm = sine_pcm(44_100, 2, 0.25, 330.0, 0.4);
    let mut s16 = Vec::with_capacity(pcm.len() * 2);
    for &sample in &pcm {
        let v = (sample * 32_767.0).round();
        #[allow(
            clippy::cast_possible_truncation,
            reason = "scaled sine sample fits i16"
        )]
        let scaled = v as i16;
        s16.extend_from_slice(&scaled.to_le_bytes());
    }
    let mut encoder = Mp3Encoder::new(Mp3EncoderConfig {
        bitrate_kbps: 128,
        vbr_quality: None,
    });
    encoder.push_pcm_s16le(&s16, 2, 44_100)?;
    encoder.finish();
    let mut bytes = Vec::new();
    loop {
        match encoder.next_packet() {
            Ok(packet) => bytes.extend_from_slice(&packet),
            Err(Error::Eof | Error::Again) => break,
            Err(err) => return Err(Box::new(err)),
        }
    }
    let decoded = decode_all(&bytes)?;
    let snr = best_snr_db(&pcm, &decoded, 2);
    assert!(snr >= 18.0, "s16le roundtrip SNR {snr:.1} dB below 18 dB");
    Ok(())
}

#[test]
fn decodes_reference_encoded_sine() -> TestResult {
    let decoded = decode_all(crate::test_fixture::REFERENCE_SINE_MP3)?;
    let reference = sine_pcm(44_100, 1, 0.25, 440.0, 0.5);
    let snr = best_snr_db(&reference, &decoded, 1);
    assert!(snr >= 25.0, "reference decode SNR {snr:.1} dB below 25 dB");
    Ok(())
}

#[test]
fn tag_frame_uses_smallest_fitting_bitrate_audio_keeps_requested() -> TestResult {
    // The Info/LAME tag frame is sized at the smallest table bitrate whose
    // frame fits the 156-byte tag block (64 kbps at 48 kHz MPEG-1 stereo:
    // 144*64_000/48_000 = 192 bytes); audio frames keep the requested rate.
    let pcm = sine_pcm(48_000, 2, 0.25, 440.0, 0.5);
    let mut encoder = Mp3Encoder::new(Mp3EncoderConfig {
        bitrate_kbps: 320,
        vbr_quality: None,
    });
    encoder.push_pcm_f32(&pcm, 2, 48_000)?;
    encoder.finish();
    let mut packets = Vec::new();
    loop {
        match encoder.next_packet() {
            Ok(packet) => packets.push(packet),
            Err(Error::Eof | Error::Again) => break,
            Err(err) => return Err(Box::new(err)),
        }
    }
    let tag_header: Header =
        crate::decode::parse_header(&packets[0]).ok_or("missing tag frame sync")?;
    assert_eq!(tag_header.bitrate_kbps(), 64);
    assert_eq!(tag_header.sample_rate(), 48_000);
    assert_eq!(tag_header.channels(), 2);
    assert_eq!(tag_header.samples_per_frame(), 1152);
    let audio_header: Header =
        crate::decode::parse_header(&packets[1]).ok_or("missing audio frame sync")?;
    assert_eq!(audio_header.bitrate_kbps(), 320);
    Ok(())
}

#[test]
fn lame_tag_frame_is_finalized_after_finish() -> TestResult {
    let pcm = sine_pcm(44_100, 1, 0.25, 440.0, 0.5);
    let mut encoder = Mp3Encoder::new(Mp3EncoderConfig {
        bitrate_kbps: 64,
        vbr_quality: None,
    });
    assert!(encoder.lame_tag_frame().is_none());
    encoder.push_pcm_f32(&pcm, 1, 44_100)?;
    let first = encoder.next_packet()?;
    assert!(encoder.lame_tag_frame().is_none());
    encoder.finish();
    let tag = encoder
        .lame_tag_frame()
        .ok_or("missing lame tag after finish")?
        .to_vec();
    assert_eq!(tag.len(), first.len());
    assert_eq!(&tag[21..25], b"Info");
    let mut packets = vec![first];
    loop {
        match encoder.next_packet() {
            Ok(packet) => packets.push(packet),
            Err(Error::Eof | Error::Again) => break,
            Err(err) => return Err(Box::new(err)),
        }
    }
    let frames = u32::from_be_bytes(tag[29..33].try_into().map_err(|_| "tag slice")?);
    let total_bytes = u32::from_be_bytes(tag[33..37].try_into().map_err(|_| "tag slice")?);
    // Xing/Info counts exclude the metadata frame itself.
    assert_eq!(frames as usize, packets.len() - 1);
    let summed: usize = packets.iter().map(Vec::len).sum();
    assert_eq!(total_bytes as usize, summed);
    Ok(())
}

#[test]
fn rejects_invalid_encoder_inputs() -> TestResult {
    let mut encoder = Mp3Encoder::new(Mp3EncoderConfig {
        bitrate_kbps: 128,
        vbr_quality: None,
    });
    assert_eq!(
        encoder.push_pcm_f32(&[0.0; 6], 3, 44_100),
        Err(Error::InvalidInput)
    );
    assert_eq!(
        encoder.push_pcm_f32(&[0.0; 4], 2, 12_345),
        Err(Error::InvalidRate)
    );
    assert_eq!(
        encoder.push_pcm_f32(&[0.0; 3], 2, 44_100),
        Err(Error::InvalidInput)
    );
    assert_eq!(
        encoder.push_pcm_f32(&[f32::NAN, 0.0], 2, 44_100),
        Err(Error::InvalidSample)
    );
    encoder.push_pcm_f32(&[0.0; 4], 2, 44_100)?;
    encoder.finish();
    assert_eq!(
        encoder.push_pcm_f32(&[0.0; 4], 2, 44_100),
        Err(Error::InvalidInput)
    );
    Ok(())
}

#[test]
fn vbr_quality_index_clamps() {
    assert_eq!(crate::vbr_quality_index(-2.0), 0);
    assert_eq!(crate::vbr_quality_index(0.0), 0);
    assert_eq!(crate::vbr_quality_index(9.0), 9);
    assert_eq!(crate::vbr_quality_index(42.0), 9);
    assert_eq!(crate::vbr_quality_index(f32::NAN), 9);
}

#[test]
fn decoder_reports_header_facts() -> TestResult {
    let bytes = encode_all(
        &sine_pcm(22_050, 2, 0.25, 440.0, 0.5),
        2,
        22_050,
        Mp3EncoderConfig {
            bitrate_kbps: 64,
            vbr_quality: None,
        },
    )?;
    let mut decoder = Mp3Decoder::new();
    decoder.feed(&bytes)?;
    let frame: DecodedFrame = decoder.next_frame()?.ok_or("no frame decoded")?;
    assert_eq!(frame.sample_rate, 22_050);
    assert_eq!(frame.channels, 2);
    assert_eq!(frame.header.samples_per_frame(), 576);
    assert_eq!(frame.header.bitrate_kbps(), 64);
    assert!(!frame.header.is_mpeg1());
    assert!(!frame.header.protected());
    Ok(())
}

#[test]
fn drained_tag_is_not_patched_into_the_first_audio_frame() -> TestResult {
    let pcm = sine_pcm(44_100, 1, 0.5, 440.0, 0.5);
    let config = Mp3EncoderConfig {
        bitrate_kbps: 64,
        vbr_quality: None,
    };
    // Baseline: the tag stays queued until finish().
    let mut baseline = Mp3Encoder::new(config);
    baseline.push_pcm_f32(&pcm, 1, 44_100)?;
    baseline.finish();
    let mut expected = Vec::new();
    loop {
        match baseline.next_packet() {
            Ok(packet) => expected.push(packet),
            Err(Error::Eof | Error::Again) => break,
            Err(err) => return Err(Box::new(err)),
        }
    }
    // Pop the tag first, then finish: the queued audio frames must stay
    // byte-identical to the baseline's audio frames.
    let mut early = Mp3Encoder::new(config);
    early.push_pcm_f32(&pcm, 1, 44_100)?;
    let _tag = early.next_packet()?;
    early.finish();
    let mut actual = Vec::new();
    loop {
        match early.next_packet() {
            Ok(packet) => actual.push(packet),
            Err(Error::Eof | Error::Again) => break,
            Err(err) => return Err(Box::new(err)),
        }
    }
    assert_eq!(actual, expected[1..]);
    Ok(())
}

#[test]
fn snaps_unrepresentable_bitrates_to_the_table() -> TestResult {
    // 192 kbps is not in the MPEG-2 Layer III table: snap to 160.
    let bytes = encode_all(
        &sine_pcm(22_050, 2, 0.1, 440.0, 0.5),
        2,
        22_050,
        Mp3EncoderConfig {
            bitrate_kbps: 192,
            vbr_quality: None,
        },
    )?;
    // The first packet is the tag frame, sized at the smallest fitting
    // table bitrate (56 kbps at 22.05 kHz MPEG-2 stereo); the first audio
    // frame carries the snapped stream bitrate. Skip the tag frame by its
    // header-declared length.
    let tag_header = crate::decode::parse_header(&bytes).ok_or("missing frame sync")?;
    assert_eq!(tag_header.bitrate_kbps(), 56);
    let header = crate::decode::parse_header(&bytes[tag_header.frame_length()..])
        .ok_or("missing frame sync")?;
    assert_eq!(header.bitrate_kbps(), 160);
    assert_eq!(header.sample_rate(), 22_050);
    // A non-table MPEG-1 rate snaps down to the nearest entry.
    let bytes = encode_all(
        &sine_pcm(44_100, 2, 0.1, 440.0, 0.5),
        2,
        44_100,
        Mp3EncoderConfig {
            bitrate_kbps: 100,
            vbr_quality: None,
        },
    )?;
    // Tag frame: smallest fitting bitrate at 44.1 kHz MPEG-1 stereo is
    // 64 kbps (144*64_000/44_100 = 208 bytes >= 4 + 32 + 156).
    let tag_header = crate::decode::parse_header(&bytes).ok_or("missing frame sync")?;
    assert_eq!(tag_header.bitrate_kbps(), 64);
    let header = crate::decode::parse_header(&bytes[tag_header.frame_length()..])
        .ok_or("missing frame sync")?;
    assert_eq!(header.bitrate_kbps(), 96);
    Ok(())
}

#[test]
fn oversized_feed_is_rejected_without_poisoning_the_decoder() -> TestResult {
    let bytes = encode_all(
        &sine_pcm(44_100, 1, 0.1, 440.0, 0.5),
        1,
        44_100,
        Mp3EncoderConfig {
            bitrate_kbps: 64,
            vbr_quality: None,
        },
    )?;
    let mut decoder = Mp3Decoder::new();
    assert_eq!(
        decoder.feed(&vec![0_u8; 2 * 1024 * 1024]),
        Err(Error::BufferOverflow)
    );
    // The rejected bytes were not buffered, so a normal feed still works.
    decoder.feed(&bytes)?;
    assert!(decoder.next_frame()?.is_some());
    Ok(())
}

#[test]
fn long_input_encodes_past_the_internal_drain() -> TestResult {
    // More than 1M samples per channel triggers the encoder's internal
    // plane drain; a stale length there panicked on the second drain.
    let pcm = sine_pcm(8_000, 1, 132.0, 440.0, 0.5);
    assert!(pcm.len() > 1_000_000);
    let bytes = encode_all(
        &pcm,
        1,
        8_000,
        Mp3EncoderConfig {
            bitrate_kbps: 32,
            vbr_quality: None,
        },
    )?;
    let decoded = decode_all(&bytes)?;
    assert!(decoded.len() > 1_000_000);
    Ok(())
}

#[test]
fn extreme_bitrates_produce_well_formed_frames() -> TestResult {
    for (rate, channels, kbps) in [
        (44_100_u32, 2_u16, 32_u32),
        (44_100, 1, 320),
        (8_000, 2, 160),
        (22_050, 1, 8),
    ] {
        let pcm = sine_pcm(rate, usize::from(channels), 0.3, 440.0, 0.9);
        let bytes = encode_all(
            &pcm,
            channels,
            rate,
            Mp3EncoderConfig {
                bitrate_kbps: kbps,
                vbr_quality: None,
            },
        )?;
        // Frame headers must tile the stream exactly: no truncated frame.
        let mut offset = 0_usize;
        while offset + 4 <= bytes.len() {
            let header = crate::decode::parse_header(&bytes[offset..]).ok_or("frame sync")?;
            assert!(header.frame_length() > 0);
            offset += header.frame_length();
        }
        assert_eq!(offset, bytes.len(), "{rate} Hz {channels} ch {kbps} kbps");
        let decoded = decode_all(&bytes)?;
        assert_ne!(decoded.len(), 0);
    }
    Ok(())
}

fn prefix_snr_db(reference: &[f32], decoded: &[f32]) -> f64 {
    let n = reference.len().min(decoded.len());
    let mut signal = 0.0_f64;
    let mut error = 0.0_f64;
    for i in 0..n {
        let r = f64::from(reference[i]);
        let d = f64::from(decoded[i]);
        signal += r * r;
        error += (r - d) * (r - d);
    }
    if error == 0.0 && signal > 0.0 {
        f64::INFINITY
    } else if error > 0.0 && signal > 0.0 {
        10.0 * (signal / error).log10()
    } else {
        f64::NEG_INFINITY
    }
}

#[test]
fn flush_preserves_the_signal_suffix() -> TestResult {
    let config = Mp3EncoderConfig {
        bitrate_kbps: 128,
        vbr_quality: None,
    };
    // Frame-aligned, non-periodic input (chirp plus an isolated end burst) so
    // a missing suffix cannot hide behind a stationary sine. The flush path,
    // not the partial-frame pad, must carry the last granule's overlap.
    let frames = 1_152 * 8;
    let mut pcm = Vec::with_capacity(frames);
    for n in 0..frames {
        let t = f64::from(u32::try_from(n).unwrap_or(0)) / 44_100.0;
        let chirp = (2.0 * core::f64::consts::PI * (200.0 * t + 2_000.0 * t * t)).sin();
        let burst = if n + 400 >= frames {
            (2.0 * core::f64::consts::PI * 1_000.0 * t).sin()
        } else {
            0.0
        };
        #[allow(
            clippy::cast_possible_truncation,
            reason = "bounded synthetic signal fits f32"
        )]
        pcm.push(((chirp + burst) * 0.4) as f32);
    }
    let mut padded = pcm.clone();
    padded.resize(pcm.len() + 1_152 * 4, 0.0);
    let short = decode_all(&encode_all(&pcm, 1, 44_100, config)?)?;
    let long = decode_all(&encode_all(&padded, 1, 44_100, config)?)?;
    // The flush must deliver the whole input after the codec delay: a
    // truncated output cannot pass by matching only a shared prefix.
    assert!(
        short.len() >= pcm.len(),
        "decoded suffix truncated: {} < {}",
        short.len(),
        pcm.len()
    );
    assert!(long.len() >= pcm.len());
    // Establish the codec delay from an earlier window, never from the
    // suffix itself, so a misplaced suffix cannot pick its own delay.
    let probe = 1_024.min(pcm.len() / 2);
    let probe_start = pcm.len() / 4;
    let mut best_lag = 0_usize;
    let mut best_probe = f64::NEG_INFINITY;
    for lag in 0..4_096_usize {
        if probe_start + lag + probe > short.len() {
            break;
        }
        let snr = prefix_snr_db(
            &pcm[probe_start..probe_start + probe],
            &short[probe_start + lag..probe_start + lag + probe],
        );
        if snr > best_probe {
            best_probe = snr;
            best_lag = lag;
        }
    }
    assert!(
        best_probe > 20.0,
        "codec delay not found: {best_probe:.1} dB"
    );
    // Then require the complete suffix at that same delay.
    let tail = 1_024.min(pcm.len());
    let start = pcm.len() - tail;
    assert!(
        start + best_lag + tail <= short.len(),
        "decoded output ends before the suffix at delay {best_lag}"
    );
    let snr = prefix_snr_db(
        &pcm[start..],
        &short[start + best_lag..start + best_lag + tail],
    );
    assert!(snr > 20.0, "decoded suffix not reached: {snr:.1} dB");
    // And it matches the explicitly padded reference over the overlap.
    let n = short.len().min(long.len());
    let snr = prefix_snr_db(&short[..n], &long[..n]);
    assert!(snr > 30.0, "flush suffix drifted: {snr:.1} dB");
    Ok(())
}

#[test]
fn tiny_audio_frames_still_queue_full_tag_at_bumped_bitrate() -> TestResult {
    // Even at the smallest audio bitrate (24-byte frames), the metadata
    // frame is bumped to the smallest table bitrate fitting the full
    // 156-byte Info+LAME block, so gapless tags survive low bitrates.
    for channels in [1_u16, 2] {
        let pcm = sine_pcm(24_000, usize::from(channels), 0.2, 440.0, 0.5);
        let mut encoder = Mp3Encoder::new(Mp3EncoderConfig {
            bitrate_kbps: 8,
            vbr_quality: None,
        });
        encoder.push_pcm_f32(&pcm, channels, 24_000)?;
        let first = encoder.next_packet()?;
        encoder.finish();
        let tag = encoder.lame_tag_frame().ok_or("missing tag")?;
        // MPEG-2 side info: 17 stereo / 9 mono bytes after the 4-byte header.
        let off = if channels == 1 { 13 } else { 21 };
        assert_eq!(&tag[off..off + 4], b"Info");
        assert_eq!(
            u32::from_be_bytes(tag[off + 4..off + 8].try_into()?),
            0x0F,
            "full Xing flags for channels={channels}"
        );
        // The queued first packet is the (patched) tag frame itself.
        assert_eq!(first.len(), tag.len());
        loop {
            match encoder.next_packet() {
                Ok(_) => {}
                Err(Error::Eof | Error::Again) => break,
                Err(err) => return Err(Box::new(err)),
            }
        }
    }
    Ok(())
}

#[test]
fn drain_boundary_lengths_encode_without_panicking() -> TestResult {
    // The analysis-plane compaction cursor can overshoot the stored samples
    // by up to 31 on the flush path; these lengths straddle the 1M boundary.
    // Shifted down by the 512-frame FIR pre-pad prepended at resolve, so
    // plane lengths (frames + 512) straddle 1M during the flush path.
    for frames in [999_456_usize, 999_457, 999_487, 999_488, 999_489] {
        let mut pcm = Vec::with_capacity(frames);
        for n in 0..frames {
            let t = f64::from(u32::try_from(n).unwrap_or(0)) / 8_000.0;
            #[allow(
                clippy::cast_possible_truncation,
                reason = "sine sample in [-1, 1] fits f32"
            )]
            pcm.push(((2.0 * core::f64::consts::PI * 440.0 * t).sin() * 0.5) as f32);
        }
        let bytes = encode_all(
            &pcm,
            1,
            8_000,
            Mp3EncoderConfig {
                bitrate_kbps: 64,
                vbr_quality: None,
            },
        )?;
        assert!(!bytes.is_empty(), "{frames} samples produced no packets");
    }
    Ok(())
}

/// Parabolic stereo chirp matching the `audio_60s_stereo.wav` fixture shape
/// (constant period for the first 0.25 s, then sweeping upward).
fn fixture_style_chirp_stereo(rate: u32, seconds: usize) -> Vec<f32> {
    let frames = usize::try_from(rate).unwrap_or(0) * seconds;
    let mut phase_l: u16 = 0;
    let mut phase_r: u16 = 8_192;
    let mut phase_bass: u16 = 0;
    let parabolic = |phase: u16| -> i64 {
        let signed = i64::from(phase) - 32_768;
        (signed * (32_768 - signed.abs())) >> 14
    };
    let mut out = Vec::with_capacity(frames * 2);
    for frame in 0..frames {
        let sweep = u16::try_from((frame / 12_000) % 240).unwrap_or(0);
        phase_l = phase_l.wrapping_add(300 + sweep);
        phase_r = phase_r.wrapping_add(450 + sweep);
        phase_bass = phase_bass.wrapping_add(150);
        let bass = parabolic(phase_bass) / 3;
        #[allow(
            clippy::cast_precision_loss,
            reason = "16-bit synthetic PCM fits f32 cleanly"
        )]
        {
            out.push((parabolic(phase_l) + bass).clamp(-32_767, 32_767) as f32 / 32_768.0);
            out.push((parabolic(phase_r) + bass).clamp(-32_767, 32_767) as f32 / 32_768.0);
        }
    }
    out
}

fn lame_crc16(bytes: &[u8]) -> u16 {
    let mut crc = 0_u16;
    for &byte in bytes {
        crc ^= u16::from(byte);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xA001
            } else {
                crc >> 1
            };
        }
    }
    crc
}

#[test]
fn periodic_prefix_chirp_aligns_without_sample_slip_over_six_seconds() -> TestResult {
    let rate = 48_000_u32;
    let channels = 2_usize;
    let pcm = fixture_style_chirp_stereo(rate, 6);
    let input_frames = pcm.len() / channels;
    let mut encoder = Mp3Encoder::new(Mp3EncoderConfig {
        bitrate_kbps: 192,
        vbr_quality: None,
    });
    encoder.push_pcm_f32(&pcm, 2, rate)?;
    encoder.finish();
    let mut bytes = Vec::new();
    loop {
        match encoder.next_packet() {
            Ok(packet) => bytes.extend_from_slice(&packet),
            Err(Error::Eof | Error::Again) => break,
            Err(err) => return Err(Box::new(err)),
        }
    }
    let tag = encoder
        .lame_tag_frame()
        .ok_or("missing finalized LAME tag")?;
    let tag_offset = 4 + 32;
    assert_eq!(&tag[tag_offset..tag_offset + 4], b"Info");
    assert_eq!(
        u32::from_be_bytes(tag[tag_offset + 4..tag_offset + 8].try_into()?),
        0x0F
    );
    let frames_written = u32::from_be_bytes(tag[tag_offset + 8..tag_offset + 12].try_into()?);
    let lame = tag_offset + 120;
    assert_eq!(&tag[lame..lame + 9], b"LAMEfcmp3");
    let enc_delay = (u32::from(tag[lame + 21]) << 4) | (u32::from(tag[lame + 22]) >> 4);
    let enc_padding = ((u32::from(tag[lame + 22]) & 0x0F) << 8) | u32::from(tag[lame + 23]);
    assert_eq!(enc_delay, 1088 - 529);
    let emitted_frames = frames_written * 1152;
    assert_eq!(
        emitted_frames - (enc_delay + 529) - (enc_padding - 529),
        u32::try_from(input_frames)?
    );
    // Anchor the CRC helper to the canonical CRC-16/IBM (ARC) check value.
    assert_eq!(lame_crc16(b"123456789"), 0xBB3D);
    let stored_crc = u16::from_be_bytes(tag[lame + 34..lame + 36].try_into()?);
    assert_eq!(stored_crc, lame_crc16(&tag[..lame + 34]));

    let decoded = decode_all(&bytes)?;
    // Score the first 0.5 s across 0..=2048 frames: without the leading FIR
    // pre-pad, startup attenuation lets the 437-sample periodic alias (lag
    // ~1013) beat the true delay.
    let prefix_samples = 24_000 * channels;
    let mut best_lag = 0_usize;
    let mut best_prefix = f64::NEG_INFINITY;
    for lag in 0..=2_048_usize {
        let off = lag * channels;
        if off + prefix_samples > decoded.len() {
            break;
        }
        let mut sig = 0.0_f64;
        let mut err = 0.0_f64;
        let mut i = 0_usize;
        while i < prefix_samples {
            let r = f64::from(pcm[i]);
            let d = f64::from(decoded[off + i]);
            sig += r * r;
            err += (r - d) * (r - d);
            i += 16;
        }
        let snr = 10.0 * (sig / err).log10();
        if snr > best_prefix {
            best_prefix = snr;
            best_lag = lag;
        }
    }
    assert_eq!(
        best_lag, 1088,
        "prefix alignment latched onto wrong lag {best_lag} ({best_prefix:.2} dB)"
    );
    let aligned = &decoded[best_lag * channels..];
    // Startup block must stay accurate (no attenuated/zeroed priming ramp:
    // was ~3.9 dB before the pre-pad, ~30 dB for libmp3lame on this step onset).
    let startup_snr = prefix_snr_db(&pcm[..576 * channels], &aligned[..576 * channels]);
    assert!(
        startup_snr >= 30.0,
        "startup SNR too low: {startup_snr:.2} dB"
    );
    // Every 1 s window over the full 6 s chirp must hold high SNR (no drift).
    for sec in 0..6_usize {
        let start = sec * rate as usize * channels;
        let end = start + rate as usize * channels;
        let win_snr = prefix_snr_db(&pcm[start..end], &aligned[start..end]);
        assert!(
            win_snr >= 40.0,
            "second {sec} SNR decayed to {win_snr:.2} dB at lag {best_lag}"
        );
    }
    let full_snr = prefix_snr_db(&pcm, aligned);
    assert!(full_snr >= 40.0, "full 6 s SNR too low: {full_snr:.2} dB");
    Ok(())
}

#[test]
fn lame_gapless_header_matches_mpeg2_and_bumps_small_frame_tags() -> TestResult {
    // MPEG-2 stereo 22.05 kHz 64 kbps (208-byte frame >= 4 + 17 + 156): full LAME tag.
    let pcm = sine_pcm(22_050, 2, 0.5, 440.0, 0.5);
    let mut enc = Mp3Encoder::new(Mp3EncoderConfig {
        bitrate_kbps: 64,
        vbr_quality: None,
    });
    enc.push_pcm_f32(&pcm, 2, 22_050)?;
    enc.finish();
    let tag = enc.lame_tag_frame().ok_or("missing MPEG-2 tag")?;
    let tag_offset = 4 + 17;
    assert_eq!(
        u32::from_be_bytes(tag[tag_offset + 4..tag_offset + 8].try_into()?),
        0x0F
    );
    let frames_written = u32::from_be_bytes(tag[tag_offset + 8..tag_offset + 12].try_into()?);
    let lame = tag_offset + 120;
    let enc_delay = (u32::from(tag[lame + 21]) << 4) | (u32::from(tag[lame + 22]) >> 4);
    let enc_padding = ((u32::from(tag[lame + 22]) & 0x0F) << 8) | u32::from(tag[lame + 23]);
    assert_eq!(enc_delay, 1088 - 529);
    assert_eq!(
        frames_written * 576 - (enc_delay + 529) - (enc_padding - 529),
        u32::try_from(pcm.len() / 2)?
    );
    assert_eq!(
        u16::from_be_bytes(tag[lame + 34..lame + 36].try_into()?),
        lame_crc16(&tag[..lame + 34])
    );

    // MPEG-1 stereo 44.1 kHz 32 kbps (104-byte audio frame < 4 + 32 + 156):
    // the tag frame is bumped to the smallest fitting bitrate (64 kbps,
    // 208 bytes) so it still carries the full LAME gapless tag.
    let pcm_small = sine_pcm(44_100, 2, 0.25, 440.0, 0.5);
    let mut enc_small = Mp3Encoder::new(Mp3EncoderConfig {
        bitrate_kbps: 32,
        vbr_quality: None,
    });
    enc_small.push_pcm_f32(&pcm_small, 2, 44_100)?;
    enc_small.finish();
    let small_tag = enc_small
        .lame_tag_frame()
        .ok_or("missing small-frame tag")?;
    let small_off = 4 + 32;
    assert_eq!(&small_tag[small_off..small_off + 4], b"Info");
    assert_eq!(
        u32::from_be_bytes(small_tag[small_off + 4..small_off + 8].try_into()?),
        0x0F,
        "small audio frames still get the full tag at a bumped bitrate"
    );
    let small_frames = u32::from_be_bytes(small_tag[small_off + 8..small_off + 12].try_into()?);
    let small_lame = small_off + 120;
    let small_delay =
        (u32::from(small_tag[small_lame + 21]) << 4) | (u32::from(small_tag[small_lame + 22]) >> 4);
    let small_padding = ((u32::from(small_tag[small_lame + 22]) & 0x0F) << 8)
        | u32::from(small_tag[small_lame + 23]);
    assert_eq!(small_delay, 1088 - 529);
    assert_eq!(
        small_frames * 1152 - (small_delay + 529) - (small_padding - 529),
        u32::try_from(pcm_small.len() / 2)?
    );
    Ok(())
}

#[test]
fn mpeg2_chirp_decodes_at_lag_1088() -> TestResult {
    // The MPEG-2/2.5 raw roundtrip delay must match the MPEG-1 delay the
    // LAME tag advertises (1088 = enc_delay 559 + decoder delay 529):
    // decode the MPEG-2 stream and verify alignment empirically, not just
    // the tag algebra.
    let rate = 22_050_u32;
    let channels = 2_usize;
    let pcm = fixture_style_chirp_stereo(rate, 2);
    let mut encoder = Mp3Encoder::new(Mp3EncoderConfig {
        bitrate_kbps: 64,
        vbr_quality: None,
    });
    encoder.push_pcm_f32(&pcm, 2, rate)?;
    encoder.finish();
    let mut bytes = Vec::new();
    loop {
        match encoder.next_packet() {
            Ok(packet) => bytes.extend_from_slice(&packet),
            Err(Error::Eof | Error::Again) => break,
            Err(err) => return Err(Box::new(err)),
        }
    }
    let decoded = decode_all(&bytes)?;
    let prefix_samples = 5_512 * channels;
    let mut best_lag = 0_usize;
    let mut best_prefix = f64::NEG_INFINITY;
    for lag in 0..=2_048_usize {
        let off = lag * channels;
        if off + prefix_samples > decoded.len() {
            break;
        }
        let mut sig = 0.0_f64;
        let mut err = 0.0_f64;
        let mut i = 0_usize;
        while i < prefix_samples {
            let r = f64::from(pcm[i]);
            let d = f64::from(decoded[off + i]);
            sig += r * r;
            err += (r - d) * (r - d);
            i += 16;
        }
        let snr = 10.0 * (sig / err).log10();
        if snr > best_prefix {
            best_prefix = snr;
            best_lag = lag;
        }
    }
    assert_eq!(
        best_lag, 1088,
        "MPEG-2 lag {best_lag} ({best_prefix:.2} dB)"
    );
    let aligned = &decoded[best_lag * channels..];
    let full_snr = prefix_snr_db(&pcm, aligned);
    assert!(
        full_snr >= 25.0,
        "MPEG-2 full SNR too low: {full_snr:.2} dB"
    );
    Ok(())
}

#[test]
fn s16le_push_tag_matches_f32_accounting() -> TestResult {
    // The s16le push path must count input frames identically: same delay,
    // identity, music length == Xing bytes, and music CRC over the audio
    // packets (tag packet excluded).
    let pcm = sine_pcm(48_000, 2, 0.5, 440.0, 0.5);
    let mut le = Vec::with_capacity(pcm.len() * 2);
    for &sample in &pcm {
        #[allow(
            clippy::cast_possible_truncation,
            reason = "synthetic PCM in [-1, 1] scaled to i16 range"
        )]
        let v = i16::try_from((sample * 32_767.0).round() as i32).unwrap_or(0);
        le.extend_from_slice(&v.to_le_bytes());
    }
    let mut encoder = Mp3Encoder::new(Mp3EncoderConfig {
        bitrate_kbps: 192,
        vbr_quality: None,
    });
    encoder.push_pcm_s16le(&le, 2, 48_000)?;
    encoder.finish();
    let mut packets: Vec<Vec<u8>> = Vec::new();
    loop {
        match encoder.next_packet() {
            Ok(packet) => packets.push(packet),
            Err(Error::Eof | Error::Again) => break,
            Err(err) => return Err(Box::new(err)),
        }
    }
    assert!(packets.len() >= 3, "tag plus audio frames expected");
    let tag = encoder
        .lame_tag_frame()
        .ok_or("missing finalized LAME tag")?;
    assert_eq!(packets[0], tag, "queued tag packet patched in place");
    let tag_offset = 4 + 32;
    let lame = tag_offset + 120;
    let frames_written = u32::from_be_bytes(tag[tag_offset + 8..tag_offset + 12].try_into()?);
    let xing_bytes = u32::from_be_bytes(tag[tag_offset + 12..tag_offset + 16].try_into()?);
    let music_length = u32::from_be_bytes(tag[lame + 28..lame + 32].try_into()?);
    assert_eq!(music_length, xing_bytes);
    assert_eq!(
        usize::try_from(xing_bytes)?,
        packets.iter().map(Vec::len).sum::<usize>()
    );
    let mut music_crc = 0_u16;
    for &byte in packets[1..].iter().flatten() {
        music_crc ^= u16::from(byte);
        for _ in 0..8 {
            music_crc = if music_crc & 1 != 0 {
                (music_crc >> 1) ^ 0xA001
            } else {
                music_crc >> 1
            };
        }
    }
    assert_eq!(
        u16::from_be_bytes(tag[lame + 32..lame + 34].try_into()?),
        music_crc
    );
    // Misc byte: 48 kHz source-rate enum 2 (bits 6-7), stereo mode 1 (bits 2-4).
    assert_eq!(tag[lame + 24], 0x84);
    let enc_delay = (u32::from(tag[lame + 21]) << 4) | (u32::from(tag[lame + 22]) >> 4);
    let enc_padding = ((u32::from(tag[lame + 22]) & 0x0F) << 8) | u32::from(tag[lame + 23]);
    assert_eq!(enc_delay, 1088 - 529);
    assert_eq!(
        frames_written * 1152 - (enc_delay + 529) - (enc_padding - 529),
        u32::try_from(pcm.len() / 2)?
    );
    Ok(())
}

#[test]
fn rejected_first_push_then_valid_encode_keeps_priming() -> TestResult {
    // A rejected first push (bad rate) must not commit params, pre-pad, or
    // frame counts: the following valid encode still advertises delay 559
    // and exact gapless identity.
    let pcm = sine_pcm(44_100, 2, 0.25, 440.0, 0.5);
    let mut encoder = Mp3Encoder::new(Mp3EncoderConfig {
        bitrate_kbps: 128,
        vbr_quality: None,
    });
    assert!(encoder.push_pcm_f32(&pcm, 2, 9_999).is_err());
    assert!(encoder.lame_tag_frame().is_none());
    encoder.push_pcm_f32(&pcm, 2, 44_100)?;
    encoder.finish();
    let tag = encoder
        .lame_tag_frame()
        .ok_or("missing finalized LAME tag")?;
    let lame = 4 + 32 + 120;
    let enc_delay = (u32::from(tag[lame + 21]) << 4) | (u32::from(tag[lame + 22]) >> 4);
    let enc_padding = ((u32::from(tag[lame + 22]) & 0x0F) << 8) | u32::from(tag[lame + 23]);
    assert_eq!(enc_delay, 1088 - 529);
    let frames_written = u32::from_be_bytes(tag[4 + 32 + 8..4 + 32 + 12].try_into()?);
    assert_eq!(
        frames_written * 1152 - (enc_delay + 529) - (enc_padding - 529),
        u32::try_from(pcm.len() / 2)?
    );
    Ok(())
}

#[test]
fn empty_stream_emits_single_trailing_frame() -> TestResult {
    // An empty push + finish must not analyze the FIR pre-pad into an extra
    // silent frame: tag + exactly one trailing audio frame, identity holds
    // at zero input (1152 emitted - 1088 delay - 64 trail = 0).
    let mut encoder = Mp3Encoder::new(Mp3EncoderConfig {
        bitrate_kbps: 128,
        vbr_quality: None,
    });
    encoder.push_pcm_f32(&[], 2, 44_100)?;
    encoder.finish();
    let mut packets = 0_usize;
    loop {
        match encoder.next_packet() {
            Ok(_) => packets += 1,
            Err(Error::Eof | Error::Again) => break,
            Err(err) => return Err(Box::new(err)),
        }
    }
    assert_eq!(packets, 2, "tag frame plus one trailing audio frame");
    let tag = encoder
        .lame_tag_frame()
        .ok_or("missing finalized LAME tag")?;
    let lame = 4 + 32 + 120;
    let enc_padding = ((u32::from(tag[lame + 22]) & 0x0F) << 8) | u32::from(tag[lame + 23]);
    assert_eq!(enc_padding - 529, 64);
    Ok(())
}
