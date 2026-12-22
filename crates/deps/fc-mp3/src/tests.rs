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
fn first_frame_header_carries_requested_bitrate() -> TestResult {
    let pcm = sine_pcm(48_000, 2, 0.25, 440.0, 0.5);
    let bytes = encode_all(
        &pcm,
        2,
        48_000,
        Mp3EncoderConfig {
            bitrate_kbps: 320,
            vbr_quality: None,
        },
    )?;
    let header: Header = crate::decode::parse_header(&bytes).ok_or("missing frame sync")?;
    assert_eq!(header.bitrate_kbps(), 320);
    assert_eq!(header.sample_rate(), 48_000);
    assert_eq!(header.channels(), 2);
    assert_eq!(header.samples_per_frame(), 1152);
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
    let header = crate::decode::parse_header(&bytes).ok_or("missing frame sync")?;
    assert_eq!(header.bitrate_kbps(), 160);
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
    let header = crate::decode::parse_header(&bytes).ok_or("missing frame sync")?;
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
fn tiny_frames_do_not_queue_unidentified_tags() -> TestResult {
    for channels in [1_u16, 2] {
        let pcm = sine_pcm(24_000, usize::from(channels), 0.2, 440.0, 0.5);
        let mut encoder = Mp3Encoder::new(Mp3EncoderConfig {
            bitrate_kbps: 8,
            vbr_quality: None,
        });
        encoder.push_pcm_f32(&pcm, channels, 24_000)?;
        let first = encoder.next_packet()?;
        encoder.finish();
        if channels == 2 {
            // A 24-byte stereo frame cannot even hold the marker: no tag is
            // queued and the first packet is real audio.
            assert!(encoder.lame_tag_frame().is_none());
            assert!(crate::decode::parse_header(&first).is_some());
        } else {
            // The mono frame holds the marker but not the counts, so none are
            // advertised.
            let tag = encoder.lame_tag_frame().ok_or("missing mono tag")?;
            assert_eq!(&tag[13..17], b"Info");
            assert_eq!(&tag[17..21], &[0, 0, 0, 0]);
        }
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
    for frames in [999_968_usize, 999_969, 999_999, 1_000_000, 1_000_001] {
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
