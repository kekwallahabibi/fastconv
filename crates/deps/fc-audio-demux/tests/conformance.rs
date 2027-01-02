use std::error::Error as StdError;
use std::fs::File;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use fc_audio_demux::{AudioBuffer, AudioCodec, Error, make_audio_decoder, open_with_extension};

type TestResult<T = ()> = Result<T, Box<dyn StdError>>;
type DecodedTrack<T> = (AudioCodec, u32, u16, Option<u64>, usize, Vec<T>);

fn fixture_dir() -> Option<PathBuf> {
    // `cargo xtask gen-fixtures` writes <checkout>/fixtures/audio_batch;
    // resolve relative to this crate first, then the NAS shared clone.
    let local = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../fixtures/audio_batch");
    if local.is_dir() {
        return Some(local);
    }
    let home = std::env::var_os("HOME")?;
    let dir = PathBuf::from(home).join("NASDaten/Bo/Code/fastconv/fixtures/audio_batch");
    dir.is_dir().then_some(dir)
}

fn decode_all_i16(path: &Path) -> TestResult<DecodedTrack<i16>> {
    let file = File::open(path)?;
    let ext = path.extension().and_then(|s| s.to_str());
    let mut reader = open_with_extension(file, ext)?;
    let track = reader
        .default_audio_track()
        .ok_or_else(|| format!("no track in {}", path.display()))?
        .clone();
    let mut dec = make_audio_decoder(&track.params)?;
    let mut buf = AudioBuffer::new();
    let mut all = Vec::new();
    let mut packets = 0_usize;
    while let Some(pkt) = reader.next_packet()? {
        packets += 1;
        dec.decode_packet(&pkt.data, &mut buf)?;
        let n = buf.samples_interleaved();
        if n > 0 {
            let start = all.len();
            all.resize(start + n, 0);
            buf.copy_to_i16(&mut all[start..]);
        }
    }
    dec.flush(&mut buf)?;
    let n = buf.samples_interleaved();
    if n > 0 {
        let start = all.len();
        all.resize(start + n, 0);
        buf.copy_to_i16(&mut all[start..]);
    }
    Ok((
        track.params.codec,
        track.params.sample_rate.unwrap_or(0),
        track.params.channels.unwrap_or(0),
        track.num_frames,
        packets,
        all,
    ))
}

fn decode_all_f32(path: &Path) -> TestResult<DecodedTrack<f32>> {
    let file = File::open(path)?;
    let ext = path.extension().and_then(|s| s.to_str());
    let mut reader = open_with_extension(file, ext)?;
    let track = reader
        .default_audio_track()
        .ok_or_else(|| format!("no track in {}", path.display()))?
        .clone();
    let mut dec = make_audio_decoder(&track.params)?;
    let mut buf = AudioBuffer::new();
    let mut all = Vec::new();
    let mut packets = 0_usize;
    while let Some(pkt) = reader.next_packet()? {
        packets += 1;
        dec.decode_packet(&pkt.data, &mut buf)?;
        let n = buf.samples_interleaved();
        if n > 0 {
            let start = all.len();
            all.resize(start + n, 0.0);
            buf.copy_to_f32(&mut all[start..]);
        }
    }
    dec.flush(&mut buf)?;
    let n = buf.samples_interleaved();
    if n > 0 {
        let start = all.len();
        all.resize(start + n, 0.0);
        buf.copy_to_f32(&mut all[start..]);
    }
    Ok((
        track.params.codec,
        track.params.sample_rate.unwrap_or(0),
        track.params.channels.unwrap_or(0),
        track.num_frames,
        packets,
        all,
    ))
}

#[test]
fn phase_ab_lossless_bit_exact_across_containers() -> TestResult {
    let Some(dir) = fixture_dir() else {
        eprintln!("skipping: audio_batch fixtures not found (run `cargo xtask gen-fixtures`)");
        return Ok(());
    };
    let (wav_codec, wav_rate, wav_ch, wav_frames, wav_pkts, reference) =
        decode_all_i16(&dir.join("wav_track.wav"))?;
    assert_eq!(wav_codec, AudioCodec::PcmS16Le);
    assert_eq!(wav_rate, 48_000);
    assert_eq!(wav_ch, 2);
    assert_eq!(wav_frames, Some(480_000));
    assert_eq!(wav_pkts, 118);
    assert_eq!(reference.len(), 960_000);

    let cases = [
        #[cfg(feature = "aiff")]
        (
            "aiff_track.aiff",
            AudioCodec::PcmS16Be,
            48_000,
            2,
            Some(480_000),
        ),
        (
            "flac_track.flac",
            AudioCodec::Flac,
            48_000,
            2,
            Some(480_000),
        ),
        #[cfg(feature = "alac")]
        ("alac_track.m4a", AudioCodec::Alac, 48_000, 2, Some(480_000)),
    ];
    for (name, exp_codec, exp_rate, exp_ch, exp_frames) in cases {
        let (codec, rate, ch, num_frames, pkts, actual) = decode_all_i16(&dir.join(name))?;
        assert_eq!(codec, exp_codec, "{name} codec");
        assert_eq!(rate, exp_rate, "{name} rate");
        assert_eq!(ch, exp_ch, "{name} channels");
        assert_eq!(num_frames, exp_frames, "{name} num_frames");
        assert!(pkts > 0, "{name} packet count");
        assert_eq!(actual.len(), reference.len(), "{name} sample count");
        assert_eq!(
            actual, reference,
            "{name} must match reference PCM bit-exactly"
        );
    }
    Ok(())
}

#[test]
fn phase_ab_lossy_parity_against_reference_wav() -> TestResult {
    let Some(dir) = fixture_dir() else {
        eprintln!("skipping: audio_batch fixtures not found (run `cargo xtask gen-fixtures`)");
        return Ok(());
    };
    let (_, _, _, _, _, ref_i16) = decode_all_i16(&dir.join("wav_track.wav"))?;
    let reference: Vec<f32> = ref_i16.iter().map(|&s| f32::from(s) / 32_768.0).collect();

    let cases = [
        (
            "ogg_track.ogg",
            AudioCodec::Vorbis,
            48_000,
            2,
            18.0_f64,
            128,
        ),
        ("m4a_track.m4a", AudioCodec::Aac, 48_000, 2, 18.0_f64, 2048),
        ("aac_track.aac", AudioCodec::Aac, 48_000, 2, 18.0_f64, 2048),
        ("mp3_track.mp3", AudioCodec::Mp3, 48_000, 2, 15.0_f64, 2048),
    ];
    for (name, exp_codec, exp_rate, exp_ch, min_snr, max_lag) in cases {
        let (codec, rate, ch, _num_frames, pkts, actual) = decode_all_f32(&dir.join(name))?;
        assert_eq!(codec, exp_codec, "{name} codec");
        assert_eq!(rate, exp_rate, "{name} rate");
        assert_eq!(ch, exp_ch, "{name} channels");
        assert!(pkts > 0, "{name} packet count");
        assert!(
            actual.iter().all(|s| s.is_finite()),
            "{name} produced non-finite samples"
        );
        // Reject an early stop: decoded duration must cover the reference
        // (480_000 frames) within codec priming/padding allowance.
        let decoded_frames = actual.len() / usize::from(ch);
        assert!(
            (471_808..=488_192).contains(&decoded_frames),
            "{name} decoded {decoded_frames} frames, expected ~480000 (missing tail or excess padding)"
        );
        let (lag, snr) = best_aligned_snr_db(&reference, &actual, usize::from(ch), max_lag);
        assert!(
            snr >= min_snr,
            "{name} SNR too low: {snr:.2} dB (min {min_snr:.2} dB, lag={lag})"
        );
    }
    Ok(())
}

fn best_aligned_snr_db(
    reference: &[f32],
    actual: &[f32],
    channels: usize,
    max_lag_frames: i32,
) -> (i32, f64) {
    let score_range = |lag: i32, max_samples: usize, step: usize| -> f64 {
        let (r_start, a_start) = if lag >= 0 {
            (0_usize, usize::try_from(lag).unwrap_or(0) * channels)
        } else {
            (usize::try_from(-lag).unwrap_or(0) * channels, 0_usize)
        };
        let len = reference
            .len()
            .saturating_sub(r_start)
            .min(actual.len().saturating_sub(a_start))
            .min(max_samples);
        if len < channels * 512 {
            return f64::NEG_INFINITY;
        }
        let mut sig = 0.0_f64;
        let mut err = 0.0_f64;
        let mut i = 0_usize;
        while i < len {
            let r = f64::from(reference[r_start + i]);
            let a = f64::from(actual[a_start + i]);
            let d = r - a;
            sig += r * r;
            err += d * d;
            i += step;
        }
        if err == 0.0 {
            120.0
        } else {
            10.0 * (sig / err).log10()
        }
    };
    let mut top: Vec<(i32, f64)> = (-max_lag_frames..=max_lag_frames)
        .map(|lag| (lag, score_range(lag, channels * 24_000, 16)))
        .collect();
    top.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut best_lag = 0_i32;
    let mut best_snr = f64::NEG_INFINITY;
    for &(lag, _) in top.iter().take(16) {
        let snr = score_range(lag, usize::MAX, 1);
        if snr > best_snr {
            best_snr = snr;
            best_lag = lag;
        }
    }
    (best_lag, best_snr)
}

fn make_wav(fmt_chunk: &[u8], data_chunk: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let total = 4
        + 8
        + fmt_chunk.len()
        + (fmt_chunk.len() & 1)
        + 8
        + data_chunk.len()
        + (data_chunk.len() & 1);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(u32::try_from(total).unwrap_or(0)).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&(u32::try_from(fmt_chunk.len()).unwrap_or(0)).to_le_bytes());
    out.extend_from_slice(fmt_chunk);
    if fmt_chunk.len() & 1 != 0 {
        out.push(0);
    }
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(u32::try_from(data_chunk.len()).unwrap_or(0)).to_le_bytes());
    out.extend_from_slice(data_chunk);
    if data_chunk.len() & 1 != 0 {
        out.push(0);
    }
    out
}

fn fmt_plain(tag: u16, ch: u16, rate: u32, bits: u16) -> Vec<u8> {
    let align = ch * (bits / 8);
    let byte_rate = rate * u32::from(align);
    let mut b = Vec::with_capacity(16);
    b.extend_from_slice(&tag.to_le_bytes());
    b.extend_from_slice(&ch.to_le_bytes());
    b.extend_from_slice(&rate.to_le_bytes());
    b.extend_from_slice(&byte_rate.to_le_bytes());
    b.extend_from_slice(&align.to_le_bytes());
    b.extend_from_slice(&bits.to_le_bytes());
    b
}

#[test]
fn wav_and_extensible_formats_roundtrip() -> TestResult {
    let samples = [0.0_f32, 0.25, -0.5, 0.75];
    let mut data = Vec::new();
    for s in samples {
        data.extend_from_slice(&s.to_le_bytes());
    }
    let wav = make_wav(&fmt_plain(3, 2, 48_000, 32), &data);
    let mut reader = open_with_extension(Cursor::new(wav), Some("wav"))?;
    let track = reader.default_audio_track().ok_or("no track")?.clone();
    assert_eq!(track.params.codec, AudioCodec::PcmF32Le);
    assert_eq!(track.params.bits_per_sample, Some(32));
    assert_eq!(track.num_frames, Some(2));
    let mut dec = make_audio_decoder(&track.params)?;
    let pkt = reader.next_packet()?.ok_or("unexpected eof")?;
    let mut buf = AudioBuffer::new();
    dec.decode_packet(&pkt.data, &mut buf)?;
    let mut out = vec![0.0_f32; 4];
    buf.copy_to_f32(&mut out);
    assert_eq!(out, samples);

    // 24-bit PCM in WAVE_FORMAT_EXTENSIBLE with 20 valid bits.
    let mut ext_fmt = fmt_plain(0xFFFE, 1, 48_000, 24);
    ext_fmt.extend_from_slice(&22_u16.to_le_bytes());
    ext_fmt.extend_from_slice(&20_u16.to_le_bytes());
    ext_fmt.extend_from_slice(&4_u32.to_le_bytes());
    ext_fmt.extend_from_slice(&[
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B,
        0x71,
    ]);
    let wav24 = make_wav(&ext_fmt, &[0x56, 0x34, 0x12]);
    let mut reader = open_with_extension(Cursor::new(wav24), Some("wav"))?;
    let track = reader.default_audio_track().ok_or("no track")?.clone();
    assert_eq!(track.params.codec, AudioCodec::PcmS24Le);
    assert_eq!(track.params.bits_per_sample, Some(20));
    let mut dec = make_audio_decoder(&track.params)?;
    let pkt = reader.next_packet()?.ok_or("unexpected eof")?;
    dec.decode_packet(&pkt.data, &mut buf)?;
    let mut out_i32 = [0_i32; 1];
    buf.copy_to_i32(&mut out_i32);
    assert_eq!(out_i32[0], 0x1234_5000);

    for (tag, bits, exp_codec, payload) in [
        (1_u16, 8_u16, AudioCodec::PcmU8, vec![128_u8, 255]),
        (6, 8, AudioCodec::PcmALaw, vec![0xD5, 0x55]),
        (7, 8, AudioCodec::PcmMuLaw, vec![0xFF, 0x7F]),
        (3, 64, AudioCodec::PcmF64Le, 0.5_f64.to_le_bytes().to_vec()),
    ] {
        let wav = make_wav(&fmt_plain(tag, 1, 48_000, bits), &payload);
        let mut r = open_with_extension(Cursor::new(wav), Some("wav"))?;
        let t = r.default_audio_track().ok_or("no track")?.clone();
        assert_eq!(t.params.codec, exp_codec);
        let mut d = make_audio_decoder(&t.params)?;
        let p = r.next_packet()?.ok_or("unexpected eof")?;
        d.decode_packet(&p.data, &mut buf)?;
        assert!(!buf.is_empty());
    }
    Ok(())
}

#[test]
fn adversarial_inputs_return_typed_errors() {
    assert!(matches!(
        open_with_extension(Cursor::new(b"RIFF\x04\x00\x00\x00WAVE".to_vec()), None).err(),
        Some(Error::InvalidData(_))
    ));
    let mut bad_wav = b"RIFF\x20\x00\x00\x00WAVEfmt ".to_vec();
    bad_wav.extend_from_slice(&(128_u32 * 1024).to_le_bytes());
    bad_wav.extend_from_slice(&[0_u8; 16]);
    assert!(matches!(
        open_with_extension(Cursor::new(bad_wav), None).err(),
        Some(Error::LimitExceeded(_))
    ));
    let bad_flac = b"fLaC\x80\x00\x00\x22"
        .iter()
        .copied()
        .chain([0_u8; 34])
        .collect::<Vec<_>>();
    assert!(matches!(
        open_with_extension(Cursor::new(bad_flac), None).err(),
        Some(Error::InvalidData(_))
    ));
    let bad_id3 = b"ID3\x03\x00\x00\xFF\x00\x00\x00".to_vec();
    assert!(matches!(
        open_with_extension(Cursor::new(bad_id3), Some("mp3")).err(),
        Some(Error::InvalidData(_))
    ));
    let bad_aiff = b"FORM\x00\x00\x00\x22AIFFCOMM\x00\x00\x00\x12\x00\x02\x00\x00\x00\x01\x00\x10\x40\x0E\xBB\x80\x00\x00\x00\x00\x00\x00".to_vec();
    assert!(matches!(
        open_with_extension(Cursor::new(bad_aiff), None).err(),
        Some(Error::InvalidData(_) | Error::Unsupported(_))
    ));
    assert!(matches!(
        open_with_extension(Cursor::new(b"not audio at all".to_vec()), None).err(),
        Some(Error::Unsupported(_))
    ));
}

#[cfg(not(feature = "aiff"))]
#[test]
fn disabled_aiff_feature_returns_unsupported() -> TestResult {
    let Some(dir) = fixture_dir() else {
        eprintln!("skipping: audio_batch fixtures not found (run `cargo xtask gen-fixtures`)");
        return Ok(());
    };
    let file = File::open(dir.join("aiff_track.aiff"))?;
    let err = open_with_extension(file, Some("aiff"))
        .err()
        .ok_or("expected AIFF to be rejected without feature 'aiff'")?;
    assert!(matches!(err, Error::Unsupported(_)), "got {err}");
    Ok(())
}

#[cfg(not(feature = "alac"))]
#[test]
fn disabled_alac_feature_returns_unsupported() -> TestResult {
    let Some(dir) = fixture_dir() else {
        eprintln!("skipping: audio_batch fixtures not found (run `cargo xtask gen-fixtures`)");
        return Ok(());
    };
    let file = File::open(dir.join("alac_track.m4a"))?;
    let reader = open_with_extension(file, Some("m4a"))?;
    let track = reader.default_audio_track().ok_or("no track")?;
    let err = make_audio_decoder(&track.params)
        .err()
        .ok_or("expected ALAC to be rejected without feature 'alac'")?;
    assert!(matches!(err, Error::Unsupported(_)), "got {err}");
    Ok(())
}

#[test]
fn mp3_encode_decode_roundtrip_is_sample_aligned() -> TestResult {
    // fc_mp3 now writes a full LAME gapless tag (stored delay excludes the
    // decoder's inherent 529). The demux decoder must skip delay+529 and
    // trim padding-529, or every roundtrip shifts 529 samples early and
    // drops the last 529 real samples (the frame count stays correct,
    // masking the slip — so assert content alignment at lag 0, not length).
    let rate = 48_000_usize;
    let frames = rate / 2;
    let mut pcm = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        #[allow(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            reason = "24000-frame synthetic PCM fits f64 cleanly and narrows to f32"
        )]
        {
            let t = i as f64 / rate as f64;
            let env = 0.2 + 0.8 * (i as f64 / frames as f64);
            let left = (2.0 * std::f64::consts::PI * 440.0 * t).sin() * 0.5 * env;
            let right = (2.0 * std::f64::consts::PI * 660.0 * t).sin() * 0.5 * env;
            pcm.push(left as f32);
            pcm.push(right as f32);
        }
    }
    let mut encoder = fc_mp3::Mp3Encoder::new(fc_mp3::Mp3EncoderConfig {
        bitrate_kbps: 192,
        vbr_quality: None,
    });
    encoder.push_pcm_f32(&pcm, 2, 48_000)?;
    encoder.finish();
    let mut bytes = Vec::new();
    loop {
        match encoder.next_packet() {
            Ok(packet) => bytes.extend_from_slice(&packet),
            Err(fc_mp3::Error::Eof | fc_mp3::Error::Again) => break,
            Err(err) => return Err(Box::new(err)),
        }
    }
    let mut reader = open_with_extension(Cursor::new(bytes), Some("mp3"))?;
    let track = reader
        .default_audio_track()
        .ok_or_else(|| "no track".to_string())?
        .clone();
    let mut dec = make_audio_decoder(&track.params)?;
    let mut buf = AudioBuffer::new();
    let mut decoded: Vec<f32> = Vec::new();
    while let Some(pkt) = reader.next_packet()? {
        dec.decode_packet(&pkt.data, &mut buf)?;
        let n = buf.samples_interleaved();
        if n > 0 {
            let start = decoded.len();
            decoded.resize(start + n, 0.0);
            buf.copy_to_f32(&mut decoded[start..]);
        }
    }
    dec.flush(&mut buf)?;
    let n = buf.samples_interleaved();
    if n > 0 {
        let start = decoded.len();
        decoded.resize(start + n, 0.0);
        buf.copy_to_f32(&mut decoded[start..]);
    }
    assert_eq!(
        decoded.len(),
        pcm.len(),
        "gapless-trimmed frame count must equal input exactly"
    );
    let mut sig = 0.0_f64;
    let mut err = 0.0_f64;
    for (want, got) in pcm.iter().zip(&decoded) {
        let r = f64::from(*want);
        let d = f64::from(*got);
        sig += r * r;
        err += (r - d) * (r - d);
    }
    let snr = 10.0 * (sig / err).log10();
    assert!(snr >= 25.0, "lag-0 roundtrip SNR {snr:.2} dB (529 slip?)");
    Ok(())
}
