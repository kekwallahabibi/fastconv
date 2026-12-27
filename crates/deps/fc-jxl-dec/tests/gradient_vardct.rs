//! Regression fixture: `cjxl -d 1.0` `VarDCT` gradient (320x240, two HF
//! groups). Pins two bugs found by cjxl/djxl spot parity:
//! 1. `BitReader::peek` anchoring chunk shifts at the requested bit count
//!    instead of the available count corrupted the final ANS prefix read
//!    near a section end (`AnsChecksumMismatch`).
//! 2. `VarDCT` HF groups after the first were placed at group-local block
//!    coordinates (pixel origin + LF/DC lookup), overwriting group 0 and
//!    leaving x >= 256 unwritten.
use fc_jxl_dec::api::{
    Event, JxlColorType, JxlDataFormat, JxlDecoder, JxlDecoderOptions, JxlOutputBuffer,
    JxlPixelFormat,
};
use std::error::Error;

#[test]
fn gradient_vardct_decodes_matching_libjxl() -> Result<(), Box<dyn Error>> {
    let bytes = include_bytes!("fixtures/gradient-320x240-vardct.jxl");
    let mut dec = JxlDecoder::new(JxlDecoderOptions::default());
    let mut input: &[u8] = bytes;
    let mut out = vec![0u8; 320 * 240 * 3];
    let mut buffers: Option<[JxlOutputBuffer<'_>; 1]> = None;
    loop {
        let slice: Option<&mut [JxlOutputBuffer<'_>]> = buffers.as_mut().map(|b| &mut b[..]);
        match dec.process(&mut input, slice, None) {
            Ok(Event::BasicInfo) => {
                let fmt = JxlPixelFormat {
                    color_type: JxlColorType::Rgb,
                    color_data_format: Some(JxlDataFormat::U8 { bit_depth: 8 }),
                    extra_channel_format: vec![],
                };
                dec.set_pixel_format(fmt)
                    .map_err(|e| format!("set pixel format: {e:?}"))?;
                buffers = Some([JxlOutputBuffer::new(&mut out, 240, 320 * 3)]);
            }
            Ok(Event::Complete) => break,
            Ok(_) => {}
            Err(e) => return Err(format!("decode failed: {e:?}").into()),
        }
    }

    // Sample points measured from libjxl `djxl` decoding of this fixture;
    // tolerance covers float-path rounding differences only.
    let cases: [((usize, usize), [i32; 3]); 5] = [
        ((10, 10), [7, 10, 4]),
        ((310, 10), [248, 12, 41]),
        ((160, 120), [127, 128, 63]),
        ((310, 230), [248, 245, 123]),
        ((0, 239), [23, 254, 84]),
    ];
    for ((x, y), want) in cases {
        for c in 0..3 {
            let got = i32::from(out[(y * 320 + x) * 3 + c]);
            assert!(
                (got - want[c]).abs() <= 6,
                "pixel ({x},{y}) channel {c}: got {got}, want {} (djxl)",
                want[c]
            );
        }
    }

    // Second HF group (x >= 256) carries the bright end of the x-gradient;
    // group-local DC lookup would instead repeat group 0's dark DCs there.
    let mut sum = 0_u64;
    let mut count = 0_u64;
    for y in 0..240 {
        for x in 256..320 {
            sum += u64::from(out[(y * 320 + x) * 3]);
            count += 1;
        }
    }
    let right_r_mean = sum / count.max(1);
    assert!(
        right_r_mean > 200,
        "right-group red mean {right_r_mean}, want > 200 (djxl: 229)"
    );
    Ok(())
}

/// Regression: scanning through a `BufReader<Take<File>>` must terminate.
/// `available_bytes` on take-limited readers reports the take limit at EOF
/// (seek-to-end), never 0, so exhaustion must come from zero-length reads —
/// otherwise `process` returns `NeedMoreInput` forever after the last frame.
#[test]
fn scan_via_take_reader_reaches_complete() -> Result<(), Box<dyn Error>> {
    use fc_jxl_dec::api::JxlBitstreamInput;
    use std::io::Read;
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/gradient-320x240-vardct.jxl"
    );
    let file = std::fs::File::open(path)?;
    let mut reader = std::io::BufReader::new(file.take(512 * 1024 * 1024));
    let mut opts = JxlDecoderOptions::default();
    opts.scan_frames_only = true;
    let mut dec = JxlDecoder::new(opts);
    for _ in 0..100 {
        match dec.process(&mut reader, None, None) {
            Ok(Event::Complete) => return Ok(()),
            Ok(_) => {}
            Err(e) => return Err(format!("scan failed: {e:?}").into()),
        }
        let _ = reader.available_bytes();
    }
    Err("scan did not reach Complete within 100 process calls".into())
}
