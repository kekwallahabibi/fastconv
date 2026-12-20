//! Behavioural tests for the explicit-kernel `fc-yuv` implementation:
//! formula primaries for every matrix, round-trips, odd sizes, padded
//! strides, strict buffer errors, GBR/grayscale expansion and swizzles.

use fc_yuv::{
    BufferStoreMut, YuvBiPlanarImage, YuvBiPlanarImageMut, YuvConversionMode, YuvError,
    YuvGrayImage, YuvPlanarImage, YuvPlanarImageMut, YuvRange, YuvStandardMatrix, gbr_to_rgb,
    rgb_to_bgr, rgb_to_yuv_nv12, rgb_to_yuv420, rgb_to_yuv444, rgba_to_bgra, rgba_to_yuv444,
    yuv_nv12_to_rgb, yuv400_to_rgb, yuv420_to_rgb, yuv422_to_rgb, yuv444_to_rgb,
};

const MATRICES: [YuvStandardMatrix; 5] = [
    YuvStandardMatrix::Bt601,
    YuvStandardMatrix::Bt709,
    YuvStandardMatrix::Bt2020,
    YuvStandardMatrix::Smpte240,
    YuvStandardMatrix::Fcc,
];
const RANGES: [YuvRange; 2] = [YuvRange::Full, YuvRange::Limited];

fn to444(
    rgb: [u8; 3],
    range: YuvRange,
    matrix: YuvStandardMatrix,
) -> Result<(u8, u8, u8), YuvError> {
    let mut y = [0_u8; 1];
    let mut u = [0_u8; 1];
    let mut v = [0_u8; 1];
    let mut image = YuvPlanarImageMut {
        y_plane: BufferStoreMut::Borrowed(&mut y),
        y_stride: 1,
        u_plane: BufferStoreMut::Borrowed(&mut u),
        u_stride: 1,
        v_plane: BufferStoreMut::Borrowed(&mut v),
        v_stride: 1,
        width: 1,
        height: 1,
    };
    rgb_to_yuv444(
        &mut image,
        &rgb,
        3,
        range,
        matrix,
        YuvConversionMode::Balanced,
    )?;
    Ok((y[0], u[0], v[0]))
}

fn from444(
    yuv: (u8, u8, u8),
    range: YuvRange,
    matrix: YuvStandardMatrix,
) -> Result<[u8; 3], YuvError> {
    let image = YuvPlanarImage {
        y_plane: &[yuv.0],
        y_stride: 1,
        u_plane: &[yuv.1],
        u_stride: 1,
        v_plane: &[yuv.2],
        v_stride: 1,
        width: 1,
        height: 1,
    };
    let mut rgb = [0_u8; 3];
    yuv444_to_rgb(&image, &mut rgb, 3, range, matrix)?;
    Ok(rgb)
}

fn assert_close(got: u8, want: u8, tol: u8, what: &str) {
    assert!(
        got.abs_diff(want) <= tol,
        "{what}: got {got}, want {want} (tol {tol})"
    );
}

#[test]
fn bt601_primaries_match_formula() -> Result<(), YuvError> {
    // Full-range BT.601 from the Kr/Kb formulas (red U/V = 85/255 clamped).
    let full = [
        ([255_u8, 0, 0], [76_u8, 85, 255]),
        ([0, 255, 0], [150, 44, 21]),
        ([0, 0, 255], [29, 255, 107]),
        ([255, 255, 255], [255, 128, 128]),
        ([0, 0, 0], [0, 128, 128]),
    ];
    for (rgb, want) in full {
        let got = to444(rgb, YuvRange::Full, YuvStandardMatrix::Bt601)?;
        assert_close(got.0, want[0], 1, "full luma");
        assert_close(got.1, want[1], 1, "full U");
        assert_close(got.2, want[2], 1, "full V");
    }
    // Limited red is the pipeline scalar oracle's (82, 90, 240) within one
    // step (the >>16 ideal rounds luma to 81).
    let red = to444([255, 0, 0], YuvRange::Limited, YuvStandardMatrix::Bt601)?;
    assert_close(red.0, 82, 1, "limited red luma");
    assert_close(red.1, 90, 1, "limited red U");
    assert_close(red.2, 240, 1, "limited red V");
    Ok(())
}

#[test]
fn every_matrix_and_range_roundtrips_sampled_colours() -> Result<(), YuvError> {
    let colours: [[u8; 3]; 10] = [
        [255, 0, 0],
        [0, 255, 0],
        [0, 0, 255],
        [255, 255, 255],
        [0, 0, 0],
        [16, 32, 48],
        [180, 96, 40],
        [10, 200, 90],
        [90, 10, 200],
        [37, 141, 219],
    ];
    for matrix in MATRICES {
        for range in RANGES {
            for colour in colours {
                let yuv = to444(colour, range, matrix)?;
                let back = from444(yuv, range, matrix)?;
                for channel in 0..3 {
                    assert!(
                        back[channel].abs_diff(colour[channel]) <= 2,
                        "{matrix:?}/{range:?} {colour:?} -> {yuv:?} -> {back:?}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
#[allow(
    clippy::similar_names,
    reason = "the u/v plane variables of each format pair share a suffix"
)]
fn odd_size_420_replicates_edges() -> Result<(), YuvError> {
    let rgb: Vec<u8> = (0_u8..27).collect();
    let mut y420 = vec![0_u8; 9];
    let mut u420 = vec![0_u8; 4];
    let mut v420 = vec![0_u8; 4];
    let mut image420 = YuvPlanarImageMut {
        y_plane: BufferStoreMut::Borrowed(&mut y420),
        y_stride: 3,
        u_plane: BufferStoreMut::Borrowed(&mut u420),
        u_stride: 2,
        v_plane: BufferStoreMut::Borrowed(&mut v420),
        v_stride: 2,
        width: 3,
        height: 3,
    };
    rgb_to_yuv420(
        &mut image420,
        &rgb,
        9,
        YuvRange::Full,
        YuvStandardMatrix::Bt709,
        YuvConversionMode::Balanced,
    )?;

    let mut y444 = vec![0_u8; 9];
    let mut u444 = vec![0_u8; 9];
    let mut v444 = vec![0_u8; 9];
    let mut image444 = YuvPlanarImageMut {
        y_plane: BufferStoreMut::Borrowed(&mut y444),
        y_stride: 3,
        u_plane: BufferStoreMut::Borrowed(&mut u444),
        u_stride: 3,
        v_plane: BufferStoreMut::Borrowed(&mut v444),
        v_stride: 3,
        width: 3,
        height: 3,
    };
    rgb_to_yuv444(
        &mut image444,
        &rgb,
        9,
        YuvRange::Full,
        YuvStandardMatrix::Bt709,
        YuvConversionMode::Balanced,
    )?;

    assert_eq!(y420, y444, "4:2:0 luma must match 4:4:4 luma");
    // Bottom-right chroma sample covers only pixel (2, 2), edge-replicated.
    assert_eq!(u420[3], u444[8]);
    assert_eq!(v420[3], v444[8]);
    Ok(())
}

#[test]
fn padded_strides_are_honoured_and_padding_untouched() -> Result<(), YuvError> {
    let width = 4_usize;
    let height = 2_usize;
    let src_stride = width * 3 + 2;
    let mut src = vec![0xEE_u8; src_stride * height];
    for row in 0..height {
        for x in 0..width {
            let base = row * src_stride + x * 3;
            src[base] = u8::try_from(row * 37 + x * 11).unwrap_or(0);
            src[base + 1] = u8::try_from(row * 17 + x * 29).unwrap_or(0);
            src[base + 2] = u8::try_from(row * 7 + x * 41).unwrap_or(0);
        }
    }
    let y_stride = width + 3;
    let c_stride = width / 2 + 1;
    let mut y = vec![0xEE_u8; y_stride * height];
    let mut u = vec![0xEE_u8; c_stride * height / 2];
    let mut v = vec![0xEE_u8; c_stride * height / 2];
    let mut image = YuvPlanarImageMut {
        y_plane: BufferStoreMut::Borrowed(&mut y),
        y_stride: u32::try_from(y_stride).unwrap_or(0),
        u_plane: BufferStoreMut::Borrowed(&mut u),
        u_stride: u32::try_from(c_stride).unwrap_or(0),
        v_plane: BufferStoreMut::Borrowed(&mut v),
        v_stride: u32::try_from(c_stride).unwrap_or(0),
        width: 4,
        height: 2,
    };
    rgb_to_yuv420(
        &mut image,
        &src,
        u32::try_from(src_stride).unwrap_or(0),
        YuvRange::Limited,
        YuvStandardMatrix::Bt601,
        YuvConversionMode::Balanced,
    )?;
    for row in 0..height {
        let pad = &y[row * y_stride + width..(row + 1) * y_stride];
        assert!(pad.iter().all(|&b| b == 0xEE), "luma padding rewritten");
    }
    assert_ne!(y[0], 0xEE, "luma data must be written");

    // Inverse with a padded destination stride: padding stays untouched.
    let view = YuvPlanarImage {
        y_plane: &y,
        y_stride: u32::try_from(y_stride).unwrap_or(0),
        u_plane: &u,
        u_stride: u32::try_from(c_stride).unwrap_or(0),
        v_plane: &v,
        v_stride: u32::try_from(c_stride).unwrap_or(0),
        width: 4,
        height: 2,
    };
    let dst_stride = width * 3 + 5;
    let mut dst = vec![0xEE_u8; dst_stride * height];
    yuv420_to_rgb(
        &view,
        &mut dst,
        u32::try_from(dst_stride).unwrap_or(0),
        YuvRange::Limited,
        YuvStandardMatrix::Bt601,
    )?;
    for row in 0..height {
        let pad = &dst[row * dst_stride + width * 3..(row + 1) * dst_stride];
        assert!(pad.iter().all(|&b| b == 0xEE), "rgb padding rewritten");
    }
    Ok(())
}

#[test]
fn short_buffers_and_bad_strides_are_errors() {
    let rgb = [255_u8, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255];
    // Zero dimension.
    let mut y = [0_u8; 4];
    let mut u = [0_u8; 1];
    let mut v = [0_u8; 1];
    let mut image = YuvPlanarImageMut {
        y_plane: BufferStoreMut::Borrowed(&mut y),
        y_stride: 2,
        u_plane: BufferStoreMut::Borrowed(&mut u),
        u_stride: 1,
        v_plane: BufferStoreMut::Borrowed(&mut v),
        v_stride: 1,
        width: 0,
        height: 2,
    };
    let zero = rgb_to_yuv420(
        &mut image,
        &rgb,
        6,
        YuvRange::Full,
        YuvStandardMatrix::Bt601,
        YuvConversionMode::Balanced,
    );
    assert!(matches!(zero, Err(YuvError::ZeroDimension)));

    // Stride smaller than the row.
    let mut image = YuvPlanarImageMut {
        y_plane: BufferStoreMut::Borrowed(&mut y),
        y_stride: 1,
        u_plane: BufferStoreMut::Borrowed(&mut u),
        u_stride: 1,
        v_plane: BufferStoreMut::Borrowed(&mut v),
        v_stride: 1,
        width: 2,
        height: 2,
    };
    let stride = rgb_to_yuv420(
        &mut image,
        &rgb,
        6,
        YuvRange::Full,
        YuvStandardMatrix::Bt601,
        YuvConversionMode::Balanced,
    );
    assert_eq!(
        stride,
        Err(YuvError::InvalidStride {
            plane: "luma plane",
            stride: 1,
            required: 2,
        })
    );

    // Short source.
    let mut image = YuvPlanarImageMut {
        y_plane: BufferStoreMut::Borrowed(&mut y),
        y_stride: 2,
        u_plane: BufferStoreMut::Borrowed(&mut u),
        u_stride: 1,
        v_plane: BufferStoreMut::Borrowed(&mut v),
        v_stride: 1,
        width: 2,
        height: 2,
    };
    let short_src = rgb_to_yuv420(
        &mut image,
        &rgb[..5],
        6,
        YuvRange::Full,
        YuvStandardMatrix::Bt601,
        YuvConversionMode::Balanced,
    );
    assert!(matches!(short_src, Err(YuvError::BufferTooShort { .. })));

    // Short UV plane for NV12.
    let mut yy = [0_u8; 4];
    let mut uv = [0_u8; 1];
    let mut nv12 = YuvBiPlanarImageMut {
        y_plane: BufferStoreMut::Borrowed(&mut yy),
        y_stride: 2,
        uv_plane: BufferStoreMut::Borrowed(&mut uv),
        uv_stride: 2,
        width: 2,
        height: 2,
    };
    let short_uv = rgb_to_yuv_nv12(
        &mut nv12,
        &rgb,
        6,
        YuvRange::Full,
        YuvStandardMatrix::Bt601,
        YuvConversionMode::Balanced,
    );
    assert!(matches!(short_uv, Err(YuvError::BufferTooShort { .. })));

    // Short destination for the inverse.
    let view = YuvPlanarImage {
        y_plane: &yy,
        y_stride: 2,
        u_plane: &[128],
        u_stride: 1,
        v_plane: &[128],
        v_stride: 1,
        width: 2,
        height: 2,
    };
    let mut dst = [0_u8; 3];
    let short_dst = yuv420_to_rgb(&view, &mut dst, 6, YuvRange::Full, YuvStandardMatrix::Bt601);
    assert!(matches!(short_dst, Err(YuvError::BufferTooShort { .. })));
}

#[test]
fn nv12_interleaves_and_roundtrips() -> Result<(), YuvError> {
    let rgb = [255_u8, 0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 0];
    let mut y = [0_u8; 4];
    let mut uv = [0_u8; 2];
    let mut image = YuvBiPlanarImageMut {
        y_plane: BufferStoreMut::Borrowed(&mut y),
        y_stride: 2,
        uv_plane: BufferStoreMut::Borrowed(&mut uv),
        uv_stride: 2,
        width: 2,
        height: 2,
    };
    rgb_to_yuv_nv12(
        &mut image,
        &rgb,
        6,
        YuvRange::Full,
        YuvStandardMatrix::Bt601,
        YuvConversionMode::Balanced,
    )?;
    let single = to444([255, 0, 0], YuvRange::Full, YuvStandardMatrix::Bt601)?;
    assert_eq!(uv, [single.1, single.2], "NV12 must interleave U then V");

    let view = YuvBiPlanarImage {
        y_plane: &y,
        y_stride: 2,
        uv_plane: &uv,
        uv_stride: 2,
        width: 2,
        height: 2,
    };
    let mut back = [0_u8; 12];
    yuv_nv12_to_rgb(
        &view,
        &mut back,
        6,
        YuvRange::Full,
        YuvStandardMatrix::Bt601,
        YuvConversionMode::Balanced,
    )?;
    for pixel in back.as_chunks::<3>().0 {
        assert_close(pixel[0], 255, 2, "nv12 roundtrip red");
        assert_close(pixel[1], 0, 2, "nv12 roundtrip green");
        assert_close(pixel[2], 0, 2, "nv12 roundtrip blue");
    }
    Ok(())
}

#[test]
fn yuv422_inverse_nearest_chroma() -> Result<(), YuvError> {
    // Build a 2x1 4:2:2 image from the 4:4:4 conversion of one
    // colour; nearest chroma must reproduce it within tolerance.
    let yuv = to444([200, 150, 20], YuvRange::Full, YuvStandardMatrix::Bt601)?;
    let planar = YuvPlanarImage {
        y_plane: &[yuv.0, yuv.0],
        y_stride: 2,
        u_plane: &[yuv.1],
        u_stride: 1,
        v_plane: &[yuv.2],
        v_stride: 1,
        width: 2,
        height: 1,
    };
    let mut rgb = [0_u8; 6];
    yuv422_to_rgb(
        &planar,
        &mut rgb,
        6,
        YuvRange::Full,
        YuvStandardMatrix::Bt601,
    )?;
    for pixel in rgb.as_chunks::<3>().0 {
        assert_close(pixel[0], 200, 2, "422 red");
        assert_close(pixel[1], 150, 2, "422 green");
        assert_close(pixel[2], 20, 2, "422 blue");
    }
    Ok(())
}

#[test]
fn grayscale_and_gbr_expand_by_range_only() -> Result<(), YuvError> {
    let gray = YuvGrayImage {
        y_plane: &[16, 235, 128],
        y_stride: 3,
        width: 3,
        height: 1,
    };
    let mut rgb = [0_u8; 9];
    yuv400_to_rgb(
        &gray,
        &mut rgb,
        9,
        YuvRange::Limited,
        YuvStandardMatrix::Bt709,
    )?;
    assert_eq!(rgb, [0, 0, 0, 255, 255, 255, 130, 130, 130]);

    let gray_full = YuvGrayImage {
        y_plane: &[200],
        y_stride: 1,
        width: 1,
        height: 1,
    };
    let mut rgba = [0_u8; 4];
    fc_yuv::yuv400_to_rgba(
        &gray_full,
        &mut rgba,
        4,
        YuvRange::Full,
        YuvStandardMatrix::Bt601,
    )?;
    assert_eq!(rgba, [200, 200, 200, 255]);

    // Planes are G, B, R: full range must pass them through reordered.
    let gbr = YuvPlanarImage {
        y_plane: &[10, 40],
        y_stride: 2,
        u_plane: &[20, 50],
        u_stride: 2,
        v_plane: &[30, 60],
        v_stride: 2,
        width: 2,
        height: 1,
    };
    let mut out = [0_u8; 6];
    gbr_to_rgb(&gbr, &mut out, 6, YuvRange::Full)?;
    assert_eq!(out, [30, 10, 20, 60, 40, 50]);
    Ok(())
}

#[test]
fn swizzles_swap_channels_and_keep_alpha() -> Result<(), YuvError> {
    let src = [1_u8, 2, 3, 4, 5, 6];
    let mut dst = [0_u8; 6];
    rgb_to_bgr(&src, 6, &mut dst, 6, 2, 1)?;
    assert_eq!(dst, [3, 2, 1, 6, 5, 4]);

    let src4 = [1_u8, 2, 3, 9, 4, 5, 6, 8];
    let mut dst4 = [0_u8; 8];
    rgba_to_bgra(&src4, 8, &mut dst4, 8, 2, 1)?;
    assert_eq!(dst4, [3, 2, 1, 9, 6, 5, 4, 8]);

    let short = rgb_to_bgr(&src, 6, &mut dst[..2], 6, 2, 1);
    assert!(matches!(short, Err(YuvError::BufferTooShort { .. })));
    Ok(())
}

#[test]
fn rgba_alpha_is_ignored_forward() -> Result<(), YuvError> {
    let mut yr = [0_u8; 1];
    let mut ur = [0_u8; 1];
    let mut vr = [0_u8; 1];
    let mut image_rgb = YuvPlanarImageMut {
        y_plane: BufferStoreMut::Borrowed(&mut yr),
        y_stride: 1,
        u_plane: BufferStoreMut::Borrowed(&mut ur),
        u_stride: 1,
        v_plane: BufferStoreMut::Borrowed(&mut vr),
        v_stride: 1,
        width: 1,
        height: 1,
    };
    rgb_to_yuv444(
        &mut image_rgb,
        &[10, 20, 30],
        3,
        YuvRange::Full,
        YuvStandardMatrix::Bt2020,
        YuvConversionMode::Balanced,
    )?;

    let mut ya = [0_u8; 1];
    let mut ua = [0_u8; 1];
    let mut va = [0_u8; 1];
    let mut image_rgba = YuvPlanarImageMut {
        y_plane: BufferStoreMut::Borrowed(&mut ya),
        y_stride: 1,
        u_plane: BufferStoreMut::Borrowed(&mut ua),
        u_stride: 1,
        v_plane: BufferStoreMut::Borrowed(&mut va),
        v_stride: 1,
        width: 1,
        height: 1,
    };
    rgba_to_yuv444(
        &mut image_rgba,
        &[10, 20, 30, 0],
        4,
        YuvRange::Full,
        YuvStandardMatrix::Bt2020,
        YuvConversionMode::Balanced,
    )?;
    assert_eq!((yr, ur, vr), (ya, ua, va));
    Ok(())
}
