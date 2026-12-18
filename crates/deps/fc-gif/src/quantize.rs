//! Palette construction and color quantization.
//!
//! Quantization uses median cut over a 15-bit RGB histogram: bins are the
//! `(r >> 3, g >> 3, b >> 3)` cells, each represented by its center color and
//! weighted by its pixel count. Speed only scales the histogram sampling
//! stride; the exactness shortcut and nearest-color mapping always visit every
//! pixel.

use std::borrow::Cow;
use std::collections::HashMap;

use crate::Frame;

const HISTOGRAM_BINS: usize = 1 << 15;
const MAX_PALETTE_ENTRIES: usize = 256;

/// Speed at or above which the histogram samples every second pixel.
const STRIDE_TWO_SPEED: i32 = 20;
/// Speed at or above which the histogram samples every fourth pixel.
const STRIDE_FOUR_SPEED: i32 = 25;

impl Frame<'_> {
    /// Builds a frame from 8-bit grayscale + alpha pairs.
    ///
    /// `pixels` holds `(luma, alpha)` pairs: zero alpha is transparent, any
    /// other alpha is opaque. The palette is built from the sorted unique
    /// opaque grays actually present (never a fixed 0..=255 ramp, which would
    /// collide with the reserved transparent slot). When more grays are
    /// present than slots, evenly spaced grays are kept and every other gray
    /// maps to its nearest kept value. Missing input pairs read as zero bytes,
    /// excess pairs are ignored.
    #[must_use]
    pub fn from_grayscale_with_alpha(width: u16, height: u16, pixels: &[u8]) -> Frame<'static> {
        grayscale_with_alpha(width, height, pixels)
    }

    /// Quantizes packed RGB8 pixels.
    ///
    /// `speed` is clamped to `1..=30` and only scales the palette-generation
    /// sampling stride. When the image has at most 256 unique colors the
    /// palette holds exactly those colors (first-occurrence order) and the
    /// mapping is lossless; otherwise median cut picks the palette and a
    /// 15-bit bin cache resolves nearest colors. Missing input bytes read as
    /// zero, excess bytes are ignored.
    #[must_use]
    pub fn from_rgb_speed(width: u16, height: u16, pixels: &[u8], speed: i32) -> Frame<'static> {
        color_speed(width, height, pixels, speed, Layout::RGB)
    }

    /// Quantizes packed RGBA8 pixels; zero alpha becomes the transparent index.
    ///
    /// `speed` behaves as in [`Frame::from_rgb_speed`]. `pixels` is accepted as
    /// `&mut` for API compatibility and is never modified. Missing input bytes
    /// read as zero (a missing pixel is transparent), excess bytes are
    /// ignored.
    #[must_use]
    pub fn from_rgba_speed(
        width: u16,
        height: u16,
        pixels: &mut [u8],
        speed: i32,
    ) -> Frame<'static> {
        color_speed(width, height, pixels, speed, Layout::RGBA)
    }
}

fn pixel_total(width: u16, height: u16) -> usize {
    usize::from(width).saturating_mul(usize::from(height))
}

fn pixel_channel(pixels: &[u8], index: usize, channels: usize, offset: usize) -> u8 {
    let position = index.saturating_mul(channels).saturating_add(offset);
    pixels.get(position).copied().unwrap_or(0)
}

fn color_at(pixels: &[u8], index: usize, channels: usize) -> [u8; 3] {
    [
        pixel_channel(pixels, index, channels, 0),
        pixel_channel(pixels, index, channels, 1),
        pixel_channel(pixels, index, channels, 2),
    ]
}

fn alpha_at(pixels: &[u8], index: usize, channels: usize) -> u8 {
    if channels < 4 {
        255
    } else {
        pixel_channel(pixels, index, channels, 3)
    }
}

/// Byte layout of the true-color input.
#[derive(Clone, Copy)]
struct Layout {
    channels: usize,
    has_alpha: bool,
}

impl Layout {
    const RGB: Self = Self {
        channels: 3,
        has_alpha: false,
    };
    const RGBA: Self = Self {
        channels: 4,
        has_alpha: true,
    };

    fn alpha_zero(self, pixels: &[u8], index: usize) -> bool {
        self.has_alpha && alpha_at(pixels, index, self.channels) == 0
    }

    fn color(self, pixels: &[u8], index: usize) -> [u8; 3] {
        color_at(pixels, index, self.channels)
    }
}

fn color_speed(
    width: u16,
    height: u16,
    pixels: &[u8],
    speed: i32,
    layout: Layout,
) -> Frame<'static> {
    let speed = speed.clamp(1, 30);
    let total = pixel_total(width, height);
    let mut scan = ExactScan::new();
    for index in 0..total {
        if layout.alpha_zero(pixels, index) {
            scan.transparent = true;
        } else {
            scan.push(layout.color(pixels, index));
        }
    }
    if scan.is_exact() {
        build_exact(width, height, pixels, layout, &scan, total)
    } else {
        build_quantized(
            width,
            height,
            pixels,
            layout,
            speed,
            scan.transparent,
            total,
        )
    }
}

fn build_exact(
    width: u16,
    height: u16,
    pixels: &[u8],
    layout: Layout,
    scan: &ExactScan,
    total: usize,
) -> Frame<'static> {
    let offset = usize::from(scan.transparent);
    let mut palette =
        Vec::with_capacity(offset.saturating_add(scan.colors.len()).saturating_mul(3));
    if scan.transparent {
        palette.extend_from_slice(&[0, 0, 0]);
    }
    for color in &scan.colors {
        palette.extend_from_slice(color);
    }
    let mut buffer = Vec::with_capacity(total);
    for index in 0..total {
        if layout.alpha_zero(pixels, index) {
            buffer.push(0);
            continue;
        }
        let entry = scan
            .lookup
            .get(&layout.color(pixels, index))
            .copied()
            .unwrap_or(0);
        buffer.push(u8::try_from(offset.saturating_add(usize::from(entry))).unwrap_or(u8::MAX));
    }
    Frame {
        width,
        height,
        buffer: Cow::Owned(buffer),
        palette: Some(palette),
        transparent: scan.transparent.then_some(0),
        ..Frame::default()
    }
}

fn build_quantized(
    width: u16,
    height: u16,
    pixels: &[u8],
    layout: Layout,
    speed: i32,
    transparent: bool,
    total: usize,
) -> Frame<'static> {
    let stride = sample_stride(speed);
    let mut histogram = vec![0_u32; HISTOGRAM_BINS];
    for index in (0..total).step_by(stride) {
        if layout.alpha_zero(pixels, index) {
            continue;
        }
        let bin = bin_index(layout.color(pixels, index));
        histogram[bin] = histogram[bin].saturating_add(1);
    }
    let offset = usize::from(transparent);
    let target = MAX_PALETTE_ENTRIES.saturating_sub(offset);
    let mut colors = median_cut(&histogram, target);
    if colors.is_empty() {
        // The sampling stride can miss every opaque pixel on sparse images.
        // Recover one real color so opaque pixels never map to the transparent
        // slot (or to an index the encoder rejects for an empty palette).
        if let Some(color) = (0..total)
            .find(|&index| !layout.alpha_zero(pixels, index))
            .map(|index| layout.color(pixels, index))
        {
            colors.push(color);
        }
    }
    let mut palette = Vec::with_capacity(offset.saturating_add(colors.len()).saturating_mul(3));
    if transparent {
        palette.extend_from_slice(&[0, 0, 0]);
    }
    for color in &colors {
        palette.extend_from_slice(color);
    }
    let mut cache = vec![u16::MAX; HISTOGRAM_BINS];
    let mut buffer = Vec::with_capacity(total);
    for index in 0..total {
        if layout.alpha_zero(pixels, index) {
            buffer.push(0);
            continue;
        }
        let color = layout.color(pixels, index);
        let bin = bin_index(color);
        let entry = if cache[bin] == u16::MAX {
            let nearest = nearest_palette_entry(&palette, offset, color);
            cache[bin] = nearest;
            nearest
        } else {
            cache[bin]
        };
        buffer.push(u8::try_from(entry).unwrap_or(u8::MAX));
    }
    Frame {
        width,
        height,
        buffer: Cow::Owned(buffer),
        palette: Some(palette),
        transparent: transparent.then_some(0),
        ..Frame::default()
    }
}

fn grayscale_with_alpha(width: u16, height: u16, pixels: &[u8]) -> Frame<'static> {
    let total = pixel_total(width, height);
    let mut counts = [0_u32; 256];
    let mut transparent = false;
    for index in 0..total {
        let luma = pixel_channel(pixels, index, 2, 0);
        if pixel_channel(pixels, index, 2, 1) == 0 {
            transparent = true;
        } else {
            counts[usize::from(luma)] = counts[usize::from(luma)].saturating_add(1);
        }
    }
    let offset = usize::from(transparent);
    let unique: Vec<u8> = (0..=255_u8)
        .filter(|value| counts[usize::from(*value)] > 0)
        .collect();
    let available = MAX_PALETTE_ENTRIES.saturating_sub(offset);
    let kept: Vec<u8> = if unique.len() <= available {
        unique
    } else {
        (0..available)
            .map(|slot| unique[slot.saturating_mul(unique.len()) / available])
            .collect()
    };
    let mut mapping = [0_u8; 256];
    for value in 0..=255_u8 {
        let nearest = nearest_gray(&kept, value);
        mapping[usize::from(value)] =
            u8::try_from(offset.saturating_add(nearest)).unwrap_or(u8::MAX);
    }
    let mut palette = Vec::with_capacity(offset.saturating_add(kept.len()).saturating_mul(3));
    if transparent {
        palette.extend_from_slice(&[0, 0, 0]);
    }
    for value in &kept {
        palette.extend_from_slice(&[*value, *value, *value]);
    }
    let mut buffer = Vec::with_capacity(total);
    for index in 0..total {
        let luma = pixel_channel(pixels, index, 2, 0);
        if pixel_channel(pixels, index, 2, 1) == 0 {
            buffer.push(0);
        } else {
            buffer.push(mapping[usize::from(luma)]);
        }
    }
    Frame {
        width,
        height,
        buffer: Cow::Owned(buffer),
        palette: Some(palette),
        transparent: transparent.then_some(0),
        ..Frame::default()
    }
}

fn nearest_gray(kept: &[u8], value: u8) -> usize {
    let mut best = 0;
    let mut best_distance = u16::MAX;
    for (index, &candidate) in kept.iter().enumerate() {
        let distance = u16::from(candidate.abs_diff(value));
        if distance < best_distance {
            best_distance = distance;
            best = index;
        }
    }
    best
}

fn sample_stride(speed: i32) -> usize {
    if speed >= STRIDE_FOUR_SPEED {
        4
    } else if speed >= STRIDE_TWO_SPEED {
        2
    } else {
        1
    }
}

fn bin_index(color: [u8; 3]) -> usize {
    let red = usize::from(color[0] >> 3);
    let green = usize::from(color[1] >> 3);
    let blue = usize::from(color[2] >> 3);
    (red << 10) | (green << 5) | blue
}

fn nearest_palette_entry(palette: &[u8], offset: usize, color: [u8; 3]) -> u16 {
    let entries = palette.len() / 3;
    let mut best = offset;
    let mut best_distance = u32::MAX;
    for entry in offset..entries {
        let start = entry.saturating_mul(3);
        let Some(rgb) = palette.get(start..start.saturating_add(3)) else {
            continue;
        };
        let red = i32::from(rgb[0]) - i32::from(color[0]);
        let green = i32::from(rgb[1]) - i32::from(color[1]);
        let blue = i32::from(rgb[2]) - i32::from(color[2]);
        let distance = u32::try_from(red * red + green * green + blue * blue).unwrap_or(u32::MAX);
        if distance < best_distance {
            best_distance = distance;
            best = entry;
        }
    }
    u16::try_from(best).unwrap_or(0)
}

/// Exact-color collector: keeps first-occurrence colors until the palette
/// could no longer be lossless, then only tracks the overflow flag.
struct ExactScan {
    colors: Vec<[u8; 3]>,
    lookup: HashMap<[u8; 3], u16>,
    overflow: bool,
    transparent: bool,
}

impl ExactScan {
    fn new() -> Self {
        Self {
            colors: Vec::new(),
            lookup: HashMap::new(),
            overflow: false,
            transparent: false,
        }
    }

    fn push(&mut self, color: [u8; 3]) {
        if self.overflow || self.lookup.contains_key(&color) {
            return;
        }
        if self.colors.len() >= MAX_PALETTE_ENTRIES {
            self.overflow = true;
            return;
        }
        let index = u16::try_from(self.colors.len()).unwrap_or(u16::MAX);
        self.colors.push(color);
        self.lookup.insert(color, index);
    }

    fn is_exact(&self) -> bool {
        !self.overflow
            && self
                .colors
                .len()
                .saturating_add(usize::from(self.transparent))
                <= MAX_PALETTE_ENTRIES
    }
}

#[derive(Clone, Copy)]
struct Bin {
    color: [u8; 3],
    count: u32,
}

#[derive(Clone, Copy)]
struct ColorBox {
    start: usize,
    end: usize,
}

fn median_cut(histogram: &[u32], target: usize) -> Vec<[u8; 3]> {
    if target == 0 {
        return Vec::new();
    }
    let mut bins = Vec::new();
    for (key, &count) in histogram.iter().enumerate() {
        if count == 0 {
            continue;
        }
        let red = u8::try_from((((key >> 10) & 0x1F) << 3) | 0x04).unwrap_or(0);
        let green = u8::try_from((((key >> 5) & 0x1F) << 3) | 0x04).unwrap_or(0);
        let blue = u8::try_from(((key & 0x1F) << 3) | 0x04).unwrap_or(0);
        bins.push(Bin {
            color: [red, green, blue],
            count,
        });
    }
    if bins.is_empty() {
        return Vec::new();
    }
    let mut boxes = vec![ColorBox {
        start: 0,
        end: bins.len(),
    }];
    while boxes.len() < target {
        let Some(split_box) = select_box(&bins, &boxes) else {
            break;
        };
        let ColorBox { start, end } = boxes[split_box];
        let channel = widest_channel(&bins[start..end]);
        bins[start..end].sort_unstable_by(|a, b| {
            a.color[channel]
                .cmp(&b.color[channel])
                .then_with(|| a.color.cmp(&b.color))
        });
        let split = start.saturating_add(split_point(&bins[start..end]));
        boxes[split_box] = ColorBox { start, end: split };
        boxes.push(ColorBox { start: split, end });
    }
    boxes
        .iter()
        .map(|range| average_color(&bins[range.start..range.end]))
        .collect()
}

/// Picks the splittable box holding the most pixels; the first box wins ties.
fn select_box(bins: &[Bin], boxes: &[ColorBox]) -> Option<usize> {
    let mut best: Option<(usize, u64)> = None;
    for (index, range) in boxes.iter().enumerate() {
        if range.end.saturating_sub(range.start) <= 1 {
            continue;
        }
        let count: u64 = bins[range.start..range.end]
            .iter()
            .map(|bin| u64::from(bin.count))
            .sum();
        match best {
            Some((_, best_count)) if best_count >= count => {}
            _ => best = Some((index, count)),
        }
    }
    best.map(|(index, _)| index)
}

fn widest_channel(bins: &[Bin]) -> usize {
    let mut min = [u8::MAX; 3];
    let mut max = [0_u8; 3];
    for bin in bins {
        for (channel, value) in bin.color.iter().enumerate() {
            min[channel] = min[channel].min(*value);
            max[channel] = max[channel].max(*value);
        }
    }
    let mut best = 0;
    let mut best_range = 0;
    for (channel, (minimum, maximum)) in min.iter().zip(max.iter()).enumerate() {
        let range = maximum.saturating_sub(*minimum);
        if range > best_range {
            best_range = range;
            best = channel;
        }
    }
    best
}

/// Weighted median split point, always in `1..bins.len()`.
fn split_point(bins: &[Bin]) -> usize {
    let total: u64 = bins.iter().map(|bin| u64::from(bin.count)).sum();
    let mut running = 0_u64;
    let mut split = 1;
    for (offset, bin) in bins.iter().enumerate().take(bins.len().saturating_sub(1)) {
        running = running.saturating_add(u64::from(bin.count));
        split = offset.saturating_add(1);
        if running.saturating_mul(2) >= total {
            break;
        }
    }
    split
}

fn average_color(bins: &[Bin]) -> [u8; 3] {
    let mut sums = [0_u64; 3];
    let mut total = 0_u64;
    for bin in bins {
        let count = u64::from(bin.count);
        for (sum, value) in sums.iter_mut().zip(bin.color.iter()) {
            *sum = sum.saturating_add(u64::from(*value).saturating_mul(count));
        }
        total = total.saturating_add(count);
    }
    if total == 0 {
        return [0, 0, 0];
    }
    let mut color = [0_u8; 3];
    for (channel, sum) in sums.iter().enumerate() {
        let value = sum.saturating_add(total / 2) / total;
        color[channel] = u8::try_from(value.min(255)).unwrap_or(255);
    }
    color
}
