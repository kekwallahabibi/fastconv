//! Crisp, monochrome SVG icons for the COSMIC shell.
//!
//! Every icon is an embedded `&'static [u8]` so there is no filesystem or
//! runtime asset dependency. Shapes use `currentColor` exclusively; iced's
//! `svg::Style::color` tints them without any per-icon style fns.

/// Application mark: a rounded "fast conversion" chevron inside a frame.
pub const APP_MARK: &[u8] = b"
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none'>
  <rect x='2.5' y='2.5' width='19' height='19' rx='5' stroke='currentColor' stroke-width='1.6'/>
  <path d='M8 15.5 12 8l4 7.5' stroke='currentColor' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'/>
  <path d='M9.6 13h4.8' stroke='currentColor' stroke-width='1.6' stroke-linecap='round'/>
</svg>";

/// Queue / jobs rail icon: stacked list rows.
pub const QUEUE: &[u8] = b"
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none'>
  <rect x='3.5' y='4' width='17' height='3' rx='1.5' fill='currentColor'/>
  <rect x='3.5' y='10.5' width='17' height='3' rx='1.5' fill='currentColor' opacity='0.7'/>
  <rect x='3.5' y='17' width='17' height='3' rx='1.5' fill='currentColor' opacity='0.45'/>
</svg>";

/// Video rail icon: film frame with sprocket holes.
pub const VIDEO: &[u8] = b"
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none'>
  <rect x='2.5' y='4.5' width='19' height='15' rx='2.5' stroke='currentColor' stroke-width='1.6'/>
  <path d='M8 4.5v15M16 4.5v15' stroke='currentColor' stroke-width='1.4'/>
  <path d='M2.5 9.5h5.5M2.5 14.5h5.5M16 9.5h5.5M16 14.5h5.5' stroke='currentColor' stroke-width='1.2'/>
</svg>";

/// Image rail icon: framed landscape with sun.
pub const IMAGE: &[u8] = b"
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none'>
  <rect x='2.5' y='3.5' width='19' height='17' rx='2.5' stroke='currentColor' stroke-width='1.6'/>
  <circle cx='8.5' cy='9' r='2' stroke='currentColor' stroke-width='1.4'/>
  <path d='m3.5 18 5.2-5.2a1.5 1.5 0 0 1 2.1 0l3.3 3.3 1.7-1.7a1.5 1.5 0 0 1 2.1 0l2.6 2.6' stroke='currentColor' stroke-width='1.5' stroke-linecap='round' stroke-linejoin='round'/>
</svg>";

/// Audio rail icon: waveform bars.
pub const AUDIO: &[u8] = b"
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none'>
  <path d='M4 10v4M8 6.5v11M12 3.5v17M16 7v10M20 10v4' stroke='currentColor' stroke-width='1.8' stroke-linecap='round'/>
</svg>";

/// Frames workspace rail icon: a film strip releasing still frames.
pub const FRAMES: &[u8] = b"
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none'>
  <rect x='2.5' y='6.5' width='19' height='11' rx='2' stroke='currentColor' stroke-width='1.6'/>
  <path d='M7 6.5v11M12 6.5v11M17 6.5v11' stroke='currentColor' stroke-width='1.3'/>
  <rect x='3.7' y='9' width='2.6' height='2' rx='0.4' fill='currentColor'/>
  <rect x='3.7' y='13' width='2.6' height='2' rx='0.4' fill='currentColor'/>
  <rect x='8.7' y='9' width='2.6' height='2' rx='0.4' fill='currentColor'/>
  <rect x='8.7' y='13' width='2.6' height='2' rx='0.4' fill='currentColor'/>
  <rect x='13.7' y='9' width='2.6' height='2' rx='0.4' fill='currentColor'/>
  <rect x='13.7' y='13' width='2.6' height='2' rx='0.4' fill='currentColor'/>
</svg>";

/// Stack workspace rail icon: layered frames becoming one video strip.
pub const STACK: &[u8] = b"
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none'>
  <rect x='4.5' y='3.5' width='14' height='10' rx='1.6' stroke='currentColor' stroke-width='1.5'/>
  <path d='M7.5 16.5h12a1.5 1.5 0 0 0 1.5-1.5V7.5' stroke='currentColor' stroke-width='1.5' stroke-linecap='round'/>
  <path d='M7.5 20h10.5a2 2 0 0 0 2-2v-1' stroke='currentColor' stroke-width='1.5' stroke-linecap='round' opacity='0.55'/>
  <path d='m8.5 8.5 3 2-3 2z' fill='currentColor'/>
</svg>";

/// Add files action: document with a plus.
pub const ADD_FILES: &[u8] = b"
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none'>
  <path d='M13 3.5H6.5A2 2 0 0 0 4.5 5.5v13a2 2 0 0 0 2 2h11a2 2 0 0 0 2-2V10z' stroke='currentColor' stroke-width='1.6' stroke-linejoin='round'/>
  <path d='M13 3.5V10h6.5' stroke='currentColor' stroke-width='1.6' stroke-linejoin='round'/>
  <path d='M11 13.5v5M8.5 16h5' stroke='currentColor' stroke-width='1.6' stroke-linecap='round'/>
</svg>";

/// Add folder action: folder with a plus.
pub const ADD_FOLDER: &[u8] = b"
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none'>
  <path d='M3.5 7a2 2 0 0 1 2-2h4l2 2.5h7a2 2 0 0 1 2 2V18a2 2 0 0 1-2 2h-13a2 2 0 0 1-2-2z' stroke='currentColor' stroke-width='1.6' stroke-linejoin='round'/>
  <path d='M12 11v6M9 14h6' stroke='currentColor' stroke-width='1.6' stroke-linecap='round'/>
</svg>";

/// Output action: tray with a downward arrow.
pub const OUTPUT: &[u8] = b"
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none'>
  <path d='M3.5 15v3a2 2 0 0 0 2 2h13a2 2 0 0 0 2-2v-3' stroke='currentColor' stroke-width='1.6' stroke-linecap='round'/>
  <path d='M12 3.5v11m0 0 4-4m-4 4-4-4' stroke='currentColor' stroke-width='1.6' stroke-linecap='round' stroke-linejoin='round'/>
</svg>";

/// Start action: simple play triangle.
pub const PLAY: &[u8] = b"
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none'>
  <path d='M7 4.8 19 12 7 19.2z' fill='currentColor'/>
</svg>";

/// Cancel action: circle with a cross.
pub const CANCEL: &[u8] = b"
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none'>
  <circle cx='12' cy='12' r='8.5' stroke='currentColor' stroke-width='1.6'/>
  <path d='m9 9 6 6m0-6-6 6' stroke='currentColor' stroke-width='1.6' stroke-linecap='round'/>
</svg>";

/// Remove job action: trash can.
pub const REMOVE: &[u8] = b"
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none'>
  <path d='M4.5 7h15M9.5 4.5h5M6.5 7l1 12.5a1.5 1.5 0 0 0 1.5 1.4h6a1.5 1.5 0 0 0 1.5-1.4L17.5 7' stroke='currentColor' stroke-width='1.6' stroke-linecap='round' stroke-linejoin='round'/>
  <path d='M10.5 10.5v7M13.5 10.5v7' stroke='currentColor' stroke-width='1.4' stroke-linecap='round'/>
</svg>";

/// Clear queue action: broom / eraser sweep.
pub const CLEAR: &[u8] = b"
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none'>
  <path d='M4 19h16' stroke='currentColor' stroke-width='1.6' stroke-linecap='round'/>
  <path d='m5 15 8-9 4 3.5-6 7.5H7z' stroke='currentColor' stroke-width='1.6' stroke-linejoin='round'/>
  <path d='M16.5 5.5 19 8' stroke='currentColor' stroke-width='1.4' stroke-linecap='round'/>
</svg>";

/// FX drawer toggle: sliders.
pub const SLIDERS: &[u8] = b"
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none'>
  <path d='M4 6h16M4 12h16M4 18h16' stroke='currentColor' stroke-width='1.5' stroke-linecap='round'/>
  <circle cx='9' cy='6' r='2.2' fill='currentColor'/>
  <circle cx='15' cy='12' r='2.2' fill='currentColor'/>
  <circle cx='8' cy='18' r='2.2' fill='currentColor'/>
</svg>";

/// Chevron down (drawer open state).
pub const CHEVRON_DOWN: &[u8] = b"
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none'>
  <path d='m6 9 6 6 6-6' stroke='currentColor' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'/>
</svg>";

/// Chevron up (drawer closed state).
pub const CHEVRON_UP: &[u8] = b"
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none'>
  <path d='m6 15 6-6 6 6' stroke='currentColor' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'/>
</svg>";

/// CPU badge icon: chip with pins.
pub const CPU: &[u8] = b"
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none'>
  <rect x='6.5' y='6.5' width='11' height='11' rx='1.5' stroke='currentColor' stroke-width='1.6'/>
  <rect x='9.5' y='9.5' width='5' height='5' rx='0.8' fill='currentColor'/>
  <path d='M9.5 2.5v4M14.5 2.5v4M9.5 17.5v4M14.5 17.5v4M2.5 9.5h4M2.5 14.5h4M17.5 9.5h4M17.5 14.5h4' stroke='currentColor' stroke-width='1.4' stroke-linecap='round'/>
</svg>";

/// GPU badge icon: chip with a fan mark.
pub const GPU: &[u8] = b"
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none'>
  <rect x='2.5' y='5.5' width='19' height='13' rx='2' stroke='currentColor' stroke-width='1.6'/>
  <circle cx='12' cy='12' r='4' stroke='currentColor' stroke-width='1.4'/>
  <circle cx='12' cy='12' r='1.2' fill='currentColor'/>
  <path d='M6 8.5h1.5M6 15.5h1.5M16.5 8.5H18M16.5 15.5H18' stroke='currentColor' stroke-width='1.4' stroke-linecap='round'/>
</svg>";

/// Status: completed check mark.
pub const CHECK: &[u8] = b"
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none'>
  <path d='m5 12.5 4.5 4.5L19 7.5' stroke='currentColor' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'/>
</svg>";

/// Status: failed or cancelled cross.
pub const STATUS_X: &[u8] = b"
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none'>
  <path d='m7 7 10 10M17 7 7 17' stroke='currentColor' stroke-width='2' stroke-linecap='round'/>
</svg>";

/// Status: queued or running clock.
pub const CLOCK: &[u8] = b"
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none'>
  <circle cx='12' cy='12' r='8.5' stroke='currentColor' stroke-width='1.6'/>
  <path d='M12 7.5V12l3 2' stroke='currentColor' stroke-width='1.6' stroke-linecap='round' stroke-linejoin='round'/>
</svg>";

/// Every embedded icon, used by the token tests to assert all assets parse.
pub const ALL: &[&[u8]] = &[
    APP_MARK,
    QUEUE,
    VIDEO,
    IMAGE,
    AUDIO,
    FRAMES,
    STACK,
    ADD_FILES,
    ADD_FOLDER,
    OUTPUT,
    PLAY,
    CANCEL,
    REMOVE,
    CLEAR,
    SLIDERS,
    CHEVRON_DOWN,
    CHEVRON_UP,
    CPU,
    GPU,
    CHECK,
    STATUS_X,
    CLOCK,
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_icons_are_non_empty_svg_documents() {
        for icon in ALL {
            let text = core::str::from_utf8(icon).unwrap_or("");
            assert!(text.starts_with("\n<svg") || text.starts_with("<svg"));
            assert!(text.contains("xmlns='http://www.w3.org/2000/svg'"));
            assert!(text.contains("</svg>"));
            assert!(text.contains("currentColor"));
        }
    }

    #[test]
    fn status_icons_are_registered_and_distinct() {
        assert!(ALL.contains(&CHECK));
        assert!(ALL.contains(&STATUS_X));
        assert!(ALL.contains(&CLOCK));
        assert_ne!(CHECK, STATUS_X);
        assert_ne!(CHECK, CLOCK);
    }
}
