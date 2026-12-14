//! Crisp, monochrome SVG icons for the COSMIC shell.
//!
//! Every icon is an embedded `&'static [u8]` so there is no filesystem or
//! runtime asset dependency. Shapes use `currentColor` exclusively; iced's
//! `svg::Style::color` tints them without any per-icon style fns.

/// Application mark: opposing dual chevrons forming the angular fastconv bolt.
pub const APP_MARK: &[u8] = b"
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none'>
  <path d='M17.53 1.41 8.63 6.47Q7.78 7.5 8.44 8.53L16.69 15l1.03-.19.47-1.03-2.63-5.9 3.38-4.97q.56-1.5-1.41-1.5Z M6.38 22.5l8.9-5.06q.85-1.03.19-2.06L7.22 8.91l-1.03.18-.47 1.04 2.62 5.9-3.37 4.97q0 1.5 1.41 1.5Z' fill='currentColor'/>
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

/// Encoding drawer toggle: sliders.
pub const SLIDERS: &[u8] = b"
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none'>
  <path d='M4 6h16M4 12h16M4 18h16' stroke='currentColor' stroke-width='1.5' stroke-linecap='round'/>
  <circle cx='9' cy='6' r='2.2' fill='currentColor'/>
  <circle cx='15' cy='12' r='2.2' fill='currentColor'/>
  <circle cx='8' cy='18' r='2.2' fill='currentColor'/>
</svg>";

/// FX drawer toggle: a wand with sparkles, deliberately distinct from the
/// Encoding sliders so the two drawer buttons never read as the same control.
pub const FX: &[u8] = b"
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none'>
  <path d='M4.5 19.5 15 9' stroke='currentColor' stroke-width='3' stroke-linecap='round'/>
  <path d='M17.5 4.5 18.5 7 21 8 18.5 9 17.5 11.5 16.5 9 14 8 16.5 7z' fill='currentColor'/>
  <path d='M7.5 3.5v3M6 5h3M19.5 15.5v2.5M18.25 16.75h2.5' stroke='currentColor' stroke-width='1.4' stroke-linecap='round'/>
</svg>";

/// Active conversion: a rotating arrow ring, replacing the queued clock so a
/// running row never looks like a waiting one.
pub const RUNNING: &[u8] = b"
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none'>
  <path d='M20 12a8 8 0 1 1-2.34-5.66' stroke='currentColor' stroke-width='1.8' stroke-linecap='round'/>
  <path d='M20.5 4v5h-5' stroke='currentColor' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'/>
</svg>";

/// Open a folder in the desktop file manager.
pub const FOLDER_OPEN: &[u8] = b"
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none'>
  <path d='M3.5 7.5a2 2 0 0 1 2-2h3.7l2 2.4h6.3a2 2 0 0 1 2 2v1.6' stroke='currentColor' stroke-width='1.6' stroke-linejoin='round'/>
  <path d='M3.2 11.3a1.4 1.4 0 0 1 1.36-1.7h15.9a1.4 1.4 0 0 1 1.36 1.73l-1.7 7.2a2 2 0 0 1-1.95 1.55H5.83a2 2 0 0 1-1.95-1.55z' stroke='currentColor' stroke-width='1.6' stroke-linejoin='round'/>
</svg>";

/// Solid rounded boomerang chevron pointing down (Stack "move later").
pub const CHEVRON_SOLID_DOWN: &[u8] = b"
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none'>
  <path d='M4.7 8.3Q6.5 6.5 8.3 8.3L12 12L15.7 8.3Q17.5 6.5 19.3 8.3Q21.1 10.1 19.3 11.9L13.9 17.3Q12 19.1 10.1 17.3L4.7 11.9Q2.9 10.1 4.7 8.3Z' fill='currentColor'/>
</svg>";

/// Solid rounded boomerang chevron pointing up: the exact vertical flip
/// (`y -> 24 - y`) of [`CHEVRON_SOLID_DOWN`], used for Stack "move earlier".
pub const CHEVRON_SOLID_UP: &[u8] = b"
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none'>
  <path d='M4.7 15.7Q6.5 17.5 8.3 15.7L12 12L15.7 15.7Q17.5 17.5 19.3 15.7Q21.1 13.9 19.3 12.1L13.9 6.7Q12 4.9 10.1 6.7L4.7 12.1Q2.9 13.9 4.7 15.7Z' fill='currentColor'/>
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
    FX,
    RUNNING,
    FOLDER_OPEN,
    CHEVRON_SOLID_DOWN,
    CHEVRON_SOLID_UP,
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
        assert!(ALL.contains(&RUNNING));
        assert_ne!(CHECK, STATUS_X);
        assert_ne!(CHECK, CLOCK);
        assert_ne!(RUNNING, CLOCK, "a running row must not reuse the clock");
        assert_ne!(RUNNING, STATUS_X);
    }

    #[test]
    fn drawer_and_folder_icons_are_registered_and_distinct() {
        assert!(ALL.contains(&SLIDERS));
        assert!(ALL.contains(&FX));
        assert!(ALL.contains(&FOLDER_OPEN));
        assert_ne!(FX, SLIDERS, "Encoding and FX need distinct drawer icons");
        assert_ne!(FX, FOLDER_OPEN);
        assert_ne!(FOLDER_OPEN, OUTPUT);
    }

    /// The `d` attribute of an icon's single path, for shape invariants.
    fn path_data(icon: &[u8]) -> &str {
        let text = core::str::from_utf8(icon).unwrap_or("");
        let Some(start) = text.find("d='") else {
            return "";
        };
        let rest = &text[start + 3..];
        let Some(end) = rest.find('\'') else {
            return "";
        };
        &rest[..end]
    }

    /// Split path data into `(command, numbers)` pairs. The chevron paths only
    /// use absolute `M`, `L`, `Q` and `Z`, so every coordinate pair is explicit.
    fn path_commands(data: &str) -> Vec<(char, Vec<f32>)> {
        fn flush(commands: &mut [(char, Vec<f32>)], number: &mut String) {
            if number.is_empty() {
                return;
            }
            if let Some((_, values)) = commands.last_mut()
                && let Ok(value) = number.parse()
            {
                values.push(value);
            }
            number.clear();
        }

        let mut commands: Vec<(char, Vec<f32>)> = Vec::new();
        let mut number = String::new();
        for character in data.chars() {
            if character.is_ascii_alphabetic() {
                flush(&mut commands, &mut number);
                commands.push((character, Vec::new()));
            } else if character.is_ascii_digit() || character == '.' || character == '-' {
                number.push(character);
            } else {
                flush(&mut commands, &mut number);
            }
        }
        flush(&mut commands, &mut number);
        commands
    }

    #[test]
    fn table_icons_are_registered_filled_and_distinct() {
        for icon in [CHEVRON_SOLID_DOWN, CHEVRON_SOLID_UP] {
            assert!(ALL.contains(&icon), "every icon must be registered in ALL");
            let text = core::str::from_utf8(icon).unwrap_or("");
            assert!(
                text.contains("fill='currentColor'"),
                "table icons are filled with currentColor"
            );
            assert!(
                !text.contains("stroke="),
                "a filled icon must not depend on a stroke"
            );
        }
        assert_ne!(CHEVRON_SOLID_DOWN, CHEVRON_SOLID_UP);
    }

    #[test]
    fn solid_up_chevron_is_the_exact_vertical_flip_of_down() {
        let down = path_commands(path_data(CHEVRON_SOLID_DOWN));
        let up = path_commands(path_data(CHEVRON_SOLID_UP));
        assert!(!down.is_empty() && !up.is_empty(), "both paths must parse");
        assert_eq!(down.len(), up.len(), "the flip keeps the command sequence");
        for ((down_command, down_values), (up_command, up_values)) in down.iter().zip(&up) {
            assert_eq!(down_command, up_command);
            assert_eq!(down_values.len(), up_values.len());
            for (index, (down_value, up_value)) in down_values.iter().zip(up_values).enumerate() {
                if index % 2 == 0 {
                    assert!(
                        (down_value - up_value).abs() < 1e-3,
                        "x stays unchanged: {down_value} vs {up_value}"
                    );
                } else {
                    assert!(
                        ((24.0 - down_value) - up_value).abs() < 1e-3,
                        "y is mirrored: {} vs {up_value}",
                        24.0 - down_value
                    );
                }
            }
        }
    }
}
