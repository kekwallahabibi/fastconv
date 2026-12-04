//! COSMIC design tokens and exact iced 0.14 style closures.
//!
//! Monochrome charcoal/gray/white plus a single light cyan-blue accent.
//! No gradients, no oversized radii, no neon.

use iced::widget::{button, container, pick_list, progress_bar, rule, scrollable, svg, text_input};
use iced::{Background, Border, Color, Shadow, Theme};

/// Outer window/panel radius (within the 8..=12 COSMIC band).
pub const WINDOW_RADIUS: f32 = 10.0;
pub const PANEL_RADIUS: f32 = 10.0;
pub const SURFACE_RADIUS: f32 = 10.0;
/// Row, pill and control radii (within the 6..=8 band).
pub const ROW_RADIUS: f32 = 6.0;
pub const PILL_RADIUS: f32 = 7.0;
pub const CONTROL_RADIUS: f32 = 6.0;

/// Translucent charcoal window background.
pub const WINDOW_BG: Color = Color::from_rgba8(0x14, 0x14, 0x16, 0.92);
/// Subtle cyan outer frame.
pub const FRAME: Color = Color::from_rgba8(0x60, 0xcd, 0xde, 1.0);
/// Left rail panel.
pub const SIDEBAR_BG: Color = Color::from_rgba8(0x24, 0x24, 0x28, 0.94);
/// Main content surface.
pub const SURFACE_BG: Color = Color::from_rgba8(0x18, 0x18, 0x1b, 0.92);
/// Panel dividers.
pub const DIVIDER: Color = Color::from_rgba8(0x36, 0x36, 0x3c, 1.0);
/// Thin table row hairline.
pub const ROW_LINE: Color = Color::from_rgba8(0x2d, 0x2d, 0x30, 1.0);
/// Hovered table row.
pub const ROW_HOVER: Color = Color::from_rgba8(0x2e, 0x2e, 0x33, 1.0);
/// Elevated active navigation pill.
pub const NAV_ACTIVE: Color = Color::from_rgba8(0x32, 0x32, 0x37, 1.0);
/// Neutral control fill.
pub const CONTROL_BG: Color = Color::from_rgba8(0x28, 0x28, 0x2d, 1.0);
/// Light cyan-blue accent for active icons and action labels.
pub const ACCENT: Color = Color::from_rgba8(0x6e, 0xd6, 0xe4, 1.0);
/// Cyan-blue selected row fill.
pub const SELECTED: Color = Color::from_rgba8(0x62, 0xc9, 0xd8, 1.0);
/// High-contrast dark text on the selected row.
pub const SELECTED_TEXT: Color = Color::from_rgba8(0x11, 0x13, 0x15, 1.0);
/// Primary text.
pub const TEXT: Color = Color::from_rgba8(0xee, 0xee, 0xf2, 1.0);
/// Secondary text.
pub const MUTED: Color = Color::from_rgba8(0xa2, 0xa2, 0xac, 1.0);
/// Error text.
pub const ERROR: Color = Color::from_rgba8(0xe0, 0x8a, 0x8a, 1.0);
/// Dark selection fill for text inputs: selected glyphs keep the light `TEXT`
/// color, so a light fill would make them unreadable.
pub const SELECTION_FILL: Color = Color::from_rgba8(0x2f, 0x63, 0x70, 1.0);

fn border(color: Color, width: f32, radius: f32) -> Border {
    Border {
        color,
        width,
        radius: radius.into(),
    }
}

fn background(color: Color) -> Background {
    Background::Color(color)
}

fn container_style(fill: Option<Color>, text: Color, edge: Border) -> container::Style {
    container::Style {
        text_color: Some(text),
        background: fill.map(background),
        border: edge,
        shadow: Shadow::default(),
        snap: false,
    }
}

/// Translucent root window surface with a thin cyan frame.
#[must_use]
pub fn window(_theme: &Theme) -> container::Style {
    container_style(Some(WINDOW_BG), TEXT, border(FRAME, 1.5, WINDOW_RADIUS))
}

/// Window shell while a file is hovered over it: the same translucent charcoal
/// as the normal window but with a thicker, brighter cyan drop frame. This is
/// deliberately distinct from the neutral active navigation pill.
#[must_use]
pub fn window_shell_drop_hover(_theme: &Theme) -> container::Style {
    container_style(Some(WINDOW_BG), TEXT, border(FRAME, 2.0, WINDOW_RADIUS))
}

/// Left sidebar rail panel.
#[must_use]
pub fn sidebar(_theme: &Theme) -> container::Style {
    container_style(Some(SIDEBAR_BG), TEXT, border(DIVIDER, 1.0, PANEL_RADIUS))
}

/// Main content surface.
#[must_use]
pub fn surface(_theme: &Theme) -> container::Style {
    container_style(Some(SURFACE_BG), TEXT, border(DIVIDER, 1.0, SURFACE_RADIUS))
}

/// Elevated pill for the active navigation entry.
#[must_use]
pub fn active_pill(_theme: &Theme) -> container::Style {
    container_style(Some(NAV_ACTIVE), ACCENT, border(DIVIDER, 1.0, PILL_RADIUS))
}

/// Neutral small control container.
#[must_use]
pub fn control(_theme: &Theme) -> container::Style {
    container_style(Some(CONTROL_BG), TEXT, border(DIVIDER, 1.0, CONTROL_RADIUS))
}

/// Plain job row.
#[must_use]
pub fn row(_theme: &Theme) -> container::Style {
    container_style(None, TEXT, border(ROW_LINE, 0.0, ROW_RADIUS))
}

/// Hovered job row.
#[must_use]
pub fn row_hovered(_theme: &Theme) -> container::Style {
    container_style(Some(ROW_HOVER), TEXT, border(ROW_LINE, 1.0, ROW_RADIUS))
}

/// Selected job row: cyan fill with dark high-contrast text.
#[must_use]
pub fn row_selected(_theme: &Theme) -> container::Style {
    container_style(
        Some(SELECTED),
        SELECTED_TEXT,
        border(FRAME, 1.0, ROW_RADIUS),
    )
}

/// Cyan-tinted NVENC badge.
#[must_use]
pub fn badge_nvenc(_theme: &Theme) -> container::Style {
    container_style(
        Some(SELECTED),
        SELECTED_TEXT,
        border(FRAME, 1.0, CONTROL_RADIUS),
    )
}

/// Charcoal CPU badge.
#[must_use]
pub fn badge_cpu(_theme: &Theme) -> container::Style {
    container_style(
        Some(NAV_ACTIVE),
        MUTED,
        border(DIVIDER, 1.0, CONTROL_RADIUS),
    )
}

fn button_style(fill: Color, text: Color, edge: Border) -> button::Style {
    button::Style {
        background: Some(background(fill)),
        text_color: text,
        border: edge,
        shadow: Shadow::default(),
        snap: false,
    }
}

/// Primary action button (Start / Add).
#[must_use]
pub fn primary_button(_theme: &Theme, status: button::Status) -> button::Style {
    let fill = match status {
        button::Status::Hovered => Color::from_rgba8(0x7e, 0xe0, 0xec, 1.0),
        button::Status::Pressed => Color::from_rgba8(0x4a, 0xa8, 0xb6, 1.0),
        button::Status::Disabled => CONTROL_BG,
        button::Status::Active => ACCENT,
    };
    let text = if matches!(status, button::Status::Disabled) {
        MUTED
    } else {
        SELECTED_TEXT
    };
    button_style(fill, text, border(FRAME, 1.0, CONTROL_RADIUS))
}

/// Danger action button (Cancel / Clear).
#[must_use]
pub fn danger_button(_theme: &Theme, status: button::Status) -> button::Style {
    let fill = match status {
        button::Status::Hovered => Color::from_rgba8(0x3a, 0x3a, 0x40, 1.0),
        button::Status::Pressed => Color::from_rgba8(0x22, 0x22, 0x26, 1.0),
        button::Status::Disabled => CONTROL_BG,
        button::Status::Active => NAV_ACTIVE,
    };
    let text = if matches!(status, button::Status::Disabled) {
        MUTED
    } else {
        ERROR
    };
    button_style(fill, text, border(DIVIDER, 1.0, CONTROL_RADIUS))
}

/// Neutral toolbar button with cyan label.
#[must_use]
pub fn tool_button(_theme: &Theme, status: button::Status) -> button::Style {
    let fill = match status {
        button::Status::Hovered => ROW_HOVER,
        button::Status::Pressed => NAV_ACTIVE,
        button::Status::Disabled => SURFACE_BG,
        button::Status::Active => Color::TRANSPARENT,
    };
    let text = if matches!(status, button::Status::Disabled) {
        MUTED
    } else {
        ACCENT
    };
    button_style(fill, text, border(DIVIDER, 1.0, CONTROL_RADIUS))
}

/// Monochrome SVG tint helper (iced recolors `currentColor` SVGs).
pub fn icon(color: Color) -> impl Fn(&Theme, svg::Status) -> svg::Style {
    move |_theme, _status| svg::Style { color: Some(color) }
}

/// Pick list style for format/backend/quality selectors.
#[must_use]
pub fn pick_list_style(_theme: &Theme, status: pick_list::Status) -> pick_list::Style {
    let is_open = matches!(status, pick_list::Status::Opened { .. });
    pick_list::Style {
        text_color: TEXT,
        placeholder_color: MUTED,
        handle_color: ACCENT,
        background: background(if is_open { NAV_ACTIVE } else { CONTROL_BG }),
        border: border(if is_open { FRAME } else { DIVIDER }, 1.0, CONTROL_RADIUS),
    }
}

/// Text input style for FX draft fields.
#[must_use]
pub fn text_input_style(_theme: &Theme, status: text_input::Status) -> text_input::Style {
    let focused = matches!(status, text_input::Status::Focused { .. });
    text_input::Style {
        background: background(SURFACE_BG),
        border: border(if focused { FRAME } else { DIVIDER }, 1.0, CONTROL_RADIUS),
        icon: MUTED,
        placeholder: MUTED,
        value: TEXT,
        selection: SELECTION_FILL,
    }
}

/// Progress bar style: cyan bar on a charcoal track.
#[must_use]
pub fn progress_bar_style(_theme: &Theme) -> progress_bar::Style {
    progress_bar::Style {
        background: background(NAV_ACTIVE),
        bar: background(ACCENT),
        border: border(DIVIDER, 1.0, CONTROL_RADIUS),
    }
}

/// Scrollable style: dark rails with a neutral scroller.
#[must_use]
pub fn scrollable_style(_theme: &Theme, _status: scrollable::Status) -> scrollable::Style {
    let rail = scrollable::Rail {
        background: Some(background(SURFACE_BG)),
        border: border(DIVIDER, 0.0, ROW_RADIUS),
        scroller: scrollable::Scroller {
            background: background(NAV_ACTIVE),
            border: border(FRAME, 1.0, ROW_RADIUS),
        },
    };
    scrollable::Style {
        container: container_style(Some(SURFACE_BG), TEXT, border(DIVIDER, 0.0, SURFACE_RADIUS)),
        vertical_rail: rail,
        horizontal_rail: rail,
        gap: None,
        auto_scroll: scrollable::AutoScroll {
            background: background(CONTROL_BG),
            border: border(FRAME, 1.0, CONTROL_RADIUS),
            shadow: Shadow::default(),
            icon: ACCENT,
        },
    }
}

/// Thin monochrome divider rule.
#[must_use]
pub fn rule_style(_theme: &Theme) -> rule::Style {
    rule::Style {
        color: DIVIDER,
        radius: ROW_RADIUS.into(),
        fill_mode: rule::FillMode::Full,
        snap: false,
    }
}

/// Application background style override.
#[must_use]
pub fn application_style(_theme: &Theme) -> iced::theme::Style {
    iced::theme::Style {
        background_color: SURFACE_BG,
        text_color: TEXT,
    }
}

/// Relative luminance for contrast assertions.
#[cfg(test)]
fn luminance(color: Color) -> f32 {
    0.2126 * color.r + 0.7152 * color.g + 0.0722 * color.b
}

/// COSMIC palette for the application builder.
#[must_use]
pub fn palette() -> iced::theme::Palette {
    iced::theme::Palette {
        background: WINDOW_BG,
        text: TEXT,
        primary: FRAME,
        success: ACCENT,
        warning: Color::from_rgb8(0xe0, 0xc0, 0x6e),
        danger: ERROR,
    }
}

/// Inset card surface used by the FX drawer.
#[must_use]
pub fn card_surface(theme: &Theme) -> container::Style {
    control(theme)
}

/// Sidebar navigation button style (active pill vs plain).
pub fn nav_button_style(active: bool) -> impl Fn(&Theme, button::Status) -> button::Style {
    move |theme, status| {
        if active {
            button_style(NAV_ACTIVE, ACCENT, border(DIVIDER, 1.0, PILL_RADIUS))
        } else {
            tool_button(theme, status)
        }
    }
}

/// Start button style.
#[must_use]
pub fn start_button(theme: &Theme, status: button::Status) -> button::Style {
    primary_button(theme, status)
}

/// Job row style (selected / hovered / plain).
pub fn row_style(selected: bool, hovered: bool) -> impl Fn(&Theme) -> container::Style {
    move |theme| {
        if selected {
            row_selected(theme)
        } else if hovered {
            row_hovered(theme)
        } else {
            row(theme)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn surfaces_are_translucent() {
        const { assert!(WINDOW_BG.a < 1.0) };
        const { assert!(SIDEBAR_BG.a < 1.0) };
        const { assert!(SURFACE_BG.a < 1.0) };
    }

    #[test]
    fn radii_stay_in_the_cosmic_bands() {
        for radius in [WINDOW_RADIUS, PANEL_RADIUS, SURFACE_RADIUS] {
            assert!((8.0..=12.0).contains(&radius));
        }
        for radius in [ROW_RADIUS, PILL_RADIUS, CONTROL_RADIUS] {
            assert!((6.0..=8.0).contains(&radius));
        }
    }

    #[test]
    fn selected_row_has_high_contrast() {
        let delta = luminance(SELECTED) - luminance(SELECTED_TEXT);
        assert!(delta > 0.4, "contrast delta {delta} is too low");
    }

    #[test]
    fn palette_is_monochrome_plus_one_accent() {
        const { assert!(ACCENT.b > ACCENT.r + 0.2) };
        const { assert!(SELECTED.b > SELECTED.r + 0.2) };
        for neutral in [WINDOW_BG, SIDEBAR_BG, SURFACE_BG, NAV_ACTIVE, CONTROL_BG] {
            let spread = (neutral.r - neutral.b).abs();
            assert!(spread < 0.06, "neutral token is tinted: {spread}");
        }
    }

    #[test]
    fn styles_apply_the_tokens() {
        let theme = Theme::Dark;
        let window = window(&theme);
        assert_eq!(window.background, Some(background(WINDOW_BG)));
        assert_eq!(window.border.radius, WINDOW_RADIUS.into());
        let drop_hover = window_shell_drop_hover(&theme);
        assert_eq!(drop_hover.background, Some(background(WINDOW_BG)));
        assert_eq!(drop_hover.border.color, FRAME);
        assert_eq!(drop_hover.border.width, 2.0);
        assert_ne!(drop_hover.background, active_pill(&theme).background);
        let selected = row_selected(&theme);
        assert_eq!(selected.background, Some(background(SELECTED)));
        assert_eq!(selected.text_color, Some(SELECTED_TEXT));
        let primary = primary_button(&theme, button::Status::Active);
        assert_eq!(primary.text_color, SELECTED_TEXT);
        let progress = progress_bar_style(&theme);
        assert_eq!(progress.bar, background(ACCENT));
    }
}
