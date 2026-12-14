//! COSMIC design tokens and exact iced 0.14 style closures.
//!
//! Monochrome charcoal/gray/white plus a single light cyan-blue accent.
//! No gradients, no oversized radii, no neon.

use iced::widget::{
    button, container, overlay, pick_list, progress_bar, rule, scrollable, svg, text_input,
};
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
/// Light cyan-blue focus edge.
///
/// Reserved for *inside* widgets (inputs, pick lists, selected rows). The
/// window itself never draws with it: the COSMIC compositor owns the outer
/// focus outline.
pub const FRAME: Color = Color::from_rgba8(0x60, 0xcd, 0xde, 1.0);
/// Neutral drag-and-drop edge drawn only while a file hovers the window.
pub const DROP_EDGE: Color = Color::from_rgba8(0xc9, 0xc9, 0xd2, 0.55);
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
/// Subtle accent-tinted fill for a selected table row.
///
/// A full neon-cyan fill overwhelms a dark COSMIC surface; selection is a dark
/// desaturated accent wash plus a crisp accent edge instead.
pub const ROW_SELECTED: Color = Color::from_rgba8(0x24, 0x38, 0x3e, 1.0);
/// Text on a selected row: the fill stays dark, so the text stays light.
pub const ROW_SELECTED_TEXT: Color = Color::from_rgba8(0xee, 0xee, 0xf2, 1.0);
/// Crisp accent edge of a selected row and the focus cue of a focused row.
pub const ROW_FOCUS: Color = Color::from_rgba8(0x6e, 0xd6, 0xe4, 1.0);
/// Muted tint for a disabled danger icon: unmistakably off, not bright red.
pub const DISABLED_DANGER: Color = Color::from_rgba8(0x6f, 0x6f, 0x78, 1.0);
/// Elevated active navigation pill.
pub const NAV_ACTIVE: Color = Color::from_rgba8(0x32, 0x32, 0x37, 1.0);
/// Neutral control fill.
pub const CONTROL_BG: Color = Color::from_rgba8(0x28, 0x28, 0x2d, 1.0);
/// Light cyan-blue accent for active icons and action labels.
pub const ACCENT: Color = Color::from_rgba8(0x6e, 0xd6, 0xe4, 1.0);
/// Cyan-blue accent fill for badges and the primary button.
pub const SELECTED: Color = Color::from_rgba8(0x62, 0xc9, 0xd8, 1.0);
/// High-contrast dark text on an accent-filled control.
pub const SELECTED_TEXT: Color = Color::from_rgba8(0x11, 0x13, 0x15, 1.0);
/// Primary text.
pub const TEXT: Color = Color::from_rgba8(0xee, 0xee, 0xf2, 1.0);
/// Secondary text.
pub const MUTED: Color = Color::from_rgba8(0xa2, 0xa2, 0xac, 1.0);
/// Error text.
pub const ERROR: Color = Color::from_rgba8(0xe0, 0x8a, 0x8a, 1.0);
/// Warning foreground for extraction and lossy-side-effect notices.
pub const WARNING: Color = Color::from_rgba8(0xe0, 0xc0, 0x6e, 1.0);
/// Success foreground (completed status rows and icons).
pub const SUCCESS: Color = Color::from_rgba8(0x8b, 0xc9, 0x96, 1.0);
/// Dark selection fill for text inputs: selected glyphs keep the light `TEXT`
/// color, so a light fill would make them unreadable.
pub const SELECTION_FILL: Color = Color::from_rgba8(0x2f, 0x63, 0x70, 1.0);

/// Dark translucent scrollbar track.
pub const SCROLL_TRACK: Color = Color::from_rgba8(0x1e, 0x20, 0x24, 0.85);
/// Scrollbar thumb at rest.
pub const SCROLL_THUMB: Color = Color::from_rgba8(0x66, 0x6b, 0x73, 1.0);
/// Scrollbar thumb while hovered.
pub const SCROLL_THUMB_HOVER: Color = Color::from_rgba8(0x7d, 0x83, 0x8d, 1.0);
/// Scrollbar thumb while dragged.
pub const SCROLL_THUMB_DRAG: Color = Color::from_rgba8(0x96, 0x9d, 0xa8, 1.0);
/// Full pill for track and thumb; iced clamps the radius to half the size.
pub const SCROLL_PILL_RADIUS: f32 = 999.0;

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

/// Translucent root window surface.
///
/// Deliberately borderless: COSMIC's compositor draws its own focus outline and
/// a second cyan rim double-strokes the window.
#[must_use]
pub fn window(_theme: &Theme) -> container::Style {
    container_style(
        Some(WINDOW_BG),
        TEXT,
        border(Color::TRANSPARENT, 0.0, WINDOW_RADIUS),
    )
}

/// Window shell while a file is hovered over it: the same translucent charcoal
/// with one subtle neutral edge as drag feedback. Never a bright accent frame.
#[must_use]
pub fn window_shell_drop_hover(_theme: &Theme) -> container::Style {
    container_style(Some(WINDOW_BG), TEXT, border(DROP_EDGE, 1.5, WINDOW_RADIUS))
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

/// Selected job row: a subtle accent wash with a crisp accent edge. The fill
/// stays dark, so the row keeps the light text color instead of inverting.
#[must_use]
pub fn row_selected(_theme: &Theme) -> container::Style {
    container_style(
        Some(ROW_SELECTED),
        ROW_SELECTED_TEXT,
        border(ROW_FOCUS, 1.0, ROW_RADIUS),
    )
}

/// Focused-but-deselected job row: no fill, one crisp accent edge so keyboard
/// and click focus is visible without looking selected.
#[must_use]
pub fn row_focused(_theme: &Theme) -> container::Style {
    container_style(None, TEXT, border(ROW_FOCUS, 1.0, ROW_RADIUS))
}

/// Blue accent badge: hardware NVENC is genuinely usable.
#[must_use]
pub fn badge_ready(_theme: &Theme) -> container::Style {
    container_style(
        Some(SELECTED),
        SELECTED_TEXT,
        border(SELECTED, 1.0, CONTROL_RADIUS),
    )
}

/// Gray muted badge: capable GPU detected, NVENC not compiled in.
#[must_use]
pub fn badge_muted(_theme: &Theme) -> container::Style {
    container_style(
        Some(NAV_ACTIVE),
        MUTED,
        border(DIVIDER, 1.0, CONTROL_RADIUS),
    )
}

/// Red danger badge: NVENC compiled in but the hardware cannot use it.
#[must_use]
pub fn badge_danger(_theme: &Theme) -> container::Style {
    let fill = Color::from_rgba8(0x3a, 0x22, 0x25, 1.0);
    container_style(Some(fill), ERROR, border(fill, 1.0, CONTROL_RADIUS))
}

/// Warm notice banner: dark amber fill, [`WARNING`] text and a hairline yellow
/// edge. Used for side effects the user must notice before starting a job.
#[must_use]
pub fn warning_banner(_theme: &Theme) -> container::Style {
    let fill = Color::from_rgba8(0x35, 0x2d, 0x1d, 1.0);
    container_style(Some(fill), WARNING, border(WARNING, 1.0, CONTROL_RADIUS))
}

/// Readable dark tooltip surface for cell, path and badge hints.
#[must_use]
pub fn tooltip_box(_theme: &Theme) -> container::Style {
    let fill = Color::from_rgba8(0x10, 0x12, 0x15, 0.97);
    container_style(Some(fill), TEXT, border(DIVIDER, 1.0, ROW_RADIUS))
}

fn button_style_with(fill: Option<Color>, text: Color, edge: Border) -> button::Style {
    button::Style {
        background: fill.map(background),
        text_color: text,
        border: edge,
        shadow: Shadow::default(),
        snap: false,
    }
}

fn button_style(fill: Color, text: Color, edge: Border) -> button::Style {
    button_style_with(Some(fill), text, edge)
}

/// Filled action button whose border matches its fill, so pressed/hover states
/// never pick up a contrasting rim.
fn filled_button(fill: Color, text: Color) -> button::Style {
    button_style(fill, text, border(fill, 1.0, CONTROL_RADIUS))
}

/// Primary action button (Start / Add): accent fill with dark high-contrast
/// text. Disabled falls back to a neutral control with a hairline divider.
#[must_use]
pub fn primary_button(_theme: &Theme, status: button::Status) -> button::Style {
    match status {
        button::Status::Hovered => {
            filled_button(Color::from_rgba8(0x7e, 0xe0, 0xec, 1.0), SELECTED_TEXT)
        }
        button::Status::Pressed => {
            filled_button(Color::from_rgba8(0x4a, 0xa8, 0xb6, 1.0), SELECTED_TEXT)
        }
        button::Status::Disabled => {
            button_style(CONTROL_BG, MUTED, border(DIVIDER, 1.0, CONTROL_RADIUS))
        }
        button::Status::Active => filled_button(ACCENT, SELECTED_TEXT),
    }
}

/// Danger action button (Cancel / Clear): neutral charcoal with error text.
#[must_use]
pub fn danger_button(_theme: &Theme, status: button::Status) -> button::Style {
    match status {
        button::Status::Hovered => filled_button(Color::from_rgba8(0x3a, 0x3a, 0x40, 1.0), ERROR),
        button::Status::Pressed => filled_button(Color::from_rgba8(0x22, 0x22, 0x26, 1.0), ERROR),
        button::Status::Disabled => {
            button_style(CONTROL_BG, MUTED, border(DIVIDER, 1.0, CONTROL_RADIUS))
        }
        button::Status::Active => filled_button(NAV_ACTIVE, ERROR),
    }
}

/// Cancel control for a running job: accent-outlined and accent-labelled, so
/// it stands apart from both the neutral `tool_button` and the red destructive
/// `Remove` / `Clear` actions. Cancelling stops the run but keeps finished
/// files, so it is a stop, not a delete.
#[must_use]
pub fn cancel_run_button_style(_theme: &Theme, status: button::Status) -> button::Style {
    match status {
        button::Status::Hovered => {
            button_style_with(Some(ROW_HOVER), ACCENT, border(ACCENT, 1.0, CONTROL_RADIUS))
        }
        button::Status::Pressed => button_style_with(
            Some(NAV_ACTIVE),
            ACCENT,
            border(ACCENT, 1.0, CONTROL_RADIUS),
        ),
        button::Status::Disabled => {
            button_style(CONTROL_BG, MUTED, border(DIVIDER, 1.0, CONTROL_RADIUS))
        }
        button::Status::Active => {
            button_style_with(None, ACCENT, border(ACCENT, 1.0, CONTROL_RADIUS))
        }
    }
}

/// Neutral toolbar button: light neutral label and icon on a subtle charcoal
/// control surface. The accent never tints ordinary toolbar actions.
#[must_use]
pub fn tool_button(_theme: &Theme, status: button::Status) -> button::Style {
    let (fill, text) = match status {
        button::Status::Hovered => (ROW_HOVER, TEXT),
        button::Status::Pressed => (NAV_ACTIVE, TEXT),
        button::Status::Disabled => (SURFACE_BG, MUTED),
        button::Status::Active => (CONTROL_BG, TEXT),
    };
    button_style(fill, text, border(DIVIDER, 1.0, CONTROL_RADIUS))
}

/// Drawer toggle button: the open drawer gets an elevated accent-tinted state
/// so `Encoding` / `FX` visibly show which drawer is expanded.
pub fn drawer_toggle_style(open: bool) -> impl Fn(&Theme, button::Status) -> button::Style {
    move |theme, status| {
        if open {
            match status {
                button::Status::Hovered => {
                    button_style(ROW_HOVER, ACCENT, border(ACCENT, 1.0, CONTROL_RADIUS))
                }
                button::Status::Pressed | button::Status::Active => {
                    button_style(NAV_ACTIVE, ACCENT, border(ACCENT, 1.0, CONTROL_RADIUS))
                }
                button::Status::Disabled => tool_button(theme, status),
            }
        } else {
            tool_button(theme, status)
        }
    }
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

/// Dropdown menu style for every pick list: a COSMIC dark elevated surface
/// with the same accent selection language as the tables.
#[must_use]
pub fn pick_list_menu_style(_theme: &Theme) -> overlay::menu::Style {
    overlay::menu::Style {
        background: background(SURFACE_BG),
        border: border(DIVIDER, 1.0, CONTROL_RADIUS),
        text_color: TEXT,
        selected_text_color: ACCENT,
        selected_background: background(NAV_ACTIVE),
        shadow: Shadow {
            color: Color::from_rgba8(0x00, 0x00, 0x00, 0.45),
            offset: iced::Vector::new(0.0, 3.0),
            blur_radius: 10.0,
        },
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

/// Text input style for a field that currently fails validation: the error
/// border stays visible in every state, so the offending input is identifiable
/// without reading the pill text.
#[must_use]
pub fn text_input_error_style(_theme: &Theme, status: text_input::Status) -> text_input::Style {
    let focused = matches!(status, text_input::Status::Focused { .. });
    text_input::Style {
        background: background(SURFACE_BG),
        border: border(ERROR, if focused { 1.5 } else { 1.0 }, CONTROL_RADIUS),
        icon: ERROR,
        placeholder: ERROR,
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

/// Scrollable style: a dark translucent rounded track with a solid gray pill
/// thumb. No cyan frames anywhere — the scrollable embeds cleanly inside the
/// sidebar, the workspace and the drawers, so its inner container stays
/// transparent and borderless.
#[must_use]
pub fn scrollable_style(_theme: &Theme, status: scrollable::Status) -> scrollable::Style {
    let thumb = match status {
        scrollable::Status::Active { .. } => SCROLL_THUMB,
        scrollable::Status::Hovered {
            is_horizontal_scrollbar_hovered,
            is_vertical_scrollbar_hovered,
            ..
        } => {
            if is_horizontal_scrollbar_hovered || is_vertical_scrollbar_hovered {
                SCROLL_THUMB_HOVER
            } else {
                SCROLL_THUMB
            }
        }
        scrollable::Status::Dragged {
            is_horizontal_scrollbar_dragged,
            is_vertical_scrollbar_dragged,
            ..
        } => {
            if is_horizontal_scrollbar_dragged || is_vertical_scrollbar_dragged {
                SCROLL_THUMB_DRAG
            } else {
                SCROLL_THUMB
            }
        }
    };
    let (horizontal_disabled, vertical_disabled) = match status {
        scrollable::Status::Active {
            is_horizontal_scrollbar_disabled,
            is_vertical_scrollbar_disabled,
        }
        | scrollable::Status::Hovered {
            is_horizontal_scrollbar_disabled,
            is_vertical_scrollbar_disabled,
            ..
        }
        | scrollable::Status::Dragged {
            is_horizontal_scrollbar_disabled,
            is_vertical_scrollbar_disabled,
            ..
        } => (
            is_horizontal_scrollbar_disabled,
            is_vertical_scrollbar_disabled,
        ),
    };
    scrollable::Style {
        container: container_style(None, TEXT, border(Color::TRANSPARENT, 0.0, SURFACE_RADIUS)),
        vertical_rail: scroll_rail(thumb, vertical_disabled),
        horizontal_rail: scroll_rail(thumb, horizontal_disabled),
        gap: None,
        auto_scroll: scrollable::AutoScroll {
            background: background(CONTROL_BG),
            border: border(DIVIDER, 1.0, CONTROL_RADIUS),
            shadow: Shadow::default(),
            icon: ACCENT,
        },
    }
}

/// Unobtrusive scrollbar for the drawers: no rail chrome, and a thumb that
/// only gains full contrast while hovered or dragged. Keeps a tall drawer from
/// carrying a heavy permanent track next to its content.
#[must_use]
pub fn drawer_scrollbar_style(_theme: &Theme, status: scrollable::Status) -> scrollable::Style {
    // The scrollbar is still laid out when the content fits; honoring the
    // disabled flag keeps an idle drawer completely free of track chrome.
    let (horizontal_disabled, vertical_disabled) = match status {
        scrollable::Status::Active {
            is_horizontal_scrollbar_disabled,
            is_vertical_scrollbar_disabled,
        }
        | scrollable::Status::Hovered {
            is_horizontal_scrollbar_disabled,
            is_vertical_scrollbar_disabled,
            ..
        }
        | scrollable::Status::Dragged {
            is_horizontal_scrollbar_disabled,
            is_vertical_scrollbar_disabled,
            ..
        } => (
            is_horizontal_scrollbar_disabled,
            is_vertical_scrollbar_disabled,
        ),
    };
    let fits = horizontal_disabled && vertical_disabled;
    let thumb = if fits {
        Color::TRANSPARENT
    } else {
        match status {
            scrollable::Status::Active { .. } => Color {
                a: 0.42,
                ..SCROLL_THUMB
            },
            scrollable::Status::Hovered {
                is_horizontal_scrollbar_hovered,
                is_vertical_scrollbar_hovered,
                ..
            } => {
                if is_horizontal_scrollbar_hovered || is_vertical_scrollbar_hovered {
                    SCROLL_THUMB_HOVER
                } else {
                    Color {
                        a: 0.42,
                        ..SCROLL_THUMB
                    }
                }
            }
            scrollable::Status::Dragged {
                is_horizontal_scrollbar_dragged,
                is_vertical_scrollbar_dragged,
                ..
            } => {
                if is_horizontal_scrollbar_dragged || is_vertical_scrollbar_dragged {
                    SCROLL_THUMB_DRAG
                } else {
                    Color {
                        a: 0.42,
                        ..SCROLL_THUMB
                    }
                }
            }
        }
    };
    let rail = scrollable::Rail {
        background: None,
        border: border(Color::TRANSPARENT, 0.0, SCROLL_PILL_RADIUS),
        scroller: scrollable::Scroller {
            background: background(thumb),
            border: border(Color::TRANSPARENT, 0.0, SCROLL_PILL_RADIUS),
        },
    };
    scrollable::Style {
        container: container_style(None, TEXT, border(Color::TRANSPARENT, 0.0, SURFACE_RADIUS)),
        vertical_rail: rail,
        horizontal_rail: rail,
        gap: None,
        auto_scroll: scrollable::AutoScroll {
            background: background(CONTROL_BG),
            border: border(DIVIDER, 1.0, CONTROL_RADIUS),
            shadow: Shadow::default(),
            icon: ACCENT,
        },
    }
}

/// One scrollbar rail: a themed pill track, or nothing at all when the content
/// fits and the scrollbar is disabled.
fn scroll_rail(thumb: Color, disabled: bool) -> scrollable::Rail {
    if disabled {
        return scrollable::Rail {
            background: None,
            border: border(Color::TRANSPARENT, 0.0, SCROLL_PILL_RADIUS),
            scroller: scrollable::Scroller {
                background: background(Color::TRANSPARENT),
                border: border(Color::TRANSPARENT, 0.0, SCROLL_PILL_RADIUS),
            },
        };
    }
    scrollable::Rail {
        background: Some(background(SCROLL_TRACK)),
        border: border(Color::TRANSPARENT, 0.0, SCROLL_PILL_RADIUS),
        scroller: scrollable::Scroller {
            background: background(thumb),
            border: border(Color::TRANSPARENT, 0.0, SCROLL_PILL_RADIUS),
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

/// One-pixel vertical divider inside a column-resize hit target, tinted for
/// its rest / hover / drag state.
pub fn column_divider(tint: Color) -> impl Fn(&Theme) -> container::Style {
    move |_theme| container_style(Some(tint), MUTED, border(Color::TRANSPARENT, 0.0, 0.0))
}

/// Rest-state column divider.
#[must_use]
pub fn column_divider_style(theme: &Theme) -> container::Style {
    column_divider(ROW_LINE)(theme)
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
        success: SUCCESS,
        warning: WARNING,
        danger: ERROR,
    }
}

/// Inset card surface used by the FX drawer.
#[must_use]
pub fn card_surface(theme: &Theme) -> container::Style {
    control(theme)
}

/// Sidebar navigation button style: an elevated accent pill when active, and a
/// plain neutral row otherwise (transparent at rest, no idle border).
pub fn nav_button_style(active: bool) -> impl Fn(&Theme, button::Status) -> button::Style {
    move |_theme, status| {
        if active {
            button_style(NAV_ACTIVE, ACCENT, border(DIVIDER, 1.0, PILL_RADIUS))
        } else {
            let (fill, text) = match status {
                button::Status::Hovered => (Some(ROW_HOVER), TEXT),
                button::Status::Pressed => (Some(NAV_ACTIVE), TEXT),
                button::Status::Disabled => (None, MUTED),
                button::Status::Active => (None, TEXT),
            };
            button_style_with(fill, text, border(Color::TRANSPARENT, 0.0, PILL_RADIUS))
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
        assert_eq!(window.border.width, 0.0);
        assert_eq!(window.border.color, Color::TRANSPARENT);
        let drop_hover = window_shell_drop_hover(&theme);
        assert_eq!(drop_hover.background, Some(background(WINDOW_BG)));
        assert_eq!(drop_hover.border.color, DROP_EDGE);
        assert_eq!(drop_hover.border.width, 1.5);
        assert_ne!(drop_hover.background, active_pill(&theme).background);
        let selected = row_selected(&theme);
        assert_eq!(selected.background, Some(background(ROW_SELECTED)));
        assert_eq!(selected.text_color, Some(ROW_SELECTED_TEXT));
        assert_eq!(selected.border.color, ROW_FOCUS);
        let primary = primary_button(&theme, button::Status::Active);
        assert_eq!(primary.text_color, SELECTED_TEXT);
        let progress = progress_bar_style(&theme);
        assert_eq!(progress.bar, background(ACCENT));
    }

    fn style_fill(style: &button::Style) -> Color {
        match style.background {
            Some(Background::Color(color)) => color,
            _ => Color::TRANSPARENT,
        }
    }

    #[test]
    fn window_never_draws_a_cyan_outer_frame() {
        let window = window(&Theme::Dark);
        assert_eq!(window.border.width, 0.0, "compositor owns the focus rim");
        assert_ne!(window.border.color, FRAME);
        assert_eq!(window.border.color.a, 0.0);
    }

    #[test]
    fn drag_hover_feedback_stays_neutral_and_subtle() {
        let drop_hover = window_shell_drop_hover(&Theme::Dark);
        assert!(drop_hover.border.width > 0.0);
        assert!(drop_hover.border.width <= 2.0);
        assert_ne!(drop_hover.border.color, FRAME);
        // Neutral edge: no channel is tinted far toward cyan.
        assert!(drop_hover.border.color.b - drop_hover.border.color.r < 0.2);
    }

    #[test]
    fn toolbar_buttons_use_neutral_labels_and_surfaces() {
        let theme = Theme::Dark;
        for status in [
            button::Status::Active,
            button::Status::Hovered,
            button::Status::Pressed,
            button::Status::Disabled,
        ] {
            let style = tool_button(&theme, status);
            assert_ne!(style.text_color, ACCENT, "toolbar text must stay neutral");
            let fill = style_fill(&style);
            assert!(
                fill != Color::TRANSPARENT,
                "toolbar buttons sit on a real control surface"
            );
            assert!(fill.r < 0.5 && fill.g < 0.5 && fill.b < 0.5);
        }
        assert_eq!(tool_button(&theme, button::Status::Active).text_color, TEXT);
        assert_eq!(
            tool_button(&theme, button::Status::Active).background,
            Some(background(CONTROL_BG))
        );
    }

    #[test]
    fn inactive_sidebar_items_are_plain_neutral_rows() {
        let theme = Theme::Dark;
        let idle = nav_button_style(false)(&theme, button::Status::Active);
        assert_eq!(idle.text_color, TEXT);
        assert_eq!(idle.background, None);
        assert_eq!(idle.border.width, 0.0);

        let hovered = nav_button_style(false)(&theme, button::Status::Hovered);
        assert_eq!(hovered.text_color, TEXT);
        assert_eq!(hovered.background, Some(background(ROW_HOVER)));
        assert_eq!(hovered.border.width, 0.0);

        for status in [
            button::Status::Active,
            button::Status::Hovered,
            button::Status::Pressed,
            button::Status::Disabled,
        ] {
            assert_ne!(nav_button_style(false)(&theme, status).text_color, ACCENT);
        }

        let active = nav_button_style(true)(&theme, button::Status::Active);
        assert_eq!(active.text_color, ACCENT);
        assert_eq!(active.background, Some(background(NAV_ACTIVE)));
    }

    #[test]
    fn selected_row_is_a_subtle_accent_wash_not_a_neon_fill() {
        let theme = Theme::Dark;
        let selected = row_selected(&theme);
        let fill = match selected.background {
            Some(Background::Color(color)) => color,
            _ => Color::TRANSPARENT,
        };
        // Dark, low-chroma fill: nothing like the bright badge/primary accent.
        assert!(luminance(fill) < 0.25, "selected fill must stay dark");
        assert!(luminance(fill) < luminance(SELECTED) - 0.2);
        assert_ne!(fill, SELECTED);
        assert_eq!(selected.text_color, Some(ROW_SELECTED_TEXT));
        assert_eq!(ROW_SELECTED_TEXT, TEXT, "selected rows keep light text");
        assert!(luminance(ROW_SELECTED_TEXT) - luminance(fill) > 0.4);

        let focused = row_focused(&theme);
        assert_eq!(focused.background, None, "focus is an edge, not a fill");
        assert_eq!(focused.border.color, ROW_FOCUS);
        assert_eq!(focused.border.width, 1.0);

        let hovered = row_hovered(&theme);
        assert_eq!(hovered.background, Some(background(ROW_HOVER)));
        assert_ne!(hovered.background, selected.background);
        assert_eq!(
            row_style(false, true)(&theme).background,
            hovered.background
        );
        assert_eq!(
            row_style(true, true)(&theme).background,
            selected.background
        );
    }

    #[test]
    fn drawer_toggle_shows_an_active_open_state() {
        let theme = Theme::Dark;
        let closed = drawer_toggle_style(false)(&theme, button::Status::Active);
        assert_eq!(closed, tool_button(&theme, button::Status::Active));
        let open = drawer_toggle_style(true)(&theme, button::Status::Active);
        assert_eq!(open.text_color, ACCENT);
        assert_eq!(open.border.color, ACCENT);
        assert_ne!(open.background, closed.background);
        // The open state stays readable in every status.
        for status in [
            button::Status::Active,
            button::Status::Hovered,
            button::Status::Pressed,
        ] {
            assert_eq!(drawer_toggle_style(true)(&theme, status).text_color, ACCENT);
        }
    }

    #[test]
    fn cancel_is_neutral_and_distinct_from_destructive_actions() {
        let theme = Theme::Dark;
        for status in [
            button::Status::Active,
            button::Status::Hovered,
            button::Status::Pressed,
        ] {
            let cancel = cancel_run_button_style(&theme, status);
            assert_ne!(
                cancel.text_color, ERROR,
                "Cancel must not read as destructive"
            );
            assert_ne!(cancel, danger_button(&theme, status));
            assert_ne!(cancel, primary_button(&theme, status));
            assert_ne!(
                cancel,
                tool_button(&theme, status),
                "Cancel must not be mistaken for a neutral toolbar action"
            );
            assert_eq!(cancel.text_color, ACCENT);
            assert_eq!(cancel.border.color, ACCENT);
        }
        let disabled = cancel_run_button_style(&theme, button::Status::Disabled);
        assert_eq!(disabled.text_color, MUTED);
        assert_ne!(DISABLED_DANGER, ERROR, "a disabled trash icon is not red");
        assert!(luminance(DISABLED_DANGER) < luminance(ERROR));
    }

    #[test]
    fn pick_list_menu_matches_the_cosmic_dark_palette() {
        let menu = pick_list_menu_style(&Theme::Dark);
        assert_eq!(menu.background, background(SURFACE_BG));
        assert_eq!(menu.border.color, DIVIDER);
        assert_eq!(menu.text_color, TEXT);
        assert_eq!(menu.selected_background, background(NAV_ACTIVE));
        assert_eq!(menu.selected_text_color, ACCENT);
        assert!(menu.shadow.blur_radius > 0.0);
    }

    #[test]
    fn drawer_scrollbar_is_unobtrusive_until_interacted_with() {
        let theme = Theme::Dark;
        let idle = drawer_scrollbar_style(
            &theme,
            scrollable::Status::Active {
                is_horizontal_scrollbar_disabled: false,
                is_vertical_scrollbar_disabled: false,
            },
        );
        assert_eq!(idle.vertical_rail.background, None, "no rail chrome");
        let idle_thumb = scroller_fill(idle.vertical_rail.scroller.background);
        assert!(idle_thumb.a < 0.6, "idle thumb stays subtle");

        let hovered = drawer_scrollbar_style(
            &theme,
            scrollable::Status::Hovered {
                is_horizontal_scrollbar_hovered: false,
                is_vertical_scrollbar_hovered: true,
                is_horizontal_scrollbar_disabled: false,
                is_vertical_scrollbar_disabled: false,
            },
        );
        let hovered_thumb = scroller_fill(hovered.vertical_rail.scroller.background);
        assert!(hovered_thumb.a > idle_thumb.a, "hover restores contrast");
        assert_eq!(hovered_thumb, SCROLL_THUMB_HOVER);

        // Content that fits gets no track or thumb at all.
        let fits = drawer_scrollbar_style(
            &theme,
            scrollable::Status::Active {
                is_horizontal_scrollbar_disabled: true,
                is_vertical_scrollbar_disabled: true,
            },
        );
        assert_eq!(
            scroller_fill(fits.vertical_rail.scroller.background),
            Color::TRANSPARENT
        );
    }

    #[test]
    fn column_divider_is_a_hairline_with_no_round_chrome() {
        let divider = column_divider_style(&Theme::Dark);
        assert_eq!(divider.background, Some(background(ROW_LINE)));
        assert_eq!(divider.border.width, 0.0);
    }

    #[test]
    fn primary_button_states_keep_high_contrast_without_a_bright_rim() {
        let theme = Theme::Dark;
        for status in [
            button::Status::Active,
            button::Status::Hovered,
            button::Status::Pressed,
        ] {
            let style = primary_button(&theme, status);
            let fill = style_fill(&style);
            assert_eq!(style.text_color, SELECTED_TEXT);
            assert_eq!(style.border.color, fill, "border matches the fill");
            assert!(luminance(fill) - luminance(SELECTED_TEXT) > 0.4);
        }
        let disabled = primary_button(&theme, button::Status::Disabled);
        assert_eq!(disabled.text_color, MUTED);
        assert_eq!(disabled.border.color, DIVIDER);
        assert!(luminance(MUTED) - luminance(CONTROL_BG) > 0.3);
    }

    #[test]
    fn danger_button_states_stay_neutral() {
        let theme = Theme::Dark;
        for status in [
            button::Status::Active,
            button::Status::Hovered,
            button::Status::Pressed,
        ] {
            let style = danger_button(&theme, status);
            let fill = style_fill(&style);
            assert_eq!(style.text_color, ERROR);
            assert_eq!(style.border.color, fill);
            assert!(luminance(ERROR) - luminance(fill) > 0.3);
        }
        let disabled = danger_button(&theme, button::Status::Disabled);
        assert_eq!(disabled.text_color, MUTED);
        assert_eq!(disabled.border.color, DIVIDER);
    }

    fn rail_fill(background: Option<Background>) -> Color {
        match background {
            Some(Background::Color(color)) => color,
            _ => Color::TRANSPARENT,
        }
    }

    fn scroller_fill(background: Background) -> Color {
        match background {
            Background::Color(color) => color,
            Background::Gradient(_) => Color::TRANSPARENT,
        }
    }

    #[test]
    fn scrollbar_has_a_translucent_track_and_never_a_cyan_frame() {
        let theme = Theme::Dark;
        for status in [
            scrollable::Status::Active {
                is_horizontal_scrollbar_disabled: false,
                is_vertical_scrollbar_disabled: false,
            },
            scrollable::Status::Hovered {
                is_horizontal_scrollbar_hovered: false,
                is_vertical_scrollbar_hovered: false,
                is_horizontal_scrollbar_disabled: false,
                is_vertical_scrollbar_disabled: false,
            },
            scrollable::Status::Dragged {
                is_horizontal_scrollbar_dragged: false,
                is_vertical_scrollbar_dragged: false,
                is_horizontal_scrollbar_disabled: false,
                is_vertical_scrollbar_disabled: false,
            },
        ] {
            let style = scrollable_style(&theme, status);
            // No cyan frame on the track, the scroller or the inner container.
            assert_eq!(style.container.border.width, 0.0);
            assert_eq!(style.container.border.color, Color::TRANSPARENT);
            assert_eq!(style.container.background, None, "embeds transparently");
            for rail in [style.vertical_rail, style.horizontal_rail] {
                assert_eq!(rail.border.color, Color::TRANSPARENT);
                assert_eq!(rail.border.width, 0.0);
                assert_eq!(rail.border.radius, SCROLL_PILL_RADIUS.into());
                assert_eq!(rail_fill(rail.background), SCROLL_TRACK);
                assert_eq!(rail.scroller.border.color, Color::TRANSPARENT);
                assert_eq!(rail.scroller.border.width, 0.0);
                assert_ne!(rail.scroller.background, background(FRAME));
            }
            assert_eq!(style.auto_scroll.border.color, DIVIDER);
        }
    }

    #[test]
    fn scrollbar_thumb_reacts_to_hover_and_drag() {
        let theme = Theme::Dark;
        let idle = scrollable_style(
            &theme,
            scrollable::Status::Active {
                is_horizontal_scrollbar_disabled: false,
                is_vertical_scrollbar_disabled: false,
            },
        );
        assert_eq!(
            idle.vertical_rail.scroller.background,
            background(SCROLL_THUMB)
        );

        let hovered = scrollable_style(
            &theme,
            scrollable::Status::Hovered {
                is_horizontal_scrollbar_hovered: false,
                is_vertical_scrollbar_hovered: true,
                is_horizontal_scrollbar_disabled: false,
                is_vertical_scrollbar_disabled: false,
            },
        );
        assert_eq!(
            hovered.vertical_rail.scroller.background,
            background(SCROLL_THUMB_HOVER)
        );

        let dragged = scrollable_style(
            &theme,
            scrollable::Status::Dragged {
                is_horizontal_scrollbar_dragged: false,
                is_vertical_scrollbar_dragged: true,
                is_horizontal_scrollbar_disabled: false,
                is_vertical_scrollbar_disabled: false,
            },
        );
        assert_eq!(
            dragged.vertical_rail.scroller.background,
            background(SCROLL_THUMB_DRAG)
        );

        // Hovering the scrollable itself (not the scrollbar) keeps the idle pill.
        let over_content = scrollable_style(
            &theme,
            scrollable::Status::Hovered {
                is_horizontal_scrollbar_hovered: false,
                is_vertical_scrollbar_hovered: false,
                is_horizontal_scrollbar_disabled: false,
                is_vertical_scrollbar_disabled: false,
            },
        );
        assert_eq!(
            over_content.vertical_rail.scroller.background,
            background(SCROLL_THUMB)
        );
    }

    #[test]
    fn disabled_scrollbar_rails_are_suppressed_per_axis() {
        let theme = Theme::Dark;
        // Content fits vertically: the vertical rail must vanish entirely while
        // the overflowing horizontal rail keeps its track and thumb.
        let style = scrollable_style(
            &theme,
            scrollable::Status::Active {
                is_horizontal_scrollbar_disabled: false,
                is_vertical_scrollbar_disabled: true,
            },
        );
        assert_eq!(style.vertical_rail.background, None);
        assert_eq!(
            style.vertical_rail.scroller.background,
            background(Color::TRANSPARENT)
        );
        assert_eq!(rail_fill(style.horizontal_rail.background), SCROLL_TRACK);
        assert_eq!(
            style.horizontal_rail.scroller.background,
            background(SCROLL_THUMB)
        );
    }

    #[test]
    fn hardware_badges_use_accent_muted_and_danger() {
        let theme = Theme::Dark;
        let ready = badge_ready(&theme);
        assert_eq!(ready.background, Some(background(SELECTED)));
        assert_eq!(ready.text_color, Some(SELECTED_TEXT));
        let muted = badge_muted(&theme);
        assert_eq!(muted.background, Some(background(NAV_ACTIVE)));
        assert_eq!(muted.text_color, Some(MUTED));
        let danger = badge_danger(&theme);
        assert_eq!(danger.text_color, Some(ERROR));
        assert_ne!(danger.background, muted.background);
        assert!(tooltip_box(&theme).background.is_some());
    }

    #[test]
    fn invalid_input_style_uses_the_error_border_in_every_state() {
        let theme = Theme::Dark;
        for status in [
            text_input::Status::Active,
            text_input::Status::Hovered,
            text_input::Status::Focused { is_hovered: false },
            text_input::Status::Disabled,
        ] {
            let style = text_input_error_style(&theme, status);
            assert_eq!(style.border.color, ERROR, "{status:?}");
            assert!(
                style.border.width >= 1.0,
                "the error edge must stay visible: {status:?}"
            );
            assert_eq!(style.placeholder, ERROR);
            // Valid inputs keep their neutral edge: the error style is a
            // distinct state, not a repaint of every input.
            assert_ne!(text_input_style(&theme, status).border.color, ERROR);
        }
    }

    #[test]
    fn warning_token_is_the_exact_warm_yellow() {
        assert_eq!(WARNING, Color::from_rgba8(0xe0, 0xc0, 0x6e, 1.0));
        assert_eq!(WARNING, palette().warning);
        // Warm hue: red leads, blue trails, and it is far from the cyan accent.
        const { assert!(WARNING.r > WARNING.g && WARNING.g > WARNING.b) };
        const { assert!(WARNING.b < ACCENT.b) };
    }

    #[test]
    fn warning_banner_is_a_dark_warm_surface_with_a_yellow_edge() {
        let banner = warning_banner(&Theme::Dark);
        assert_eq!(banner.text_color, Some(WARNING));
        assert_eq!(banner.border.color, WARNING);
        assert_eq!(banner.border.width, 1.0);
        assert_eq!(banner.border.radius, CONTROL_RADIUS.into());
        let fill = match banner.background {
            Some(Background::Color(color)) => color,
            _ => Color::TRANSPARENT,
        };
        assert_eq!(fill.a, 1.0);
        assert!(
            fill.r > fill.g && fill.g > fill.b,
            "banner fill must be warm"
        );
        assert!(luminance(fill) < 0.2, "banner fill must stay dark");
        assert!(
            luminance(WARNING) - luminance(fill) > 0.4,
            "warning text must contrast with its banner"
        );
    }
}
