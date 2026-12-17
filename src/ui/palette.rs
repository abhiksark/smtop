// src/ui/palette.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Color schemes, semantic palettes and terminal color-depth adaptation for the `UI`.

use ratatui::style::Color;

type Rgb = (u8, u8, u8);

const TRACK_RGB: Rgb = (0x1a, 0x21, 0x2c);
const DIM_RGB: Rgb = (0x6e, 0x76, 0x81);
const TEXT_RGB: Rgb = (0xc9, 0xd1, 0xd9);
const BRIGHT_RGB: Rgb = (0xf0, 0xf6, 0xfc);
const BORDER_RGB: Rgb = (0x30, 0x36, 0x3d);
const TITLE_RGB: Rgb = (0xe6, 0xed, 0xf3);
const OK_RGB: Rgb = (0x3f, 0xb9, 0x50);
const WARN_RGB: Rgb = (0xd2, 0x99, 0x22);
const BAD_RGB: Rgb = (0xf8, 0x51, 0x49);
const ACCENT_RGB: Rgb = (0x58, 0xa6, 0xff);
const SELECTED_BG_RGB: Rgb = (0x17, 0x20, 0x2c);
const BADGE_BG_RGB: Rgb = (0x1f, 0x6f, 0xeb);

const STATE_BAR_NEUTRAL_RGB: Rgb = (0x8b, 0x94, 0x9e);
const STATE_GRAPH_LOW_RGB: Rgb = (0x48, 0x4f, 0x58);

const CUBE_LEVELS: [u8; 6] = [0, 95, 135, 175, 215, 255];

/// How the `UI` maps values to colors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum ColorScheme {
    /// Color by metric, one hue per counter.
    #[default]
    Metric,
    /// Color by load, from cool to hot.
    Heat,
    /// Color by state: healthy, warning, critical.
    State,
}

impl ColorScheme {
    /// Cycles to the next color scheme (`Metric` -> `Heat` -> `State` -> `Metric`).
    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Metric => Self::Heat,
            Self::Heat => Self::State,
            Self::State => Self::Metric,
        }
    }
}

/// Color capability of the output terminal.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ColorDepth {
    /// 24-bit `RGB` (`Color::Rgb`).
    #[default]
    TrueColor,
    /// 8-bit `ANSI` 256-color palette (`Color::Indexed`).
    Ansi256,
}

impl ColorDepth {
    /// Selects a color depth from a `COLORTERM` value (`truecolor` or `24bit`).
    #[must_use]
    pub fn from_colorterm(colorterm: Option<&str>) -> Self {
        match colorterm {
            Some(v) if v.eq_ignore_ascii_case("truecolor") || v.eq_ignore_ascii_case("24bit") => {
                Self::TrueColor
            }
            _ => Self::Ansi256,
        }
    }

    /// Detects the active terminal's color depth from the `COLORTERM` environment variable.
    #[must_use]
    pub fn detect() -> Self {
        Self::from_colorterm(std::env::var("COLORTERM").ok().as_deref())
    }

    /// Converts an `RGB` triple to a [`Color`] at this color depth.
    #[must_use]
    pub const fn rgb(self, r: u8, g: u8, b: u8) -> Color {
        match self {
            Self::TrueColor => Color::Rgb(r, g, b),
            Self::Ansi256 => Color::Indexed(rgb_to_ansi256(r, g, b)),
        }
    }

    const fn resolve_rgb(self, (r, g, b): Rgb) -> Color {
        self.rgb(r, g, b)
    }
}

/// Semantic foreground tone for labels, numbers and status markers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tone {
    /// Healthy or nominal status.
    Ok,
    /// Degraded or throttled warning status.
    Warn,
    /// Critical error or out-of-memory risk status.
    Bad,
    /// Subdued secondary label or metadata.
    Dim,
    /// Primary body text.
    Text,
    /// High-emphasis or selected text.
    Bright,
    /// Interactive key hint, selection marker or scrollbar accent.
    Accent,
}

/// Distinct hue assigned to a hardware counter or subsystem under [`ColorScheme::Metric`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetricHue {
    /// `SM` active cycles.
    Sm,
    /// Tensor pipe active cycles.
    Tensor,
    /// `HBM` (`DRAM`) bandwidth utilization.
    Dram,
    /// `NVLink` throughput.
    Nvlink,
    /// Framebuffer or host RAM utilization.
    Memory,
    /// `GPU` power draw.
    Power,
    /// Host `CPU` busy fraction.
    Cpu,
    /// Host disk throughput.
    Disk,
    /// Host `NIC` throughput.
    Nic,
    /// `SM` clock frequency.
    Clock,
    /// `PCIe` throughput.
    Pcie,
    /// Video encoder/decoder (`NVENC`/`NVDEC`) utilization.
    Media,
}

impl MetricHue {
    const fn rgb(self) -> Rgb {
        match self {
            Self::Sm | Self::Cpu => (0x39, 0xc5, 0xcf),
            Self::Tensor => (0xa3, 0x71, 0xf7),
            Self::Dram => (0x44, 0x93, 0xf8),
            Self::Nvlink => (0xf7, 0x78, 0xba),
            Self::Memory => (0x56, 0xd4, 0xbc),
            Self::Power => (0xe6, 0xed, 0xf3),
            Self::Disk => (0xff, 0xa6, 0x57),
            Self::Nic => (0x7e, 0xe7, 0x87),
            Self::Clock => (0x79, 0xc0, 0xff),
            Self::Pcie => (0xe3, 0xb3, 0x41),
            Self::Media => (0xf0, 0x88, 0x3e),
        }
    }
}

/// Resolved semantic colors for a given [`ColorDepth`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Palette {
    /// Color depth used to construct this palette.
    pub depth: ColorDepth,
    /// Unfilled bar track and empty heat-strip cell background.
    pub track: Color,
    /// Subdued labels, separators and footnotes.
    pub dim: Color,
    /// Standard body text and numeric readouts.
    pub text: Color,
    /// Emphasized or selected text.
    pub bright: Color,
    /// Panel border and horizontal rule color.
    pub border: Color,
    /// Panel title foreground.
    pub title: Color,
    /// Healthy indicator color.
    pub ok: Color,
    /// Warning indicator color.
    pub warn: Color,
    /// Critical indicator color.
    pub bad: Color,
    /// Key-hint, selection chevron and scrollbar thumb color.
    pub accent: Color,
    /// Background highlight for the selected `GPU` or process row.
    pub selected_bg: Color,
    /// Background fill for the top-left `smtop` application badge.
    pub badge_bg: Color,
}

impl Default for Palette {
    fn default() -> Self {
        Self::new(ColorDepth::TrueColor)
    }
}

impl Palette {
    /// Builds the semantic theme palette for `depth`.
    #[must_use]
    pub const fn new(depth: ColorDepth) -> Self {
        Self {
            depth,
            track: depth.resolve_rgb(TRACK_RGB),
            dim: depth.resolve_rgb(DIM_RGB),
            text: depth.resolve_rgb(TEXT_RGB),
            bright: depth.resolve_rgb(BRIGHT_RGB),
            border: depth.resolve_rgb(BORDER_RGB),
            title: depth.resolve_rgb(TITLE_RGB),
            ok: depth.resolve_rgb(OK_RGB),
            warn: depth.resolve_rgb(WARN_RGB),
            bad: depth.resolve_rgb(BAD_RGB),
            accent: depth.resolve_rgb(ACCENT_RGB),
            selected_bg: depth.resolve_rgb(SELECTED_BG_RGB),
            badge_bg: depth.resolve_rgb(BADGE_BG_RGB),
        }
    }

    /// Resolves a [`Tone`] from this palette.
    #[must_use]
    pub const fn tone(&self, tone: Tone) -> Color {
        match tone {
            Tone::Ok => self.ok,
            Tone::Warn => self.warn,
            Tone::Bad => self.bad,
            Tone::Dim => self.dim,
            Tone::Text => self.text,
            Tone::Bright => self.bright,
            Tone::Accent => self.accent,
        }
    }

    /// Resolves a [`MetricHue`] at this palette's color depth.
    #[must_use]
    pub const fn hue(&self, hue: MetricHue) -> Color {
        self.depth.resolve_rgb(hue.rgb())
    }
}

const fn nearest_cube_index(channel: u8) -> u8 {
    if channel < 48 {
        0
    } else if channel < 115 {
        1
    } else if channel < 155 {
        2
    } else if channel < 195 {
        3
    } else if channel < 235 {
        4
    } else {
        5
    }
}

const fn dist_sq((r1, g1, b1): Rgb, (r2, g2, b2): Rgb) -> u32 {
    let dr = r1.abs_diff(r2) as u32;
    let dg = g1.abs_diff(g2) as u32;
    let db = b1.abs_diff(b2) as u32;
    dr * dr + dg * dg + db * db
}

/// Maps a 24-bit `RGB` color to the closest xterm 256-color index (`16..=255`).
///
/// Indices `0..=15` are avoided because terminal themes remap them freely,
/// whereas `16..=231` (the `6x6x6` color cube) and `232..=255` (the 24-step
/// grayscale ramp) have fixed `RGB` values.
#[must_use]
pub const fn rgb_to_ansi256(r: u8, g: u8, b: u8) -> u8 {
    let ri = nearest_cube_index(r);
    let gi = nearest_cube_index(g);
    let bi = nearest_cube_index(b);
    let cube_rgb = (
        CUBE_LEVELS[ri as usize],
        CUBE_LEVELS[gi as usize],
        CUBE_LEVELS[bi as usize],
    );
    let mut best_idx = 16 + 36 * ri + 6 * gi + bi;
    let mut best_dist = dist_sq((r, g, b), cube_rgb);

    let mut step: u8 = 0;
    while step < 24 {
        let level = 8 + 10 * step;
        let d = dist_sq((r, g, b), (level, level, level));
        if d < best_dist {
            best_dist = d;
            best_idx = 232 + step;
        }
        step += 1;
    }
    best_idx
}

/// Resolves a semantic [`Tone`] at `depth`.
#[must_use]
pub const fn tone_color(depth: ColorDepth, tone: Tone) -> Color {
    Palette::new(depth).tone(tone)
}

/// Resolves a [`MetricHue`] at `depth`.
#[must_use]
pub const fn metric_color(depth: ColorDepth, hue: MetricHue) -> Color {
    Palette::new(depth).hue(hue)
}

pub(crate) fn clamp_unit(v: f32) -> f32 {
    if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) }
}

#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn lerp_channel(a: u8, b: u8, t: f32) -> u8 {
    let start = f32::from(a);
    let end = f32::from(b);
    (start + (end - start) * t).round().clamp(0.0, 255.0) as u8
}

fn mix_rgb(a: Rgb, b: Rgb, t: f32) -> Rgb {
    let t = clamp_unit(t);
    (
        lerp_channel(a.0, b.0, t),
        lerp_channel(a.1, b.1, t),
        lerp_channel(a.2, b.2, t),
    )
}

fn heat_rgb(value: f32) -> Rgb {
    let v = clamp_unit(value);
    if v < 0.5 {
        mix_rgb(OK_RGB, WARN_RGB, v * 2.0)
    } else {
        mix_rgb(WARN_RGB, BAD_RGB, (v - 0.5) * 2.0)
    }
}

/// Maps a normalized load `value` (`0.0..=1.0`, clamped) to the cool-to-hot gradient.
///
/// Interpolates from `ok` (green) at `0.0` through `warn` (amber) at `0.5` to
/// `bad` (red) at `1.0`.
#[must_use]
pub fn heat_color(depth: ColorDepth, value: f32) -> Color {
    depth.resolve_rgb(heat_rgb(value))
}

/// Computes the foreground color of a bar or sparkline sample.
///
/// - [`ColorScheme::Heat`]: [`heat_color`] of `value`.
/// - [`ColorScheme::Metric`]: the metric's own `hue`.
/// - [`ColorScheme::State`]: `bad` or `warn` when `state_tone` is [`Tone::Bad`]
///   or [`Tone::Warn`], otherwise a neutral grey.
#[must_use]
pub fn bar_color(
    scheme: ColorScheme,
    depth: ColorDepth,
    hue: MetricHue,
    value: f32,
    state_tone: Tone,
) -> Color {
    match scheme {
        ColorScheme::Heat => heat_color(depth, value),
        ColorScheme::Metric => metric_color(depth, hue),
        ColorScheme::State => match state_tone {
            Tone::Bad => depth.resolve_rgb(BAD_RGB),
            Tone::Warn => depth.resolve_rgb(WARN_RGB),
            Tone::Ok | Tone::Dim | Tone::Text | Tone::Bright | Tone::Accent => {
                depth.resolve_rgb(STATE_BAR_NEUTRAL_RGB)
            }
        },
    }
}

/// Computes the foreground color of a heat-strip cell for `value` (`0.0..=1.0`).
///
/// Under [`ColorScheme::Heat`], values below `0.03` use `track` so idle periods
/// read as dark background rather than bright green.
#[must_use]
pub fn heat_cell_color(
    scheme: ColorScheme,
    depth: ColorDepth,
    hue: MetricHue,
    value: f32,
) -> Color {
    let v = clamp_unit(value);
    let rgb = match scheme {
        ColorScheme::Heat => {
            if v < 0.03 {
                TRACK_RGB
            } else {
                heat_rgb(v)
            }
        }
        ColorScheme::Metric => mix_rgb(TRACK_RGB, hue.rgb(), v.powf(0.8)),
        ColorScheme::State => mix_rgb(TRACK_RGB, TEXT_RGB, v.powf(0.8)),
    };
    depth.resolve_rgb(rgb)
}

/// Computes the foreground color for one horizontal row of a braille graph.
///
/// `level` runs from near `0.0` at the bottom row to `1.0` at the top row.
#[must_use]
pub fn graph_row_color(
    scheme: ColorScheme,
    depth: ColorDepth,
    hue: MetricHue,
    level: f32,
) -> Color {
    let lvl = clamp_unit(level);
    let rgb = match scheme {
        ColorScheme::Heat => heat_rgb(lvl),
        ColorScheme::State => mix_rgb(STATE_GRAPH_LOW_RGB, TEXT_RGB, lvl),
        ColorScheme::Metric => {
            let base = mix_rgb(TRACK_RGB, hue.rgb(), 0.55);
            mix_rgb(base, hue.rgb(), lvl)
        }
    };
    depth.resolve_rgb(rgb)
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn color_scheme_cycles_in_order() {
        assert_eq!(ColorScheme::default(), ColorScheme::Metric);
        assert_eq!(ColorScheme::Metric.next(), ColorScheme::Heat);
        assert_eq!(ColorScheme::Heat.next(), ColorScheme::State);
        assert_eq!(ColorScheme::State.next(), ColorScheme::Metric);
    }

    #[test]
    fn color_depth_detection_from_colorterm() {
        assert_eq!(ColorDepth::default(), ColorDepth::TrueColor);
        assert_eq!(
            ColorDepth::from_colorterm(Some("truecolor")),
            ColorDepth::TrueColor
        );
        assert_eq!(
            ColorDepth::from_colorterm(Some("TRUECOLOR")),
            ColorDepth::TrueColor
        );
        assert_eq!(
            ColorDepth::from_colorterm(Some("24bit")),
            ColorDepth::TrueColor
        );
        assert_eq!(
            ColorDepth::from_colorterm(Some("256color")),
            ColorDepth::Ansi256
        );
        assert_eq!(ColorDepth::from_colorterm(Some("")), ColorDepth::Ansi256);
        assert_eq!(ColorDepth::from_colorterm(None), ColorDepth::Ansi256);
        let _ = ColorDepth::detect();
    }

    #[test]
    fn semantic_palette_and_tones_in_truecolor_and_ansi256() {
        let tc = Palette::default();
        assert_eq!(tc.depth, ColorDepth::TrueColor);
        assert_eq!(tc.track, Color::Rgb(0x1a, 0x21, 0x2c));
        assert_eq!(tc.dim, Color::Rgb(0x6e, 0x76, 0x81));
        assert_eq!(tc.text, Color::Rgb(0xc9, 0xd1, 0xd9));
        assert_eq!(tc.bright, Color::Rgb(0xf0, 0xf6, 0xfc));
        assert_eq!(tc.border, Color::Rgb(0x30, 0x36, 0x3d));
        assert_eq!(tc.title, Color::Rgb(0xe6, 0xed, 0xf3));
        assert_eq!(tc.ok, Color::Rgb(0x3f, 0xb9, 0x50));
        assert_eq!(tc.warn, Color::Rgb(0xd2, 0x99, 0x22));
        assert_eq!(tc.bad, Color::Rgb(0xf8, 0x51, 0x49));
        assert_eq!(tc.accent, Color::Rgb(0x58, 0xa6, 0xff));
        assert_eq!(tc.selected_bg, Color::Rgb(0x17, 0x20, 0x2c));
        assert_eq!(tc.badge_bg, Color::Rgb(0x1f, 0x6f, 0xeb));

        for tone in [
            Tone::Ok,
            Tone::Warn,
            Tone::Bad,
            Tone::Dim,
            Tone::Text,
            Tone::Bright,
            Tone::Accent,
        ] {
            assert_eq!(tone_color(ColorDepth::TrueColor, tone), tc.tone(tone));
            assert!(matches!(
                tone_color(ColorDepth::Ansi256, tone),
                Color::Indexed(16..=255)
            ));
        }

        let a256 = Palette::new(ColorDepth::Ansi256);
        assert_ne!(a256.ok, a256.warn);
        assert_ne!(a256.warn, a256.bad);
        assert_ne!(a256.track, a256.text);
        assert!(matches!(a256.badge_bg, Color::Indexed(16..=255)));
        assert!(matches!(a256.selected_bg, Color::Indexed(16..=255)));
    }

    #[test]
    fn metric_hues_cover_all_subsystems() {
        let all = [
            MetricHue::Sm,
            MetricHue::Tensor,
            MetricHue::Dram,
            MetricHue::Nvlink,
            MetricHue::Memory,
            MetricHue::Power,
            MetricHue::Cpu,
            MetricHue::Disk,
            MetricHue::Nic,
            MetricHue::Clock,
            MetricHue::Pcie,
            MetricHue::Media,
        ];
        for hue in all {
            assert!(matches!(
                metric_color(ColorDepth::TrueColor, hue),
                Color::Rgb(_, _, _)
            ));
            assert!(matches!(
                metric_color(ColorDepth::Ansi256, hue),
                Color::Indexed(16..=255)
            ));
        }
        assert_eq!(
            metric_color(ColorDepth::TrueColor, MetricHue::Sm),
            Color::Rgb(0x39, 0xc5, 0xcf)
        );
        assert_eq!(
            metric_color(ColorDepth::TrueColor, MetricHue::Tensor),
            Color::Rgb(0xa3, 0x71, 0xf7)
        );
        assert_eq!(
            metric_color(ColorDepth::TrueColor, MetricHue::Dram),
            Color::Rgb(0x44, 0x93, 0xf8)
        );
        assert_eq!(
            metric_color(ColorDepth::TrueColor, MetricHue::Nvlink),
            Color::Rgb(0xf7, 0x78, 0xba)
        );
    }

    #[test]
    fn heat_color_clamps_and_interpolates_stops() {
        let pal = Palette::default();
        assert_eq!(heat_color(ColorDepth::TrueColor, -1.0), pal.ok);
        assert_eq!(heat_color(ColorDepth::TrueColor, 0.0), pal.ok);
        assert_eq!(heat_color(ColorDepth::TrueColor, f32::NAN), pal.ok);
        assert_eq!(heat_color(ColorDepth::TrueColor, 0.5), pal.warn);
        assert_eq!(heat_color(ColorDepth::TrueColor, 1.0), pal.bad);
        assert_eq!(heat_color(ColorDepth::TrueColor, 2.5), pal.bad);

        let mid_low = heat_color(ColorDepth::TrueColor, 0.25);
        assert_ne!(mid_low, pal.ok);
        assert_ne!(mid_low, pal.warn);

        let mid_high = heat_color(ColorDepth::TrueColor, 0.75);
        assert_ne!(mid_high, pal.warn);
        assert_ne!(mid_high, pal.bad);

        assert!(matches!(
            heat_color(ColorDepth::Ansi256, 0.75),
            Color::Indexed(16..=255)
        ));
    }

    #[test]
    fn bar_color_respects_all_three_schemes_and_depths() {
        let pal = Palette::default();
        for depth in [ColorDepth::TrueColor, ColorDepth::Ansi256] {
            let p = Palette::new(depth);
            assert_eq!(
                bar_color(ColorScheme::Heat, depth, MetricHue::Sm, 1.0, Tone::Ok),
                p.bad
            );
            assert_eq!(
                bar_color(
                    ColorScheme::Metric,
                    depth,
                    MetricHue::Tensor,
                    0.9,
                    Tone::Bad
                ),
                metric_color(depth, MetricHue::Tensor)
            );
            assert_eq!(
                bar_color(
                    ColorScheme::State,
                    depth,
                    MetricHue::Memory,
                    0.98,
                    Tone::Bad
                ),
                p.bad
            );
            assert_eq!(
                bar_color(
                    ColorScheme::State,
                    depth,
                    MetricHue::Memory,
                    0.92,
                    Tone::Warn
                ),
                p.warn
            );
            for non_problem in [Tone::Ok, Tone::Dim, Tone::Text, Tone::Bright, Tone::Accent] {
                let neutral = bar_color(
                    ColorScheme::State,
                    depth,
                    MetricHue::Memory,
                    0.5,
                    non_problem,
                );
                assert_ne!(neutral, p.bad);
                assert_ne!(neutral, p.warn);
            }
        }
        assert_eq!(
            bar_color(
                ColorScheme::State,
                ColorDepth::TrueColor,
                MetricHue::Sm,
                0.8,
                Tone::Text
            ),
            Color::Rgb(0x8b, 0x94, 0x9e)
        );
        assert_ne!(
            bar_color(
                ColorScheme::State,
                ColorDepth::TrueColor,
                MetricHue::Sm,
                0.8,
                Tone::Ok
            ),
            pal.ok
        );
    }

    #[test]
    fn heat_cell_color_uses_track_when_idle_in_heat_mode() {
        for depth in [ColorDepth::TrueColor, ColorDepth::Ansi256] {
            let p = Palette::new(depth);
            assert_eq!(
                heat_cell_color(ColorScheme::Heat, depth, MetricHue::Sm, 0.0),
                p.track
            );
            assert_eq!(
                heat_cell_color(ColorScheme::Heat, depth, MetricHue::Sm, 0.029),
                p.track
            );
            assert_eq!(
                heat_cell_color(ColorScheme::Heat, depth, MetricHue::Sm, 0.5),
                p.warn
            );
            assert_eq!(
                heat_cell_color(ColorScheme::Metric, depth, MetricHue::Nvlink, 0.0),
                p.track
            );
            assert_eq!(
                heat_cell_color(ColorScheme::Metric, depth, MetricHue::Nvlink, 1.0),
                metric_color(depth, MetricHue::Nvlink)
            );
            assert_eq!(
                heat_cell_color(ColorScheme::State, depth, MetricHue::Sm, 0.0),
                p.track
            );
            assert_eq!(
                heat_cell_color(ColorScheme::State, depth, MetricHue::Sm, 1.0),
                p.text
            );
        }
    }

    #[test]
    fn graph_row_color_forms_vertical_gradient_in_all_schemes() {
        for depth in [ColorDepth::TrueColor, ColorDepth::Ansi256] {
            let p = Palette::new(depth);
            assert_eq!(
                graph_row_color(ColorScheme::Heat, depth, MetricHue::Sm, 1.0),
                p.bad
            );
            assert_eq!(
                graph_row_color(ColorScheme::Metric, depth, MetricHue::Dram, 1.0),
                metric_color(depth, MetricHue::Dram)
            );
            assert_eq!(
                graph_row_color(ColorScheme::State, depth, MetricHue::Sm, 1.0),
                p.text
            );
            let bottom_metric = graph_row_color(ColorScheme::Metric, depth, MetricHue::Dram, 0.25);
            let top_metric = graph_row_color(ColorScheme::Metric, depth, MetricHue::Dram, 1.0);
            assert_ne!(bottom_metric, top_metric);

            let bottom_state = graph_row_color(ColorScheme::State, depth, MetricHue::Sm, 0.0);
            assert_ne!(bottom_state, p.text);
        }
    }

    #[test]
    fn rgb_to_ansi256_maps_cube_and_grayscale_accurately() {
        assert_eq!(rgb_to_ansi256(0, 0, 0), 16);
        assert_eq!(rgb_to_ansi256(255, 255, 255), 231);
        assert_eq!(rgb_to_ansi256(255, 0, 0), 196);
        assert_eq!(rgb_to_ansi256(0, 255, 0), 46);
        assert_eq!(rgb_to_ansi256(0, 0, 255), 21);
        assert_eq!(rgb_to_ansi256(128, 128, 128), 244);
        // Exercise every cube boundary band (0..48, 48..115, 115..155, 155..195, 195..235, 235..=255).
        for sample in [10, 80, 140, 180, 210, 250] {
            assert!((16..=255).contains(&rgb_to_ansi256(sample, 30, 200)));
        }
    }
}
